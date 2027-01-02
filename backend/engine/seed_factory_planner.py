"""选种厂三层产能分配纯领域规划器（ADR-0017 / ADR-0024 / ADR-0026 / ADR-0040 / 工单 #127 / #191 / #365）。

职责边界：
- 零截帧、零点击、零 capabilities 静态表依赖、零 `scheduling_projector` 反向依赖的确定性纯算账模块，
  仅单向依赖共享投影类型 `backend.engine.projection_types` 与 `backend.engine.recipe_dag`。
- 空队列（含 `< 5 秒` 判空清空）已知秒产种子不受 `DEFAULT_SEED_FACTORY_QUEUE_CAPACITY = 6` 截断，
  在严格预留刚性长耗时种子所需绿洲原种后一次性补满至生效目标水位。
- 长耗时种子在传入已知有效耗时或 `max_batch_seconds` 时遵循 ADR-0024 `<= 5 分钟` 封顶：
  空厂第 1 槽无时长上限（单件 `> 5 分钟` 仅排 1 件即停），第 2~6 槽与短剩余（`< 5 分钟`）非空厂空槽
  仅挑选 `累计总时长 + 单件耗时 <= 5 分钟` 的已知短耗时种子，已有队列 `>= 5 分钟` 或含未知耗时槽时不续排。
- 三阶段规划拆解：
  1. `_plan_phase1_rigid_instant_seeds`：空队列刚性秒产（零占槽即时出货）；
  2. `_plan_phase2_queued_long_seeds`：长耗时队列三层逐槽分配（刚性请求 → 农田喂田 → 全品类相对水位拉齐）；
  3. `_plan_phase3_idle_instant_seeds`：空队列空闲秒产（扣除刚性长耗时原种预留后不受 6 槽截断全补满）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Collection, Literal, Mapping

from backend.engine.projection_types import (
    DEFAULT_MIN_BATCH_DURATION_S,
    SchedulingProjection,
    SchedulingProjectionLike,
    SeedFactoryProjection,
)
from backend.engine.recipe_dag import (
    CANONICAL_SEED_ITEMS,
    CropNetGap,
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    strip_seed_suffix,
)

DEFAULT_SEED_FACTORY_QUEUE_CAPACITY = 6

SeedFactoryTier = Literal["rigid", "farm_feed", "full_restock"]

_TIER_LABELS: dict[SeedFactoryTier, str] = {
    "rigid": "刚性请求",
    "farm_feed": "农田喂田",
    "full_restock": "全品类满仓",
}


@dataclass(frozen=True)
class SeedFactoryPlanEntry:
    """单条选种厂三层排产候选。"""

    seed: str
    quantity: int
    tier: SeedFactoryTier
    reason: str = ""
    is_instant: bool = False
    target_stock: int | None = None

    @property
    def tier_label(self) -> str:
        return _TIER_LABELS[self.tier]

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "quantity": self.quantity,
            "tier": self.tier,
            "tierLabel": self.tier_label,
            "reason": self.reason,
            "isInstant": self.is_instant,
        }


@dataclass(frozen=True)
class SeedFactoryPlan:
    """选种厂三层排产完整有序计划。"""

    entries: tuple[SeedFactoryPlanEntry, ...] = ()
    mode: Literal["dual_track_protected", "regular_restock"] = "dual_track_protected"
    target_cap: int = DEFAULT_NATIVE_STOCK_CAP

    @property
    def total_quantity(self) -> int:
        return sum(e.quantity for e in self.entries)

    @property
    def instant_entries(self) -> tuple[SeedFactoryPlanEntry, ...]:
        return tuple(e for e in self.entries if e.is_instant)

    @property
    def queued_entries(self) -> tuple[SeedFactoryPlanEntry, ...]:
        return tuple(e for e in self.entries if not e.is_instant)

    def quantities_by_seed(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for entry in self.entries:
            out[entry.seed] = out.get(entry.seed, 0) + entry.quantity
        return out

    def merged_with(self, extra: "SeedFactoryPlan") -> "SeedFactoryPlan":
        """合并同轮续排计划条目（同 `(seed, tier, is_instant)` 累加数量并保留顺序）。"""
        merged: list[SeedFactoryPlanEntry] = []
        idx_by_key: dict[tuple[str, SeedFactoryTier, bool], int] = {}
        for entry in (*self.entries, *extra.entries):
            qty = max(0, int(entry.quantity))
            if qty <= 0:
                continue
            key = (entry.seed, entry.tier, entry.is_instant)
            if key in idx_by_key:
                prev = merged[idx_by_key[key]]
                merged[idx_by_key[key]] = SeedFactoryPlanEntry(
                    seed=prev.seed,
                    quantity=prev.quantity + qty,
                    tier=prev.tier,
                    reason=prev.reason or entry.reason,
                    is_instant=prev.is_instant,
                    target_stock=(
                        entry.target_stock
                        if entry.target_stock is not None
                        else prev.target_stock
                    ),
                )
            else:
                idx_by_key[key] = len(merged)
                merged.append(entry)
        return SeedFactoryPlan(
            entries=tuple(merged),
            mode=extra.mode,
            target_cap=extra.target_cap,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "targetCap": self.target_cap,
            "totalQuantity": self.total_quantity,
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass
class _SeedPlanningState:
    """选种厂三阶段规划内部共享工作状态（仅在单次 `plan_seed_factory_three_tier` 内流转）。"""

    sf: SeedFactoryProjection
    configured_keep_stock: int
    inv: dict[str, int]
    in_prod: dict[str, int]
    farm_demands: dict[str, int]
    factory_gaps: dict[str, int]
    idle_gaps: dict[str, CropNetGap]
    crop_total: dict[str, int]
    unlocked: tuple[str, ...]
    unlocked_set: frozenset[str]
    unlocked_explicitly_provided: bool
    cap: int
    max_slots: int
    instant_set: frozenset[str]
    occupied_slots: int
    queue_is_empty: bool
    cap_enabled: bool
    threshold_s: float
    accumulated_s: float
    has_initial_unknown: bool
    catalog: Mapping[str, RecipeNode]
    known_durs: dict[str, float]
    rem_oasis: int | None
    seed_target_map: dict[str, int]
    seed_on_demand_enabled: bool
    ordered_rigid: list[str]

    planned: dict[str, int] = field(default_factory=dict)
    rigid_planned: dict[str, int] = field(default_factory=dict)
    fed_by_crop: dict[str, int] = field(default_factory=dict)

    rigid_inst_order: list[str] = field(default_factory=list)
    rigid_inst_qty: dict[str, int] = field(default_factory=dict)
    rigid_inst_target: dict[str, int] = field(default_factory=dict)

    queued_order: list[tuple[str, SeedFactoryTier]] = field(default_factory=list)
    queued_qty: dict[tuple[str, SeedFactoryTier], int] = field(default_factory=dict)
    queued_reason: dict[tuple[str, SeedFactoryTier], str] = field(default_factory=dict)
    queued_target: dict[tuple[str, SeedFactoryTier], int] = field(default_factory=dict)

    idle_inst_order: list[tuple[str, SeedFactoryTier]] = field(default_factory=list)
    idle_inst_qty: dict[tuple[str, SeedFactoryTier], int] = field(default_factory=dict)
    idle_inst_reason: dict[tuple[str, SeedFactoryTier], str] = field(default_factory=dict)
    idle_inst_target: dict[tuple[str, SeedFactoryTier], int] = field(default_factory=dict)

    def oasis_unit_cost(self, seed: str) -> int:
        node = self.catalog.get(seed)
        if node is None:
            return 0
        for ing_name, req_qty in node.ingredients:
            if ing_name == "绿洲原种" and req_qty > 0:
                return int(req_qty)
        return 0

    def current_total(self, seed: str) -> int:
        return (
            self.inv.get(seed, 0)
            + self.in_prod.get(seed, 0)
            + self.planned.get(seed, 0)
        )

    def tier3_target(self, seed: str) -> int:
        if self.sf.mode == "regular_restock":
            if not self.sf.regular_cap_restock_enabled:
                return 0
            configured_keep = max(
                self.sf.effective_regular_keep_stock,
                self.configured_keep_stock,
            )
            return min(max(0, configured_keep), self.cap)
        target = 0
        if self.sf.per_seed_restock_enabled:
            target = max(target, min(self.seed_target_map.get(seed, 0), self.cap))
        if self.sf.farm_on_demand_seed_enabled and seed in self.farm_demands:
            target = max(
                target,
                min(self.cap, max(0, self.farm_demands.get(seed, 0)) + self.sf.seed_stock_min),
            )
        return target

    def tier3_sort_key(self, seed: str, target: int) -> tuple[Fraction, int, int, str]:
        cur = self.current_total(seed)
        return (
            Fraction(cur, max(1, target)),
            cur,
            CANONICAL_SEED_ITEMS.index(seed) if seed in CANONICAL_SEED_ITEMS else 999,
            seed,
        )

    def fits_long_slot(
        self,
        seed: str,
        slot_budget_s: float | None,
        oasis_left: int | None,
        *,
        require_known_duration: bool = False,
    ) -> bool:
        if seed in self.instant_set:
            return False
        if oasis_left is not None:
            unit_cost = self.oasis_unit_cost(seed)
            if unit_cost > 0 and unit_cost > oasis_left:
                return False
        if slot_budget_s is None:
            if require_known_duration:
                return self.known_durs.get(seed) is not None
            return True
        dur = self.known_durs.get(seed)
        return dur is not None and dur <= slot_budget_s + 1e-9

    def add_queued(self, seed: str, tier: SeedFactoryTier, reason: str) -> None:
        key = (seed, tier)
        if key not in self.queued_qty:
            self.queued_order.append(key)
            self.queued_reason[key] = reason
        self.queued_qty[key] = self.queued_qty.get(key, 0) + 1
        self.planned[seed] = self.planned.get(seed, 0) + 1
        self.queued_target[key] = self.current_total(seed)
        if tier == "rigid":
            self.rigid_planned[seed] = self.rigid_planned.get(seed, 0) + 1

    def add_idle_instant(
        self, seed: str, qty: int, tier: SeedFactoryTier, reason: str
    ) -> None:
        if qty <= 0:
            return
        key = (seed, tier)
        if key not in self.idle_inst_qty:
            self.idle_inst_order.append(key)
            self.idle_inst_reason[key] = reason
        self.idle_inst_qty[key] = self.idle_inst_qty.get(key, 0) + qty
        self.planned[seed] = self.planned.get(seed, 0) + qty
        self.idle_inst_target[key] = self.current_total(seed)


def _init_planning_state(
    projection: SchedulingProjection | SchedulingProjectionLike,
    *,
    seed_inventory: Mapping[str, int] | None,
    seed_in_production: Mapping[str, int] | None,
    rigid_farm_seed_demands: Mapping[str, int] | None,
    rigid_factory_seed_gaps: Mapping[str, int] | None,
    idle_farm_crop_gaps: Mapping[str, CropNetGap] | None,
    crop_stock_total: Mapping[str, int] | None,
    unlocked_seeds: Collection[str] | None,
    stock_cap: int | None,
    item_best_source_rank: Mapping[str, int] | None,
    max_queue_slots: int,
    instant_seeds: Collection[str],
    is_queue_empty: bool | None,
    available_oasis: int | None,
    recipes: Mapping[str, RecipeNode] | None,
    daily_known_durations_s: Mapping[str, float] | None,
    max_batch_seconds: float | None,
    initial_occupied_slots: int,
    initial_accumulated_s: float,
    initial_has_unknown_slot: bool,
) -> _SeedPlanningState:
    sf = projection.factory.seed_factory
    farm_demands = {
        str(k).strip(): max(0, int(v))
        for k, v in (rigid_farm_seed_demands or {}).items()
        if max(0, int(v)) > 0
    }
    factory_gaps = {
        str(k).strip(): max(0, int(v))
        for k, v in (rigid_factory_seed_gaps or {}).items()
        if max(0, int(v)) > 0
    }
    unlocked = tuple(
        str(s).strip()
        for s in (unlocked_seeds if unlocked_seeds is not None else CANONICAL_SEED_ITEMS)
        if str(s).strip()
    )
    occupied_slots = max(0, int(initial_occupied_slots))
    rank_lookup = {
        str(k).strip(): int(v) for k, v in (item_best_source_rank or {}).items()
    }
    known_durs: dict[str, float] = {}
    if daily_known_durations_s is not None:
        for k, v in daily_known_durations_s.items():
            name = str(k).strip()
            if name and v is not None and float(v) > 0.0:
                known_durs[name] = float(v)

    rigid_seeds = set(farm_demands.keys()) | set(factory_gaps.keys())
    ordered_rigid = sorted(
        rigid_seeds,
        key=lambda s: (
            rank_lookup.get(s, rank_lookup.get(strip_seed_suffix(s), 999_999)),
            s,
        ),
    )

    return _SeedPlanningState(
        sf=sf,
        configured_keep_stock=int(projection.factory.configured_keep_stock),
        inv={str(k).strip(): max(0, int(v)) for k, v in (seed_inventory or {}).items()},
        in_prod={
            str(k).strip(): max(0, int(v)) for k, v in (seed_in_production or {}).items()
        },
        farm_demands=farm_demands,
        factory_gaps=factory_gaps,
        idle_gaps={
            str(k).strip(): gap
            for k, gap in (idle_farm_crop_gaps or {}).items()
            if gap.plots_needed > 0 and str(gap.seed_item or "").strip()
        },
        crop_total={
            str(k).strip(): max(0, int(v)) for k, v in (crop_stock_total or {}).items()
        },
        unlocked=unlocked,
        unlocked_set=frozenset(unlocked),
        unlocked_explicitly_provided=unlocked_seeds is not None,
        cap=max(1, int(stock_cap if stock_cap is not None else projection.native_stock_cap)),
        max_slots=max(0, int(max_queue_slots)),
        instant_set=frozenset(str(s).strip() for s in instant_seeds if str(s).strip()),
        occupied_slots=occupied_slots,
        queue_is_empty=(occupied_slots == 0) if is_queue_empty is None else bool(is_queue_empty),
        cap_enabled=(max_batch_seconds is not None) or (daily_known_durations_s is not None),
        threshold_s=max(
            0.0,
            float(
                max_batch_seconds
                if max_batch_seconds is not None
                else DEFAULT_MIN_BATCH_DURATION_S
            ),
        ),
        accumulated_s=max(0.0, float(initial_accumulated_s)),
        has_initial_unknown=bool(initial_has_unknown_slot) and occupied_slots > 0,
        catalog=recipes if recipes is not None else DEFAULT_RECIPE_CATALOG,
        known_durs=known_durs,
        rem_oasis=max(0, int(available_oasis)) if available_oasis is not None else None,
        seed_target_map=sf.seed_stock_target_map,
        seed_on_demand_enabled=(
            sf.farm_on_demand_seed_enabled or sf.regular_cap_restock_enabled
        ),
        ordered_rigid=ordered_rigid,
    )


def _plan_phase1_rigid_instant_seeds(ctx: _SeedPlanningState) -> None:
    """阶段 1：空队列刚性秒产（不受 6 槽截断，零占槽即时出货）。"""
    if not (ctx.queue_is_empty and ctx.seed_on_demand_enabled and ctx.instant_set):
        return
    for seed in ctx.ordered_rigid:
        if seed not in ctx.instant_set or seed not in ctx.unlocked_set:
            continue
        cur = ctx.current_total(seed)
        if cur >= ctx.cap:
            continue
        farm_net = max(0, ctx.farm_demands.get(seed, 0) - cur)
        factory_net = max(0, ctx.factory_gaps.get(seed, 0) - ctx.rigid_planned.get(seed, 0))
        need = min(max(farm_net, factory_net), ctx.cap - cur)
        if need <= 0:
            continue
        unit_cost = ctx.oasis_unit_cost(seed)
        if ctx.rem_oasis is not None and unit_cost > 0:
            need = min(need, ctx.rem_oasis // unit_cost)
            if need <= 0:
                continue
            ctx.rem_oasis -= need * unit_cost
        if seed not in ctx.rigid_inst_qty:
            ctx.rigid_inst_order.append(seed)
        ctx.rigid_inst_qty[seed] = ctx.rigid_inst_qty.get(seed, 0) + need
        ctx.planned[seed] = ctx.planned.get(seed, 0) + need
        ctx.rigid_planned[seed] = ctx.rigid_planned.get(seed, 0) + need
        ctx.rigid_inst_target[seed] = ctx.current_total(seed)


def _pick_next_long_seed_slot(
    ctx: _SeedPlanningState,
    *,
    budget_s: float | None,
    long_rem_oasis: int | None,
    req_known_dur: bool,
) -> tuple[str | None, SeedFactoryTier | None, str, str | None]:
    """按三层顺位（刚性请求 → 农田喂田 → 全品类相对水位拉齐）为单个长耗时槽择优。"""
    # 第一层（刚性请求）
    if ctx.seed_on_demand_enabled:
        for seed in ctx.ordered_rigid:
            if seed not in ctx.unlocked_set or not ctx.fits_long_slot(
                seed,
                budget_s,
                long_rem_oasis,
                require_known_duration=req_known_dur,
            ):
                continue
            cur = ctx.current_total(seed)
            if cur >= ctx.cap:
                continue
            farm_net = max(0, ctx.farm_demands.get(seed, 0) - cur)
            factory_net = max(
                0, ctx.factory_gaps.get(seed, 0) - ctx.rigid_planned.get(seed, 0)
            )
            if max(farm_net, factory_net) > 0:
                return seed, "rigid", "外部消费请求刚性缺口种子", None

    # 第二层（农田喂田）
    if ctx.seed_on_demand_enabled and ctx.idle_gaps:
        feed_cands = [
            gap
            for gap in ctx.idle_gaps.values()
            if gap.seed_item in ctx.unlocked_set
            and ctx.fits_long_slot(
                gap.seed_item,
                budget_s,
                long_rem_oasis,
                require_known_duration=req_known_dur,
            )
            and ctx.current_total(gap.seed_item) < ctx.cap
            and ctx.current_total(gap.seed_item) < gap.plots_needed
        ]
        if feed_cands:
            best_gap = min(
                feed_cands,
                key=lambda gap: (
                    ctx.fed_by_crop.get(gap.crop, 0),
                    ctx.crop_total.get(gap.crop, 0),
                    gap.crop,
                ),
            )
            return best_gap.seed_item, "farm_feed", "农田喂田缺种补齐", best_gap.crop

    # 第三层（全品类种子按精确有理数相对水位升序拉齐）
    tier3_cands = [
        (seed, target)
        for seed in ctx.unlocked
        if ctx.fits_long_slot(
            seed,
            budget_s,
            long_rem_oasis,
            require_known_duration=req_known_dur,
        )
        and (target := ctx.tier3_target(seed)) > 0
        and ctx.current_total(seed) < min(target, ctx.cap)
    ]
    if tier3_cands:
        best_seed, _best_target = min(
            tier3_cands,
            key=lambda pair: ctx.tier3_sort_key(pair[0], pair[1]),
        )
        return best_seed, "full_restock", "全品类种子均衡囤满", None

    return None, None, "", None


def _plan_phase2_queued_long_seeds(ctx: _SeedPlanningState) -> None:
    """阶段 2：长耗时队列排产（按三层顺位逐槽分配，开启封顶时严守 `<= 5 分钟`）。"""
    can_plan_long = ctx.max_slots > 0
    if ctx.cap_enabled and ctx.occupied_slots > 0:
        if ctx.has_initial_unknown or ctx.accumulated_s >= ctx.threshold_s - 1e-9:
            can_plan_long = False
    if not can_plan_long:
        return

    long_rem_oasis: int | None = ctx.rem_oasis
    allow_overshoot_cycle = False
    if ctx.unlocked_explicitly_provided and len(ctx.unlocked_set) == 1:
        only_seed = next(iter(ctx.unlocked_set))
        only_seed_node = ctx.catalog.get(only_seed)
        allow_overshoot_cycle = (
            only_seed_node is None
            or only_seed_node.unlock_level is None
            or int(only_seed_node.unlock_level) <= 1
        )

    long_planned_slots = 0
    while long_planned_slots < ctx.max_slots:
        if ctx.cap_enabled and ctx.occupied_slots > 0 and ctx.accumulated_s >= ctx.threshold_s - 1e-9:
            break
        req_known_dur = ctx.cap_enabled and ctx.occupied_slots > 0 and allow_overshoot_cycle
        budget_s: float | None = (
            max(0.0, ctx.threshold_s - ctx.accumulated_s)
            if (ctx.cap_enabled and ctx.occupied_slots > 0 and not allow_overshoot_cycle)
            else None
        )
        picked_seed, picked_tier, picked_reason, picked_crop = _pick_next_long_seed_slot(
            ctx,
            budget_s=budget_s,
            long_rem_oasis=long_rem_oasis,
            req_known_dur=req_known_dur,
        )
        if picked_seed is None or picked_tier is None:
            break

        ctx.add_queued(picked_seed, picked_tier, picked_reason)
        long_planned_slots += 1
        if long_rem_oasis is not None:
            long_rem_oasis = max(0, long_rem_oasis - ctx.oasis_unit_cost(picked_seed))
        if picked_crop is not None:
            ctx.fed_by_crop[picked_crop] = ctx.fed_by_crop.get(picked_crop, 0) + 1
        ctx.occupied_slots += 1

        if ctx.cap_enabled:
            dur = ctx.known_durs.get(picked_seed)
            if dur is None:
                # 未知耗时槽（如空厂第 1 槽）排入 1 件即停，不再堆叠后续槽
                break
            ctx.accumulated_s += dur
            if ctx.accumulated_s >= ctx.threshold_s - 1e-9:
                break


def _plan_phase3_idle_instant_seeds(ctx: _SeedPlanningState) -> None:
    """阶段 3：空队列空闲秒产（预留刚性长耗时种子绿洲原种后不受 6 槽截断全补满）。"""
    if not (ctx.queue_is_empty and ctx.instant_set):
        return
    rigid_long_oasis = sum(
        ctx.oasis_unit_cost(seed) * qty
        for (seed, tier), qty in ctx.queued_qty.items()
        if tier == "rigid"
    )
    idle_oasis_budget: int | None = (
        max(0, ctx.rem_oasis - rigid_long_oasis) if ctx.rem_oasis is not None else None
    )

    # 第二层空闲秒产（农田喂田缺种）
    if ctx.seed_on_demand_enabled and ctx.idle_gaps:
        inst_feed_gaps = sorted(
            (
                gap
                for gap in ctx.idle_gaps.values()
                if gap.seed_item in ctx.instant_set and gap.seed_item in ctx.unlocked_set
            ),
            key=lambda gap: (ctx.crop_total.get(gap.crop, 0), gap.crop),
        )
        for gap in inst_feed_gaps:
            seed = gap.seed_item
            cur = ctx.current_total(seed)
            need = min(max(0, gap.plots_needed - cur), max(0, ctx.cap - cur))
            if need <= 0:
                continue
            unit_cost = ctx.oasis_unit_cost(seed)
            if idle_oasis_budget is not None and unit_cost > 0:
                need = min(need, idle_oasis_budget // unit_cost)
                if need <= 0:
                    continue
                idle_oasis_budget -= need * unit_cost
            ctx.add_idle_instant(seed, need, "farm_feed", "农田喂田缺种秒产补齐")

    # 第三层空闲秒产（全品类按精确有理数相对水位拉齐，不受 6 槽截断全补满）
    inst_tier3_seeds = [
        seed
        for seed in ctx.unlocked
        if seed in ctx.instant_set
        and ctx.tier3_target(seed) > 0
        and ctx.current_total(seed) < min(ctx.tier3_target(seed), ctx.cap)
    ]
    if not inst_tier3_seeds:
        return

    total_full_cost = sum(
        ctx.oasis_unit_cost(s)
        * max(0, min(ctx.tier3_target(s), ctx.cap) - ctx.current_total(s))
        for s in inst_tier3_seeds
    )
    if idle_oasis_budget is None or idle_oasis_budget >= total_full_cost:
        ordered_inst_t3 = sorted(
            inst_tier3_seeds,
            key=lambda s: ctx.tier3_sort_key(s, ctx.tier3_target(s)),
        )
        for seed in ordered_inst_t3:
            target = min(ctx.tier3_target(seed), ctx.cap)
            need = max(0, target - ctx.current_total(seed))
            if need > 0:
                ctx.add_idle_instant(seed, need, "full_restock", "全品类秒产种子原地补满")
                if idle_oasis_budget is not None:
                    idle_oasis_budget = max(
                        0, idle_oasis_budget - need * ctx.oasis_unit_cost(seed)
                    )
        return

    # 绿洲原种不足以把全部空闲秒产补满：按相对水位逐颗拉齐直至预算耗尽
    while True:
        affordable = [
            (s, ctx.tier3_target(s), ctx.oasis_unit_cost(s))
            for s in inst_tier3_seeds
            if ctx.current_total(s) < min(ctx.tier3_target(s), ctx.cap)
            and (
                ctx.oasis_unit_cost(s) <= 0
                or ctx.oasis_unit_cost(s) <= idle_oasis_budget
            )
        ]
        if not affordable:
            break
        best_s, _best_t, best_cost = min(
            affordable,
            key=lambda item: ctx.tier3_sort_key(item[0], item[1]),
        )
        ctx.add_idle_instant(best_s, 1, "full_restock", "全品类秒产种子原地补满")
        if best_cost > 0:
            idle_oasis_budget -= best_cost


def _assemble_seed_factory_plan(ctx: _SeedPlanningState) -> SeedFactoryPlan:
    """按「空队列刚性秒产 → 空队列受预算保护空闲秒产 → 长耗时入队条目」顺位组装计划。"""
    entries: list[SeedFactoryPlanEntry] = []
    for seed in ctx.rigid_inst_order:
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=ctx.rigid_inst_qty[seed],
                tier="rigid",
                reason="外部消费请求刚性缺口秒产种子",
                is_instant=True,
                target_stock=ctx.rigid_inst_target.get(seed),
            )
        )
    for key in ctx.idle_inst_order:
        seed, tier = key
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=ctx.idle_inst_qty[key],
                tier=tier,
                reason=ctx.idle_inst_reason[key],
                is_instant=True,
                target_stock=ctx.idle_inst_target.get(key),
            )
        )
    for key in ctx.queued_order:
        seed, tier = key
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=ctx.queued_qty[key],
                tier=tier,
                reason=ctx.queued_reason[key],
                is_instant=False,
                target_stock=ctx.queued_target.get(key),
            )
        )
    return SeedFactoryPlan(
        entries=tuple(entries),
        mode=ctx.sf.mode,
        target_cap=ctx.cap,
    )


def plan_seed_factory_three_tier(
    projection: SchedulingProjection | SchedulingProjectionLike,
    *,
    seed_inventory: Mapping[str, int] | None = None,
    seed_in_production: Mapping[str, int] | None = None,
    rigid_farm_seed_demands: Mapping[str, int] | None = None,
    rigid_factory_seed_gaps: Mapping[str, int] | None = None,
    idle_farm_crop_gaps: Mapping[str, CropNetGap] | None = None,
    crop_stock_total: Mapping[str, int] | None = None,
    unlocked_seeds: Collection[str] | None = None,
    stock_cap: int | None = None,
    item_best_source_rank: Mapping[str, int] | None = None,
    max_queue_slots: int = DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
    instant_seeds: Collection[str] = (),
    is_queue_empty: bool | None = None,
    available_oasis: int | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
    daily_known_durations_s: Mapping[str, float] | None = None,
    max_batch_seconds: float | None = None,
    initial_occupied_slots: int = 0,
    initial_accumulated_s: float = 0.0,
    initial_has_unknown_slot: bool = False,
) -> SeedFactoryPlan:
    """按三层优先级生成选种厂排产清单（空队列秒产全补满 + 长耗时可选 `<= 5 分钟` 封顶）。"""
    ctx = _init_planning_state(
        projection,
        seed_inventory=seed_inventory,
        seed_in_production=seed_in_production,
        rigid_farm_seed_demands=rigid_farm_seed_demands,
        rigid_factory_seed_gaps=rigid_factory_seed_gaps,
        idle_farm_crop_gaps=idle_farm_crop_gaps,
        crop_stock_total=crop_stock_total,
        unlocked_seeds=unlocked_seeds,
        stock_cap=stock_cap,
        item_best_source_rank=item_best_source_rank,
        max_queue_slots=max_queue_slots,
        instant_seeds=instant_seeds,
        is_queue_empty=is_queue_empty,
        available_oasis=available_oasis,
        recipes=recipes,
        daily_known_durations_s=daily_known_durations_s,
        max_batch_seconds=max_batch_seconds,
        initial_occupied_slots=initial_occupied_slots,
        initial_accumulated_s=initial_accumulated_s,
        initial_has_unknown_slot=initial_has_unknown_slot,
    )
    _plan_phase1_rigid_instant_seeds(ctx)
    _plan_phase2_queued_long_seeds(ctx)
    _plan_phase3_idle_instant_seeds(ctx)
    return _assemble_seed_factory_plan(ctx)


__all__ = [
    "DEFAULT_SEED_FACTORY_QUEUE_CAPACITY",
    "SeedFactoryPlan",
    "SeedFactoryPlanEntry",
    "SeedFactoryTier",
    "plan_seed_factory_three_tier",
]
