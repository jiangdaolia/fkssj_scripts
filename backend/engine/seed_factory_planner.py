"""选种厂三层产能分配纯领域规划器（ADR-0017 / ADR-0024 / ADR-0026 / 工单 #127 / #191）。

职责边界：
- 零截帧、零点击、零 capabilities 静态表依赖的确定性纯算账模块，供 `island.factory:produce`
  选种厂专属排产分支（`factory_unified/special_buildings.py`）与 0 点击跳过门禁（`skip_gate.py`）同源复用。
- 空队列（含 `< 5 秒` 判空清空）已知秒产种子不受 `DEFAULT_SEED_FACTORY_QUEUE_CAPACITY = 6` 截断，
  在严格预留刚性长耗时种子所需绿洲原种后一次性补满至生效目标水位。
- 长耗时种子在传入已知有效耗时或 `max_batch_seconds` 时遵循 ADR-0024 `<= 5 分钟` 封顶：
  空厂第 1 槽无时长上限（单件 `> 5 分钟` 仅排 1 件即停），第 2~6 槽与短剩余（`< 5 分钟`）非空厂空槽
  仅挑选 `累计总时长 + 单件耗时 <= 5 分钟` 的已知短耗时种子，已有队列 `>= 5 分钟` 或含未知耗时槽时不续排。
- 三层排产优先级：
    第一层（刚性请求）：外部消费请求经四层 DAG 拆解后急缺的**作物种子**，按最高消费来源顺位排序；
    第二层（农田喂田）：`idle_farm_crop_gaps` 中尚有未达标**农作物**待播、且手头可用**作物种子**
      不足以覆盖待播块数的品种，按**农作物**总存量（库存 + 在田生长）从低到高均衡补齐；
    第三层（全品类种子囤满）：其余已解锁**作物种子**按精确有理数相对水位
      `Fraction(current_total, max(1, target))` 升序拉齐（同相对水位按 `current_total` 升序、
      配置顺序与种子名破平）。
- 双态原种保护：选种厂移出 `disabledFactories` 时以 `min(keepStock, stockCap)` 全品类补满；
  留禁时严格保护**绿洲原种**，仅在开启缺种借用或逐种 `seedRestock` / `seedStock` 水位时按配置排产。
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Collection, Literal, Mapping

from backend.engine.factory_progress_ledger import DEFAULT_MIN_BATCH_DURATION_S
from backend.engine.recipe_dag import (
    CANONICAL_SEED_ITEMS,
    CropNetGap,
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    strip_seed_suffix,
)

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection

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


def plan_seed_factory_three_tier(
    projection: "SchedulingProjection",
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
    sf = projection.factory.seed_factory
    inv = {str(k).strip(): max(0, int(v)) for k, v in (seed_inventory or {}).items()}
    in_prod = {
        str(k).strip(): max(0, int(v)) for k, v in (seed_in_production or {}).items()
    }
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
    idle_gaps = {
        str(k).strip(): gap
        for k, gap in (idle_farm_crop_gaps or {}).items()
        if gap.plots_needed > 0 and str(gap.seed_item or "").strip()
    }
    crop_total = {
        str(k).strip(): max(0, int(v)) for k, v in (crop_stock_total or {}).items()
    }
    unlocked: tuple[str, ...] = tuple(
        str(s).strip()
        for s in (unlocked_seeds if unlocked_seeds is not None else CANONICAL_SEED_ITEMS)
        if str(s).strip()
    )
    unlocked_set = frozenset(unlocked)
    cap = max(1, int(stock_cap if stock_cap is not None else projection.native_stock_cap))
    max_slots = max(0, int(max_queue_slots))
    rank_lookup = {
        str(k).strip(): int(v) for k, v in (item_best_source_rank or {}).items()
    }
    instant_set = frozenset(str(s).strip() for s in instant_seeds if str(s).strip())
    occupied_slots = max(0, int(initial_occupied_slots))
    queue_is_empty = (occupied_slots == 0) if is_queue_empty is None else bool(is_queue_empty)
    cap_enabled = (max_batch_seconds is not None) or (daily_known_durations_s is not None)
    threshold_s = max(
        0.0,
        float(
            max_batch_seconds
            if max_batch_seconds is not None
            else DEFAULT_MIN_BATCH_DURATION_S
        ),
    )
    accumulated_s = max(0.0, float(initial_accumulated_s))
    has_initial_unknown = bool(initial_has_unknown_slot) and occupied_slots > 0
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    known_durs: dict[str, float] = {}
    if daily_known_durations_s is not None:
        for k, v in daily_known_durations_s.items():
            name = str(k).strip()
            if name and v is not None and float(v) > 0.0:
                known_durs[name] = float(v)
    rem_oasis: int | None = max(0, int(available_oasis)) if available_oasis is not None else None

    planned: dict[str, int] = {}
    rigid_planned: dict[str, int] = {}
    fed_by_crop: dict[str, int] = {}

    def _oasis_unit_cost(seed: str) -> int:
        node = catalog.get(seed)
        if node is None:
            return 0
        for ing_name, req_qty in node.ingredients:
            if ing_name == "绿洲原种" and req_qty > 0:
                return int(req_qty)
        return 0

    def _current_total(seed: str) -> int:
        return inv.get(seed, 0) + in_prod.get(seed, 0) + planned.get(seed, 0)

    seed_target_map = sf.seed_stock_target_map

    def _tier3_target(seed: str) -> int:
        if sf.mode == "regular_restock":
            if not sf.regular_cap_restock_enabled:
                return 0
            configured_keep = max(
                sf.effective_regular_keep_stock,
                int(projection.factory.configured_keep_stock),
            )
            return min(max(0, configured_keep), cap)
        target = 0
        if sf.per_seed_restock_enabled:
            target = max(target, min(seed_target_map.get(seed, 0), cap))
        if sf.farm_on_demand_seed_enabled and seed in farm_demands:
            target = max(
                target,
                min(cap, max(0, farm_demands.get(seed, 0)) + sf.seed_stock_min),
            )
        return target

    def _tier3_sort_key(seed: str, target: int) -> tuple[Fraction, int, int, str]:
        cur = _current_total(seed)
        return (
            Fraction(cur, max(1, target)),
            cur,
            CANONICAL_SEED_ITEMS.index(seed) if seed in CANONICAL_SEED_ITEMS else 999,
            seed,
        )

    # 缺种借用或常规补满开启时才允许把农田刚性缺口折算为选种厂排产需求（保护绿洲原种）
    seed_on_demand_enabled = (
        sf.farm_on_demand_seed_enabled or sf.regular_cap_restock_enabled
    )

    rigid_seeds = set(farm_demands.keys()) | set(factory_gaps.keys())
    ordered_rigid = sorted(
        rigid_seeds,
        key=lambda s: (
            rank_lookup.get(s, rank_lookup.get(strip_seed_suffix(s), 999_999)),
            s,
        ),
    )

    # ------------------------------------------------------------------
    # 阶段 1：空队列刚性秒产（不受 6 槽截断，零占槽即时出货）
    # ------------------------------------------------------------------
    rigid_inst_order: list[str] = []
    rigid_inst_qty: dict[str, int] = {}
    rigid_inst_target: dict[str, int] = {}

    if queue_is_empty and seed_on_demand_enabled and instant_set:
        for seed in ordered_rigid:
            if seed not in instant_set or seed not in unlocked_set:
                continue
            cur = _current_total(seed)
            if cur >= cap:
                continue
            farm_net = max(0, farm_demands.get(seed, 0) - cur)
            factory_net = max(0, factory_gaps.get(seed, 0) - rigid_planned.get(seed, 0))
            need = min(max(farm_net, factory_net), cap - cur)
            if need <= 0:
                continue
            unit_cost = _oasis_unit_cost(seed)
            if rem_oasis is not None and unit_cost > 0:
                need = min(need, rem_oasis // unit_cost)
                if need <= 0:
                    continue
                rem_oasis -= need * unit_cost
            if seed not in rigid_inst_qty:
                rigid_inst_order.append(seed)
            rigid_inst_qty[seed] = rigid_inst_qty.get(seed, 0) + need
            planned[seed] = planned.get(seed, 0) + need
            rigid_planned[seed] = rigid_planned.get(seed, 0) + need
            rigid_inst_target[seed] = _current_total(seed)

    # ------------------------------------------------------------------
    # 阶段 2：长耗时队列排产（按三层顺位逐槽分配，开启封顶时严守 <= 5 分钟）
    # ------------------------------------------------------------------
    queued_order: list[tuple[str, SeedFactoryTier]] = []
    queued_qty: dict[tuple[str, SeedFactoryTier], int] = {}
    queued_reason: dict[tuple[str, SeedFactoryTier], str] = {}
    queued_target: dict[tuple[str, SeedFactoryTier], int] = {}
    long_planned_slots = 0

    def _add_queued(seed: str, tier: SeedFactoryTier, reason: str) -> None:
        nonlocal long_planned_slots
        key = (seed, tier)
        if key not in queued_qty:
            queued_order.append(key)
            queued_reason[key] = reason
        queued_qty[key] = queued_qty.get(key, 0) + 1
        planned[seed] = planned.get(seed, 0) + 1
        queued_target[key] = _current_total(seed)
        if tier == "rigid":
            rigid_planned[seed] = rigid_planned.get(seed, 0) + 1
        long_planned_slots += 1

    can_plan_long = max_slots > 0
    if cap_enabled and occupied_slots > 0:
        if has_initial_unknown or accumulated_s >= threshold_s - 1e-9:
            can_plan_long = False

    def _fits_long_slot(
        seed: str,
        slot_budget_s: float | None,
        oasis_left: int | None,
        *,
        require_known_duration: bool = False,
    ) -> bool:
        if seed in instant_set:
            return False
        if oasis_left is not None:
            unit_cost = _oasis_unit_cost(seed)
            if unit_cost > 0 and unit_cost > oasis_left:
                return False
        if slot_budget_s is None:
            if require_known_duration:
                return known_durs.get(seed) is not None
            return True
        dur = known_durs.get(seed)
        return dur is not None and dur <= slot_budget_s + 1e-9

    long_rem_oasis: int | None = rem_oasis
    allow_overshoot_cycle = False
    if unlocked_seeds is not None and len(unlocked_set) == 1:
        only_seed = next(iter(unlocked_set))
        only_seed_node = catalog.get(only_seed)
        allow_overshoot_cycle = (
            only_seed_node is None
            or only_seed_node.unlock_level is None
            or int(only_seed_node.unlock_level) <= 1
        )

    if can_plan_long:
        while long_planned_slots < max_slots:
            if cap_enabled and occupied_slots > 0 and accumulated_s >= threshold_s - 1e-9:
                break
            req_known_dur = cap_enabled and occupied_slots > 0 and allow_overshoot_cycle
            budget_s: float | None = (
                max(0.0, threshold_s - accumulated_s)
                if (cap_enabled and occupied_slots > 0 and not allow_overshoot_cycle)
                else None
            )

            picked_seed: str | None = None
            picked_tier: SeedFactoryTier | None = None
            picked_reason = ""
            picked_crop: str | None = None

            # 第一层（刚性请求）
            if seed_on_demand_enabled:
                for seed in ordered_rigid:
                    if seed not in unlocked_set or not _fits_long_slot(
                        seed,
                        budget_s,
                        long_rem_oasis,
                        require_known_duration=req_known_dur,
                    ):
                        continue
                    cur = _current_total(seed)
                    if cur >= cap:
                        continue
                    farm_net = max(0, farm_demands.get(seed, 0) - cur)
                    factory_net = max(
                        0, factory_gaps.get(seed, 0) - rigid_planned.get(seed, 0)
                    )
                    if max(farm_net, factory_net) > 0:
                        picked_seed = seed
                        picked_tier = "rigid"
                        picked_reason = "外部消费请求刚性缺口种子"
                        break

            # 第二层（农田喂田）
            if picked_seed is None and seed_on_demand_enabled and idle_gaps:
                feed_cands = [
                    gap
                    for gap in idle_gaps.values()
                    if gap.seed_item in unlocked_set
                    and _fits_long_slot(
                        gap.seed_item,
                        budget_s,
                        long_rem_oasis,
                        require_known_duration=req_known_dur,
                    )
                    and _current_total(gap.seed_item) < cap
                    and _current_total(gap.seed_item) < gap.plots_needed
                ]
                if feed_cands:
                    best_gap = min(
                        feed_cands,
                        key=lambda gap: (
                            fed_by_crop.get(gap.crop, 0),
                            crop_total.get(gap.crop, 0),
                            gap.crop,
                        ),
                    )
                    picked_seed = best_gap.seed_item
                    picked_tier = "farm_feed"
                    picked_reason = "农田喂田缺种补齐"
                    picked_crop = best_gap.crop

            # 第三层（全品类种子按精确有理数相对水位升序拉齐）
            if picked_seed is None:
                tier3_cands = [
                    (seed, target)
                    for seed in unlocked
                    if _fits_long_slot(
                        seed,
                        budget_s,
                        long_rem_oasis,
                        require_known_duration=req_known_dur,
                    )
                    and (target := _tier3_target(seed)) > 0
                    and _current_total(seed) < min(target, cap)
                ]
                if tier3_cands:
                    best_seed, _best_target = min(
                        tier3_cands,
                        key=lambda pair: _tier3_sort_key(pair[0], pair[1]),
                    )
                    picked_seed = best_seed
                    picked_tier = "full_restock"
                    picked_reason = "全品类种子均衡囤满"

            if picked_seed is None or picked_tier is None:
                break

            _add_queued(picked_seed, picked_tier, picked_reason)
            if long_rem_oasis is not None:
                long_rem_oasis = max(0, long_rem_oasis - _oasis_unit_cost(picked_seed))
            if picked_crop is not None:
                fed_by_crop[picked_crop] = fed_by_crop.get(picked_crop, 0) + 1
            occupied_slots += 1

            if cap_enabled:
                dur = known_durs.get(picked_seed)
                if dur is None:
                    # 未知耗时槽（如空厂第 1 槽）排入 1 件即停，不再堆叠后续槽
                    break
                accumulated_s += dur
                if accumulated_s >= threshold_s - 1e-9:
                    break

    # ------------------------------------------------------------------
    # 阶段 3：空队列空闲秒产（预留刚性长耗时种子绿洲原种后不受 6 槽截断全补满）
    # ------------------------------------------------------------------
    idle_inst_order: list[tuple[str, SeedFactoryTier]] = []
    idle_inst_qty: dict[tuple[str, SeedFactoryTier], int] = {}
    idle_inst_reason: dict[tuple[str, SeedFactoryTier], str] = {}
    idle_inst_target: dict[tuple[str, SeedFactoryTier], int] = {}

    def _add_idle_inst(seed: str, qty: int, tier: SeedFactoryTier, reason: str) -> None:
        if qty <= 0:
            return
        key = (seed, tier)
        if key not in idle_inst_qty:
            idle_inst_order.append(key)
            idle_inst_reason[key] = reason
        idle_inst_qty[key] = idle_inst_qty.get(key, 0) + qty
        planned[seed] = planned.get(seed, 0) + qty
        idle_inst_target[key] = _current_total(seed)

    if queue_is_empty and instant_set:
        rigid_long_oasis = sum(
            _oasis_unit_cost(seed) * qty
            for (seed, tier), qty in queued_qty.items()
            if tier == "rigid"
        )
        idle_oasis_budget: int | None = (
            max(0, rem_oasis - rigid_long_oasis) if rem_oasis is not None else None
        )

        # 第二层空闲秒产（农田喂田缺种）
        if seed_on_demand_enabled and idle_gaps:
            inst_feed_gaps = sorted(
                (
                    gap
                    for gap in idle_gaps.values()
                    if gap.seed_item in instant_set and gap.seed_item in unlocked_set
                ),
                key=lambda gap: (crop_total.get(gap.crop, 0), gap.crop),
            )
            for gap in inst_feed_gaps:
                seed = gap.seed_item
                cur = _current_total(seed)
                need = min(max(0, gap.plots_needed - cur), max(0, cap - cur))
                if need <= 0:
                    continue
                unit_cost = _oasis_unit_cost(seed)
                if idle_oasis_budget is not None and unit_cost > 0:
                    need = min(need, idle_oasis_budget // unit_cost)
                    if need <= 0:
                        continue
                    idle_oasis_budget -= need * unit_cost
                _add_idle_inst(seed, need, "farm_feed", "农田喂田缺种秒产补齐")

        # 第三层空闲秒产（全品类按精确有理数相对水位拉齐，不受 6 槽截断全补满）
        inst_tier3_seeds = [
            seed
            for seed in unlocked
            if seed in instant_set
            and _tier3_target(seed) > 0
            and _current_total(seed) < min(_tier3_target(seed), cap)
        ]
        if inst_tier3_seeds:
            total_full_cost = sum(
                _oasis_unit_cost(s)
                * max(0, min(_tier3_target(s), cap) - _current_total(s))
                for s in inst_tier3_seeds
            )
            if idle_oasis_budget is None or idle_oasis_budget >= total_full_cost:
                ordered_inst_t3 = sorted(
                    inst_tier3_seeds,
                    key=lambda s: _tier3_sort_key(s, _tier3_target(s)),
                )
                for seed in ordered_inst_t3:
                    target = min(_tier3_target(seed), cap)
                    need = max(0, target - _current_total(seed))
                    if need > 0:
                        _add_idle_inst(seed, need, "full_restock", "全品类秒产种子原地补满")
                        if idle_oasis_budget is not None:
                            idle_oasis_budget = max(
                                0, idle_oasis_budget - need * _oasis_unit_cost(seed)
                            )
            else:
                # 绿洲原种不足以把全部空闲秒产补满：按相对水位逐颗拉齐直至预算耗尽
                while True:
                    affordable = [
                        (s, _tier3_target(s), _oasis_unit_cost(s))
                        for s in inst_tier3_seeds
                        if _current_total(s) < min(_tier3_target(s), cap)
                        and (
                            _oasis_unit_cost(s) <= 0
                            or _oasis_unit_cost(s) <= idle_oasis_budget
                        )
                    ]
                    if not affordable:
                        break
                    best_s, _best_t, best_cost = min(
                        affordable,
                        key=lambda item: _tier3_sort_key(item[0], item[1]),
                    )
                    _add_idle_inst(best_s, 1, "full_restock", "全品类秒产种子原地补满")
                    if best_cost > 0:
                        idle_oasis_budget -= best_cost

    # 最终执行顺位：空队列刚性秒产 -> 空队列受预算保护的空闲秒产 -> 长耗时入队条目
    entries: list[SeedFactoryPlanEntry] = []
    for seed in rigid_inst_order:
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=rigid_inst_qty[seed],
                tier="rigid",
                reason="外部消费请求刚性缺口秒产种子",
                is_instant=True,
                target_stock=rigid_inst_target.get(seed),
            )
        )
    for key in idle_inst_order:
        seed, tier = key
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=idle_inst_qty[key],
                tier=tier,
                reason=idle_inst_reason[key],
                is_instant=True,
                target_stock=idle_inst_target.get(key),
            )
        )
    for key in queued_order:
        seed, tier = key
        entries.append(
            SeedFactoryPlanEntry(
                seed=seed,
                quantity=queued_qty[key],
                tier=tier,
                reason=queued_reason[key],
                is_instant=False,
                target_stock=queued_target.get(key),
            )
        )

    return SeedFactoryPlan(
        entries=tuple(entries),
        mode=sf.mode,
        target_cap=cap,
    )


__all__ = [
    "DEFAULT_SEED_FACTORY_QUEUE_CAPACITY",
    "SeedFactoryPlan",
    "SeedFactoryPlanEntry",
    "SeedFactoryTier",
    "plan_seed_factory_three_tier",
]
