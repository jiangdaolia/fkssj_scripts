"""选种厂三层规划与队列执行器（L8）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    DEFAULT_MIN_BATCH_DURATION_S,
    compute_effective_item_duration_s,
    needs_daily_slot1_duration_refresh,
)
from backend.engine.modules.island.factory.click_ops import _click_and_probe_slot1_unknown
from backend.engine.modules.island.factory.layout import (
    DEFAULT_FACTORY_QUEUE_CAPACITY,
    DEFAULT_INSTANT_VERIFY_MAX_ROUNDS,
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
)
from backend.engine.modules.island.factory.ledger_sync import (
    _compute_max_affordable_fac,
    _deduct_ingredients_fac,
    _enrich_instant_items_from_daily_fac,
    _has_ingredients_fac,
    _resolve_effective_instant_items,
    _resolve_projection_fac,
    extract_order_demands_and_priorities,
    sync_free_stock_delta_to_raw,
)
from backend.engine.modules.island.factory.navigation import _select_recipe_slot_fac
from backend.engine.modules.island.factory.produce_ops import (
    _batch_instant_craft_in_place_fac,
    _try_click_produce_once_fac,
)
from backend.engine.modules.island.factory.stock_scan import read_detail_card_snapshot
from backend.engine.modules.island.factory.vision import (
    ordered_recipes_for_building,
    resolve_recipe_slot_index,
)
from backend.engine.pipeline_types import FixedReductionCalibration
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    RecipeNode,
    compute_idle_farm_crop_gaps,
)
from backend.engine.seed_factory_planner import (
    DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
    SeedFactoryPlan,
    plan_seed_factory_three_tier,
)
from backend.engine.shared.vision_io import (
    capture_frame,
)


def _resolve_seed_stock_cap_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> int | None:
    """读取工厂快照实测采得的选种厂动态库存上限（未观测时返回 None）。"""
    sources: list[Mapping[str, object]] = []
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping):
            sources.append(raw)
    out = ctx.get_module_output("island.factory:produce")
    if isinstance(out, Mapping):
        sources.append(out)
    for src in sources:
        direct = src.get("seed_stock_cap")
        if isinstance(direct, int) and direct > 0:
            return direct
        caps_map = src.get("stock_cap_by_building")
        if isinstance(caps_map, Mapping):
            val = caps_map.get("选种厂")
            if isinstance(val, int) and val > 0:
                return val
        facs = src.get("factories")
        if isinstance(facs, Mapping):
            sf_snap = facs.get("选种厂")
            cap = getattr(sf_snap, "stock_cap", None)
            if isinstance(cap, int) and cap > 0:
                return cap
    return None


def _resolve_farm_red_full_crops_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> frozenset[str]:
    """读取同波次 `island.farm:plots` 前置事实中命中左上角红条满仓的农作物品种。"""
    farm_snap: object = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        farm_snap = ctx.fact_store.get_value("island.farm:plots")
    if farm_snap is None:
        farm_snap = ctx.get_module_output("island.farm:harvest")
    flags = getattr(farm_snap, "crop_full_flags", None)
    if isinstance(flags, Mapping):
        return frozenset(
            str(k).strip() for k, v in flags.items() if v and str(k).strip()
        )
    return frozenset()


def _resolve_seed_known_durations_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    state: AccountFactoryProgressState | None,
    unlocked_seeds: Collection[str] | None,
    instant_seeds: Collection[str],
) -> dict[str, float]:
    """解析选种厂各非秒产种子的已知/有效单件耗时（优先实测有效耗时，其次当日减时/配方原始耗时）。"""
    inst_set = {str(s).strip() for s in instant_seeds if str(s).strip()}
    fact_red_s = 0.0
    if getattr(ctx, "fact_store", None) is not None and hasattr(
        ctx.fact_store, "get_value"
    ):
        raw_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
        if isinstance(raw_cal, FixedReductionCalibration):
            fact_red_s = max(0.0, float(raw_cal.total_fixed_reduction_secs))
        elif isinstance(raw_cal, Mapping):
            fact_red_s = max(
                0.0,
                float(
                    raw_cal.get(
                        "total_fixed_reduction_secs",
                        raw_cal.get(
                            "totalFixedReductionSecs",
                            raw_cal.get(
                                "fixedReductionSeconds", raw_cal.get("seconds", 0)
                            ),
                        ),
                    )
                    or 0
                ),
            )

    candidates: set[str] = {
        name
        for name, node in ctx.recipes.items()
        if node.category == "crafted" and node.building_official == "选种厂"
    }
    if unlocked_seeds:
        candidates.update(str(s).strip() for s in unlocked_seeds if str(s).strip())

    known: dict[str, float] = {}
    for seed in candidates:
        if seed in inst_set:
            continue
        if state is not None:
            obs = state.daily.observed_effective_durations_s.get(seed)
            if obs is not None and float(obs) > 0.0:
                known[seed] = float(obs)
                continue
            eff = compute_effective_item_duration_s(
                seed, state.daily, recipes=ctx.recipes
            )
            if eff is not None:
                if state.daily.fixed_reduction_secs <= 0.0 and fact_red_s > 0.0:
                    eff = max(0.0, eff - fact_red_s)
                if eff > 0.0:
                    known[seed] = float(eff)
                continue
        node = ctx.recipes.get(seed)
        if (
            node is not None
            and node.duration_seconds is not None
            and node.duration_seconds > 0
        ):
            eff_fb = max(0.0, float(node.duration_seconds) - fact_red_s)
            if eff_fb > 0.0:
                known[seed] = eff_fb
    return known


def build_seed_factory_three_tier_plan(
    ctx: TaskExecutionContext | CycleContext,
    *,
    seed_stock: Mapping[str, int],
    seed_in_production: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    factory_seed_gaps: Mapping[str, int],
    unlocked_seeds: Collection[str] | None,
    stock_cap: int | None = None,
    full_crops: Collection[str] | None = None,
    item_best_source_rank: Mapping[str, int] | None = None,
    demand_rows: Sequence[Any] | None = None,
    max_queue_slots: int = DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
    instant_seeds: Collection[str] | None = None,
    is_queue_empty: bool | None = None,
    available_oasis: int | None = None,
    daily_known_durations_s: Mapping[str, float] | None = None,
    max_batch_seconds: float | None = DEFAULT_MIN_BATCH_DURATION_S,
    initial_occupied_slots: int = 0,
    initial_accumulated_s: float = 0.0,
    initial_has_unknown_slot: bool = False,
) -> SeedFactoryPlan:
    """公共单源选种厂三层规划入参构造（供 `island.factory:produce` 与 `skip_gate` 共用）。

    自动同步实测动态 `seed_stock_cap`、优先从模块需求表提取种子优先级顺位，
    合并同波次农田红条满仓品种，并接入空队列秒产全补满与 ADR-0024 `<= 5 分钟` 封顶契约。
    """
    proj = _resolve_projection_fac(ctx)
    live_seed_cap: int | None = (
        int(stock_cap) if (stock_cap is not None and int(stock_cap) > 0) else None
    )
    if live_seed_cap is None:
        live_seed_cap = _resolve_seed_stock_cap_fac(ctx)
    if live_seed_cap is None and ctx.ledger is not None:
        ledger_cap = getattr(ctx.ledger, "seed_stock_cap", None)
        if isinstance(ledger_cap, int) and ledger_cap > 0:
            live_seed_cap = ledger_cap

    if (
        live_seed_cap is not None
        and live_seed_cap > 0
        and ctx.ledger is not None
        and hasattr(ctx.ledger, "set_seed_stock_cap")
        and getattr(ctx.ledger, "seed_stock_cap", None) != live_seed_cap
    ):
        ctx.ledger.set_seed_stock_cap(live_seed_cap)

    effective_cap = (
        live_seed_cap
        if (live_seed_cap is not None and live_seed_cap > 0)
        else proj.native_stock_cap
    )
    full_crop_set = set(_resolve_farm_red_full_crops_fac(ctx))
    if full_crops:
        full_crop_set.update(str(c).strip() for c in full_crops if str(c).strip())

    item_rank: dict[str, int] = (
        {str(k): int(v) for k, v in item_best_source_rank.items()}
        if item_best_source_rank is not None
        else {}
    )
    if not item_rank:

        _, derived_rank, _ = extract_order_demands_and_priorities(
            ctx,
            raw_inventory=seed_stock,
            in_progress_by_item=seed_in_production,
            demand_rows=demand_rows,
        )
        item_rank = derived_rank

    idle_gaps: dict[str, Any] = {}
    if proj.farm.enabled and proj.farm.planting_enabled:
        idle_stock: dict[str, int] = (
            dict(ctx.ledger.stock) if ctx.ledger is not None else {}
        )
        for k, v in seed_stock.items():
            idle_stock[str(k)] = max(0, int(v))
        idle_in_prod: dict[str, int] = (
            dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
        )
        for k, v in seed_in_production.items():
            idle_in_prod[str(k)] = max(0, int(v))
        computed_idle = compute_idle_farm_crop_gaps(
            proj,
            ctx.recipes,
            idle_stock,
            idle_in_prod,
            seed_stock_cap=effective_cap,
        )
        idle_gaps = {
            crop_name: gap
            for crop_name, gap in computed_idle.items()
            if crop_name not in full_crop_set
        }

    crop_total: dict[str, int] = {}
    if ctx.ledger is not None:
        for crop in CANONICAL_CROP_ORDER:
            crop_total[crop] = ctx.ledger.stock.get(
                crop, 0
            ) + ctx.ledger.in_progress.get(crop, 0)
    else:
        for crop in CANONICAL_CROP_ORDER:
            crop_total[crop] = seed_stock.get(crop, 0) + seed_in_production.get(crop, 0)

    prog_state = resolve_factory_progress_state(ctx)
    if instant_seeds is None:
        _, _, eff_inst_set = _resolve_effective_instant_items(ctx)
        _enrich_instant_items_from_daily_fac(ctx, prog_state, eff_inst_set)
        eff_inst_coll: Collection[str] = eff_inst_set
    else:
        eff_inst_coll = instant_seeds

    known_durs = (
        daily_known_durations_s
        if daily_known_durations_s is not None
        else _resolve_seed_known_durations_fac(
            ctx,
            state=prog_state,
            unlocked_seeds=unlocked_seeds,
            instant_seeds=eff_inst_coll,
        )
    )
    eff_oasis: int | None = available_oasis
    if eff_oasis is None and "绿洲原种" in seed_stock:
        eff_oasis = max(0, int(seed_stock["绿洲原种"]))

    return plan_seed_factory_three_tier(
        proj,
        seed_inventory=seed_stock,
        seed_in_production=seed_in_production,
        rigid_farm_seed_demands=farm_seed_demands,
        rigid_factory_seed_gaps=factory_seed_gaps,
        idle_farm_crop_gaps=idle_gaps,
        crop_stock_total=crop_total,
        unlocked_seeds=unlocked_seeds,
        stock_cap=effective_cap,
        item_best_source_rank=item_rank,
        max_queue_slots=max_queue_slots,
        instant_seeds=eff_inst_coll,
        is_queue_empty=is_queue_empty,
        available_oasis=eff_oasis,
        recipes=ctx.recipes,
        daily_known_durations_s=known_durs,
        max_batch_seconds=max_batch_seconds,
        initial_occupied_slots=initial_occupied_slots,
        initial_accumulated_s=initial_accumulated_s,
        initial_has_unknown_slot=initial_has_unknown_slot,
    )


def _plan_seed_factory_three_tier_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    working_stock: Mapping[str, int],
    working_in_progress: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    factory_seed_gaps: Mapping[str, int],
    unlocked_seeds: Collection[str] | None,
) -> SeedFactoryPlan:
    """兼容旧内部调用名，直接委托至公共单源 `build_seed_factory_three_tier_plan`。"""
    return build_seed_factory_three_tier_plan(
        ctx,
        seed_stock=working_stock,
        seed_in_production=working_in_progress,
        farm_seed_demands=farm_seed_demands,
        factory_seed_gaps=factory_seed_gaps,
        unlocked_seeds=unlocked_seeds,
    )


@dataclass
class SeedFactoryQueueExecutionResult:
    """选种厂三层规划公共入队执行结果（供集成态 produce 与单座直连态共享）。"""

    free_slots_after: int
    queued_total: dict[str, int] = field(default_factory=dict)
    instant_mandatory_crafted: dict[str, int] = field(default_factory=dict)
    instant_idle_crafted: dict[str, int] = field(default_factory=dict)
    long_mandatory_queued: dict[str, int] = field(default_factory=dict)
    long_idle_queued: dict[str, int] = field(default_factory=dict)
    newly_observed_instant_items: tuple[str, ...] = ()
    shortage_modal_dismissed: int = 0
    stock_capped_items: frozenset[str] = field(default_factory=frozenset)
    long_queued_items: frozenset[str] = field(default_factory=frozenset)
    consecutive_no_change: int = 0
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    queue_full_hit: bool = False
    preempted: bool = False
    last_selected_item: str | None = None
    queued_slot_sequence: tuple[str, ...] = ()
    slot1_remaining_s: float | None = None
    slot1_probed_unit_duration_s: float | None = None


def execute_seed_factory_three_tier_plan(
    ctx: TaskExecutionContext | CycleContext,
    *,
    plan: SeedFactoryPlan,
    free_slots: int,
    working_stock: dict[str, int],
    working_in_progress: dict[str, int],
    action_evidences: list[ActionEvidence],
    allow_idle: bool = True,
    effective_instant_items: set[str] | None = None,
    prior_observed_instant: Collection[str] = (),
    live_calibrated_items: set[str] | None = None,
    remaining_long_gaps: dict[str, int] | None = None,
    remaining_instant_gaps: dict[str, int] | None = None,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    consecutive_no_change: int = 0,
    max_consecutive_no_change: int = DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
    initial_selected_item: str | None = None,
    claim_bubble_on_instant: bool = True,
    raw_inventory: dict[str, int] | None = None,
    reserved_inventory: Mapping[str, int] | None = None,
    progress_state: AccountFactoryProgressState | None = None,
    free_slots_by_building: dict[str, int] | None = None,
    slot1_blocked_buildings: set[str] | None = None,
    navigator: Any = None,
    max_batch_seconds: float | None = None,
) -> SeedFactoryQueueExecutionResult:
    """公共单源选种厂三层入队执行核心。

    统一以下关键语义：
    1. 空队列已知秒产优先原地全补满（复用常规厂定拍稳点 + 有界 OCR 复核闭环，0 途中气泡点击；
       无详情卡或轻量离线单测安全回退单次点击），严格预留刚性长耗时种子绿洲原种预算；
    2. 高耗品种绿洲原种不足时仅跳过当前品种（`continue`），绝不 `break` 整条计划错杀后续低耗品种；
    3. 统一启用 `no_change_limit_hit` 防空转保护，并统一采用物理总库存与按模块需求表品名级礼让口径；
    4. 同步扣减 `remaining_instant_gaps` / `remaining_long_gaps` 使 `pending_unmet_gaps` 准确无失真。
    """

    eff_batch_cap_s = (
        max(1.0, float(max_batch_seconds))
        if max_batch_seconds is not None
        else float(_resolve_projection_fac(ctx).factory.cycle_seconds)
    )
    eff_instant = (
        effective_instant_items
        if effective_instant_items is not None
        else _resolve_effective_instant_items(ctx)[2]
    )
    prior_obs_set = set(prior_observed_instant)
    bldg_ordered = (
        list(ordered_recipes)
        if ordered_recipes is not None
        else ordered_recipes_for_building(ctx.recipes, "选种厂")
    )
    bldg_scroll = scroll_state if scroll_state is not None else {"row3": False}
    rem_slots = max(0, int(free_slots))
    cur_no_change = max(0, int(consecutive_no_change))
    no_change_cap = max(1, int(max_consecutive_no_change))
    # ADR-0027 已废除数字库存预留扣减；保留 `reserved_inventory` 可选入参仅作向后兼容签名
    _ = reserved_inventory
    local_cal_set = (
        live_calibrated_items if live_calibrated_items is not None else set()
    )

    queued_total: dict[str, int] = {}
    queued_slot_seq: list[str] = []
    inst_mandatory: dict[str, int] = {}
    inst_idle: dict[str, int] = {}
    long_mandatory: dict[str, int] = {}
    long_idle: dict[str, int] = {}
    newly_obs: list[str] = []
    shortage_dismissed = 0
    stock_capped: set[str] = set()
    long_queued_items: set[str] = set()
    total_no_change_attempts = 0
    no_change_limit_hit = False
    queue_full_hit = False
    preempted = False

    def _deduct_remaining_gaps(seed_item: str, amount: int) -> None:
        rem = max(0, int(amount))
        if rem <= 0:
            return
        if remaining_instant_gaps is not None and seed_item in remaining_instant_gaps:
            cur_g = max(0, int(remaining_instant_gaps.get(seed_item, 0)))
            take = min(cur_g, rem)
            remaining_instant_gaps[seed_item] = max(0, cur_g - take)
            rem -= take
        if (
            rem > 0
            and remaining_long_gaps is not None
            and seed_item in remaining_long_gaps
        ):
            cur_g = max(0, int(remaining_long_gaps.get(seed_item, 0)))
            remaining_long_gaps[seed_item] = max(0, cur_g - rem)

    def _oasis_cost(seed_name: str, qty: int) -> int:
        rnode = ctx.recipes.get(seed_name)
        if rnode is None:
            return 0
        return int(dict(rnode.ingredients).get("绿洲原种", 0)) * int(qty)

    def _sync_free_from_raw(keys: Collection[str]) -> None:
        if raw_inventory is None:
            return
        for k in keys:
            if k in raw_inventory:
                working_stock[k] = max(0, int(raw_inventory.get(k, 0)))

    def _is_entry_instant(entry_obj: Any) -> bool:
        return bool(getattr(entry_obj, "is_instant", False)) or (
            entry_obj.seed in eff_instant
        )

    # 空队列时：先刚性秒产 -> 再受刚性长耗时绿洲原种预算保护的空闲秒产 -> 再排长耗时种子；
    # 非空队列时：绝不往队尾塞入空队列秒产，仅执行剩余长耗时条目。
    rigid_long_oasis = 0
    if rem_slots >= DEFAULT_FACTORY_QUEUE_CAPACITY:
        rigid_inst = [
            e for e in plan.entries if e.tier == "rigid" and _is_entry_instant(e)
        ]
        idle_inst = [
            e for e in plan.entries if e.tier != "rigid" and _is_entry_instant(e)
        ]
        non_inst = [e for e in plan.entries if not _is_entry_instant(e)]
        rigid_long_oasis = sum(
            _oasis_cost(e.seed, e.quantity) for e in non_inst if e.tier == "rigid"
        )
        ordered_entries = rigid_inst + idle_inst + non_inst
    else:
        ordered_entries = [
            e for e in plan.entries if not bool(getattr(e, "is_instant", False))
        ]

    last_selected_item: str | None = initial_selected_item
    instant_queue_blocked = False
    slot1_remaining_s_out: float | None = None
    slot1_probed_unit_duration_s_out: float | None = None
    probed_accumulated_s: float | None = None
    long_batch_cap_reached = False
    promoted_slot1_instant = False
    can_try_batch_instant = (
        getattr(ctx, "ports", None) is not None
        and getattr(_try_click_produce_once_fac, "__qualname__", "")
        == "_try_click_produce_once_fac"
    )

    for entry in ordered_entries:
        if preempted or no_change_limit_hit or queue_full_hit or promoted_slot1_instant:
            break
        if (not allow_idle) and entry.tier != "rigid":
            continue
        node = ctx.recipes.get(entry.seed)
        if node is None:
            continue

        is_now_instant = _is_entry_instant(entry)
        if is_now_instant and instant_queue_blocked:
            continue

        oasis_reserve_for_entry = (
            rigid_long_oasis if (is_now_instant and entry.tier != "rigid") else 0
        )
        batch_inv = raw_inventory if raw_inventory is not None else working_stock
        batch_locked_map: dict[str, int] = (
            {"绿洲原种": oasis_reserve_for_entry} if oasis_reserve_for_entry > 0 else {}
        )

        # 绿洲原种等原料不足（含预留刚性长耗时原种预算后不足）：跳过当前高耗品种，继续尝试后续低耗品种
        if _compute_max_affordable_fac(node, batch_inv, batch_locked_map) < 1:
            continue

        # 空队列已知秒产：优先复用常规厂统一的定拍稳点 + 有界 OCR 复核闭环（0 途中气泡点击）
        if (
            is_now_instant
            and rem_slots >= DEFAULT_FACTORY_QUEUE_CAPACITY
            and not instant_queue_blocked
            and can_try_batch_instant
        ):
            slot_idx = resolve_recipe_slot_index(
                node, ordered_recipes=bldg_ordered, fallback_idx=0
            )
            _select_recipe_slot_fac(
                ctx,
                official_name="选种厂",
                node=node,
                slot_fallback_idx=slot_idx,
                is_instant_mode=True,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                already_selected=(last_selected_item == entry.seed),
            )
            last_selected_item = entry.seed
            det_frame = capture_frame(ctx)  # type: ignore[arg-type]
            if navigator is not None:
                navigator.frame = det_frame
            obs_stock, _obs_ings, _obs_cap = read_detail_card_snapshot(
                ctx, det_frame, node
            )
            if obs_stock is not None:
                item_cap = (
                    min(plan.target_cap, node.stock_cap)
                    if node.stock_cap > 0
                    else plan.target_cap
                )
                obs_raw = max(0, int(obs_stock))
                entry_target_stock = getattr(entry, "target_stock", None)
                if entry_target_stock is not None:
                    # 按规划器生效目标水位重算实机净缺口，
                    # 防止账本滞后于面板实测库存时按 obs_stock + entry.quantity 超额击穿 seedStock 限流。
                    entry_target_cap = min(item_cap, max(0, int(entry_target_stock)))
                    live_target_need = max(0, entry_target_cap - obs_raw)
                else:
                    entry_target_cap = min(item_cap, obs_raw + entry.quantity)
                    live_target_need = min(
                        entry.quantity,
                        max(0, entry_target_cap - obs_raw),
                    )
                if live_target_need <= 0:
                    batch_inv[entry.seed] = obs_raw
                    local_cal_set.add(entry.seed)
                    _sync_free_from_raw({entry.seed})
                    if obs_raw >= item_cap:
                        stock_capped.add(entry.seed)
                    continue
                state_for_batch = (
                    progress_state
                    if progress_state is not None
                    else resolve_factory_progress_state(ctx)
                )
                batch_free_slots = (
                    free_slots_by_building
                    if free_slots_by_building is not None
                    else {"选种厂": rem_slots}
                )
                batch_blocked = (
                    slot1_blocked_buildings
                    if slot1_blocked_buildings is not None
                    else set()
                )
                newly_obs_set: set[str] = set()
                local_inst_out: dict[str, int] = {}
                b_delta, b_outcome, b_frame, b_preempt = (
                    _batch_instant_craft_in_place_fac(
                        ctx,  # type: ignore[arg-type]
                        state_for_batch,
                        official_name="选种厂",
                        node=node,
                        cap=entry_target_cap,
                        target_need=live_target_need,
                        act_idx=slot_idx,
                        already_selected=True,
                        ordered_recipes=bldg_ordered,
                        scroll_state=bldg_scroll,
                        total_locked=batch_locked_map,
                        working_inventory=batch_inv,
                        free_slots_by_building=batch_free_slots,
                        slot1_blocked_buildings=batch_blocked,
                        live_calibrated_items=local_cal_set,
                        instant_restocked=local_inst_out,
                        action_evidences=action_evidences,
                        effective_instant_items=eff_instant,
                        prior_observed=prior_obs_set,
                        newly_observed_instant=newly_obs_set,
                        label_prefix="task_produce",
                        claim_bubble=claim_bubble_on_instant,
                        max_verify_rounds=DEFAULT_INSTANT_VERIFY_MAX_ROUNDS,
                    )
                )
                if b_frame is not None and navigator is not None:
                    navigator.frame = b_frame
                _sync_free_from_raw(
                    {node.item, *(ing_name for ing_name, _ in node.ingredients)}
                )
                if b_delta > 0:
                    cur_no_change = 0
                    _deduct_remaining_gaps(entry.seed, b_delta)
                    if entry.tier == "rigid":
                        inst_mandatory[entry.seed] = (
                            inst_mandatory.get(entry.seed, 0) + b_delta
                        )
                    else:
                        inst_idle[entry.seed] = inst_idle.get(entry.seed, 0) + b_delta
                    for obs_it in sorted(newly_obs_set):
                        if obs_it not in prior_obs_set and obs_it not in newly_obs:
                            newly_obs.append(obs_it)
                if b_preempt or b_outcome == "preempted":
                    preempted = True
                    break
                if (
                    b_outcome in ("demoted_long", "slot1_blocked")
                    or "选种厂" in batch_blocked
                ):
                    instant_queue_blocked = True
                    rem_slots = min(
                        rem_slots,
                        max(
                            0,
                            int(batch_free_slots.get("选种厂", max(0, rem_slots - 1))),
                        ),
                    )
                    if b_outcome == "demoted_long":
                        queued_slot_seq.append(entry.seed)
                        long_queued_items.add(entry.seed)
                elif b_outcome == "stock_cap":
                    stock_capped.add(entry.seed)
                elif b_outcome == "shortage":
                    shortage_dismissed += 1
                elif b_outcome == "no_change":
                    cur_no_change += 1
                    total_no_change_attempts += 1
                    if cur_no_change >= no_change_cap:
                        no_change_limit_hit = True
                        break
                if ctx.should_preempt():
                    preempted = True
                    break
                continue

        # 单次点击路径：长耗时排产 & 无详情卡时的离线秒产安全回退
        oasis_unit_cost = _oasis_cost(entry.seed, 1)
        completed_for_entry = 0
        state_for_probe = (
            progress_state
            if progress_state is not None
            else resolve_factory_progress_state(ctx)
        )
        while completed_for_entry < entry.quantity:
            if is_now_instant and instant_queue_blocked:
                break
            if (not is_now_instant) and (rem_slots <= 0 or long_batch_cap_reached):
                break
            if queue_full_hit or no_change_limit_hit or preempted:
                break
            if (
                (not is_now_instant)
                and probed_accumulated_s is not None
                and rem_slots < DEFAULT_FACTORY_QUEUE_CAPACITY
            ):
                next_obs_s = state_for_probe.daily.observed_effective_durations_s.get(
                    entry.seed
                )
                if (
                    next_obs_s is not None
                    and float(next_obs_s) > 0.0
                    and probed_accumulated_s + float(next_obs_s)
                    > eff_batch_cap_s + 1e-9
                ):
                    long_batch_cap_reached = True
                    break
            if (
                is_now_instant
                and entry.tier != "rigid"
                and oasis_reserve_for_entry > 0
                and int(working_stock.get("绿洲原种", 0)) - oasis_unit_cost
                < oasis_reserve_for_entry
            ):
                break
            if not _has_ingredients_fac(node, working_stock):
                break

            use_slot1_probe = (
                (not is_now_instant)
                and rem_slots >= DEFAULT_FACTORY_QUEUE_CAPACITY
                and can_try_batch_instant
                and needs_daily_slot1_duration_refresh(state_for_probe, entry.seed)
            )
            probe_unit_dur_s: float | None = None
            probe_rem_s: float | None = None
            if use_slot1_probe:
                slot_idx_probe = resolve_recipe_slot_index(
                    node, ordered_recipes=bldg_ordered, fallback_idx=0
                )
                probe_outcome, probe_unit_dur_s, probe_rem_s, ev, probe_frame = (
                    _click_and_probe_slot1_unknown(
                        ctx,  # type: ignore[arg-type]
                        state_for_probe,
                        official_name="选种厂",
                        node=node,
                        slot_fallback_idx=slot_idx_probe,
                        ordered_recipes=bldg_ordered,
                        scroll_state=bldg_scroll,
                        already_selected=(last_selected_item == entry.seed),
                        raw_inventory=batch_inv,
                        forbidden_ingredients=(),
                        live_calibrated_items=local_cal_set,
                    )
                )
                if navigator is not None:
                    navigator.frame = probe_frame
                _sync_free_from_raw(
                    {node.item, *(ing_name for ing_name, _ in node.ingredients)}
                )
                obs_flag = probe_outcome == "crafted_instant"
                outcome = (
                    "shortage"
                    if probe_outcome == "shortage_modal"
                    else (
                        "already_satisfied"
                        if probe_outcome == "priority_yield"
                        else probe_outcome
                    )
                )
            else:
                before_click_free = (
                    dict(working_stock) if raw_inventory is not None else None
                )
                before_click_cal = (
                    set(local_cal_set) if raw_inventory is not None else None
                )
                outcome, obs_flag, ev = _try_click_produce_once_fac(
                    ctx,
                    official_name="选种厂",
                    node=node,
                    slot_fallback_idx=0,
                    is_instant_mode=is_now_instant,
                    ordered_recipes=bldg_ordered,
                    scroll_state=bldg_scroll,
                    live_calibrated_items=local_cal_set,
                    working_stock=working_stock,
                    already_selected=(last_selected_item == entry.seed),
                    claim_bubble_on_instant=claim_bubble_on_instant,
                )
                if raw_inventory is not None and before_click_free is not None:
                    assert before_click_cal is not None
                    sync_free_stock_delta_to_raw(
                        before_click_free,
                        working_stock,
                        raw_inventory,
                        newly_calibrated_items=(local_cal_set - before_click_cal),
                        ledger_stock=(
                            ctx.ledger.stock if ctx.ledger is not None else None
                        ),
                    )
            if outcome == "shortage":
                last_selected_item = None
            elif outcome != "preempted":
                last_selected_item = entry.seed
            if outcome == "preempted":
                preempted = True
                break
            if outcome == "already_satisfied":
                break
            if outcome == "shortage":
                shortage_dismissed += 1
                break
            if outcome == "queue_full":
                rem_slots = 0
                queue_full_hit = True
                break
            if outcome == "stock_cap":
                stock_capped.add(entry.seed)
                break
            if outcome == "no_change":
                cur_no_change += 1
                total_no_change_attempts += 1
                if cur_no_change >= no_change_cap:
                    no_change_limit_hit = True
                    break
                continue

            cur_no_change = 0
            completed_for_entry += 1
            if ev is not None:
                action_evidences.append(ev)
            _deduct_ingredients_fac(node, working_stock)
            if raw_inventory is not None:
                _deduct_ingredients_fac(node, raw_inventory)
            produced = max(1, node.yield_per_batch)
            _deduct_remaining_gaps(entry.seed, produced)

            if outcome == "crafted_instant":
                working_stock[entry.seed] = working_stock.get(entry.seed, 0) + produced
                if raw_inventory is not None:
                    raw_inventory[entry.seed] = (
                        raw_inventory.get(entry.seed, 0) + produced
                    )
                if entry.tier == "rigid":
                    inst_mandatory[entry.seed] = (
                        inst_mandatory.get(entry.seed, 0) + produced
                    )
                else:
                    inst_idle[entry.seed] = inst_idle.get(entry.seed, 0) + produced
                if obs_flag or (entry.seed not in eff_instant):
                    eff_instant.add(entry.seed)
                    is_now_instant = True
                    if entry.seed not in prior_obs_set and entry.seed not in newly_obs:
                        newly_obs.append(entry.seed)
                if use_slot1_probe:
                    # 第 1 槽探测晋升秒产后立刻结束本趟，交由外层重算并走统一批量秒产复核补满（防未出队残影多补）
                    promoted_slot1_instant = True
                    break
            else:
                working_in_progress[entry.seed] = (
                    working_in_progress.get(entry.seed, 0) + produced
                )
                rem_slots = max(0, rem_slots - 1)
                if entry.tier == "rigid":
                    long_mandatory[entry.seed] = (
                        long_mandatory.get(entry.seed, 0) + produced
                    )
                else:
                    long_idle[entry.seed] = long_idle.get(entry.seed, 0) + produced
                queued_total[entry.seed] = queued_total.get(entry.seed, 0) + produced
                queued_slot_seq.append(entry.seed)
                long_queued_items.add(entry.seed)
                if use_slot1_probe:
                    eff_unit_s = (
                        float(probe_unit_dur_s)
                        if (probe_unit_dur_s is not None and probe_unit_dur_s > 0)
                        else float(eff_batch_cap_s)
                    )
                    slot1_probed_unit_duration_s_out = eff_unit_s
                    slot1_remaining_s_out = (
                        float(probe_rem_s)
                        if (probe_rem_s is not None and probe_rem_s > 0)
                        else eff_unit_s
                    )
                    probed_accumulated_s = slot1_remaining_s_out
                    if eff_unit_s > eff_batch_cap_s + 1e-9:
                        long_batch_cap_reached = True
                        break
                elif probed_accumulated_s is not None:
                    add_obs_s = (
                        state_for_probe.daily.observed_effective_durations_s.get(
                            entry.seed
                        )
                    )
                    if add_obs_s is not None and float(add_obs_s) > 0.0:
                        probed_accumulated_s += float(add_obs_s)
                if is_now_instant:
                    instant_queue_blocked = True
                    break

            if ctx.should_preempt():
                preempted = True
                break

    return SeedFactoryQueueExecutionResult(
        free_slots_after=rem_slots,
        queued_total=queued_total,
        instant_mandatory_crafted=inst_mandatory,
        instant_idle_crafted=inst_idle,
        long_mandatory_queued=long_mandatory,
        long_idle_queued=long_idle,
        newly_observed_instant_items=tuple(newly_obs),
        shortage_modal_dismissed=shortage_dismissed,
        stock_capped_items=frozenset(stock_capped),
        long_queued_items=frozenset(long_queued_items),
        consecutive_no_change=cur_no_change,
        no_change_attempts=total_no_change_attempts,
        no_change_limit_hit=no_change_limit_hit,
        queue_full_hit=queue_full_hit,
        preempted=preempted,
        last_selected_item=last_selected_item,
        queued_slot_sequence=tuple(queued_slot_seq),
        slot1_remaining_s=slot1_remaining_s_out,
        slot1_probed_unit_duration_s=slot1_probed_unit_duration_s_out,
    )
