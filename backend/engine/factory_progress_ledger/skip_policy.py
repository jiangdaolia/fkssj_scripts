"""工厂进度账本 0 点击跳访裁决策略（L2，依赖 `models`、`calibration`、`demand_deduction_planner` 与 `recipe_dag`）。"""

from __future__ import annotations

from typing import Collection, Mapping, Sequence

from backend.engine.core.demand_table import OrderedDemandRow
from backend.engine.demand_deduction_planner import (
    HigherPriorityForbiddenCache,
    PriorityDeductedDemandPlan,
    compute_factory_deducted_demands,
)
from backend.engine.factory_progress_ledger.calibration import (
    is_item_instant_under_daily,
    is_single_unlocked_item_building,
    is_terminal_factory_building,
)
from backend.engine.factory_progress_ledger.models import (
    AccountFactoryProgressState,
    BuildingProgressProjection,
    DEFAULT_MIN_BATCH_DURATION_S,
    FactoryVisitSkipDecision,
)
from backend.engine.factory_progress_ledger.projection import (
    estimate_queue_known_remaining_s,
    is_slot1_blocked_by_non_instant,
    project_building_progress,
)
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
)


def _build_cooldown_skip_decision(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    min_next_visit_ms: int,
    target_items_by_building: Mapping[str, Sequence[str]],
    recipes: Mapping[str, RecipeNode] | None,
    observed_instant_items: Collection[str] | None,
) -> FactoryVisitSkipDecision:
    """在 5 分钟最低访问冷却下界内构造 0 点击跳访结果并聚合唤醒时间。"""
    projections_cd: dict[str, BuildingProgressProjection] = {}
    wakeups_cd: list[int] = []
    permanent_cd = set(state.permanent.permanent_instant_items)
    all_bldg_names = set(target_items_by_building) | set(state.dynamic.buildings)
    for building in all_bldg_names:
        bldg_cd = state.dynamic.buildings.get(building)
        if bldg_cd is None:
            continue
        p_cd = project_building_progress(
            bldg_cd,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent_cd,
        )
        if building in target_items_by_building:
            projections_cd[building] = p_cd
        if bldg_cd.queue_slots and bldg_cd.next_claim_at_ms is not None:
            wakeups_cd.append(max(int(bldg_cd.next_claim_at_ms), min_next_visit_ms))
        elif p_cd.next_completion_ms is not None:
            wakeups_cd.append(max(int(p_cd.next_completion_ms), min_next_visit_ms))
    effective_cd_wake = min(wakeups_cd) if wakeups_cd else min_next_visit_ms
    return FactoryVisitSkipDecision(
        True,
        "min_visit_cooldown",
        effective_cd_wake,
        (),
        projections_cd,
    )


def _simulate_empty_instant_virtual_inventory(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    inventory: Mapping[str, int],
    stock_targets: Mapping[str, int],
    catalog: Mapping[str, RecipeNode],
    recipes: Mapping[str, RecipeNode] | None,
    observed_instant_items: Collection[str] | None,
    permanent: set[str],
    respect_next_claim_at: bool,
) -> dict[str, int]:
    """推演空厂畅通秒产在当前物理库存下可即刻提供的虚拟库存，避免误跳过级联可造项。"""
    virtual_raw: dict[str, int] = dict(inventory)
    empty_unblocked_buildings: set[str] = set()
    for b_name, b_state in state.dynamic.buildings.items():
        b_proj = project_building_progress(
            b_state,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        b_explicit_wait = (
            respect_next_claim_at
            and b_state.next_claim_at_ms is not None
            and bool(b_state.queue_slots)
            and now_ms < b_state.next_claim_at_ms
        )
        if not b_proj.predicted_remaining_slots and not b_explicit_wait:
            empty_unblocked_buildings.add(b_name)

    if not empty_unblocked_buildings:
        return virtual_raw

    instant_nodes: list[tuple[str, RecipeNode]] = []
    for cand_name, cand_node in catalog.items():
        if cand_node.category != "crafted" or not cand_node.building_official:
            continue
        if cand_node.building_official not in empty_unblocked_buildings:
            continue
        if is_item_instant_under_daily(
            cand_name,
            state,
            observed_instant_items=observed_instant_items,
            recipes=recipes,
        ):
            instant_nodes.append((cand_name, cand_node))

    for _ in range(max(1, len(instant_nodes))):
        changed = False
        for cand_name, cand_node in instant_nodes:
            max_batches: int | None = None
            for ing_name, req_qty in cand_node.ingredients:
                if req_qty <= 0:
                    continue
                possible = virtual_raw.get(ing_name, 0) // int(req_qty)
                max_batches = (
                    possible
                    if max_batches is None
                    else min(max_batches, possible)
                )
            if max_batches is None:
                max_batches = 1
            if max_batches <= 0:
                continue
            yield_per = max(1, int(cand_node.yield_per_batch))
            cap = (
                cand_node.stock_cap
                if cand_node.stock_cap > 0
                else DEFAULT_NATIVE_STOCK_CAP
            )
            target_cap = max(cap, int(stock_targets.get(cand_name, 0)))
            potential_qty = min(
                target_cap,
                inventory.get(cand_name, 0) + max_batches * yield_per,
            )
            if potential_qty > virtual_raw.get(cand_name, 0):
                virtual_raw[cand_name] = potential_qty
                changed = True
        if not changed:
            break
    return virtual_raw


def _build_demand_plan_for_skip_check(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    inventory: Mapping[str, int],
    rows_tuple: tuple[OrderedDemandRow, ...],
    catalog: Mapping[str, RecipeNode],
    recipes: Mapping[str, RecipeNode] | None,
    observed_instant_items: Collection[str] | None,
    permanent: set[str],
    demand_produce_enabled: bool,
) -> PriorityDeductedDemandPlan | None:
    """结合当前各厂投影在产构建工厂扣减需求计划，供按表品名级礼让判定。"""
    if not rows_tuple or not demand_produce_enabled:
        return None
    all_in_prog: dict[str, int] = {}
    for b_state in state.dynamic.buildings.values():
        b_proj_all = project_building_progress(
            b_state,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        for it_k, cnt_v in b_proj_all.predicted_completed.items():
            all_in_prog[it_k] = all_in_prog.get(it_k, 0) + int(cnt_v)
        for it_k in b_proj_all.predicted_remaining_slots:
            all_in_prog[it_k] = all_in_prog.get(it_k, 0) + 1
    return compute_factory_deducted_demands(
        rows_tuple,
        stock=inventory,
        in_progress=all_in_prog,
        recipes=catalog,
    )


def _evaluate_building_item_gaps(
    state: AccountFactoryProgressState,
    *,
    items: Sequence[str],
    inventory: Mapping[str, int],
    in_progress: Mapping[str, int],
    stock_targets: Mapping[str, int],
    virtual_raw: Mapping[str, int],
    catalog: Mapping[str, RecipeNode],
    recipes: Mapping[str, RecipeNode] | None,
    observed_instant_items: Collection[str] | None,
    non_empty_waiting: bool,
    check_ingredients: bool,
    rows_tuple: tuple[OrderedDemandRow, ...],
    demand_plan: PriorityDeductedDemandPlan | None,
    forbidden_cache: HigherPriorityForbiddenCache,
    forbidden_for_restock: frozenset[str],
) -> tuple[bool, bool, list[str]]:
    """评估单座生产建筑的可执行秒产缺口与非秒产缺口（严守物理总库存与空厂秒产豁免礼让）。"""
    has_instant_gap = False
    has_long_gap = False
    long_gap_items: list[str] = []
    for item in items:
        if inventory.get(item, 0) + in_progress.get(item, 0) >= stock_targets.get(
            item, 0
        ):
            continue
        item_is_instant = is_item_instant_under_daily(
            item,
            state,
            observed_instant_items=observed_instant_items,
            recipes=recipes,
        )
        if check_ingredients:
            node = catalog.get(item)
            if node is not None and node.ingredients:
                if any(
                    virtual_raw.get(ing_name, 0) < int(req_qty)
                    for ing_name, req_qty in node.ingredients
                    if req_qty > 0
                ):
                    continue
                # 空厂秒产原地补满严格豁免按表礼让；非秒产与非空厂排队须遵守按表礼让
                is_empty_instant = item_is_instant and not non_empty_waiting
                if not is_empty_instant and rows_tuple:
                    order_net = (
                        demand_plan.crafted_net_demands.get(item, 0)
                        if demand_plan is not None
                        else 0
                    )
                    if order_net > 0 and demand_plan is not None:
                        rank = demand_plan.item_best_priority_rank.get(
                            item, 999_999
                        )
                        forbidden = forbidden_cache.for_rank(rank)
                    else:
                        forbidden = forbidden_for_restock
                    if any(
                        ing_name in forbidden
                        for ing_name, req_qty in node.ingredients
                        if req_qty > 0
                    ):
                        continue
        if item_is_instant:
            has_instant_gap = True
        else:
            has_long_gap = True
            long_gap_items.append(item)
    return has_instant_gap, has_long_gap, long_gap_items


def _can_top_up_short_non_empty_building(
    state: AccountFactoryProgressState,
    *,
    building: str,
    projection: BuildingProgressProjection,
    now_ms: int,
    long_gap_items: Sequence[str],
    has_instant_gap: bool,
    permanent: set[str],
    observed_instant_items: Collection[str] | None,
    recipes: Mapping[str, RecipeNode] | None,
    catalog: Mapping[str, RecipeNode],
    min_batch_seconds: float,
) -> bool:
    """判定短剩余非空厂是否可在预算内续排已知非秒产（含单品厂/无下游厂跨周期规则）。"""
    adj_slot1_s = (
        max(0.0, (int(projection.next_completion_ms) - now_ms) / 1000.0)
        if projection.next_completion_ms is not None
        else None
    )
    rem_known_s, has_unknown_slot = estimate_queue_known_remaining_s(
        queue_slots=projection.predicted_remaining_slots,
        slot1_remaining_s=adj_slot1_s,
        daily=state.daily,
        permanent_instant_items=permanent | set(observed_instant_items or ()),
        recipes=recipes,
    )
    batch_cap_s = max(1.0, float(min_batch_seconds))
    if has_unknown_slot or rem_known_s >= batch_cap_s - 1e-9:
        return False

    remaining_budget_s = batch_cap_s - rem_known_s
    is_single = is_single_unlocked_item_building(
        building,
        unlocked_items_by_building=state.daily.unlocked_items_by_building,
        recipes=catalog,
    )
    is_terminal = is_terminal_factory_building(
        building,
        unlocked_items_by_building=state.daily.unlocked_items_by_building,
        recipes=catalog,
    )
    # 混有秒产的无下游厂若同厂秒产存在缺口，本轮不续杯，让其自然跑空以便原地刷满秒产。
    if is_terminal and has_instant_gap and not is_single:
        return False

    allow_overshoot_cycle = is_single or is_terminal
    return any(
        (
            (dur := state.daily.observed_effective_durations_s.get(cand)) is not None
            and float(dur) > 0.0
            and (allow_overshoot_cycle or float(dur) <= remaining_budget_s + 1e-9)
        )
        for cand in long_gap_items
    )


def should_skip_factory_visit(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    target_items_by_building,
    stock_targets,
    available_inventory=None,
    recipes=None,
    observed_instant_items=None,
    reserved_free_slot_buildings=None,
    reserve_free_slots: int = 0,
    respect_next_claim_at: bool = True,
    fill_non_empty_instant_slots: bool = False,
    top_up_short_non_empty: bool = False,
    check_ingredients: bool = False,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
    respect_min_next_visit: bool = True,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
) -> FactoryVisitSkipDecision:
    if not state.dynamic.calibrated or state.dynamic.dirty_reason:
        return FactoryVisitSkipDecision(
            False, "calibration_required", None, tuple(target_items_by_building), {}
        )
    min_next_visit_ms = (
        int(state.dynamic.min_next_visit_at_ms)
        if (
            respect_min_next_visit
            and state.dynamic.min_next_visit_at_ms is not None
            and not isinstance(state.dynamic.min_next_visit_at_ms, bool)
        )
        else None
    )
    if min_next_visit_ms is not None and now_ms < min_next_visit_ms:
        return _build_cooldown_skip_decision(
            state,
            now_ms=now_ms,
            min_next_visit_ms=min_next_visit_ms,
            target_items_by_building=target_items_by_building,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
        )

    inventory = dict(state.dynamic.stock)
    inventory.update(available_inventory or {})
    reserved = set(reserved_free_slot_buildings or ())
    base_reserve = max(0, int(reserve_free_slots))
    permanent = set(state.permanent.permanent_instant_items)
    catalog = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG

    rows_tuple = tuple(demand_rows or ())
    forbidden_cache = HigherPriorityForbiddenCache(rows_tuple, recipes=catalog)
    forbidden_for_restock: frozenset[str] = frozenset()
    demand_plan: PriorityDeductedDemandPlan | None = None
    virtual_raw: dict[str, int] = dict(inventory)
    if check_ingredients:
        virtual_raw = _simulate_empty_instant_virtual_inventory(
            state,
            now_ms=now_ms,
            inventory=inventory,
            stock_targets=stock_targets,
            catalog=catalog,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent=permanent,
            respect_next_claim_at=respect_next_claim_at,
        )
        if rows_tuple:
            forbidden_for_restock = forbidden_cache.for_restock()
            demand_plan = _build_demand_plan_for_skip_check(
                state,
                now_ms=now_ms,
                inventory=inventory,
                rows_tuple=rows_tuple,
                catalog=catalog,
                recipes=recipes,
                observed_instant_items=observed_instant_items,
                permanent=permanent,
                demand_produce_enabled=demand_produce_enabled,
            )

    projections: dict[str, BuildingProgressProjection] = {}
    needed: list[str] = []
    wakeups: list[int] = []
    for building, items in target_items_by_building.items():
        bldg = state.dynamic.buildings.get(building)
        if bldg is None:
            needed.append(building)
            continue
        p = project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        projections[building] = p
        has_explicit_claim = respect_next_claim_at and bldg.next_claim_at_ms is not None
        if has_explicit_claim:
            assert bldg.next_claim_at_ms is not None
            if now_ms >= bldg.next_claim_at_ms:
                needed.append(building)
                continue
            wakeups.append(bldg.next_claim_at_ms)
        else:
            if p.next_completion_ms is not None:
                wakeups.append(p.next_completion_ms)
            if p.has_pending_completion or p.slot1_is_instant:
                needed.append(building)
                continue

        in_progress = dict(p.predicted_completed)
        for item in p.predicted_remaining_slots:
            in_progress[item] = in_progress.get(item, 0) + 1
        effective_reserve = max(base_reserve, 1 if building in reserved else 0)
        usable_free = max(0, p.predicted_free_slots - effective_reserve)
        slot1_blocked = is_slot1_blocked_by_non_instant(
            p.predicted_remaining_slots,
            slot1_is_instant=p.slot1_is_instant,
        )
        non_empty_waiting = slot1_blocked or (
            has_explicit_claim and bool(bldg.queue_slots)
        )
        has_instant_gap, has_long_gap, long_gap_items = _evaluate_building_item_gaps(
            state,
            items=items,
            inventory=inventory,
            in_progress=in_progress,
            stock_targets=stock_targets,
            virtual_raw=virtual_raw,
            catalog=catalog,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            non_empty_waiting=non_empty_waiting,
            check_ingredients=check_ingredients,
            rows_tuple=rows_tuple,
            demand_plan=demand_plan,
            forbidden_cache=forbidden_cache,
            forbidden_for_restock=forbidden_for_restock,
        )

        if non_empty_waiting:
            if has_explicit_claim or fill_non_empty_instant_slots:
                if fill_non_empty_instant_slots and usable_free > 0 and has_instant_gap:
                    needed.append(building)
                elif (
                    top_up_short_non_empty
                    and usable_free > 0
                    and has_long_gap
                    and _can_top_up_short_non_empty_building(
                        state,
                        building=building,
                        projection=p,
                        now_ms=now_ms,
                        long_gap_items=long_gap_items,
                        has_instant_gap=has_instant_gap,
                        permanent=permanent,
                        observed_instant_items=observed_instant_items,
                        recipes=recipes,
                        catalog=catalog,
                        min_batch_seconds=min_batch_seconds,
                    )
                ):
                    needed.append(building)
            elif usable_free > 0 and (has_instant_gap or has_long_gap):
                needed.append(building)
        elif (p.predicted_free_slots > 0 and has_instant_gap) or (
            usable_free > 0 and has_long_gap
        ):
            needed.append(building)

    return FactoryVisitSkipDecision(
        not needed,
        "no_work_due" if not needed else "work_required",
        min(wakeups) if wakeups else None,
        tuple(needed),
        projections,
    )


__all__ = ["should_skip_factory_visit"]
