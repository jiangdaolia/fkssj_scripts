"""生产建筑 0 点击短路跳过判定门禁（L10）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.demand_table import OrderedDemandRow
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    is_non_instant_yielded_by_demand_table,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    decay_slot1_remaining_s,
    should_skip_factory_visit,
)
from backend.engine.pipeline_types import FactoryBuildingSnapshot
from backend.engine.recipe_dag import (
    normalize_factory_to_official,
    plan_arsenal_factory_restock,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.modules.island.factory.ledger_sync import (
    _enrich_instant_items_from_daily_fac,
    _has_ingredients_fac,
    _merge_hud_basic_materials_into_inventory_fac,
    _resolve_effective_instant_items,
    _resolve_factory_snapshots_fac,
    _resolve_unlocked_items_by_building_fac,
    compute_earliest_factory_wakeup_ms,
    extract_farm_seed_demands,
    extract_order_demands_and_priorities,
    resolve_active_demand_rows,
    resolve_disabled_regular_factories,
    resolve_regular_targets_from_projection,
    resolve_schedulable_factory_snapshots,
)
from backend.engine.modules.island.factory.seed_factory import build_seed_factory_three_tier_plan
from backend.engine.modules.island.factory.special_buildings import assess_seed_factory_queue


@dataclass(frozen=True)
class ProduceSkipCheckResult:
    """第 0 步 0 点击跳过预判结果。"""

    should_skip: bool
    reason: str
    next_wakeup_ms: int | None
    short_circuit_kind: Literal["none", "progress_skip", "full_slots"] = "none"


def _has_special_building_pending_work(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
    stage1_factories: Mapping[str, FactoryBuildingSnapshot],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int],
    demand_rows: Sequence[OrderedDemandRow],
    order_demands: Mapping[str, int],
    order_item_priority: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    now_ms: int,
) -> bool:
    """检查选种厂与兵工厂是否存在待排工作（有空槽且有计划动作，或已到 `next_claim_at_ms`）。"""

    for special_name in EXCLUDED_REGULAR_FACTORY_BUILDINGS:
        if ctx.degradation.is_building_degraded(special_name):
            continue
        policy = proj.factory.get_building(special_name)
        if policy is not None and not policy.produce_enabled:
            continue
        bldg_dyn = state.dynamic.buildings.get(special_name)
        bldg_snap = stage1_factories.get(special_name)
        if bldg_dyn is None and bldg_snap is None:
            continue
        if (
            bldg_dyn is not None
            and bldg_dyn.queue_slots
            and bldg_dyn.next_claim_at_ms is not None
            and now_ms >= bldg_dyn.next_claim_at_ms
        ):
            return True
        if bldg_dyn is not None:
            queue_cap = max(1, int(bldg_dyn.queue_capacity))
            free_slots = max(0, queue_cap - len(bldg_dyn.queue_slots))
        else:
            assert bldg_snap is not None
            queue_cap = DEFAULT_QUEUE_CAPACITY
            free_slots = max(0, int(bldg_snap.free_slots))

        if special_name == "选种厂":
            unlocked_map = _resolve_unlocked_items_by_building_fac(ctx)
            unlocked_seeds = unlocked_map.get(
                "选种厂"
            ) or state.daily.unlocked_items_by_building.get("选种厂")
            seed_gaps = {
                k: v
                for k, v in order_demands.items()
                if v > 0
                and ctx.recipes.get(k) is not None
                and ctx.recipes[k].building_official == "选种厂"
            }
            _, _, eff_inst_sf = _resolve_effective_instant_items(ctx)
            _enrich_instant_items_from_daily_fac(ctx, state, eff_inst_sf)
            sf_existing_slots: tuple[str, ...] = ()
            sf_slot1_rem_s: float | None = None
            if bldg_dyn is not None and bldg_dyn.queue_slots:
                sf_existing_slots = tuple(bldg_dyn.queue_slots)
                sf_slot1_rem_s = decay_slot1_remaining_s(bldg_dyn, now_ms)
            elif bldg_snap is not None and (
                bldg_snap.in_progress or bldg_snap.queue_occupied > 0
            ):
                expanded_sf: list[str] = []
                for it_k, cnt_v in bldg_snap.in_progress.items():
                    expanded_sf.extend([str(it_k)] * max(0, int(cnt_v)))
                while len(expanded_sf) < max(0, int(bldg_snap.queue_occupied)):
                    expanded_sf.append("__unknown__")
                sf_existing_slots = tuple(expanded_sf)
            sf_q = assess_seed_factory_queue(
                existing_queue_slots=sf_existing_slots,
                slot1_remaining_s=sf_slot1_rem_s,
                free_slots=free_slots,
                daily=state.daily,
                permanent_instant_items=eff_inst_sf,
                recipes=ctx.recipes,
                queue_capacity=queue_cap,
                treat_under_5s_as_empty=True,
            )
            if sf_q.free_slots <= 0:
                continue
            seed_plan = build_seed_factory_three_tier_plan(
                ctx,
                seed_stock=raw_inventory,
                seed_in_production=in_progress_by_item,
                farm_seed_demands=farm_seed_demands,
                factory_seed_gaps=seed_gaps,
                unlocked_seeds=unlocked_seeds,
                item_best_source_rank=order_item_priority,
                demand_rows=demand_rows,
                max_queue_slots=sf_q.free_slots,
                instant_seeds=eff_inst_sf,
                is_queue_empty=sf_q.is_queue_empty,
                available_oasis=raw_inventory.get("绿洲原种"),
                max_batch_seconds=float(proj.factory.cycle_seconds),
                initial_occupied_slots=sf_q.occupied_slots,
                initial_accumulated_s=sf_q.remaining_s,
                initial_has_unknown_slot=sf_q.has_unknown_slot,
            )
            if any(entry.quantity > 0 for entry in seed_plan.entries):
                # 若已观测到绿洲原种库存，进一步过滤全计划均缺绿洲原种的场景，防止 0 点击门禁被无法生产的缺料计划阻断
                if "绿洲原种" in raw_inventory:
                    can_craft_any = False
                    for entry in seed_plan.entries:
                        if entry.quantity <= 0:
                            continue
                        s_node = ctx.recipes.get(entry.seed)
                        if s_node is not None and _has_ingredients_fac(s_node, raw_inventory):
                            can_craft_any = True
                            break
                    if can_craft_any:
                        return True
                else:
                    return True
        elif special_name == "兵工厂":
            if free_slots <= 0:
                continue
            for k, v in order_demands.items():
                if v <= 0:
                    continue
                node = ctx.recipes.get(k)
                if node is None or node.building_official != "兵工厂":
                    continue
                if not is_non_instant_yielded_by_demand_table(
                    node,
                    demand_rows,
                    target_priority_rank=order_item_priority.get(k),
                    recipes=ctx.recipes,
                ):
                    return True
            arsenal_plan = plan_arsenal_factory_restock(
                proj,
                inventory=raw_inventory,
                in_production=in_progress_by_item,
            )
            for k, v in arsenal_plan.items():
                if v <= 0:
                    continue
                node = ctx.recipes.get(k)
                if node is None or not is_non_instant_yielded_by_demand_table(
                    node,
                    demand_rows,
                    target_priority_rank=None,
                    recipes=ctx.recipes,
                ):
                    return True

    return False


def evaluate_produce_skip_decision(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
) -> ProduceSkipCheckResult:
    """第 0 步：0 点击跳过预判（动态账本干净时 6/6 无预留 + `next_claim_at_ms` + 缺料与按表礼让过滤 + 选种/兵工厂核查）。"""
    if getattr(ctx, "is_manual_trigger", False):
        return ProduceSkipCheckResult(
            should_skip=False,
            reason="manual_trigger",
            next_wakeup_ms=None,
            short_circuit_kind="none",
        )

    now_ms = ctx.now_ms()
    stage1_factories = _resolve_factory_snapshots_fac(ctx)
    _, _, eff_instant = _resolve_effective_instant_items(ctx)
    _enrich_instant_items_from_daily_fac(ctx, state, eff_instant)

    raw_inv: dict[str, int] = dict(state.dynamic.stock)
    for b_snap in stage1_factories.values():
        for it, qty in b_snap.stock.items():
            raw_inv.setdefault(it, max(0, int(qty)))
    if ctx.ledger is not None:
        for it, qty in ctx.ledger.stock.items():
            raw_inv[it] = max(0, int(qty))
    _merge_hud_basic_materials_into_inventory_fac(ctx, raw_inv)

    in_prog: dict[str, int] = (
        dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
    )
    for b_state in state.dynamic.buildings.values():
        if b_state.queue_slots:
            counts: dict[str, int] = {}
            for s_it in b_state.queue_slots:
                counts[s_it] = counts.get(s_it, 0) + 1
            for s_it, cnt in counts.items():
                in_prog[s_it] = max(in_prog.get(s_it, 0), cnt)

    demand_rows = resolve_active_demand_rows(ctx, proj=proj)
    order_demands, order_item_priority, farm_seed_demands = (
        extract_order_demands_and_priorities(
            ctx,
            raw_inventory=raw_inv,
            in_progress_by_item=in_prog,
            demand_rows=demand_rows,
        )
    )

    # 1. 动态账本已校准且未标脏：走 should_skip_factory_visit 精确预判（启用原料可达性过滤）
    if state.dynamic.calibrated and state.dynamic.dirty_reason is None:
        unlocked_map: dict[str, Collection[str]] | None = None
        if state.daily.unlocked_items_by_building:
            unlocked_map = {
                b: tuple(items)
                for b, items in state.daily.unlocked_items_by_building.items()
            }
        regular_targets = resolve_regular_targets_from_projection(
            proj,
            ctx.recipes,
            unlocked_items_by_building=unlocked_map,
            degradation=ctx.degradation,
        )
        merged_targets: dict[str, int] = dict(regular_targets)
        disabled_set = set(
            resolve_disabled_regular_factories(proj, degradation=ctx.degradation)
        )
        if proj.factory.demand_produce_enabled:
            for item_name, need_qty in order_demands.items():
                if need_qty <= 0:
                    continue
                node = ctx.recipes.get(item_name)
                if node is None or node.category != "crafted":
                    continue
                bldg = normalize_factory_to_official(node.building_official)
                if (
                    not bldg
                    or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                    or bldg in disabled_set
                ):
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else proj.native_stock_cap
                )
                cur_total = raw_inv.get(item_name, 0) + in_prog.get(item_name, 0)
                order_target = min(cap, cur_total + need_qty)
                if order_target > merged_targets.get(item_name, 0):
                    merged_targets[item_name] = order_target

        target_items_by_building: dict[str, list[str]] = {}
        for item_name in sorted(merged_targets):
            node = ctx.recipes.get(item_name)
            bldg = (
                normalize_factory_to_official(node.building_official)
                if node is not None
                else ""
            )
            if bldg:
                target_items_by_building.setdefault(bldg, []).append(item_name)
        # 确保已记录的非空常规厂也被检查 next_claim_at_ms，即使当前 targets 恰好全满足
        for bldg_name, b_state in state.dynamic.buildings.items():
            if (
                bldg_name not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                and bldg_name not in disabled_set
                and bldg_name not in target_items_by_building
                and b_state.queue_slots
            ):
                target_items_by_building[bldg_name] = []

        has_unmet_farm_seeds = any(
            int(qty) > (raw_inv.get(seed_name, 0) + in_prog.get(seed_name, 0))
            for seed_name, qty in farm_seed_demands.items()
            if int(qty) > 0
        )
        has_rigid_demands = (
            (proj.factory.demand_produce_enabled and bool(order_demands))
            or has_unmet_farm_seeds
        )
        decision = should_skip_factory_visit(
            state,
            now_ms=now_ms,
            target_items_by_building={
                b: tuple(items) for b, items in target_items_by_building.items()
            },
            stock_targets=merged_targets,
            available_inventory=raw_inv,
            recipes=ctx.recipes,
            observed_instant_items=eff_instant,
            reserve_free_slots=0,
            respect_next_claim_at=True,
            fill_non_empty_instant_slots=False,
            top_up_short_non_empty=True,
            check_ingredients=True,
            demand_rows=demand_rows,
            demand_produce_enabled=proj.factory.demand_produce_enabled,
            respect_min_next_visit=not has_rigid_demands,
            min_batch_seconds=float(proj.factory.cycle_seconds),
        )
        if decision.should_skip and (
            (decision.reason == "min_visit_cooldown" and not has_rigid_demands)
            or not _has_special_building_pending_work(
                ctx,
                state,
                proj=proj,
                stage1_factories=stage1_factories,
                raw_inventory=raw_inv,
                in_progress_by_item=in_prog,
                demand_rows=demand_rows,
                order_demands=order_demands,
                order_item_priority=order_item_priority,
                farm_seed_demands=farm_seed_demands,
                now_ms=now_ms,
            )
        ):
            earliest_wake = compute_earliest_factory_wakeup_ms(
                state, extra_wakeups_ms=(decision.next_wakeup_ms,)
            )
            return ProduceSkipCheckResult(
                should_skip=True,
                reason=decision.reason,
                next_wakeup_ms=earliest_wake,
                short_circuit_kind="progress_skip",
            )
        return ProduceSkipCheckResult(
            should_skip=False,
            reason=decision.reason,
            next_wakeup_ms=decision.next_wakeup_ms,
            short_circuit_kind="none",
        )

    # 2. 兼容未校准动态账本的满槽 0 点击短路（全厂 6/6 满槽、无待领、且无已存在可排厂的订单秒产缺口）
    schedulable_snaps = resolve_schedulable_factory_snapshots(
        stage1_factories, proj=proj, degradation=ctx.degradation
    )
    schedulable_names = {snap.official_name for snap in schedulable_snaps}
    has_mandatory_instant_gaps = bool(proj.factory.demand_produce_enabled) and any(
        qty > 0
        and item_name in eff_instant
        and (
            (node := ctx.recipes.get(item_name)) is None
            or normalize_factory_to_official(node.building_official) in schedulable_names
        )
        for item_name, qty in order_demands.items()
    )
    if (
        schedulable_snaps
        and all(snap.free_slots == 0 for snap in schedulable_snaps)
        and not any(snap.claimed_finished for snap in schedulable_snaps)
        and not has_mandatory_instant_gaps
    ):
        earliest_wake = compute_earliest_factory_wakeup_ms(state)
        return ProduceSkipCheckResult(
            should_skip=True,
            reason="all_factories_full_6_of_6",
            next_wakeup_ms=earliest_wake,
            short_circuit_kind="full_slots",
        )

    return ProduceSkipCheckResult(
        should_skip=False,
        reason="calibration_required",
        next_wakeup_ms=None,
        short_circuit_kind="none",
    )


__all__ = [
    "ProduceSkipCheckResult",
    "_has_special_building_pending_work",
    "compute_earliest_factory_wakeup_ms",
    "evaluate_produce_skip_decision",
    "extract_farm_seed_demands",
    "extract_order_demands_and_priorities",
    "resolve_active_demand_rows",
    "resolve_disabled_regular_factories",
    "resolve_regular_targets_from_projection",
    "resolve_schedulable_factory_snapshots",
]
