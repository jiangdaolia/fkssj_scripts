"""空厂畅通秒产原地补满、非空厂空位补秒产与按消耗定向回补执行动作。"""

from __future__ import annotations

from collections.abc import Collection, Mapping
import math
from typing import Any

from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    plan_empty_building_instant_topups,
    plan_non_empty_building_instant_slot_fill,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    compute_queue_next_claim_at_ms,
    decay_slot1_remaining_s,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    raise_if_interrupted,
)
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
    _click_queue_single_no_probe,
    _read_detail_card_truth,
)
from backend.engine.modules.island.factory_unified.runtime import UnifiedProduceRuntime
from backend.engine.recipe_dag import RecipeNode


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def _has_unrecoverable_base_shortage(
    node: RecipeNode,
    raw_inventory: Mapping[str, int],
    recipes: Mapping[str, RecipeNode],
) -> bool:
    """判断配方是否直接缺失不可由常规厂产出的基础原料/农作物（CODING_STANDARDS #1）。"""
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        if raw_inventory.get(ing_name, 0) >= int(req_qty):
            continue
        ing_node = recipes.get(ing_name)
        if ing_node is None or ing_node.category != "crafted":
            return True
    return False


def top_up_empty_building_instants(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: _FactoryRingNavigator,
    *,
    scroll_state: dict[str, bool] | None = None,
    already_selected_item: str | None = None,
) -> tuple[int, dict[str, int], dict[str, int], bool]:
    """在当前已打开的空队列常规厂内，调用 `plan_empty_building_instant_topups` 原地补满已知秒产。

    返回 `(总产出件数, 实际消耗原料映射, 实际产出明细映射, 是否因不可产基础原料/农作物阻塞)`。
    """
    fac = _fac_module()
    if (
        official_name not in runtime.empty_buildings
        or official_name in runtime.slot1_blocked_buildings
    ):
        return 0, {}, {}, False

    bldg_ordered = fac.ordered_recipes_for_building(runtime.ctx.recipes, official_name)
    local_scroll = scroll_state if scroll_state is not None else {"row3": False}
    total_crafted = 0
    consumed_total: dict[str, int] = {}
    produced_total: dict[str, int] = {}
    attempted_items: set[str] = set()
    cur_selected = already_selected_item
    had_unrecoverable_shortage = False

    for _ in range(max(1, len(bldg_ordered)) + 2):
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break
        if (
            official_name in runtime.slot1_blocked_buildings
            or official_name not in runtime.empty_buildings
        ):
            break

        regular_targets = runtime.current_regular_targets()
        actions = plan_empty_building_instant_topups(
            official_name,
            recipes=runtime.ctx.recipes,
            targets=regular_targets,
            raw_inventory=runtime.raw_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            permanent_instant_items=runtime.effective_instant_items,
            unlocked_items_by_building=runtime.current_unlocked_map() or None,
            disabled_factories=runtime.disabled_factories,
            is_building_empty=True,
            stock_cap=runtime.proj.native_stock_cap,
            order_demands=(
                runtime.order_demands if runtime.fac_proj.demand_produce_enabled else None
            ),
        )
        next_action = next(
            (a for a in actions if a.item not in attempted_items and a.quantity > 0),
            None,
        )
        if next_action is None:
            break

        attempted_items.add(next_action.item)
        node = runtime.ctx.recipes.get(next_action.item)
        if node is None:
            continue
        slot_idx = fac.resolve_recipe_slot_index(
            node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        cap = (
            min(node.stock_cap, runtime.proj.native_stock_cap)
            if node.stock_cap > 0
            else runtime.proj.native_stock_cap
        )

        fac._select_recipe_slot_fac(
            runtime.ctx,
            official_name=official_name,
            node=node,
            slot_fallback_idx=slot_idx,
            is_instant_mode=True,
            ordered_recipes=bldg_ordered,
            scroll_state=local_scroll,
            already_selected=(cur_selected == node.item),
        )
        cur_selected = node.item
        det_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = det_frame
        obs_stock, _obs_ings, _obs_cap = _read_detail_card_truth(
            runtime.ctx,
            det_frame,
            node,
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
        )

        if runtime.ctx.ledger is not None and runtime.ctx.ledger.gap_plan is not None:
            live_order_gap = max(
                0,
                int(runtime.ctx.ledger.gap_plan.factory_net_gaps.get(node.item, 0)),
            )
            if (
                node.item in runtime.order_demands
                and live_order_gap < runtime.order_demands[node.item]
            ):
                runtime.order_demands[node.item] = live_order_gap

        cur_raw = runtime.raw_inventory.get(node.item, 0)
        base_t = min(max(0, int(regular_targets.get(node.item, 0))), cap)
        ord_t = (
            min(cap, cur_raw + runtime.order_demands.get(node.item, 0))
            if (
                runtime.fac_proj.demand_produce_enabled
                and runtime.order_demands.get(node.item, 0) > 0
            )
            else 0
        )
        target_cap = max(base_t, ord_t)
        fresh_need = max(0, target_cap - cur_raw)
        if fresh_need <= 0:
            if cur_raw >= cap:
                runtime.stock_capped_hit.add(node.item)
            continue

        if obs_stock is not None:
            local_instant_out: dict[str, int] = {}
            b_delta, b_outcome, b_frame, b_preempt = (
                fac._batch_instant_craft_in_place_fac(
                    runtime.ctx,
                    runtime.state,
                    official_name=official_name,
                    node=node,
                    cap=target_cap,
                    target_need=fresh_need,
                    act_idx=slot_idx,
                    already_selected=True,
                    ordered_recipes=bldg_ordered,
                    scroll_state=local_scroll,
                    total_locked={},
                    working_inventory=runtime.raw_inventory,
                    free_slots_by_building=runtime.free_slots_by_building,
                    slot1_blocked_buildings=runtime.slot1_blocked_buildings,
                    live_calibrated_items=runtime.live_calibrated_items,
                    instant_restocked=local_instant_out,
                    action_evidences=runtime.action_evidences,
                    effective_instant_items=runtime.effective_instant_items,
                    prior_observed=runtime.prior_observed,
                    newly_observed_instant=runtime.newly_observed_instant,
                    label_prefix="task_produce",
                )
            )
            if b_frame is not None:
                navigator.frame = b_frame
            if b_delta > 0:
                runtime.consecutive_no_change = 0
                total_crafted += b_delta
                produced_total[node.item] = produced_total.get(node.item, 0) + b_delta
                runtime.record_instant_production(official_name, node.item, b_delta)
                runtime.effective_instant_items.update(
                    runtime.state.permanent.permanent_instant_items
                )
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        consumed_total[ing_name] = (
                            consumed_total.get(ing_name, 0) + b_delta * int(req_qty)
                        )
            if b_preempt or b_outcome == "preempted":
                runtime.preempted_now = True
                break
            if b_outcome in ("demoted_long", "slot1_blocked"):
                runtime.empty_buildings.discard(official_name)
                runtime.non_empty_buildings.add(official_name)
                runtime.slot1_blocked_buildings.add(official_name)
                break
            if b_outcome == "stock_cap":
                runtime.stock_capped_hit.add(node.item)
                runtime.raw_inventory[node.item] = max(
                    runtime.raw_inventory.get(node.item, 0), target_cap
                )
            elif b_outcome == "shortage":
                runtime.shortage_items_hit.add(node.item)
                if _has_unrecoverable_base_shortage(
                    node, runtime.raw_inventory, runtime.ctx.recipes
                ):
                    had_unrecoverable_shortage = True
            elif b_outcome == "no_change":
                if runtime.record_no_change():
                    break
        else:
            yield_per = max(1, node.yield_per_batch)
            clicks_needed = math.ceil(fresh_need / yield_per)
            already_sel = True
            for _ in range(clicks_needed):
                if (
                    runtime.preempted_now
                    or runtime.no_change_limit_hit
                    or runtime.ctx.should_preempt()
                ):
                    if runtime.ctx.should_preempt():
                        runtime.preempted_now = True
                    break
                if fac._compute_max_affordable_fac(node, runtime.raw_inventory, {}) < 1:
                    if _has_unrecoverable_base_shortage(
                        node, runtime.raw_inventory, runtime.ctx.recipes
                    ):
                        had_unrecoverable_shortage = True
                    break
                outcome, obs_flag, ev = fac._try_click_produce_once_fac(
                    runtime.ctx,
                    official_name=official_name,
                    node=node,
                    slot_fallback_idx=slot_idx,
                    is_instant_mode=True,
                    ordered_recipes=bldg_ordered,
                    scroll_state=local_scroll,
                    live_calibrated_items=runtime.live_calibrated_items,
                    working_stock=runtime.raw_inventory,
                    working_stock_is_raw=True,
                    already_selected=already_sel,
                )
                already_sel = True
                if outcome == "preempted":
                    runtime.preempted_now = True
                    break
                if outcome == "already_satisfied":
                    break
                if outcome == "shortage":
                    runtime.shortage_items_hit.add(node.item)
                    if _has_unrecoverable_base_shortage(
                        node, runtime.raw_inventory, runtime.ctx.recipes
                    ):
                        had_unrecoverable_shortage = True
                    break
                if outcome == "queue_full":
                    runtime.free_slots_by_building[official_name] = 0
                    runtime.empty_buildings.discard(official_name)
                    runtime.non_empty_buildings.add(official_name)
                    break
                if outcome == "stock_cap":
                    runtime.stock_capped_hit.add(node.item)
                    break
                if outcome == "no_change":
                    if runtime.record_no_change():
                        break
                    continue
                runtime.consecutive_no_change = 0
                if ev is not None:
                    runtime.action_evidences.append(ev)
                fac._deduct_ingredients_fac(node, runtime.raw_inventory)
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        consumed_total[ing_name] = (
                            consumed_total.get(ing_name, 0) + int(req_qty)
                        )
                produced = max(1, node.yield_per_batch)
                if outcome == "crafted_instant":
                    runtime.raw_inventory[node.item] = (
                        runtime.raw_inventory.get(node.item, 0) + produced
                    )
                    total_crafted += produced
                    produced_total[node.item] = (
                        produced_total.get(node.item, 0) + produced
                    )
                    runtime.record_instant_production(official_name, node.item, produced)
                    if obs_flag and node.item not in runtime.prior_observed:
                        runtime.effective_instant_items.add(node.item)
                        runtime.newly_observed_instant.add(node.item)
                        b_res_inst = runtime.ensure_building_result(official_name)
                        if node.item not in b_res_inst.newly_observed_instant_items:
                            runtime.update_building_result(
                                official_name,
                                newly_observed_instant_items=(
                                    *b_res_inst.newly_observed_instant_items,
                                    node.item,
                                ),
                            )
                else:
                    runtime.in_progress_by_item[node.item] = (
                        runtime.in_progress_by_item.get(node.item, 0) + produced
                    )
                    q_list = runtime.queue_slots_by_building.setdefault(
                        official_name, []
                    )
                    q_list.append(node.item)
                    runtime.free_slots_by_building[official_name] = max(
                        0, DEFAULT_QUEUE_CAPACITY - len(q_list)
                    )
                    runtime.empty_buildings.discard(official_name)
                    runtime.non_empty_buildings.add(official_name)
                    runtime.record_long_queue(
                        official_name, node.item, produced, is_order=False
                    )
                    break

    return total_crafted, consumed_total, produced_total, had_unrecoverable_shortage


def fill_non_empty_building_instant_slots(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: _FactoryRingNavigator,
    *,
    scroll_state: dict[str, bool] | None = None,
    allowed_items: Collection[str] | None = None,
) -> dict[str, int]:
    """非空厂利用剩余空位（直到 6/6）补排本厂低于水位的已知秒产，绝不取消原队。"""
    fac = _fac_module()
    cur_slots = runtime.queue_slots_by_building.setdefault(official_name, [])
    occupied = len(cur_slots)
    if occupied <= 0 or occupied >= DEFAULT_QUEUE_CAPACITY:
        return {}

    regular_targets = runtime.current_regular_targets()
    fill_actions = plan_non_empty_building_instant_slot_fill(
        official_name,
        occupied_slots=occupied,
        recipes=runtime.ctx.recipes,
        targets=regular_targets,
        raw_inventory=runtime.raw_inventory,
        reserved_inventory=runtime.reserved_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=runtime.current_unlocked_map() or None,
        disabled_factories=runtime.disabled_factories,
        allowed_items=allowed_items,
        queue_capacity=DEFAULT_QUEUE_CAPACITY,
        stock_cap=runtime.proj.native_stock_cap,
    )
    if not fill_actions:
        return {}

    bldg_ordered = fac.ordered_recipes_for_building(runtime.ctx.recipes, official_name)
    local_scroll = scroll_state if scroll_state is not None else {"row3": False}
    consumed: dict[str, int] = {}

    for action in fill_actions:
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or len(cur_slots) >= DEFAULT_QUEUE_CAPACITY
        ):
            break
        node = runtime.ctx.recipes.get(action.item)
        if node is None:
            continue
        slot_idx = fac.resolve_recipe_slot_index(
            node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        already_sel = False
        for _ in range(action.quantity):
            if (
                runtime.preempted_now
                or runtime.no_change_limit_hit
                or len(cur_slots) >= DEFAULT_QUEUE_CAPACITY
            ):
                break
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
                break
            outcome, _rem_s, ev, post_f = _click_queue_single_no_probe(
                runtime.ctx,
                runtime.state,
                official_name=official_name,
                node=node,
                slot_fallback_idx=slot_idx,
                ordered_recipes=bldg_ordered,
                scroll_state=local_scroll,
                already_selected=already_sel,
                raw_inventory=runtime.raw_inventory,
                reserved_inventory=runtime.reserved_inventory,
                live_calibrated_items=runtime.live_calibrated_items,
                allow_instant_promotion=False,
            )
            navigator.frame = post_f
            already_sel = True
            if outcome == "preempted":
                runtime.preempted_now = True
                break
            if outcome == "queue_full":
                runtime.free_slots_by_building[official_name] = 0
                break
            if outcome == "reserved_yield":
                break
            if outcome in (
                "stock_cap",
                "shortage_modal",
                "shortage",
                "already_satisfied",
            ):
                if outcome == "stock_cap":
                    runtime.stock_capped_hit.add(node.item)
                elif outcome == "shortage_modal":
                    runtime.shortage_items_hit.add(node.item)
                    runtime.shortage_modal_items_hit.add(node.item)
                elif outcome == "shortage":
                    runtime.shortage_items_hit.add(node.item)
                break
            if outcome == "no_change":
                if runtime.record_no_change():
                    break
                continue

            runtime.consecutive_no_change = 0
            if ev is not None:
                runtime.action_evidences.append(ev)
            fac._deduct_ingredients_fac(node, runtime.raw_inventory)
            for ing_name, req_qty in node.ingredients:
                if req_qty > 0:
                    consumed[ing_name] = consumed.get(ing_name, 0) + int(req_qty)
            produced = max(1, node.yield_per_batch)
            runtime.in_progress_by_item[node.item] = (
                runtime.in_progress_by_item.get(node.item, 0) + produced
            )
            cur_slots.append(node.item)
            runtime.free_slots_by_building[official_name] = max(
                0, DEFAULT_QUEUE_CAPACITY - len(cur_slots)
            )
            runtime.record_long_queue(official_name, node.item, produced, is_order=False)

    now_fill_ms = runtime.ctx.now_ms()
    prev_b = runtime.state.dynamic.buildings.get(official_name)
    slot1_rem = decay_slot1_remaining_s(prev_b, now_fill_ms)
    prev_next_claim = prev_b.next_claim_at_ms if prev_b is not None else None
    recomputed_claim = (
        prev_next_claim
        if prev_next_claim is not None
        else compute_queue_next_claim_at_ms(
            now_ms=now_fill_ms,
            queue_slots=tuple(cur_slots),
            slot1_remaining_s=slot1_rem,
            daily=runtime.state.daily,
            permanent_instant_items=runtime.effective_instant_items,
            recipes=runtime.ctx.recipes,
        )
    )
    runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
        official_name=official_name,
        queue_slots=tuple(cur_slots),
        slot1_remaining_s=slot1_rem,
        recorded_at_ms=now_fill_ms,
        queue_capacity=DEFAULT_QUEUE_CAPACITY,
        level=runtime.building_levels.get(official_name),
        next_claim_at_ms=recomputed_claim,
    )
    persist_factory_progress_state(runtime.ctx, runtime.state)
    runtime.update_building_result(
        official_name,
        free_slots_after=runtime.free_slots_by_building.get(official_name, 0),
    )
    return consumed


def drain_consumed_empty_instant_refills(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
) -> None:
    """按消耗精准定向回补仍为空队列且低于目标水位的其他空厂秒产（无消耗 0 点击）。"""
    fac = _fac_module()
    max_refill_hops = max(12, 3 * max(1, len(runtime.visited_order)))
    for _ in range(max_refill_hops):
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or not runtime.pending_refill_empty_buildings
        ):
            break
        regular_targets = runtime.current_regular_targets()
        eligible_refills: list[str] = []
        for cand_b in list(runtime.pending_refill_empty_buildings):
            if (
                cand_b not in runtime.empty_buildings
                or cand_b in runtime.disabled_set
                or cand_b in runtime.refill_stalled_buildings
            ):
                runtime.pending_refill_empty_buildings.discard(cand_b)
                continue
            plan_acts = plan_empty_building_instant_topups(
                cand_b,
                recipes=runtime.ctx.recipes,
                targets=regular_targets,
                raw_inventory=runtime.raw_inventory,
                in_progress_by_item=runtime.in_progress_by_item,
                permanent_instant_items=runtime.effective_instant_items,
                unlocked_items_by_building=runtime.current_unlocked_map() or None,
                disabled_factories=runtime.disabled_factories,
                is_building_empty=True,
                stock_cap=runtime.proj.native_stock_cap,
                order_demands=(
                    runtime.order_demands
                    if runtime.fac_proj.demand_produce_enabled
                    else None
                ),
            )
            if plan_acts:
                eligible_refills.append(cand_b)
            else:
                runtime.pending_refill_empty_buildings.discard(cand_b)

        if not eligible_refills:
            break

        if navigator.building in eligible_refills:
            target_bldg = navigator.building
        else:
            cur_pos = (
                runtime.visited_order.index(navigator.building)
                if navigator.building in runtime.visited_order
                else 0
            )
            n_ring = max(1, len(runtime.visited_order))
            eligible_refills.sort(
                key=lambda b: (
                    min(
                        (runtime.visited_order.index(b) - cur_pos) % n_ring,
                        (cur_pos - runtime.visited_order.index(b)) % n_ring,
                    )
                    if b in runtime.visited_order
                    else 999,
                    b,
                )
            )
            target_bldg = eligible_refills[0]

        runtime.pending_refill_empty_buildings.discard(target_bldg)
        if not navigator.navigate_to(
            target_bldg,
            ring_size_hint=len(runtime.visited_order),
            stage_prefix="task_produce_refill",
        ):
            if navigator.preempted:
                runtime.preempted_now = True
            break

        obs_occ = fac._observed_queue_occupied_fac(runtime.ctx, navigator.frame)
        if obs_occ > 0:
            runtime.empty_buildings.discard(target_bldg)
            runtime.non_empty_buildings.add(target_bldg)
            runtime.slot1_blocked_buildings.add(target_bldg)
            runtime.free_slots_by_building[target_bldg] = max(
                0, DEFAULT_QUEUE_CAPACITY - obs_occ
            )
            continue

        crafted_cnt, sub_consumed, sub_produced, unrecoverable_shortage = (
            top_up_empty_building_instants(runtime, target_bldg, navigator)
        )
        if crafted_cnt <= 0:
            # 仅在直接缺失不可产基础原料/农作物或连续无变化上限时记为本轮不可恢复；
            # 若因已达水位/上限或次级制作材料暂缺仅当步跳过，保留后续消耗再回补机会（CODING_STANDARDS #1）。
            if unrecoverable_shortage or runtime.no_change_limit_hit:
                runtime.refill_stalled_buildings.add(target_bldg)
        else:
            runtime.enqueue_consumed_other_empty_refills(
                sub_consumed, current_building=target_bldg
            )
            runtime.enqueue_unlocked_downstream_empty_instants(
                sub_produced, current_building=target_bldg
            )
