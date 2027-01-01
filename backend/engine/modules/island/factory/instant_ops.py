"""空厂已知秒产有界 OCR 复核闭环与 Wave 1 跨厂级联秒产收敛（ADR-0024）。

核心契约：
1. 空厂内先把本厂所有缺口且原料充足的已知秒产一次性全部点完（全程 0 次点击「可领取」气泡）；
2. 等待队列清空后执行一遍整厂 OCR 复核本厂库存（绿格字模 + 低置信详情卡，无绿格时读详情卡真值）；
3. 若因连点吞点等原因仍有未满且原料充足的已知秒产，继续补点并再行 OCR 复核，直至本厂秒产全满；
4. 严格防呆：最多 3 轮，且任一轮出现 0 增长立即停止；
5. `drain_consumed_empty_instant_refills` 仅用于 Wave 1 首圈后的跨厂级联秒产收敛（Wave 2 零跨厂折返）。
"""

from __future__ import annotations

from backend.engine.modules.island.factory.layout import FACTORY_QUEUE_ROI
from backend.engine.modules.island.factory.vision import (
    detect_unlocked_green_recipe_cells,
    ordered_recipes_for_building,
    resolve_recipe_slot_index,
)
from backend.engine.modules.island.factory.ledger_sync import (
    compute_max_affordable_fac,
    deduct_ingredients_fac,
    observed_queue_occupied_fac,
)
from backend.engine.modules.island.factory.navigation import (
    dismiss_shortage_modal_fac,
    select_recipe_slot_fac,
)
from backend.engine.modules.island.factory.produce_ops import (
    batch_instant_craft_in_place_fac,
    try_click_produce_once_fac,
)

from collections.abc import Mapping, Sequence
import logging
import math
from typing import Any

from backend.engine.core.contracts import ActionEvidence
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    list_unfulfilled_building_instant_items,
    plan_empty_building_instant_topups,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    compute_queue_next_claim_at_ms,
)
from backend.engine.modules.island.factory.stock_scan import (
    read_detail_card_snapshot,
    read_detail_card_truth,
    scan_factory_green_cells_with_badge_digits,
    sync_detail_card_truth,
)
from backend.engine.shared.time_utils import parse_named_counts
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
)
from backend.engine.shared.vision_io import sleep_preemptible
from backend.engine.modules.island.factory.collect_ops import FactoryRingNavigator
from backend.engine.modules.island.factory.click_ops import (
    expand_queue_slots,
    observe_building_panel_queue,
    resolve_entry_queue_under_5s,
)
from backend.engine.modules.island.factory.runtime import UnifiedProduceRuntime
from backend.engine.recipe_dag import RecipeNode

DEFAULT_BUILDING_INSTANT_OCR_MAX_ROUNDS: int = 3
logger = logging.getLogger(__name__)




def has_unrecoverable_base_shortage(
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


def _wait_queue_empty_no_claim(
    runtime: UnifiedProduceRuntime,
    navigator: FactoryRingNavigator,
    *,
    max_polls: int = 25,
    poll_s: float = 0.4,
) -> bool:
    """等待当前空厂秒产连点后的队列清空（全程 0 气泡点击，支持 50ms 软抢占）。

    返回 True 表示已清空（或未阻塞），False 表示发生软抢占或仍非空。
    """
    frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
    navigator.frame = frame
    dismiss_shortage_modal_fac(runtime.ctx, frame)
    for _ in range(max_polls):
        if observed_queue_occupied_fac(runtime.ctx, frame) <= 0:
            return True
        if sleep_preemptible(runtime.ctx, poll_s):
            runtime.preempted_now = True
            return False
        frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = frame
    return observed_queue_occupied_fac(runtime.ctx, frame) <= 0


def _verify_building_stocks_via_ocr(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    ordered_recipes: Sequence[RecipeNode],
    clicked_items: Sequence[str],
    scroll_state: dict[str, bool],
    last_selected_item: str | None,
) -> tuple[dict[str, int], str | None]:
    """整厂 OCR 复核本厂库存（不点气泡）：有绿格走一屏字模+低置信详情卡，无绿格读详情卡真值。"""
    frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
    navigator.frame = frame
    green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
    refreshed: dict[str, int] = {}
    cur_selected = last_selected_item

    if green_cells and ordered_recipes:
        scan_res = scan_factory_green_cells_with_badge_digits(
            runtime.ctx,
            frame,
            official_name=official_name,
            ordered_recipes=ordered_recipes,
            green_cells=green_cells,
            level=runtime.building_levels.get(official_name),
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
            label_prefix="task_produce_instant_ocr",
        )
        navigator.frame = scan_res.latest_frame
        refreshed.update(scan_res.bldg_stock)
        if scan_res.bldg_unlocked:
            runtime.unlocked_by_building[official_name] = set(scan_res.bldg_unlocked)
            runtime.state.daily.unlocked_items_by_building[official_name] = tuple(
                sorted(scan_res.bldg_unlocked)
            )
        runtime.record_building_stock_snapshot(
            official_name, scan_res.bldg_stock, scan_res.bldg_stock_cap
        )
        # 绿格详情兜底可能改变过选中格，安全重置选中跟踪
        if scan_res.detail_fallback_items:
            cur_selected = scan_res.detail_fallback_items[-1]
        return refreshed, cur_selected

    # 无绿格（如离线纯色合成帧）：对本轮点过的每个品复读详情卡真值，确保不漏检吞点
    seen_clicked: list[str] = []
    for item_name in clicked_items:
        if item_name not in seen_clicked:
            seen_clicked.append(item_name)

    for item_name in seen_clicked:
        node = runtime.ctx.recipes.get(item_name)
        if node is None:
            continue
        if cur_selected != item_name:
            slot_idx = resolve_recipe_slot_index(
                node, ordered_recipes=ordered_recipes, fallback_idx=0
            )
            select_recipe_slot_fac(
                runtime.ctx,
                official_name=official_name,
                node=node,
                slot_fallback_idx=slot_idx,
                is_instant_mode=True,
                ordered_recipes=ordered_recipes,
                scroll_state=scroll_state,
                already_selected=False,
            )
            cur_selected = item_name
            frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
            navigator.frame = frame
        obs_stock, _obs_ings, obs_cap = read_detail_card_truth(
            runtime.ctx,
            frame,
            node,
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
        )
        if obs_stock is not None:
            refreshed[item_name] = max(0, int(obs_stock))
        if obs_cap is not None:
            runtime.record_building_stock_snapshot(official_name, None, obs_cap)

    if refreshed:
        runtime.record_building_stock_snapshot(official_name, refreshed)
    return refreshed, cur_selected


def _persist_blocked_queue_snapshot(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    blk_slots: tuple[str, ...],
) -> None:
    """将自愈降级或跨槽阻塞后的非空队列同步写入动态账本，防止 Wave 2 误判为空厂再排货。"""
    runtime.empty_buildings.discard(official_name)
    runtime.non_empty_buildings.add(official_name)
    runtime.slot1_blocked_buildings.add(official_name)
    runtime.queue_slots_by_building[official_name] = list(blk_slots)
    runtime.free_slots_by_building[official_name] = max(
        0, DEFAULT_QUEUE_CAPACITY - len(blk_slots)
    )
    now_blk_ms = runtime.ctx.now_ms()
    blk_next_claim = compute_queue_next_claim_at_ms(
        now_ms=now_blk_ms,
        queue_slots=blk_slots,
        slot1_remaining_s=None,
        daily=runtime.state.daily,
        permanent_instant_items=runtime.effective_instant_items,
        recipes=runtime.ctx.recipes,
    )
    runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
        official_name=official_name,
        queue_slots=blk_slots,
        slot1_remaining_s=None,
        recorded_at_ms=now_blk_ms,
        queue_capacity=DEFAULT_QUEUE_CAPACITY,
        level=runtime.building_levels.get(official_name),
        next_claim_at_ms=blk_next_claim,
    )
    persist_factory_progress_state(runtime.ctx, runtime.state)


def _probe_suspected_short_instants(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    suspected_short_instants: Sequence[str],
    regular_targets: Mapping[str, int],
    bldg_ordered: Sequence[RecipeNode],
    local_scroll: dict[str, bool],
    cur_selected: str | None,
    bldg_blocked_items: set[str],
) -> tuple[bool, str | None, bool]:
    """ADR-0030：对内存认为缺料的未满秒产品主动点击详情卡读真值，返回 `(unlocked_by_detail, cur_selected, had_unrecoverable)`。"""
    unlocked_by_detail = False
    had_unrecoverable = False

    for cand_item in suspected_short_instants:
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break
        cand_node = runtime.ctx.recipes.get(cand_item)
        if cand_node is None:
            continue
        if compute_max_affordable_fac(cand_node, runtime.raw_inventory, {}) >= 1:
            unlocked_by_detail = True
            continue
        cand_slot = resolve_recipe_slot_index(
            cand_node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        select_recipe_slot_fac(
            runtime.ctx,
            official_name=official_name,
            node=cand_node,
            slot_fallback_idx=cand_slot,
            is_instant_mode=True,
            ordered_recipes=bldg_ordered,
            scroll_state=local_scroll,
            already_selected=(cur_selected == cand_node.item),
        )
        cur_selected = cand_node.item
        cand_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = cand_frame
        cand_stock_obs, cand_ings_obs, cand_cap_obs = read_detail_card_snapshot(
            runtime.ctx, cand_frame, cand_node
        )
        # 仅向上或补缺失同步成品库存，避免进厂放行未领气泡时被详情卡旧数字回退；
        # 配方原料真值（如满仓基础原料）始终无条件同步。
        prev_cand_stock = runtime.raw_inventory.get(cand_node.item)
        safe_cand_stock = (
            cand_stock_obs
            if (
                cand_stock_obs is not None
                and (
                    prev_cand_stock is None
                    or int(cand_stock_obs) >= int(prev_cand_stock)
                )
            )
            else None
        )
        sync_detail_card_truth(
            runtime.ctx,
            runtime.state,
            cand_node,
            obs_stock=safe_cand_stock,
            obs_ings=cand_ings_obs,
            raw_inventory=runtime.raw_inventory,
        )
        if cand_cap_obs is not None:
            runtime.record_building_stock_snapshot(official_name, None, cand_cap_obs)
        cand_cap = (
            min(cand_node.stock_cap, runtime.proj.native_stock_cap)
            if cand_node.stock_cap > 0
            else runtime.proj.native_stock_cap
        )
        cand_raw = runtime.raw_inventory.get(cand_node.item, 0)
        live_cand_order_need = (
            int(
                runtime.current_demand_plan().crafted_net_demands.get(
                    cand_node.item, 0
                )
            )
            if (runtime.fac_proj.demand_produce_enabled and runtime.demand_rows)
            else 0
        )
        if cand_node.item in runtime.order_demands or live_cand_order_need > 0:
            runtime.order_demands[cand_node.item] = live_cand_order_need
        cand_base_t = min(max(0, int(regular_targets.get(cand_node.item, 0))), cand_cap)
        cand_ord_t = (
            min(cand_cap, cand_raw + live_cand_order_need)
            if (runtime.fac_proj.demand_produce_enabled and live_cand_order_need > 0)
            else 0
        )
        cand_need = max(0, max(cand_base_t, cand_ord_t) - cand_raw)
        if cand_need <= 0:
            if cand_raw >= cand_cap:
                runtime.stock_capped_hit.add(cand_node.item)
            continue
        if compute_max_affordable_fac(cand_node, runtime.raw_inventory, {}) >= 1:
            unlocked_by_detail = True
        else:
            runtime.shortage_items_hit.add(cand_node.item)
            bldg_blocked_items.add(cand_node.item)
            runtime.instant_shortage_items_this_run.add(cand_node.item)
            if has_unrecoverable_base_shortage(
                cand_node, runtime.raw_inventory, runtime.ctx.recipes
            ):
                had_unrecoverable = True

    return unlocked_by_detail, cur_selected, had_unrecoverable


def _execute_batch_instant_action(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    node: RecipeNode,
    slot_idx: int,
    target_cap: int,
    fresh_need: int,
    bldg_ordered: Sequence[RecipeNode],
    local_scroll: dict[str, bool],
    bldg_blocked_items: set[str],
    round_reported_delta: dict[str, int],
    round_local_consumed: dict[str, int],
    consumed_total: dict[str, int],
    produced_total: dict[str, int],
) -> tuple[int, bool, bool, bool]:
    """执行已知详情库存时的原地定拍批量秒产，返回 `(crafted_delta, should_break, demoted_or_blocked, had_unrecoverable)`。"""
    local_instant_out: dict[str, int] = {}
    b_delta, b_outcome, b_frame, b_preempt = batch_instant_craft_in_place_fac(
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
        claim_bubble=False,
        max_verify_rounds=1,
    )
    if b_frame is not None:
        navigator.frame = b_frame
    if b_delta > 0:
        runtime.consecutive_no_change = 0
        round_reported_delta[node.item] = round_reported_delta.get(node.item, 0) + b_delta
        produced_total[node.item] = produced_total.get(node.item, 0) + b_delta
        runtime.record_instant_production(official_name, node.item, b_delta)
        runtime.effective_instant_items.update(
            runtime.state.permanent.permanent_instant_items
        )
        for ing_name, req_qty in node.ingredients:
            if req_qty > 0:
                qty_used = b_delta * int(req_qty)
                consumed_total[ing_name] = consumed_total.get(ing_name, 0) + qty_used
                round_local_consumed[ing_name] = (
                    round_local_consumed.get(ing_name, 0) + qty_used
                )
    if b_preempt or b_outcome == "preempted":
        runtime.preempted_now = True
        return b_delta, True, False, False
    if (
        b_outcome in ("demoted_long", "slot1_blocked")
        or official_name in runtime.slot1_blocked_buildings
    ):
        obs_occ_blk = max(
            1,
            DEFAULT_QUEUE_CAPACITY
            - runtime.free_slots_by_building.get(
                official_name, DEFAULT_QUEUE_CAPACITY - 1
            ),
        )
        obs_q_map_blk: dict[str, int] = {}
        if b_frame is not None:
            obs_occ_blk = max(
                obs_occ_blk,
                observed_queue_occupied_fac(runtime.ctx, b_frame),
            )
            obs_q_map_blk = parse_named_counts(
                ocr_roi(
                    runtime.ctx,
                    b_frame,
                    FACTORY_QUEUE_ROI,
                    roi_name="factory_queue",  # type: ignore[arg-type]
                )
            )
        if obs_q_map_blk:
            blk_slots = expand_queue_slots(
                None,
                obs_q_map_blk,
                queue_occupied=max(obs_occ_blk, sum(obs_q_map_blk.values())),
            )
        else:
            blk_slots = tuple([node.item] * min(DEFAULT_QUEUE_CAPACITY, obs_occ_blk))
        _persist_blocked_queue_snapshot(runtime, official_name, blk_slots)
        return b_delta, True, True, False

    had_unrecoverable = False
    if b_outcome == "stock_cap":
        runtime.stock_capped_hit.add(node.item)
        runtime.raw_inventory[node.item] = max(
            runtime.raw_inventory.get(node.item, 0), target_cap
        )
        bldg_blocked_items.add(node.item)
    elif b_outcome == "shortage":
        runtime.shortage_items_hit.add(node.item)
        bldg_blocked_items.add(node.item)
        runtime.instant_shortage_items_this_run.add(node.item)
        if has_unrecoverable_base_shortage(
            node, runtime.raw_inventory, runtime.ctx.recipes
        ):
            had_unrecoverable = True
    elif b_outcome == "no_change":
        if runtime.record_no_change():
            return b_delta, True, False, had_unrecoverable

    return b_delta, False, False, had_unrecoverable


def _execute_fallback_single_click_instant_action(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    *,
    node: RecipeNode,
    slot_idx: int,
    fresh_need: int,
    bldg_ordered: Sequence[RecipeNode],
    local_scroll: dict[str, bool],
    bldg_blocked_items: set[str],
    round_reported_delta: dict[str, int],
    round_local_consumed: dict[str, int],
    consumed_total: dict[str, int],
    produced_total: dict[str, int],
) -> tuple[int, bool, bool]:
    """无详情卡库存读数时的逐次安全点击秒产回退，返回 `(crafted_delta, demoted_or_blocked, had_unrecoverable)`。"""
    yield_per = max(1, node.yield_per_batch)
    clicks_needed = math.ceil(fresh_need / yield_per)
    already_sel = True
    crafted = 0
    demoted_or_blocked = False
    had_unrecoverable = False

    for _ in range(clicks_needed):
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break
        if compute_max_affordable_fac(node, runtime.raw_inventory, {}) < 1:
            if has_unrecoverable_base_shortage(
                node, runtime.raw_inventory, runtime.ctx.recipes
            ):
                had_unrecoverable = True
            break
        outcome, obs_flag, ev = try_click_produce_once_fac(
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
            claim_bubble_on_instant=False,
        )
        already_sel = True
        if outcome == "preempted":
            runtime.preempted_now = True
            break
        if outcome == "already_satisfied":
            break
        if outcome == "shortage":
            runtime.shortage_items_hit.add(node.item)
            bldg_blocked_items.add(node.item)
            runtime.instant_shortage_items_this_run.add(node.item)
            if has_unrecoverable_base_shortage(
                node, runtime.raw_inventory, runtime.ctx.recipes
            ):
                had_unrecoverable = True
            break
        if outcome == "queue_full":
            runtime.free_slots_by_building[official_name] = 0
            runtime.empty_buildings.discard(official_name)
            runtime.non_empty_buildings.add(official_name)
            demoted_or_blocked = True
            break
        if outcome == "stock_cap":
            runtime.stock_capped_hit.add(node.item)
            bldg_blocked_items.add(node.item)
            break
        if outcome == "no_change":
            if runtime.record_no_change():
                break
            continue
        runtime.consecutive_no_change = 0
        if ev is not None:
            runtime.action_evidences.append(ev)
        deduct_ingredients_fac(node, runtime.raw_inventory)
        for ing_name, req_qty in node.ingredients:
            if req_qty > 0:
                consumed_total[ing_name] = consumed_total.get(ing_name, 0) + int(req_qty)
                round_local_consumed[ing_name] = round_local_consumed.get(ing_name, 0) + int(
                    req_qty
                )
        produced = max(1, node.yield_per_batch)
        if outcome == "crafted_instant":
            runtime.raw_inventory[node.item] = (
                runtime.raw_inventory.get(node.item, 0) + produced
            )
            round_reported_delta[node.item] = round_reported_delta.get(node.item, 0) + produced
            crafted += produced
            produced_total[node.item] = produced_total.get(node.item, 0) + produced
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
            q_list = runtime.queue_slots_by_building.setdefault(official_name, [])
            q_list.append(node.item)
            blk_slots_s = tuple(q_list[:DEFAULT_QUEUE_CAPACITY])
            _persist_blocked_queue_snapshot(runtime, official_name, blk_slots_s)
            runtime.record_long_queue(official_name, node.item, produced, is_order=False)
            demoted_or_blocked = True
            break

    return crafted, demoted_or_blocked, had_unrecoverable


def _reconcile_round_ocr_growth(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    round_clicked_items: Sequence[str],
    round_reported_delta: Mapping[str, int],
    round_before_stock: Mapping[str, int],
    round_local_consumed: Mapping[str, int],
    verified_stock: Mapping[str, int],
    consumed_total: dict[str, int],
    produced_total: dict[str, int],
) -> tuple[int, int]:
    """合并晚落地增量并计算本轮净库存增长，返回 `(extra_crafted_total, round_actual_growth)`。"""
    extra_crafted = 0
    round_actual_growth = 0
    for item_name in round_clicked_items:
        reported = round_reported_delta.get(item_name, 0)
        before_q = round_before_stock.get(item_name, 0)
        ocr_verified = item_name in verified_stock
        after_q = verified_stock.get(
            item_name, runtime.raw_inventory.get(item_name, before_q)
        )
        gross_observed = max(
            0, (after_q - before_q) + round_local_consumed.get(item_name, 0)
        )
        extra_landed = max(0, gross_observed - reported)
        if extra_landed > 0:
            extra_crafted += extra_landed
            produced_total[item_name] = produced_total.get(item_name, 0) + extra_landed
            runtime.record_instant_production(official_name, item_name, extra_landed)
            node_e = runtime.ctx.recipes.get(item_name)
            if node_e is not None:
                for ing_name, req_qty in node_e.ingredients:
                    if req_qty > 0:
                        consumed_total[ing_name] = (
                            consumed_total.get(ing_name, 0) + extra_landed * int(req_qty)
                        )
            runtime.action_evidences.append(
                ActionEvidence(
                    kind="factory_instant_crafted",
                    summary=f"{official_name} OCR 复核补记秒产 {item_name}×{extra_landed}",
                    before=before_q,
                    after=after_q,
                    delta=extra_landed,
                    frame_id=navigator.frame.frame_id,
                )
            )
        # 当 OCR 复核已读到该品真实库存（ocr_verified=True）时，严格以真实观测增长 gross_observed
        # 判定是否 0 增长，禁止用乐观 reported 掩盖真实 0 增长导致空跑满 3 轮。
        round_actual_growth += gross_observed if ocr_verified else reported

    return extra_crafted, round_actual_growth


def _run_instant_topup_round_actions(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    round_actions: Sequence[Any],
    regular_targets: Mapping[str, int],
    bldg_ordered: Sequence[RecipeNode],
    local_scroll: dict[str, bool],
    cur_selected: str | None,
    bldg_blocked_items: set[str],
    consumed_total: dict[str, int],
    produced_total: dict[str, int],
) -> tuple[
    int,
    str | None,
    list[str],
    dict[str, int],
    dict[str, int],
    dict[str, int],
    bool,
    bool,
]:
    """执行单轮所有缺口且原料充足的已知秒产动作（全程 0 气泡点击）。"""
    round_crafted = 0
    round_clicked_items: list[str] = []
    round_before_stock: dict[str, int] = {}
    round_reported_delta: dict[str, int] = {}
    round_local_consumed: dict[str, int] = {}
    round_demoted_or_blocked = False
    had_unrecoverable = False

    for action in round_actions:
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
            round_demoted_or_blocked = True
            break

        node = runtime.ctx.recipes.get(action.item)
        if node is None:
            continue
        slot_idx = resolve_recipe_slot_index(
            node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        cap = (
            min(node.stock_cap, runtime.proj.native_stock_cap)
            if node.stock_cap > 0
            else runtime.proj.native_stock_cap
        )

        select_recipe_slot_fac(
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
        obs_stock, _obs_ings, obs_cap = read_detail_card_truth(
            runtime.ctx,
            det_frame,
            node,
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
        )
        if obs_cap is not None:
            runtime.record_building_stock_snapshot(official_name, None, obs_cap)

        cur_raw = runtime.raw_inventory.get(node.item, 0)
        live_order_need = (
            int(runtime.current_demand_plan().crafted_net_demands.get(node.item, 0))
            if (runtime.fac_proj.demand_produce_enabled and runtime.demand_rows)
            else 0
        )
        if node.item in runtime.order_demands or live_order_need > 0:
            runtime.order_demands[node.item] = live_order_need

        base_t = min(max(0, int(regular_targets.get(node.item, 0))), cap)
        ord_t = (
            min(cap, cur_raw + live_order_need)
            if (runtime.fac_proj.demand_produce_enabled and live_order_need > 0)
            else 0
        )
        target_cap = max(base_t, ord_t)
        fresh_need = max(0, target_cap - cur_raw)
        if fresh_need <= 0:
            if cur_raw >= cap:
                runtime.stock_capped_hit.add(node.item)
            continue

        if compute_max_affordable_fac(node, runtime.raw_inventory, {}) < 1:
            runtime.shortage_items_hit.add(node.item)
            if has_unrecoverable_base_shortage(
                node, runtime.raw_inventory, runtime.ctx.recipes
            ):
                had_unrecoverable = True
            continue

        round_clicked_items.append(node.item)
        round_before_stock[node.item] = cur_raw

        if obs_stock is not None:
            b_delta, should_brk, demoted, unrec = _execute_batch_instant_action(
                runtime,
                official_name,
                navigator,
                node=node,
                slot_idx=slot_idx,
                target_cap=target_cap,
                fresh_need=fresh_need,
                bldg_ordered=bldg_ordered,
                local_scroll=local_scroll,
                bldg_blocked_items=bldg_blocked_items,
                round_reported_delta=round_reported_delta,
                round_local_consumed=round_local_consumed,
                consumed_total=consumed_total,
                produced_total=produced_total,
            )
            round_crafted += b_delta
            had_unrecoverable = had_unrecoverable or unrec
            if demoted:
                round_demoted_or_blocked = True
            if should_brk:
                break
        else:
            f_delta, demoted, unrec = _execute_fallback_single_click_instant_action(
                runtime,
                official_name,
                node=node,
                slot_idx=slot_idx,
                fresh_need=fresh_need,
                bldg_ordered=bldg_ordered,
                local_scroll=local_scroll,
                bldg_blocked_items=bldg_blocked_items,
                round_reported_delta=round_reported_delta,
                round_local_consumed=round_local_consumed,
                consumed_total=consumed_total,
                produced_total=produced_total,
            )
            round_crafted += f_delta
            had_unrecoverable = had_unrecoverable or unrec
            if demoted:
                round_demoted_or_blocked = True

    return (
        round_crafted,
        cur_selected,
        round_clicked_items,
        round_before_stock,
        round_reported_delta,
        round_local_consumed,
        round_demoted_or_blocked,
        had_unrecoverable,
    )


def _record_verify_bound_stalled(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    bldg_blocked_items: set[str],
) -> None:
    """触达 0 增长或 3 轮上限后标记本波停滞并输出残留未满秒产告警。"""
    runtime.refill_stalled_buildings.add(official_name)
    runtime.pending_refill_empty_buildings.discard(official_name)
    remaining_after_bound = list_unfulfilled_building_instant_items(
        official_name,
        recipes=runtime.ctx.recipes,
        targets=runtime.current_regular_targets(),
        raw_inventory=runtime.raw_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=runtime.current_unlocked_map() or None,
        disabled_factories=runtime.disabled_factories,
        stock_cap=runtime.proj.native_stock_cap,
        demand_rows=runtime.demand_rows,
        demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
    )
    remaining_unblocked = [
        it
        for it in remaining_after_bound
        if it not in bldg_blocked_items
        and it not in runtime.instant_shortage_items_this_run
    ]
    if remaining_unblocked:
        logger.warning(
            "factory.instant_topup_verify_bound_reached building=%s remaining=%s",
            official_name,
            remaining_unblocked,
        )


def top_up_empty_building_instants(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    navigator: FactoryRingNavigator,
    *,
    scroll_state: dict[str, bool] | None = None,
    already_selected_item: str | None = None,
    max_verify_rounds: int = DEFAULT_BUILDING_INSTANT_OCR_MAX_ROUNDS,
) -> tuple[int, dict[str, int], dict[str, int], bool]:
    """在当前已打开的空队列常规厂内，执行「全点完（0 气泡）→ 等队空 → 整厂 OCR 复核 → 有界补点」闭环。

    防呆边界：最多 `max_verify_rounds`（默认 3）轮，且任一轮净增长 <= 0 立即停止。
    返回 `(总产出件数, 实际消耗原料映射, 实际产出明细映射, 是否因不可产基础原料/农作物阻塞)`。
    """
    if (
        official_name not in runtime.empty_buildings
        or official_name in runtime.slot1_blocked_buildings
    ):
        return 0, {}, {}, False

    bldg_ordered = ordered_recipes_for_building(runtime.ctx.recipes, official_name)
    local_scroll = scroll_state if scroll_state is not None else {"row3": False}
    total_crafted = 0
    consumed_total: dict[str, int] = {}
    produced_total: dict[str, int] = {}
    cur_selected = already_selected_item
    had_unrecoverable_shortage = False
    rounds_cap = max(1, int(max_verify_rounds))
    hit_verify_bound = False
    bldg_blocked_items: set[str] = set()

    for verify_round in range(rounds_cap):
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
        unlocked_map_arg = runtime.current_unlocked_map() or None
        actions = plan_empty_building_instant_topups(
            official_name,
            recipes=runtime.ctx.recipes,
            targets=regular_targets,
            raw_inventory=runtime.raw_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            permanent_instant_items=runtime.effective_instant_items,
            unlocked_items_by_building=unlocked_map_arg,
            disabled_factories=runtime.disabled_factories,
            is_building_empty=True,
            stock_cap=runtime.proj.native_stock_cap,
            demand_rows=runtime.demand_rows,
            demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
        )
        planned_items = {a.item for a in actions if a.quantity > 0}
        unfulfilled_instants = list_unfulfilled_building_instant_items(
            official_name,
            recipes=runtime.ctx.recipes,
            targets=regular_targets,
            raw_inventory=runtime.raw_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            permanent_instant_items=runtime.effective_instant_items,
            unlocked_items_by_building=unlocked_map_arg,
            disabled_factories=runtime.disabled_factories,
            stock_cap=runtime.proj.native_stock_cap,
            demand_rows=runtime.demand_rows,
            demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
        )
        suspected_short_instants = [
            it
            for it in unfulfilled_instants
            if it not in planned_items
            and it not in bldg_blocked_items
            and it not in runtime.instant_shortage_items_this_run
        ]
        if suspected_short_instants and getattr(runtime.ctx, "ports", None) is not None:
            unlocked_by_detail, cur_selected, probe_unrec = _probe_suspected_short_instants(
                runtime,
                official_name,
                navigator,
                suspected_short_instants=suspected_short_instants,
                regular_targets=regular_targets,
                bldg_ordered=bldg_ordered,
                local_scroll=local_scroll,
                cur_selected=cur_selected,
                bldg_blocked_items=bldg_blocked_items,
            )
            had_unrecoverable_shortage = had_unrecoverable_shortage or probe_unrec
            if runtime.preempted_now or runtime.no_change_limit_hit:
                break
            if unlocked_by_detail:
                actions = plan_empty_building_instant_topups(
                    official_name,
                    recipes=runtime.ctx.recipes,
                    targets=regular_targets,
                    raw_inventory=runtime.raw_inventory,
                    in_progress_by_item=runtime.in_progress_by_item,
                    permanent_instant_items=runtime.effective_instant_items,
                    unlocked_items_by_building=unlocked_map_arg,
                    disabled_factories=runtime.disabled_factories,
                    is_building_empty=True,
                    stock_cap=runtime.proj.native_stock_cap,
                    demand_rows=runtime.demand_rows,
                    demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
                )

        round_actions = [
            a
            for a in actions
            if a.quantity > 0
            and a.item not in bldg_blocked_items
            and a.item not in runtime.instant_shortage_items_this_run
        ]
        if not round_actions:
            break

        (
            round_crafted,
            cur_selected,
            round_clicked_items,
            round_before_stock,
            round_reported_delta,
            round_local_consumed,
            round_demoted_or_blocked,
            round_unrec,
        ) = _run_instant_topup_round_actions(
            runtime,
            official_name,
            navigator,
            round_actions=round_actions,
            regular_targets=regular_targets,
            bldg_ordered=bldg_ordered,
            local_scroll=local_scroll,
            cur_selected=cur_selected,
            bldg_blocked_items=bldg_blocked_items,
            consumed_total=consumed_total,
            produced_total=produced_total,
        )
        total_crafted += round_crafted
        had_unrecoverable_shortage = had_unrecoverable_shortage or round_unrec

        if (
            not round_clicked_items
            or runtime.preempted_now
            or runtime.no_change_limit_hit
            or round_demoted_or_blocked
        ):
            break

        queue_drained = _wait_queue_empty_no_claim(runtime, navigator)
        if runtime.preempted_now:
            break
        if not queue_drained:
            runtime.empty_buildings.discard(official_name)
            runtime.non_empty_buildings.add(official_name)
            runtime.slot1_blocked_buildings.add(official_name)
            break

        verified_stock, cur_selected = _verify_building_stocks_via_ocr(
            runtime,
            official_name,
            navigator,
            ordered_recipes=bldg_ordered,
            clicked_items=round_clicked_items,
            scroll_state=local_scroll,
            last_selected_item=cur_selected,
        )
        extra_crafted, round_actual_growth = _reconcile_round_ocr_growth(
            runtime,
            official_name,
            navigator,
            round_clicked_items=round_clicked_items,
            round_reported_delta=round_reported_delta,
            round_before_stock=round_before_stock,
            round_local_consumed=round_local_consumed,
            verified_stock=verified_stock,
            consumed_total=consumed_total,
            produced_total=produced_total,
        )
        total_crafted += extra_crafted
        persist_factory_progress_state(runtime.ctx, runtime.state)

        if round_actual_growth <= 0:
            hit_verify_bound = True
            break
        if verify_round + 1 >= rounds_cap:
            hit_verify_bound = True

    if hit_verify_bound:
        _record_verify_bound_stalled(runtime, official_name, bldg_blocked_items)

    bldg_snap_stock = {
        r.item: runtime.raw_inventory[r.item]
        for r in bldg_ordered
        if r.item in runtime.raw_inventory
    }
    if bldg_snap_stock:
        runtime.record_building_stock_snapshot(official_name, bldg_snap_stock)

    return total_crafted, consumed_total, produced_total, had_unrecoverable_shortage


def empty_building_needs_instant_refill(
    runtime: UnifiedProduceRuntime,
    building: str,
    *,
    regular_targets: Mapping[str, int],
    unlocked_map: Mapping[str, frozenset[str]] | None,
) -> bool:
    """判断空厂是否仍存在可补（或含未观测缺失原料待详情卡校真）的已知秒产缺口。"""
    plan_acts = plan_empty_building_instant_topups(
        building,
        recipes=runtime.ctx.recipes,
        targets=regular_targets,
        raw_inventory=runtime.raw_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=unlocked_map,
        disabled_factories=runtime.disabled_factories,
        is_building_empty=True,
        stock_cap=runtime.proj.native_stock_cap,
        demand_rows=runtime.demand_rows,
        demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
    )
    if any(
        a.item not in runtime.instant_shortage_items_this_run for a in plan_acts
    ):
        return True
    if getattr(runtime.ctx, "ports", None) is None:
        return False
    unfulfilled = list_unfulfilled_building_instant_items(
        building,
        recipes=runtime.ctx.recipes,
        targets=regular_targets,
        raw_inventory=runtime.raw_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=unlocked_map,
        disabled_factories=runtime.disabled_factories,
        stock_cap=runtime.proj.native_stock_cap,
        demand_rows=runtime.demand_rows,
        demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
    )
    for uf_item in unfulfilled:
        if uf_item in runtime.instant_shortage_items_this_run:
            continue
        uf_node = runtime.ctx.recipes.get(uf_item)
        if uf_node is not None and any(
            ing not in runtime.raw_inventory
            for ing, qty in uf_node.ingredients
            if qty > 0
        ):
            return True
    return False


def drain_consumed_empty_instant_refills(
    runtime: UnifiedProduceRuntime,
    navigator: FactoryRingNavigator,
) -> None:
    """跨厂级联秒产收敛与波尾空厂秒产补回：沿双向最短路径定向补满全部受影响空厂已知秒产。"""
    max_refill_hops = max(12, 3 * max(1, len(runtime.visited_order)))
    for _ in range(max_refill_hops):
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or not runtime.pending_refill_empty_buildings
        ):
            break
        regular_targets = runtime.current_regular_targets()
        unlocked_map = runtime.current_unlocked_map() or None
        eligible_refills: list[str] = []
        for cand_b in list(runtime.pending_refill_empty_buildings):
            if (
                cand_b not in runtime.empty_buildings
                or cand_b in runtime.disabled_set
                or cand_b in runtime.refill_stalled_buildings
            ):
                runtime.pending_refill_empty_buildings.discard(cand_b)
                continue
            if empty_building_needs_instant_refill(
                runtime,
                cand_b,
                regular_targets=regular_targets,
                unlocked_map=unlocked_map,
            ):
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

        bldg_ordered = ordered_recipes_for_building(runtime.ctx.recipes, target_bldg)
        (
            obs_frame,
            templates,
            _bldg_unlocked,
            slot_items,
            bldg_in_progress,
            obs_occ,
            slot1_rem_s,
            _bldg_stock,
            _bldg_cap,
        ) = observe_building_panel_queue(
            runtime.ctx,
            navigator.frame,
            official_name=target_bldg,
            ordered_recipes=bldg_ordered,
            level=runtime.building_levels.get(target_bldg),
            first_pass_inspect_cells=False,
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
        )
        navigator.frame = obs_frame
        if obs_occ > 0:
            entry_res = resolve_entry_queue_under_5s(
                runtime,
                navigator,
                templates=templates,
                slot_items=slot_items,
                bldg_in_progress=bldg_in_progress,
                queue_occupied=obs_occ,
                slot1_remaining_s=slot1_rem_s,
            )
            if entry_res.preempted:
                break
            obs_occ = entry_res.queue_occupied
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
