"""统一常规生产建筑 4 步执行闭环状态机主编排（Issue #158 / ADR-0020）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    EntryVerificationResult,
    FinishScope,
    TaskExecutionDraft,
)
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    collect_consumed_instant_refills,
    order_empty_buildings_for_production,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_bridge import (
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    compute_queue_next_claim_at_ms,
    decay_slot1_remaining_s,
    estimate_queue_known_remaining_s,
    project_building_progress,
)
from backend.engine.modules.island._factory_stock_scan import (
    refresh_building_stock_after_claim,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
)
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
    _click_and_probe_slot1_unknown,
    _click_queue_single_no_probe,
    _expand_queue_slots,
    _observe_building_panel_queue,
)
from backend.engine.modules.island.factory_unified.finalize import (
    finalize_step4,
    handle_step0_short_circuit,
)
from backend.engine.modules.island.factory_unified.instant_ops import (
    _has_unrecoverable_base_shortage,  # noqa: F401 - 供单测与内部调用兼容引用
    drain_consumed_empty_instant_refills,
    fill_non_empty_building_instant_slots,
    top_up_empty_building_instants,
)
from backend.engine.modules.island.factory_unified.runtime import UnifiedProduceRuntime
from backend.engine.modules.island.factory_unified.special_buildings import (
    service_special_building,
)
from backend.engine.pipeline_types import FactoryPass2BuildingResult
from backend.engine.recipe_dag import normalize_factory_to_short
from backend.vision.ports import CapturedFrame


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def _run_step1_ring_pass(
    runtime: UnifiedProduceRuntime, navigator: _FactoryRingNavigator
) -> None:
    """第 1 步：一圈遍历（收成品 + 非空厂接管 + 空厂初始秒产补满 + 选种/兵工厂）。"""
    fac = _fac_module()
    start_official: str | None = None

    for step_idx in range(fac.MAX_FACTORY_LOOP_STEPS):
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if step_idx > 0:
            if not navigator.step_once(
                stage_prefix="task_produce", claim_before_leave=True
            ):
                if navigator.preempted:
                    runtime.preempted_now = True
                break

        official_name = navigator.building
        parsed_level = navigator.level
        frame = navigator.frame

        if official_name is None:
            if start_official is None and step_idx == 0:
                break
            continue

        if start_official is None:
            start_official = official_name
        elif official_name == start_official and len(runtime.visited_order) >= 1:
            break
        if official_name in runtime.visited_set:
            break

        runtime.visited_order.append(official_name)
        runtime.visited_set.add(official_name)
        if parsed_level is not None:
            runtime.building_levels[official_name] = parsed_level

        if runtime.ctx.degradation.is_building_degraded(official_name):
            runtime.buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                skipped_reason="building_degraded",
            )
            continue

        policy = runtime.fac_proj.get_building(official_name)
        collect_allowed = (
            policy.collect_enabled
            if policy is not None
            else runtime.fac_proj.gain_enabled
        )
        produce_allowed = (
            policy.produce_enabled
            if policy is not None
            else runtime.fac_proj.produce_enabled
        )

        # (1.1) 看到「可领取」气泡顺手点 1 下收掉（纯 UI 动作，严禁判秒产）
        claimed_freed = False
        claim_lines = ocr_roi(
            runtime.ctx, frame, fac.FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
        )
        claim_text = "".join(line.text for line in claim_lines)
        if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
            pre_claim_detail = fac.parse_factory_detail_stock(
                ocr_roi(runtime.ctx, frame, fac.FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
            )
            pre_claim_total = sum(pre_claim_detail.values())
            clicked_claim = fac._click_verified_fac(
                runtime.ctx,
                frame,
                anchor_name="factory_claimable",
                expected_pt=fac.FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"task_produce:claim_freed:{official_name}",
                safe_radius_px=4.0,
            )
            if clicked_claim:
                post_claim_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
                navigator.frame = post_claim_frame
                frame = post_claim_frame
                post_claim_text = "".join(
                    line.text
                    for line in ocr_roi(
                        runtime.ctx,
                        post_claim_frame,
                        fac.FACTORY_CLAIMABLE_ROI,
                        roi_name="factory_claimable",  # type: ignore[arg-type]
                    )
                )
                post_claim_detail = fac.parse_factory_detail_stock(
                    ocr_roi(
                        runtime.ctx,
                        post_claim_frame,
                        fac.FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",  # type: ignore[arg-type]
                    )
                )
                stock_delta = max(0, sum(post_claim_detail.values()) - pre_claim_total)
                bubble_cleared = (
                    ("可领取" not in post_claim_text) and ("领取" not in post_claim_text)
                )
                if bubble_cleared or stock_delta > 0:
                    claimed_freed = True
                    runtime.any_claimed_freed = True
                    bldg_recipes_claim = fac.ordered_recipes_for_building(
                        runtime.ctx.recipes, official_name
                    )
                    refreshed_frame, _refreshed_map, _refreshed_cap = (
                        refresh_building_stock_after_claim(
                            runtime.ctx,
                            post_claim_frame,
                            official_name=official_name,
                            ordered_recipes=bldg_recipes_claim,
                            level=parsed_level,
                            state=runtime.state,
                            raw_inventory=runtime.raw_inventory,
                            label_prefix="task_produce",
                        )
                    )
                    navigator.frame = refreshed_frame
                    frame = refreshed_frame
                    persist_factory_progress_state(runtime.ctx, runtime.state)
                    runtime.action_evidences.append(
                        ActionEvidence(
                            kind="factory_produce_claim_freed",
                            summary=f"{official_name} 排产前顺手收取待领成品",
                            before=pre_claim_total if stock_delta > 0 else claim_text,
                            after=(
                                sum(post_claim_detail.values())
                                if stock_delta > 0
                                else (post_claim_text or "cleared")
                            ),
                            delta=stock_delta if stock_delta > 0 else 1,
                            frame_id=post_claim_frame.frame_id,
                        )
                    )

        # (1.2) 选种厂 & 兵工厂保持专属逻辑，同时同步在产队列与 next_claim_at_ms 进进度账本动态层
        if official_name in EXCLUDED_REGULAR_FACTORY_BUILDINGS:
            prev_dyn_sp = runtime.state.dynamic.buildings.get(official_name)
            snap1 = runtime.stage1_factories.get(official_name)
            now_sp_ms = runtime.ctx.now_ms()
            existing_sp_slots: tuple[str, ...] = ()
            sp_slot1_rem_s: float | None = None
            preserved_sp_next_claim_ms: int | None = None
            if snap1 is not None:
                if snap1.in_progress or snap1.queue_occupied > 0:
                    existing_sp_slots = _expand_queue_slots(
                        None, snap1.in_progress, queue_occupied=snap1.queue_occupied
                    )
            elif prev_dyn_sp is not None and prev_dyn_sp.queue_slots:
                existing_sp_slots = tuple(prev_dyn_sp.queue_slots)
            if (
                prev_dyn_sp is not None
                and prev_dyn_sp.queue_slots
                and not claimed_freed
            ):
                sp_slot1_rem_s = decay_slot1_remaining_s(prev_dyn_sp, now_sp_ms)
                if (
                    prev_dyn_sp.next_claim_at_ms is not None
                    and existing_sp_slots == prev_dyn_sp.queue_slots
                    and now_sp_ms < int(prev_dyn_sp.next_claim_at_ms)
                ):
                    preserved_sp_next_claim_ms = int(prev_dyn_sp.next_claim_at_ms)
            if claimed_freed and existing_sp_slots:
                existing_sp_slots = existing_sp_slots[1:]
                sp_slot1_rem_s = None
                preserved_sp_next_claim_ms = None
            if snap1 is not None:
                cur_free = snap1.free_slots
                if claimed_freed:
                    cur_free = min(DEFAULT_QUEUE_CAPACITY, cur_free + 1)
            elif existing_sp_slots:
                cur_free = max(0, DEFAULT_QUEUE_CAPACITY - len(existing_sp_slots))
            else:
                cur_free = DEFAULT_QUEUE_CAPACITY
            if not produce_allowed:
                runtime.free_slots_by_building[official_name] = cur_free
                runtime.buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    claimed_freed_storage=claimed_freed,
                    free_slots_after=cur_free,
                    skipped_reason="produce_disabled",
                )
                if existing_sp_slots:
                    sp_next_claim = (
                        preserved_sp_next_claim_ms
                        if preserved_sp_next_claim_ms is not None
                        else compute_queue_next_claim_at_ms(
                            now_ms=now_sp_ms,
                            queue_slots=existing_sp_slots,
                            slot1_remaining_s=sp_slot1_rem_s,
                            daily=runtime.state.daily,
                            permanent_instant_items=runtime.state.permanent.permanent_instant_items,
                            recipes=runtime.ctx.recipes,
                        )
                    )
                    runtime.queue_slots_by_building[official_name] = existing_sp_slots
                    runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                        official_name=official_name,
                        queue_slots=existing_sp_slots,
                        slot1_remaining_s=sp_slot1_rem_s,
                        recorded_at_ms=now_sp_ms,
                        queue_capacity=DEFAULT_QUEUE_CAPACITY,
                        level=parsed_level,
                        next_claim_at_ms=sp_next_claim,
                    )
                else:
                    runtime.queue_slots_by_building[official_name] = ()
                    runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                        official_name=official_name,
                        queue_slots=(),
                        slot1_remaining_s=None,
                        recorded_at_ms=now_sp_ms,
                        queue_capacity=DEFAULT_QUEUE_CAPACITY,
                        level=parsed_level,
                        next_claim_at_ms=None,
                    )
                continue
            service_special_building(
                runtime,
                official_name,
                navigator,
                claimed_freed=claimed_freed,
                free_slots=cur_free,
                existing_queue_slots=existing_sp_slots,
                slot1_remaining_s=sp_slot1_rem_s,
                preserved_next_claim_at_ms=preserved_sp_next_claim_ms,
                level=parsed_level,
            )
            if runtime.preempted_now or runtime.no_change_limit_hit:
                break
            continue

        # (1.3) 常规生产建筑：观测解锁格、在产队列与第 1 槽倒计时
        bldg_ordered = fac.ordered_recipes_for_building(
            runtime.ctx.recipes, official_name
        )
        need_inspect_cells = (
            runtime.first_pass_uncalibrated and not runtime.has_fresh_snapshot
        )
        prev_dyn_bldg = runtime.state.dynamic.buildings.get(official_name)
        preserved_next_claim_ms: int | None = None
        warm_known_blocked = (
            runtime.state.dynamic.calibrated
            and runtime.state.dynamic.dirty_reason is None
            and not claimed_freed
            and prev_dyn_bldg is not None
            and bool(prev_dyn_bldg.queue_slots)
            and prev_dyn_bldg.queue_slots[0]
            in runtime.state.daily.daily_non_instant_items
        )
        if warm_known_blocked and prev_dyn_bldg is not None:
            now_ms_cur = runtime.ctx.now_ms()
            adjusted_rem_s = decay_slot1_remaining_s(prev_dyn_bldg, now_ms_cur)
            claim_due = (
                prev_dyn_bldg.next_claim_at_ms is not None
                and now_ms_cur >= int(prev_dyn_bldg.next_claim_at_ms)
            )
            rem_expired = adjusted_rem_s is not None and adjusted_rem_s <= 0.0
            vis_occ_now = fac._observed_queue_occupied_fac(runtime.ctx, frame)
            if (
                not claim_due
                and not rem_expired
                and vis_occ_now == len(prev_dyn_bldg.queue_slots)
            ):
                obs_frame = frame
                templates: list[tuple[str, Any, Any]] = []
                bldg_unlocked = set(
                    runtime.state.daily.unlocked_items_by_building.get(
                        official_name, ()
                    )
                )
                slot_items: list[str | None] | None = list(prev_dyn_bldg.queue_slots)
                bldg_in_progress: dict[str, int] = {}
                for s_it in prev_dyn_bldg.queue_slots:
                    bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
                queue_occupied = len(prev_dyn_bldg.queue_slots)
                slot1_remaining_s = adjusted_rem_s
                preserved_next_claim_ms = prev_dyn_bldg.next_claim_at_ms
            else:
                warm_known_blocked = False

        if not warm_known_blocked:
            (
                obs_frame,
                templates,
                bldg_unlocked,
                slot_items,
                bldg_in_progress,
                queue_occupied,
                slot1_remaining_s,
                _bldg_stock,
                _bldg_stock_cap,
            ) = _observe_building_panel_queue(
                runtime.ctx,
                frame,
                official_name=official_name,
                ordered_recipes=bldg_ordered,
                level=parsed_level,
                first_pass_inspect_cells=need_inspect_cells,
                state=runtime.state,
                raw_inventory=runtime.raw_inventory,
            )
        navigator.frame = obs_frame
        if bldg_unlocked:
            runtime.unlocked_by_building[official_name] = set(bldg_unlocked)
            runtime.state.daily.unlocked_items_by_building[official_name] = tuple(
                sorted(bldg_unlocked)
            )
        snap1 = runtime.stage1_factories.get(official_name)
        if (
            queue_occupied == 0
            and snap1 is not None
            and snap1.queue_occupied > 0
            and not templates
        ):
            if not claimed_freed and snap1.in_progress:
                bldg_in_progress = dict(snap1.in_progress)
                queue_occupied = min(DEFAULT_QUEUE_CAPACITY, snap1.queue_occupied)

        if (
            runtime.state.dynamic.calibrated
            and official_name in runtime.state.dynamic.buildings
        ):
            obs_tuple_pre = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            fac._reconcile_queue_delta_and_credit_stock_fac(
                runtime.ctx,
                runtime.state,
                building=official_name,
                observed_queue_slots=obs_tuple_pre,
                slot1_remaining_s=slot1_remaining_s,
                claimed_finished=claimed_freed,
                working_inventory=runtime.raw_inventory,
            )

        b_res = runtime.ensure_building_result(official_name)
        runtime.update_building_result(
            official_name,
            claimed_freed_storage=b_res.claimed_freed_storage or claimed_freed,
        )

        if not produce_allowed:
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - queue_occupied)
            runtime.free_slots_by_building[official_name] = free_now
            runtime.update_building_result(
                official_name,
                free_slots_after=free_now,
                skipped_reason="produce_disabled",
            )
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            now_dis_ms = runtime.ctx.now_ms()
            if (
                warm_known_blocked
                and preserved_next_claim_ms is not None
                and prev_dyn_bldg is not None
                and obs_tuple == prev_dyn_bldg.queue_slots
                and now_dis_ms < int(preserved_next_claim_ms)
            ):
                dis_next_claim: int | None = int(preserved_next_claim_ms)
            else:
                dis_next_claim = (
                    compute_queue_next_claim_at_ms(
                        now_ms=now_dis_ms,
                        queue_slots=obs_tuple,
                        slot1_remaining_s=slot1_remaining_s,
                        daily=runtime.state.daily,
                        permanent_instant_items=runtime.effective_instant_items,
                        recipes=runtime.ctx.recipes,
                    )
                    if obs_tuple
                    else None
                )
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=now_dis_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=dis_next_claim,
            )
            continue

        # (1.4) 非空厂接管（含玩家手排）：绝不取消原队
        if queue_occupied > 0:
            slot1_item = (
                slot_items[0]
                if (slot_items and slot_items[0] is not None)
                else next(iter(bldg_in_progress.keys()), "")
            )
            slot1_known_non_instant = bool(slot1_item) and (
                slot1_item in runtime.state.daily.daily_non_instant_items
            )
            if (not slot1_known_non_instant) and fac._is_instant_probe_enabled_fac(
                runtime.ctx
            ):
                drain_res = fac._probe_and_drain_non_empty_slot1_fac(
                    runtime.ctx,
                    runtime.state,
                    frame=obs_frame,
                    templates=templates,
                    initial_slot1_item=slot1_item or "",
                    initial_queue_occupied=queue_occupied,
                    initial_slot_items=slot_items,
                    initial_bldg_in_progress=bldg_in_progress,
                    initial_slot1_remaining_s=slot1_remaining_s,
                    effective_instant_items=runtime.effective_instant_items,
                    prior_observed=runtime.prior_observed,
                    newly_observed_instant=runtime.newly_observed_instant,
                )
                navigator.frame = drain_res.latest_frame
                if drain_res.preempted:
                    runtime.preempted_now = True
                    break
                if drain_res.queue_changed:
                    for pre_it, pre_cnt in bldg_in_progress.items():
                        after_cnt = drain_res.bldg_in_progress.get(pre_it, 0)
                        dequeued_n = max(0, int(pre_cnt) - int(after_cnt))
                        if dequeued_n > 0:
                            node_d = runtime.ctx.recipes.get(pre_it)
                            cap_d = (
                                node_d.stock_cap
                                if (node_d is not None and node_d.stock_cap > 0)
                                else runtime.proj.native_stock_cap
                            )
                            new_qty = min(
                                cap_d, runtime.raw_inventory.get(pre_it, 0) + dequeued_n
                            )
                            runtime.raw_inventory[pre_it] = new_qty
                            runtime.state.dynamic.stock[pre_it] = new_qty
                            if runtime.ctx.ledger is not None:
                                runtime.ctx.observe_live_stock(pre_it, new_qty)
                slot1_item = drain_res.slot1_item
                queue_occupied = drain_res.queue_occupied
                slot_items = drain_res.slot_items
                bldg_in_progress = dict(drain_res.bldg_in_progress)
                slot1_remaining_s = drain_res.slot1_remaining_s

        if queue_occupied > 0:
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            runtime.queue_slots_by_building[official_name] = list(obs_tuple)
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - len(obs_tuple))
            runtime.free_slots_by_building[official_name] = free_now
            runtime.non_empty_buildings.add(official_name)
            runtime.empty_buildings.discard(official_name)
            runtime.slot1_blocked_buildings.add(official_name)
            for it_k, it_cnt in bldg_in_progress.items():
                runtime.in_progress_by_item[it_k] = max(
                    runtime.in_progress_by_item.get(it_k, 0), it_cnt
                )

            now_rec_ms = runtime.ctx.now_ms()
            if (
                warm_known_blocked
                and preserved_next_claim_ms is not None
                and prev_dyn_bldg is not None
                and obs_tuple == prev_dyn_bldg.queue_slots
                and now_rec_ms < int(preserved_next_claim_ms)
            ):
                next_claim_ms: int | None = int(preserved_next_claim_ms)
            else:
                next_claim_ms = compute_queue_next_claim_at_ms(
                    now_ms=now_rec_ms,
                    queue_slots=obs_tuple,
                    slot1_remaining_s=slot1_remaining_s,
                    daily=runtime.state.daily,
                    permanent_instant_items=runtime.effective_instant_items,
                    recipes=runtime.ctx.recipes,
                )
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=now_rec_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=next_claim_ms,
            )
            persist_factory_progress_state(runtime.ctx, runtime.state)
            runtime.update_building_result(official_name, free_slots_after=free_now)

            # 第 1 步遇到原本就非空的厂（含玩家手排）：剩余空位顺手补排本厂所有缺口已知秒产至 6/6
            if (
                free_now > 0
                and not runtime.preempted_now
                and not runtime.no_change_limit_hit
            ):
                fill_consumed = fill_non_empty_building_instant_slots(
                    runtime, official_name, navigator
                )
                runtime.enqueue_consumed_other_empty_refills(
                    fill_consumed, current_building=official_name
                )
        else:
            # (1.5) 空厂：记录为空厂并立即补满本厂已知秒产
            runtime.queue_slots_by_building[official_name] = []
            runtime.free_slots_by_building[official_name] = DEFAULT_QUEUE_CAPACITY
            runtime.empty_buildings.add(official_name)
            runtime.non_empty_buildings.discard(official_name)
            runtime.slot1_blocked_buildings.discard(official_name)
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=(),
                slot1_remaining_s=None,
                recorded_at_ms=runtime.ctx.now_ms(),
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=None,
            )
            runtime.update_building_result(
                official_name, free_slots_after=DEFAULT_QUEUE_CAPACITY
            )

            _crafted_cnt, step_consumed, step_produced, _unrec = (
                top_up_empty_building_instants(runtime, official_name, navigator)
            )
            runtime.enqueue_consumed_other_empty_refills(
                step_consumed, current_building=official_name
            )
            runtime.enqueue_unlocked_downstream_empty_instants(
                step_produced, current_building=official_name
            )

        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break


@dataclass(frozen=True)
class _Step3BuildingTarget:
    building: str
    is_empty: bool


@dataclass(frozen=True)
class _ProjectedQueueSnapshot:
    remaining_slots: tuple[str, ...]
    slot1_remaining_s: float | None
    known_remaining_s: float
    has_unknown_slot: bool


def _project_non_empty_queue_at(
    runtime: UnifiedProduceRuntime,
    bldg: str,
    now_ms: int,
) -> _ProjectedQueueSnapshot | None:
    """按 `now_ms` 使用多槽时间推进投影非空厂当前真实队列与已知剩余总时长。"""
    dyn = runtime.state.dynamic.buildings.get(bldg)
    existing_slots = tuple(
        runtime.queue_slots_by_building.get(bldg)
        or (dyn.queue_slots if dyn is not None else ())
    )
    if not existing_slots:
        return None
    if dyn is not None:
        base_state = (
            dyn
            if tuple(dyn.queue_slots) == existing_slots
            else BuildingQueueState(
                official_name=bldg,
                queue_slots=existing_slots,
                slot1_remaining_s=dyn.slot1_remaining_s,
                recorded_at_ms=dyn.recorded_at_ms,
                queue_capacity=dyn.queue_capacity,
                level=dyn.level,
                next_claim_at_ms=dyn.next_claim_at_ms,
            )
        )
        proj = project_building_progress(
            base_state,
            runtime.state.daily,
            now_ms=now_ms,
            recipes=runtime.ctx.recipes,
            observed_instant_items=runtime.effective_instant_items,
            permanent_instant_items=runtime.state.permanent.permanent_instant_items,
        )
        rem_slots = tuple(proj.predicted_remaining_slots)
        adj_slot1_rem = (
            max(0.0, (int(proj.next_completion_ms) - int(now_ms)) / 1000.0)
            if proj.next_completion_ms is not None
            else None
        )
    else:
        rem_slots = existing_slots
        adj_slot1_rem = None
    rem_s, has_unknown = estimate_queue_known_remaining_s(
        queue_slots=rem_slots,
        slot1_remaining_s=adj_slot1_rem,
        daily=runtime.state.daily,
        permanent_instant_items=runtime.effective_instant_items,
        recipes=runtime.ctx.recipes,
    )
    return _ProjectedQueueSnapshot(
        remaining_slots=rem_slots,
        slot1_remaining_s=adj_slot1_rem,
        known_remaining_s=rem_s,
        has_unknown_slot=has_unknown,
    )


def _collect_short_non_empty_buildings(
    runtime: UnifiedProduceRuntime,
    *,
    exclude_buildings: Collection[str] = (),
) -> list[str]:
    """筛出剩余已知总时长 <= 5 分钟、不含未知槽且仍有空槽的非空常规厂（按巡检序）。"""
    now_ms = runtime.ctx.now_ms()
    excluded = set(exclude_buildings)
    order_hint = list(runtime.visited_order) + [
        b for b in sorted(runtime.non_empty_buildings) if b not in runtime.visited_order
    ]
    out: list[str] = []
    for bldg in order_hint:
        if (
            bldg in excluded
            or bldg not in runtime.non_empty_buildings
            or bldg in runtime.empty_buildings
            or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or bldg in runtime.disabled_set
            or runtime.ctx.degradation.is_building_degraded(bldg)
        ):
            continue
        snap = _project_non_empty_queue_at(runtime, bldg, now_ms)
        if (
            snap is None
            or not snap.remaining_slots
            or len(snap.remaining_slots) >= DEFAULT_QUEUE_CAPACITY
        ):
            continue
        if snap.has_unknown_slot or snap.known_remaining_s > DEFAULT_MIN_BATCH_DURATION_S:
            continue
        out.append(bldg)
    return out


def _run_step3_building_production_cycles(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    short_non_empty_buildings: Sequence[str] | None = None,
    include_empty: bool = True,
    exhausted_short_out: set[str] | None = None,
) -> None:
    """第 3 步：短剩余（<= 5 分钟）非空厂优先续排，随后空厂动态选品循环（>5 分钟 / 已知 0 等待 / 首次等 5s / 按消耗门控回补）。"""
    fac = _fac_module()
    short_non_empty = (
        list(short_non_empty_buildings)
        if short_non_empty_buildings is not None
        else _collect_short_non_empty_buildings(runtime)
    )
    candidate_empty = (
        [
            b
            for b in runtime.empty_buildings
            if b not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            and b not in runtime.disabled_set
            and not runtime.ctx.degradation.is_building_degraded(b)
        ]
        if include_empty
        else []
    )
    ordered_empty = order_empty_buildings_for_production(
        candidate_empty,
        recipes=runtime.ctx.recipes,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=runtime.current_unlocked_map() or None,
        disabled_factories=runtime.disabled_factories,
        targets=runtime.current_regular_targets(),
        order_demands=(
            runtime.order_demands if runtime.fac_proj.demand_produce_enabled else None
        ),
        raw_inventory=runtime.raw_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        building_visit_order=runtime.visited_order,
    )

    fw_stock_cfg = (
        int(runtime.fac_proj.fresh_water.effective_stock)
        if runtime.fac_proj.fresh_water.enabled
        else 0
    )

    # 先排短剩余非空厂、再排空厂：短剩余非空厂本身已非空，不会锁死上游空秒产厂，
    # 其消耗的上游空厂秒产可立即触发跨厂原地连搓回补，同时避免被空厂耗时拉长漂移。
    work_targets: list[_Step3BuildingTarget] = [
        _Step3BuildingTarget(building=b, is_empty=False) for b in short_non_empty
    ] + [
        _Step3BuildingTarget(building=b, is_empty=True) for b in ordered_empty
    ]

    for target in work_targets:
        bldg = target.building
        is_empty_target = target.is_empty
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break
        if is_empty_target and bldg not in runtime.empty_buildings:
            continue

        pre_unlocked = runtime.current_unlocked_map()
        known_durs_pre = {
            k: float(v)
            for k, v in runtime.state.daily.observed_effective_durations_s.items()
            if v is not None and float(v) > 0.0
        }
        pre_decision = select_next_item_for_empty_building(
            bldg,
            recipes=runtime.ctx.recipes,
            unlocked_items_by_building=pre_unlocked or None,
            disabled_factories=runtime.disabled_factories,
            keep_stock=runtime.fac_proj.effective_keep_stock,
            fresh_water_stock=fw_stock_cfg,
            stock_cap=runtime.proj.native_stock_cap,
            demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
            raw_inventory=runtime.raw_inventory,
            reserved_inventory=runtime.reserved_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            order_demands=(
                runtime.order_demands if runtime.fac_proj.demand_produce_enabled else None
            ),
            order_item_priority=runtime.order_item_priority,
            permanent_instant_items=runtime.effective_instant_items,
            daily_known_durations_s=known_durs_pre,
        )
        if pre_decision is None:
            if not is_empty_target and exhausted_short_out is not None:
                exhausted_short_out.add(bldg)
            continue

        if not navigator.navigate_to(
            bldg,
            ring_size_hint=len(runtime.visited_order),
            stage_prefix="task_produce_cycle",
        ):
            if navigator.preempted:
                runtime.preempted_now = True
            break

        bldg_ordered = fac.ordered_recipes_for_building(runtime.ctx.recipes, bldg)
        bldg_scroll = {"row3": False}
        slot1_anchor_ms: int | None = None
        if is_empty_target:
            queued_slots_this_bldg: list[str] = []
            slot1_rem_this_bldg: float | None = None
            accumulated_s = 0.0
        else:
            now_enter_ms = runtime.ctx.now_ms()
            enter_snap = _project_non_empty_queue_at(runtime, bldg, now_enter_ms)
            if (
                enter_snap is None
                or not enter_snap.remaining_slots
                or enter_snap.has_unknown_slot
                or len(enter_snap.remaining_slots) >= DEFAULT_QUEUE_CAPACITY
                or enter_snap.known_remaining_s > DEFAULT_MIN_BATCH_DURATION_S
            ):
                continue
            queued_slots_this_bldg = list(enter_snap.remaining_slots)
            slot1_rem_this_bldg = enter_snap.slot1_remaining_s
            accumulated_s = float(enter_snap.known_remaining_s)
            if queued_slots_this_bldg:
                slot1_anchor_ms = now_enter_ms
        occupied_slots = len(queued_slots_this_bldg)
        initial_occupied_slots = occupied_slots
        bldg_consumed: dict[str, int] = {}
        bldg_skipped_items: set[str] = set()
        last_selected_item: str | None = None
        stopped_on_unknown_slot = False

        for _cycle_iter in range(20):
            raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
            if (
                runtime.preempted_now
                or runtime.no_change_limit_hit
                or runtime.ctx.should_preempt()
            ):
                if runtime.ctx.should_preempt():
                    runtime.preempted_now = True
                break
            live_elapsed_s = (
                max(0.0, (runtime.ctx.now_ms() - slot1_anchor_ms) / 1000.0)
                if (slot1_anchor_ms is not None and occupied_slots > 0)
                else 0.0
            )
            live_accumulated_s = max(0.0, accumulated_s - live_elapsed_s)
            if (
                occupied_slots >= DEFAULT_QUEUE_CAPACITY
                or live_accumulated_s > DEFAULT_MIN_BATCH_DURATION_S
                or stopped_on_unknown_slot
            ):
                break

            temp_unlocked = runtime.current_unlocked_map()
            if bldg_skipped_items:
                cur_b_items = set(
                    temp_unlocked.get(bldg, frozenset(r.item for r in bldg_ordered))
                )
                temp_unlocked[bldg] = frozenset(cur_b_items - bldg_skipped_items)

            known_durs_now = {
                k: float(v)
                for k, v in runtime.state.daily.observed_effective_durations_s.items()
                if v is not None and float(v) > 0.0
            }
            decision = select_next_item_for_empty_building(
                bldg,
                recipes=runtime.ctx.recipes,
                unlocked_items_by_building=temp_unlocked or None,
                disabled_factories=runtime.disabled_factories,
                keep_stock=runtime.fac_proj.effective_keep_stock,
                fresh_water_stock=fw_stock_cfg,
                stock_cap=runtime.proj.native_stock_cap,
                demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
                raw_inventory=runtime.raw_inventory,
                reserved_inventory=runtime.reserved_inventory,
                in_progress_by_item=runtime.in_progress_by_item,
                order_demands=(
                    runtime.order_demands
                    if runtime.fac_proj.demand_produce_enabled
                    else None
                ),
                order_item_priority=runtime.order_item_priority,
                permanent_instant_items=runtime.effective_instant_items,
                daily_known_durations_s=known_durs_now,
            )
            if decision is None:
                break

            node = runtime.ctx.recipes.get(decision.item)
            if node is None:
                bldg_skipped_items.add(decision.item)
                continue
            slot_idx = fac.resolve_recipe_slot_index(
                node, ordered_recipes=bldg_ordered, fallback_idx=0
            )
            already_sel = last_selected_item == decision.item

            # 分支 3A：第 1 槽且耗时未知 → 点 1 个等 5 秒
            if occupied_slots == 0 and not decision.is_known_duration:
                outcome, unit_dur_s, rem_s, ev, post_f = _click_and_probe_slot1_unknown(
                    runtime.ctx,
                    runtime.state,
                    official_name=bldg,
                    node=node,
                    slot_fallback_idx=slot_idx,
                    ordered_recipes=bldg_ordered,
                    scroll_state=bldg_scroll,
                    already_selected=already_sel,
                    raw_inventory=runtime.raw_inventory,
                    reserved_inventory=runtime.reserved_inventory,
                    live_calibrated_items=runtime.live_calibrated_items,
                )
                navigator.frame = post_f
                last_selected_item = decision.item

                if outcome == "preempted":
                    runtime.preempted_now = True
                    break
                if outcome == "reserved_yield":
                    bldg_skipped_items.add(decision.item)
                    continue
                if outcome in (
                    "stock_cap",
                    "shortage_modal",
                    "shortage",
                    "already_satisfied",
                ):
                    if outcome == "stock_cap":
                        runtime.stock_capped_hit.add(decision.item)
                    elif outcome == "shortage_modal":
                        runtime.shortage_items_hit.add(decision.item)
                        runtime.shortage_modal_items_hit.add(decision.item)
                    elif outcome == "shortage":
                        runtime.shortage_items_hit.add(decision.item)
                    bldg_skipped_items.add(decision.item)
                    continue
                if outcome == "queue_full":
                    runtime.free_slots_by_building[bldg] = 0
                    break
                if outcome == "no_change":
                    if runtime.record_no_change():
                        break
                    continue

                runtime.consecutive_no_change = 0
                if ev is not None:
                    runtime.action_evidences.append(ev)
                fac._deduct_ingredients_fac(node, runtime.raw_inventory)
                step_cons: dict[str, int] = {}
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        step_cons[ing_name] = step_cons.get(ing_name, 0) + int(req_qty)
                        bldg_consumed[ing_name] = bldg_consumed.get(ing_name, 0) + int(
                            req_qty
                        )
                produced = max(1, node.yield_per_batch)

                if outcome == "crafted_instant":
                    runtime.raw_inventory[decision.item] = (
                        runtime.raw_inventory.get(decision.item, 0) + produced
                    )
                    runtime.record_instant_production(bldg, decision.item, produced)
                    runtime.effective_instant_items.add(decision.item)
                    runtime.effective_instant_items.update(
                        runtime.state.permanent.permanent_instant_items
                    )
                    if decision.item not in runtime.prior_observed:
                        runtime.newly_observed_instant.add(decision.item)
                        b_res_cur = runtime.ensure_building_result(bldg)
                        if decision.item not in b_res_cur.newly_observed_instant_items:
                            runtime.update_building_result(
                                bldg,
                                newly_observed_instant_items=(
                                    *b_res_cur.newly_observed_instant_items,
                                    decision.item,
                                ),
                            )
                    _top_cnt, top_cons, top_prod, _unrec = (
                        top_up_empty_building_instants(
                            runtime,
                            bldg,
                            navigator,
                            scroll_state=bldg_scroll,
                            already_selected_item=decision.item,
                        )
                    )
                    for ing_k, ing_v in top_cons.items():
                        step_cons[ing_k] = step_cons.get(ing_k, 0) + ing_v
                        bldg_consumed[ing_k] = bldg_consumed.get(ing_k, 0) + ing_v
                    top_prod[decision.item] = top_prod.get(decision.item, 0) + produced
                    runtime.enqueue_unlocked_downstream_empty_instants(
                        top_prod, current_building=bldg
                    )

                    added_refills = runtime.enqueue_consumed_other_empty_refills(
                        step_cons, current_building=bldg
                    )
                    if (
                        added_refills
                        and not runtime.preempted_now
                        and not runtime.no_change_limit_hit
                    ):
                        drain_consumed_empty_instant_refills(runtime, navigator)
                        if runtime.preempted_now or runtime.no_change_limit_hit:
                            break
                        if not navigator.navigate_to(
                            bldg,
                            ring_size_hint=len(runtime.visited_order),
                            stage_prefix="task_produce_return",
                        ):
                            if navigator.preempted:
                                runtime.preempted_now = True
                            break
                        last_selected_item = None
                        bldg_scroll = {"row3": False}
                    continue

                eff_dur = (
                    float(unit_dur_s)
                    if (unit_dur_s is not None and unit_dur_s > 0)
                    else float(DEFAULT_MISSING_COUNTDOWN_FALLBACK_S)
                )
                occupied_slots += 1
                queued_slots_this_bldg.append(decision.item)
                slot1_rem_this_bldg = rem_s if rem_s is not None else eff_dur
                slot1_anchor_ms = runtime.ctx.now_ms()
                accumulated_s = float(slot1_rem_this_bldg)
                runtime.in_progress_by_item[decision.item] = (
                    runtime.in_progress_by_item.get(decision.item, 0) + produced
                )
                runtime.record_long_queue(
                    bldg,
                    decision.item,
                    produced,
                    is_order=decision.is_order_demand,
                )
                continue

            # 分支 3B（已知非秒产，0 等待） & 分支 3C（第 2~6 槽未知，排 1 个即停）
            outcome, rem_s, ev, post_f = _click_queue_single_no_probe(
                runtime.ctx,
                runtime.state,
                official_name=bldg,
                node=node,
                slot_fallback_idx=slot_idx,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                already_selected=already_sel,
                raw_inventory=runtime.raw_inventory,
                reserved_inventory=runtime.reserved_inventory,
                live_calibrated_items=runtime.live_calibrated_items,
                allow_instant_promotion=(occupied_slots == 0),
            )
            navigator.frame = post_f
            last_selected_item = decision.item

            if outcome == "preempted":
                runtime.preempted_now = True
                break
            if outcome == "reserved_yield":
                bldg_skipped_items.add(decision.item)
                continue
            if outcome in (
                "stock_cap",
                "shortage_modal",
                "shortage",
                "already_satisfied",
            ):
                if outcome == "stock_cap":
                    runtime.stock_capped_hit.add(decision.item)
                elif outcome == "shortage_modal":
                    runtime.shortage_items_hit.add(decision.item)
                    runtime.shortage_modal_items_hit.add(decision.item)
                elif outcome == "shortage":
                    runtime.shortage_items_hit.add(decision.item)
                bldg_skipped_items.add(decision.item)
                continue
            if outcome == "queue_full":
                runtime.free_slots_by_building[bldg] = 0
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
                    bldg_consumed[ing_name] = bldg_consumed.get(ing_name, 0) + int(
                        req_qty
                    )
            produced = max(1, node.yield_per_batch)

            if outcome == "crafted_instant":
                runtime.raw_inventory[decision.item] = (
                    runtime.raw_inventory.get(decision.item, 0) + produced
                )
                runtime.record_instant_production(bldg, decision.item, produced)
                runtime.effective_instant_items.add(decision.item)
                runtime.effective_instant_items.update(
                    runtime.state.permanent.permanent_instant_items
                )
                if decision.item not in runtime.prior_observed:
                    runtime.newly_observed_instant.add(decision.item)
                    b_res_cur2 = runtime.ensure_building_result(bldg)
                    if decision.item not in b_res_cur2.newly_observed_instant_items:
                        runtime.update_building_result(
                            bldg,
                            newly_observed_instant_items=(
                                *b_res_cur2.newly_observed_instant_items,
                                decision.item,
                            ),
                        )
                continue

            occupied_slots += 1
            queued_slots_this_bldg.append(decision.item)
            runtime.in_progress_by_item[decision.item] = (
                runtime.in_progress_by_item.get(decision.item, 0) + produced
            )
            runtime.record_long_queue(
                bldg,
                decision.item,
                produced,
                is_order=decision.is_order_demand,
            )

            if decision.is_known_duration and decision.known_duration_s is not None:
                if occupied_slots == 1:
                    slot1_rem_this_bldg = (
                        rem_s
                        if (rem_s is not None and rem_s > 0)
                        else float(decision.known_duration_s)
                    )
                    slot1_anchor_ms = runtime.ctx.now_ms()
                    accumulated_s = float(slot1_rem_this_bldg)
                else:
                    accumulated_s += float(decision.known_duration_s)
            else:
                stopped_on_unknown_slot = True
                break

        # ── 本厂排完收尾 ─────────────────────────────────────────────
        if not is_empty_target and occupied_slots <= initial_occupied_slots:
            if exhausted_short_out is not None:
                exhausted_short_out.add(bldg)
        if occupied_slots > initial_occupied_slots:
            now_end_ms = runtime.ctx.now_ms()
            if slot1_anchor_ms is not None and slot1_rem_this_bldg is not None:
                tmp_state = BuildingQueueState(
                    official_name=bldg,
                    queue_slots=tuple(queued_slots_this_bldg),
                    slot1_remaining_s=slot1_rem_this_bldg,
                    recorded_at_ms=slot1_anchor_ms,
                    queue_capacity=DEFAULT_QUEUE_CAPACITY,
                    level=runtime.building_levels.get(bldg),
                )
                end_proj = project_building_progress(
                    tmp_state,
                    runtime.state.daily,
                    now_ms=now_end_ms,
                    recipes=runtime.ctx.recipes,
                    observed_instant_items=runtime.effective_instant_items,
                    permanent_instant_items=runtime.state.permanent.permanent_instant_items,
                )
                if end_proj.predicted_remaining_slots:
                    queued_slots_this_bldg = list(end_proj.predicted_remaining_slots)
                    occupied_slots = len(queued_slots_this_bldg)
                    slot1_rem_this_bldg = (
                        max(0.0, (int(end_proj.next_completion_ms) - now_end_ms) / 1000.0)
                        if end_proj.next_completion_ms is not None
                        else None
                    )

            runtime.empty_buildings.discard(bldg)
            runtime.non_empty_buildings.add(bldg)
            runtime.slot1_blocked_buildings.add(bldg)
            runtime.queue_slots_by_building[bldg] = list(queued_slots_this_bldg)
            runtime.free_slots_by_building[bldg] = max(
                0, DEFAULT_QUEUE_CAPACITY - occupied_slots
            )
            runtime.update_building_result(
                bldg, free_slots_after=runtime.free_slots_by_building[bldg]
            )

            bldg_next_claim_ms = compute_queue_next_claim_at_ms(
                now_ms=now_end_ms,
                queue_slots=tuple(queued_slots_this_bldg),
                slot1_remaining_s=slot1_rem_this_bldg,
                daily=runtime.state.daily,
                permanent_instant_items=runtime.effective_instant_items,
                recipes=runtime.ctx.recipes,
            )
            runtime.state.dynamic.buildings[bldg] = BuildingQueueState(
                official_name=bldg,
                queue_slots=tuple(queued_slots_this_bldg),
                slot1_remaining_s=slot1_rem_this_bldg,
                recorded_at_ms=now_end_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=runtime.building_levels.get(bldg),
                next_claim_at_ms=bldg_next_claim_ms,
            )
            persist_factory_progress_state(runtime.ctx, runtime.state)

            # 第 3 步收尾空位补本厂秒产严格按「本次是否消耗本厂秒产且低于水位」门控
            if (
                occupied_slots < DEFAULT_QUEUE_CAPACITY
                and not runtime.preempted_now
                and not runtime.no_change_limit_hit
            ):
                tail_refill = collect_consumed_instant_refills(
                    bldg_consumed,
                    current_building=bldg,
                    current_inventory=runtime.raw_inventory,
                    in_progress_by_item=runtime.in_progress_by_item,
                    targets=runtime.current_regular_targets(),
                    permanent_instant_items=runtime.effective_instant_items,
                    empty_buildings=runtime.empty_buildings,
                    recipes=runtime.ctx.recipes,
                    disabled_factories=runtime.disabled_factories,
                )
                if tail_refill.same_building_items:
                    tail_fill_consumed = fill_non_empty_building_instant_slots(
                        runtime,
                        bldg,
                        navigator,
                        scroll_state=bldg_scroll,
                        allowed_items=tail_refill.same_building_items,
                    )
                    for ing_k, ing_v in tail_fill_consumed.items():
                        bldg_consumed[ing_k] = bldg_consumed.get(ing_k, 0) + ing_v

            # 若消耗了其他仍空着厂的秒产（低于水位）→ 立刻定向去回补那些空厂
            added_other = runtime.enqueue_consumed_other_empty_refills(
                bldg_consumed, current_building=bldg
            )
            if (
                added_other
                and not runtime.preempted_now
                and not runtime.no_change_limit_hit
            ):
                drain_consumed_empty_instant_refills(runtime, navigator)


async def execute_unified_factory_produce(
    ctx: TaskExecutionContext,
    *,
    entry: EntryVerificationResult,
    task_id: str,
) -> TaskExecutionDraft:
    """执行统一 4 步工厂排产闭环（常规厂统一规划 + 选种厂三层 + 兵工厂 6 项水位）。"""
    fac = _fac_module()
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    proj = fac._resolve_projection_fac(ctx)
    state = resolve_factory_progress_state(ctx)
    fac._sync_factory_daily_calibration_fac(ctx, state)

    ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
    short_circuit_kind = str(ps.get("short_circuit") or "")

    # 第 0 步：0 点击跳过分支
    if short_circuit_kind in ("progress_skip", "full_slots"):
        return await handle_step0_short_circuit(
            ctx,
            state,
            ps=ps,
            short_circuit_kind=short_circuit_kind,
            task_id=task_id,
        )

    initial_entry_p: tuple[CapturedFrame, str | None, int | None, str] | None = ps.get(
        "initial_entry"
    )
    if initial_entry_p is None:
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="工厂排产未获取到进场面板会话",
        )

    runtime = UnifiedProduceRuntime(ctx, proj=proj, state=state, task_id=task_id)
    snap_fact_val = (
        ctx.fact_store.get_value(fac.FACT_FACTORY_SNAPSHOT)
        if ctx.fact_store is not None
        else None
    )
    initial_ring_order: tuple[str, ...] = (
        tuple(str(b) for b in snap_fact_val.get("visited_buildings", ()) if b)
        if isinstance(snap_fact_val, Mapping)
        else ()
    )
    def _handle_after_claim(nav: _FactoryRingNavigator) -> None:
        bldg_name = nav.building
        if not bldg_name:
            return
        bldg_recipes = fac.ordered_recipes_for_building(runtime.ctx.recipes, bldg_name)
        refreshed_frame, _refreshed_map, _refreshed_cap = (
            refresh_building_stock_after_claim(
                runtime.ctx,
                nav.frame,
                official_name=bldg_name,
                ordered_recipes=bldg_recipes,
                level=nav.level,
                state=runtime.state,
                raw_inventory=runtime.raw_inventory,
                label_prefix="task_produce",
            )
        )
        nav.frame = refreshed_frame
        persist_factory_progress_state(runtime.ctx, runtime.state)

    def _handle_pass_building(nav: _FactoryRingNavigator) -> None:
        cur_bldg = nav.building
        if (
            not cur_bldg
            or cur_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or cur_bldg in runtime.disabled_set
            or cur_bldg in runtime.slot1_blocked_buildings
            or runtime.ctx.degradation.is_building_degraded(cur_bldg)
            or runtime.preempted_now
            or runtime.no_change_limit_hit
        ):
            return
        policy = runtime.fac_proj.get_building(cur_bldg)
        produce_allowed = (
            policy.produce_enabled
            if policy is not None
            else runtime.fac_proj.produce_enabled
        )
        if not produce_allowed:
            return
        # 路过时先顺手收取可见气泡（收起后自动触发 _handle_after_claim 更新该厂库存）
        claimed_bubble = nav.claim_visible_bubble()
        # 已知非空厂若未实际收掉气泡，绝不因队列 OCR 瞬时漏读误改成空厂
        if cur_bldg in runtime.non_empty_buildings and not claimed_bubble:
            return
        if fac._observed_queue_occupied_fac(runtime.ctx, nav.frame) != 0:
            return
        if cur_bldg not in runtime.empty_buildings:
            runtime.empty_buildings.append(cur_bldg)
        runtime.non_empty_buildings.discard(cur_bldg)
        runtime.free_slots_by_building[cur_bldg] = DEFAULT_QUEUE_CAPACITY
        crafted_n, pass_consumed, _pass_prod, _pass_blocked = (
            top_up_empty_building_instants(runtime, cur_bldg, nav)
        )
        if crafted_n > 0:
            runtime.enqueue_consumed_other_empty_refills(
                pass_consumed, current_building=cur_bldg
            )
        if cur_bldg in runtime.pending_refill_empty_buildings:
            runtime.pending_refill_empty_buildings.remove(cur_bldg)

    navigator = _FactoryRingNavigator(
        ctx,
        initial_frame=initial_entry_p[0],
        initial_building=initial_entry_p[1],
        initial_level=initial_entry_p[2],
        initial_raw_title=initial_entry_p[3],
        loop_direction=fac._factory_loop_direction(ctx),
        proj=proj,
        ring_order=initial_ring_order,
        on_after_claim=_handle_after_claim,
        on_pass_building=_handle_pass_building,
    )

    # 第 1 步：一圈遍历（收成品 + 非空厂接管 + 空厂初始秒产补满 + 选种/兵工厂）
    _run_step1_ring_pass(runtime, navigator)
    if runtime.visited_order and (
        not runtime.preempted_now
        or len(runtime.visited_order) >= len(navigator.ring_order)
    ):
        navigator.set_ring_order(runtime.visited_order)

    # 第 2 步：全岛空厂秒产补满 — 按消耗精准触发（未消耗 0 绕厂）
    if (
        not runtime.preempted_now
        and not runtime.no_change_limit_hit
        and runtime.pending_refill_empty_buildings
    ):
        drain_consumed_empty_instant_refills(runtime, navigator)

    # 第 3 步：短剩余（<= 5 分钟）非空厂优先续排 + 空厂动态选品循环（>5 分钟 / 已知 0 等待 / 首次等 5s / 按消耗门控回补）
    if not runtime.preempted_now and not runtime.no_change_limit_hit:
        exhausted_short: set[str] = set()
        short_non_empty_buildings = _collect_short_non_empty_buildings(runtime)
        if runtime.empty_buildings or short_non_empty_buildings:
            _run_step3_building_production_cycles(
                runtime,
                navigator,
                short_non_empty_buildings=short_non_empty_buildings,
                include_empty=True,
                exhausted_short_out=exhausted_short,
            )
        # 退出前尾轮复检：把排产流逝期间新跌入 <= 5 分钟且仍有空槽的非空厂补产至超过 5 分钟，保障唤醒时间 > 5 分钟
        for _tail_round in range(2):
            if runtime.preempted_now or runtime.no_change_limit_hit:
                break
            tail_short = _collect_short_non_empty_buildings(
                runtime, exclude_buildings=exhausted_short
            )
            if not tail_short:
                break
            _run_step3_building_production_cycles(
                runtime,
                navigator,
                short_non_empty_buildings=tail_short,
                include_empty=False,
                exhausted_short_out=exhausted_short,
            )

    # 第 4 步：收工退出与定点唤醒
    return await finalize_step4(runtime, navigator)
