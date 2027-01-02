"""不差钱商人主执行闭环：非活动期休眠、32/32 中心大奖、全绿连续交单与高优礼让（Layer 5）。"""

from __future__ import annotations

from collections.abc import Mapping

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    EntryVerificationResult,
    FinishScope,
    TaskExecutionDraft,
)
from backend.engine.shared import modals as shared_modals
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    find_higher_priority_active_demand_sources,
)
from backend.engine.shared.modals import is_shortage_modal_open
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

from .layout import (
    MAX_WEEK_ORDER_LOOP_ITERATIONS,
    MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT,
    WEEK_ORDER_COMPLETED_BUFFER_MS,
    WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS,
    WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
    WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
    WEEK_ORDER_GRAND_PRIZE_PT,
    WEEK_ORDER_INACTIVE_SLEEP_MS,
    WEEK_ORDER_SKIP_ANIM_PT,
    WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI,
    WEEK_ORDER_SUBMIT_BTN_PT,
    WEEK_ORDER_TOTAL_ORDERS_DEFAULT,
    WeekOrderPanelSnapshot,
    WeekOrderRunResult,
)
from .navigation import dismiss_week_order_congrats_if_needed
from .shortage import (
    build_degraded_draft,
    handle_shortage_modal,
    record_submitted_progress,
    step_missing_order_shortage,
)
from .state import (
    WeekOrderDeliveryState,
    build_progress_event,
    persist_week_order_cooldown,
    save_runtime_snapshot,
    should_preempt,
    submit_settle_s,
)
from .vision import observe_week_order_panel


async def handle_inactive_period(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    task_id: str,
) -> TaskExecutionDraft:
    """分支 0：当前不在不差钱商人活动期，清需求表并持久化 6 小时休眠（零降级）。"""
    now_ms = live_now_ms(ctx)
    wake_at_ms = now_ms + WEEK_ORDER_INACTIVE_SLEEP_MS
    clear_consumer_demands(ctx, task_id)
    inactive_res = WeekOrderRunResult(
        enabled=True,
        verified=True,
        event_open=False,
        cooldown_kind="inactive",
        next_due_at_ms=wake_at_ms,
        skipped_reason="当前不在不差钱商人活动期，6 小时后复检",
    )
    ctx.set_module_output(module_id, inactive_res)
    await persist_week_order_cooldown(
        ctx,
        module_id=module_id,
        next_due_at_ms=wake_at_ms,
        cooldown_kind_code=WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
        result=inactive_res,
    )
    return TaskExecutionDraft.waiting_schedule(
        wake_at_ms,
        persistent=True,
        wait_summary="当前不在「不差钱商人」活动期，6 小时后复检",
        claimed_made_progress=False,
        verified_noop=True,
        verified_noop_reason="week_order_event_inactive",
    )


async def _handle_all_orders_done(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
) -> TaskExecutionDraft:
    """分支 1：外圈订单已全部完成（如 32/32）-> 领取中心大奖 + 持久化长休眠。"""
    if not state.snap.grand_prize_claimed:
        for claim_attempt in range(2):
            raise_if_interrupted(ctx)
            safe_click(
                ctx,
                WEEK_ORDER_GRAND_PRIZE_PT[0],
                WEEK_ORDER_GRAND_PRIZE_PT[1],
                label=(
                    "task:weekOrder:claim_grand_prize"
                    if claim_attempt == 0
                    else "task:weekOrder:claim_grand_prize_retry"
                ),
                safe_radius_px=8.0,
                settle_s=state.submit_wait_s,
            )
            after_gp_frame = capture_frame(ctx)
            dismissed, settled_frame = dismiss_week_order_congrats_if_needed(
                ctx,
                after_gp_frame,
                label_prefix=f"task:weekOrder:dismiss_grand_prize_congrats_{claim_attempt + 1}",
            )
            after_gp_snap = observe_week_order_panel(ctx, settled_frame)
            if after_gp_snap.is_panel:
                state.current_frame = settled_frame
                state.snap = after_gp_snap
                state.sync_remaining(after_gp_snap)
                if state.snap.grand_prize_claimed:
                    state.grand_prize_claimed_now = True
                    state.action_evidences.append(
                        ActionEvidence(
                            kind="week_order_grand_prize_claimed",
                            summary=(
                                f"不差钱商人领取中心大奖"
                                f"（{state.snap.orders_done}/{state.snap.orders_total}）"
                            ),
                            before="unclaimed",
                            after="claimed",
                            delta=1,
                            verified=True,
                            frame_id=settled_frame.frame_id,
                        )
                    )
                    break
                if dismissed:
                    continue

    if not state.snap.grand_prize_claimed:
        return build_degraded_draft(
            ctx,
            state,
            reason="外圈订单已完成但点击中心大奖后未能验真已领取状态",
            orders_done=state.snap.orders_done,
            orders_total=state.snap.orders_total,
            grand_prize_claimed=False,
            grand_prize_claimable=True,
            skip_animation_checked=state.snap.skip_animation_checked,
        )

    clear_consumer_demands(ctx, state.task_id)
    now_ms = live_now_ms(ctx)
    if state.last_remaining_seconds is not None and state.last_remaining_seconds > 0:
        wake_at_ms = (
            now_ms
            + int(state.last_remaining_seconds) * 1000
            + WEEK_ORDER_COMPLETED_BUFFER_MS
        )
        wait_summary = (
            f"不差钱商人本轮已完成（{state.snap.orders_done}/{state.snap.orders_total}），"
            "中心大奖已领取，休眠至本轮活动结束"
        )
    else:
        wake_at_ms = now_ms + WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS
        wait_summary = (
            f"不差钱商人本轮已完成（{state.snap.orders_done}/{state.snap.orders_total}），"
            "中心大奖已领取，休眠 12 小时兜底复检"
        )

    done_res = WeekOrderRunResult(
        enabled=True,
        verified=True,
        event_open=True,
        orders_done=state.snap.orders_done,
        orders_total=state.snap.orders_total,
        remaining_seconds=state.last_remaining_seconds,
        remaining_text=state.last_remaining_text,
        submitted_count=state.submitted_count,
        grand_prize_claimed=True,
        grand_prize_claimed_now=state.grand_prize_claimed_now,
        grand_prize_claimable=False,
        skip_animation_checked=state.snap.skip_animation_checked,
        cooldown_kind="completed",
        next_due_at_ms=wake_at_ms,
        skipped_reason=wait_summary,
    )
    ctx.set_module_output(state.module_id, done_res)
    await persist_week_order_cooldown(
        ctx,
        module_id=state.module_id,
        next_due_at_ms=wake_at_ms,
        cooldown_kind_code=WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
        result=done_res,
    )
    return TaskExecutionDraft.waiting_schedule(
        wake_at_ms,
        persistent=True,
        wait_summary=wait_summary,
        claimed_made_progress=bool(state.action_evidences),
        action_evidences=tuple(state.action_evidences),
        verified_noop=(not state.action_evidences),
        verified_noop_reason=("week_order_all_completed" if not state.action_evidences else ""),
        event=build_progress_event(
            submitted_count=state.submitted_count,
            grand_prize_claimed_now=state.grand_prize_claimed_now,
            orders_done=state.snap.orders_done,
            orders_total=state.snap.orders_total,
        ),
    )


def _step_sufficient_order(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
) -> tuple[str, TaskExecutionDraft | None]:
    """分支 2：全绿可交订单 -> 高优礼让检查、安全点击交单、正交进度验证与软抢占。"""
    higher_sources = find_higher_priority_active_demand_sources(
        ctx,
        demand_source="weekOrder",
        source_id=state.task_id,
    )
    if higher_sources:
        clear_consumer_demands(ctx, state.task_id)
        waiting_draft = build_demand_recheck_waiting_draft(
            ctx,
            subject_prefix="不差钱商人",
            yielded=True,
            wrote_demand_table=False,
            claimed_made_progress=bool(state.action_evidences),
            action_evidences=tuple(state.action_evidences),
            event=build_progress_event(
                submitted_count=state.submitted_count,
                grand_prize_claimed_now=state.grand_prize_claimed_now,
                orders_done=state.snap.orders_done,
                orders_total=state.snap.orders_total,
            ),
        )
        yield_res = WeekOrderRunResult(
            enabled=True,
            verified=True,
            event_open=True,
            orders_done=state.snap.orders_done,
            orders_total=state.snap.orders_total,
            remaining_seconds=state.last_remaining_seconds,
            remaining_text=state.last_remaining_text,
            submitted_count=state.submitted_count,
            grand_prize_claimed=state.snap.grand_prize_claimed,
            grand_prize_claimed_now=state.grand_prize_claimed_now,
            skip_animation_checked=state.snap.skip_animation_checked,
            yielded_to_higher_priority=True,
            yielding_sources=higher_sources,
            cooldown_kind="recheck",
            next_due_at_ms=waiting_draft.wake_at_ms,
            skipped_reason=waiting_draft.wait_summary,
        )
        ctx.set_module_output(state.module_id, yield_res)
        save_runtime_snapshot(ctx, yield_res)
        return "return", waiting_draft

    if state.submitted_count >= MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT:
        return "break", None

    prev_done = state.snap.orders_done
    prev_total = state.snap.orders_total or WEEK_ORDER_TOTAL_ORDERS_DEFAULT
    safe_click(
        ctx,
        WEEK_ORDER_SUBMIT_BTN_PT[0],
        WEEK_ORDER_SUBMIT_BTN_PT[1],
        label=f"task:weekOrder:submit_{state.submitted_count + 1}",
        safe_radius_px=6.0,
        settle_s=state.submit_wait_s,
    )
    after_click = capture_frame(ctx)

    if is_shortage_modal_open(ctx, after_click):
        return "return", handle_shortage_modal(
            ctx, state, modal_frame=after_click, cur_snap=state.snap
        )

    _dismissed, settled = dismiss_week_order_congrats_if_needed(
        ctx,
        after_click,
        label_prefix=f"task:weekOrder:dismiss_congrats_{state.submitted_count + 1}",
    )
    if is_shortage_modal_open(ctx, settled):
        return "return", handle_shortage_modal(
            ctx, state, modal_frame=settled, cur_snap=state.snap
        )

    new_snap = observe_week_order_panel(ctx, settled)
    if (
        new_snap.is_panel
        and prev_done is not None
        and new_snap.orders_done == prev_done
        and state.submit_wait_s > 0.0
        and ctx.ports is not None
    ):
        ctx.ports.clock.sleep_interruptible(0.6)
        retry_frame = capture_frame(ctx)
        if is_shortage_modal_open(ctx, retry_frame):
            return "return", handle_shortage_modal(
                ctx, state, modal_frame=retry_frame, cur_snap=state.snap
            )
        _d2, settled = dismiss_week_order_congrats_if_needed(
            ctx,
            retry_frame,
            label_prefix=f"task:weekOrder:dismiss_congrats_late_{state.submitted_count + 1}",
        )
        new_snap = observe_week_order_panel(ctx, settled)

    if not new_snap.is_panel:
        return "return", build_degraded_draft(
            ctx,
            state,
            reason="点击「全部交货」后未能返回「不差钱商人」主面板",
            orders_done=prev_done,
            orders_total=prev_total,
            verified=False,
        )

    if (
        prev_done is not None
        and new_snap.orders_done is not None
        and new_snap.orders_done > prev_done
    ):
        record_submitted_progress(
            ctx,
            state,
            prev_done=prev_done,
            new_snap=new_snap,
            frame_id=settled.frame_id,
            fallback_total=prev_total,
        )
        state.current_frame = settled
        state.snap = new_snap

        if should_preempt(ctx):
            preempt_res = WeekOrderRunResult(
                enabled=True,
                verified=True,
                event_open=True,
                orders_done=state.snap.orders_done,
                orders_total=state.snap.orders_total,
                remaining_seconds=state.last_remaining_seconds,
                remaining_text=state.last_remaining_text,
                submitted_count=state.submitted_count,
                grand_prize_claimed=state.snap.grand_prize_claimed,
                grand_prize_claimed_now=state.grand_prize_claimed_now,
                skip_animation_checked=state.snap.skip_animation_checked,
                preempted=True,
                skipped_reason="preempted",
            )
            ctx.set_module_output(state.module_id, preempt_res)
            save_runtime_snapshot(ctx, preempt_res)
            return "return", TaskExecutionDraft.preempted(
                claimed_made_progress=bool(state.action_evidences),
                action_evidences=tuple(state.action_evidences),
                event=build_progress_event(
                    submitted_count=state.submitted_count,
                    grand_prize_claimed_now=state.grand_prize_claimed_now,
                    orders_done=state.snap.orders_done,
                    orders_total=state.snap.orders_total,
                ),
            )
        return "continue", None

    if state.no_change_retries < 1:
        state.no_change_retries += 1
        state.current_frame = settled
        state.snap = new_snap
        return "continue", None

    return "return", build_degraded_draft(
        ctx,
        state,
        reason="点击「全部交货」后进度未递增且未弹出「所需产品不足」弹窗",
        orders_done=new_snap.orders_done,
        orders_total=new_snap.orders_total,
        grand_prize_claimed=new_snap.grand_prize_claimed,
        skip_animation_checked=new_snap.skip_animation_checked,
    )


async def execute_week_order_delivery(
    ctx: TaskExecutionContext,
    *,
    entry: EntryVerificationResult,
    module_id: str,
    task_id: str,
) -> TaskExecutionDraft:
    """执行不差钱商人完整交付闭环（非活动期休眠 / 跳过动画 / 交单 / 领奖 / 缺料写表）。"""
    raise_if_interrupted(ctx)
    ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}

    if bool(ps.get("event_inactive")):
        return await handle_inactive_period(ctx, module_id=module_id, task_id=task_id)

    wait_s = post_click_settle_s(ctx)
    submit_wait_s = submit_settle_s(ctx)

    current_frame: CapturedFrame = (
        ps["panel_frame"]
        if isinstance(ps.get("panel_frame"), CapturedFrame)
        else capture_frame(ctx)
    )
    snap: WeekOrderPanelSnapshot = (
        ps["panel_snap"]
        if isinstance(ps.get("panel_snap"), WeekOrderPanelSnapshot)
        else observe_week_order_panel(ctx, current_frame)
    )
    if not snap.is_panel:
        err_res = WeekOrderRunResult(
            enabled=True,
            verified=False,
            event_open=True,
            error_reason="未检测到「不差钱商人」主面板",
        )
        ctx.set_module_output(module_id, err_res)
        return TaskExecutionDraft.degraded(reason="未检测到「不差钱商人」主面板")

    if not snap.skip_animation_checked:
        safe_click(
            ctx,
            WEEK_ORDER_SKIP_ANIM_PT[0],
            WEEK_ORDER_SKIP_ANIM_PT[1],
            label="task:weekOrder:enable_skip_anim",
            safe_radius_px=6.0,
            settle_s=wait_s,
        )
        current_frame = capture_frame(ctx)
        snap = observe_week_order_panel(ctx, current_frame)
        if not snap.is_panel:
            err_res = WeekOrderRunResult(
                enabled=True,
                verified=False,
                event_open=True,
                error_reason="勾选「跳过动画」后丢失「不差钱商人」主面板",
            )
            ctx.set_module_output(module_id, err_res)
            return TaskExecutionDraft.degraded(reason="勾选「跳过动画」后丢失「不差钱商人」主面板")

    state = WeekOrderDeliveryState(
        module_id=module_id,
        task_id=task_id,
        current_frame=current_frame,
        snap=snap,
        submit_wait_s=submit_wait_s,
        last_remaining_seconds=snap.remaining_seconds,
        last_remaining_text=snap.remaining_text,
    )

    for _loop_idx in range(MAX_WEEK_ORDER_LOOP_ITERATIONS):
        raise_if_interrupted(ctx)
        state.sync_remaining(state.snap)

        if state.snap.is_all_orders_done:
            return await _handle_all_orders_done(ctx, state)

        if state.snap.all_slots_sufficient and not state.snap.missing_slot_indices:
            action, draft = _step_sufficient_order(ctx, state)
            if action == "return" and draft is not None:
                return draft
            if action == "break":
                break
            continue

        if state.snap.missing_slot_indices:
            action, draft = step_missing_order_shortage(ctx, state)
            if action == "return" and draft is not None:
                return draft
            continue

        shared_modals.save_unknown_item_crop_best_effort(
            state.current_frame.frame_bgr,
            WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI,
            tag="week_order_no_active_slots",
        )
        return build_degraded_draft(
            ctx,
            state,
            reason="未识别到有效的「不差钱商人」订单槽位状态",
            orders_done=state.snap.orders_done,
            orders_total=state.snap.orders_total,
            include_event=False,
        )

    cycle_res = WeekOrderRunResult(
        enabled=True,
        verified=True,
        event_open=True,
        orders_done=state.snap.orders_done,
        orders_total=state.snap.orders_total,
        remaining_seconds=state.last_remaining_seconds,
        remaining_text=state.last_remaining_text,
        submitted_count=state.submitted_count,
        grand_prize_claimed=state.snap.grand_prize_claimed,
        grand_prize_claimed_now=state.grand_prize_claimed_now,
        skip_animation_checked=state.snap.skip_animation_checked,
    )
    ctx.set_module_output(state.module_id, cycle_res)
    save_runtime_snapshot(ctx, cycle_res)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=bool(state.action_evidences),
        action_evidences=tuple(state.action_evidences),
        verified_noop=(not state.action_evidences),
        verified_noop_reason="week_order_cycle_capped" if not state.action_evidences else "",
        event=build_progress_event(
            submitted_count=state.submitted_count,
            grand_prize_claimed_now=state.grand_prize_claimed_now,
            orders_done=state.snap.orders_done,
            orders_total=state.snap.orders_total,
        ),
    )


__all__ = [
    "execute_week_order_delivery",
    "handle_inactive_period",
    "handle_shortage_modal",
]
