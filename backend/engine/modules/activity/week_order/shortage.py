"""不差钱商人缺料弹窗解析、过渡态复拍重试与共享结果辅助（Layer 4）。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, TaskExecutionDraft
from backend.engine.shared import modals as shared_modals
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    build_modal_table_demands,
    clear_consumer_demands,
    set_consumer_demands,
)
from backend.engine.shared.modals import (
    SHORTAGE_LIST_ROI,
    close_shortage_modal_verified,
    dismiss_shortage_modal_if_present,
    is_congrats_modal,
    is_shortage_modal_open,
    read_shortage_modal_deficits,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

from .layout import (
    WEEK_ORDER_SUBMIT_BTN_PT,
    WEEK_ORDER_TOTAL_ORDERS_DEFAULT,
    WeekOrderPanelSnapshot,
    WeekOrderRunResult,
)
from .navigation import dismiss_week_order_congrats_if_needed
from .state import (
    WeekOrderDeliveryState,
    build_progress_event,
    save_runtime_snapshot,
)
from .vision import observe_week_order_panel


def build_degraded_draft(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
    *,
    reason: str,
    orders_done: int | None,
    orders_total: int | None,
    verified: bool = True,
    grand_prize_claimed: bool = False,
    grand_prize_claimable: bool = False,
    skip_animation_checked: bool = False,
    include_event: bool = True,
) -> TaskExecutionDraft:
    """落盘异常回执并返回带既有进度证据的局部降级草案。"""
    err_res = WeekOrderRunResult(
        enabled=True,
        verified=verified,
        event_open=True,
        orders_done=orders_done,
        orders_total=orders_total,
        remaining_seconds=state.last_remaining_seconds,
        remaining_text=state.last_remaining_text,
        submitted_count=state.submitted_count,
        grand_prize_claimed=grand_prize_claimed,
        grand_prize_claimed_now=state.grand_prize_claimed_now,
        grand_prize_claimable=grand_prize_claimable,
        skip_animation_checked=skip_animation_checked,
        error_reason=reason,
    )
    ctx.set_module_output(state.module_id, err_res)
    save_runtime_snapshot(ctx, err_res)
    return TaskExecutionDraft.degraded(
        reason=reason,
        claimed_made_progress=bool(state.action_evidences),
        action_evidences=tuple(state.action_evidences),
        event=(
            build_progress_event(
                submitted_count=state.submitted_count,
                grand_prize_claimed_now=state.grand_prize_claimed_now,
                orders_done=orders_done,
                orders_total=orders_total,
            )
            if include_event
            else None
        ),
    )


def record_submitted_progress(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
    *,
    prev_done: int,
    new_snap: WeekOrderPanelSnapshot,
    frame_id: str,
    fallback_total: int = WEEK_ORDER_TOTAL_ORDERS_DEFAULT,
) -> None:
    """记录经正交进度递增验证的订单交付计数与动作证据。"""
    assert new_snap.orders_done is not None
    delta = int(new_snap.orders_done - prev_done)
    state.submitted_count += delta
    state.no_change_retries = 0
    clear_consumer_demands(ctx, state.task_id)
    state.action_evidences.append(
        ActionEvidence(
            kind="week_order_submitted",
            summary=(
                f"不差钱商人交付订单"
                f"（{prev_done} -> {new_snap.orders_done}/"
                f"{new_snap.orders_total or fallback_total}）"
            ),
            before=prev_done,
            after=new_snap.orders_done,
            delta=delta,
            verified=True,
            frame_id=frame_id,
        )
    )


def handle_shortage_modal(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
    *,
    modal_frame: CapturedFrame,
    cur_snap: WeekOrderPanelSnapshot,
) -> TaskExecutionDraft:
    """解析通用「所需产品不足」弹窗、安全关闭并将缺口按总需量写入模块需求表。"""
    deficits, invalid_rows = read_shortage_modal_deficits(
        ctx,
        modal_frame,
        roi_name="week_order_shortage",
        save_crop_tag="week_order_shortage_unknown",
    )
    if not close_shortage_modal_verified(
        ctx,
        modal_frame,
        label="task:weekOrder:close_shortage_modal",
    ):
        dismiss_shortage_modal_if_present(
            ctx,
            modal_frame,
            label="task:weekOrder:close_shortage_modal_fallback",
        )

    if not deficits:
        shared_modals.save_unknown_item_crop_best_effort(
            modal_frame.frame_bgr,
            SHORTAGE_LIST_ROI,
            tag="week_order_shortage_empty",
        )
        reason = (
            f"「所需产品不足」弹窗 179 词典解析失败（invalid={invalid_rows}）"
            if invalid_rows
            else "「所需产品不足」弹窗未解析出任何有效缺口物品"
        )
        return build_degraded_draft(
            ctx,
            state,
            reason=reason,
            orders_done=cur_snap.orders_done,
            orders_total=cur_snap.orders_total,
            grand_prize_claimed=cur_snap.grand_prize_claimed,
            skip_animation_checked=cur_snap.skip_animation_checked,
        )

    table_demands = build_modal_table_demands(ctx, deficits)
    set_consumer_demands(
        ctx,
        state.task_id,
        table_demands,
        demand_source="weekOrder",
        module_id=state.module_id,
    )
    waiting_draft = build_demand_recheck_waiting_draft(
        ctx,
        subject_prefix="不差钱商人",
        yielded=False,
        wrote_demand_table=True,
        wait_summary_template="不差钱商人缺料已登记模块需求表，约 {cooldown_min} 分钟后重检",
        claimed_made_progress=bool(state.action_evidences),
        action_evidences=tuple(state.action_evidences),
        event=build_progress_event(
            submitted_count=state.submitted_count,
            grand_prize_claimed_now=state.grand_prize_claimed_now,
            orders_done=cur_snap.orders_done,
            orders_total=cur_snap.orders_total,
        ),
    )
    res = WeekOrderRunResult(
        enabled=True,
        verified=True,
        event_open=True,
        orders_done=cur_snap.orders_done,
        orders_total=cur_snap.orders_total,
        remaining_seconds=state.last_remaining_seconds,
        remaining_text=state.last_remaining_text,
        submitted_count=state.submitted_count,
        grand_prize_claimed=cur_snap.grand_prize_claimed,
        grand_prize_claimed_now=state.grand_prize_claimed_now,
        skip_animation_checked=cur_snap.skip_animation_checked,
        missing_deficits=dict(deficits),
        table_demands=dict(table_demands),
        cooldown_kind="recheck",
        next_due_at_ms=waiting_draft.wake_at_ms,
        skipped_reason=waiting_draft.wait_summary,
    )
    ctx.set_module_output(state.module_id, res)
    save_runtime_snapshot(ctx, res)
    return waiting_draft


def step_missing_order_shortage(
    ctx: TaskExecutionContext,
    state: WeekOrderDeliveryState,
) -> tuple[str, TaskExecutionDraft | None]:
    """分支 3：缺料订单 -> 零消耗点击「全部交货」唤起通用缺货弹窗解析写表（含过渡态复拍与重试）。"""
    prev_done = state.snap.orders_done
    last_modal_frame = state.current_frame
    recovered_to_panel = False

    for open_attempt in range(2):
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            WEEK_ORDER_SUBMIT_BTN_PT[0],
            WEEK_ORDER_SUBMIT_BTN_PT[1],
            label=(
                "task:weekOrder:open_shortage_modal"
                if open_attempt == 0
                else "task:weekOrder:open_shortage_modal_retry"
            ),
            safe_radius_px=6.0,
            settle_s=state.submit_wait_s,
        )
        for probe_idx in range(2):
            if probe_idx == 1 and state.submit_wait_s > 0.0 and ctx.ports is not None:
                ctx.ports.clock.sleep_interruptible(0.5)
            modal_frame = capture_frame(ctx)
            last_modal_frame = modal_frame

            if is_shortage_modal_open(ctx, modal_frame):
                return "return", handle_shortage_modal(
                    ctx, state, modal_frame=modal_frame, cur_snap=state.snap
                )

            if is_congrats_modal(
                ctx,
                modal_frame,
                title_roi_name="week_order_congrats_title",
                hint_roi_name="week_order_congrats_hint",
            ):
                _d, settled = dismiss_week_order_congrats_if_needed(
                    ctx,
                    modal_frame,
                    label_prefix=f"task:weekOrder:dismiss_unexpected_congrats_{open_attempt + 1}",
                )
                re_snap = observe_week_order_panel(ctx, settled)
                if (
                    re_snap.is_panel
                    and prev_done is not None
                    and re_snap.orders_done is not None
                    and re_snap.orders_done > prev_done
                ):
                    record_submitted_progress(
                        ctx, state, prev_done=prev_done, new_snap=re_snap, frame_id=settled.frame_id
                    )
                    state.current_frame = settled
                    state.snap = re_snap
                    recovered_to_panel = True
                    break
                if re_snap.is_panel:
                    state.current_frame = settled
                    state.snap = re_snap
                    if re_snap.is_all_orders_done or (
                        re_snap.all_slots_sufficient and not re_snap.missing_slot_indices
                    ):
                        recovered_to_panel = True
                        break

            re_snap = observe_week_order_panel(ctx, modal_frame)
            if re_snap.is_panel:
                if (
                    prev_done is not None
                    and re_snap.orders_done is not None
                    and re_snap.orders_done > prev_done
                ):
                    record_submitted_progress(
                        ctx,
                        state,
                        prev_done=prev_done,
                        new_snap=re_snap,
                        frame_id=modal_frame.frame_id,
                    )
                    state.current_frame = modal_frame
                    state.snap = re_snap
                    recovered_to_panel = True
                    break
                if re_snap.is_all_orders_done or (
                    re_snap.all_slots_sufficient and not re_snap.missing_slot_indices
                ):
                    state.current_frame = modal_frame
                    state.snap = re_snap
                    recovered_to_panel = True
                    break

        if recovered_to_panel:
            break

    if recovered_to_panel:
        return "continue", None

    shared_modals.save_unknown_item_crop_best_effort(
        last_modal_frame.frame_bgr,
        SHORTAGE_LIST_ROI,
        tag="week_order_shortage_not_opened",
    )
    return "return", build_degraded_draft(
        ctx,
        state,
        reason="缺料单点击「全部交货」后未弹出「所需产品不足」弹窗",
        orders_done=state.snap.orders_done,
        orders_total=state.snap.orders_total,
        grand_prize_claimed=state.snap.grand_prize_claimed,
        skip_animation_checked=state.snap.skip_animation_checked,
    )


__all__ = [
    "build_degraded_draft",
    "handle_shortage_modal",
    "record_submitted_progress",
    "step_missing_order_shortage",
]
