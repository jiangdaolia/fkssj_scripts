"""不差钱商人右侧活动栏进场查找、恭喜获得消解与规范撤退（Layer 3）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.shared.modals import (
    close_shortage_modal_verified,
    dismiss_congrats_modal_if_present,
    dismiss_shortage_modal_if_present,
    is_congrats_modal,
    is_shortage_modal_open,
)
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
)
from backend.vision.ports import CapturedFrame

from .layout import (
    ENTRY_DIAG_HARD_FAIL_REASONS,
    MAX_RIGHT_COL_SCROLLS,
    RIGHT_COL_BOTTOM_MAD_THRESHOLD,
    RIGHT_COL_DIFF_ROI,
    RIGHT_COL_NUDGE_END_Y,
    RIGHT_COL_NUDGE_START_Y,
    RIGHT_COL_SCROLL_DURATION_S,
    RIGHT_COL_SCROLL_END_Y,
    RIGHT_COL_SCROLL_MAX_BEND_PX,
    RIGHT_COL_SCROLL_START_Y,
)
from .vision import observe_week_order_panel


def right_col_mad(prev_bgr: Any, cur_bgr: Any) -> float:
    """计算相邻两帧基地右侧活动栏区域的平均绝对像素差（MAD），用于判别滚到底部提前收敛。"""
    if prev_bgr is None or cur_bgr is None:
        return 0.0
    prev_arr = np.asarray(prev_bgr)
    cur_arr = np.asarray(cur_bgr)
    if prev_arr.ndim < 2 or prev_arr.shape != cur_arr.shape:
        return 0.0
    h, w = prev_arr.shape[:2]
    x1, y1, x2, y2 = RIGHT_COL_DIFF_ROI
    ix1, iy1 = max(0, min(w, x1)), max(0, min(h, y1))
    ix2, iy2 = max(ix1, min(w, x2)), max(iy1, min(h, y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    diff = np.abs(
        cur_arr[iy1:iy2, ix1:ix2].astype(np.float32)
        - prev_arr[iy1:iy2, ix1:ix2].astype(np.float32)
    )
    return float(diff.mean())


def dismiss_week_order_congrats_if_needed(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    label_prefix: str,
) -> tuple[bool, CapturedFrame]:
    """若当前帧为「恭喜获得」或脱离主面板遮罩态，经安全空白位消解并返回稳定帧。"""
    if is_congrats_modal(
        ctx,
        frame,
        title_roi_name="week_order_congrats_title",
        hint_roi_name="week_order_congrats_hint",
    ):
        return dismiss_congrats_modal_if_present(
            ctx,
            frame,
            return_anchor_name="red_back_btn",
            label_prefix=label_prefix,
            title_roi_name="week_order_congrats_title",
            hint_roi_name="week_order_congrats_hint",
        )
    snap = observe_week_order_panel(ctx, frame)
    if snap.is_panel or is_clean_hud_frame(ctx, frame):
        return False, frame
    return dismiss_congrats_modal_if_present(
        ctx,
        frame,
        return_anchor_name="red_back_btn",
        label_prefix=label_prefix,
        title_roi_name="week_order_congrats_title",
        hint_roi_name="week_order_congrats_hint",
    )


def _read_entry_diag_reason(diag_getter: Any) -> str:
    if not callable(diag_getter):
        return ""
    diag = diag_getter()
    if isinstance(diag, Mapping):
        return str(diag.get("reason") or "").strip()
    return ""


def _open_verified_entry(
    ctx: TaskExecutionContext,
    *,
    ports: Any,
    clicker: Any,
    entry_proof: Any,
    fallback_frame_id: str,
    label_suffix: str,
    cur_scrolled_steps: int,
    scroll_settle_s: float,
) -> EntryVerificationResult:
    if not callable(clicker):
        return EntryVerificationResult.failed(
            "context_proof_clicker_unavailable",
            target_name="不差钱商人",
            frame_id=fallback_frame_id,
        )
    clicker(entry_proof, label=f"activity.weekOrder:open_entry_{label_suffix}")
    if scroll_settle_s > 0.0:
        ports.clock.sleep_interruptible(scroll_settle_s)
    post_frame = capture_frame(ctx)
    panel_snap = observe_week_order_panel(ctx, post_frame)
    if not panel_snap.is_panel and scroll_settle_s > 0.0:
        ports.clock.sleep_interruptible(0.4)
        post_frame = capture_frame(ctx)
        panel_snap = observe_week_order_panel(ctx, post_frame)
    if panel_snap.is_panel:
        return EntryVerificationResult.ok(
            target_name="不差钱商人",
            matched_anchors=("activity_week_order_entry",),
            ocr_summary=f"{panel_snap.title_text} {panel_snap.progress_text}".strip(),
            frame_id=post_frame.frame_id,
            panel_session={
                "panel_frame": post_frame,
                "panel_snap": panel_snap,
                "event_inactive": False,
                "scrolled_steps": cur_scrolled_steps,
            },
        )
    return EntryVerificationResult.failed(
        "点击「不差钱商人」入口后未能正交验真面板",
        target_name="不差钱商人",
        frame_id=post_frame.frame_id,
    )


def _nudge_out_of_forbidden_zone(
    ctx: TaskExecutionContext,
    *,
    ports: Any,
    frame: CapturedFrame,
    scroll_step: int,
    scrolled_steps: int,
    scroll_settle_s: float,
    entry_verifier: Callable[..., Any],
    scroll_verifier: Callable[..., Any],
    diag_getter: Any,
    clicker: Any,
    dragger: Callable[..., Any],
) -> tuple[EntryVerificationResult | None, CapturedFrame, int]:
    """图标中心恰好落入禁区带时执行最多两次小步微滑并复检入口。"""
    for nudge_idx, (ny_start, ny_end) in enumerate(
        (
            (RIGHT_COL_NUDGE_START_Y, RIGHT_COL_NUDGE_END_Y),
            (RIGHT_COL_NUDGE_END_Y, RIGHT_COL_NUDGE_START_Y),
        )
    ):
        nudge_proof = scroll_verifier(
            frame.frame_bgr,
            start_y=ny_start,
            end_y=ny_end,
            frame_id=frame.frame_id or f"week_order_nudge_{scroll_step}_{nudge_idx}",
        )
        if nudge_proof is None:
            return (
                EntryVerificationResult.failed(
                    "禁区带微滑时右侧活动栏滚动验真失败",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                ),
                frame,
                scrolled_steps,
            )
        before_nudge_bgr = frame.frame_bgr
        dragger(
            nudge_proof,
            duration_s=RIGHT_COL_SCROLL_DURATION_S,
            max_bend_px=RIGHT_COL_SCROLL_MAX_BEND_PX,
            label=f"activity.weekOrder:nudge_right_col_{scroll_step + 1}_{nudge_idx + 1}",
        )
        scrolled_steps += 1
        if scroll_settle_s > 0.0:
            ports.clock.sleep_interruptible(scroll_settle_s)
        frame = capture_frame(ctx)
        nudge_entry_proof = entry_verifier(
            frame.frame_bgr,
            frame_id=frame.frame_id or f"week_order_entry_nudge_{scroll_step}_{nudge_idx}",
        )
        if nudge_entry_proof is not None:
            return (
                _open_verified_entry(
                    ctx,
                    ports=ports,
                    clicker=clicker,
                    entry_proof=nudge_entry_proof,
                    fallback_frame_id=frame.frame_id,
                    label_suffix=f"nudge_{scroll_step + 1}_{nudge_idx + 1}",
                    cur_scrolled_steps=scrolled_steps,
                    scroll_settle_s=scroll_settle_s,
                ),
                frame,
                scrolled_steps,
            )
        nudge_reason = _read_entry_diag_reason(diag_getter)
        if nudge_reason in ENTRY_DIAG_HARD_FAIL_REASONS:
            return (
                EntryVerificationResult.failed(
                    f"微滑后右侧活动栏入口验真前置门禁失败（{nudge_reason}）",
                    target_name="不差钱商人",
                    frame_id=frame.frame_id,
                ),
                frame,
                scrolled_steps,
            )
        # 若首次向上微滑已经移动了列表（非触底顶死）或不再是 zone_rejected，结束微滑复检
        if (
            nudge_reason != "zone_rejected"
            or right_col_mad(before_nudge_bgr, frame.frame_bgr) >= RIGHT_COL_BOTTOM_MAD_THRESHOLD
        ):
            break
    return None, frame, scrolled_steps


def _restore_right_col_scroll(
    ctx: TaskExecutionContext,
    *,
    ports: Any,
    frame: CapturedFrame,
    scrolled_steps: int,
    scroll_settle_s: float,
    scroll_verifier: Callable[..., Any],
    dragger: Callable[..., Any],
) -> None:
    """确认不在活动期后按实际滑动步数回滑还原右侧栏（触顶提前收敛）。"""
    cur_restore_frame = frame
    for r_idx in range(scrolled_steps):
        raise_if_interrupted(ctx)
        down_proof = scroll_verifier(
            cur_restore_frame.frame_bgr,
            start_y=RIGHT_COL_SCROLL_END_Y,
            end_y=RIGHT_COL_SCROLL_START_Y,
            frame_id=cur_restore_frame.frame_id or f"week_order_restore_{r_idx}",
        )
        if down_proof is None:
            break
        dragger(
            down_proof,
            duration_s=RIGHT_COL_SCROLL_DURATION_S,
            max_bend_px=RIGHT_COL_SCROLL_MAX_BEND_PX,
            label=f"activity.weekOrder:restore_right_col_{r_idx + 1}",
        )
        if scroll_settle_s > 0.0:
            ports.clock.sleep_interruptible(scroll_settle_s)
        if r_idx + 1 < scrolled_steps:
            next_restore_frame = capture_frame(ctx)
            if (
                right_col_mad(cur_restore_frame.frame_bgr, next_restore_frame.frame_bgr)
                < RIGHT_COL_BOTTOM_MAD_THRESHOLD
            ):
                break
            cur_restore_frame = next_restore_frame


def enter_week_order_panel(ctx: TaskExecutionContext) -> EntryVerificationResult:
    """基地右侧活动栏安全进场查找「不差钱商人」（或确认完整触底后归类为非活动期）。"""
    raise_if_interrupted(ctx)
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return EntryVerificationResult.failed("ports_unavailable", target_name="不差钱商人")

    wait_s = post_click_settle_s(ctx)
    scroll_settle_s = max(0.6, wait_s) if wait_s > 0.0 else wait_s

    frame = capture_frame(ctx)
    direct_snap = observe_week_order_panel(ctx, frame)
    if direct_snap.is_panel:
        return EntryVerificationResult.ok(
            target_name="不差钱商人",
            matched_anchors=("week_order_panel",),
            ocr_summary=f"{direct_snap.title_text} {direct_snap.progress_text}".strip(),
            frame_id=frame.frame_id,
            panel_session={
                "panel_frame": frame,
                "panel_snap": direct_snap,
                "event_inactive": False,
                "scrolled_steps": 0,
            },
        )

    right_col = getattr(ports.vision, "right_col", None)
    entry_verifier = getattr(right_col, "verify_week_order_entry", None)
    scroll_verifier = getattr(right_col, "verify_scroll", None)
    diag_getter = getattr(right_col, "get_last_week_order_diagnostics", None)
    clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    dragger = getattr(ports.input_driver, "drag_with_context_proof", None)

    if not callable(entry_verifier) or not callable(scroll_verifier) or not callable(dragger):
        return EntryVerificationResult.failed(
            "右侧活动栏入口验真或滚动能力缺失，无法确认活动状态",
            target_name="不差钱商人",
            frame_id=frame.frame_id,
        )

    # 首帧准入校验：必须处于干净 HUD 或有效右侧活动栏上下文，严禁在弹窗/异常界面下误判非活动期
    prefetched_scroll_proof: Any = None
    if not is_clean_hud_frame(ctx, frame):
        prefetched_scroll_proof = scroll_verifier(
            frame.frame_bgr,
            start_y=RIGHT_COL_SCROLL_START_Y,
            end_y=RIGHT_COL_SCROLL_END_Y,
            frame_id=frame.frame_id or "week_order_preflight_scroll",
        )
        if prefetched_scroll_proof is None:
            return EntryVerificationResult.failed(
                "当前非干净主界面且右侧活动栏滚动验真失败，禁止误判非活动期",
                target_name="不差钱商人",
                frame_id=frame.frame_id,
            )

    prev_bgr: Any = None
    scrolled_steps = 0
    confirmed_bottom = False
    completed_all_scrolls = False

    for scroll_step in range(MAX_RIGHT_COL_SCROLLS + 1):
        raise_if_interrupted(ctx)
        entry_proof = entry_verifier(
            frame.frame_bgr,
            frame_id=frame.frame_id or f"week_order_entry_{scroll_step}",
        )
        if entry_proof is not None:
            return _open_verified_entry(
                ctx,
                ports=ports,
                clicker=clicker,
                entry_proof=entry_proof,
                fallback_frame_id=frame.frame_id,
                label_suffix=str(scroll_step + 1),
                cur_scrolled_steps=scrolled_steps,
                scroll_settle_s=scroll_settle_s,
            )

        diag_reason = _read_entry_diag_reason(diag_getter)
        if diag_reason in ENTRY_DIAG_HARD_FAIL_REASONS:
            return EntryVerificationResult.failed(
                f"右侧活动栏入口验真前置门禁失败（{diag_reason}）",
                target_name="不差钱商人",
                frame_id=frame.frame_id,
            )

        if diag_reason == "zone_rejected":
            prefetched_scroll_proof = None
            nudge_result, frame, scrolled_steps = _nudge_out_of_forbidden_zone(
                ctx,
                ports=ports,
                frame=frame,
                scroll_step=scroll_step,
                scrolled_steps=scrolled_steps,
                scroll_settle_s=scroll_settle_s,
                entry_verifier=entry_verifier,
                scroll_verifier=scroll_verifier,
                diag_getter=diag_getter,
                clicker=clicker,
                dragger=dragger,
            )
            if nudge_result is not None:
                return nudge_result

        scroll_proof = prefetched_scroll_proof
        prefetched_scroll_proof = None
        if scroll_proof is None:
            scroll_proof = scroll_verifier(
                frame.frame_bgr,
                start_y=RIGHT_COL_SCROLL_START_Y,
                end_y=RIGHT_COL_SCROLL_END_Y,
                frame_id=frame.frame_id or f"week_order_scroll_{scroll_step}",
            )
        if scroll_proof is None:
            return EntryVerificationResult.failed(
                "右侧活动栏滚动上下文验真失败（当前非干净主界面或存在阻挡弹窗）",
                target_name="不差钱商人",
                frame_id=frame.frame_id,
            )

        if prev_bgr is not None:
            if right_col_mad(prev_bgr, frame.frame_bgr) < RIGHT_COL_BOTTOM_MAD_THRESHOLD:
                confirmed_bottom = True
                break

        if scroll_step >= MAX_RIGHT_COL_SCROLLS:
            completed_all_scrolls = True
            break

        prev_bgr = frame.frame_bgr
        dragger(
            scroll_proof,
            duration_s=RIGHT_COL_SCROLL_DURATION_S,
            max_bend_px=RIGHT_COL_SCROLL_MAX_BEND_PX,
            label=f"activity.weekOrder:scroll_right_col_{scroll_step + 1}",
        )
        scrolled_steps += 1
        if scroll_settle_s > 0.0:
            ports.clock.sleep_interruptible(scroll_settle_s)
        frame = capture_frame(ctx)

    if not (confirmed_bottom or completed_all_scrolls):
        return EntryVerificationResult.failed(
            "右侧活动栏未能完成完整触底验真，禁止归类为非活动期",
            target_name="不差钱商人",
            frame_id=frame.frame_id,
        )

    if scrolled_steps > 0:
        _restore_right_col_scroll(
            ctx,
            ports=ports,
            frame=frame,
            scrolled_steps=scrolled_steps,
            scroll_settle_s=scroll_settle_s,
            scroll_verifier=scroll_verifier,
            dragger=dragger,
        )

    return EntryVerificationResult.ok(
        target_name="不差钱商人(未开放)",
        ocr_summary="not_in_activity_period",
        frame_id=frame.frame_id,
        panel_session={
            "event_inactive": True,
            "scrolled_steps": scrolled_steps,
        },
    )


def withdraw_week_order_panel(ctx: TaskExecutionContext) -> None:
    """自内向外幂等撤退：缺货弹窗 → 恭喜获得遮罩 → 左下红返回回干净基地 HUD。"""
    wait_s = post_click_settle_s(ctx)

    def _handle_inner_modal(frame: CapturedFrame, step_idx: int) -> bool:
        if is_shortage_modal_open(ctx, frame):
            if not close_shortage_modal_verified(
                ctx,
                frame,
                label=f"task:weekOrder:withdraw_shortage_{step_idx}",
            ):
                dismiss_shortage_modal_if_present(
                    ctx,
                    frame,
                    label=f"task:weekOrder:withdraw_shortage_fallback_{step_idx}",
                )
            return True
        if is_congrats_modal(
            ctx,
            frame,
            title_roi_name="week_order_withdraw_congrats_title",
            hint_roi_name="week_order_withdraw_congrats_hint",
        ):
            dismiss_congrats_modal_if_present(
                ctx,
                frame,
                return_anchor_name="red_back_btn",
                label_prefix=f"task:weekOrder:withdraw_congrats_{step_idx}",
                title_roi_name="week_order_withdraw_congrats_title",
                hint_roi_name="week_order_withdraw_congrats_hint",
            )
            return True
        return False

    withdraw_via_red_back_to_clean_hud(
        ctx,
        label_prefix="task:weekOrder:withdraw",
        max_steps=6,
        back_pt=RED_BACK_PT,
        safe_radius_px=None,
        settle_s=wait_s,
        on_non_clean_frame=_handle_inner_modal,
        label_fn=lambda step_idx: (
            "task:weekOrder:withdraw_back"
            if step_idx == 0
            else f"task:weekOrder:withdraw_back_{step_idx}"
        ),
        verify_final_frame=False,
    )


__all__ = [
    "dismiss_week_order_congrats_if_needed",
    "enter_week_order_panel",
    "right_col_mad",
    "withdraw_week_order_panel",
]
