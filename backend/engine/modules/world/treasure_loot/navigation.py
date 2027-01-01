"""搁浅的货轮（`world.treasureLoot`）进场右栏滚动、打开货轮列表与规范撤退导航阶段（L5）。"""

from __future__ import annotations

import logging
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.shared.world_fleet.layout import WORLD_RETURN_TO_BASE_PT
from backend.engine.modules.world.treasure_loot.state import (
    ENTRY_OUTSIDE_HOURS_KEY,
    ENTRY_OVERVIEW_KEY,
    MAX_RIGHT_COL_SCROLLS,
    RIGHT_COL_SCROLL_MAD_THRESHOLD,
    RIGHT_COL_SCROLL_MAX_BEND_PX,
    RIGHT_COL_TOP_ANCHOR_TOKENS,
    right_col_mad,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_LIST_GO_COL_ROI,
    LOOT_LIST_TITLE_ROI,
    LOOT_MODAL_SAFE_DISMISS_PT,
    LOOT_OPEN_LIST_BTN_PT,
    LOOT_OPEN_LIST_BTN_ROI,
    LOOT_OVERVIEW_CLOSE_PT,
    TreasureLootListObservation,
    is_hour_allowed_for_plan,
    locate_open_list_button_pt,
    observe_treasure_loot_list,
    observe_treasure_loot_overview,
    observe_treasure_loot_target,
    parse_fleet_loot_plans,
)
from backend.engine.shared.navigation import has_red_back_button
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

_LOGGER = logging.getLogger(__name__)


def is_world_map_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    """判定当前是否处于世界大地图：优先视觉模板锚点 `hud_return_to_base`（与 HudGate / WorldNavigator 一致），OCR 兜底。"""
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None
    matcher = getattr(vision, "match_ui_anchor", None) if vision is not None else None
    if callable(matcher):
        try:
            match = matcher(frame.frame_bgr, "hud_return_to_base")
            if match is not None and bool(getattr(match, "matched", False)):
                return True
        except RuntimeError:
            pass
    lines = ocr_roi(
        ctx, frame, (720, 1600, 880, 1674), roi_name="loot_withdraw_bottom_right"
    )
    return any("基地" in str(ln.text or "") for ln in lines)


async def enter_treasure_loot_overview(
    ctx: TaskExecutionContext,
) -> EntryVerificationResult:
    """在右侧活动栏动态查找货轮小船图标并打开「搁浅的货轮」总览弹窗验真。"""
    raise_if_interrupted(ctx)
    ctx.set_module_output(ENTRY_OVERVIEW_KEY, None)
    ctx.set_module_output(ENTRY_OUTSIDE_HOURS_KEY, False)

    # 非手动直启且当前整点无任何已启用舰队允许出征时，0 点击短路免开弹窗
    if not ctx.is_manual_trigger:
        plans = parse_fleet_loot_plans(ctx.desired_config)
        enabled_plans = [
            p
            for p in plans
            if p.enabled and p.levels and p.max_personal_progress > 0
        ]
        now_ms = live_now_ms(ctx)
        if enabled_plans and not any(
            is_hour_allowed_for_plan(p, now_ms) for p in enabled_plans
        ):
            ctx.set_module_output(ENTRY_OUTSIDE_HOURS_KEY, True)
            return EntryVerificationResult.ok(target_name="outside_hours_noop")

    ports = getattr(ctx, "ports", None)
    if ports is None:
        return EntryVerificationResult.failed("ports_unavailable")

    wait_s = post_click_settle_s(ctx)
    settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

    prev_frame_bgr: Any = None
    initial_at_top = False
    step_diags: list[dict[str, Any]] = []
    right_col = getattr(ports.vision, "right_col", None)
    diag_getter = getattr(
        right_col, "get_last_treasure_loot_diagnostics", None
    )

    for scroll_step in range(MAX_RIGHT_COL_SCROLLS + 1):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        step_mad: float | None = (
            round(right_col_mad(prev_frame_bgr, frame.frame_bgr), 2)
            if prev_frame_bgr is not None
            else None
        )

        ov_direct = observe_treasure_loot_overview(ctx, frame)
        if ov_direct.is_overview_panel:
            ctx.set_module_output(ENTRY_OVERVIEW_KEY, ov_direct)
            return EntryVerificationResult.ok()

        entry_verifier = getattr(
            right_col, "verify_treasure_loot_entry", None
        )
        entry_proof = (
            entry_verifier(
                frame.frame_bgr, frame_id=frame.frame_id or f"loot_e_{scroll_step}"
            )
            if callable(entry_verifier)
            else None
        )
        diag_snap = dict(diag_getter()) if callable(diag_getter) else {}
        if scroll_step == 0:
            col_texts = diag_snap.get("right_col_ocr") or ()
            initial_at_top = any(
                tok in str(txt)
                for txt in col_texts
                for tok in RIGHT_COL_TOP_ANCHOR_TOKENS
            )
        step_diags.append(
            {
                "step": scroll_step,
                "mad": step_mad,
                "max_b": diag_snap.get("max_b"),
                "max_m": diag_snap.get("max_m"),
                "edge_at_m": diag_snap.get("edge_at_m"),
                "max_e": diag_snap.get("max_e"),
                "ocr": diag_snap.get("right_col_ocr") or [],
                "reason": diag_snap.get("reason"),
            }
        )

        if entry_proof is not None:
            clicker = getattr(ports.input_driver, "click_with_context_proof", None)
            if not callable(clicker):
                return EntryVerificationResult.failed(
                    "context_proof_clicker_unavailable"
                )
            clicker(
                entry_proof, label=f"treasure_loot:open_entry_{scroll_step + 1}"
            )
            if settle > 0.0:
                ports.clock.sleep_interruptible(settle)
            post_frame = capture_frame(ctx)
            ov = observe_treasure_loot_overview(ctx, post_frame)
            if not ov.is_overview_panel and settle > 0.0:
                ports.clock.sleep_interruptible(0.5)
                post_frame = capture_frame(ctx)
                ov = observe_treasure_loot_overview(ctx, post_frame)
            if ov.is_overview_panel:
                ctx.set_module_output(ENTRY_OVERVIEW_KEY, ov)
                return EntryVerificationResult.ok()
            return EntryVerificationResult.failed(
                "treasure_loot_overview_not_verified"
            )

        if scroll_step >= MAX_RIGHT_COL_SCROLLS:
            break

        stuck_prev = (
            step_mad is not None and step_mad < RIGHT_COL_SCROLL_MAD_THRESHOLD
        )
        if scroll_step == 0:
            scroll_start_y, scroll_end_y, drag_duration_s = 960.0, 560.0, 0.45
        elif scroll_step == 1:
            scroll_start_y, scroll_end_y, drag_duration_s = (
                (920.0, 480.0, 0.55) if stuck_prev else (960.0, 560.0, 0.45)
            )
        elif scroll_step == 2:
            scroll_start_y, scroll_end_y, drag_duration_s = (
                (880.0, 460.0, 0.55) if stuck_prev else (960.0, 560.0, 0.45)
            )
        else:
            if initial_at_top:
                break
            scroll_start_y, scroll_end_y, drag_duration_s = 560.0, 960.0, 0.45

        scroll_verifier = getattr(
            right_col, "verify_scroll", None
        )
        scroll_proof = (
            scroll_verifier(
                frame.frame_bgr,
                start_y=scroll_start_y,
                end_y=scroll_end_y,
                frame_id=frame.frame_id or f"loot_s_{scroll_step}",
            )
            if callable(scroll_verifier)
            else None
        )
        dragger = getattr(ports.input_driver, "drag_with_context_proof", None)
        if scroll_proof is not None and callable(dragger):
            prev_frame_bgr = frame.frame_bgr
            dragger(
                scroll_proof,
                duration_s=drag_duration_s,
                max_bend_px=RIGHT_COL_SCROLL_MAX_BEND_PX,
                label=f"treasure_loot:scroll_right_col_{scroll_step + 1}",
            )
            if settle > 0.0:
                ports.clock.sleep_interruptible(settle)
        else:
            break

    _LOGGER.warning(
        "world.treasureLoot:loot 进场失败 (treasure_loot_entry_icon_not_found) "
        "initial_at_top=%s steps=%s",
        initial_at_top,
        step_diags,
    )
    return EntryVerificationResult.failed("treasure_loot_entry_icon_not_found")


def open_loot_list_with_retry(
    ctx: TaskExecutionContext,
    *,
    settle: float,
    preferred_btn_pt: tuple[float, float] | None = None,
) -> tuple[TreasureLootListObservation, CapturedFrame | None]:
    """点击底部「货轮列表」按钮并正向验真；优先点击动态定位按钮中心，动画略慢复采或首击被吞补点一次。"""
    first_pt = (
        preferred_btn_pt
        if preferred_btn_pt is not None
        else LOOT_OPEN_LIST_BTN_PT
    )
    safe_click(
        ctx,
        first_pt[0],
        first_pt[1],
        label="treasure_loot:open_list",
        settle_s=settle,
    )
    frame = capture_frame(ctx)
    list_obs = observe_treasure_loot_list(ctx, frame)
    if list_obs.is_list_panel:
        return list_obs, frame

    ports = getattr(ctx, "ports", None)
    if settle > 0.0 and ports is not None:
        ports.clock.sleep_interruptible(0.5)
        frame = capture_frame(ctx)
        list_obs = observe_treasure_loot_list(ctx, frame)
        if list_obs.is_list_panel:
            return list_obs, frame

    ov_after = observe_treasure_loot_overview(ctx, frame)
    retry_pt: tuple[float, float] | None = None
    if ov_after.is_overview_panel:
        dyn_pt = (
            ov_after.open_list_btn_pt
            if ov_after.open_list_btn_pt is not None
            else locate_open_list_button_pt(ctx, frame)
        )
        retry_pt = dyn_pt if dyn_pt is not None else LOOT_OPEN_LIST_BTN_PT
        safe_click(
            ctx,
            retry_pt[0],
            retry_pt[1],
            label="treasure_loot:open_list_retry",
            settle_s=settle,
        )
        frame = capture_frame(ctx)
        list_obs = observe_treasure_loot_list(ctx, frame)
        if list_obs.is_list_panel:
            return list_obs, frame
        if settle > 0.0 and ports is not None:
            ports.clock.sleep_interruptible(0.5)
            frame = capture_frame(ctx)
            list_obs = observe_treasure_loot_list(ctx, frame)
            if list_obs.is_list_panel:
                return list_obs, frame

    title_diag = [
        str(ln.text or "")
        for ln in ocr_roi(
            ctx, frame, LOOT_LIST_TITLE_ROI, roi_name="loot_list_title"
        )
    ]
    go_col_diag = [
        str(ln.text or "")
        for ln in ocr_roi(
            ctx, frame, LOOT_LIST_GO_COL_ROI, roi_name="loot_list_go_col"
        )
    ]
    open_btn_diag = [
        str(ln.text or "")
        for ln in ocr_roi(
            ctx,
            frame,
            LOOT_OPEN_LIST_BTN_ROI,
            roi_name="loot_overview_open_list_btn",
        )
    ]
    _LOGGER.warning(
        "world.treasureLoot:loot 点击「货轮列表」后未验真列表弹窗 "
        "still_overview=%s retry_pt=%s title_ocr=%s go_col_ocr=%s open_btn_ocr=%s",
        ov_after.is_overview_panel,
        retry_pt,
        title_diag,
        go_col_diag,
        open_btn_diag,
    )
    return list_obs, frame


async def withdraw_treasure_loot(ctx: TaskExecutionContext) -> None:
    """自内向外幂等关闭列表/总览/目标详情弹窗与世界大地图，安全退回干净基地 HUD。"""
    wait_s = post_click_settle_s(ctx)
    settle = max(0.7, wait_s) if wait_s > 0.0 else wait_s
    for step in range(5):
        frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, frame):
            return
        if observe_treasure_loot_list(ctx, frame).is_list_panel:
            ports = getattr(ctx, "ports", None)
            right_col = (
                getattr(ports.vision, "right_col", None)
                if ports is not None
                else None
            )
            close_verifier = (
                getattr(right_col, "verify_treasure_loot_list_close", None)
                if right_col is not None
                else None
            )
            clicker = (
                getattr(ports.input_driver, "click_with_context_proof", None)
                if ports is not None
                else None
            )
            close_proof = (
                close_verifier(
                    frame.frame_bgr,
                    frame_id=frame.frame_id or f"loot_list_close_{step}",
                )
                if callable(close_verifier)
                else None
            )
            if (
                close_proof is None
                and callable(close_verifier)
                and settle > 0.0
                and ports is not None
            ):
                ports.clock.sleep_interruptible(0.8)
                retry_frame = capture_frame(ctx)
                close_proof = close_verifier(
                    retry_frame.frame_bgr,
                    frame_id=retry_frame.frame_id
                    or f"loot_list_close_retry_{step}",
                )
            if close_proof is not None and callable(clicker):
                clicker(
                    close_proof,
                    label=f"treasure_loot:withdraw_close_list_{step + 1}",
                )
                if settle > 0.0 and ports is not None:
                    ports.clock.sleep_interruptible(settle)
            else:
                safe_click(
                    ctx,
                    LOOT_MODAL_SAFE_DISMISS_PT[0],
                    LOOT_MODAL_SAFE_DISMISS_PT[1],
                    label=f"treasure_loot:withdraw_dismiss_list_{step + 1}",
                    settle_s=settle,
                )
        elif observe_treasure_loot_overview(ctx, frame).is_overview_panel:
            safe_click(
                ctx,
                LOOT_OVERVIEW_CLOSE_PT[0],
                LOOT_OVERVIEW_CLOSE_PT[1],
                label=f"treasure_loot:withdraw_close_overview_{step + 1}",
                settle_s=settle,
            )
        elif observe_treasure_loot_target(ctx, frame).is_target_popup:
            safe_click(
                ctx,
                LOOT_MODAL_SAFE_DISMISS_PT[0],
                LOOT_MODAL_SAFE_DISMISS_PT[1],
                label=f"treasure_loot:withdraw_dismiss_target_{step + 1}",
                settle_s=settle,
            )
        elif has_red_back_button(ctx, frame):
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"treasure_loot:withdraw_red_back_{step + 1}",
                settle_s=settle,
            )
        elif is_world_map_frame(ctx, frame):
            safe_click(
                ctx,
                WORLD_RETURN_TO_BASE_PT[0],
                WORLD_RETURN_TO_BASE_PT[1],
                label=f"treasure_loot:withdraw_return_base_{step + 1}",
                settle_s=max(1.0, settle) if settle > 0.0 else settle,
            )
        else:
            pt = (
                LOOT_OVERVIEW_CLOSE_PT
                if step % 2 == 1
                else LOOT_MODAL_SAFE_DISMISS_PT
            )
            safe_click(
                ctx,
                pt[0],
                pt[1],
                label=f"treasure_loot:withdraw_dismiss_{step + 1}",
                settle_s=settle,
            )


__all__ = [
    "enter_treasure_loot_overview",
    "is_world_map_frame",
    "open_loot_list_with_retry",
    "withdraw_treasure_loot",
]
