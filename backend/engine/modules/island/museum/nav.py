"""博物馆探宝视角复位、建筑定位与弹窗/返回导航辅助。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._supply_helpers import invalidate_stage1_camera_reset
from backend.engine.modules.island.cargo.vision import (
    TRADE_CLOSE_X_PT,
    TRADE_PORT_SHORTCUT_PT,
)
from backend.engine.modules.island.museum.vision import (
    MUSEUM_BUILDING_DEFAULT_PT,
    MUSEUM_BUILDING_SEARCH_ROI,
    MUSEUM_MODAL_SAFE_DISMISS_PT,
    MUSEUM_OPEN_SIGN_OFFSET,
    MUSEUM_PAN_DRAG_COUNT,
    MUSEUM_PAN_END_PT,
    MUSEUM_PAN_START_PT,
    find_ocr_button_center,
)
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
    safe_drag,
)
from backend.vision.ports import CapturedFrame


def reset_cargo_camera_for_museum(
    ctx: TaskExecutionContext, *, settle_s: float
) -> CapturedFrame:
    """点击左侧贸易港口快捷入口将镜头确定性复位至码头并关闭面板（零拖拽，博物馆稳落左上角安全区）。"""
    is_live_settle = settle_s > 0.0
    try:
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="museum:cargo_camera_reset",
            safe_radius_px=4.0,
            settle_s=max(0.8, settle_s) if is_live_settle else 0.0,
        )
        ports = getattr(ctx, "ports", None)
        if (
            is_live_settle
            and ports is not None
            and not hasattr(ports.window, "_frames")
        ):
            closed_once = False
            retried_focus_click = False
            for step_idx in range(6):
                raise_if_interrupted(ctx)
                check_frame = capture_frame(ctx)
                try:
                    hud = ports.vision.check_clean_hud(check_frame.frame_bgr)
                except RuntimeError:
                    hud = None
                if hud is not None and hud.is_clean_hud:
                    if not closed_once and not retried_focus_click:
                        retried_focus_click = True
                        safe_click(
                            ctx,
                            TRADE_PORT_SHORTCUT_PT[0],
                            TRADE_PORT_SHORTCUT_PT[1],
                            label="museum:cargo_camera_reset_retry",
                            safe_radius_px=4.0,
                            settle_s=max(0.8, settle_s),
                        )
                        continue
                    return check_frame
                closed_trade = click_verified_modal_control(
                    ctx,  # type: ignore[arg-type]
                    check_frame,
                    anchor_name="trade_close_x",
                    expected_pt=TRADE_CLOSE_X_PT,
                    panel_verified=True,
                    label=(
                        f"museum:cargo_camera_close_{step_idx}"
                        if step_idx > 0
                        else "museum:cargo_camera_close"
                    ),
                    safe_radius_px=4.0,
                    settle_s=max(0.55, settle_s),
                )
                if closed_trade:
                    closed_once = True
                    continue
                if hud is not None and hud.has_red_back_button:
                    safe_click(
                        ctx,
                        RED_BACK_PT[0],
                        RED_BACK_PT[1],
                        label=f"museum:cargo_camera_back_{step_idx}",
                        safe_radius_px=6.0,
                        settle_s=max(0.5, settle_s),
                    )
                    closed_once = True
                else:
                    safe_click(
                        ctx,
                        MUSEUM_MODAL_SAFE_DISMISS_PT[0],
                        MUSEUM_MODAL_SAFE_DISMISS_PT[1],
                        label=f"museum:cargo_camera_dismiss_{step_idx}",
                        safe_radius_px=6.0,
                        settle_s=max(0.5, settle_s),
                    )
                    closed_once = True
        else:
            check_frame = capture_frame(ctx)
            closed_trade = click_verified_modal_control(
                ctx,  # type: ignore[arg-type]
                check_frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label="museum:cargo_camera_close",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
            if not closed_trade:
                safe_click(
                    ctx,
                    MUSEUM_MODAL_SAFE_DISMISS_PT[0],
                    MUSEUM_MODAL_SAFE_DISMISS_PT[1],
                    label="museum:cargo_camera_close",
                    safe_radius_px=6.0,
                    settle_s=0.0,
                )
    finally:
        invalidate_stage1_camera_reset(ctx)
    return capture_frame(ctx)


def pan_to_museum_building(
    ctx: TaskExecutionContext, *, settle_s: float
) -> CapturedFrame:
    """从装备厂中心视口向南偏东平移两次，将博物馆建筑置于屏幕中央安全区。"""
    try:
        for idx in range(MUSEUM_PAN_DRAG_COUNT):
            raise_if_interrupted(ctx)
            safe_drag(
                ctx,
                MUSEUM_PAN_START_PT[0],
                MUSEUM_PAN_START_PT[1],
                MUSEUM_PAN_END_PT[0],
                MUSEUM_PAN_END_PT[1],
                label=f"museum:pan_to_building_{idx + 1}",
                duration_s=0.45 if settle_s > 0.0 else 0.0,
                steps=10 if settle_s > 0.0 else 1,
                settle_s=max(0.35, settle_s) if settle_s > 0.0 else 0.0,
            )
    finally:
        invalidate_stage1_camera_reset(ctx)
    return capture_frame(ctx)


def locate_museum_building_click_point(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[float, float]:
    """在当前基地视口中定位博物馆建筑可点击中心点（支持 MUSEUM 招牌与相邻黄船 OPEN 招牌相对锚定，严格避开黑名单）。"""
    lines = ocr_roi(
        ctx, frame, MUSEUM_BUILDING_SEARCH_ROI, roi_name="museum_building_sign"
    )
    pt = find_ocr_button_center(
        lines, MUSEUM_BUILDING_SEARCH_ROI, ("MUSEUM", "USEUM", "EUM", "博物馆")
    )
    if pt is not None:
        cx = min(max(pt[0], 180.0), 645.0)
        cy = min(max(pt[1], 420.0), 880.0)
        return (cx, cy)
    open_pt = find_ocr_button_center(lines, MUSEUM_BUILDING_SEARCH_ROI, ("OPEN",))
    if open_pt is not None:
        cx = min(max(open_pt[0] + MUSEUM_OPEN_SIGN_OFFSET[0], 420.0), 645.0)
        cy = min(max(open_pt[1] + MUSEUM_OPEN_SIGN_OFFSET[1], 600.0), 860.0)
        return (cx, cy)
    return MUSEUM_BUILDING_DEFAULT_PT


def dismiss_museum_modal_if_open(
    ctx: TaskExecutionContext, *, label: str, settle_s: float
) -> CapturedFrame:
    """安全点击弹窗底部暗区关闭地图详情或恭喜获得层（绝不触碰付费黑名单）。"""
    safe_click(
        ctx,
        MUSEUM_MODAL_SAFE_DISMISS_PT[0],
        MUSEUM_MODAL_SAFE_DISMISS_PT[1],
        label=label,
        safe_radius_px=6.0,
        settle_s=settle_s,
    )
    return capture_frame(ctx)


def click_museum_red_back(
    ctx: TaskExecutionContext, *, label: str, settle_s: float
) -> CapturedFrame:
    """点击博物馆/探险寻宝左下角红色返回按钮。"""
    safe_click(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label=label,
        safe_radius_px=6.0,
        settle_s=settle_s,
    )
    return capture_frame(ctx)


__all__ = [
    "click_museum_red_back",
    "dismiss_museum_modal_if_open",
    "locate_museum_building_click_point",
    "pan_to_museum_building",
    "reset_cargo_camera_for_museum",
]
