"""跨玩法域共享的底栏安全坐标、红返回键检测与规范撤退导航原语（ADR-0039）。"""

from __future__ import annotations

from collections.abc import Callable

from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    AnyExecutionContext,
    capture_frame,
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

# 主界面底栏与通用导航安全坐标（894×1674 基准，零重叠付费硬黑名单）
STAGE_BOTTOM_TAB_PT: tuple[float, float] = (85.0, 1610.0)
HERO_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)
COLLECTION_BOTTOM_TAB_PT: tuple[float, float] = (355.0, 1635.0)


def _probe_hud_flags(ctx: AnyExecutionContext, frame: CapturedFrame) -> tuple[bool, bool]:
    """单次调用 `check_clean_hud` 返回 `(is_clean_hud, has_red_back_button)`，避免同帧重复匹配。"""
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return False, False
    try:
        hud = ports.vision.check_clean_hud(frame.frame_bgr)
        return bool(getattr(hud, "is_clean_hud", False)), bool(
            getattr(hud, "has_red_back_button", False)
        )
    except RuntimeError:
        return False, False


def has_red_back_button(ctx: AnyExecutionContext, frame: CapturedFrame) -> bool:
    """无点击检测当前帧左下角是否存在红色返回箭头按钮。"""
    _, has_back = _probe_hud_flags(ctx, frame)
    return has_back


def withdraw_via_red_back_to_clean_hud(
    ctx: AnyExecutionContext,
    *,
    label_prefix: str = "",
    max_steps: int = 4,
    back_pt: tuple[float, float] = RED_BACK_PT,
    require_red_back: bool = False,
    safe_radius_px: float | None = 4.0,
    settle_s: float | None = None,
    before_click_hook: Callable[[CapturedFrame, int], bool] | None = None,
    on_non_clean_frame: Callable[[CapturedFrame, int], bool] | None = None,
    label_fn: Callable[[int], str] | None = None,
    verify_final_frame: bool = True,
) -> tuple[bool, CapturedFrame | None]:
    """经红返回键幂等执行规范撤退直至回到干净主界面。

    参数说明：
    - `require_red_back=True` 时，仅当画面明确检测到红返回按钮才点击，避免在干净主界面或未知浮层误点；
    - `before_click_hook(frame, step_idx)` 返回 `True` 时立刻停止撤退循环（如检出激励广告顶栏，交由 `HudGate` 收敛）；
    - `on_non_clean_frame(frame, step_idx)` 返回 `True` 时表示本步已由调用方消解内层弹窗/浮层，跳过点击红返回并进入下一轮复检；
    - `label_fn(step_idx)` 可覆盖默认点击标签 `f"{label_prefix}_back_{step_idx}"`；
    - `verify_final_frame=False` 时循环满步后不再追加末尾二次抓帧检查。
    返回 `(reached_clean_hud, last_captured_frame)`。
    """
    if getattr(ctx, "ports", None) is None:
        return False, None
    wait_s = post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    steps = max(1, int(max_steps))
    last_frame: CapturedFrame | None = None

    for step_idx in range(steps):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        last_frame = frame
        clean_hud, has_back = _probe_hud_flags(ctx, frame)
        if clean_hud:
            return True, frame
        if before_click_hook is not None and before_click_hook(frame, step_idx):
            return False, frame
        if on_non_clean_frame is not None and on_non_clean_frame(frame, step_idx):
            continue
        if require_red_back and not has_back:
            return False, frame
        click_label = (
            label_fn(step_idx) if label_fn is not None else f"{label_prefix}_back_{step_idx}"
        )
        safe_click(
            ctx,
            back_pt[0],
            back_pt[1],
            label=click_label,
            safe_radius_px=safe_radius_px,
            settle_s=wait_s,
        )

    if not verify_final_frame:
        return False, last_frame
    raise_if_interrupted(ctx)
    final_frame = capture_frame(ctx)
    return is_clean_hud_frame(ctx, final_frame), final_frame


def dismiss_and_withdraw_to_clean_hud(
    ctx: AnyExecutionContext,
    *,
    label_prefix: str = "",
    dismiss_pt: tuple[float, float] = SAFE_MODAL_DISMISS_PT,
    back_pt: tuple[float, float] = RED_BACK_PT,
    max_steps: int = 6,
    safe_radius_px: float | None = 4.0,
    settle_s: float | None = None,
    stop_if: Callable[[CapturedFrame, int], bool] | None = None,
    back_label_suffix: str = "back",
    dismiss_label_suffix: str = "dismiss",
    step_index_base: int = 0,
    verify_final_frame: bool = True,
    initial_frame: CapturedFrame | None = None,
    has_red_back_fn: Callable[[CapturedFrame], bool] | None = None,
    back_label_fn: Callable[[int], str] | None = None,
    dismiss_label_fn: Callable[[int], str] | None = None,
) -> tuple[bool, CapturedFrame | None]:
    """混合浮层消解与红返回键规范撤退闭环：有红返回点红返回，无红返回点安全空白消解。"""
    if getattr(ctx, "ports", None) is None:
        return False, None
    wait_s = post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    steps = max(1, int(max_steps))
    last_frame: CapturedFrame | None = initial_frame

    for step_idx in range(steps):
        raise_if_interrupted(ctx)
        if step_idx == 0 and initial_frame is not None:
            frame = initial_frame
        else:
            frame = capture_frame(ctx)
        last_frame = frame
        clean_hud, has_back = _probe_hud_flags(ctx, frame)
        if clean_hud:
            return True, frame
        if stop_if is not None and stop_if(frame, step_idx):
            return False, frame
        if not has_back and has_red_back_fn is not None:
            has_back = bool(has_red_back_fn(frame))
        label_idx = step_idx + int(step_index_base)
        if has_back:
            b_label = (
                back_label_fn(label_idx)
                if back_label_fn is not None
                else f"{label_prefix}_{back_label_suffix}_{label_idx}"
            )
            safe_click(
                ctx,
                back_pt[0],
                back_pt[1],
                label=b_label,
                safe_radius_px=safe_radius_px,
                settle_s=wait_s,
            )
        else:
            d_label = (
                dismiss_label_fn(label_idx)
                if dismiss_label_fn is not None
                else f"{label_prefix}_{dismiss_label_suffix}_{label_idx}"
            )
            safe_click(
                ctx,
                dismiss_pt[0],
                dismiss_pt[1],
                label=d_label,
                safe_radius_px=safe_radius_px,
                settle_s=wait_s,
            )

    if not verify_final_frame:
        return False, last_frame
    raise_if_interrupted(ctx)
    final_frame = capture_frame(ctx)
    return is_clean_hud_frame(ctx, final_frame), final_frame


__all__ = [
    "COLLECTION_BOTTOM_TAB_PT",
    "HERO_BOTTOM_TAB_PT",
    "RED_BACK_PT",
    "STAGE_BOTTOM_TAB_PT",
    "dismiss_and_withdraw_to_clean_hud",
    "has_red_back_button",
    "withdraw_via_red_back_to_clean_hud",
]
