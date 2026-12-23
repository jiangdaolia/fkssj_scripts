"""世界玩法共享底座的 `TaskExecutionContext` 原生 I/O 辅助（Issue #104）。

只经 `ctx.ports` 公共端口与 `ctx.safety.check_interrupt()` 访问平台能力，不依赖已退役 `CycleContext` 裸字段：
- 所有点击前后与等待切片（50ms）均检查外层硬中断，命中即抛 `OperationInterruptedError` 原地零额外点击穿透；
- OCR 结果统一换算为 894×1674 基准绝对坐标。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.vision.ports import CapturedFrame, OperationInterruptedError, PlatformPorts

HARD_INTERRUPT_SLICE_S: float = 0.05
# 世界玩法交互默认相对全局 post_click_settle_s 提速 2x（0.20s -> 0.10s；离线 0.0s 保持零延迟）
WORLD_POST_CLICK_SETTLE_SCALE: float = 0.5


@dataclass(frozen=True)
class WorldOcrLine:
    """基准绝对坐标 OCR 行。"""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def compact(self) -> str:
        return "".join(str(self.text).split())


def require_ports(ctx: TaskExecutionContext) -> PlatformPorts:
    if ctx.ports is None:
        raise RuntimeError("TaskExecutionContext 未注入 PlatformPorts，无法执行世界玩法视觉操作")
    return ctx.ports


def raise_if_interrupted(ctx: TaskExecutionContext) -> None:
    if ctx.safety is None:
        return
    reason = ctx.safety.check_interrupt()
    if reason is not None:
        raise OperationInterruptedError(reason, signal_kind=reason)


def sleep_hard_interruptible(ctx: TaskExecutionContext, seconds: float) -> None:
    """按 50ms 切片等待，期间任一外层硬中断立即穿透。"""
    raise_if_interrupted(ctx)
    if seconds <= 0.0:
        return
    interrupt = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    require_ports(ctx).clock.sleep_interruptible(
        float(seconds), interrupt_check=interrupt, slice_s=HARD_INTERRUPT_SLICE_S
    )


def settle_s(ctx: TaskExecutionContext) -> float:
    return max(0.0, float(ctx.tuning.post_click_settle_s) * WORLD_POST_CLICK_SETTLE_SCALE)


def capture(ctx: TaskExecutionContext) -> CapturedFrame:
    raise_if_interrupted(ctx)
    return require_ports(ctx).window.capture_frame()


def click(
    ctx: TaskExecutionContext,
    pt: tuple[float, float],
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle: float | None = None,
) -> None:
    """经输入驱动（10 类付费硬黑名单 + Layer A 在场付费区动态阻断）点击后等待稳定。"""
    raise_if_interrupted(ctx)
    require_ports(ctx).input_driver.click(float(pt[0]), float(pt[1]), safe_radius_px=safe_radius_px, label=label)
    sleep_hard_interruptible(ctx, settle_s(ctx) if settle is None else float(settle))


def ocr_lines(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
) -> list[WorldOcrLine]:
    """对 ROI 做 OCR 并换算绝对坐标；OCR 后端不可用时返回空列表（由调用方按未知处理）。"""
    try:
        lines = require_ports(ctx).vision.ocr_roi(frame.frame_bgr, roi, frame_id=frame.frame_id, roi_name=roi_name)
    except RuntimeError:
        return []
    rx1, ry1 = int(roi[0]), int(roi[1])
    out: list[WorldOcrLine] = []
    for line in lines:
        x1, y1, x2, y2 = (int(v) for v in line.bbox)
        if x2 <= x1 or y2 <= y1:
            bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        else:
            bbox = (rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2)
        out.append(WorldOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox))
    return out


def ocr_lines_upscaled(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
    scale: float = 2.0,
) -> list[WorldOcrLine]:
    """对小字 ROI 放大后执行 OCR（如舰队行黄字小数点战力），再换算回基准绝对坐标。"""
    vision = require_ports(ctx).vision
    backend = getattr(vision, "ocr_backend", None)
    if backend is None:
        return ocr_lines(ctx, frame, roi, roi_name=roi_name)
    roi_img = crop(frame.frame_bgr, roi)
    if roi_img.size == 0:
        return []
    factor = max(1.0, float(scale))
    target_img = (
        cv2.resize(roi_img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        if factor > 1.0
        else roi_img
    )
    try:
        lines = backend.recognize(
            target_img,
            frame_id=frame.frame_id,
            roi_name=roi_name,
            roi_bbox=roi,
        )
    except RuntimeError:
        return []
    rx1, ry1 = int(roi[0]), int(roi[1])
    out: list[WorldOcrLine] = []
    for line in lines:
        x1, y1, x2, y2 = (int(round(float(v) / factor)) for v in line.bbox)
        if x2 <= x1 or y2 <= y1:
            bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        else:
            bbox = (rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2)
        out.append(WorldOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox))
    return out


def is_clean_hud(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    try:
        return bool(require_ports(ctx).vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def anchor_matched(ctx: TaskExecutionContext, frame: CapturedFrame, anchor_name: str) -> bool:
    match_fn = getattr(require_ports(ctx).vision, "match_ui_anchor", None)
    if not callable(match_fn):
        return False
    try:
        result = match_fn(frame.frame_bgr, anchor_name)
    except (RuntimeError, KeyError):
        return False
    return bool(result is not None and getattr(result, "matched", False))


def crop(frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = (int(v) for v in roi)
    h, w = frame_bgr.shape[:2]
    return frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]


__all__ = [
    "HARD_INTERRUPT_SLICE_S",
    "WorldOcrLine",
    "anchor_matched",
    "capture",
    "click",
    "crop",
    "is_clean_hud",
    "ocr_lines",
    "ocr_lines_upscaled",
    "raise_if_interrupted",
    "require_ports",
    "settle_s",
    "sleep_hard_interruptible",
]
