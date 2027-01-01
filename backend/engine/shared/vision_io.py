"""跨玩法域唯一公开的视觉捕获、中断感知等待、付费安全点击拖拽、OCR 与锚点匹配原语。

收口原 `island/_vision_helpers.py` 与 `world/_io.py` 的全部共享视觉 I/O 能力：
- 严格通过 `ctx.ports` 与 `ctx.safety` 访问平台能力，零 PyObjC 与业务模块依赖；
- 所有点击/拖拽前后与 50ms 切片睡眠均检查外层硬中断，命中即原样穿透 `OperationInterruptedError`；
- 同时支持 ROI 局部坐标 OCR（带同帧只读缓存与倍率放大）及 894×1674 基准绝对坐标 OCR 行。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES, crop_ref
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)
from backend.vision.templates import DEFAULT_OVERRIDE_DIR

# 公共安全导航与弹窗关闭坐标（894×1674 基准坐标系，零重叠付费硬黑名单）
RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
SAFE_MODAL_DISMISS_PT: tuple[float, float] = (447.0, 1480.0)
SHORTAGE_MODAL_CLOSE_X_PT: tuple[float, float] = (782.0, 425.0)

HARD_INTERRUPT_SLICE_S: float = 0.05
# 世界探索域交互默认相对全局 post_click_settle_s 提速 2x（0.20s -> 0.10s；离线 0.0s 保持零延迟）
WORLD_POST_CLICK_SETTLE_SCALE: float = 0.5

_SOFT_PREEMPT_SIGNAL = "__soft_preempt__"
_FRAME_OCR_CACHE_MAX_FRAMES = 4

AnyExecutionContext = TaskExecutionContext | CycleContext


@dataclass(frozen=True)
class AbsoluteOcrLine:
    """894×1674 基准绝对坐标 OCR 行（兼容世界域 `WorldOcrLine`）。"""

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


WorldOcrLine = AbsoluteOcrLine


def require_ports(ctx: AnyExecutionContext) -> PlatformPorts:
    """校验并返回注入的 `PlatformPorts`，缺失时立即抛出 `RuntimeError`。"""
    if ctx.ports is None:
        raise RuntimeError("上下文未注入 PlatformPorts，无法执行实机/离线视觉操作")
    return ctx.ports


def raise_if_interrupted(ctx: AnyExecutionContext) -> None:
    """检查外层硬中断标志，命中即原样抛出 `OperationInterruptedError`。"""
    if ctx.safety is None:
        return
    reason = ctx.safety.check_interrupt()
    if reason is not None:
        raise OperationInterruptedError(reason, signal_kind=reason)


def sleep_interruptible(
    ctx: AnyExecutionContext,
    duration_s: float,
    *,
    slice_s: float = HARD_INTERRUPT_SLICE_S,
) -> None:
    """按切片执行硬中断感知等待，期间任一外层硬中断立即穿透。"""
    if duration_s <= 0.0:
        raise_if_interrupted(ctx)
        return
    ports = require_ports(ctx)
    interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    ports.clock.sleep_interruptible(
        float(duration_s),
        interrupt_check=interrupt_fn,
        slice_s=float(slice_s),
    )


def sleep_preemptible(
    ctx: AnyExecutionContext,
    duration_s: float,
    *,
    slice_s: float = HARD_INTERRUPT_SLICE_S,
) -> bool:
    """切片双通道感知睡眠：外层硬中断穿透 `OperationInterruptedError`，内层软抢占安全返回 `True`。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return True
    if duration_s <= 0.0:
        return False
    ports = require_ports(ctx)

    def _dual_check() -> str | None:
        if ctx.safety is not None:
            hard = ctx.safety.check_interrupt()
            if hard is not None:
                return hard
        if ctx.should_preempt():
            return _SOFT_PREEMPT_SIGNAL
        return None

    try:
        ports.clock.sleep_interruptible(
            float(duration_s),
            interrupt_check=_dual_check,
            slice_s=float(slice_s),
        )
    except OperationInterruptedError as exc:
        if exc.signal_kind == _SOFT_PREEMPT_SIGNAL:
            return True
        raise
    return False


def post_click_settle_s(
    ctx: AnyExecutionContext,
    *,
    scale: float = 1.0,
) -> float:
    """统一读取点击后稳定等待时长（兼容 `TaskExecutionContext` 与 `CycleContext`，支持缩放系数）。"""
    tuning = getattr(ctx, "tuning", None)
    base = (
        float(tuning.post_click_settle_s)
        if tuning is not None
        else float(getattr(ctx, "post_click_settle_s", 0.0))
    )
    return max(0.0, base * float(scale))


def safe_click(
    ctx: AnyExecutionContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
    settle_scale: float = 1.0,
) -> None:
    """中断检查 → 付费护栏安全点击 → 硬中断感知稳定等待。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    ports.input_driver.click(float(x), float(y), safe_radius_px=safe_radius_px, label=label)
    wait_s = (
        post_click_settle_s(ctx, scale=settle_scale) if settle_s is None else float(settle_s)
    )
    sleep_interruptible(ctx, wait_s)


def safe_click_pt(
    ctx: AnyExecutionContext,
    pt: tuple[float, float],
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
    settle_scale: float = 1.0,
) -> None:
    """坐标元组形态的安全点击便捷封装。"""
    safe_click(
        ctx,
        float(pt[0]),
        float(pt[1]),
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=settle_s,
        settle_scale=settle_scale,
    )


def safe_drag(
    ctx: AnyExecutionContext,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str,
    settle_s: float | None = None,
    duration_s: float | None = None,
    steps: int | None = None,
) -> None:
    """中断检查 → 安全拖拽 → 硬中断感知稳定等待。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    drag_kwargs: dict[str, Any] = {"label": label}
    if duration_s is not None:
        drag_kwargs["duration_s"] = max(0.0, float(duration_s))
    if steps is not None:
        drag_kwargs["steps"] = max(1, int(steps))
    ports.input_driver.drag(float(x1), float(y1), float(x2), float(y2), **drag_kwargs)
    wait_s = post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)


def click_verified_modal_control(
    ctx: AnyExecutionContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    """基于当前实时帧签发不可伪造的 `VerifiedAnchorProof` 后再点击覆盖右侧商城列的合法模态/面板控件。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    issuer = getattr(ports.vision, "issue_modal_control_proof", None)
    if not callable(issuer):
        return False
    proof = issuer(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
    )
    if proof is None:
        return False
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.click_verified_anchor(
            proof,
            safe_radius_px=safe_radius_px,
            label=label,
        )
    else:
        record_verified = getattr(driver, "record_verified_click", None)
        if callable(record_verified):
            record_verified(proof.x, proof.y, proof=proof, label=label)
        else:
            driver.click(
                proof.x,
                proof.y,
                safe_radius_px=safe_radius_px,
                label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
            )
    wait_s = post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)
    return True


def capture_frame(ctx: AnyExecutionContext) -> CapturedFrame:
    """中断检查后采集当前游戏窗口帧。"""
    raise_if_interrupted(ctx)
    return require_ports(ctx).window.capture_frame()


def crop_roi(frame_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    """按安全边界夹逼裁剪像素矩阵 ROI `(x1, y1, x2, y2)`。"""
    x1, y1, x2, y2 = (int(v) for v in roi)
    h, w = frame_bgr.shape[:2]
    return frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]


def _get_frame_ocr_cache(
    vision: Any,
    frame: CapturedFrame,
) -> dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] | None:
    """按 `vision` 实例维护最近 4 帧的只读 ROI OCR 缓存（保留帧强引用杜绝 id 复用碰撞）。"""
    ocr_backend = getattr(vision, "ocr_backend", None)
    if ocr_backend is not None and getattr(ocr_backend, "_resolver", None) is not None:
        return None
    pipeline_getter = getattr(vision, "get_frame_ocr_cache", None)
    if callable(pipeline_getter):
        return pipeline_getter(
            frame.frame_bgr,
            frame_id=frame.frame_id,
            max_frames=_FRAME_OCR_CACHE_MAX_FRAMES,
        )
    store = getattr(vision, "_recent_frame_ocr_cache", None)
    if store is None:
        store = []
        try:
            setattr(vision, "_recent_frame_ocr_cache", store)
        except Exception:
            return None
    for cached_frame, roi_map in store:
        if cached_frame is frame:
            return roi_map
    roi_map: dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] = {}
    store.append((frame, roi_map))
    if len(store) > _FRAME_OCR_CACHE_MAX_FRAMES:
        del store[0]
    return roi_map


def ocr_roi(
    ctx: AnyExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
    scale: float = 1.0,
) -> list[OcrLine]:
    """对指定 ROI 执行 OCR 并复用同帧缓存；`scale > 1.0` 时按双三次插值放大补读并按倍率隔离缓存键。"""
    ports = require_ports(ctx)
    vision = getattr(ports, "vision", None)
    eff_scale = max(1.0, float(scale))
    roi_map = _get_frame_ocr_cache(vision, frame)
    cache_key = (roi, roi_name) if eff_scale <= 1.0 else (roi, f"{roi_name}@x{eff_scale:.2f}")
    if roi_map is not None and cache_key in roi_map:
        return list(roi_map[cache_key])
    try:
        if eff_scale <= 1.0:
            lines = ports.vision.ocr_roi(
                frame.frame_bgr,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            )
        else:
            ocr_backend = getattr(vision, "ocr_backend", None) if vision is not None else None
            if ocr_backend is None or not hasattr(ocr_backend, "recognize"):
                return []
            crop = crop_ref(frame.frame_bgr, *roi)
            if crop.size == 0:
                return []
            upscaled = cv2.resize(
                crop,
                None,
                fx=eff_scale,
                fy=eff_scale,
                interpolation=cv2.INTER_CUBIC,
            )
            lines = ocr_backend.recognize(
                upscaled,
                frame_id=frame.frame_id,
                roi_name=roi_name,
                roi_bbox=roi,
            )
    except RuntimeError:
        return []
    result = list(lines)
    if roi_map is not None:
        roi_map[cache_key] = tuple(result)
    return result


def ocr_lines_abs(
    ctx: AnyExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
) -> list[AbsoluteOcrLine]:
    """对 ROI 执行 OCR 并将结果换算为 894×1674 基准绝对坐标。"""
    try:
        lines = require_ports(ctx).vision.ocr_roi(
            frame.frame_bgr, roi, frame_id=frame.frame_id, roi_name=roi_name
        )
    except RuntimeError:
        return []
    rx1, ry1 = int(roi[0]), int(roi[1])
    out: list[AbsoluteOcrLine] = []
    for line in lines:
        x1, y1, x2, y2 = (int(v) for v in line.bbox)
        if x2 <= x1 or y2 <= y1:
            bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        else:
            bbox = (rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2)
        out.append(AbsoluteOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox))
    return out


def ocr_lines_upscaled(
    ctx: AnyExecutionContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
    scale: float = 2.0,
) -> list[AbsoluteOcrLine]:
    """对小字 ROI 放大后执行 OCR，并将边框按比例换算回基准绝对坐标。"""
    vision = require_ports(ctx).vision
    backend = getattr(vision, "ocr_backend", None)
    if backend is None:
        return ocr_lines_abs(ctx, frame, roi, roi_name=roi_name)
    roi_img = crop_roi(frame.frame_bgr, roi)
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
    out: list[AbsoluteOcrLine] = []
    for line in lines:
        x1, y1, x2, y2 = (int(round(float(v) / factor)) for v in line.bbox)
        if x2 <= x1 or y2 <= y1:
            bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
        else:
            bbox = (rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2)
        out.append(AbsoluteOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox))
    return out


def frame_mad(a: np.ndarray, b: np.ndarray) -> float:
    """计算两帧/ROI 的平均绝对像素差（尺寸不一致或空数组返回 255.0）。"""
    if a.shape != b.shape or a.size == 0:
        return 255.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def is_clean_hud_frame(ctx: AnyExecutionContext, frame: CapturedFrame) -> bool:
    """无点击检测指定帧是否命中干净 HUD 四锚点。"""
    ports = require_ports(ctx)
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def match_ui_anchor(
    ctx: AnyExecutionContext,
    frame: CapturedFrame,
    anchor_name: str,
) -> bool:
    """无点击检测指定帧中是否命中目标 UI 锚点模板。"""
    ports = require_ports(ctx)
    match_fn = getattr(ports.vision, "match_ui_anchor", None)
    if not callable(match_fn):
        return False
    try:
        res = match_fn(frame.frame_bgr, anchor_name)
    except (RuntimeError, KeyError):
        return False
    return bool(res is not None and getattr(res, "matched", False))


def is_point_clear_of_forbidden_zones(
    x: float,
    y: float,
    *,
    margin_px: float = 8.0,
) -> bool:
    """校验给定点及其 ±margin_px 包络是否 100% 避开全部付费硬黑名单区域。"""
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        if not (
            x + margin_px < zone.x1
            or x - margin_px > zone.x2
            or y + margin_px < zone.y1
            or y - margin_px > zone.y2
        ):
            return False
    return True


def should_persist_learned_item_template(
    ctx: AnyExecutionContext,
    store: Any,
) -> bool:
    """决定自学习物品模板是否落盘：干跑禁止落盘；隔离覆盖目录允许落盘；默认目录在离线夹具下禁止落盘。"""
    if getattr(ctx, "dry_run", False):
        return False
    override_dir = getattr(store, "override_dir", None)
    if override_dir is not None:
        try:
            if override_dir.resolve() != DEFAULT_OVERRIDE_DIR.resolve():
                return True
        except Exception:
            pass
    ports = getattr(ctx, "ports", None)
    is_offline_fixture = bool(
        ports is not None
        and (
            hasattr(ports.window, "_frames")
            or bool(getattr(getattr(ports, "clock", None), "is_virtual", False))
        )
    )
    return not is_offline_fixture


def sync_daily_ledger_to_ctx(
    ctx: AnyExecutionContext,
    updated: Mapping[str, Any],
) -> None:
    """同步最新当日台账字典至当前执行上下文（若包装自 CycleContext 则同步更新镜像）。"""
    snapshot = dict(updated)
    ctx.daily_ledger = snapshot
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None and legacy is not ctx:
        legacy.daily_ledger = dict(snapshot)


def sync_runtime_state_to_ctx(
    ctx: AnyExecutionContext,
    updated: Mapping[str, Any],
) -> None:
    """同步最新跨轮运行态字典至当前执行上下文（若包装自 CycleContext 则同步更新镜像）。"""
    snapshot = dict(updated)
    ctx.runtime_state = snapshot
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None and legacy is not ctx:
        legacy.runtime_state = dict(snapshot)


def pause_instant_craft(ctx: AnyExecutionContext) -> None:
    """在原地秒产连点间隔中插入拟人化节律停顿并响应硬中断。"""
    ports = require_ports(ctx)
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.pause_instant_craft()
    else:
        raise_if_interrupted(ctx)


__all__ = [
    "AbsoluteOcrLine",
    "HARD_INTERRUPT_SLICE_S",
    "RED_BACK_PT",
    "SAFE_MODAL_DISMISS_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "WORLD_POST_CLICK_SETTLE_SCALE",
    "WorldOcrLine",
    "capture_frame",
    "click_verified_modal_control",
    "crop_roi",
    "frame_mad",
    "is_clean_hud_frame",
    "is_point_clear_of_forbidden_zones",
    "match_ui_anchor",
    "ocr_lines_abs",
    "ocr_lines_upscaled",
    "ocr_roi",
    "pause_instant_craft",
    "post_click_settle_s",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "safe_click_pt",
    "safe_drag",
    "should_persist_learned_item_template",
    "sleep_interruptible",
    "sleep_preemptible",
    "sync_daily_ledger_to_ctx",
    "sync_runtime_state_to_ctx",
]
