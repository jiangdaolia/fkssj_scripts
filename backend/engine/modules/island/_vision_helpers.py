"""岛屿与履约模块共享视觉捕获、中断感知等待、付费安全点击与模态锚点验签辅助。

严格零旧巨石流水线与 PyObjC 依赖：全部平台能力均经 `CycleContext.ports` 与
`CycleContext.safety` 安全调用，静态坐标避开 9 类付费硬黑名单。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.vision.calibration import crop_ref
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)
from backend.vision.templates import DEFAULT_OVERRIDE_DIR

# 公共安全导航与弹窗关闭坐标（894×1674 基准坐标系，零重叠 9 类付费硬黑名单）
RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
SAFE_MODAL_DISMISS_PT: tuple[float, float] = (447.0, 1480.0)
SHORTAGE_MODAL_CLOSE_X_PT: tuple[float, float] = (782.0, 425.0)


def require_ports(ctx: CycleContext) -> PlatformPorts:
    if ctx.ports is None:
        raise RuntimeError("CycleContext 未注入 PlatformPorts，无法执行实机/离线视觉操作")
    return ctx.ports


def raise_if_interrupted(ctx: CycleContext) -> None:
    if ctx.safety is None:
        return
    reason = ctx.safety.check_interrupt()
    if reason is not None:
        raise OperationInterruptedError(reason, signal_kind=reason)


_SOFT_PREEMPT_SIGNAL = "__soft_preempt__"


def sleep_interruptible(ctx: CycleContext, duration_s: float) -> None:
    if duration_s <= 0.0:
        raise_if_interrupted(ctx)
        return
    ports = require_ports(ctx)
    interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    ports.clock.sleep_interruptible(
        duration_s,
        interrupt_check=interrupt_fn,
        slice_s=0.05,
    )


def sleep_preemptible(
    ctx: CycleContext,
    duration_s: float,
    *,
    slice_s: float = 0.05,
) -> bool:
    """50ms 切片双通道感知睡眠：外层硬中断原样穿透 OperationInterruptedError，内层软抢占安全返回 True。"""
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
            duration_s,
            interrupt_check=_dual_check,
            slice_s=slice_s,
        )
    except OperationInterruptedError as exc:
        if exc.signal_kind == _SOFT_PREEMPT_SIGNAL:
            return True
        raise
    return False


def safe_click(
    ctx: CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)


def safe_drag(
    ctx: CycleContext,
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
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    drag_kwargs: dict[str, Any] = {"label": label}
    if duration_s is not None:
        drag_kwargs["duration_s"] = max(0.0, float(duration_s))
    if steps is not None:
        drag_kwargs["steps"] = max(1, int(steps))
    ports.input_driver.drag(x1, y1, x2, y2, **drag_kwargs)
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)


def click_verified_modal_control(
    ctx: CycleContext,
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
    wait_s = max(0.0, float(ctx.post_click_settle_s)) if settle_s is None else float(settle_s)
    sleep_interruptible(ctx, wait_s)
    return True


def capture_frame(ctx: CycleContext) -> CapturedFrame:
    raise_if_interrupted(ctx)
    return require_ports(ctx).window.capture_frame()


_FRAME_OCR_CACHE_MAX_FRAMES = 4


def _get_frame_ocr_cache(
    vision: Any,
    frame: CapturedFrame,
) -> dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] | None:
    """按 `vision` 实例维护最近 4 帧的只读 ROI OCR 缓存（保留帧强引用杜绝 id 复用碰撞）。

    若底层 OCR 后端挂载了离线可编程回调（`FixtureOcrBackend._resolver`），则跳过缓存，
    避免依赖调用次数的状态机单测被缓存吞掉计数；真机无状态 Apple Vision 后端全程受益。
    """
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
    ctx: CycleContext,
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


def post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    """统一读取点击后稳定等待时长（兼容 TaskExecutionContext 与 CycleContext）。"""
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def frame_mad(a: np.ndarray, b: np.ndarray) -> float:
    """计算两帧/ROI 的平均绝对像素差（尺寸不一致或空数组返回 255.0）。"""
    if a.shape != b.shape or a.size == 0:
        return 255.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def is_clean_hud_frame(ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame) -> bool:
    """无点击检测指定帧是否命中干净 HUD 四锚点。"""
    ports = require_ports(ctx)
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def match_ui_anchor(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame, anchor_name: str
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


def should_persist_learned_item_template(
    ctx: TaskExecutionContext | CycleContext,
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
    ctx: TaskExecutionContext | CycleContext, updated: Mapping[str, Any]
) -> None:
    """同步最新当日台账字典至当前执行上下文（若包装自 CycleContext 则同步更新镜像）。"""
    snapshot = dict(updated)
    ctx.daily_ledger = snapshot
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.daily_ledger = dict(snapshot)


def dismiss_shortage_modal_if_present(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "stage_shortage_modal_close",
) -> bool:
    """第三层防误触实时熔断：若检测到「所需产品不足」标题，立即签发锚点证明点击右上角安全 ✕ 关闭。"""
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=post_click_settle_s(ctx),
    )


__all__ = [
    "RED_BACK_PT",
    "SAFE_MODAL_DISMISS_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "capture_frame",
    "click_verified_modal_control",
    "dismiss_shortage_modal_if_present",
    "frame_mad",
    "is_clean_hud_frame",
    "match_ui_anchor",
    "ocr_roi",
    "post_click_settle_s",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "safe_drag",
    "should_persist_learned_item_template",
    "sleep_interruptible",
    "sleep_preemptible",
    "sync_daily_ledger_to_ctx",
]
