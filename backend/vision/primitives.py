"""视觉层统一基础原语（单一权威来源：矩形裁剪/钳位、HSV 色彩占比、红返回探测、付费红线词表与可中断睡眠）。

职责边界：
- 零 PyObjC、零上层业务导入，仅依赖 `calibration` 与 `ports`；
- 消除视觉各模块间对红返回探测、HSV 色彩像素占比、基准框钳位、付费红线词表与切片可中断睡眠的重复实现。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import re

import cv2
import numpy as np

from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref
from backend.vision.ports import (
    InterruptCheck,
    OperationInterruptedError,
    RuntimeClock,
    TemplateMatchResult,
)

# ---------------------------------------------------------------------------
# 共享常量与单一权威付费红线词表
# ---------------------------------------------------------------------------

SHORTAGE_MODAL_TITLE_ROI: tuple[int, int, int, int] = (290, 390, 605, 470)
RED_BACK_BUTTON_ROI: tuple[int, int, int, int] = (20, 1515, 130, 1615)
CONGRATS_SAFE_BLANK_PT: tuple[float, float] = (560.0, 1545.0)

# 标准红返回 HSV 双区间（H∈[0,12]∪[165,180]）与严格纯红区间（H∈[0,7]∪[168,180]，排斥橙色奖励卡误触发）
_RED_BACK_HSV_LO1: tuple[int, int, int] = (0, 110, 110)
_RED_BACK_HSV_HI1: tuple[int, int, int] = (12, 255, 255)
_RED_BACK_HSV_LO2: tuple[int, int, int] = (165, 110, 110)
_RED_BACK_HSV_HI2: tuple[int, int, int] = (180, 255, 255)

_RED_BACK_STRICT_HSV_LO1: tuple[int, int, int] = (0, 110, 110)
_RED_BACK_STRICT_HSV_HI1: tuple[int, int, int] = (7, 255, 255)
_RED_BACK_STRICT_HSV_LO2: tuple[int, int, int] = (168, 110, 110)
_RED_BACK_STRICT_HSV_HI2: tuple[int, int, int] = (180, 255, 255)

# 分层付费红线词表（单一权威真源，各业务安全验真器按需组合，严禁各自手写漂移副本）
DIAMOND_FEATURE_KEYWORDS: tuple[str, ...] = ("💎", "钻石")
DIAMOND_BUY_KEYWORDS: tuple[str, ...] = ("购买", *DIAMOND_FEATURE_KEYWORDS)
SHORTAGE_MODAL_KEYWORDS: tuple[str, ...] = ("所需产品不足", "产品不足")
CORE_PAID_KEYWORDS: tuple[str, ...] = (*DIAMOND_BUY_KEYWORDS, *SHORTAGE_MODAL_KEYWORDS)
PAID_CASH_AND_VIP_KEYWORDS: tuple[str, ...] = (
    "充值",
    "首充",
    "特惠",
    "特权",
    "月卡",
    "VIP",
    "¥",
    "￥",
    "商城",
    "礼包",
)
PAID_SPEEDUP_KEYWORDS: tuple[str, ...] = ("加速", "立即完成", "秒完")
REWARDED_AD_KEYWORDS: tuple[str, ...] = ("广告", "视频", "看广告", "看视频")
PAID_REDLINE_KEYWORDS: tuple[str, ...] = (
    *CORE_PAID_KEYWORDS,
    *PAID_CASH_AND_VIP_KEYWORDS,
    *PAID_SPEEDUP_KEYWORDS,
)


def contains_any_keyword(text: str, keywords: Sequence[str]) -> bool:
    """判断给定文本是否命中词表中任一关键词。"""
    raw = str(text or "")
    if not raw:
        return False
    return any(kw in raw for kw in keywords)


# ---------------------------------------------------------------------------
# OCR 文本与绝对坐标行公共数据结构
# ---------------------------------------------------------------------------

_OCR_PUNCT_RE = re.compile(r"[\s\.。,，:：!！·\-_|()（）\[\]【】]")
_FRACTION_TEXT_RE = re.compile(r"(\d+)\s*/\s*(\d+)")


def normalize_ocr_text(text: str) -> str:
    """剔除空白与常见标点，供动作词 / 标题模糊匹配。"""
    return _OCR_PUNCT_RE.sub("", str(text or ""))


def parse_fraction(text: str) -> tuple[int, int] | None:
    """解析 `<拥有>/<需求>` 分数对，如 `'45/2'` -> `(45, 2)`。"""
    m = _FRACTION_TEXT_RE.search(text.replace(" ", ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


@dataclass(frozen=True)
class AbsOcrLine:
    """基准 894×1674 绝对坐标系下的 OCR 识别行。"""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def norm(self) -> str:
        return normalize_ocr_text(self.text)


# ---------------------------------------------------------------------------
# 矩形裁剪与基准边界钳位（单一权威实现）
# ---------------------------------------------------------------------------


def clamp_ref_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    min_size: int = 0,
) -> tuple[int, int, int, int]:
    """将浮点/越界矩形安全钳位到 894×1674 基准画布边界内。

    - `min_size=0`：允许退化到边界（与旧 `world_safety._clamp_bbox` 等价）；
    - `min_size>=1`：确保非空宽/高并满足 `0 <= ix1 < ix2 <= REF_WIN_W`（与旧 `homeland_safety._clamp_box` 等价）。
    """
    if min_size > 0:
        span = max(1, int(min_size))
        ix1 = max(0, min(REF_WIN_W - span - 1, int(round(x1))))
        iy1 = max(0, min(REF_WIN_H - span - 1, int(round(y1))))
        ix2 = max(ix1 + span, min(REF_WIN_W, int(round(x2))))
        iy2 = max(iy1 + span, min(REF_WIN_H, int(round(y2))))
        return (ix1, iy1, ix2, iy2)
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(REF_WIN_W, int(round(x2))),
        min(REF_WIN_H, int(round(y2))),
    )


# ---------------------------------------------------------------------------
# HSV 色彩像素占比原语（单一权威实现）
# ---------------------------------------------------------------------------


def _is_valid_bgr_patch(roi_bgr: np.ndarray | None) -> bool:
    return (
        roi_bgr is not None
        and roi_bgr.size > 0
        and roi_bgr.ndim == 3
        and roi_bgr.shape[2] >= 3
    )


def hsv_pixel_ratio(
    roi_bgr: np.ndarray | None,
    lo: tuple[int, int, int],
    hi: tuple[int, int, int],
) -> float:
    """计算 BGR ROI 内落在指定单区间 HSV `[lo, hi]` 的像素占比。"""
    if not _is_valid_bgr_patch(roi_bgr):
        return 0.0
    assert roi_bgr is not None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    return float(cv2.countNonZero(mask)) / float(roi_bgr.shape[0] * roi_bgr.shape[1])


def hsv_dual_range_pixel_ratio(
    roi_bgr: np.ndarray | None,
    lo1: tuple[int, int, int],
    hi1: tuple[int, int, int],
    lo2: tuple[int, int, int],
    hi2: tuple[int, int, int],
) -> float:
    """计算 BGR ROI 内落在双区间 HSV `[lo1, hi1] ∪ [lo2, hi2]` 的像素占比（如跨 0°/180° 红色）。"""
    if not _is_valid_bgr_patch(roi_bgr):
        return 0.0
    assert roi_bgr is not None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array(lo1), np.array(hi1))
    m2 = cv2.inRange(hsv, np.array(lo2), np.array(hi2))
    return float(cv2.countNonZero(cv2.bitwise_or(m1, m2))) / float(
        roi_bgr.shape[0] * roi_bgr.shape[1]
    )


def roi_hsv_pixel_ratio(
    frame_ref: np.ndarray,
    roi: tuple[int, int, int, int],
    lo: tuple[int, int, int],
    hi: tuple[int, int, int],
) -> float:
    """裁剪基准帧 ROI 并计算单区间 HSV 像素占比。"""
    patch = crop_ref(frame_ref, *roi)
    return hsv_pixel_ratio(patch, lo, hi)


def mean_hsv_v(
    frame_ref: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    default: float = 255.0,
) -> float:
    """计算基准帧 ROI 的 HSV 亮度通道均值（空 ROI 返回 `default`）。"""
    patch = crop_ref(frame_ref, *roi)
    if not _is_valid_bgr_patch(patch):
        return float(default)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def has_red_numerator(roi_bgr: np.ndarray) -> bool:
    """检测 `<拥有>/<需求>` 左侧分子区域是否渲染为缺货鲜红色。"""
    if not _is_valid_bgr_patch(roi_bgr):
        return False
    _, w = roi_bgr.shape[:2]
    left = roi_bgr[:, : max(1, int(w * 0.6))]
    ratio = hsv_dual_range_pixel_ratio(
        left,
        _RED_BACK_HSV_LO1,
        _RED_BACK_HSV_HI1,
        _RED_BACK_HSV_LO2,
        _RED_BACK_HSV_HI2,
    )
    red_px = int(round(ratio * left.shape[0] * left.shape[1]))
    return red_px >= 18


def green_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """统计局部 ROI 内亮绿色像素占比（用于满足TA绿按钮、绿勾与货箱绿字准入）。"""
    return hsv_pixel_ratio(roi_bgr, (35, 90, 110), (85, 255, 255))


def blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """统计局部 ROI 内亮蓝色像素占比（用于获取物品/生产按钮区分）。"""
    return hsv_pixel_ratio(roi_bgr, (92, 90, 110), (125, 255, 255))


def bright_blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高亮度亮蓝按钮像素占比（排斥底栏深蓝 V≈128，锁定免费刷新按钮 V>=175）。"""
    return hsv_pixel_ratio(roi_bgr, (95, 100, 175), (125, 255, 255))


def white_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高亮度纯白像素占比（用于识别免费刷新按钮居中白色双向箭头）。"""
    return hsv_pixel_ratio(roi_bgr, (0, 0, 200), (180, 45, 255))


def orange_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高饱和橙黄色像素占比（用于识别冷却期「立即完成」与浮层黄色钻石购买禁区）。"""
    return hsv_pixel_ratio(roi_bgr, (14, 120, 150), (34, 255, 255))


# ---------------------------------------------------------------------------
# 红返回按钮探测（单一权威实现）
# ---------------------------------------------------------------------------


def red_back_button_pixel_ratio(
    frame_ref: np.ndarray,
    *,
    strict_hue: bool = False,
) -> float:
    """计算左下角红返回按钮 ROI 内红色像素占比（`strict_hue=True` 收紧纯红 Hue 排斥橙色卡片）。"""
    roi = crop_ref(frame_ref, *RED_BACK_BUTTON_ROI)
    if strict_hue:
        return hsv_dual_range_pixel_ratio(
            roi,
            _RED_BACK_STRICT_HSV_LO1,
            _RED_BACK_STRICT_HSV_HI1,
            _RED_BACK_STRICT_HSV_LO2,
            _RED_BACK_STRICT_HSV_HI2,
        )
    return hsv_dual_range_pixel_ratio(
        roi,
        _RED_BACK_HSV_LO1,
        _RED_BACK_HSV_HI1,
        _RED_BACK_HSV_LO2,
        _RED_BACK_HSV_HI2,
    )


def has_red_back_btn(
    frame_ref: np.ndarray,
    *,
    strict_hue: bool = False,
    min_ratio: float = 0.12,
) -> bool:
    """校验左下角是否存在红色返回箭头（防止把子面板误判为基地主界面或误入闯关页）。"""
    return red_back_button_pixel_ratio(frame_ref, strict_hue=strict_hue) > float(min_ratio)


def probe_red_back_button(
    frame_ref: np.ndarray,
    *,
    match_anchor_fn: Callable[[np.ndarray, str], TemplateMatchResult] | None = None,
    strict_hue: bool = False,
    min_ratio: float = 0.12,
) -> tuple[float, bool]:
    """统一红返回按钮像素+模板双通道探测，返回 `(综合得分, 模板是否命中)`。"""
    ratio = red_back_button_pixel_ratio(frame_ref, strict_hue=strict_hue)
    pixel_score = min(1.0, ratio / 0.24) if ratio > float(min_ratio) else 0.0
    template_score = 0.0
    template_matched = False
    if match_anchor_fn is not None:
        try:
            match = match_anchor_fn(frame_ref, "red_back_btn")
        except KeyError:
            match = None
        if match is not None and match.matched:
            template_score = float(match.score)
            template_matched = True
    return round(max(pixel_score, template_score), 4), template_matched


# ---------------------------------------------------------------------------
# 可切片可中断睡眠原语（单一权威实现）
# ---------------------------------------------------------------------------


def sleep_interruptible_loop(
    *,
    duration_s: float,
    sleep_step_fn: Callable[[float], None],
    monotonic_fn: Callable[[], float] | None = None,
    interrupt_check: InterruptCheck | None = None,
    slice_s: float = 0.05,
    use_deadline: bool = False,
    on_slice: Callable[[float], None] | None = None,
) -> float:
    """统一可切片可中断等待核心循环（供真实时钟与离线虚拟时钟共用）。"""
    remaining = max(0.0, float(duration_s))
    step = max(0.005, float(slice_s))
    start = float(monotonic_fn()) if monotonic_fn is not None else 0.0

    if interrupt_check is not None:
        reason = interrupt_check()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    if use_deadline and monotonic_fn is not None:
        deadline = start + remaining
        while True:
            left = deadline - float(monotonic_fn())
            if left <= 1e-9:
                break
            dt = min(step, left)
            sleep_step_fn(dt)
            if on_slice is not None:
                on_slice(dt)
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)
        return max(0.0, float(monotonic_fn()) - start)

    slept = 0.0
    while remaining > 1e-9:
        dt = min(step, remaining)
        sleep_step_fn(dt)
        slept += dt
        remaining -= dt
        if on_slice is not None:
            on_slice(dt)
        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)

    if monotonic_fn is not None:
        return max(0.0, float(monotonic_fn()) - start)
    return slept


def sleep_clock_interruptible(
    clock: RuntimeClock,
    duration_s: float,
    *,
    interrupt_check: InterruptCheck | None = None,
    slice_s: float = 0.05,
) -> float:
    """通过 `RuntimeClock` 执行可中断睡眠；即使 `duration_s <= 0` 也先检查中断。"""
    if float(duration_s) <= 0.0:
        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)
        return 0.0
    return clock.sleep_interruptible(
        float(duration_s),
        interrupt_check=interrupt_check,
        slice_s=float(slice_s),
    )


__all__ = [
    "AbsOcrLine",
    "CONGRATS_SAFE_BLANK_PT",
    "CORE_PAID_KEYWORDS",
    "DIAMOND_BUY_KEYWORDS",
    "DIAMOND_FEATURE_KEYWORDS",
    "PAID_CASH_AND_VIP_KEYWORDS",
    "PAID_REDLINE_KEYWORDS",
    "PAID_SPEEDUP_KEYWORDS",
    "RED_BACK_BUTTON_ROI",
    "REWARDED_AD_KEYWORDS",
    "SHORTAGE_MODAL_KEYWORDS",
    "SHORTAGE_MODAL_TITLE_ROI",
    "blue_pixel_ratio",
    "bright_blue_pixel_ratio",
    "clamp_ref_bbox",
    "contains_any_keyword",
    "crop_ref",
    "green_pixel_ratio",
    "has_red_back_btn",
    "has_red_numerator",
    "hsv_dual_range_pixel_ratio",
    "hsv_pixel_ratio",
    "mean_hsv_v",
    "normalize_ocr_text",
    "orange_pixel_ratio",
    "parse_fraction",
    "probe_red_back_button",
    "red_back_button_pixel_ratio",
    "roi_hsv_pixel_ratio",
    "sleep_clock_interruptible",
    "sleep_interruptible_loop",
    "white_pixel_ratio",
]
