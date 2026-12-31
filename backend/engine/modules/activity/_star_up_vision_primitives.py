"""英雄与藏品共享的三重零万能碎片视觉防呆原语（ADR-0036 / ADR-0037）。

安全契约（严格 Fail-Closed）：
- 所有 ROI 缩放裁剪均基于 894×1674 基准画布并按面积比例归一化像素阈值；
- 自动兑换复选框探针严格 Fail-Closed：空帧、无效帧、空裁剪区或命中任何勾选文本标记一律返回 `True`（视为已勾选/不可信，坚决拒点）；
- 升星/激活主按钮视觉探针优先检测并拦截居中红字像素：只要出现明确红字即返回 `"red"`，绝不被白像素或右上角红感叹号误导放行；
- 专属碎片进度条 `cur/req` 解析对非法格式、空文本、分母 <= 0 严格返回 `None`。
"""

from __future__ import annotations

import re
from typing import Literal

import cv2
import numpy as np

from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref

StarUpBtnTextColor = Literal["white", "red", "unknown"]

_SHARD_RATIO_RE = re.compile(
    r"(?<![0-9])([0-9Il|Oo]{1,5})\s*[/／]\s*([0-9Il|Oo]{1,5})(?![0-9])"
)
DEFAULT_AUTO_EXCHANGE_CHECKED_MARKERS: tuple[str, ...] = (
    "✓",
    "✔",
    "☑",
    "√",
    "已勾选",
    "自动兑换已开启",
)


def clean_ocr_digits(raw: str) -> str:
    """规范化 OCR 常见易混字符（I/l/| -> 1，O/o -> 0）。"""
    return (
        str(raw or "")
        .replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("O", "0")
        .replace("o", "0")
        .strip()
    )


def parse_shard_ratio(
    ocr_text: str,
    *,
    max_cur: int = 1_000_000,
    max_req: int = 100_000,
) -> tuple[int, int] | None:
    """解析专属碎片进度条 `cur/req`（例如 `40/30`、`20/20`），空读、非法或分母 <= 0 返回 None。"""
    text = str(ocr_text or "").strip()
    if not text:
        return None
    m = _SHARD_RATIO_RE.search(text)
    if m is None:
        return None
    try:
        cur = int(clean_ocr_digits(m.group(1)))
        req = int(clean_ocr_digits(m.group(2)))
    except ValueError:
        return None
    if cur < 0 or req <= 0 or cur > max_cur or req > max_req:
        return None
    return cur, req


def crop_scaled_roi(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, float]:
    """按 894×1674 基准画布比例裁剪 ROI 并返回 `(crop, scale_area)`。"""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = roi
    if w == REF_WIN_W and h == REF_WIN_H:
        return crop_ref(frame_bgr, x1, y1, x2, y2), 1.0
    sx = w / float(REF_WIN_W)
    sy = h / float(REF_WIN_H)
    crop = crop_ref(
        frame_bgr,
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    )
    return crop, max(sx * sy, 1e-6)


def measure_red_pixels_ref(
    frame_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int],
    *,
    sat_min: int = 120,
    val_min: int = 120,
) -> float:
    """测量指定 ROI 内高饱和红色像素（归一化至 894×1674 基准像素面积）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    crop, scale_area = crop_scaled_roi(frame_bgr, roi)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_mask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= sat_min)
        & (hsv[:, :, 2] >= val_min)
    )
    return float(int(red_mask.sum())) / scale_area


def measure_auto_exchange_checkbox_checked(
    frame_bgr: np.ndarray | None,
    box_roi: tuple[int, int, int, int],
    *,
    auto_exchange_ocr: str = "",
    min_checked_px: float = 80.0,
    checked_text_markers: tuple[str, ...] = DEFAULT_AUTO_EXCHANGE_CHECKED_MARKERS,
) -> bool:
    """检测右下 `[ ] 自动兑换` 复选框是否已勾选（严格 Fail-Closed：空帧/无效帧一律返回 True 拒点）。"""
    compact = re.sub(r"\s+", "", str(auto_exchange_ocr or ""))
    if compact and any(mark in compact for mark in checked_text_markers):
        return True
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    crop, scale_area = crop_scaled_roi(frame_bgr, box_roi)
    if crop.size == 0:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 复选框勾选态通常为亮绿（H 35..90）或亮黄/橙（H 15..34）高饱和亮色对勾
    check_mask = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 90)
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 130)
    )
    checked_ref = float(int(check_mask.sum())) / scale_area
    return checked_ref >= float(min_checked_px)


def measure_starup_button_visual(
    frame_bgr: np.ndarray | None,
    *,
    btn_roi: tuple[int, int, int, int],
    text_roi: tuple[int, int, int, int],
    badge_roi: tuple[int, int, int, int],
    min_blue_px: float,
    min_white_text_px: float,
    min_red_text_px: float,
    min_badge_red_px: float,
) -> tuple[bool, StarUpBtnTextColor, bool]:
    """统一测量升星/激活按钮三重视觉特征：`(is_blue, text_color, has_red_badge)`。

    安全规则：
    - 空帧/无效帧直接返回 `(False, "unknown", False)`；
    - 文字区优先检测红字：只要 `red_text_ref >= min_red_text_px`，立即判为 `"red"` 拒点，
      绝不被同区白字像素误判放行。
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return False, "unknown", False

    btn_crop, btn_scale = crop_scaled_roi(frame_bgr, btn_roi)
    if btn_crop.size == 0:
        return False, "unknown", False
    bhsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (bhsv[:, :, 0] >= 92)
        & (bhsv[:, :, 0] <= 135)
        & (bhsv[:, :, 1] >= 70)
        & (bhsv[:, :, 2] >= 100)
    )
    blue_ref = float(int(blue_mask.sum())) / btn_scale
    is_blue = blue_ref >= float(min_blue_px)

    text_crop, text_scale = crop_scaled_roi(frame_bgr, text_roi)
    text_color: StarUpBtnTextColor = "unknown"
    if text_crop.size > 0:
        thsv = cv2.cvtColor(text_crop, cv2.COLOR_BGR2HSV)
        red_text_mask = (
            ((thsv[:, :, 0] <= 12) | (thsv[:, :, 0] >= 168))
            & (thsv[:, :, 1] >= 110)
            & (thsv[:, :, 2] >= 110)
        )
        white_text_mask = (thsv[:, :, 1] <= 55) & (thsv[:, :, 2] >= 200)
        red_text_ref = float(int(red_text_mask.sum())) / text_scale
        white_text_ref = float(int(white_text_mask.sum())) / text_scale
        # 优先拦截红字：出现明确红字即判定专属碎片不足红字按钮
        if red_text_ref >= float(min_red_text_px):
            text_color = "red"
        elif white_text_ref >= float(min_white_text_px):
            text_color = "white"

    badge_red_ref = measure_red_pixels_ref(frame_bgr, badge_roi)
    has_red_badge = badge_red_ref >= float(min_badge_red_px)

    return is_blue, text_color, has_red_badge


__all__ = [
    "DEFAULT_AUTO_EXCHANGE_CHECKED_MARKERS",
    "StarUpBtnTextColor",
    "clean_ocr_digits",
    "crop_scaled_roi",
    "measure_auto_exchange_checkbox_checked",
    "measure_red_pixels_ref",
    "measure_starup_button_visual",
    "parse_shard_ratio",
]
