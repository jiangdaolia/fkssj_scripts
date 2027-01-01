"""基地居民随机事件（二选一卡片弹窗）正交结构与安全选点识别器。

实机 894×1674 基准标定（如「偶遇幸存者」「发现海上资源补给」「居民想要离开」等）：
- 顶部居中钢蓝铆钉横幅标题：`x∈[85, 810], y∈[443, 568]`；
- 左右对称两张米黄羊皮纸卡片，中间由低亮度暗缝分隔：`x∈[428, 466], y∈[740, 1200]`；
- 左右对称两个蓝色决策按钮：`x∈[95, 385], y∈[1138, 1238]` 与 `x∈[510, 800], y∈[1138, 1238]`，
  默认安全中心 `(240, 1188)` / `(655, 1188)` 均远离全部 10 类付费硬黑名单。

安全不变量：
1. 先经纯 OpenCV 多维正交几何门禁锁定双羊皮纸卡 + 中央暗缝 + 左右双蓝钮 + 顶部钢蓝横幅，
   非随机事件帧 0 次 OCR 立即返回 None；
2. 仅当左右双钮均识别出非空短文本且标题+选项零命中任何付费/钻石/充值/广告红线词，
   且目标坐标通过 `check_forbidden_click` 硬校时才放行。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W, check_forbidden_click, crop_ref

# 894×1674 基准坐标系下的二选一随机事件正交 ROI
CHOICE_EVENT_TITLE_ROI: tuple[int, int, int, int] = (85, 443, 810, 568)
CHOICE_EVENT_LEFT_PARCHMENT_ROI: tuple[int, int, int, int] = (65, 708, 415, 738)
CHOICE_EVENT_RIGHT_PARCHMENT_ROI: tuple[int, int, int, int] = (480, 708, 830, 738)
CHOICE_EVENT_CENTER_GAP_ROI: tuple[int, int, int, int] = (428, 740, 466, 1200)
CHOICE_EVENT_LEFT_BTN_ROI: tuple[int, int, int, int] = (95, 1138, 385, 1238)
CHOICE_EVENT_RIGHT_BTN_ROI: tuple[int, int, int, int] = (510, 1138, 800, 1238)

CHOICE_EVENT_LEFT_BTN_PT: tuple[float, float] = (240.0, 1188.0)
CHOICE_EVENT_RIGHT_BTN_PT: tuple[float, float] = (655.0, 1188.0)

# 严守零付费/零钻石/零广告红线：任一关键词命中即拒绝按随机事件自动点击
CHOICE_EVENT_HAZARD_KEYWORDS: tuple[str, ...] = (
    "所需产品不足",
    "购买",
    "钻石",
    "花费",
    "充值",
    "首充",
    "特权",
    "月卡",
    "VIP",
    "¥",
    "￥",
    "看广告",
    "观看",
    "看视频",
    "广告",
    "加速",
    "秒完",
    "消耗",
    "商城",
    "礼包",
)

# 按托管台「基地 › 随机事件」说明内置推荐偏好，其余所有随机事件安全二选一（默认右钮优先）
CHOICE_EVENT_PREFERRED_BUTTON_RULES: tuple[
    tuple[tuple[str, ...], tuple[str, ...]], ...
] = (
    (("海上资源补给", "资源补给"), ("建造居民房", "居民房")),
    (("居民想要离开", "想要离开"), ("让他离开", "离开")),
)
CHOICE_EVENT_DIRECT_PREFERRED_BUTTONS: tuple[str, ...] = (
    "建造居民房",
    "让他离开",
)

OcrRoiCallable = Callable[[np.ndarray, tuple[int, int, int, int], str], Sequence[Any]]


@dataclass(frozen=True)
class ChoiceEventDetection:
    """基地居民二选一随机事件弹窗正交识别结果。"""

    title: str
    left_text: str
    right_text: str
    chosen_side: str
    chosen_text: str
    click_pt: tuple[float, float]
    detail: str


def _normalize_canvas_to_ref(frame_bgr: np.ndarray) -> np.ndarray:
    """兼容实机 1674×894 帧与去掉顶部 88px 标题栏的 1586×894 脱敏画布。"""
    if frame_bgr.ndim != 3:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w == REF_WIN_W and h == (REF_WIN_H - REF_TITLE_H):
        padded = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=frame_bgr.dtype)
        padded[REF_TITLE_H:, :] = frame_bgr
        return padded
    return frame_bgr


def has_choice_event_card_geometry(frame_bgr: np.ndarray) -> bool:
    """纯 OpenCV 多维正交结构门禁：验证顶部钢蓝横幅 + 左右羊皮纸卡 + 中央暗缝 + 左右双蓝钮。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return False
    ref_img = _normalize_canvas_to_ref(frame_bgr)
    h, w = ref_img.shape[:2]
    if w < 820 or h < 1260:
        return False

    def _stats(roi: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        patch = crop_ref(ref_img, *roi)
        if patch.size == 0:
            return (0.0, 0.0, 0.0, 255.0)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        blue_ratio = float(
            np.mean((h_ch >= 90) & (h_ch <= 120) & (s_ch >= 70) & (v_ch >= 95))
        )
        parch_ratio = float(
            np.mean(
                (h_ch >= 10) & (h_ch <= 36) & (s_ch >= 18) & (s_ch <= 120) & (v_ch >= 145)
            )
        )
        steel_ratio = float(
            np.mean(
                (h_ch >= 88) & (h_ch <= 120) & (s_ch >= 35) & (s_ch <= 150) & (v_ch >= 95)
            )
        )
        mean_v = float(np.mean(v_ch))
        return (blue_ratio, parch_ratio, steel_ratio, mean_v)

    left_blue, _, _, _ = _stats(CHOICE_EVENT_LEFT_BTN_ROI)
    if left_blue < 0.35:
        return False
    right_blue, _, _, _ = _stats(CHOICE_EVENT_RIGHT_BTN_ROI)
    if right_blue < 0.35:
        return False

    _, left_parch, _, _ = _stats(CHOICE_EVENT_LEFT_PARCHMENT_ROI)
    if left_parch < 0.35:
        return False
    _, right_parch, _, _ = _stats(CHOICE_EVENT_RIGHT_PARCHMENT_ROI)
    if right_parch < 0.35:
        return False

    gap_blue, gap_parch, _, gap_v = _stats(CHOICE_EVENT_CENTER_GAP_ROI)
    if gap_v > 95.0 or gap_parch >= 0.15 or gap_blue >= 0.15:
        return False

    _, _, title_steel, _ = _stats(CHOICE_EVENT_TITLE_ROI)
    if title_steel < 0.25:
        return False

    return True


def _join_clean_text(lines: Sequence[Any]) -> str:
    parts = [str(getattr(line, "text", "") or "").strip() for line in lines]
    return "".join(p for p in parts if p)


def _resolve_button_center(
    lines: Sequence[Any],
    roi: tuple[int, int, int, int],
    fallback_pt: tuple[float, float],
) -> tuple[float, float]:
    ox, oy, rx2, ry2 = roi
    for line in lines:
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        bbox = getattr(line, "bbox", None)
        if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
            bx1, by1, bx2, by2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            if bx2 > bx1 and by2 > by1:
                cx = ox + 0.5 * (bx1 + bx2)
                cy = oy + 0.5 * (by1 + by2)
                if ox <= cx <= rx2 and oy <= cy <= ry2:
                    return (cx, cy)
    return fallback_pt


def _order_choice_candidates(
    title_text: str,
    left_candidate: tuple[str, str, tuple[float, float]],
    right_candidate: tuple[str, str, tuple[float, float]],
    *,
    prefer_side: str = "right",
) -> list[tuple[str, str, tuple[float, float]]]:
    """按配置说明偏好排序左右两个选项；未命中偏好规则时按 `prefer_side` 兜底安全二选一。"""
    left_text = left_candidate[1]
    right_text = right_candidate[1]
    for title_kws, btn_kws in CHOICE_EVENT_PREFERRED_BUTTON_RULES:
        if any(tkw in title_text for tkw in title_kws):
            left_hit = any(bkw in left_text for bkw in btn_kws)
            right_hit = any(bkw in right_text for bkw in btn_kws)
            if left_hit and not right_hit:
                return [left_candidate, right_candidate]
            if right_hit and not left_hit:
                return [right_candidate, left_candidate]
    for btn_kw in CHOICE_EVENT_DIRECT_PREFERRED_BUTTONS:
        left_hit = btn_kw in left_text
        right_hit = btn_kw in right_text
        if left_hit and not right_hit:
            return [left_candidate, right_candidate]
        if right_hit and not left_hit:
            return [right_candidate, left_candidate]
    if prefer_side == "left":
        return [left_candidate, right_candidate]
    return [right_candidate, left_candidate]


def detect_resident_choice_event(
    frame_bgr: np.ndarray,
    ocr_roi_fn: OcrRoiCallable,
    *,
    prefer_side: str = "right",
) -> ChoiceEventDetection | None:
    """正交识别基地居民二选一随机事件弹窗并返回一个零黑名单安全选项点。"""
    if not has_choice_event_card_geometry(frame_bgr):
        return None

    ref_img = _normalize_canvas_to_ref(frame_bgr)
    try:
        left_lines = ocr_roi_fn(ref_img, CHOICE_EVENT_LEFT_BTN_ROI, "choice_event_left_btn")
        right_lines = ocr_roi_fn(ref_img, CHOICE_EVENT_RIGHT_BTN_ROI, "choice_event_right_btn")
        title_lines = ocr_roi_fn(ref_img, CHOICE_EVENT_TITLE_ROI, "choice_event_title")
    except RuntimeError:
        return None

    left_text = _join_clean_text(left_lines)
    right_text = _join_clean_text(right_lines)
    title_text = _join_clean_text(title_lines)

    # 要求左右两个决策按钮均读出非空短文本（排除图标/空白误命中）
    if not (2 <= len(left_text) <= 16 and 2 <= len(right_text) <= 16):
        return None

    combined = f"{title_text} {left_text} {right_text}"
    if any(kw in combined for kw in CHOICE_EVENT_HAZARD_KEYWORDS):
        return None

    left_candidate = (
        "left",
        left_text,
        _resolve_button_center(
            left_lines, CHOICE_EVENT_LEFT_BTN_ROI, CHOICE_EVENT_LEFT_BTN_PT
        ),
    )
    right_candidate = (
        "right",
        right_text,
        _resolve_button_center(
            right_lines, CHOICE_EVENT_RIGHT_BTN_ROI, CHOICE_EVENT_RIGHT_BTN_PT
        ),
    )
    candidates = _order_choice_candidates(
        title_text,
        left_candidate,
        right_candidate,
        prefer_side=prefer_side,
    )

    for side, text, pt in candidates:
        if check_forbidden_click(pt[0], pt[1]) is None:
            title_label = title_text or "居民随机事件"
            return ChoiceEventDetection(
                title=title_label,
                left_text=left_text,
                right_text=right_text,
                chosen_side=side,
                chosen_text=text,
                click_pt=pt,
                detail=f"识别基地居民随机事件「{title_label}」（{left_text} / {right_text}），安全选择「{text}」",
            )
    return None


__all__ = [
    "CHOICE_EVENT_CENTER_GAP_ROI",
    "CHOICE_EVENT_DIRECT_PREFERRED_BUTTONS",
    "CHOICE_EVENT_HAZARD_KEYWORDS",
    "CHOICE_EVENT_LEFT_BTN_PT",
    "CHOICE_EVENT_LEFT_BTN_ROI",
    "CHOICE_EVENT_LEFT_PARCHMENT_ROI",
    "CHOICE_EVENT_PREFERRED_BUTTON_RULES",
    "CHOICE_EVENT_RIGHT_BTN_PT",
    "CHOICE_EVENT_RIGHT_BTN_ROI",
    "CHOICE_EVENT_RIGHT_PARCHMENT_ROI",
    "CHOICE_EVENT_TITLE_ROI",
    "ChoiceEventDetection",
    "detect_resident_choice_event",
    "has_choice_event_card_geometry",
]
