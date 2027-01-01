"""HUD 门禁几何探测与标定禁区动态避让原语（ADR-0006 / #363）。

职责单一：
- 纯图像几何/亮度特征探测（居中横幅白色 ✕、促销弹窗几何白 ✕、底部暗边与暗化遮罩结构）；
- 读取 `VisionCalibration` 禁区单一真相源执行动态安全外推避让，彻底消除硬编码 VIP / 扫荡像素矩形。
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, VisionCalibration
from backend.vision.hud_gate.models import (
    CROSS_DAY_CHECKBOX_PT,
    DIMMED_OVERLAY_LEFT_EDGE_ROI,
    DIMMED_OVERLAY_MID_ROI,
    DIMMED_OVERLAY_RIGHT_EDGE_ROI,
    MID_BANNER_CLOSE_X_FALLBACK,
    MID_BANNER_CLOSE_X_ROI,
    POSTER_BOTTOM_DIM_MAX_MEAN_GRAY,
    POSTER_BOTTOM_DIM_STRIP_ROI,
    PROMO_CLOSE_X_ROI,
)


def clamp_cross_day_checkbox_outside_vip_zone(
    x: float,
    y: float,
    *,
    calibration: VisionCalibration | None = None,
    margin_px: float = 8.0,
    fallback_y: float = CROSS_DAY_CHECKBOX_PT[1],
) -> tuple[float, float]:
    """基于 `VisionCalibration` 中 `factory_auto_produce_vip` 禁区动态避让跨天复选框点击点。

    若候选点落入 `factory_auto_produce_vip` 外扩 `margin_px` 保护带内，则沿 y 轴下推至该禁区
    下沿安全余量之外（默认与实证 `CROSS_DAY_CHECKBOX_PT[1] = 1632.0` 对齐），零硬编码像素矩形。
    """
    cal = DEFAULT_CALIBRATION if calibration is None else calibration
    vip_zone = cal.get_forbidden_zone("factory_auto_produce_vip")
    fx, fy = float(x), float(y)
    if vip_zone is None:
        return (fx, fy)
    margin = max(0.0, float(margin_px))
    if (
        (vip_zone.x1 - margin) <= fx <= (vip_zone.x2 + margin)
        and (vip_zone.y1 - margin) <= fy <= (vip_zone.y2 + margin)
    ):
        safe_y = float(vip_zone.y2) + margin + 4.0
        if fallback_y > float(vip_zone.y2) + margin and abs(fallback_y - safe_y) <= 4.0:
            safe_y = float(fallback_y)
        return (fx, safe_y)
    return (fx, fy)


def locate_mid_banner_close_x(
    frame_bgr: np.ndarray,
    *,
    calibration: VisionCalibration | None = None,
    margin_px: float = 9.0,
) -> tuple[float, float]:
    """定位居中活动横幅弹窗右上角白色圆形 ✕ 中心；未检出足够高亮白像素时回退标定坐标。"""
    cal = DEFAULT_CALIBRATION if calibration is None else calibration
    trial_zone = cal.get_forbidden_zone("trial_sweep_diamond_btn")
    min_safe_x = (
        float(trial_zone.x2) + max(0.0, float(margin_px))
        if trial_zone is not None
        else MID_BANNER_CLOSE_X_FALLBACK[0]
    )

    x1, y1, x2, y2 = MID_BANNER_CLOSE_X_ROI
    h, w = frame_bgr.shape[:2]
    cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
    cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
    if cx2 > cx1 and cy2 > cy1 and frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        roi = frame_bgr[cy1:cy2, cx1:cx2]
        white_mask = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
        ys, xs = np.where(white_mask)
        if len(xs) >= 300:
            cx = float(cx1 + xs.mean())
            cy = float(cy1 + ys.mean())
            # 严守直接付费红线：依据标定 `trial_sweep_diamond_btn` 右边界外扩安全边距
            if cx < min_safe_x and float(cx1 + xs.max()) >= min_safe_x:
                cx = min_safe_x
            return (cx, cy)
    return MID_BANNER_CLOSE_X_FALLBACK


def locate_promo_modal_close_x(frame_bgr: np.ndarray) -> tuple[float, float] | None:
    """基于几何 X 形状在弹窗右上角定位白色关闭 ✕ 中心（不依赖具体弹窗底图模板）。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    x1, y1, x2, y2 = PROMO_CLOSE_X_ROI
    h, w = frame_bgr.shape[:2]
    cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
    cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    roi = frame_bgr[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 210)).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    best_score = -1.0
    best_pt: tuple[float, float] | None = None
    for i in range(1, n_labels):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (28 <= bw <= 65 and 28 <= bh <= 65 and 500 <= area <= 2600):
            continue
        aspect = bw / max(1, bh)
        if not (0.8 <= aspect <= 1.25):
            continue
        comp = (labels[by : by + bh, bx : bx + bw] == i).astype(np.float32)
        grid = cv2.resize(comp, (5, 5), interpolation=cv2.INTER_AREA)
        diag_score = float(
            (grid[0, 0] + grid[0, 4] + grid[4, 0] + grid[4, 4] + grid[2, 2]) / 5.0
        )
        card_score = float((grid[0, 2] + grid[4, 2] + grid[2, 0] + grid[2, 4]) / 4.0)
        score = diag_score - card_score
        if diag_score >= 0.55 and card_score <= 0.15 and score >= 0.45 and score > best_score:
            best_score = score
            best_pt = (float(cx1 + centroids[i][0]), float(cy1 + centroids[i][1]))
    return best_pt


def is_bottom_margin_dimmed(frame_bgr: np.ndarray) -> bool:
    """核验底部遮罩外缘暗区（y=1600..1665）处于低亮度昏暗状态，排斥普通亮色页面误判。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return False
    x1, y1, x2, y2 = POSTER_BOTTOM_DIM_STRIP_ROI
    h, w = frame_bgr.shape[:2]
    cx1, cy1 = max(0, min(w, x1)), max(0, min(h, y1))
    cx2, cy2 = max(cx1, min(w, x2)), max(cy1, min(h, y2))
    if cx2 <= cx1 or cy2 <= cy1:
        return False
    gray = cv2.cvtColor(frame_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) <= POSTER_BOTTOM_DIM_MAX_MEAN_GRAY


def measure_dimmed_overlay_structure(
    frame_bgr: np.ndarray,
) -> tuple[float, float, float, float, float] | None:
    """量化评估暗化遮罩弹窗/全屏海报的边缘暗区与中央卡片亮度/纹理对比结构。"""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    h, w = frame_bgr.shape[:2]
    if h < POSTER_BOTTOM_DIM_STRIP_ROI[3] or w < DIMMED_OVERLAY_RIGHT_EDGE_ROI[2]:
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    bx1, by1, bx2, by2 = POSTER_BOTTOM_DIM_STRIP_ROI
    mx1, my1, mx2, my2 = DIMMED_OVERLAY_MID_ROI
    lx1, ly1, lx2, ly2 = DIMMED_OVERLAY_LEFT_EDGE_ROI
    rx1, ry1, rx2, ry2 = DIMMED_OVERLAY_RIGHT_EDGE_ROI
    bot = gray[by1:by2, bx1:bx2]
    mid = gray[my1:my2, mx1:mx2]
    left_edge = gray[ly1:ly2, lx1:lx2]
    right_edge = gray[ry1:ry2, rx1:rx2]
    bot_mean = float(bot.mean())
    bot_p90 = float(np.percentile(bot, 90))
    edges_mean = float((left_edge.mean() + right_edge.mean()) / 2.0)
    mid_mean = float(mid.mean())
    mid_std = float(mid.std())
    return (bot_mean, bot_p90, edges_mean, mid_mean, mid_std)


def has_dimmed_modal_frame(frame_bgr: np.ndarray) -> bool:
    """判定是否具备「暗化遮罩边缘 + 有内容中央弹窗卡片」结构（排斥黑屏、纯色帧与亮色常驻页）。"""
    metrics = measure_dimmed_overlay_structure(frame_bgr)
    if metrics is None:
        return False
    bot_mean, bot_p90, edges_mean, mid_mean, mid_std = metrics
    return (
        bot_mean <= 42.0
        and bot_p90 <= 55.0
        and edges_mean <= 45.0
        and mid_mean >= 60.0
        and mid_std >= 22.0
    )


def has_dimmed_poster_backdrop(frame_bgr: np.ndarray) -> bool:
    """更严格的「无 ✕ 全屏暗边遮罩海报」结构判据：底部与左右边强暗化 + 中央丰富海报纹理。"""
    metrics = measure_dimmed_overlay_structure(frame_bgr)
    if metrics is None:
        return False
    bot_mean, bot_p90, edges_mean, mid_mean, mid_std = metrics
    return (
        bot_mean <= 28.0
        and bot_p90 <= 38.0
        and edges_mean <= 38.0
        and mid_mean >= 75.0
        and mid_std >= 30.0
    )


__all__ = [
    "clamp_cross_day_checkbox_outside_vip_zone",
    "has_dimmed_modal_frame",
    "has_dimmed_poster_backdrop",
    "is_bottom_margin_dimmed",
    "locate_mid_banner_close_x",
    "locate_promo_modal_close_x",
    "measure_dimmed_overlay_structure",
]
