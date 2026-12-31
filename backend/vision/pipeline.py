"""OpenCV 混合视觉识别管线（零 PyObjC、跨平台 Linux/macOS 确定性运行）。

核心能力（对齐 ADR-0001 / ADR-0007）：
1. 局部 ROI 单尺度 UI 锚点匹配（TM_CCOEFF_NORMED）与干净 HUD 四锚点 + 红返回门禁；
2. 跨面板固定缩放比内缩中心核掩码物品匹配（TM_SQDIFF_NORMED + shrink_ratio=0.72 + nan_to_num），
   专供居民订单（0.85x）、联盟募兵（0.85x）与贸易货轮（0.80x）零点击物品识别；
3. 0.5x 粗搜 + 原图局部精搜的多尺度建筑/资源收集器气泡匹配；
4. 可插拔 OCR 后端抽象与全局 `所需产品不足` 第三层实时熔断检测；
5. 外海动态漂浮物检测器（静态多边形掩码 + 20px 内缩安全带 + HSV 窄带海色/暗影反向剔除 +
   原图卡通深描边与白波纹/异色复核 + NMS + 带漂移补偿的时空冷却去重）。
"""

from __future__ import annotations

import math
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from backend.vision.calibration import (
    DIRECT_PAID_FORBIDDEN_ZONES,
    MODAL_RIGHT_COL_ANCHOR_NAMES,
    REF_WIN_H,
    REF_WIN_W,
    LayerAHazardBoard,
    StrongContextProof,
    VerifiedAnchorProof,
    VisionCalibration,
    _issue_strong_context_proof,
    _issue_verified_anchor_proof,
    crop_ref,
)
from backend.vision.homeland_safety import HomelandSafetyContextMixin
from backend.vision.floater_vision import (
    detect_full_sea_floaters,
    has_green_checkmark_near,
    locate_buoy_salvage_button,
)
from backend.vision.ports import (
    FloaterDetection,
    HudAnchorCheckResult,
    ItemMatchResult,
    OcrBackend,
    OcrLine,
    RuntimeClock,
    TemplateMatchResult,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.world_safety import (
    WORLD_CONTEXT_OCR_ROIS,
    WorldSafetyContextMixin,
)

@lru_cache(maxsize=1)
def _load_treasure_loot_ship_template() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray] | None
):
    """加载「搁浅的货轮」图标模板、Canny 边缘与去海面背景前景掩码（进程级缓存）。"""
    tpl_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "vision"
        / "treasure_loot"
        / "ship_icon.png"
    )
    if not tpl_path.is_file():
        return None
    tpl = cv2.imread(str(tpl_path))
    if tpl is None or tpl.size == 0:
        return None
    tpl_edges = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 60, 150)

    # 模板外圈约 61% 为统一蓝海面背景：从四边连通剔除海面像素并外扩 1px 去掉蓝边光晕，保留纯船体前景
    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    med_h = int(round(float(np.median(hsv[:6, :, 0]))))
    water_cand = (
        (np.abs(hsv[:, :, 0].astype(np.int16) - med_h) <= 12)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 1] <= 190)
        & (hsv[:, :, 2] >= 90)
        & (hsv[:, :, 2] <= 185)
    ).astype(np.uint8)
    _num_labels, labels = cv2.connectedComponents(water_cand, connectivity=4)
    border_labels = (
        set(labels[0, :].tolist())
        | set(labels[-1, :].tolist())
        | set(labels[:, 0].tolist())
        | set(labels[:, -1].tolist())
    )
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels)).astype(np.uint8)
    bg_dilated = cv2.dilate(bg_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    fg_mask = np.where(bg_dilated == 0, 255, 0).astype(np.uint8)
    return tpl, tpl_edges, fg_mask


@lru_cache(maxsize=1)
def _load_week_order_entry_template() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray] | None
):
    """加载右侧活动栏「不差钱商人」飞行员帽小哥图标模板、Canny 边缘与去海面背景前景掩码（进程级缓存）。"""
    tpl_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "vision"
        / "activity"
        / "week_order_entry.png"
    )
    if not tpl_path.is_file():
        return None
    tpl = cv2.imread(str(tpl_path))
    if tpl is None or tpl.size == 0:
        return None
    tpl_edges = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 60, 150)

    # 模板外圈为大世界统一蓝海面背景：四边连通剔除海面像素并外扩 1px 去掉蓝边光晕，保留纯人物前景
    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    med_h = int(round(float(np.median(hsv[:4, :, 0]))))
    water_cand = (
        (np.abs(hsv[:, :, 0].astype(np.int16) - med_h) <= 14)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 1] <= 200)
        & (hsv[:, :, 2] >= 80)
        & (hsv[:, :, 2] <= 195)
    ).astype(np.uint8)
    _num_labels, labels = cv2.connectedComponents(water_cand, connectivity=4)
    border_labels = (
        set(labels[0, :].tolist())
        | set(labels[-1, :].tolist())
        | set(labels[:, 0].tolist())
        | set(labels[:, -1].tolist())
    )
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels)).astype(np.uint8)
    bg_dilated = cv2.dilate(bg_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    fg_mask = np.where(bg_dilated == 0, 255, 0).astype(np.uint8)
    return tpl, tpl_edges, fg_mask


_WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS: tuple[str, ...] = (
    "商城",
    "首充",
    "礼包",
    "充值",
    "特惠",
    "钻石",
    "VIP",
    "周活动",
    "月卡",
    "基金",
    "战令",
)


SHORTAGE_MODAL_TITLE_ROI: tuple[int, int, int, int] = (290, 390, 605, 470)
RED_BACK_BUTTON_ROI: tuple[int, int, int, int] = (20, 1515, 130, 1615)

# 博物馆「组建小队」时长单选强上下文证明 ROI 与圆钮坐标（894×1674 基准，实机 10_form_team_modal.png 标定）
MUSEUM_FORM_TEAM_TITLE_ROI: tuple[int, int, int, int] = (240, 265, 650, 385)
MUSEUM_FORM_TEAM_DURATION_ROI: tuple[int, int, int, int] = (120, 1215, 760, 1300)
MUSEUM_FORM_TEAM_START_BTN_ROI: tuple[int, int, int, int] = (280, 1285, 620, 1430)
MUSEUM_FORM_TEAM_DURATION_PTS: dict[int, tuple[float, float]] = {
    1: (174.0, 1254.0),
    2: (378.0, 1254.0),
    3: (583.0, 1254.0),
}
_MUSEUM_DURATION_PAID_KEYWORDS: tuple[str, ...] = (
    "购买",
    "钻石",
    "💎",
    "充值",
    "加速",
    "VIP",
    "所需产品不足",
)

# 视觉管线世界安全上下文判定涉及的全部 OCR ROI（roi_name -> 矩形），供离线 OCR 转录复用
WORLD_SAFETY_OCR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "shortage_modal_title": SHORTAGE_MODAL_TITLE_ROI,
    **WORLD_CONTEXT_OCR_ROIS,
}


# ---------------------------------------------------------------------------
# 领域色彩与数值辅助函数
# ---------------------------------------------------------------------------


def parse_fraction(text: str) -> tuple[int, int] | None:
    """解析 `<拥有>/<需求>` 分数对，如 `'45/2'` -> `(45, 2)`。"""
    m = re.search(r"(\d+)\s*/\s*(\d+)", text.replace(" ", ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def has_red_numerator(roi_bgr: np.ndarray) -> bool:
    """检测 `<拥有>/<需求>` 左侧分子区域是否渲染为缺货鲜红色。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return False
    _, w = roi_bgr.shape[:2]
    left = roi_bgr[:, : max(1, int(w * 0.6))]
    hsv = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    red_px = int(cv2.countNonZero(cv2.bitwise_or(m1, m2)))
    return red_px >= 18


def green_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """统计局部 ROI 内亮绿色像素占比（用于满足TA绿按钮、绿勾与货箱绿字准入）。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 90, 110]), np.array([85, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(roi_bgr.shape[0] * roi_bgr.shape[1])


def blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """统计局部 ROI 内亮蓝色像素占比（用于获取物品/生产按钮区分）。"""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([92, 90, 110]), np.array([125, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(roi_bgr.shape[0] * roi_bgr.shape[1])


def has_red_back_btn(frame_ref: np.ndarray) -> bool:
    """校验左下角是否存在红色返回箭头（防止把子面板误判为基地主界面或误入闯关页）。"""
    roi = crop_ref(frame_ref, *RED_BACK_BUTTON_ROI)
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    ratio = float(cv2.countNonZero(cv2.bitwise_or(m1, m2))) / float(
        roi.shape[0] * roi.shape[1]
    )
    return ratio > 0.12


# ---------------------------------------------------------------------------
# 内缩中心核掩码多尺度模板匹配
# ---------------------------------------------------------------------------


def make_core_circle_mask(h: int, w: int, shrink_ratio: float = 0.72) -> np.ndarray:
    """生成内缩圆形中心核掩码，剔除跨面板槽位外框色、圆角与右下角数字角标干扰。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    r = max(4, int(min(w, h) * 0.5 * shrink_ratio))
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def match_template_multiscale_core(
    scene_bgr: np.ndarray,
    tmpl_bgr: np.ndarray,
    scales: Sequence[float] = (0.90, 0.95, 1.0, 1.05, 1.10),
    *,
    coarse_factor: float = 0.5,
    shrink_ratio: float = 0.72,
) -> dict[str, Any]:
    """带内缩中心核掩码的粗到精多尺度 TM_SQDIFF_NORMED 匹配。"""
    t0 = time.perf_counter()
    sh, sw = scene_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh == 0 or sw == 0 or th == 0 or tw == 0:
        return {
            "sqdiff": 1.0,
            "similarity": 0.0,
            "scale": 1.0,
            "center": (0, 0),
            "bbox": (0, 0, 0, 0),
            "elapsed_ms": 0.0,
        }

    use_coarse = 0.0 < coarse_factor < 1.0 and min(sh, sw) >= 160
    if use_coarse:
        scene_search = cv2.resize(
            scene_bgr,
            (max(1, int(sw * coarse_factor)), max(1, int(sh * coarse_factor))),
            interpolation=cv2.INTER_AREA,
        )
        eff_coarse = coarse_factor
    else:
        scene_search = scene_bgr
        eff_coarse = 1.0

    best_coarse: tuple[float, float, int, int, int, int] = (1.0, 1.0, 0, 0, tw, th)
    found_any = False

    for sc in scales:
        sc_f = float(sc)
        rtw = max(8, int(round(tw * sc_f * eff_coarse)))
        rth = max(8, int(round(th * sc_f * eff_coarse)))
        if rtw > scene_search.shape[1] or rth > scene_search.shape[0]:
            continue
        interp = cv2.INTER_AREA if (sc_f * eff_coarse) <= 1.0 else cv2.INTER_LINEAR
        rt = cv2.resize(tmpl_bgr, (rtw, rth), interpolation=interp)
        rm = make_core_circle_mask(rth, rtw, shrink_ratio=shrink_ratio)
        res = cv2.matchTemplate(scene_search, rt, cv2.TM_SQDIFF_NORMED, mask=rm)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        val = float(min_val)
        if not found_any or val < best_coarse[0]:
            found_any = True
            best_coarse = (val, sc_f, int(min_loc[0]), int(min_loc[1]), rtw, rth)

    if not found_any:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sqdiff": 1.0,
            "similarity": 0.0,
            "scale": float(scales[0]) if scales else 1.0,
            "center": (0, 0),
            "bbox": (0, 0, 0, 0),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    score, best_sc, cx_s, cy_s, rtw_s, rth_s = best_coarse
    if use_coarse:
        fx = int(round(cx_s / eff_coarse))
        fy = int(round(cy_s / eff_coarse))
        rtw_f = max(8, int(round(tw * best_sc)))
        rth_f = max(8, int(round(th * best_sc)))
        pad = 24
        rx1 = max(0, fx - pad)
        ry1 = max(0, fy - pad)
        rx2 = min(sw, fx + rtw_f + pad)
        ry2 = min(sh, fy + rth_f + pad)
        patch = scene_bgr[ry1:ry2, rx1:rx2]
        if patch.shape[0] >= rth_f and patch.shape[1] >= rtw_f:
            interp_f = cv2.INTER_AREA if best_sc <= 1.0 else cv2.INTER_LINEAR
            rt_f = cv2.resize(tmpl_bgr, (rtw_f, rth_f), interpolation=interp_f)
            rm_f = make_core_circle_mask(rth_f, rtw_f, shrink_ratio=shrink_ratio)
            res_f = cv2.matchTemplate(patch, rt_f, cv2.TM_SQDIFF_NORMED, mask=rm_f)
            res_f = np.nan_to_num(res_f, nan=1.0, posinf=1.0, neginf=1.0)
            min_val, _, min_loc, _ = cv2.minMaxLoc(res_f)
            bx1 = rx1 + int(min_loc[0])
            by1 = ry1 + int(min_loc[1])
            score = float(min_val)
        else:
            bx1, by1 = fx, fy
    else:
        bx1, by1, rtw_f, rth_f = cx_s, cy_s, rtw_s, rth_s

    bx2 = min(sw, bx1 + rtw_f)
    by2 = min(sh, by1 + rth_f)
    out_x = bx1 + rtw_f // 2
    out_y = by1 + rth_f // 2
    similarity = max(0.0, min(1.0, 1.0 - score))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sqdiff": round(score, 4),
        "similarity": round(similarity, 4),
        "scale": best_sc,
        "center": (int(out_x), int(out_y)),
        "bbox": (int(bx1), int(by1), int(bx2), int(by2)),
        "elapsed_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# 外海动态漂浮物检测与时空冷却去重
# ---------------------------------------------------------------------------


class CooldownTracker:
    """带漂移速度补偿的时空冷却去重表（默认 R=56px, TTL=3.0s）。"""

    def __init__(
        self,
        *,
        radius_px: float = 56.0,
        ttl_sec: float = 3.0,
        clock: RuntimeClock | None = None,
    ) -> None:
        self.radius_px = float(radius_px)
        self.ttl_sec = float(ttl_sec)
        self._clock = clock
        self._records: list[tuple[float, float, float, float, float]] = []

    def _now(self, now: float | None = None) -> float:
        if now is not None:
            return float(now)
        if self._clock is not None:
            return float(self._clock.monotonic())
        return time.monotonic()

    def is_cooled_down(self, x: float, y: float, now: float | None = None) -> bool:
        t = self._now(now)
        self._records = [r for r in self._records if (t - r[4]) <= self.ttl_sec]
        for rx, ry, vx, vy, ts in self._records:
            dt = max(0.0, t - ts)
            px = rx + vx * dt
            py = ry + vy * dt
            if math.hypot(x - px, y - py) < self.radius_px:
                return True
        return False

    def record(
        self,
        x: float,
        y: float,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
        now: float | None = None,
    ) -> None:
        t = self._now(now)
        self._records.append((float(x), float(y), float(vx), float(vy), t))

    def clear(self) -> None:
        self._records.clear()


class FloaterDetector:
    """外海动态漂浮物两阶段检测器（静态安全带多边形 + HSV 反向海色剔除 + 原图描边/波纹复核 + NMS）。"""

    def __init__(
        self,
        *,
        calibration: VisionCalibration,
        anchor: str = "open_sea",
        erode_px: int | None = None,
    ) -> None:
        self.calibration = calibration
        self.anchor = anchor
        self.raw_mask, self.safe_mask = calibration.build_sea_mask(
            anchor=anchor, erode_px=erode_px
        )

    def detect(self, frame_ref: np.ndarray) -> tuple[list[FloaterDetection], float]:
        t0 = time.perf_counter()
        if frame_ref.shape[:2] != (REF_WIN_H, REF_WIN_W):
            raise ValueError(
                f"FloaterDetector requires normalized {REF_WIN_W}x{REF_WIN_H} frame, got {frame_ref.shape[:2]}"
            )

        hsv = cv2.cvtColor(frame_ref, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)

        # 阶段 1：窄带剔除纯蓝海水 (H≈106, S≈150, V≈198) 与水下冷蓝暗影 (H≈107, S∈[105,165], V∈[135,212])
        sea_or_shadow = (
            (h_ch >= 101)
            & (h_ch <= 112)
            & (s_ch >= 95)
            & (s_ch <= 168)
            & (v_ch >= 130)
            & (v_ch <= 214)
        )
        fg = (~sea_or_shadow) & (self.raw_mask > 0)
        fg_u8 = fg.astype(np.uint8) * 255

        fg_u8 = cv2.morphologyEx(
            fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        fg_u8 = cv2.morphologyEx(
            fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(
            fg_u8, connectivity=8
        )

        boxes: list[list[int]] = []
        scores: list[float] = []
        meta: list[tuple[int, int, int, float, float]] = []

        for idx in range(1, num_labels):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cx = int(round(centroids[idx][0]))
            cy = int(round(centroids[idx][1]))

            if area < 220 or area > 28000:
                continue
            if w < 18 or h < 18 or w > 280 or h > 260:
                continue
            aspect = max(w / max(1, h), h / max(1, w))
            if aspect > 4.0:
                continue
            if not (0 <= cy < REF_WIN_H and 0 <= cx < REF_WIN_W):
                continue
            # 质心必须落入 20px 内缩安全点击掩码，且绝不落入 9 类付费硬黑名单
            if self.safe_mask[cy, cx] == 0:
                continue
            if self.calibration.check_forbidden_click(cx, cy) is not None:
                continue

            # 阶段 2：回原图复核——紧致框(pad=2)检卡通黑描边与异色本体，防止邻近白浪花借用旁物黑边误报；
            # 外扩框(pad=14)检底部浅白波纹环
            tight_pad = 2
            tx1, ty1 = max(0, x - tight_pad), max(0, y - tight_pad)
            tx2, ty2 = (
                min(REF_WIN_W, x + w + tight_pad),
                min(REF_WIN_H, y + h + tight_pad),
            )
            tight_hsv = hsv[ty1:ty2, tx1:tx2]
            tight_h = tight_hsv[:, :, 0]
            tight_s = tight_hsv[:, :, 1]
            tight_v = tight_hsv[:, :, 2]

            dark_outline_ratio = float(np.mean(tight_v < 105))
            non_sea_color = (
                ((tight_h < 98) | (tight_h > 116)) & (tight_s > 35) & (tight_v > 70)
            ) | ((tight_s > 175) & (tight_v > 75))
            color_ratio = float(np.mean(non_sea_color))
            sat_p90 = float(np.percentile(tight_s, 90))

            ripple_pad = 14
            px1, py1 = max(0, x - ripple_pad), max(0, y - ripple_pad)
            px2, py2 = (
                min(REF_WIN_W, x + w + ripple_pad),
                min(REF_WIN_H, y + h + ripple_pad),
            )
            patch_hsv = hsv[py1:py2, px1:px2]
            white_ripple = (patch_hsv[:, :, 1] < 65) & (patch_hsv[:, :, 2] > 210)
            ripple_ratio = float(np.mean(white_ripple))

            # 纯白孤立浪花 dark_outline_ratio == 0.0，借此精准过滤
            if dark_outline_ratio < 0.006:
                continue
            if color_ratio < 0.02 and ripple_ratio < 0.03:
                continue

            score = min(
                1.0, dark_outline_ratio * 4.0 + color_ratio * 2.5 + ripple_ratio * 2.0
            )
            boxes.append([x, y, w, h])
            scores.append(float(score))
            meta.append((cx, cy, area, ripple_ratio, sat_p90))

        detections: list[FloaterDetection] = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(
                boxes, scores, score_threshold=0.18, nms_threshold=0.35
            )
            if len(keep) > 0:
                for k in np.array(keep).flatten():
                    idx_k = int(k)
                    x, y, w, h = boxes[idx_k]
                    cx, cy, area, ripple_ratio, sat_p90 = meta[idx_k]
                    detections.append(
                        FloaterDetection(
                            cx=cx,
                            cy=cy,
                            bbox=(x, y, x + w, y + h),
                            area=area,
                            score=round(scores[idx_k], 3),
                            ripple_ratio=round(ripple_ratio, 3),
                            sat_p90=round(sat_p90, 1),
                        )
                    )
        detections.sort(key=lambda d: d.score, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detections, elapsed_ms


# ---------------------------------------------------------------------------
# VisionPipeline 统一 OpenCV 混合实现
# ---------------------------------------------------------------------------


class OpenCVVisionPipeline(WorldSafetyContextMixin, HomelandSafetyContextMixin):
    """实现 VisionPipeline Protocol 的零 PyObjC 混合 OpenCV 视觉识别管线（含世界/海图与家园工坊强上下文证明签发）。"""

    def __init__(
        self,
        *,
        template_store: VisionTemplateStore | None = None,
        ocr_backend: OcrBackend | None = None,
        clock: RuntimeClock | None = None,
        floater_cooldown_radius_px: float = 56.0,
        floater_cooldown_ttl_s: float = 3.0,
        hazard_board: LayerAHazardBoard | None = None,
    ) -> None:
        self.template_store = (
            template_store if template_store is not None else VisionTemplateStore()
        )
        self.ocr_backend = ocr_backend
        self._clock = clock
        self._hazard_board = hazard_board
        self._floater_cooldown = CooldownTracker(
            radius_px=floater_cooldown_radius_px,
            ttl_sec=floater_cooldown_ttl_s,
            clock=clock,
        )
        self._floater_detectors: dict[str, FloaterDetector] = {}
        self._badge_masked_template_cache: dict[
            int, tuple[np.ndarray, np.ndarray, float, int, int, int]
        ] = {}
        self._recent_frame_ocr_cache: list[
            tuple[
                np.ndarray,
                str | None,
                int,
                dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]],
            ]
        ] = []

    def get_frame_ocr_cache(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str | None = None,
        max_frames: int = 4,
    ) -> dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] | None:
        """维护最近 N 帧的同帧只读 ROI OCR 缓存（保留帧强引用防 id 复用碰撞）。

        严格遵守测试兼容铁律：当 `ocr_backend` 挂载可编程回调（`_resolver`）时跳过缓存；
        当测试 stub 重新 `register(...)` 变更标注数据时通过 `_mutation_seq` 自动失效旧缓存。
        """
        if (
            self.ocr_backend is not None
            and getattr(self.ocr_backend, "_resolver", None) is not None
        ):
            return None
        ocr_seq = (
            int(getattr(self.ocr_backend, "_mutation_seq", 0))
            if self.ocr_backend is not None
            else 0
        )
        for cached_arr, cached_fid, cached_seq, roi_map in self._recent_frame_ocr_cache:
            if (
                cached_arr is frame_ref
                and cached_fid == frame_id
                and cached_seq == ocr_seq
            ):
                return roi_map
        roi_map: dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] = {}
        self._recent_frame_ocr_cache.append((frame_ref, frame_id, ocr_seq, roi_map))
        limit = max(1, int(max_frames))
        if len(self._recent_frame_ocr_cache) > limit:
            del self._recent_frame_ocr_cache[0]
        return roi_map

    @property
    def calibration(self) -> VisionCalibration:
        return self.template_store.calibration

    def _get_badge_masked_template_stats(
        self, tpl: np.ndarray
    ) -> tuple[np.ndarray, float, int, int, int]:
        th, tw = tpl.shape[:2]
        key = id(tpl)
        cached = self._badge_masked_template_cache.get(key)
        if cached is not None and cached[0] is tpl:
            return cached[1:]

        bh = int(th * 0.42)
        bx = int(tw * 0.58)
        m_bool = np.ones((th, tw), dtype=bool)
        m_bool[0:bh, bx:] = False
        n_pix = int(m_bool.sum())
        t_f = tpl.astype(np.float32)
        t_zero = np.zeros_like(t_f)
        if n_pix > 0:
            for c in range(3):
                ch = t_f[:, :, c]
                mean_c = float(ch[m_bool].mean())
                t_zero[:, :, c] = np.where(m_bool, ch - mean_c, 0.0)
        t_norm_sq = float(np.sum(t_zero * t_zero))
        self._badge_masked_template_cache[key] = (tpl, t_zero, t_norm_sq, bh, bx, n_pix)
        return (t_zero, t_norm_sq, bh, bx, n_pix)

    def _match_badge_masked_ccoeff(
        self, roi_img: np.ndarray, tpl: np.ndarray
    ) -> tuple[float, tuple[int, int]]:
        """右上角 42%×42% 角标遮罩精确 TM_CCOEFF_NORMED（基于 FFT TM_CCORR + 积分图，与 OpenCV 数值等价）。"""
        th, tw = tpl.shape[:2]
        t_zero, t_norm_sq, bh, bx, n_pix = self._get_badge_masked_template_stats(tpl)
        if bh <= 0 or bx >= tw or n_pix <= 0:
            badge_mask = np.full((th, tw), 255, dtype=np.uint8)
            badge_mask[0:bh, bx:] = 0
            masked_res = cv2.matchTemplate(
                roi_img, tpl, cv2.TM_CCOEFF_NORMED, mask=badge_mask
            )
            masked_res = np.nan_to_num(masked_res, nan=0.0, posinf=0.0, neginf=0.0)
            masked_res = np.clip(masked_res, -1.0, 1.0)
            _, masked_val, _, masked_loc = cv2.minMaxLoc(masked_res)
            return float(masked_val), (int(masked_loc[0]), int(masked_loc[1]))

        if t_norm_sq <= 1e-12:
            return 0.0, (0, 0)

        s, sq = cv2.integral2(roi_img)
        oh = roi_img.shape[0] - th + 1
        ow = roi_img.shape[1] - tw + 1
        full_s = s[th:, tw:] - s[:oh, tw:] - s[th:, :ow] + s[:oh, :ow]
        full_sq = sq[th:, tw:] - sq[:oh, tw:] - sq[th:, :ow] + sq[:oh, :ow]
        cut_s = (
            s[bh : bh + oh, tw:]
            - s[:oh, tw:]
            - s[bh : bh + oh, bx : bx + ow]
            + s[:oh, bx : bx + ow]
        )
        cut_sq = (
            sq[bh : bh + oh, tw:]
            - sq[:oh, tw:]
            - sq[bh : bh + oh, bx : bx + ow]
            + sq[:oh, bx : bx + ow]
        )
        ms = (full_s - cut_s).astype(np.float64)
        msq = (full_sq - cut_sq).astype(np.float64)
        var_i = np.sum(msq - (ms * ms) / n_pix, axis=2)
        if not np.any(var_i > 1e-12):
            return 0.0, (0, 0)

        num = cv2.matchTemplate(roi_img.astype(np.float32), t_zero, cv2.TM_CCORR)
        denom = np.sqrt(np.maximum(var_i, 0.0) * t_norm_sq)
        masked_res = np.zeros_like(num, dtype=np.float32)
        valid = denom > 1e-12
        masked_res[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0).astype(
            np.float32
        )
        _, masked_val, _, masked_loc = cv2.minMaxLoc(masked_res)
        return float(masked_val), (int(masked_loc[0]), int(masked_loc[1]))

    def match_ui_anchor(
        self,
        frame_ref: np.ndarray,
        anchor_name: str,
        *,
        threshold: float | None = None,
    ) -> TemplateMatchResult:
        t0 = time.perf_counter()
        anchor = self.template_store.get_ui_anchor(anchor_name)
        eff_threshold = anchor.threshold if threshold is None else float(threshold)
        roi = anchor.roi
        roi_img = crop_ref(frame_ref, roi.x1, roi.y1, roi.x2, roi.y2)
        th, tw = anchor.image_bgr.shape[:2]

        if roi_img.shape[0] < th or roi_img.shape[1] < tw:
            return TemplateMatchResult(
                name=anchor_name,
                matched=False,
                score=0.0,
                threshold=eff_threshold,
                center=roi.center,
                bbox=roi.as_tuple(),
                scale=1.0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if np.all(roi_img == roi_img[0, 0]):
            score = 0.0
            max_loc = (0, 0)
        else:
            res = cv2.matchTemplate(roi_img, anchor.image_bgr, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            score = float(max_val)
            if (
                score < eff_threshold
                and anchor_name in self.template_store.clean_hud_anchor_names
            ):
                # 干净 HUD 快捷入口（装备厂/任务剪贴板/联盟/世界）右上角常动态出现绿对勾/红感叹号角标，
                # 未达阈值时遮罩右上角角标区（高 42% × 宽 42%）复核，兼顾角标抗干扰与弹窗低分拒放行。
                masked_val, masked_loc = self._match_badge_masked_ccoeff(
                    roi_img, anchor.image_bgr
                )
                if masked_val > score:
                    score = masked_val
                    max_loc = masked_loc
        bx1 = roi.x1 + int(max_loc[0])
        by1 = roi.y1 + int(max_loc[1])
        bx2 = bx1 + tw
        by2 = by1 + th
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TemplateMatchResult(
            name=anchor_name,
            matched=score >= eff_threshold,
            score=round(score, 4),
            threshold=eff_threshold,
            center=(bx1 + tw // 2, by1 + th // 2),
            bbox=(bx1, by1, bx2, by2),
            scale=1.0,
            elapsed_ms=round(elapsed_ms, 2),
        )

    def check_clean_hud(self, frame_ref: np.ndarray) -> HudAnchorCheckResult:
        matched: list[str] = []
        missing: list[str] = []
        scores: dict[str, float] = {}

        for anchor_name in self.template_store.clean_hud_anchor_names:
            m = self.match_ui_anchor(frame_ref, anchor_name)
            scores[anchor_name] = m.score
            if m.matched:
                matched.append(anchor_name)
            else:
                missing.append(anchor_name)

        red_back = has_red_back_btn(frame_ref)
        if (
            not red_back
            and "red_back_btn" in self.template_store.list_ui_anchor_names()
        ):
            red_match = self.match_ui_anchor(frame_ref, "red_back_btn")
            scores["red_back_btn"] = red_match.score
            red_back = red_match.matched

        is_clean = len(missing) == 0 and not red_back
        if (
            is_clean
            and self._hazard_board is not None
            and self._hazard_board.snapshot()
        ):
            # 已正向验明回到基地干净主界面：世界/海图场景的 Layer A 在场付费区公告随之失效
            self._hazard_board.publish("clean_hud", ())
        return HudAnchorCheckResult(
            is_clean_hud=is_clean,
            matched_anchors=tuple(matched),
            missing_anchors=tuple(missing),
            has_red_back_button=red_back,
            anchor_scores=scores,
        )

    def issue_modal_control_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        anchor_name: str,
        expected_pt: tuple[float, float] | None = None,
        panel_verified: bool = False,
        evidence_score: float = 0.9,
    ) -> VerifiedAnchorProof | None:
        """基于当前实时帧正向识别签发不可伪造的模态/子面板控件证明（仅覆盖背景 right_shop_and_packs_col）。

        安全守则：
        1. 若当前帧属于基地 clean_hud（右侧商城列裸露可见），一律拒绝签发（返回 None）；
        2. 优先对当前帧执行模板正向匹配，命中则以实时匹配中心坐标签发；
        3. 若模板库无该面板内控件模板或仅凭 OCR 确认活跃模态，且调用方已对该帧正向验明面板上下文，
           同时目标点绝不命中 8 类直接付费禁区，方允许按当前帧签发 ocr_verified_panel 证明。
        """
        if anchor_name not in MODAL_RIGHT_COL_ANCHOR_NAMES:
            return None
        if not str(frame_id or "").strip():
            return None

        # 绝不允许在基地干净 HUD（右侧商城/礼包列裸露）上下文中签发任何背景列穿透证明
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return None

        # 1. 优先尝试当前帧 UI 锚点模板正向匹配
        if anchor_name in self.template_store.list_ui_anchor_names():
            match = self.match_ui_anchor(frame_ref, anchor_name)
            if match.matched:
                cx, cy = float(match.center[0]), float(match.center[1])
                if (
                    self.calibration.check_forbidden_click(
                        cx, cy, exempt_zones=("right_shop_and_packs_col",)
                    )
                    is None
                ):
                    return _issue_verified_anchor_proof(
                        anchor_name=anchor_name,
                        frame_id=str(frame_id),
                        x=cx,
                        y=cy,
                        evidence="template_match",
                        score=float(match.score),
                    )
                return None

        # 2. 非 clean_hud 且已基于当前帧正向校验活跃模态/子面板上下文 -> 仅放行非直接付费坐标
        if panel_verified and expected_pt is not None:
            ex, ey = float(expected_pt[0]), float(expected_pt[1])
            hit_direct = self.calibration.check_forbidden_click(
                ex, ey, exempt_zones=("right_shop_and_packs_col",)
            )
            if hit_direct is not None or hit_direct in DIRECT_PAID_FORBIDDEN_ZONES:
                return None
            return _issue_verified_anchor_proof(
                anchor_name=anchor_name,
                frame_id=str(frame_id),
                x=ex,
                y=ey,
                evidence="ocr_verified_panel",
                score=float(evidence_score),
            )

        return None

    def issue_museum_form_team_duration_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        factor: int,
    ) -> StrongContextProof | None:
        """为博物馆「组建小队」弹窗内时长单选钮（4/8/12小时）签发单帧单次强上下文证明（ADR-0013）。

        安全红线：
        1. 基地 clean_hud 或「所需产品不足」缺货弹窗在场时一律拒签；
        2. 必须同帧正交验明标题「组建小队」、时长行（「4小时/8小时/12小时」）、底部「开始探险」按钮且零付费关键词；
        3. 仅放行目标单选圆钮所落入的 Layer C 禁区（`shortage_modal_buy_diamond`），Layer A 永远绝对拦截。
        """
        fid = str(frame_id or "").strip()
        if not fid or factor not in MUSEUM_FORM_TEAM_DURATION_PTS:
            return None
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return None

        def _compact_text(lines: Sequence[OcrLine]) -> str:
            return re.sub(
                r"\s+",
                "",
                "".join(ln.text for ln in lines if ln.text and ln.text.strip()),
            )

        def _ocr_with_2x_fallback(
            roi: tuple[int, int, int, int],
            roi_name: str,
            matcher: Any,
        ) -> tuple[list[OcrLine], str, str]:
            lines_1x = self.ocr_roi(frame_ref, roi, frame_id=fid, roi_name=roi_name)
            text_1x = _compact_text(lines_1x)
            if matcher(text_1x) or self.ocr_backend is None:
                return lines_1x, text_1x, text_1x
            patch = crop_ref(frame_ref, *roi)
            if patch.size == 0 or float(np.std(patch)) < 3.0:
                return lines_1x, text_1x, text_1x
            up = cv2.resize(patch, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            lines_2x = list(
                self.ocr_backend.recognize(
                    up, frame_id=f"{fid}_{roi_name}_2x", roi_name=f"{roi_name}_2x"
                )
            )
            text_2x = _compact_text(lines_2x)
            raw_both = f"{text_1x} {text_2x}".strip()
            if matcher(text_2x):
                return lines_2x, text_2x, raw_both
            return lines_1x, text_1x, raw_both

        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            title_lines = self.ocr_roi(
                frame_ref,
                MUSEUM_FORM_TEAM_TITLE_ROI,
                frame_id=fid,
                roi_name="museum_form_team_title",
            )
            title_text = _compact_text(title_lines)
            duration_lines, duration_text, duration_all = _ocr_with_2x_fallback(
                MUSEUM_FORM_TEAM_DURATION_ROI,
                "museum_form_team_duration",
                lambda t: any(lbl in t for lbl in ("4小时", "8小时", "12小时")),
            )
            start_lines, start_text, start_all = _ocr_with_2x_fallback(
                MUSEUM_FORM_TEAM_START_BTN_ROI,
                "museum_form_team_start_btn",
                lambda t: "开始探险" in t or "开始探索" in t,
            )
        except RuntimeError:
            return None

        combined = f"{title_text} {duration_all} {start_all}"

        if any(bad in combined for bad in _MUSEUM_DURATION_PAID_KEYWORDS):
            return None
        if not ("组建小队" in title_text or "组队" in title_text):
            return None
        if not ("开始探险" in start_text or "开始探索" in start_text):
            return None

        hours = int(factor) * 4
        target_label = f"{hours}小时"
        has_any_duration = any(
            lbl in duration_text for lbl in ("4小时", "8小时", "12小时")
        )
        if not has_any_duration:
            return None

        tx, ty = MUSEUM_FORM_TEAM_DURATION_PTS[int(factor)]
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"shortage_modal_buy_diamond"}):
            return None

        def _max_conf(lines: Sequence[OcrLine]) -> float:
            confs = [
                float(ln.confidence) for ln in lines if ln.text and ln.text.strip()
            ]
            return round(max(confs), 4) if confs else 0.9

        return _issue_strong_context_proof(
            context_kind="museum_form_team_duration",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "form_team_title": _max_conf(title_lines),
                "duration_row": _max_conf(duration_lines),
                "start_explore_btn": _max_conf(start_lines),
            },
            exempted_zones=exempted,
            action_word=target_label,
        )

    def get_last_treasure_loot_entry_diagnostics(self) -> dict[str, Any]:
        """返回最近一次 `verify_world_treasure_loot_entry` 的诊断快照（供进场失败日志排障）。"""
        diag = getattr(self, "_last_treasure_loot_entry_diag", None)
        return dict(diag) if isinstance(diag, dict) else {}

    def verify_world_treasure_loot_entry(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """正向多锚点识别右侧活动栏内动态位移的「搁浅的货轮」小船图标并签发单帧 `StrongContextProof`。"""
        fid = str(frame_id or f"treasure_loot_entry_{int(time.time() * 1000)}")
        diag: dict[str, Any] = {
            "frame_id": fid,
            "max_b": 0.0,
            "max_m": -1.0,
            "edge_at_m": 0.0,
            "max_e": 0.0,
            "matched_key": "",
            "right_col_ocr": [],
            "reason": "empty_frame",
        }
        self._last_treasure_loot_entry_diag = diag
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        frame_ref = frame_bgr

        # 前置多锚点门禁：严禁在缺货弹窗或非基地/世界主界面签发右侧栏证明
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                diag["reason"] = "shortage_modal"
                return None
            bottom_lines = self._ocr_abs_lines(
                frame_ref,
                (580, 1590, 890, 1674),
                frame_id=fid,
                roi_name="loot_entry_bottom_nav",
            )
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None
        bottom_text = " ".join(ln.text for ln in bottom_lines)
        if not any(tok in bottom_text for tok in ("世界", "基地", "联盟")):
            diag["reason"] = "bottom_nav_missing"
            return None

        loaded = _load_treasure_loot_ship_template()
        if loaded is None:
            diag["reason"] = "template_missing"
            return None
        tpl, tpl_edges, fg_mask = loaded

        # 右侧活动栏有效区（避开顶部商城 y<340 与底部邮件/道具 y>1160）
        rx1, ry1, rx2, ry2 = 760, 340, 894, 1160
        h, w = frame_ref.shape[:2]
        x1, y1, x2, y2 = max(0, rx1), max(0, ry1), min(w, rx2), min(h, ry2)
        roi = frame_ref[y1:y2, x1:x2]
        th, tw = tpl.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            diag["reason"] = "roi_too_small"
            return None

        # RGB 原图 + 前景掩码（剥离 61% 蓝海背景，免疫建筑/帐篷复杂背景）+ 边缘三通道匹配
        roi_edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)
        res_bgr = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        res_masked_raw = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED, mask=fg_mask)
        res_masked = np.where(
            np.isfinite(res_masked_raw) & (res_masked_raw <= 1.001),
            res_masked_raw,
            -1.0,
        )
        res_edge = cv2.matchTemplate(roi_edges, tpl_edges, cv2.TM_CCOEFF_NORMED)
        _min_b, max_b, _ml_b, loc_b = cv2.minMaxLoc(res_bgr)
        _min_m, max_m, _ml_m, loc_m = cv2.minMaxLoc(res_masked)
        _min_e, max_e, _ml_e, loc_e = cv2.minMaxLoc(res_edge)
        edge_at_m = float(res_edge[loc_m[1], loc_m[0]])
        diag["max_b"] = round(float(max_b), 4)
        diag["max_m"] = round(float(max_m), 4)
        diag["edge_at_m"] = round(edge_at_m, 4)
        diag["max_e"] = round(float(max_e), 4)

        best_score: float = 0.0
        tx: float | None = None
        ty: float | None = None
        anchor_key = "treasure_loot_ship_icon"
        if float(max_b) >= float(min_score):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
        elif float(max_m) >= float(min_score) and (
            edge_at_m >= 0.28
            or (
                float(max_m) >= 0.78
                and edge_at_m >= 0.14
                and float(max_b) >= 0.36
                and abs(loc_b[0] - loc_m[0]) <= 4
                and abs(loc_b[1] - loc_m[1]) <= 4
            )
        ):
            # 复杂建筑背景或红点角标压低原图分与边缘分时：
            # 1) 前景掩码 >= min_score 且同位边缘 >= 0.28；或
            # 2) 高置信前景掩码 (>=0.78) + 原图/掩码峰值 <=4px 同位共识 + 弱边缘复核 (>=0.14)
            best_score, best_loc = float(max_m), loc_m
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "treasure_loot_ship_masked"
        elif float(max_e) >= 0.48:
            best_score, best_loc = float(max_e), loc_e
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
        elif (
            float(max_b) >= 0.58
            and float(max_e) >= 0.38
            and abs(loc_b[0] - loc_e[0]) <= 8
            and abs(loc_b[1] - loc_e[1]) <= 8
        ):
            # 图标底部被 `^` 折叠箭头轻度裁切时，RGB 与边缘双通道在 <=8px 内一致命中同一点 -> 确认货轮图标
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "treasure_loot_ship_dual_consensus"
        else:
            # 模板通道未命中时，用右侧活动栏 OCR 兜底定位「搁浅的货轮」（容忍单字缺损/误识，排除倒计时文本）
            try:
                col_lines = self._ocr_abs_lines(
                    frame_ref,
                    (740, 340, 894, 1180),
                    frame_id=fid,
                    roi_name="loot_entry_right_col",
                )
            except RuntimeError:
                col_lines = []
            diag["right_col_ocr"] = [
                str(ln.text or "").strip()
                for ln in col_lines
                if str(ln.text or "").strip()
            ]
            for ln in col_lines:
                compact = "".join(str(ln.text or "").split())
                if (
                    "搁浅的货轮" in compact
                    or "搁浅货轮" in compact
                    or (len(compact) <= 8 and ("货轮" in compact or "搁浅" in compact))
                ):
                    bx1, by1, bx2, _by2 = ln.bbox
                    cx = (bx1 + bx2) * 0.5 if bx2 > bx1 else (bx1 + 40.0)
                    # x>=832 严格避开 material_selectable_pack_use (x2=825)，稳落货轮图标中心带
                    tx = max(832.0, min(868.0, float(cx)))
                    ty = float(by1 - 32.0)
                    best_score = max(0.85, float(ln.confidence or 0.9))
                    anchor_key = "treasure_loot_ocr_label"
                    break

        if tx is None or ty is None:
            diag["reason"] = "no_match"
            return None

        # 不做越界强钳位；仅当真实匹配中心落在右侧活动栏合理带且仅命中 right_shop_and_packs_col 时签发
        if not (785.0 <= tx <= 885.0 and 350.0 <= ty <= 1140.0):
            diag["reason"] = "out_of_bounds"
            return None
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            diag["reason"] = "zone_rejected"
            return None

        diag["matched_key"] = anchor_key
        diag["reason"] = "ok"
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "main_bottom_nav": 1.0,
                anchor_key: round(best_score, 4),
            },
            exempted_zones=exempted,
            action_word="搁浅的货轮",
        )

    def get_last_week_order_entry_diagnostics(self) -> dict[str, Any]:
        """返回最近一次 `verify_activity_week_order_entry` 的诊断快照（供进场失败日志排障）。"""
        diag = getattr(self, "_last_week_order_entry_diag", None)
        return dict(diag) if isinstance(diag, dict) else {}

    def verify_activity_week_order_entry(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """正向多锚点识别右侧活动栏「不差钱商人」入口并签发单帧 `StrongContextProof`。"""
        fid = str(frame_id or f"week_order_entry_{int(time.time() * 1000)}")
        diag: dict[str, Any] = {
            "frame_id": fid,
            "max_b": 0.0,
            "max_m": -1.0,
            "edge_at_m": 0.0,
            "max_e": 0.0,
            "matched_key": "",
            "right_col_ocr": [],
            "reason": "empty_frame",
        }
        self._last_week_order_entry_diag = diag
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        frame_ref = frame_bgr

        # 前置多锚点门禁：严禁在缺货弹窗或非基地/世界主界面签发右侧栏证明
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                diag["reason"] = "shortage_modal"
                return None
            bottom_lines = self._ocr_abs_lines(
                frame_ref,
                (580, 1590, 890, 1674),
                frame_id=fid,
                roi_name="week_order_entry_bottom_nav",
            )
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None
        bottom_text = " ".join(ln.text for ln in bottom_lines)
        if not any(tok in bottom_text for tok in ("世界", "基地", "联盟")):
            diag["reason"] = "bottom_nav_missing"
            return None

        loaded = _load_week_order_entry_template()
        if loaded is None:
            diag["reason"] = "template_missing"
            return None
        tpl, tpl_edges, fg_mask = loaded

        # 右侧活动栏有效区（避开顶部商城 y<340 与底部邮件/道具 y>1160）
        rx1, ry1, rx2, ry2 = 760, 340, 894, 1160
        h, w = frame_ref.shape[:2]
        x1, y1, x2, y2 = max(0, rx1), max(0, ry1), min(w, rx2), min(h, ry2)
        roi = frame_ref[y1:y2, x1:x2]
        th, tw = tpl.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            diag["reason"] = "roi_too_small"
            return None

        # RGB 原图 + 前景掩码（免疫基地复杂建筑背景）+ 边缘三通道匹配
        roi_edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)
        res_bgr = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        res_masked_raw = cv2.matchTemplate(
            roi, tpl, cv2.TM_CCOEFF_NORMED, mask=fg_mask
        )
        res_masked = np.where(
            np.isfinite(res_masked_raw) & (res_masked_raw <= 1.001),
            res_masked_raw,
            -1.0,
        )
        res_edge = cv2.matchTemplate(roi_edges, tpl_edges, cv2.TM_CCOEFF_NORMED)
        _min_b, max_b, _ml_b, loc_b = cv2.minMaxLoc(res_bgr)
        _min_m, max_m, _ml_m, loc_m = cv2.minMaxLoc(res_masked)
        _min_e, max_e, _ml_e, loc_e = cv2.minMaxLoc(res_edge)
        edge_at_m = float(res_edge[loc_m[1], loc_m[0]])
        diag["max_b"] = round(float(max_b), 4)
        diag["max_m"] = round(float(max_m), 4)
        diag["edge_at_m"] = round(edge_at_m, 4)
        diag["max_e"] = round(float(max_e), 4)

        best_score: float = 0.0
        tx: float | None = None
        ty: float | None = None
        anchor_key = "week_order_entry_icon"
        if float(max_b) >= float(min_score):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
        elif float(max_m) >= float(min_score) and (
            edge_at_m >= 0.28
            or (
                float(max_m) >= 0.78
                and edge_at_m >= 0.14
                and float(max_b) >= 0.36
                and abs(loc_b[0] - loc_m[0]) <= 4
                and abs(loc_b[1] - loc_m[1]) <= 4
            )
        ):
            best_score, best_loc = float(max_m), loc_m
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_masked"
        elif float(max_e) >= 0.48:
            best_score, best_loc = float(max_e), loc_e
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_edge"
        elif (
            float(max_b) >= 0.58
            and float(max_e) >= 0.38
            and abs(loc_b[0] - loc_e[0]) <= 8
            and abs(loc_b[1] - loc_e[1]) <= 8
        ):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_dual_consensus"
        else:
            # 模板通道未命中时，用右侧活动栏 OCR 明文「不差钱商人」兜底（严格排除商城/首充/礼包等词）
            try:
                col_lines = self._ocr_abs_lines(
                    frame_ref,
                    (740, 340, 894, 1180),
                    frame_id=fid,
                    roi_name="week_order_entry_right_col",
                )
            except RuntimeError:
                col_lines = []
            diag["right_col_ocr"] = [
                str(ln.text or "").strip()
                for ln in col_lines
                if str(ln.text or "").strip()
            ]
            for ln in col_lines:
                compact = "".join(str(ln.text or "").split())
                if not compact:
                    continue
                if any(
                    bad in compact for bad in _WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS
                ):
                    continue
                if "不差钱商人" in compact or (
                    len(compact) <= 8 and "不差钱" in compact
                ):
                    bx1, by1, bx2, _by2 = ln.bbox
                    cx = (bx1 + bx2) * 0.5 if bx2 > bx1 else (bx1 + 40.0)
                    # x>=832 严格避开 material_selectable_pack_use (x2=825)，稳落入口图标中心带
                    tx = max(832.0, min(868.0, float(cx)))
                    ty = float(by1 - 32.0)
                    best_score = max(0.85, float(ln.confidence or 0.9))
                    anchor_key = "week_order_ocr_label"
                    break

        if tx is None or ty is None:
            diag["reason"] = "no_match"
            return None

        # 严格落位右侧活动栏安全带（tx>=832 避开 material_selectable_pack_use x2=825）且仅豁免 right_shop_and_packs_col
        if not (832.0 <= tx <= 885.0 and 350.0 <= ty <= 1140.0):
            diag["reason"] = "out_of_bounds"
            return None
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            diag["reason"] = "zone_rejected"
            return None

        diag["matched_key"] = anchor_key
        diag["reason"] = "ok"
        return _issue_strong_context_proof(
            context_kind="activity_week_order_entry",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "main_bottom_nav": 1.0,
                anchor_key: round(best_score, 4),
            },
            exempted_zones=exempted,
            action_word="不差钱商人",
        )

    def verify_world_right_col_scroll(
        self,
        frame_bgr: np.ndarray,
        *,
        start_y: float = 980.0,
        end_y: float = 720.0,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        """在右侧活动栏内签发有界上下滚动 `StrongContextProof`（严格避开 trial_sweep_diamond_btn x<=855）。"""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        fid = str(frame_id or f"treasure_loot_scroll_{int(time.time() * 1000)}")
        frame_ref = frame_bgr

        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            bottom_lines = self._ocr_abs_lines(
                frame_ref,
                (580, 1590, 890, 1674),
                frame_id=fid,
                roi_name="right_col_scroll_bottom",
            )
        except RuntimeError:
            return None
        bottom_text = " ".join(ln.text for ln in bottom_lines)
        if not any(tok in bottom_text for tok in ("世界", "基地", "联盟")):
            return None

        # x=838 稳落右侧活动图标正中心（894 宽下图标横跨 x≈795~875）；
        # 起终点选用 y=960/560/720 严格避开 trial_sweep_diamond_btn，确保小游戏 ScrollView 稳定响应上滑
        sx, ex = 838.0, 838.0
        sy = max(420.0, min(1050.0, float(start_y)))
        ey = max(420.0, min(1050.0, float(end_y)))
        ex_start = self._exempted_zones_for_target(sx, sy)
        ex_end = self._exempted_zones_for_target(ex, ey)
        if ex_start is None or ex_end is None:
            return None
        exempted = ex_start | ex_end
        if not exempted.issubset({"right_shop_and_packs_col"}):
            return None

        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=fid,
            x=sx,
            y=sy,
            end_x=ex,
            end_y=ey,
            anchor_scores={"main_bottom_nav": 1.0},
            exempted_zones=exempted,
            action_word="滚动活动栏",
        )

    def verify_world_treasure_loot_list_close(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        """核验「货轮列表」弹窗标题并签发右上角白色 X `(825, 323)` 的 `StrongContextProof`。"""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        fid = str(frame_id or f"treasure_loot_list_close_{int(time.time() * 1000)}")
        frame_ref = frame_bgr
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            title_lines = self._ocr_abs_lines(
                frame_ref,
                (300, 290, 600, 365),
                frame_id=fid,
                roi_name="loot_list_close_title",
            )
        except RuntimeError:
            return None
        title_text = " ".join(ln.text for ln in title_lines)
        if "货轮列表" not in title_text:
            return None

        tx, ty = 825.0, 323.0
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            return None
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={"loot_list_title": 1.0},
            exempted_zones=exempted,
            action_word="关闭货轮列表",
        )

    def _match_rgba_item_multiscale(
        self,
        roi_img: np.ndarray,
        item: Any,
        *,
        scales: Sequence[float],
    ) -> dict[str, Any]:
        """对 4 通道透明底物品模板执行 Alpha 掩码多尺度 `TM_CCOEFF_NORMED` 跨底色匹配。"""
        t0 = time.perf_counter()
        sh, sw = roi_img.shape[:2]
        full_h, full_w = item.image_bgr.shape[:2]
        tbgr = item.tight_bgr if item.tight_bgr is not None else item.image_bgr
        tmask = item.tight_alpha if item.tight_alpha is not None else item.alpha_mask
        fx1, fy1 = getattr(item, "tight_offset", (0, 0))
        th, tw = tbgr.shape[:2]

        cache = getattr(self, "_rgba_scale_cache", None)
        if cache is None:
            cache = {}
            self._rgba_scale_cache = cache

        best_sim = -1.0
        best_scale = float(scales[0]) if scales else 1.0
        best_center = (sw / 2.0, sh / 2.0)
        best_bbox = (0, 0, sw, sh)
        erode_kernel = np.ones((3, 3), np.uint8)

        for sc in scales:
            scf = float(sc)
            nh = max(8, int(round(th * scf)))
            nw = max(8, int(round(tw * scf)))
            if nh > sh or nw > sw:
                continue
            ckey = (id(item), nw, nh)
            cached = cache.get(ckey)
            if cached is None:
                r_bgr = cv2.resize(tbgr, (nw, nh), interpolation=cv2.INTER_AREA)
                r_mask = cv2.resize(tmask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                er = cv2.erode(r_mask, erode_kernel, iterations=1)
                if int(cv2.countNonZero(er)) >= 25:
                    r_mask = er
                if len(cache) >= 2048:
                    cache.clear()
                cache[ckey] = (r_bgr, r_mask)
            else:
                r_bgr, r_mask = cached

            res = cv2.matchTemplate(roi_img, r_bgr, cv2.TM_CCOEFF_NORMED, mask=r_mask)
            finite = np.isfinite(res) & (res <= 1.0001)
            if not bool(finite.any()):
                continue
            masked_res = np.where(finite, res, -1.0)
            _, mx, _, max_loc = cv2.minMaxLoc(masked_res)
            sim = float(min(1.0, mx))
            if sim > best_sim:
                best_sim = sim
                best_scale = scf
                mx_x, mx_y = int(max_loc[0]), int(max_loc[1])
                cx = mx_x - fx1 * scf + (full_w * scf) / 2.0
                cy = mx_y - fy1 * scf + (full_h * scf) / 2.0
                bx1 = int(round(mx_x - fx1 * scf))
                by1 = int(round(mx_y - fy1 * scf))
                bx2 = int(round(bx1 + full_w * scf))
                by2 = int(round(by1 + full_h * scf))
                best_center = (float(cx), float(cy))
                best_bbox = (bx1, by1, bx2, by2)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        clamped_sim = max(0.0, best_sim) if best_sim > 0.0 else 0.0
        return {
            "similarity": clamped_sim,
            "sqdiff": max(0.0, 1.0 - clamped_sim),
            "scale": best_scale,
            "center": best_center,
            "bbox": best_bbox,
            "elapsed_ms": elapsed_ms,
        }

    def match_item_in_roi(
        self,
        frame_ref: np.ndarray,
        item_name: str,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        threshold: float | None = None,
    ) -> ItemMatchResult:
        item = self.template_store.get_item_template(item_name)
        eff_threshold = (
            self.template_store.default_item_similarity_threshold
            if threshold is None
            else float(threshold)
        )
        base_scale = self.calibration.get_panel_scale(
            panel
        ) / self.calibration.get_panel_scale(item.reference_panel)
        rx1, ry1, rx2, ry2 = roi
        roi_img = crop_ref(frame_ref, rx1, ry1, rx2, ry2)

        if item.alpha_mask is not None:
            scales = tuple(round(base_scale * factor, 4) for factor in (0.94, 0.98, 1.0, 1.03, 1.06))
            match = self._match_rgba_item_multiscale(roi_img, item, scales=scales)
        else:
            scales = tuple(round(base_scale * factor, 4) for factor in (0.97, 1.0, 1.03))
            match = match_template_multiscale_core(
                roi_img,
                item.image_bgr,
                scales=scales,
                coarse_factor=1.0,
                shrink_ratio=self.template_store.core_mask_shrink_ratio,
            )
        lx, ly = match["center"]
        bx1, by1, bx2, by2 = match["bbox"]
        sim = float(match["similarity"])
        return ItemMatchResult(
            item_name=item_name,
            matched=sim >= eff_threshold,
            similarity=sim,
            sqdiff=float(match["sqdiff"]),
            scale=float(match["scale"]),
            panel=panel,
            center=(rx1 + lx, ry1 + ly),
            bbox=(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2),
            elapsed_ms=float(match["elapsed_ms"]),
        )

    def identify_item_in_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        candidate_names: Sequence[str] | None = None,
        threshold: float | None = None,
        min_margin: float = 0.0,
    ) -> ItemMatchResult | None:
        candidates = (
            self.template_store.list_item_names()
            if candidate_names is None
            else tuple(candidate_names)
        )
        best: ItemMatchResult | None = None
        second_sim = -1.0
        for name in candidates:
            result = self.match_item_in_roi(
                frame_ref,
                name,
                roi,
                panel=panel,
                threshold=threshold,
            )
            if best is None or result.similarity > best.similarity:
                if best is not None:
                    second_sim = max(second_sim, best.similarity)
                best = result
            else:
                second_sim = max(second_sim, result.similarity)
        if best is None or not best.matched:
            return None
        if min_margin > 0.0 and second_sim >= 0.0 and (best.similarity - second_sim) < min_margin:
            return None
        return best

    def match_bubble(
        self,
        frame_ref: np.ndarray,
        bubble_name: str = "building_bubble",
        *,
        roi: tuple[int, int, int, int] | None = None,
        scales: Sequence[float] | None = None,
        threshold: float | None = None,
    ) -> TemplateMatchResult:
        bubble = self.template_store.get_bubble_template(bubble_name)
        eff_threshold = 0.75 if threshold is None else float(threshold)
        eff_scales = (
            (0.90, 0.95, 1.00, 1.05, 1.10)
            if scales is None
            else tuple(float(s) for s in scales)
        )
        if roi is None:
            rx1, ry1, rx2, ry2 = 0, 0, frame_ref.shape[1], frame_ref.shape[0]
            scene = frame_ref
        else:
            rx1, ry1, rx2, ry2 = roi
            scene = crop_ref(frame_ref, rx1, ry1, rx2, ry2)

        match = match_template_multiscale_core(
            scene,
            bubble.image_bgr,
            scales=eff_scales,
            coarse_factor=0.5,
            shrink_ratio=self.template_store.core_mask_shrink_ratio,
        )
        lx, ly = match["center"]
        bx1, by1, bx2, by2 = match["bbox"]
        sim = float(match["similarity"])
        return TemplateMatchResult(
            name=bubble_name,
            matched=sim >= eff_threshold,
            score=sim,
            threshold=eff_threshold,
            center=(rx1 + lx, ry1 + ly),
            bbox=(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2),
            scale=float(match["scale"]),
            elapsed_ms=float(match["elapsed_ms"]),
        )

    def ocr_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]:
        if self.ocr_backend is None:
            raise RuntimeError("No OcrBackend configured on OpenCVVisionPipeline")
        roi_key = (
            (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
            str(roi_name or ""),
        )
        roi_map = self.get_frame_ocr_cache(frame_ref, frame_id=frame_id)
        if roi_map is not None and roi_key in roi_map:
            return list(roi_map[roi_key])
        roi_img = crop_ref(frame_ref, *roi)
        lines = self.ocr_backend.recognize(
            roi_img,
            frame_id=frame_id,
            roi_name=roi_name,
            roi_bbox=roi,
        )
        if roi_map is not None:
            roi_map[roi_key] = tuple(lines)
        return list(lines)

    def detect_shortage_modal(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> tuple[bool, str]:
        cache_key = (SHORTAGE_MODAL_TITLE_ROI, "shortage_modal_title")
        roi_map = self.get_frame_ocr_cache(frame_ref, frame_id=frame_id)
        if roi_map is not None and cache_key in roi_map:
            lines = list(roi_map[cache_key])
        else:
            lines = self.ocr_roi(
                frame_ref,
                SHORTAGE_MODAL_TITLE_ROI,
                frame_id=frame_id,
                roi_name="shortage_modal_title",
            )
            if roi_map is not None:
                roi_map[cache_key] = tuple(lines)
        joined = "".join(line.text for line in lines)
        triggered = ("所需产品不足" in joined) or ("产品不足" in joined)
        return triggered, joined

    def detect_floaters(
        self,
        frame_ref: np.ndarray,
        *,
        anchor: str = "open_sea",
        apply_cooldown: bool = True,
        include_forbidden_candidates: bool = False,
    ) -> list[FloaterDetection]:
        if anchor == "full_sea":
            detections, _ = detect_full_sea_floaters(
                frame_ref,
                calibration=self.calibration,
                include_forbidden_candidates=include_forbidden_candidates,
            )
        else:
            detector = self._floater_detectors.get(anchor)
            if detector is None:
                detector = FloaterDetector(calibration=self.calibration, anchor=anchor)
                self._floater_detectors[anchor] = detector
            detections, _ = detector.detect(frame_ref)
        if not apply_cooldown:
            return detections
        return [
            d
            for d in detections
            if not self._floater_cooldown.is_cooled_down(d.cx, d.cy)
        ]

    def has_floater_green_check(
        self,
        frame_ref: np.ndarray,
        cx: float,
        cy: float,
    ) -> bool:
        return has_green_checkmark_near(frame_ref, cx, cy)

    def detect_buoy_salvage_button(
        self,
        frame_ref: np.ndarray,
        anchor_cx: float,
        anchor_cy: float,
        *,
        frame_id: str | None = None,
    ) -> tuple[float, float] | None:
        return locate_buoy_salvage_button(
            frame_ref,
            anchor_cx,
            anchor_cy,
            ocr_fn=lambda img, roi: self.ocr_roi(
                img,
                roi,
                frame_id=frame_id,
                roi_name="floater_buoy_salvage_btn",
            ),
        )

    def record_floater_clicked(
        self,
        cx: float,
        cy: float,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> None:
        self._floater_cooldown.record(cx, cy, vx=vx, vy=vy)

    def reset_floater_cooldown(self) -> None:
        """视口平移换屏后清空屏幕坐标点击冷却，避免跨海域同屏坐标被误屏蔽。"""
        self._floater_cooldown.clear()
