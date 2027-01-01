"""基地大地图全海面漂浮物、绿勾标记与白杆浮标「打捞」圆钮视觉感知模块（ADR-0033）。

职责边界：
- 零 PyObjC、零 `backend.engine.*` 依赖，纯 OpenCV/NumPy 离线可测；
- 面向基地大地图「零缩放 + 环海平移」巡航场景，替代旧版写死右下角窄带 `open_sea` 多边形；
- 通过 HUD 禁区剔除、顶部系统跑马灯横幅自动遮蔽、全画布大块基地建筑/浮桥/海兽池连通域隔离、
  目标外圈纯蓝海水环绕度（`sea_ring_ratio`）与已标记绿色圆圈对勾 `✔` 过滤，实现零误点建筑且高召回检出；
- 保留对 10 类付费硬黑名单的只读标注（`forbidden_zone`），使上层巡航器在不放松任何付费黑名单的前提下
  通过微平移将落入黑名单投影区的漂浮物拉入屏幕中央安全区后再点击；
- 提供点击白杆球形浮标后正下方深蓝大圆钮 `👋 打捞` 的视觉+OCR 双重定位接口。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    REF_WIN_H,
    REF_WIN_W,
    VisionCalibration,
)
from backend.vision.ports import FloaterDetection, OcrLine, RuntimeClock

# 屏幕左右极边缘预留宽度：贴边截断半截的漂浮物交给相邻平移停靠点处理
_CANVAS_EDGE_MARGIN_PX = 22

# 顶部系统跑马灯深蓝灰横幅探测带（894×1674 基准坐标系）
_MARQUEE_BAND_Y1 = 290
_MARQUEE_BAND_Y2 = 415
_MARQUEE_BAND_X1 = 140
_MARQUEE_BAND_X2 = 750
_MARQUEE_DARK_ROW_THRESHOLD = 0.55

# 屏幕中央奖励提示条（如「塑料 x1」「铆钉高跟鞋碎片 x1」）探测与遮蔽带
_CENTER_TOAST_BAND_Y1 = 670
_CENTER_TOAST_BAND_Y2 = 785
_CENTER_TOAST_BAND_X1 = 185
_CENTER_TOAST_BAND_X2 = 710
_CENTER_TOAST_MASK_X1 = 165
_CENTER_TOAST_MASK_X2 = 730
_CENTER_TOAST_DARK_V_MAX = 112

# 基地建筑/浮桥/待扩建地块/海兽池大块连通域隔离门槛
_STRUCTURE_CLOSE_KSIZE = 11
_STRUCTURE_MIN_SOLID_PX = 24000
_STRUCTURE_MIN_SPAN_PX = 340
_STRUCTURE_DILATE_KSIZE = 29

# 开放式海兽/远征舰队泊位（黄黑斜条纹浮动警戒绳 + 天蓝色 `⤴` 升级水滴气泡）隔离门槛
_BERTH_ROPE_PAIR_KSIZE = 17
_BERTH_ROPE_CLOSE_KSIZE = 23
_BERTH_ROPE_MIN_AREA = 650
_BERTH_ROPE_MIN_SPAN_PX = 60
_BERTH_ROPE_MIN_YELLOW_PX = 160
_BERTH_ROPE_MIN_NAVY_PX = 140
_BERTH_HULL_DILATE_KSIZE = 141
_BERTH_SINGLE_ROPE_DILATE_KSIZE = 121
_UPGRADE_PIN_MIN_AREA = 1200
_UPGRADE_PIN_MAX_AREA = 7500
_UPGRADE_PIN_MIN_WHITE_PX = 220
_UPGRADE_PIN_BODY_OFFSET_Y = 75
_UPGRADE_PIN_BODY_RADIUS = 170


@dataclass(frozen=True)
class _FloaterCandidate:
    """NMS 前的单条海面漂浮物候选元数据。"""

    cx: int
    cy: int
    area: int
    ripple_ratio: float
    sat_p90: float
    sea_ring_ratio: float
    forbidden_zone: str | None

# 全海面候选漂浮物过滤门槛（经 42 帧实机基地四周外海样本标定）
_MIN_CAND_AREA = 280
_MAX_CAND_AREA = 22000
_MIN_CAND_DIM = 20
_MAX_CAND_W = 280
_MAX_CAND_H = 240
_MAX_ASPECT_RATIO = 4.0
_MIN_SEA_RING_RATIO = 0.45
_MIN_RING_VALID_PX = 100
_MIN_GREEN_CHECK_PX = 85


def _compute_sea_mask(h_ch: np.ndarray, s_ch: np.ndarray, v_ch: np.ndarray) -> np.ndarray:
    """识别基地大地图纯蓝海水与水下冷蓝建筑/沉船/汽车暗影（保留卡通描边与漂浮物本体）。"""
    return (
        (h_ch >= 98)
        & (h_ch <= 116)
        & (s_ch >= 52)
        & (s_ch <= 178)
        & (v_ch >= 84)
        & (v_ch <= 222)
    )


def _compute_green_check_mask(h_ch: np.ndarray, s_ch: np.ndarray, v_ch: np.ndarray) -> np.ndarray:
    """识别已派基地打捞员前往收集的鲜绿色圆圈对勾 `✔` 像素。"""
    return (h_ch >= 34) & (h_ch <= 72) & (s_ch >= 135) & (v_ch >= 150)


def build_full_sea_playfield_mask(
    calibration: VisionCalibration = DEFAULT_CALIBRATION,
    *,
    edge_margin_px: int = _CANVAS_EDGE_MARGIN_PX,
) -> np.ndarray:
    """构建全海面可见作业区掩码（剔除全部 HUD 禁区与画布左右极窄边缘，保留中间海域供检出与微平移）。"""
    mask = np.full((REF_WIN_H, REF_WIN_W), 255, dtype=np.uint8)
    for rect in calibration.hud_exclusion_rects:
        mask[rect.y1 : rect.y2, rect.x1 : rect.x2] = 0
    margin = max(0, int(edge_margin_px))
    if margin > 0:
        mask[:, :margin] = 0
        mask[:, max(0, REF_WIN_W - margin) :] = 0
    return mask


def _exclude_system_marquee(
    play_mask: np.ndarray,
    h_ch: np.ndarray,
    v_ch: np.ndarray,
) -> np.ndarray:
    """动态遮蔽顶部深蓝灰系统跑马灯横幅与屏幕中央深灰奖励提示条，防止图标/文字被误检为漂浮物。"""
    out: np.ndarray | None = None

    band_h = h_ch[_MARQUEE_BAND_Y1:_MARQUEE_BAND_Y2, _MARQUEE_BAND_X1:_MARQUEE_BAND_X2]
    band_v = v_ch[_MARQUEE_BAND_Y1:_MARQUEE_BAND_Y2, _MARQUEE_BAND_X1:_MARQUEE_BAND_X2]
    dark_band = (band_h >= 96) & (band_h <= 128) & (band_v <= 110)
    row_ratio = dark_band.mean(axis=1)
    if bool(np.any(row_ratio > _MARQUEE_DARK_ROW_THRESHOLD)):
        out = play_mask.copy()
        ys = np.where(row_ratio > _MARQUEE_DARK_ROW_THRESHOLD)[0]
        y_top = max(0, _MARQUEE_BAND_Y1 + int(ys[0]) - 8)
        y_bot = min(REF_WIN_H, _MARQUEE_BAND_Y1 + int(ys[-1]) + 10)
        out[y_top:y_bot, :] = 0

    toast_h = h_ch[_CENTER_TOAST_BAND_Y1:_CENTER_TOAST_BAND_Y2, _CENTER_TOAST_BAND_X1:_CENTER_TOAST_BAND_X2]
    toast_v = v_ch[_CENTER_TOAST_BAND_Y1:_CENTER_TOAST_BAND_Y2, _CENTER_TOAST_BAND_X1:_CENTER_TOAST_BAND_X2]
    dark_toast = (toast_h >= 96) & (toast_h <= 128) & (toast_v <= _CENTER_TOAST_DARK_V_MAX)
    toast_row_ratio = dark_toast.mean(axis=1)
    if bool(np.any(toast_row_ratio > _MARQUEE_DARK_ROW_THRESHOLD)):
        if out is None:
            out = play_mask.copy()
        tys = np.where(toast_row_ratio > _MARQUEE_DARK_ROW_THRESHOLD)[0]
        ty_top = max(0, _CENTER_TOAST_BAND_Y1 + int(tys[0]) - 8)
        ty_bot = min(REF_WIN_H, _CENTER_TOAST_BAND_Y1 + int(tys[-1]) + 10)
        out[ty_top:ty_bot, _CENTER_TOAST_MASK_X1:_CENTER_TOAST_MASK_X2] = 0

    return play_mask if out is None else out


def _build_seabeast_berth_exclusion_mask(
    h_ch: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    sea_mask: np.ndarray,
    play_mask: np.ndarray,
    struct_mask: np.ndarray,
) -> np.ndarray:
    """隔离开放式黄黑斜条纹浮动警戒绳海兽/远征舰队泊位走廊，以及天蓝色 `⤴` 升级水滴气泡下方的海兽本体。"""
    berth_mask = np.zeros((REF_WIN_H, REF_WIN_W), dtype=np.uint8)
    open_play = (play_mask > 0) & (struct_mask == 0)

    # 1. 开阔海域中的黄黑斜条纹浮动警戒绳（仅在非建筑掩码区检测，杜绝常规建筑配色误触发）
    yel = ((h_ch >= 20) & (h_ch <= 34) & (s_ch >= 145) & (v_ch >= 170) & open_play).astype(np.uint8)
    navy = (
        (h_ch >= 110) & (h_ch <= 136) & (s_ch >= 50) & (v_ch <= 145) & (~sea_mask) & open_play
    ).astype(np.uint8)
    if bool(np.any(yel)) and bool(np.any(navy)):
        k_pair = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_BERTH_ROPE_PAIR_KSIZE, _BERTH_ROPE_PAIR_KSIZE)
        )
        yb_raw = ((cv2.dilate(yel, k_pair) & navy) | (cv2.dilate(navy, k_pair) & yel)) * 255
        yb_seg = cv2.morphologyEx(
            yb_raw,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (_BERTH_ROPE_CLOSE_KSIZE, _BERTH_ROPE_CLOSE_KSIZE)
            ),
        )
        num_r, labels_r, stats_r, _ = cv2.connectedComponentsWithStats(yb_seg, connectivity=8)
        valid_ropes = np.zeros_like(yb_seg)
        rope_count = 0
        for idx in range(1, num_r):
            area = int(stats_r[idx, cv2.CC_STAT_AREA])
            w = int(stats_r[idx, cv2.CC_STAT_WIDTH])
            hh = int(stats_r[idx, cv2.CC_STAT_HEIGHT])
            if area < _BERTH_ROPE_MIN_AREA or max(w, hh) < _BERTH_ROPE_MIN_SPAN_PX:
                continue
            comp = labels_r == idx
            if (
                int(np.sum(comp & (yel > 0))) >= _BERTH_ROPE_MIN_YELLOW_PX
                and int(np.sum(comp & (navy > 0))) >= _BERTH_ROPE_MIN_NAVY_PX
            ):
                valid_ropes[comp] = 255
                rope_count += 1
        if rope_count >= 2:
            pts = cv2.findNonZero(valid_ropes)
            if pts is not None:
                hull = cv2.convexHull(pts)
                cv2.drawContours(berth_mask, [hull], -1, 255, thickness=cv2.FILLED)
                berth_mask = cv2.dilate(
                    berth_mask,
                    cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (_BERTH_HULL_DILATE_KSIZE, _BERTH_HULL_DILATE_KSIZE)
                    ),
                )
        elif rope_count == 1:
            berth_mask = cv2.dilate(
                valid_ropes,
                cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (_BERTH_SINGLE_ROPE_DILATE_KSIZE, _BERTH_SINGLE_ROPE_DILATE_KSIZE),
                ),
            )

    # 2. 海兽/建筑上方的天蓝色 `⤴` 升级水滴气泡（内部含高亮度白色箭头）
    bpin = (
        (h_ch >= 98) & (h_ch <= 110) & (s_ch >= 155) & (v_ch >= 215) & (play_mask > 0)
    ).astype(np.uint8) * 255
    if bool(np.any(bpin)):
        bpin = cv2.morphologyEx(
            bpin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        )
        num_b, _, stats_b, _ = cv2.connectedComponentsWithStats(bpin, connectivity=8)
        for idx in range(1, num_b):
            area = int(stats_b[idx, cv2.CC_STAT_AREA])
            w = int(stats_b[idx, cv2.CC_STAT_WIDTH])
            hh = int(stats_b[idx, cv2.CC_STAT_HEIGHT])
            x = int(stats_b[idx, cv2.CC_STAT_LEFT])
            y = int(stats_b[idx, cv2.CC_STAT_TOP])
            if not (_UPGRADE_PIN_MIN_AREA <= area <= _UPGRADE_PIN_MAX_AREA):
                continue
            if not (40 <= w <= 115 and 50 <= hh <= 125):
                continue
            white_px = int(
                np.sum((s_ch[y : y + hh, x : x + w] <= 45) & (v_ch[y : y + hh, x : x + w] >= 230))
            )
            if white_px >= _UPGRADE_PIN_MIN_WHITE_PX:
                cx = x + w // 2
                cy_body = min(REF_WIN_H - 1, y + hh + _UPGRADE_PIN_BODY_OFFSET_Y)
                cv2.ellipse(
                    berth_mask,
                    (cx, cy_body),
                    (_UPGRADE_PIN_BODY_RADIUS, _UPGRADE_PIN_BODY_RADIUS),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )
                cv2.rectangle(
                    berth_mask,
                    (max(0, x - 12), max(0, y - 12)),
                    (min(REF_WIN_W - 1, x + w + 12), min(REF_WIN_H - 1, y + hh + 12)),
                    255,
                    -1,
                )

    return berth_mask


def _build_island_structure_exclusion_mask(
    sea_mask: np.ndarray,
    play_mask: np.ndarray | None = None,
) -> np.ndarray:
    """隔离大块基地建筑群、浮桥、待扩建地块与海兽培育池，同时完整保留紧密成群的漂浮物。"""
    fg_all = (~sea_mask).astype(np.uint8) * 255
    fg_all = cv2.morphologyEx(
        fg_all, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    merged = cv2.morphologyEx(
        fg_all,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_STRUCTURE_CLOSE_KSIZE, _STRUCTURE_CLOSE_KSIZE)
        ),
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    struct_mask = np.zeros((REF_WIN_H, REF_WIN_W), dtype=np.uint8)
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if area < _STRUCTURE_MIN_SOLID_PX and not (
            w > _STRUCTURE_MIN_SPAN_PX and hh > _STRUCTURE_MIN_SPAN_PX
        ):
            continue
        solid = int(np.sum((labels == idx) & (fg_all > 0)))
        if solid > _STRUCTURE_MIN_SOLID_PX or (
            w > _STRUCTURE_MIN_SPAN_PX and hh > _STRUCTURE_MIN_SPAN_PX
        ):
            struct_mask[labels == idx] = 255
    if bool(np.any(struct_mask)):
        # 仅在扣除四边 HUD 后的作业区内填充闭合建筑/海兽培育池围栏内部空洞，
        # 杜绝「左岸岛屿 + 顶/右/底 HUD」闭合将整片东岸开阔海面误填为空洞
        hole_src = (
            (struct_mask & play_mask)
            if play_mask is not None and play_mask.shape == struct_mask.shape
            else struct_mask
        )
        contours, _ = cv2.findContours(hole_src, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            filled = np.zeros_like(struct_mask)
            for cnt in contours:
                if cv2.contourArea(cnt) <= 260_000.0:
                    cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
            struct_mask = struct_mask | filled
        struct_mask = cv2.dilate(
            struct_mask,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (_STRUCTURE_DILATE_KSIZE, _STRUCTURE_DILATE_KSIZE)
            ),
        )
    return struct_mask


def has_green_checkmark_near(
    frame_ref: np.ndarray,
    cx: float,
    cy: float,
    *,
    search_radius_x: int = 44,
    search_up: int = 72,
    search_down: int = 28,
    min_green_px: int = _MIN_GREEN_CHECK_PX,
) -> bool:
    """判定指定海面目标正上方及周边是否已出现绿色圆圈对勾 `✔`（已派人打捞标记）。"""
    if frame_ref.shape[:2] != (REF_WIN_H, REF_WIN_W):
        raise ValueError(
            f"Expected normalized {REF_WIN_W}x{REF_WIN_H} frame, got {frame_ref.shape[:2]}"
        )
    x1 = max(0, int(round(cx)) - int(search_radius_x))
    y1 = max(0, int(round(cy)) - int(search_up))
    x2 = min(REF_WIN_W, int(round(cx)) + int(search_radius_x))
    y2 = min(REF_WIN_H, int(round(cy)) + int(search_down))
    if x2 <= x1 or y2 <= y1:
        return False
    patch_hsv = cv2.cvtColor(frame_ref[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(patch_hsv)
    green_px = _compute_green_check_mask(h_ch, s_ch, v_ch)
    return int(np.sum(green_px)) >= int(min_green_px)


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
    """视觉层单一权威海面漂浮物检测器（统一支持 `full_sea` 全海面与多边形锚点模式）。

    所有漂浮物检测均经过同一套核心链路：
    1. 统一纯蓝海水与水下暗影 HSV 反向分割；
    2. 作业区掩码（`full_sea` 动态 HUD/跑马灯/建筑/泊位隔离，或多边形锚点静态安全带）；
    3. 形态学清洗与连通域提取、绿勾已标记过滤、卡通深描边/异色本体/波纹复核；
    4. 10 类付费黑名单只读标注或过滤 + NMS 去重 + 安全优先排序。
    """

    def __init__(
        self,
        *,
        calibration: VisionCalibration = DEFAULT_CALIBRATION,
        anchor: str = "full_sea",
        erode_px: int | None = None,
    ) -> None:
        self.calibration = calibration
        self.anchor = str(anchor)
        self.erode_px = erode_px
        self._is_full_sea = self.anchor == "full_sea"
        if self._is_full_sea:
            self.raw_mask = build_full_sea_playfield_mask(calibration)
            erode = 20 if erode_px is None else max(0, int(erode_px))
            if erode > 0:
                self.safe_mask = cv2.erode(
                    self.raw_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode * 2 + 1, erode * 2 + 1)),
                )
            else:
                self.safe_mask = self.raw_mask.copy()
        else:
            self.raw_mask, self.safe_mask = calibration.build_sea_mask(
                anchor=self.anchor, erode_px=erode_px
            )

    def detect(
        self,
        frame_ref: np.ndarray,
        *,
        include_forbidden_candidates: bool | None = None,
    ) -> tuple[list[FloaterDetection], int]:
        """检测未标记海面漂浮物，返回 `(detections, skipped_green_checked_count)`。"""
        if frame_ref.shape[:2] != (REF_WIN_H, REF_WIN_W):
            raise ValueError(
                f"FloaterDetector requires normalized {REF_WIN_W}x{REF_WIN_H} frame, "
                f"got {frame_ref.shape[:2]}"
            )

        allow_forbidden = (
            self._is_full_sea
            if include_forbidden_candidates is None
            else bool(include_forbidden_candidates)
        )

        hsv = cv2.cvtColor(frame_ref, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        sea = _compute_sea_mask(h_ch, s_ch, v_ch)

        if self._is_full_sea:
            play_mask = _exclude_system_marquee(self.raw_mask, h_ch, v_ch)
            if play_mask is self.raw_mask:
                safe_center_mask = self.safe_mask
            else:
                erode = 20 if self.erode_px is None else max(0, int(self.erode_px))
                safe_center_mask = (
                    cv2.erode(
                        play_mask,
                        cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE, (erode * 2 + 1, erode * 2 + 1)
                        ),
                    )
                    if erode > 0
                    else play_mask
                )
            struct_mask = _build_island_structure_exclusion_mask(sea, play_mask=play_mask)
            berth_mask = _build_seabeast_berth_exclusion_mask(
                h_ch, s_ch, v_ch, sea, play_mask, struct_mask
            )
            struct_mask = struct_mask | berth_mask
        else:
            play_mask = self.raw_mask
            safe_center_mask = self.safe_mask
            struct_mask = None

        green_px = (
            _compute_green_check_mask(h_ch, s_ch, v_ch) & (play_mask > 0)
            if self._is_full_sea
            else None
        )

        fg_play = ((~sea) & (play_mask > 0)).astype(np.uint8) * 255
        fg_play = cv2.morphologyEx(
            fg_play, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        fg_filtered = fg_play & (~struct_mask) if struct_mask is not None else fg_play
        cand_u8 = cv2.morphologyEx(
            fg_filtered,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)

        boxes: list[list[int]] = []
        scores: list[float] = []
        candidates: list[_FloaterCandidate] = []
        skipped_green = 0

        for idx in range(1, num_labels):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            hh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cx = int(round(centroids[idx][0]))
            cy = int(round(centroids[idx][1]))

            if area < _MIN_CAND_AREA or area > _MAX_CAND_AREA:
                continue
            if w < _MIN_CAND_DIM or hh < _MIN_CAND_DIM or w > _MAX_CAND_W or hh > _MAX_CAND_H:
                continue
            if max(w / max(1, hh), hh / max(1, w)) > _MAX_ASPECT_RATIO:
                continue
            if not (0 <= cy < REF_WIN_H and 0 <= cx < REF_WIN_W):
                continue
            if safe_center_mask[cy, cx] == 0:
                continue

            # 跳过正上方已出现绿色对勾 ✔ 的已标记漂浮物（仅 full_sea 巡航模式启用）
            if green_px is not None:
                gx1, gy1 = max(0, cx - 36), max(0, y - 58)
                gx2, gy2 = min(REF_WIN_W, cx + 36), min(REF_WIN_H, y + 26)
                if int(np.sum(green_px[gy1:gy2, gx1:gx2])) >= _MIN_GREEN_CHECK_PX:
                    skipped_green += 1
                    continue

            tx1, ty1 = max(0, x - 2), max(0, y - 2)
            tx2, ty2 = min(REF_WIN_W, x + w + 2), min(REF_WIN_H, y + hh + 2)
            th = h_ch[ty1:ty2, tx1:tx2]
            ts = s_ch[ty1:ty2, tx1:tx2]
            tv = v_ch[ty1:ty2, tx1:tx2]

            # 跳过绿勾圆圈本体连通域（仅 full_sea 巡航模式启用）
            if green_px is not None and float(np.mean(green_px[ty1:ty2, tx1:tx2])) > 0.18:
                skipped_green += 1
                continue

            outline_r = float(np.mean(tv < 145))
            non_sea = (((th < 96) | (th > 118)) & (ts > 35) & (tv > 70)) | ((ts > 180) & (tv > 75))
            color_r = float(np.mean(non_sea))
            bright_body_r = float(np.mean((ts < 52) & (tv > 185)))
            sat_p90 = float(np.percentile(ts, 90))

            rx1, ry1 = max(0, x - 14), max(0, y - 14)
            rx2, ry2 = min(REF_WIN_W, x + w + 14), min(REF_WIN_H, y + hh + 14)
            ripple_r = float(np.mean((s_ch[ry1:ry2, rx1:rx2] < 65) & (v_ch[ry1:ry2, rx1:rx2] > 200)))

            # 外扩海水环带占比：full_sea 模式下要求漂浮物孤立处于海面之中，隔离贴岸建筑碎片
            if self._is_full_sea:
                ox1, oy1 = max(0, x - 28), max(0, y - 28)
                ox2, oy2 = min(REF_WIN_W, x + w + 28), min(REF_WIN_H, y + hh + 28)
                ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
                ix1, iy1 = max(0, x - 4) - ox1, max(0, y - 4) - oy1
                ix2, iy2 = min(REF_WIN_W, x + w + 4) - ox1, min(REF_WIN_H, y + hh + 4) - oy1
                ring_mask[iy1:iy2, ix1:ix2] = False
                valid_ring = ring_mask & (play_mask[oy1:oy2, ox1:ox2] > 0)
                valid_ring_px = int(np.sum(valid_ring))
                if valid_ring_px < _MIN_RING_VALID_PX:
                    continue
                sea_ring_r = float(np.sum(sea[oy1:oy2, ox1:ox2] & valid_ring)) / float(valid_ring_px)
                if sea_ring_r < _MIN_SEA_RING_RATIO:
                    continue
            else:
                sea_ring_r = 1.0

            # 纯白孤立浪花：无深色描边且无异色本体
            if outline_r < 0.015 and color_r < 0.05:
                continue
            # 水下冷蓝鱼影：无异色本体、无浅白波纹环、无亮色漂浮体
            if color_r < 0.025 and ripple_r < 0.045 and bright_body_r < 0.06:
                continue

            forbidden = self.calibration.check_forbidden_click(cx, cy)
            if forbidden is not None and not allow_forbidden:
                continue

            score = min(
                1.0,
                outline_r * 2.5
                + color_r * 2.2
                + ripple_r * 1.8
                + bright_body_r * 1.4
                + sea_ring_r * 0.25,
            )
            boxes.append([x, y, w, hh])
            scores.append(float(score))
            candidates.append(
                _FloaterCandidate(
                    cx=cx,
                    cy=cy,
                    area=area,
                    ripple_ratio=ripple_r,
                    sat_p90=sat_p90,
                    sea_ring_ratio=sea_ring_r,
                    forbidden_zone=forbidden,
                )
            )

        detections: list[FloaterDetection] = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.18, nms_threshold=0.35)
            if len(keep) > 0:
                for k in np.array(keep).flatten():
                    idx_k = int(k)
                    x, y, w, hh = boxes[idx_k]
                    cand = candidates[idx_k]
                    detections.append(
                        FloaterDetection(
                            cx=cand.cx,
                            cy=cand.cy,
                            bbox=(x, y, x + w, y + hh),
                            area=cand.area,
                            score=round(scores[idx_k], 3),
                            ripple_ratio=round(cand.ripple_ratio, 3),
                            sat_p90=round(cand.sat_p90, 1),
                            forbidden_zone=cand.forbidden_zone,
                            sea_ring_ratio=round(cand.sea_ring_ratio, 3),
                        )
                    )

        # 优先排序：直接安全可点目标在前，需微平移目标在后；同组按高分优先
        detections.sort(key=lambda d: (d.forbidden_zone is not None, -d.score))
        return detections, skipped_green


def detect_full_sea_floaters(
    frame_ref: np.ndarray,
    *,
    calibration: VisionCalibration = DEFAULT_CALIBRATION,
    include_forbidden_candidates: bool = True,
) -> tuple[list[FloaterDetection], int]:
    """在全海面作业区内检出孤立未标记漂浮物与白杆浮标（委托单一权威 `FloaterDetector`）。"""
    return FloaterDetector(calibration=calibration, anchor="full_sea").detect(
        frame_ref,
        include_forbidden_candidates=include_forbidden_candidates,
    )


def locate_buoy_salvage_button(
    frame_ref: np.ndarray,
    anchor_cx: float,
    anchor_cy: float,
    *,
    ocr_fn: Callable[[np.ndarray, tuple[int, int, int, int]], Sequence[OcrLine]] | None = None,
) -> tuple[float, float] | None:
    """检测点击白杆球形浮标后在下方弹出的深蓝圆钮 `👋 打捞`，返回圆钮中心基准坐标。

    实机几何：圆钮直径约 100~116px，位于浮标点击点下方 `dy ∈ [+15, +145]`、`dx ∈ [-85, +85]`，
    特征为深蓝暗圆底 + 中部肉色手掌图标 + 底部白字 `打捞`。
    若传入 `ocr_fn`，必须经局部 ROI OCR 正向确认含 `打捞`（或 `打`/`捞` 高置信单字）才放行。
    """
    if frame_ref.shape[:2] != (REF_WIN_H, REF_WIN_W):
        raise ValueError(
            f"Expected normalized {REF_WIN_W}x{REF_WIN_H} frame, got {frame_ref.shape[:2]}"
        )
    rx1 = max(0, int(round(anchor_cx)) - 95)
    ry1 = max(0, int(round(anchor_cy)) + 5)
    rx2 = min(REF_WIN_W, int(round(anchor_cx)) + 95)
    ry2 = min(REF_WIN_H, int(round(anchor_cy)) + 155)
    if rx2 - rx1 < 60 or ry2 - ry1 < 60:
        return None

    patch_hsv = cv2.cvtColor(frame_ref[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(patch_hsv)

    # 深蓝暗圆底 + 中部肉色手掌合并为实心圆钮主体（避免手掌将暗蓝底切分为环状）
    dark_blue = (h_ch >= 96) & (h_ch <= 135) & (s_ch >= 25) & (v_ch <= 115)
    skin_hand = (h_ch >= 6) & (h_ch <= 28) & (s_ch >= 45) & (s_ch <= 195) & (v_ch >= 145)
    disc = (dark_blue | skin_hand).astype(np.uint8) * 255
    disc = cv2.morphologyEx(
        disc, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(disc, connectivity=8)

    best_center: tuple[float, float] | None = None
    best_score = 0.0
    for idx in range(1, num_labels):
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if w < 65 or hh < 65 or w > 165 or hh > 165 or area < 3200:
            continue
        aspect = max(w / max(1, hh), hh / max(1, w))
        if aspect > 1.5:
            continue
        lx = int(stats[idx, cv2.CC_STAT_LEFT])
        ly = int(stats[idx, cv2.CC_STAT_TOP])
        dark_px = int(np.sum(dark_blue[ly : ly + hh, lx : lx + w]))
        skin_px = int(np.sum(skin_hand[ly : ly + hh, lx : lx + w]))
        if dark_px < 1200 or skin_px < 180:
            continue
        cand_score = float(dark_px) + float(skin_px) * 2.0
        if cand_score > best_score:
            best_score = cand_score
            best_center = (float(rx1) + float(centroids[idx][0]), float(ry1) + float(centroids[idx][1]))

    if best_center is None:
        return None

    if ocr_fn is not None:
        bx, by = best_center
        ocr_roi = (
            max(0, int(round(bx)) - 68),
            max(0, int(round(by)) - 15),
            min(REF_WIN_W, int(round(bx)) + 68),
            min(REF_WIN_H, int(round(by)) + 72),
        )
        lines = ocr_fn(frame_ref, ocr_roi)
        joined = "".join(str(line.text or "") for line in lines)
        if "打捞" not in joined:
            return None

    return best_center


def find_open_sea_blank_point(
    frame_ref: np.ndarray,
    *,
    calibration: VisionCalibration = DEFAULT_CALIBRATION,
    search_roi: tuple[int, int, int, int] = (240, 480, 640, 1150),
    min_clearance_px: float = 24.0,
) -> tuple[float, float] | None:
    """在避开 HUD 与 10 类付费黑名单的中央海域内寻找距所有建筑/船只/漂浮物最远的纯海水空白中心点。

    用于误触「拾荒船」或基地建筑弹出世界内选择气泡时 1 步安全消隐；蒙暗全屏弹窗下无纯海水区域自然返回 None。
    """
    if frame_ref.shape[:2] != (REF_WIN_H, REF_WIN_W):
        return None
    x1, y1, x2, y2 = (
        max(0, int(search_roi[0])),
        max(0, int(search_roi[1])),
        min(REF_WIN_W, int(search_roi[2])),
        min(REF_WIN_H, int(search_roi[3])),
    )
    if x2 - x1 < 64 or y2 - y1 < 64:
        return None

    patch_hsv = cv2.cvtColor(frame_ref[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(patch_hsv)
    sea_u8 = _compute_sea_mask(h_ch, s_ch, v_ch).astype(np.uint8) * 255
    # 在距离变换前严格扣除全部 HUD 禁区与 10 类付费硬黑名单，确保返回点距任一禁区均留足 min_clearance_px 余量
    for rect in (*calibration.hud_exclusion_rects, *calibration.forbidden_zones):
        rx1 = max(x1, int(rect.x1)) - x1
        ry1 = max(y1, int(rect.y1)) - y1
        rx2 = min(x2, int(rect.x2)) - x1
        ry2 = min(y2, int(rect.y2)) - y1
        if rx2 > rx1 and ry2 > ry1:
            sea_u8[ry1:ry2, rx1:rx2] = 0
    # 置零 1px 边界，确保 distanceTransform 选出最大连通纯海水区的内部几何中心而非 ROI 边缘点
    sea_u8[0, :] = 0
    sea_u8[-1, :] = 0
    sea_u8[:, 0] = 0
    sea_u8[:, -1] = 0
    dist = cv2.distanceTransform(sea_u8, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)
    if float(max_val) < float(min_clearance_px):
        return None
    px = float(x1 + int(max_loc[0]))
    py = float(y1 + int(max_loc[1]))
    if calibration.check_forbidden_click(px, py) is not None:
        return None
    return (px, py)


__all__ = [
    "CooldownTracker",
    "FloaterDetector",
    "build_full_sea_playfield_mask",
    "detect_full_sea_floaters",
    "find_open_sea_blank_point",
    "has_green_checkmark_near",
    "locate_buoy_salvage_button",
]
