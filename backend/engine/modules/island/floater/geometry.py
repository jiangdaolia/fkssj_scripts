"""外海漂浮物巡航几何常量、运动/静止判别、非漂浮物去重记忆与安全微平移计算。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, check_forbidden_click, crop_ref
from backend.vision.ports import CapturedFrame, FloaterDetection

# ---------------------------------------------------------------------------
# 零缩放环海平移巡航与安全点击几何常量（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

SAFE_CENTER_PT: tuple[float, float] = (447.0, 720.0)
SAFE_DRAG_X_MIN = 230.0
SAFE_DRAG_X_MAX = 645.0
SAFE_DRAG_Y_MIN = 480.0
SAFE_DRAG_Y_MAX = 1160.0

BUOY_BTN_PREDICTED_DY = 72.0
BUOY_BTN_BOTTOM_LIMIT_Y = 1440.0
SAFE_RIGHT_LIMIT_X = 685.0
SAFE_LEFT_LIMIT_X = 145.0
SAFE_TOP_LIMIT_Y = 260.0

MICRO_PAN_MAX_STEP_X = 280.0
MICRO_PAN_MAX_STEP_Y = 340.0
MICRO_PAN_MIN_SHIFT_PX = 35.0
MAX_TARGETS_PER_VIEWPORT = 12
MAX_MICRO_PANS_PER_VIEWPORT = 4

PATROL_STEP_H_PX = 280.0
PATROL_STEP_V_PX = 380.0
PATROL_DRAG_RIGHT: tuple[float, float, float, float] = (590.0, 820.0, 310.0, 820.0)
PATROL_DRAG_LEFT: tuple[float, float, float, float] = (310.0, 820.0, 590.0, 820.0)
PATROL_DRAG_DOWN: tuple[float, float, float, float] = (450.0, 1010.0, 450.0, 630.0)

PATROL_HOME_NORTH_DRAG: tuple[float, float, float, float] = (450.0, 580.0, 450.0, 980.0)
PATROL_HOME_WEST_DRAG: tuple[float, float, float, float] = (280.0, 820.0, 620.0, 820.0)
PATROL_HOME_MAX_STEPS = 10
PATROL_MAX_COLS = 18
PATROL_MAX_ROWS = 20

PATROL_DRAG_DURATION_S = 0.18
PATROL_DRAG_STEPS = 8
PATROL_PAN_SETTLE_S = 0.24
PATROL_HOME_SETTLE_S = 0.22

PATROL_EDGE_MAD_THRESHOLD = 2.55
PATROL_EDGE_CORR_THRESHOLD = 0.70
PATROL_EDGE_CONFIRM_STEPS = 2
PLAYFIELD_BLUR_KSIZE = 21
PLAYFIELD_CORR_MIN_STD = 4.0

SEABEAST_PANEL_KEYWORDS: tuple[str, ...] = (
    "海兽",
    "巨兽",
    "培育",
    "喂养",
    "进化",
    "海域霸主",
    "机械章鱼",
    "铁炮鲨鱼",
    "远征舰队",
    "编组",
    "耐久度",
)
REJECT_WORLD_RADIUS_DEFAULT_PX = 95.0
REJECT_WORLD_RADIUS_PANEL_PX = 140.0
REJECT_WORLD_RADIUS_SEABEAST_PX = 180.0
REJECT_TEMPLATE_MATCH_THRESHOLD = 0.88
REJECT_TEMPLATE_MAX_BGR_MAD = 14.0
REJECT_TEMPLATE_MAX_WORLD_DIST_PX = 640.0
MAX_REJECTED_TEMPLATES = 16
MAX_REJECTED_WORLD_ZONES = 24
EST_LIVE_DRAG_GAIN = 0.72

FLOATER_VERIFY_PATCH_HALF_PX = 45
FLOATER_CHANGE_MAD_THRESHOLD = 3.0
FLOATER_CLICK_POST_SETTLE_S = 0.55
BUOY_CLICK_POST_SETTLE_S = 0.65

PAID_HAZARD_KEYWORDS: tuple[str, ...] = (
    "所需产品不足",
    "购买钻石",
    "钻石购买",
    "消耗钻石",
    "钻石",
    "花费",
    "购买",
    "充值",
    "首充",
    "特权卡",
    "月卡",
    "VIP",
    "¥",
    "￥",
    "建筑皮肤",
    "扩建",
)
REWARD_CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "点击空白区域关闭",
    "点击空白处关闭",
    "获得奖励",
)
FREE_CLAIM_KEYWORDS: tuple[str, ...] = (
    "免费领取",
    "直接领取",
    "立即领取",
    "领取奖励",
    "收下",
)
AD_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "看广告",
    "观看广告",
    "看视频",
    "广告领取",
    "免费翻倍",
    "双倍领取",
)
MODAL_BODY_OCR_ROI: tuple[int, int, int, int] = (90, 260, 804, 1450)


@dataclass(frozen=True)
class PatrolClickConfig:
    """巡航单次点击验真的共享只读上下文（消除多参数簇透传）。"""

    sample_owned_fn: Callable[[TaskExecutionContext, CapturedFrame | None], dict[str, int]]
    prefer_stream: bool
    stream_timeout_s: float
    click_settle_s: float


@dataclass
class SeaPatrolOutcome:
    """单轮基地全海面漂浮物 S 型全覆盖平移打捞汇总。"""

    frames_processed: int = 0
    viewports_visited: int = 0
    rows_swept: int = 0
    floaters_detected: int = 0
    floaters_clicked: int = 0
    buoys_salvaged: int = 0
    ad_floaters_claimed: int = 0
    no_change_attempts: int = 0
    preempted: bool = False
    camera_moved: bool = False
    aborted_reason: str = ""
    evidences: list[ActionEvidence] = field(default_factory=list)


def compute_local_patch_mad(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    cx: float,
    cy: float,
    half_px: int = FLOATER_VERIFY_PATCH_HALF_PX,
) -> float:
    """计算落点周围局部海域 patch 的平均绝对像素差（MAD）。"""
    x1 = max(0, int(round(cx)) - half_px)
    y1 = max(0, int(round(cy)) - half_px)
    x2 = min(REF_WIN_W, int(round(cx)) + half_px)
    y2 = min(REF_WIN_H, int(round(cy)) + half_px)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch_a = crop_ref(frame_a_bgr, x1, y1, x2, y2)
    patch_b = crop_ref(frame_b_bgr, x1, y1, x2, y2)
    if patch_a.size == 0 or patch_b.size == 0 or patch_a.shape != patch_b.shape:
        return 0.0
    return float(np.mean(np.abs(patch_a.astype(np.int16) - patch_b.astype(np.int16))))


def _compute_playfield_motion_metrics(
    frame_a_bgr: np.ndarray, frame_b_bgr: np.ndarray
) -> tuple[float, float]:
    """在避开顶部系统跑马灯与四边 HUD 的中央海面 [160:730, 430:1280] 计算去均值高斯 MAD 与零位移相关系数。"""
    roi_a = crop_ref(frame_a_bgr, 160, 430, 730, 1280)
    roi_b = crop_ref(frame_b_bgr, 160, 430, 730, 1280)
    if roi_a.size == 0 or roi_a.shape != roi_b.shape:
        return (0.0, 1.0)
    ga = cv2.cvtColor(roi_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(roi_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if ga.shape[0] >= PLAYFIELD_BLUR_KSIZE and ga.shape[1] >= PLAYFIELD_BLUR_KSIZE:
        ga = cv2.GaussianBlur(ga, (PLAYFIELD_BLUR_KSIZE, PLAYFIELD_BLUR_KSIZE), 0)
        gb = cv2.GaussianBlur(gb, (PLAYFIELD_BLUR_KSIZE, PLAYFIELD_BLUR_KSIZE), 0)
    za = ga - float(np.mean(ga))
    zb = gb - float(np.mean(gb))
    zm_mad = float(np.mean(np.abs(za - zb)))
    std_a = float(np.std(za))
    std_b = float(np.std(zb))
    if std_a >= PLAYFIELD_CORR_MIN_STD and std_b >= PLAYFIELD_CORR_MIN_STD:
        corr = float(np.mean(za * zb) / (std_a * std_b))
    else:
        corr = 0.0
    return (zm_mad, corr)


def compute_playfield_mad(frame_a_bgr: np.ndarray, frame_b_bgr: np.ndarray) -> float:
    """计算去除跑马灯与四边 HUD 并经去均值低通平滑后的中央海面灰度 MAD，用于判定是否撞边。"""
    zm_mad, _corr = _compute_playfield_motion_metrics(frame_a_bgr, frame_b_bgr)
    return zm_mad


def is_playfield_stationary(
    frame_a_bgr: np.ndarray, frame_b_bgr: np.ndarray
) -> tuple[bool, float, float]:
    """双条件判定画面是否已撞墙静止：去均值 MAD 低于阈值或高纹理零位移相关性高于阈值。"""
    zm_mad, corr = _compute_playfield_motion_metrics(frame_a_bgr, frame_b_bgr)
    stationary = zm_mad < PATROL_EDGE_MAD_THRESHOLD or corr >= PATROL_EDGE_CORR_THRESHOLD
    return (stationary, zm_mad, corr)


class RejectedNonFloaterMemory:
    """本轮巡海有界非漂浮物（海兽/建筑面板）去重记忆：结合外观模板与估算世界坐标防跨行复点。"""

    def __init__(self, *, drag_gain: float = EST_LIVE_DRAG_GAIN) -> None:
        self._drag_gain = max(0.1, float(drag_gain))
        self.cam_x = 0.0
        self.cam_y = 0.0
        self._templates: list[tuple[np.ndarray, int, int, float, float]] = []
        self._world_zones: list[tuple[float, float, float]] = []

    def record_pan(self, drag_dx: float, drag_dy: float) -> None:
        self.cam_x -= self._drag_gain * float(drag_dx)
        self.cam_y -= self._drag_gain * float(drag_dy)

    def record_rejected(
        self,
        frame_bgr: np.ndarray,
        det: FloaterDetection,
        *,
        radius_px: float = REJECT_WORLD_RADIUS_DEFAULT_PX,
    ) -> None:
        wx = self.cam_x + float(det.cx)
        wy = self.cam_y + float(det.cy)
        self._world_zones.append((wx, wy, float(radius_px)))
        if len(self._world_zones) > MAX_REJECTED_WORLD_ZONES:
            del self._world_zones[0]

        bx1, by1, bx2, by2 = det.bbox
        w = max(1, int(bx2) - int(bx1))
        h = max(1, int(by2) - int(by1))
        if 18 <= w <= 260 and 18 <= h <= 260:
            px1 = max(0, int(bx1) - 6)
            py1 = max(0, int(by1) - 6)
            px2 = min(REF_WIN_W, int(bx2) + 6)
            py2 = min(REF_WIN_H, int(by2) + 6)
            patch = crop_ref(frame_bgr, px1, py1, px2, py2)
            if patch.size > 0 and patch.shape[0] >= 18 and patch.shape[1] >= 18:
                self._templates.append((patch.copy(), w, h, wx, wy))
                if len(self._templates) > MAX_REJECTED_TEMPLATES:
                    del self._templates[0]

    def matches(self, frame_bgr: np.ndarray, det: FloaterDetection) -> bool:
        wx = self.cam_x + float(det.cx)
        wy = self.cam_y + float(det.cy)
        for rx, ry, radius in self._world_zones:
            if (wx - rx) ** 2 + (wy - ry) ** 2 <= radius * radius:
                return True
        if not self._templates:
            return False
        bx1, by1, bx2, by2 = det.bbox
        dw = max(1, int(bx2) - int(bx1))
        dh = max(1, int(by2) - int(by1))
        sx1 = max(0, int(bx1) - 14)
        sy1 = max(0, int(by1) - 14)
        sx2 = min(REF_WIN_W, int(bx2) + 14)
        sy2 = min(REF_WIN_H, int(by2) + 14)
        search_bgr = crop_ref(frame_bgr, sx1, sy1, sx2, sy2)
        if search_bgr.size == 0:
            return False
        max_dist_sq = REJECT_TEMPLATE_MAX_WORLD_DIST_PX * REJECT_TEMPLATE_MAX_WORLD_DIST_PX
        for tpl, tw, th, tx, ty in self._templates:
            if (wx - tx) ** 2 + (wy - ty) ** 2 > max_dist_sq:
                continue
            if not (0.65 <= dw / tw <= 1.55 and 0.65 <= dh / th <= 1.55):
                continue
            if search_bgr.shape[0] < tpl.shape[0] or search_bgr.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(search_bgr, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) < REJECT_TEMPLATE_MATCH_THRESHOLD:
                continue
            mx, my = int(max_loc[0]), int(max_loc[1])
            matched_crop = search_bgr[my : my + tpl.shape[0], mx : mx + tpl.shape[1]]
            if matched_crop.shape == tpl.shape:
                if tpl.shape[0] > 16 and tpl.shape[1] > 16:
                    inner_a = matched_crop[6:-6, 6:-6]
                    inner_b = tpl[6:-6, 6:-6]
                else:
                    inner_a, inner_b = matched_crop, tpl
                bgr_mad = float(
                    np.mean(np.abs(inner_a.astype(np.int16) - inner_b.astype(np.int16)))
                )
                if bgr_mad <= REJECT_TEMPLATE_MAX_BGR_MAD:
                    return True
        return False


def needs_micro_pan_for_target(
    cx: float,
    cy: float,
    *,
    forbidden_zone: str | None = None,
) -> bool:
    """判断该目标是否应先微平移至屏幕中央安全区再点击（零放松 10 类付费硬黑名单）。"""
    if forbidden_zone is not None:
        return True
    if check_forbidden_click(cx, cy) is not None:
        return True
    if check_forbidden_click(cx, cy + BUOY_BTN_PREDICTED_DY) is not None:
        return True
    if cy + 115.0 >= BUOY_BTN_BOTTOM_LIMIT_Y:
        return True
    if cx >= SAFE_RIGHT_LIMIT_X or cx <= SAFE_LEFT_LIMIT_X or cy <= SAFE_TOP_LIMIT_Y:
        return True
    return False


def build_safe_drag_for_delta(
    dx: float, dy: float
) -> tuple[float, float, float, float] | None:
    """将期望手指位移 `(dx, dy)` 裁剪并居中映射到安全拖拽盒内（显式校验起终点零命中 10 类付费黑名单）。"""
    cdx = max(-MICRO_PAN_MAX_STEP_X, min(MICRO_PAN_MAX_STEP_X, float(dx)))
    cdy = max(-MICRO_PAN_MAX_STEP_Y, min(MICRO_PAN_MAX_STEP_Y, float(dy)))
    if abs(cdx) < 20.0 and abs(cdy) < 20.0:
        return None
    mid_x = 0.5 * (SAFE_DRAG_X_MIN + SAFE_DRAG_X_MAX)
    mid_y = 0.5 * (SAFE_DRAG_Y_MIN + SAFE_DRAG_Y_MAX)
    x1 = round(max(SAFE_DRAG_X_MIN, min(SAFE_DRAG_X_MAX, mid_x - 0.5 * cdx)), 1)
    y1 = round(max(SAFE_DRAG_Y_MIN, min(SAFE_DRAG_Y_MAX, mid_y - 0.5 * cdy)), 1)
    x2 = round(max(SAFE_DRAG_X_MIN, min(SAFE_DRAG_X_MAX, x1 + cdx)), 1)
    y2 = round(max(SAFE_DRAG_Y_MIN, min(SAFE_DRAG_Y_MAX, y1 + cdy)), 1)
    if abs(x2 - x1) < 20.0 and abs(y2 - y1) < 20.0:
        return None
    if check_forbidden_click(x1, y1) is not None or check_forbidden_click(x2, y2) is not None:
        return None
    return (x1, y1, x2, y2)


def compute_micro_pan_drag(
    cx: float,
    cy: float,
    *,
    target_center: tuple[float, float] = SAFE_CENTER_PT,
) -> tuple[float, float, float, float] | None:
    """计算将画面目标 `(cx, cy)` 沿单一正交主轴拖向屏幕中央安全区的安全拖拽坐标（防贴墙单轴截断耦合）。"""
    dx = max(
        -MICRO_PAN_MAX_STEP_X,
        min(MICRO_PAN_MAX_STEP_X, float(target_center[0]) - float(cx)),
    )
    dy = max(
        -MICRO_PAN_MAX_STEP_Y,
        min(MICRO_PAN_MAX_STEP_Y, float(target_center[1]) - float(cy)),
    )
    if abs(dx) < MICRO_PAN_MIN_SHIFT_PX and abs(dy) < MICRO_PAN_MIN_SHIFT_PX:
        return None
    if abs(dy) >= abs(dx):
        return build_safe_drag_for_delta(0.0, dy)
    return build_safe_drag_for_delta(dx, 0.0)


__all__ = [
    "AD_TRIGGER_KEYWORDS",
    "BUOY_BTN_BOTTOM_LIMIT_Y",
    "BUOY_BTN_PREDICTED_DY",
    "BUOY_CLICK_POST_SETTLE_S",
    "EST_LIVE_DRAG_GAIN",
    "FLOATER_CHANGE_MAD_THRESHOLD",
    "FLOATER_CLICK_POST_SETTLE_S",
    "FLOATER_VERIFY_PATCH_HALF_PX",
    "FREE_CLAIM_KEYWORDS",
    "MAX_MICRO_PANS_PER_VIEWPORT",
    "MAX_REJECTED_TEMPLATES",
    "MAX_REJECTED_WORLD_ZONES",
    "MAX_TARGETS_PER_VIEWPORT",
    "MICRO_PAN_MAX_STEP_X",
    "MICRO_PAN_MAX_STEP_Y",
    "MICRO_PAN_MIN_SHIFT_PX",
    "MODAL_BODY_OCR_ROI",
    "PAID_HAZARD_KEYWORDS",
    "PATROL_DRAG_DOWN",
    "PATROL_DRAG_DURATION_S",
    "PATROL_DRAG_LEFT",
    "PATROL_DRAG_RIGHT",
    "PATROL_DRAG_STEPS",
    "PATROL_EDGE_CONFIRM_STEPS",
    "PATROL_EDGE_CORR_THRESHOLD",
    "PATROL_EDGE_MAD_THRESHOLD",
    "PATROL_HOME_MAX_STEPS",
    "PATROL_HOME_NORTH_DRAG",
    "PATROL_HOME_SETTLE_S",
    "PATROL_HOME_WEST_DRAG",
    "PATROL_MAX_COLS",
    "PATROL_MAX_ROWS",
    "PATROL_PAN_SETTLE_S",
    "PATROL_STEP_H_PX",
    "PATROL_STEP_V_PX",
    "PLAYFIELD_BLUR_KSIZE",
    "PLAYFIELD_CORR_MIN_STD",
    "PatrolClickConfig",
    "REJECT_TEMPLATE_MATCH_THRESHOLD",
    "REJECT_TEMPLATE_MAX_BGR_MAD",
    "REJECT_TEMPLATE_MAX_WORLD_DIST_PX",
    "REJECT_WORLD_RADIUS_DEFAULT_PX",
    "REJECT_WORLD_RADIUS_PANEL_PX",
    "REJECT_WORLD_RADIUS_SEABEAST_PX",
    "REWARD_CONGRATS_KEYWORDS",
    "RejectedNonFloaterMemory",
    "SAFE_CENTER_PT",
    "SAFE_DRAG_X_MAX",
    "SAFE_DRAG_X_MIN",
    "SAFE_DRAG_Y_MAX",
    "SAFE_DRAG_Y_MIN",
    "SAFE_LEFT_LIMIT_X",
    "SAFE_RIGHT_LIMIT_X",
    "SAFE_TOP_LIMIT_Y",
    "SEABEAST_PANEL_KEYWORDS",
    "SeaPatrolOutcome",
    "build_safe_drag_for_delta",
    "compute_local_patch_mad",
    "compute_micro_pan_drag",
    "compute_playfield_mad",
    "is_playfield_stationary",
    "needs_micro_pan_for_target",
]
