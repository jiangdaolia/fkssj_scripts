"""基地大地图零缩放左上到右下 S 型全覆盖巡航、微平移避黑名单与四态漂浮物打捞闭环（ADR-0033）。

职责边界：
- 零 PyObjC 依赖，全部视觉感知与输入操作均经 `TaskExecutionContext` 与 `PlatformPorts` 路由；
- 严禁发送任何滚轮缩放事件；起点由共享装备厂快捷栏复位锚定，先快速归位至西北角（左上角），
  随后按小步幅 S 型（蛇形往复行）从左上到右下全覆盖平移巡航：每滑一步截一帧判别是否有目标，
  针对窗口四边常驻 HUD 图标遮挡保留高重叠率（宁可重复覆盖、绝不少覆盖），退出时必调用
  `invalidate_stage1_camera_reset`；
- 绝不放开全局 10 类付费硬黑名单：命中黑名单投影区（或浮标下方 `👋 打捞` 圆钮会撞黑名单/底栏）的目标，
  一律先执行安全微平移将其拖入屏幕中央零冲突安全区再重新检出并点击，本视口清空后按净位移反向回正防行漂移；
- 覆盖四态点击闭环：
  1. 普通漂浮物点击后冒出绿色圆圈对勾 `✔`（或局部像素/原料变化）；
  2. 白杆球形浮标首次点击弹出深蓝圆钮 `👋 打捞`，二次安全点击后冒出 `✔` 或进入领奖/广告弹窗；
  3. 特殊漂浮物弹出免费奖励或激励广告弹窗（严格拦截钻石付费按钮，广告接入 `RewardedAdPlayerService` 自动看完领奖）；
  4. 误触非预期建筑/皮肤/扩建面板时立即安全关闭退回干净 HUD。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._supply_helpers import (
    invalidate_stage1_camera_reset,
    reset_stage1_equip_camera,
)
from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, check_forbidden_click, crop_ref
from backend.vision.choice_event import detect_resident_choice_event
from backend.vision.floater_vision import find_open_sea_blank_point
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import CapturedFrame, FloaterDetection
from backend.vision.rewarded_ad import RewardedAdPlayerService, RewardedAdStatus

# ---------------------------------------------------------------------------
# 零缩放环海平移巡航与安全点击几何常量（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

# 屏幕中央绝对零冲突安全点击中心（距全部 10 类付费硬黑名单与 HUD 均留足余量）
SAFE_CENTER_PT: tuple[float, float] = (447.0, 720.0)
# 拖拽起终点安全盒（严格与全部 10 类付费硬黑名单零交集：避开 factory_slot1_speedup<=225 与 material_selectable_pack_use>=650）
SAFE_DRAG_X_MIN = 230.0
SAFE_DRAG_X_MAX = 645.0
SAFE_DRAG_Y_MIN = 480.0
SAFE_DRAG_Y_MAX = 1160.0

# 预判浮标下方 `👋 打捞` 圆钮偏移量（实测 dy ≈ +65..+80px）
_BUOY_BTN_PREDICTED_DY = 72.0
_BUOY_BTN_BOTTOM_LIMIT_Y = 1440.0
_SAFE_RIGHT_LIMIT_X = 685.0
_SAFE_LEFT_LIMIT_X = 145.0
_SAFE_TOP_LIMIT_Y = 260.0

# 微平移单步最大幅度（防止惯性过大把目标拖出屏外）
_MICRO_PAN_MAX_STEP_X = 280.0
_MICRO_PAN_MAX_STEP_Y = 340.0
_MICRO_PAN_MIN_SHIFT_PX = 35.0
_MAX_TARGETS_PER_VIEWPORT = 12
_MAX_MICRO_PANS_PER_VIEWPORT = 4

# 左上到右下小步幅 S 型（蛇形）全图覆盖参数（针对四边 HUD 图标遮挡保留高重叠率，宁可重复绝不遗漏）：
# 手指滑动方向与镜头移动方向相反：
# - 水平小步 280px（实机镜头位移 ~170..240px，相对无遮挡中窗 410..560px 保有 >=45~60% 重叠）
# - 垂直小步 380px（实机镜头位移 ~245..320px，相对无遮挡中窗 880..1070px 保有 >=65% 重叠）
PATROL_STEP_H_PX = 280.0
PATROL_STEP_V_PX = 380.0
PATROL_DRAG_RIGHT: tuple[float, float, float, float] = (590.0, 820.0, 310.0, 820.0)
PATROL_DRAG_LEFT: tuple[float, float, float, float] = (310.0, 820.0, 590.0, 820.0)
PATROL_DRAG_DOWN: tuple[float, float, float, float] = (450.0, 1010.0, 450.0, 630.0)

# Phase 1 西北角（左上角）快速归位拖拽（归位完成后即由 Phase 2 从左上角启动 100% 全图 S 型扫描）
PATROL_HOME_NORTH_DRAG: tuple[float, float, float, float] = (450.0, 580.0, 450.0, 980.0)
PATROL_HOME_WEST_DRAG: tuple[float, float, float, float] = (280.0, 820.0, 620.0, 820.0)
PATROL_HOME_MAX_STEPS = 10
PATROL_MAX_COLS = 18
PATROL_MAX_ROWS = 20

# 快速利落单步滑动 + 每步截一帧判别（smoothstep 慢停 + drag_end_dwell + 适度回弹稳态等待）
PATROL_DRAG_DURATION_S = 0.18
PATROL_DRAG_STEPS = 8
PATROL_PAN_SETTLE_S = 0.24
PATROL_HOME_SETTLE_S = 0.22

# 经 60 帧实机网格与实机撞墙标定（去跑马灯中央海面 [160:730, 430:1280]）：
# 全部 50 步真平移：zm_mad >= 2.73 且 corr <= 0.59；全部 9 步真撞边：zm_mad <= 2.21，有纹理撞边 corr >= 0.727
PATROL_EDGE_MAD_THRESHOLD = 2.55
PATROL_EDGE_CORR_THRESHOLD = 0.70
PATROL_EDGE_CONFIRM_STEPS = 2
_PLAYFIELD_BLUR_KSIZE = 21
_PLAYFIELD_CORR_MIN_STD = 4.0

# 跨视口非漂浮物（海兽/舰队/建筑面板）去重记忆常量
_SEABEAST_PANEL_KEYWORDS: tuple[str, ...] = (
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
_REJECT_WORLD_RADIUS_DEFAULT_PX = 95.0
_REJECT_WORLD_RADIUS_PANEL_PX = 140.0
_REJECT_WORLD_RADIUS_SEABEAST_PX = 180.0
_REJECT_TEMPLATE_MATCH_THRESHOLD = 0.88
_REJECT_TEMPLATE_MAX_BGR_MAD = 14.0
_REJECT_TEMPLATE_MAX_WORLD_DIST_PX = 640.0
_MAX_REJECTED_TEMPLATES = 16
_MAX_REJECTED_WORLD_ZONES = 24
_EST_LIVE_DRAG_GAIN = 0.72

_FLOATER_VERIFY_PATCH_HALF_PX = 45
_FLOATER_CHANGE_MAD_THRESHOLD = 3.0
_FLOATER_CLICK_POST_SETTLE_S = 0.55
_BUOY_CLICK_POST_SETTLE_S = 0.65

# 弹窗语义分类关键字（严守付费硬拦截优先，含通用钻石/货币/购买词防复合按钮穿透）
_PAID_HAZARD_KEYWORDS: tuple[str, ...] = (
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
_REWARD_CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "点击空白区域关闭",
    "点击空白处关闭",
    "获得奖励",
)
_FREE_CLAIM_KEYWORDS: tuple[str, ...] = (
    "免费领取",
    "直接领取",
    "立即领取",
    "领取奖励",
    "收下",
)
_AD_TRIGGER_KEYWORDS: tuple[str, ...] = (
    "看广告",
    "观看广告",
    "看视频",
    "广告领取",
    "免费翻倍",
    "双倍领取",
)
_MODAL_BODY_OCR_ROI: tuple[int, int, int, int] = (90, 260, 804, 1450)


@dataclass(frozen=True)
class _PatrolClickConfig:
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
    half_px: int = _FLOATER_VERIFY_PATCH_HALF_PX,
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
    if ga.shape[0] >= _PLAYFIELD_BLUR_KSIZE and ga.shape[1] >= _PLAYFIELD_BLUR_KSIZE:
        ga = cv2.GaussianBlur(ga, (_PLAYFIELD_BLUR_KSIZE, _PLAYFIELD_BLUR_KSIZE), 0)
        gb = cv2.GaussianBlur(gb, (_PLAYFIELD_BLUR_KSIZE, _PLAYFIELD_BLUR_KSIZE), 0)
    za = ga - float(np.mean(ga))
    zb = gb - float(np.mean(gb))
    zm_mad = float(np.mean(np.abs(za - zb)))
    std_a = float(np.std(za))
    std_b = float(np.std(zb))
    if std_a >= _PLAYFIELD_CORR_MIN_STD and std_b >= _PLAYFIELD_CORR_MIN_STD:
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


class _RejectedNonFloaterMemory:
    """本轮巡海有界非漂浮物（海兽/建筑面板）去重记忆：结合外观模板与估算世界坐标防跨行复点。"""

    def __init__(self, *, drag_gain: float = _EST_LIVE_DRAG_GAIN) -> None:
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
        radius_px: float = _REJECT_WORLD_RADIUS_DEFAULT_PX,
    ) -> None:
        wx = self.cam_x + float(det.cx)
        wy = self.cam_y + float(det.cy)
        self._world_zones.append((wx, wy, float(radius_px)))
        if len(self._world_zones) > _MAX_REJECTED_WORLD_ZONES:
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
                if len(self._templates) > _MAX_REJECTED_TEMPLATES:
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
        max_dist_sq = _REJECT_TEMPLATE_MAX_WORLD_DIST_PX * _REJECT_TEMPLATE_MAX_WORLD_DIST_PX
        for tpl, tw, th, tx, ty in self._templates:
            if (wx - tx) ** 2 + (wy - ty) ** 2 > max_dist_sq:
                continue
            if not (0.65 <= dw / tw <= 1.55 and 0.65 <= dh / th <= 1.55):
                continue
            if search_bgr.shape[0] < tpl.shape[0] or search_bgr.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(search_bgr, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if float(max_val) < _REJECT_TEMPLATE_MATCH_THRESHOLD:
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
                if bgr_mad <= _REJECT_TEMPLATE_MAX_BGR_MAD:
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
    # 预判若为白杆浮标，其下方弹出的 `👋 打捞` 圆钮亦不得命中黑名单或掉出安全区
    if check_forbidden_click(cx, cy + _BUOY_BTN_PREDICTED_DY) is not None:
        return True
    if cy + 115.0 >= _BUOY_BTN_BOTTOM_LIMIT_Y:
        return True
    if cx >= _SAFE_RIGHT_LIMIT_X or cx <= _SAFE_LEFT_LIMIT_X or cy <= _SAFE_TOP_LIMIT_Y:
        return True
    return False


def _build_safe_drag_for_delta(dx: float, dy: float) -> tuple[float, float, float, float] | None:
    """将期望手指位移 `(dx, dy)` 裁剪并居中映射到安全拖拽盒内（显式校验起终点零命中 10 类付费黑名单）。"""
    cdx = max(-_MICRO_PAN_MAX_STEP_X, min(_MICRO_PAN_MAX_STEP_X, float(dx)))
    cdy = max(-_MICRO_PAN_MAX_STEP_Y, min(_MICRO_PAN_MAX_STEP_Y, float(dy)))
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
    dx = max(-_MICRO_PAN_MAX_STEP_X, min(_MICRO_PAN_MAX_STEP_X, float(target_center[0]) - float(cx)))
    dy = max(-_MICRO_PAN_MAX_STEP_Y, min(_MICRO_PAN_MAX_STEP_Y, float(target_center[1]) - float(cy)))
    if abs(dx) < _MICRO_PAN_MIN_SHIFT_PX and abs(dy) < _MICRO_PAN_MIN_SHIFT_PX:
        return None
    if abs(dy) >= abs(dx):
        return _build_safe_drag_for_delta(0.0, dy)
    return _build_safe_drag_for_delta(dx, 0.0)


def _is_static_frame_window(ports: Any) -> bool:
    """统一判断窗口端口是否为离线固定帧序列测试替身（收敛私有属性探查至单一入口）。"""
    return hasattr(ports.window, "_frames")


def _is_live_clock(ctx: TaskExecutionContext) -> bool:
    return not _is_static_frame_window(require_ports(ctx))


def _supports_pan_patrol(ctx: TaskExecutionContext) -> bool:
    """判断当前端口是否启用全环海平移巡航（真机默认开启，离线静态序列夹具按需显式开启）。"""
    ports = require_ports(ctx)
    explicit = getattr(ports.window, "supports_sea_patrol", None)
    if explicit is not None:
        return bool(explicit)
    return not _is_static_frame_window(ports)


def _grab_stable_frame(
    ctx: TaskExecutionContext,
    *,
    prefer_stream: bool,
    stream_timeout_s: float,
) -> CapturedFrame | None:
    """从活跃流或单帧端口稳态抓取一帧；流超时时在真机/支持单帧捕获的端口上安全回退 `capture_frame`。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    if prefer_stream and ports.window.is_streaming():
        frame = ports.window.next_stream_frame(timeout_s=stream_timeout_s)
        if frame is not None:
            return frame
        # 离线静态序列夹具中 stream 返回 None 表示序列已耗尽，遵循既有契约直接停止
        if _is_static_frame_window(ports) and not getattr(ports.window, "supports_sea_patrol", False):
            return None
    try:
        return capture_frame(ctx)
    except Exception:
        return None


def _safe_retreat_to_clean_hud(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    settle_s: float,
    max_steps: int = 3,
) -> tuple[bool, CapturedFrame]:
    """误触非预期面板或关闭奖励弹窗后，最多 3 步安全退回干净主界面（严禁盲点付费黑名单）。"""
    ports = require_ports(ctx)
    cur = frame
    for step_idx in range(max_steps):
        raise_if_interrupted(ctx)
        hud = ports.vision.check_clean_hud(cur.frame_bgr)
        if hud.is_clean_hud:
            return True, cur
        if hud.has_red_back_button:
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"floater:retreat_red_back_{step_idx}",
                settle_s=settle_s,
            )
        else:
            # 仅允许实时帧模板正向命中白名单关闭锚点时才验签点击（panel_verified=False 严禁盲点右侧商城列）
            closed = False
            for close_anchor in ("trade_close_x", "modal_close_x", "shortage_modal_close_x"):
                if click_verified_modal_control(
                    ctx,
                    cur,
                    anchor_name=close_anchor,
                    expected_pt=None,
                    panel_verified=False,
                    label=f"floater:retreat_{close_anchor}_{step_idx}",
                    settle_s=settle_s,
                ):
                    closed = True
                    break
            if not closed:
                # 若仅遮挡局部 HUD（例如误触拾荒船/建筑弹出的世界内选择气泡，其余锚点仍可见），
                # 优先点击纯海水最大空白中心消隐气泡，避免点击底部聊天栏无效或误点其他建筑
                sea_blank_pt = (
                    find_open_sea_blank_point(cur.frame_bgr)
                    if len(hud.missing_anchors) <= 2 and step_idx == 0
                    else None
                )
                if sea_blank_pt is not None:
                    safe_click(
                        ctx,
                        sea_blank_pt[0],
                        sea_blank_pt[1],
                        label=f"floater:retreat_sea_blank_{step_idx}",
                        settle_s=settle_s,
                    )
                else:
                    safe_click(
                        ctx,
                        SAFE_MODAL_DISMISS_PT[0],
                        SAFE_MODAL_DISMISS_PT[1],
                        label=f"floater:retreat_blank_{step_idx}",
                        settle_s=settle_s,
                    )
        nxt = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3)
        if nxt is None:
            return False, cur
        cur = nxt
    return is_clean_hud_frame(ctx, cur), cur


def _find_safe_ocr_button(
    lines: list[Any],
    roi: tuple[int, int, int, int],
    keywords: tuple[str, ...],
) -> tuple[float, float, str] | None:
    """在 OCR 行中查找命中关键词且绝对不命中 10 类付费硬黑名单的按钮中心坐标。"""
    ox, oy = float(roi[0]), float(roi[1])
    for line in lines:
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        if any(bad in text for bad in _PAID_HAZARD_KEYWORDS):
            continue
        matched_kw = next((kw for kw in keywords if kw in text), None)
        if matched_kw is None:
            continue
        bbox = getattr(line, "bbox", None)
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        cx = ox + 0.5 * (float(bbox[0]) + float(bbox[2]))
        cy = oy + 0.5 * (float(bbox[1]) + float(bbox[3]))
        if check_forbidden_click(cx, cy) is not None:
            continue
        return (cx, cy, matched_kw)
    return None


def _handle_non_hud_overlay_after_click(
    ctx: TaskExecutionContext,
    overlay_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    settle_s: float,
) -> tuple[str, ActionEvidence | None, CapturedFrame]:
    """处理点击漂浮物/浮标后离开干净 HUD 的弹窗或广告态。

    返回 `(kind, evidence, final_frame)`：
    - `kind` 取值：`"reward"`, `"ad"`, `"dismissed_seabeast"`, `"dismissed_red_back_panel"`, `"dismissed_unknown"`, `"paid_hazard_aborted"`。
    """
    ports = require_ports(ctx)

    # 1. 先检查是否直接进入了激励广告播放器界面
    ad_player = RewardedAdPlayerService(ports)
    ad_sig = ad_player.probe_frame(overlay_frame, include_settlement=True)
    if ad_sig.has_ad_chrome:
        return _play_rewarded_ad_for_floater(
            ctx,
            ad_player,
            overlay_frame,
            click_pt=click_pt,
            settle_s=settle_s,
            trigger_desc="direct_ad_entry",
        )

    # 2. OCR 读取弹窗文本，先严格执行付费/高危面板拦截
    lines = ocr_roi(ctx, overlay_frame, _MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body")
    joined = "".join(str(line.text or "") for line in lines)
    if any(kw in joined for kw in _PAID_HAZARD_KEYWORDS):
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, overlay_frame, settle_s=settle_s)
        return ("paid_hazard_aborted", None, final_frame)

    # 3. 「恭喜获得」奖励结算层 -> 点安全空白点收下并回干净 HUD（优先于海兽词，防“海兽经验”奖品误拒）
    if ad_sig.settlement_modal_detected or any(kw in joined for kw in _REWARD_CONGRATS_KEYWORDS):
        safe_click(
            ctx,
            CONGRATS_SAFE_BLANK_PT[0],
            CONGRATS_SAFE_BLANK_PT[1],
            label="floater:dismiss_congrats_reward",
            settle_s=settle_s,
        )
        nxt = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3) or overlay_frame
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        ev = ActionEvidence(
            kind="floater_reward_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), reward_overlay_claimed",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"overlay": "congrats_claimed"},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("reward", ev, final_frame)

    # 3.5 海兽/巨兽/培育全屏面板 -> 拦截在免费领取/看广告之前，防误点海兽面板内的免费/广告喂养按钮
    if any(kw in joined for kw in _SEABEAST_PANEL_KEYWORDS):
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, overlay_frame, settle_s=settle_s)
        return ("dismissed_seabeast", None, final_frame)

    # 3.8 基地居民二选一随机事件弹窗（如「偶遇幸存者」等，无 ✕ 且点空白无法关闭）-> 安全选一项并收尾回干净 HUD
    choice_event = detect_resident_choice_event(
        overlay_frame.frame_bgr,
        lambda img, roi, roi_name: ports.vision.ocr_roi(
            img,
            roi,
            frame_id=overlay_frame.frame_id,
            roi_name=roi_name,
        ),
    )
    if choice_event is not None:
        cx, cy = choice_event.click_pt
        safe_click(
            ctx,
            cx,
            cy,
            label="floater:resolve_resident_choice_event",
            settle_s=max(0.45, settle_s),
        )
        nxt = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.4) or overlay_frame
        if not is_clean_hud_frame(ctx, nxt):
            nxt_lines = ocr_roi(ctx, nxt, _MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body")
            nxt_joined = "".join(str(line.text or "") for line in nxt_lines)
            if any(kw in nxt_joined for kw in _REWARD_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    CONGRATS_SAFE_BLANK_PT[0],
                    CONGRATS_SAFE_BLANK_PT[1],
                    label="floater:dismiss_choice_event_congrats",
                    settle_s=settle_s,
                )
                nxt = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3) or nxt
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        return ("dismissed_choice_event", None, final_frame)

    # 4. 免费领取按钮（非付费、零钻石）-> 安全点击领奖并退回干净 HUD
    free_btn = _find_safe_ocr_button(lines, _MODAL_BODY_OCR_ROI, _FREE_CLAIM_KEYWORDS)
    if free_btn is not None:
        fx, fy, fkw = free_btn
        safe_click(ctx, fx, fy, label="floater:claim_free_modal", settle_s=settle_s)
        nxt = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3) or overlay_frame
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        ev = ActionEvidence(
            kind="floater_reward_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), free_btn={fkw}",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"freeBtn": fkw},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("reward", ev, final_frame)

    # 5. 激励广告漂浮物弹窗 -> 点击安全「看广告」按钮后交由共享 RewardedAdPlayerService 自动播放领奖
    ad_btn = _find_safe_ocr_button(lines, _MODAL_BODY_OCR_ROI, _AD_TRIGGER_KEYWORDS)
    if ad_btn is not None:
        ax, ay, akw = ad_btn
        ledger = get_rewarded_ad_ledger(ctx)
        if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
            _ok, final_frame = _safe_retreat_to_clean_hud(ctx, overlay_frame, settle_s=settle_s)
            return ("dismissed_unknown", None, final_frame)
        safe_click(ctx, ax, ay, label="floater:trigger_rewarded_ad", settle_s=max(0.8, settle_s))
        after_trigger = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.5) or overlay_frame

        def _retry_floater_ad_trigger(probe_frame: CapturedFrame) -> bool:
            if is_clean_hud_frame(ctx, probe_frame):
                return False
            retry_lines = ocr_roi(ctx, probe_frame, _MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body")
            retry_joined = "".join(str(line.text or "") for line in retry_lines)
            if any(kw in retry_joined for kw in _PAID_HAZARD_KEYWORDS):
                return False
            if any(kw in retry_joined for kw in _REWARD_CONGRATS_KEYWORDS):
                return False
            if any(kw in retry_joined for kw in _SEABEAST_PANEL_KEYWORDS):
                return False
            retry_btn = _find_safe_ocr_button(retry_lines, _MODAL_BODY_OCR_ROI, _AD_TRIGGER_KEYWORDS)
            if retry_btn is None:
                return False
            rx, ry, _ = retry_btn
            safe_click(
                ctx,
                rx,
                ry,
                label="floater:trigger_rewarded_ad_retry",
                settle_s=max(0.8, settle_s),
            )
            return True

        return _play_rewarded_ad_for_floater(
            ctx,
            ad_player,
            after_trigger,
            click_pt=click_pt,
            settle_s=settle_s,
            trigger_desc=akw,
            retry_trigger=_retry_floater_ad_trigger,
        )

    # 6. 其他未知/误触面板（含红返回全屏建筑/海兽面板）-> 立即安全关闭退回干净 HUD，严禁误操作
    overlay_has_red_back = bool(ports.vision.check_clean_hud(overlay_frame.frame_bgr).has_red_back_button)
    _ok, final_frame = _safe_retreat_to_clean_hud(ctx, overlay_frame, settle_s=settle_s)
    return ("dismissed_red_back_panel" if overlay_has_red_back else "dismissed_unknown", None, final_frame)


FLOATER_SCAN_FRAMES_PARAM: str = "island.floater.scan_frames"
DEFAULT_FLOATER_SCAN_FRAMES: int = 12


def _floater_scan_frames(ctx: Any) -> int:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(FLOATER_SCAN_FRAMES_PARAM)
        if val is not None:
            return max(1, int(val))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None and hasattr(tuning, "floater_scan_frames"):
        return max(1, int(getattr(tuning, "floater_scan_frames")))
    if hasattr(ctx, "floater_scan_frames"):
        return max(1, int(getattr(ctx, "floater_scan_frames")))
    return DEFAULT_FLOATER_SCAN_FRAMES


def _play_rewarded_ad_for_floater(
    ctx: TaskExecutionContext,
    ad_player: RewardedAdPlayerService,
    entry_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    settle_s: float,
    trigger_desc: str,
    retry_trigger: Callable[[CapturedFrame], bool] | None = None,
) -> tuple[str, ActionEvidence | None, CapturedFrame]:
    """交由共享 `RewardedAdPlayerService` 播完激励广告并收敛回干净 HUD。"""
    ledger = get_rewarded_ad_ledger(ctx)
    if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
        _ok, final_frame = _safe_retreat_to_clean_hud(ctx, entry_frame, settle_s=settle_s)
        return ("dismissed_unknown", None, final_frame)

    interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    res = ad_player.watch_rewarded_ad(
        settlement_mode="modal",
        retry_trigger=retry_trigger,
        interrupt_check=interrupt_fn,
    )
    if ledger is not None:
        ledger.record_outcome(
            "island.floater:scan",
            res.status,
            now_ms=ctx.now_ms(),
            desired_config=ctx.desired_config,
        )

    after_ad = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3) or entry_frame
    _ok, final_frame = _safe_retreat_to_clean_hud(ctx, after_ad, settle_s=settle_s)
    if res.status in (
        RewardedAdStatus.REWARDED_COMPLETED,
        RewardedAdStatus.AD_FREE_SHORTCUT,
    ):
        ev = ActionEvidence(
            kind="floater_ad_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), ad_trigger={trigger_desc}, ad_status={res.status.value}",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"adStatus": res.status.value, "trigger": trigger_desc},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("ad", ev, final_frame)
    return ("dismissed_unknown", None, final_frame)


def _resolve_non_hud_click_outcome(
    ctx: TaskExecutionContext,
    overlay_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    before_owned: dict[str, int],
) -> tuple[bool, str, ActionEvidence | None, CapturedFrame, dict[str, int]]:
    """统一收敛普通点击与浮标二段点离开 HUD 后的弹窗/广告结果，消除重复分支。"""
    overlay_kind, ev, final_frame = _handle_non_hud_overlay_after_click(
        ctx,
        overlay_frame,
        click_pt=click_pt,
        settle_s=max(0.35, post_click_settle_s(ctx)) if _is_live_clock(ctx) else 0.0,
    )
    if ev is not None:
        return (True, overlay_kind, ev, final_frame, before_owned)
    return (False, overlay_kind, None, final_frame, before_owned)


def _record_click_outcome(
    outcome: SeaPatrolOutcome,
    *,
    ok: bool,
    kind: str,
    ev: ActionEvidence | None,
) -> None:
    """统一累加单次点击结果计数与正交证据（供环海平移与流式兼容两路径共享）。"""
    if ok and ev is not None:
        outcome.floaters_clicked += 1
        if kind == "buoy":
            outcome.buoys_salvaged += 1
        elif kind == "ad":
            outcome.ad_floaters_claimed += 1
        outcome.evidences.append(ev)
    else:
        outcome.no_change_attempts += 1


def _attempt_single_target_click(
    ctx: TaskExecutionContext,
    before_frame: CapturedFrame,
    det: FloaterDetection,
    *,
    before_owned: dict[str, int],
    click_cfg: _PatrolClickConfig,
) -> tuple[bool, str, ActionEvidence | None, CapturedFrame, dict[str, int]]:
    """对单个安全坐标漂浮物执行四态闭环点击与正交验真。"""
    ports = require_ports(ctx)
    tx, ty = float(det.cx), float(det.cy)
    if check_forbidden_click(tx, ty) is not None:
        return (False, "forbidden_blocked", None, before_frame, before_owned)

    ports.input_driver.click(tx, ty, safe_radius_px=4.0, label="stage6:floater_collect")
    sleep_interruptible(ctx, click_cfg.click_settle_s)
    ports.vision.record_floater_clicked(tx, ty)

    after_frame = _grab_stable_frame(
        ctx, prefer_stream=click_cfg.prefer_stream, stream_timeout_s=click_cfg.stream_timeout_s
    )
    if after_frame is None:
        return (False, "no_after_frame", None, before_frame, before_owned)

    # 态 3/4：离开干净 HUD -> 进入奖励/广告/非预期面板闭环处理
    if not is_clean_hud_frame(ctx, after_frame):
        return _resolve_non_hud_click_outcome(
            ctx, after_frame, click_pt=(tx, ty), before_owned=before_owned
        )

    # 态 2：白杆球形浮标 -> 检出正下方深蓝圆钮 `👋 打捞` 后二段点击（被拦或无后帧必提前返回，严禁穿透态 1）
    buoy_btn = ports.vision.detect_buoy_salvage_button(
        after_frame.frame_bgr, tx, ty, frame_id=after_frame.frame_id
    )
    if buoy_btn is not None:
        bx, by = float(buoy_btn[0]), float(buoy_btn[1])
        if check_forbidden_click(bx, by) is not None:
            return (False, "buoy_btn_forbidden", None, after_frame, before_owned)
        ports.input_driver.click(bx, by, safe_radius_px=4.0, label="stage6:floater_buoy_salvage")
        sleep_interruptible(
            ctx,
            _BUOY_CLICK_POST_SETTLE_S if _is_live_clock(ctx) else click_cfg.click_settle_s,
        )
        buoy_after = _grab_stable_frame(
            ctx, prefer_stream=click_cfg.prefer_stream, stream_timeout_s=click_cfg.stream_timeout_s
        )
        if buoy_after is None:
            return (False, "buoy_no_after_frame", None, after_frame, before_owned)
        if not is_clean_hud_frame(ctx, buoy_after):
            return _resolve_non_hud_click_outcome(
                ctx, buoy_after, click_pt=(bx, by), before_owned=before_owned
            )
        buoy_checked = ports.vision.has_floater_green_check(buoy_after.frame_bgr, tx, ty)
        buoy_mad = compute_local_patch_mad(after_frame.frame_bgr, buoy_after.frame_bgr, bx, by)
        if buoy_checked or buoy_mad >= _FLOATER_CHANGE_MAD_THRESHOLD:
            ev = ActionEvidence(
                kind="floater_buoy_salvaged",
                summary=f"buoy=({tx:.1f},{ty:.1f}), btn=({bx:.1f},{by:.1f}), green_check={buoy_checked}, mad={buoy_mad:.2f}",
                before={"cx": round(tx, 1), "cy": round(ty, 1)},
                after={
                    "btn": [round(bx, 1), round(by, 1)],
                    "greenCheck": buoy_checked,
                    "patchMad": round(buoy_mad, 2),
                },
                delta=1,
                verified=True,
                frame_id=buoy_after.frame_id,
            )
            return (True, "buoy", ev, buoy_after, before_owned)
        return (False, "buoy_no_change", None, buoy_after, before_owned)

    # 态 1：普通漂浮物 -> 冒出绿色圆圈对勾 ✔ 或局部海域 MAD / 原料库存净增
    green_checked = ports.vision.has_floater_green_check(after_frame.frame_bgr, tx, ty)
    patch_mad = compute_local_patch_mad(before_frame.frame_bgr, after_frame.frame_bgr, tx, ty)
    after_owned = click_cfg.sample_owned_fn(ctx, after_frame)
    stock_deltas = {
        mat: after_owned[mat] - before_owned[mat]
        for mat in after_owned
        if mat in before_owned and after_owned[mat] > before_owned[mat]
    }
    if green_checked or patch_mad >= _FLOATER_CHANGE_MAD_THRESHOLD or bool(stock_deltas):
        new_owned = dict(before_owned)
        if stock_deltas:
            new_owned = dict(after_owned)
            if ctx.ledger is not None:
                for mat_name, qty_after in after_owned.items():
                    if mat_name in stock_deltas:
                        ctx.observe_live_stock(mat_name, qty_after)
        ev = ActionEvidence(
            kind="floater_collected",
            summary=(
                f"pt=({tx:.1f},{ty:.1f}), green_check={green_checked}, "
                f"patch_mad={patch_mad:.2f}, stock_deltas={stock_deltas}"
            ),
            before={"cx": round(tx, 1), "cy": round(ty, 1)},
            after={
                "greenCheck": green_checked,
                "patchMad": round(patch_mad, 2),
                "stockDeltas": stock_deltas,
            },
            delta=sum(stock_deltas.values()) if stock_deltas else 1,
            verified=True,
            frame_id=after_frame.frame_id,
        )
        return (True, "normal", ev, after_frame, new_owned)

    return (False, "no_change", None, after_frame, before_owned)


def _execute_patrol_drag_step(
    ctx: TaskExecutionContext,
    prev_frame: CapturedFrame,
    drag_vec: tuple[float, float, float, float],
    outcome: SeaPatrolOutcome,
    *,
    label: str,
    live_mode: bool,
    settle_s: float,
    base_settle: float,
    stream_timeout_s: float,
    prev2_frame: CapturedFrame | None = None,
    rejected_memory: _RejectedNonFloaterMemory | None = None,
) -> tuple[bool, CapturedFrame | None, bool]:
    """执行单步安全平移、截一帧并确保回到干净 HUD，返回 `(ok, nxt_frame, is_stationary)`。"""
    ports = require_ports(ctx)
    x1, y1, x2, y2 = drag_vec
    safe_drag(
        ctx,
        x1,
        y1,
        x2,
        y2,
        label=label,
        duration_s=PATROL_DRAG_DURATION_S if live_mode else 0.0,
        steps=PATROL_DRAG_STEPS if live_mode else 2,
        settle_s=settle_s if live_mode else 0.0,
    )
    outcome.camera_moved = True

    nxt_frame = _grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=stream_timeout_s)
    if nxt_frame is None:
        outcome.aborted_reason = "frame_capture_lost"
        return (False, None, True)

    if not is_clean_hud_frame(ctx, nxt_frame):
        ok_retreat, nxt_frame = _safe_retreat_to_clean_hud(
            ctx, nxt_frame, settle_s=base_settle
        )
        if not ok_retreat:
            outcome.aborted_reason = "hud_retreat_failed"
            return (False, nxt_frame, True)

    outcome.frames_processed += 1
    stationary, _zm_mad, _corr = is_playfield_stationary(prev_frame.frame_bgr, nxt_frame.frame_bgr)
    if not stationary and prev2_frame is not None:
        stationary_2, _zm2, _c2 = is_playfield_stationary(prev2_frame.frame_bgr, nxt_frame.frame_bgr)
        stationary = stationary_2
    if not stationary:
        if rejected_memory is not None:
            rejected_memory.record_pan(x2 - x1, y2 - y1)
        reset_cd = getattr(ports.vision, "reset_floater_cooldown", None)
        if callable(reset_cd):
            reset_cd()
    return (True, nxt_frame, stationary)


def _restore_micro_pan_offset(
    ctx: TaskExecutionContext,
    cur_frame: CapturedFrame,
    net_micro_dx: float,
    net_micro_dy: float,
    outcome: SeaPatrolOutcome,
    *,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: _RejectedNonFloaterMemory | None = None,
) -> CapturedFrame:
    """微平移避黑名单清空目标后，按单轴正交分步反向回正，保证 S 型巡航行轨不偏移漏扫。"""
    rem_dx = -float(net_micro_dx)
    rem_dy = -float(net_micro_dy)
    frame = cur_frame
    for step_idx in range(_MAX_MICRO_PANS_PER_VIEWPORT * 2):
        need_y = abs(rem_dy) >= _MICRO_PAN_MIN_SHIFT_PX
        need_x = abs(rem_dx) >= _MICRO_PAN_MIN_SHIFT_PX
        if not need_y and not need_x:
            break
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            outcome.preempted = True
            return frame
        restore_axis = "y" if need_y else "x"
        drag_vec = (
            _build_safe_drag_for_delta(0.0, rem_dy)
            if restore_axis == "y"
            else _build_safe_drag_for_delta(rem_dx, 0.0)
        )
        if drag_vec is None:
            if restore_axis == "y":
                rem_dy = 0.0
            else:
                rem_dx = 0.0
            continue
        ok, nxt_frame, restore_stationary = _execute_patrol_drag_step(
            ctx,
            frame,
            drag_vec,
            outcome,
            label=f"floater:micro_pan_restore_{restore_axis}_{step_idx}",
            live_mode=live_mode,
            settle_s=PATROL_PAN_SETTLE_S,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        if not ok or nxt_frame is None:
            return frame
        frame = nxt_frame
        if restore_stationary:
            if restore_axis == "y":
                rem_dy = 0.0
            else:
                rem_dx = 0.0
            continue
        rem_dx -= drag_vec[2] - drag_vec[0]
        rem_dy -= drag_vec[3] - drag_vec[1]
    return frame


def _scan_and_salvage_viewport(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    before_owned: dict[str, int],
    allow_micro_pan: bool,
    click_cfg: _PatrolClickConfig,
    restore_micro_pan: bool = True,
    rejected_memory: _RejectedNonFloaterMemory | None = None,
) -> tuple[CapturedFrame, dict[str, int]]:
    """在当前停靠视口内清空全部可打捞海面漂浮物与白杆浮标（含单轴微平移避黑名单、回正与跨行非漂浮物去重）。"""
    ports = require_ports(ctx)
    live_mode = _is_live_clock(ctx)
    base_settle = max(0.35, post_click_settle_s(ctx)) if live_mode else 0.0
    cur_frame = frame
    cur_owned = before_owned
    attempted_pts: list[tuple[float, float]] = []
    micro_pans_used = 0
    net_micro_dx = 0.0
    net_micro_dy = 0.0

    for _round_idx in range(_MAX_TARGETS_PER_VIEWPORT):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            outcome.preempted = True
            return cur_frame, cur_owned

        detections = ports.vision.detect_floaters(
            cur_frame.frame_bgr,
            anchor="full_sea",
            apply_cooldown=True,
            include_forbidden_candidates=allow_micro_pan,
        )
        # 过滤本视口已尝试坐标及本轮已确认的非漂浮物（海兽/建筑面板）
        fresh = [
            d
            for d in detections
            if not any(
                (float(d.cx) - px) ** 2 + (float(d.cy) - py) ** 2 <= 42.0**2
                for px, py in attempted_pts
            )
            and not (rejected_memory is not None and rejected_memory.matches(cur_frame.frame_bgr, d))
        ]
        if not fresh:
            break
        outcome.floaters_detected += len(fresh)

        # 优先挑直接安全可点目标；否则若允许微平移则把首个命中黑名单投影区或贴边的目标沿单轴拖向中央安全区
        direct_target = next(
            (
                d
                for d in fresh
                if not needs_micro_pan_for_target(
                    float(d.cx), float(d.cy), forbidden_zone=d.forbidden_zone
                )
            ),
            None,
        )
        if direct_target is None:
            if not allow_micro_pan or micro_pans_used >= _MAX_MICRO_PANS_PER_VIEWPORT:
                fallback_safe = next(
                    (
                        d
                        for d in fresh
                        if d.forbidden_zone is None
                        and check_forbidden_click(float(d.cx), float(d.cy)) is None
                    ),
                    None,
                )
                if fallback_safe is None:
                    break
                direct_target = fallback_safe
            else:
                cand = fresh[0]
                drag_vec = compute_micro_pan_drag(float(cand.cx), float(cand.cy))
                if drag_vec is None:
                    if (
                        cand.forbidden_zone is None
                        and check_forbidden_click(float(cand.cx), float(cand.cy)) is None
                    ):
                        direct_target = cand
                    else:
                        attempted_pts.append((float(cand.cx), float(cand.cy)))
                        continue
                else:
                    micro_pans_used += 1
                    ok_pan, panned_frame, pan_stationary = _execute_patrol_drag_step(
                        ctx,
                        cur_frame,
                        drag_vec,
                        outcome,
                        label="floater:micro_pan_to_safe_center",
                        live_mode=live_mode,
                        settle_s=PATROL_PAN_SETTLE_S,
                        base_settle=base_settle,
                        stream_timeout_s=click_cfg.stream_timeout_s,
                        rejected_memory=rejected_memory,
                    )
                    if not ok_pan or panned_frame is None:
                        return cur_frame, cur_owned
                    cur_frame = panned_frame
                    if pan_stationary:
                        # 贴墙无法继续微平移：若目标本身不命中 10 类硬黑名单则安全直点，否则当圈跳过
                        if (
                            cand.forbidden_zone is None
                            and check_forbidden_click(float(cand.cx), float(cand.cy)) is None
                        ):
                            direct_target = cand
                        else:
                            attempted_pts.append((float(cand.cx), float(cand.cy)))
                            continue
                    else:
                        net_micro_dx += drag_vec[2] - drag_vec[0]
                        net_micro_dy += drag_vec[3] - drag_vec[1]
                        attempted_pts.clear()
                        continue

        attempted_pts.append((float(direct_target.cx), float(direct_target.cy)))
        pre_click_frame = cur_frame
        ok, kind, ev, next_frame, cur_owned = _attempt_single_target_click(
            ctx,
            cur_frame,
            direct_target,
            before_owned=cur_owned,
            click_cfg=click_cfg,
        )
        cur_frame = next_frame
        _record_click_outcome(outcome, ok=ok, kind=kind, ev=ev)

        if rejected_memory is not None and kind in (
            "dismissed_seabeast",
            "dismissed_red_back_panel",
            "dismissed_unknown",
            "paid_hazard_aborted",
        ):
            rej_radius = (
                _REJECT_WORLD_RADIUS_SEABEAST_PX
                if kind == "dismissed_seabeast"
                else (
                    _REJECT_WORLD_RADIUS_PANEL_PX
                    if kind == "dismissed_red_back_panel"
                    else _REJECT_WORLD_RADIUS_DEFAULT_PX
                )
            )
            rejected_memory.record_rejected(
                pre_click_frame.frame_bgr, direct_target, radius_px=rej_radius
            )

        if not is_clean_hud_frame(ctx, cur_frame):
            ok_retreat, cur_frame = _safe_retreat_to_clean_hud(
                ctx, cur_frame, settle_s=base_settle
            )
            if not ok_retreat:
                outcome.aborted_reason = "hud_retreat_failed"
                return cur_frame, cur_owned

        if ctx.should_preempt():
            outcome.preempted = True
            return cur_frame, cur_owned

    if (
        restore_micro_pan
        and not outcome.preempted
        and not outcome.aborted_reason
        and (
            abs(net_micro_dx) >= _MICRO_PAN_MIN_SHIFT_PX
            or abs(net_micro_dy) >= _MICRO_PAN_MIN_SHIFT_PX
        )
    ):
        cur_frame = _restore_micro_pan_offset(
            ctx,
            cur_frame,
            net_micro_dx,
            net_micro_dy,
            outcome,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=click_cfg.stream_timeout_s,
            rejected_memory=rejected_memory,
        )

    return cur_frame, cur_owned


def _home_to_top_left_corner(
    ctx: TaskExecutionContext,
    anchor_frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: _RejectedNonFloaterMemory | None = None,
) -> CapturedFrame | None:
    """Phase 1：从装备厂锚点快速归位至基地大地图西北角（左上角：先抵北墙，再抵西墙）。"""
    cur_frame = anchor_frame
    for leg_name, drag_vec in (
        ("home_north", PATROL_HOME_NORTH_DRAG),
        ("home_west", PATROL_HOME_WEST_DRAG),
    ):
        stale_edge_steps = 0
        prev2_frame: CapturedFrame | None = None
        for step_idx in range(PATROL_HOME_MAX_STEPS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame
            ok, nxt_frame, stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                drag_vec,
                outcome,
                label=f"floater:patrol_{leg_name}_{step_idx}",
                live_mode=live_mode,
                settle_s=PATROL_HOME_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=prev2_frame,
                rejected_memory=rejected_memory,
            )
            if not ok or nxt_frame is None:
                return None
            prev2_frame = cur_frame
            cur_frame = nxt_frame
            if stationary:
                stale_edge_steps += 1
                if stale_edge_steps >= PATROL_EDGE_CONFIRM_STEPS:
                    break
            else:
                stale_edge_steps = 0
    return cur_frame


def _run_serpentine_full_map_sweep(
    ctx: TaskExecutionContext,
    nw_frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    before_owned: dict[str, int],
    click_cfg: _PatrolClickConfig,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: _RejectedNonFloaterMemory | None = None,
) -> tuple[CapturedFrame, dict[str, int]]:
    """Phase 2：自左上角（西北角）出发执行小步幅 S 型往复行全图覆盖，直至确认抵达南边墙。"""
    cur_frame = nw_frame
    cur_owned = before_owned

    # 首站：西北角起点视口先截帧判别与打捞
    outcome.viewports_visited += 1
    cur_frame, cur_owned = _scan_and_salvage_viewport(
        ctx,
        cur_frame,
        outcome,
        before_owned=cur_owned,
        allow_micro_pan=True,
        click_cfg=click_cfg,
        rejected_memory=rejected_memory,
    )
    if outcome.preempted or outcome.aborted_reason:
        return cur_frame, cur_owned

    going_right = True
    for row_idx in range(PATROL_MAX_ROWS):
        outcome.rows_swept += 1
        row_drag = PATROL_DRAG_RIGHT if going_right else PATROL_DRAG_LEFT
        dir_tag = "east" if going_right else "west"
        stale_edge_steps = 0
        prev2_frame: CapturedFrame | None = None

        for col_idx in range(PATROL_MAX_COLS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame, cur_owned

            ok, nxt_frame, stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                row_drag,
                outcome,
                label=f"floater:patrol_r{row_idx}_{dir_tag}_{col_idx}",
                live_mode=live_mode,
                settle_s=PATROL_PAN_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=prev2_frame,
                rejected_memory=rejected_memory,
            )
            if not ok or nxt_frame is None:
                return cur_frame, cur_owned

            prev2_frame = cur_frame
            if stationary:
                stale_edge_steps += 1
                if stale_edge_steps >= PATROL_EDGE_CONFIRM_STEPS:
                    cur_frame = nxt_frame
                    break
            else:
                stale_edge_steps = 0
                outcome.viewports_visited += 1

            cur_frame, cur_owned = _scan_and_salvage_viewport(
                ctx,
                nxt_frame,
                outcome,
                before_owned=cur_owned,
                allow_micro_pan=True,
                click_cfg=click_cfg,
                rejected_memory=rejected_memory,
            )
            if outcome.preempted or outcome.aborted_reason:
                return cur_frame, cur_owned

        # 当前行抵达东/西墙 -> 小步向下换行（连续 2 步无位移则确认抵达南墙，底行已全扫完毕）
        moved_down = False
        down_prev2: CapturedFrame | None = None
        for down_try in range(PATROL_EDGE_CONFIRM_STEPS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame, cur_owned

            ok_down, down_frame, down_stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                PATROL_DRAG_DOWN,
                outcome,
                label=f"floater:patrol_r{row_idx}_down_{down_try}",
                live_mode=live_mode,
                settle_s=PATROL_PAN_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=down_prev2,
                rejected_memory=rejected_memory,
            )
            if not ok_down or down_frame is None:
                return cur_frame, cur_owned
            down_prev2 = cur_frame
            cur_frame = down_frame
            if not down_stationary:
                moved_down = True
                break

        if not moved_down:
            break

        going_right = not going_right
        outcome.viewports_visited += 1
        cur_frame, cur_owned = _scan_and_salvage_viewport(
            ctx,
            cur_frame,
            outcome,
            before_owned=cur_owned,
            allow_micro_pan=True,
            click_cfg=click_cfg,
            rejected_memory=rejected_memory,
        )
        if outcome.preempted or outcome.aborted_reason:
            return cur_frame, cur_owned

    return cur_frame, cur_owned


def run_sea_patrol_salvage(
    ctx: TaskExecutionContext,
    *,
    before_owned: dict[str, int],
    sample_owned_fn: Callable[[TaskExecutionContext, CapturedFrame | None], dict[str, int]],
    stream_fps: float = 6.0,
    stream_timeout_s: float = 0.5,
    click_settle_s: float = 0.05,
) -> SeaPatrolOutcome:
    """执行基地海面漂浮物巡航打捞（真机走零缩放左上到右下 S 型全覆盖；离线静态夹具保持流式短扫兼容）。"""
    ports = require_ports(ctx)
    outcome = SeaPatrolOutcome()
    pan_enabled = _supports_pan_patrol(ctx)
    live_mode = _is_live_clock(ctx)
    effective_click_settle = _FLOATER_CLICK_POST_SETTLE_S if live_mode else click_settle_s
    cur_owned = dict(before_owned)

    ports.window.start_stream(fps=stream_fps)
    try:
        if not pan_enabled:
            stream_cfg = _PatrolClickConfig(
                sample_owned_fn=sample_owned_fn,
                prefer_stream=True,
                stream_timeout_s=stream_timeout_s,
                click_settle_s=effective_click_settle,
            )
            max_frames = _floater_scan_frames(ctx)
            for frame_idx in range(max_frames):
                raise_if_interrupted(ctx)
                if frame_idx > 0 and ctx.should_preempt():
                    outcome.preempted = True
                    break
                frame = _grab_stable_frame(
                    ctx, prefer_stream=True, stream_timeout_s=stream_timeout_s
                )
                if frame is None:
                    break
                outcome.frames_processed += 1
                outcome.viewports_visited = 1
                detections = ports.vision.detect_floaters(
                    frame.frame_bgr,
                    anchor="full_sea",
                    apply_cooldown=True,
                    include_forbidden_candidates=False,
                )
                outcome.floaters_detected += len(detections)
                for det in detections:
                    raise_if_interrupted(ctx)
                    if check_forbidden_click(det.cx, det.cy) is not None:
                        continue
                    ok, kind, ev, _after, cur_owned = _attempt_single_target_click(
                        ctx,
                        frame,
                        det,
                        before_owned=cur_owned,
                        click_cfg=stream_cfg,
                    )
                    _record_click_outcome(outcome, ok=ok, kind=kind, ev=ev)
                    if ctx.should_preempt():
                        outcome.preempted = True
                        break
                if outcome.preempted:
                    break
            return outcome

        # --- 真机 / 可平移模拟海域：装备厂复位 -> 西北角归位 -> 左上到右下小步幅 S 型全图覆盖 ---
        patrol_cfg = _PatrolClickConfig(
            sample_owned_fn=sample_owned_fn,
            prefer_stream=False,
            stream_timeout_s=stream_timeout_s,
            click_settle_s=effective_click_settle,
        )
        base_settle = max(0.35, post_click_settle_s(ctx)) if live_mode else 0.0
        reset_stage1_equip_camera(
            ctx,
            click_fn=safe_click,
            base_settle=base_settle,
        )
        outcome.camera_moved = True

        anchor_frame = _grab_stable_frame(
            ctx, prefer_stream=False, stream_timeout_s=stream_timeout_s
        )
        if anchor_frame is None:
            outcome.aborted_reason = "frame_capture_lost"
            return outcome
        outcome.frames_processed += 1

        rejected_memory = _RejectedNonFloaterMemory(
            drag_gain=_EST_LIVE_DRAG_GAIN if live_mode else 1.0
        )
        nw_frame = _home_to_top_left_corner(
            ctx,
            anchor_frame,
            outcome,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        if nw_frame is None or outcome.preempted or outcome.aborted_reason:
            return outcome

        _run_serpentine_full_map_sweep(
            ctx,
            nw_frame,
            outcome,
            before_owned=cur_owned,
            click_cfg=patrol_cfg,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        return outcome
    finally:
        ports.window.stop_stream()
        if outcome.camera_moved:
            invalidate_stage1_camera_reset(ctx)


__all__ = [
    "PATROL_DRAG_DOWN",
    "PATROL_DRAG_DURATION_S",
    "PATROL_DRAG_LEFT",
    "PATROL_DRAG_RIGHT",
    "PATROL_DRAG_STEPS",
    "PATROL_EDGE_CORR_THRESHOLD",
    "PATROL_EDGE_MAD_THRESHOLD",
    "PATROL_HOME_NORTH_DRAG",
    "PATROL_HOME_WEST_DRAG",
    "PATROL_PAN_SETTLE_S",
    "PATROL_STEP_H_PX",
    "PATROL_STEP_V_PX",
    "SAFE_CENTER_PT",
    "SeaPatrolOutcome",
    "compute_local_patch_mad",
    "compute_micro_pan_drag",
    "compute_playfield_mad",
    "is_playfield_stationary",
    "needs_micro_pan_for_target",
    "run_sea_patrol_salvage",
]
