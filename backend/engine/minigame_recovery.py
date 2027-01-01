"""微信小游戏画布黑屏检测、定期预防性重载策略与「重新进入小程序」自动重载纯领域辅助模块。

职责：
1. 基于 894×1674 基准帧画布区（排除顶部 88px 微信原生标题栏）的多特征检测，判定小游戏渲染黑屏；
2. 基于微信小游戏右上角胶囊与弹出菜单的右对齐布局，将窗口原生偏移精确换算为 `InputDriver.click` 所需的基准参考坐标；
3. 判定长时在线后的预防性定期重载窗口（默认每 6 小时一次、避开 `Asia/Shanghai` 每小时前半小时整点高峰）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from backend.engine.core.time_window import SHANGHAI_TZ
from backend.vision.calibration import REF_CANVAS_H, REF_CANVAS_W, REF_TITLE_H
from backend.vision.ports import WindowGeometry

_SHANGHAI_TZ = SHANGHAI_TZ

# 长时在线预防性重载默认策略：每 6 小时一次，避开每小时前半小时（:00–:29，防撞整点刷新高峰）
DEFAULT_PERIODIC_RELOAD_INTERVAL_S: float = 6.0 * 3600.0
DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES: int = 30

# 微信 macOS 小游戏标题栏右上角胶囊 `•••` 与下拉菜单「重新进入小程序」相对窗口右/顶边的逻辑偏移（pt）
# 实机 514×956 pt 窗口标定：
# - 窗口右边缘 x_right = x_pt + w_pt
# - `•••` 中心距右边缘 140.8 pt，距顶边缘 21.8 pt
# - 「重新进入小程序」图标中心距右边缘 118.9 pt，距顶边缘 264.9 pt
WECHAT_CAPSULE_MORE_RIGHT_OFFSET_PT: float = 140.8
WECHAT_CAPSULE_MORE_TOP_OFFSET_PT: float = 21.8
WECHAT_RELOAD_ITEM_RIGHT_OFFSET_PT: float = 118.9
WECHAT_RELOAD_ITEM_TOP_OFFSET_PT: float = 264.9

# 当 geometry 缺失（离线合成帧）时的基准 894×1674 兜底参考坐标
FALLBACK_CAPSULE_MORE_REF_PT: tuple[float, float] = (649.0, 44.0)
FALLBACK_RELOAD_ITEM_REF_PT: tuple[float, float] = (686.0, 520.0)

# 黑屏检测默认阈值（仅针对 y >= REF_TITLE_H 的游戏画布区）
DEFAULT_BLACK_MEAN_LUMA_MAX: float = 6.0
DEFAULT_BLACK_DARK_PIXEL_MAX: int = 16
DEFAULT_BLACK_DARK_RATIO_MIN: float = 0.985
DEFAULT_BLACK_STD_LUMA_MAX: float = 20.0


@dataclass(frozen=True)
class BlackScreenCheckResult:
    """小游戏画布黑屏检测结果。"""

    is_black_screen: bool
    canvas_mean_luma: float
    canvas_std_luma: float
    canvas_dark_ratio: float
    title_mean_luma: float


def detect_black_screen(
    frame_bgr: np.ndarray,
    *,
    mean_luma_max: float = DEFAULT_BLACK_MEAN_LUMA_MAX,
    dark_pixel_max: int = DEFAULT_BLACK_DARK_PIXEL_MAX,
    dark_ratio_min: float = DEFAULT_BLACK_DARK_RATIO_MIN,
    std_luma_max: float = DEFAULT_BLACK_STD_LUMA_MAX,
) -> BlackScreenCheckResult:
    """检测标准帧画布区（跳过顶部微信原生标题栏）是否处于纯黑渲染崩溃态。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim < 2:
        return BlackScreenCheckResult(
            is_black_screen=False,
            canvas_mean_luma=0.0,
            canvas_std_luma=0.0,
            canvas_dark_ratio=0.0,
            title_mean_luma=0.0,
        )

    h = int(frame_bgr.shape[0])
    title_h = min(REF_TITLE_H, max(0, h // 4))
    title_region = frame_bgr[:title_h] if title_h > 0 else frame_bgr[:1]
    canvas_region = frame_bgr[title_h:] if h > title_h else frame_bgr

    if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        # 轻量灰度近似（BGR 通道均值，避免额外 cv2 依赖）
        canvas_luma = canvas_region[:, :, :3].mean(axis=2, dtype=np.float32)
        title_luma = title_region[:, :, :3].mean(axis=2, dtype=np.float32)
    else:
        canvas_luma = canvas_region.astype(np.float32)
        title_luma = title_region.astype(np.float32)

    canvas_mean = float(canvas_luma.mean())
    canvas_std = float(canvas_luma.std())
    dark_ratio = float(np.mean(canvas_luma <= float(dark_pixel_max)))
    title_mean = float(title_luma.mean())

    is_black = (
        canvas_mean <= float(mean_luma_max)
        and dark_ratio >= float(dark_ratio_min)
        and canvas_std <= float(std_luma_max)
    )
    return BlackScreenCheckResult(
        is_black_screen=is_black,
        canvas_mean_luma=round(canvas_mean, 3),
        canvas_std_luma=round(canvas_std, 3),
        canvas_dark_ratio=round(dark_ratio, 5),
        title_mean_luma=round(title_mean, 3),
    )


def window_offset_pt_to_ref_px(
    geometry: WindowGeometry,
    dx_pt: float,
    dy_pt: float,
) -> tuple[float, float]:
    """将相对窗口左上角的逻辑偏移 (dx_pt, dy_pt) 精确反算为 `ref_px_to_screen_pt` 对应的基准坐标。"""
    title_pt = REF_TITLE_H / 2.0
    if dy_pt < title_pt:
        return (float(dx_pt) * 2.0, float(dy_pt) * 2.0)

    cx1, cy1, cx2, cy2 = geometry.canvas_roi_px()
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)
    x_px = float(dx_pt) * geometry.scale_x
    y_px = float(dy_pt) * geometry.scale_y
    x_ref = ((x_px - cx1) / cw) * REF_CANVAS_W
    y_ref = REF_TITLE_H + ((y_px - cy1) / ch) * REF_CANVAS_H
    return (float(x_ref), float(y_ref))


def compute_wechat_reload_ref_points(
    geometry: WindowGeometry | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """计算微信小游戏标题栏 `•••` 胶囊与「重新进入小程序」按钮的基准参考点击坐标。"""
    if geometry is None or geometry.w_pt <= 0.0 or geometry.h_pt <= 0.0:
        return (FALLBACK_CAPSULE_MORE_REF_PT, FALLBACK_RELOAD_ITEM_REF_PT)

    more_dx_pt = max(16.0, float(geometry.w_pt) - WECHAT_CAPSULE_MORE_RIGHT_OFFSET_PT)
    more_dy_pt = WECHAT_CAPSULE_MORE_TOP_OFFSET_PT
    more_ref = window_offset_pt_to_ref_px(geometry, more_dx_pt, more_dy_pt)

    reload_dx_pt = max(16.0, float(geometry.w_pt) - WECHAT_RELOAD_ITEM_RIGHT_OFFSET_PT)
    reload_dy_pt = WECHAT_RELOAD_ITEM_TOP_OFFSET_PT
    reload_ref = window_offset_pt_to_ref_px(geometry, reload_dx_pt, reload_dy_pt)
    return (more_ref, reload_ref)


@dataclass(frozen=True)
class PeriodicReloadDecision:
    """长时在线预防性定期重载判定结果。"""

    should_reload: bool
    reason: str
    elapsed_s: float
    shanghai_minute: int


def evaluate_periodic_reload(
    *,
    now_ms: int,
    last_reload_at_ms: int | None,
    interval_s: float = DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
    avoid_first_minutes: int = DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES,
    allow_periodic_reload: bool = True,
) -> PeriodicReloadDecision:
    """判定当前时刻是否应搭车触发预防性定期重载。

    规则：
    1. `interval_s <= 0` 时禁用；
    2. 非常规波次或强时效窗口（由调用方传 `allow_periodic_reload=False`）抑制；
    3. 距上次重载（或基准起始时刻）已满 `interval_s`；
    4. 避开 `Asia/Shanghai` 每小时前 `avoid_first_minutes` 分钟（默认 00–29 分），仅在后半小时触发。
    """
    dt = datetime.fromtimestamp(int(now_ms) / 1000.0, tz=_SHANGHAI_TZ)
    minute = int(dt.minute)
    elapsed_s = (
        max(0.0, (int(now_ms) - int(last_reload_at_ms)) / 1000.0)
        if last_reload_at_ms is not None
        else 0.0
    )
    if float(interval_s) <= 0.0:
        return PeriodicReloadDecision(
            should_reload=False,
            reason="disabled",
            elapsed_s=elapsed_s,
            shanghai_minute=minute,
        )
    if not allow_periodic_reload:
        return PeriodicReloadDecision(
            should_reload=False,
            reason="suppressed_by_wave",
            elapsed_s=elapsed_s,
            shanghai_minute=minute,
        )
    if last_reload_at_ms is None:
        return PeriodicReloadDecision(
            should_reload=False,
            reason="not_initialized",
            elapsed_s=0.0,
            shanghai_minute=minute,
        )
    if elapsed_s < float(interval_s):
        return PeriodicReloadDecision(
            should_reload=False,
            reason="interval_not_elapsed",
            elapsed_s=elapsed_s,
            shanghai_minute=minute,
        )
    avoid_mins = max(0, min(60, int(avoid_first_minutes)))
    if minute < avoid_mins:
        return PeriodicReloadDecision(
            should_reload=False,
            reason="avoid_first_half_hour",
            elapsed_s=elapsed_s,
            shanghai_minute=minute,
        )
    return PeriodicReloadDecision(
        should_reload=True,
        reason="due",
        elapsed_s=elapsed_s,
        shanghai_minute=minute,
    )
