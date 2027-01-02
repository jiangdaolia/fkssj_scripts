"""HUD 门禁常量、配置、结果值对象与画布帧差工具（ADR-0005 / ADR-0006 / #363）。

职责单一且严格零循环：仅依赖 `calibration`、`ports` 与 `primitives`。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from backend.vision.calibration import REF_TITLE_H, VerifiedAnchorProof
from backend.vision.ports import CapturedFrame, FaultCode, HudAnchorCheckResult
from backend.vision.primitives import CONGRATS_SAFE_BLANK_PT

# 标准 894×1674 基准坐标系下的弹窗与引导识别 ROI
NPC_DIALOGUE_ROI: tuple[int, int, int, int] = (70, 1180, 825, 1490)
TUTORIAL_GUIDE_ROI: tuple[int, int, int, int] = (120, 480, 775, 1180)
MODAL_HEADER_ROI: tuple[int, int, int, int] = (180, 260, 720, 560)
MODAL_UPPER_HEADER_ROI: tuple[int, int, int, int] = (80, 180, 814, 420)
POSTER_BANNER_ROI: tuple[int, int, int, int] = (150, 260, 860, 580)
POSTER_LOWER_NOTE_ROI: tuple[int, int, int, int] = (150, 1200, 760, 1420)
MODAL_FOOTER_ROI: tuple[int, int, int, int] = (180, 1440, 720, 1650)
BATTLE_TIMER_ROI: tuple[int, int, int, int] = (340, 390, 555, 460)
BATTLE_CONTROLS_ROI: tuple[int, int, int, int] = (20, 1400, 880, 1605)
BATTLE_SKIP_FALLBACK_PT: tuple[float, float] = (640.0, 1515.0)
BATTLE_TIMER_RE = re.compile(r"\b0[0-5]:[0-5]\d\b")
BATTLE_CONTROL_KEYWORDS: tuple[str, ...] = ("倍速", "跳过", "可跳过战斗")
CROSS_DAY_CHECKBOX_ROI: tuple[int, int, int, int] = (220, 1550, 660, 1660)
MID_BANNER_CHECKBOX_ROI: tuple[int, int, int, int] = (220, 1050, 680, 1180)
MID_BANNER_CLOSE_X_ROI: tuple[int, int, int, int] = (810, 610, 888, 705)
MID_BANNER_CLOSE_X_FALLBACK: tuple[float, float] = (864.0, 663.0)
PROMO_CLOSE_X_ROI: tuple[int, int, int, int] = (745, 155, 865, 580)
PROMO_MODAL_TITLE_ROI: tuple[int, int, int, int] = (100, 260, 760, 720)
POSTER_BOTTOM_DIM_STRIP_ROI: tuple[int, int, int, int] = (120, 1600, 780, 1665)
POSTER_BOTTOM_DIM_MAX_MEAN_GRAY: float = 45.0
DIMMED_OVERLAY_MID_ROI: tuple[int, int, int, int] = (120, 400, 774, 1350)
DIMMED_OVERLAY_LEFT_EDGE_ROI: tuple[int, int, int, int] = (0, 400, 20, 1350)
DIMMED_OVERLAY_RIGHT_EDGE_ROI: tuple[int, int, int, int] = (874, 400, 894, 1350)

# 经实证与 10 类付费硬黑名单核验的默认白名单安全点击点（全部避开直接付费区）
SHORTAGE_CLOSE_X_FALLBACK: tuple[float, float] = (782.0, 425.0)
CROSS_DAY_CHECKBOX_PT: tuple[float, float] = (339.0, 1632.0)
CROSS_DAY_LEFT_DIM_PT: tuple[float, float] = (180.0, 1490.0)
POSTER_BOTTOM_DIM_PT: tuple[float, float] = (560.0, 1635.0)
RED_BACK_FALLBACK_PT: tuple[float, float] = (75.0, 1565.0)
RETURN_TO_BASE_FALLBACK_PT: tuple[float, float] = (795.0, 1630.0)

NPC_DIALOGUE_KEYWORDS: tuple[str, ...] = (
    "指挥官",
    "点击建造",
    "解锁新建筑",
    "升级引导",
    "新手引导",
    "剧情对话",
    "NPC对白",
    "继续对话",
)

TUTORIAL_FINGER_KEYWORDS: tuple[str, ...] = (
    "白色引导手指",
    "引导手指",
    "白手指",
    "新手引导",
    "升级引导",
    "点击这里",
    "点击建造",
)

CONGRATS_OVERLAY_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "获得奖励",
    "恭喜升级",
    "锻造等级提升",
    "等级提升",
    "等級提升",
    "点击空白区域",
    "点击任意区域",
    "点击空白处",
    "点击任意位置",
    "点击屏幕继续",
    "离线收益",
    "挂机收益",
)

CROSS_DAY_NO_POPUP_KEYWORDS: tuple[str, ...] = (
    "今日不再弹出",
    "今日内不再弹出",
    "不再弹出",
    "今日不再提示",
)

PROMO_POSTER_KEYWORDS: tuple[str, ...] = (
    "首充送",
    "首充礼包",
    "首充豪礼",
    "限时礼包",
    "超值礼包",
    "特惠礼包",
    "每日特惠",
    "累充",
    "活动海报",
)

PROMO_MODAL_CLOSE_X_KEYWORDS: tuple[str, ...] = (
    "后消失",
    "后礼包消失",
    "助力礼包",
    "成长助力",
    "可购买次数",
    *PROMO_POSTER_KEYWORDS,
)

ACTIVITY_COUNTDOWN_POSTER_KEYWORDS: tuple[str, ...] = (
    "活动结束倒计时",
    "活动倒计时",
)

SAFE_CLOSE_X_ANCHOR_NAMES: tuple[str, ...] = (
    "hangup_close_x",
    "trade_close_x",
    "modal_close_x",
)

ClickPlanItem = tuple[float, float, VerifiedAnchorProof | None]
ClassificationPlan = tuple[
    Literal["P0", "P1", "P2", "P3"],
    str,
    str,
    tuple[ClickPlanItem, ...],
]


@dataclass(frozen=True)
class HudGateConfig:
    """干净 HUD 门禁与分级消解参数（封顶 6 步、连续 2 步无变化熔断）。"""

    max_steps: int = 6
    max_unchanged_steps: int = 2
    debounce_delay_s: float = 0.35
    post_click_settle_s: float = 0.30
    sub_click_delay_s: float = 0.12
    frame_diff_threshold: float = 1.5
    wait_slice_s: float = 0.05
    battle_wait_timeout_s: float = 30.0
    battle_poll_interval_s: float = 1.0
    battle_skip_max_clicks: int = 3

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_unchanged_steps < 1:
            raise ValueError(
                f"max_unchanged_steps must be >= 1, got {self.max_unchanged_steps}"
            )
        if self.battle_wait_timeout_s < 0.0:
            raise ValueError(
                f"battle_wait_timeout_s must be >= 0, got {self.battle_wait_timeout_s}"
            )
        if self.battle_poll_interval_s <= 0.0:
            raise ValueError(
                f"battle_poll_interval_s must be > 0, got {self.battle_poll_interval_s}"
            )
        if self.battle_skip_max_clicks < 0:
            raise ValueError(
                f"battle_skip_max_clicks must be >= 0, got {self.battle_skip_max_clicks}"
            )


@dataclass(frozen=True)
class GateResolutionAction:
    """单步 P0–P3 白名单消解审计记录。"""

    step: int
    priority: Literal["P0", "P1", "P2", "P3"]
    action: str
    coords: tuple[tuple[float, float], ...]
    frame_id: str
    detail: str = ""


class _PaidHazardDetected(Exception):
    """内部信号：当前帧检出高危 `购买 💎` 付费子卡，立即零点击安全熔断。"""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True)
class HudGateResult:
    """干净 HUD 门禁执行结果。"""

    passed: bool
    steps_taken: int
    actions: tuple[GateResolutionAction, ...] = ()
    requires_circuit_breaker: bool = False
    fault_code: FaultCode | None = None
    reason: str = ""
    last_frame: CapturedFrame | None = None
    hud_check: HudAnchorCheckResult | None = None
    recovery_kind: str = ""


def compute_canvas_frame_mad(
    prev_frame_ref: np.ndarray, curr_frame_ref: np.ndarray
) -> float:
    """计算两帧基准 9:16 游戏画布区（去除顶栏）的平均绝对像素差，用于判断点击后画面是否变化。"""
    if prev_frame_ref.shape != curr_frame_ref.shape:
        return 255.0
    prev_canvas = prev_frame_ref[REF_TITLE_H:, :].astype(np.int16)
    curr_canvas = curr_frame_ref[REF_TITLE_H:, :].astype(np.int16)
    if prev_canvas.size == 0:
        return 0.0
    return float(np.mean(np.abs(prev_canvas - curr_canvas)))


__all__ = [
    "ACTIVITY_COUNTDOWN_POSTER_KEYWORDS",
    "BATTLE_CONTROLS_ROI",
    "BATTLE_CONTROL_KEYWORDS",
    "BATTLE_SKIP_FALLBACK_PT",
    "BATTLE_TIMER_RE",
    "BATTLE_TIMER_ROI",
    "CONGRATS_OVERLAY_KEYWORDS",
    "CONGRATS_SAFE_BLANK_PT",
    "CROSS_DAY_CHECKBOX_PT",
    "CROSS_DAY_CHECKBOX_ROI",
    "CROSS_DAY_LEFT_DIM_PT",
    "CROSS_DAY_NO_POPUP_KEYWORDS",
    "ClassificationPlan",
    "ClickPlanItem",
    "DIMMED_OVERLAY_LEFT_EDGE_ROI",
    "DIMMED_OVERLAY_MID_ROI",
    "DIMMED_OVERLAY_RIGHT_EDGE_ROI",
    "FaultCode",
    "GateResolutionAction",
    "HudGateConfig",
    "HudGateResult",
    "MID_BANNER_CHECKBOX_ROI",
    "MID_BANNER_CLOSE_X_FALLBACK",
    "MID_BANNER_CLOSE_X_ROI",
    "MODAL_FOOTER_ROI",
    "MODAL_HEADER_ROI",
    "MODAL_UPPER_HEADER_ROI",
    "NPC_DIALOGUE_KEYWORDS",
    "NPC_DIALOGUE_ROI",
    "POSTER_BANNER_ROI",
    "POSTER_BOTTOM_DIM_MAX_MEAN_GRAY",
    "POSTER_BOTTOM_DIM_PT",
    "POSTER_BOTTOM_DIM_STRIP_ROI",
    "POSTER_LOWER_NOTE_ROI",
    "PROMO_CLOSE_X_ROI",
    "PROMO_MODAL_CLOSE_X_KEYWORDS",
    "PROMO_MODAL_TITLE_ROI",
    "PROMO_POSTER_KEYWORDS",
    "RED_BACK_FALLBACK_PT",
    "RETURN_TO_BASE_FALLBACK_PT",
    "SAFE_CLOSE_X_ANCHOR_NAMES",
    "SHORTAGE_CLOSE_X_FALLBACK",
    "TUTORIAL_FINGER_KEYWORDS",
    "TUTORIAL_GUIDE_ROI",
    "_PaidHazardDetected",
    "compute_canvas_frame_mad",
]
