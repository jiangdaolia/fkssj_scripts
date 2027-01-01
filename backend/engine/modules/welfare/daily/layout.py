"""每日福利子包常量、安全交互坐标与识别词表（Layer 0）。"""

from __future__ import annotations

from backend.engine.shared.stage_afk import (
    FIVE_HOUR_BASE_MS,
    FIVE_HOUR_JITTER_RATIO,
    HANGUP_CLOSE_X_PT,
    HANGUP_CONGRATS_DISMISS_PT as CONGRATS_DISMISS_PT,
    HANGUP_CONGRATS_KEYWORDS as STAGE_AFK_CONGRATS_KEYWORDS,
    HANGUP_CONGRATS_OVERLAY_ROI as IDLE_CHEST_CONGRATS_ROI,
    HANGUP_FREE_CLAIM_BTN_PT as IDLE_CHEST_CLAIM_PT,
    HANGUP_MODAL_FULL_ROI as IDLE_CHEST_MODAL_ROI,
    HANGUP_TIMER_ROI as IDLE_CHEST_TIMER_ROI,
    RED_BACK_PT,
    STAGE_BOTTOM_TAB_PT,
    STAGE_HANGUP_TV_PT as IDLE_CHEST_TV_PT,
)

# ---------------------------------------------------------------------------
# 每日福利专属冷却常量与安全交互坐标（894×1674 基准，直接点击点零命中付费黑名单）
# ---------------------------------------------------------------------------

EVENING_TASKS_HOUR_SHANGHAI = 21

BASE_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)

TASK_CLIPBOARD_PT: tuple[float, float] = (62.0, 1390.0)
DAILY_TASK_TAB_PT: tuple[float, float] = (645.0, 1609.0)
GROWTH_TASK_TAB_PT: tuple[float, float] = (765.0, 1630.0)
TASK_RED_BACK_PT: tuple[float, float] = (75.0, 1585.0)
ACTIVITY_CHESTS_ROI: tuple[int, int, int, int] = (140, 280, 740, 520)
TASK_LIST_ROI: tuple[int, int, int, int] = (120, 560, 740, 1340)
ACTIVITY_CHEST_CLICK_PTS: tuple[tuple[float, float], ...] = (
    (200.0, 380.0),
    (320.0, 380.0),
    (440.0, 380.0),
    (560.0, 380.0),
    (680.0, 380.0),
)
TASK_CLAIM_ROW_PTS: tuple[tuple[float, float], ...] = (
    (610.0, 740.0),
    (610.0, 860.0),
    (610.0, 980.0),
    (610.0, 1100.0),
)

PROFILE_AVATAR_PT: tuple[float, float] = (65.0, 180.0)
SETTINGS_REDEEM_BTN_PT: tuple[float, float] = (447.0, 1100.0)
REDEEM_INPUT_PT: tuple[float, float] = (447.0, 760.0)
REDEEM_CONFIRM_PT: tuple[float, float] = (447.0, 880.0)
REDEEM_PANEL_TITLE_ROI: tuple[int, int, int, int] = (160, 240, 740, 480)
REDEEM_FEEDBACK_ROI: tuple[int, int, int, int] = (160, 520, 735, 900)
REDEEM_FEEDBACK_DISMISS_PT: tuple[float, float] = (447.0, 1160.0)

REDEEM_STATUS_LABELS: dict[str, str] = {
    "redeemed": "已兑换",
    "skipped_claimed": "已领跳过",
    "skipped_expired": "全局失效",
    "failed": "兑换失败",
}

IDLE_CHEST_EMPTY_KEYWORDS: tuple[str, ...] = (
    "暂无奖励",
    "暂无可领",
    "已领取",
)
# 游戏规定主线挂机不满 1 分钟无可领奖励（如玩家刚手动收完或刚被 2h 广告清零）
IDLE_CHEST_MIN_CLAIMABLE_SECONDS: int = 60
IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS: tuple[str, ...] = (
    "时间不足",
    "不足1分钟",
    "不足一分钟",
    "暂无奖励",
    "暂无可领",
    "无可领",
)

CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜",
    "获得",
    "点击空白",
    "点击任意区域关闭",
)

__all__ = [
    "ACTIVITY_CHESTS_ROI",
    "ACTIVITY_CHEST_CLICK_PTS",
    "BASE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "CONGRATS_KEYWORDS",
    "DAILY_TASK_TAB_PT",
    "EVENING_TASKS_HOUR_SHANGHAI",
    "FIVE_HOUR_BASE_MS",
    "FIVE_HOUR_JITTER_RATIO",
    "GROWTH_TASK_TAB_PT",
    "HANGUP_CLOSE_X_PT",
    "IDLE_CHEST_CLAIM_PT",
    "IDLE_CHEST_CONGRATS_ROI",
    "IDLE_CHEST_EMPTY_KEYWORDS",
    "IDLE_CHEST_MIN_CLAIMABLE_SECONDS",
    "IDLE_CHEST_MODAL_ROI",
    "IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS",
    "IDLE_CHEST_TIMER_ROI",
    "IDLE_CHEST_TV_PT",
    "PROFILE_AVATAR_PT",
    "REDEEM_CONFIRM_PT",
    "REDEEM_FEEDBACK_DISMISS_PT",
    "REDEEM_FEEDBACK_ROI",
    "REDEEM_INPUT_PT",
    "REDEEM_PANEL_TITLE_ROI",
    "REDEEM_STATUS_LABELS",
    "RED_BACK_PT",
    "SETTINGS_REDEEM_BTN_PT",
    "STAGE_AFK_CONGRATS_KEYWORDS",
    "STAGE_BOTTOM_TAB_PT",
    "TASK_CLAIM_ROW_PTS",
    "TASK_CLIPBOARD_PT",
    "TASK_LIST_ROI",
    "TASK_RED_BACK_PT",
]
