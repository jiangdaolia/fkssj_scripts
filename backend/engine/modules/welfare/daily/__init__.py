"""每日福利、21:00 晚间任务与游戏兑换码单向分层子包（`welfare.daily`，ADR-0009 / ADR-0012 / ADR-0014 / ADR-0040）。

严格单向分层 DAG：
`layout` (L0) → `state` (L1) → `evening_tasks` / `idle_chest` / `redeem_codes` / `card` (L2) → `module` (L3) → `__init__` (L4)
"""

from __future__ import annotations

from .card import build_welfare_daily_card
from .evening_tasks import WelfareEveningTasksTask
from .idle_chest import WelfareIdleChestTask
from .layout import (
    ACTIVITY_CHESTS_ROI,
    ACTIVITY_CHEST_CLICK_PTS,
    BASE_BOTTOM_TAB_PT,
    CONGRATS_DISMISS_PT,
    DAILY_TASK_TAB_PT,
    EVENING_TASKS_HOUR_SHANGHAI,
    FIVE_HOUR_BASE_MS,
    FIVE_HOUR_JITTER_RATIO,
    GROWTH_TASK_TAB_PT,
    HANGUP_CLOSE_X_PT,
    IDLE_CHEST_CLAIM_PT,
    IDLE_CHEST_CONGRATS_ROI,
    IDLE_CHEST_MIN_CLAIMABLE_SECONDS,
    IDLE_CHEST_MODAL_ROI,
    IDLE_CHEST_TIMER_ROI,
    IDLE_CHEST_TV_PT,
    PROFILE_AVATAR_PT,
    REDEEM_CONFIRM_PT,
    REDEEM_FEEDBACK_DISMISS_PT,
    REDEEM_FEEDBACK_ROI,
    REDEEM_INPUT_PT,
    REDEEM_PANEL_TITLE_ROI,
    RED_BACK_PT,
    SETTINGS_REDEEM_BTN_PT,
    STAGE_BOTTOM_TAB_PT,
    TASK_CLAIM_ROW_PTS,
    TASK_CLIPBOARD_PT,
    TASK_LIST_ROI,
    TASK_RED_BACK_PT,
)
from .module import WelfareDailyModule
from .redeem_codes import WelfareRedeemCodesTask
from .state import WelfareDailyOutput, classify_redeem_feedback

__all__ = [
    "ACTIVITY_CHESTS_ROI",
    "ACTIVITY_CHEST_CLICK_PTS",
    "BASE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "DAILY_TASK_TAB_PT",
    "EVENING_TASKS_HOUR_SHANGHAI",
    "FIVE_HOUR_BASE_MS",
    "FIVE_HOUR_JITTER_RATIO",
    "GROWTH_TASK_TAB_PT",
    "HANGUP_CLOSE_X_PT",
    "IDLE_CHEST_CLAIM_PT",
    "IDLE_CHEST_CONGRATS_ROI",
    "IDLE_CHEST_MIN_CLAIMABLE_SECONDS",
    "IDLE_CHEST_MODAL_ROI",
    "IDLE_CHEST_TIMER_ROI",
    "IDLE_CHEST_TV_PT",
    "PROFILE_AVATAR_PT",
    "REDEEM_CONFIRM_PT",
    "REDEEM_FEEDBACK_DISMISS_PT",
    "REDEEM_FEEDBACK_ROI",
    "REDEEM_INPUT_PT",
    "REDEEM_PANEL_TITLE_ROI",
    "RED_BACK_PT",
    "SETTINGS_REDEEM_BTN_PT",
    "STAGE_BOTTOM_TAB_PT",
    "TASK_CLAIM_ROW_PTS",
    "TASK_CLIPBOARD_PT",
    "TASK_LIST_ROI",
    "TASK_RED_BACK_PT",
    "WelfareDailyModule",
    "WelfareDailyOutput",
    "WelfareEveningTasksTask",
    "WelfareIdleChestTask",
    "WelfareRedeemCodesTask",
    "build_welfare_daily_card",
    "classify_redeem_feedback",
]
