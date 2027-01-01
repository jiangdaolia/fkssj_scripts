"""不差钱商人（`activity.weekOrder`）基础常量、标定 ROI、运行态数据结构与开关判定（Layer 0）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 1. 模块与任务标识、冷却键与执行上限常量
# ---------------------------------------------------------------------------

ACTIVITY_CARD_NAME: str = "活动"
WEEK_ORDER_MODULE_ID: str = "activity.weekOrder"
WEEK_ORDER_TASK_ID: str = "activity.weekOrder:deliver"

WEEK_ORDER_COOLDOWN_KEY: str = "deliver_next_due_at"
WEEK_ORDER_COOLDOWN_KIND_KEY: str = "deliver_cooldown_kind"
WEEK_ORDER_COOLDOWN_KIND_INACTIVE: int = 1
WEEK_ORDER_COOLDOWN_KIND_COMPLETED: int = 2

WEEK_ORDER_INACTIVE_SLEEP_MS: int = 6 * 3600 * 1000
WEEK_ORDER_COMPLETED_BUFFER_MS: int = 5 * 60 * 1000
WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS: int = 12 * 3600 * 1000

WEEK_ORDER_RUNTIME_SNAPSHOT_KEY: str = "activityWeekOrderSnapshot"

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
MAX_RIGHT_COL_SCROLLS: int = 7
MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT: int = 32
MAX_WEEK_ORDER_LOOP_ITERATIONS: int = 38

RIGHT_COL_DIFF_ROI: tuple[int, int, int, int] = (770, 350, 888, 1070)
RIGHT_COL_BOTTOM_MAD_THRESHOLD: float = 1.5
RIGHT_COL_SCROLL_START_Y: float = 980.0
RIGHT_COL_SCROLL_END_Y: float = 720.0
RIGHT_COL_NUDGE_START_Y: float = 900.0
RIGHT_COL_NUDGE_END_Y: float = 760.0
RIGHT_COL_SCROLL_DURATION_S: float = 0.45
RIGHT_COL_SCROLL_MAX_BEND_PX: float = 6.0
ENTRY_DIAG_HARD_FAIL_REASONS: frozenset[str] = frozenset(
    {
        "empty_frame",
        "shortage_modal",
        "bottom_nav_missing",
        "ocr_unavailable",
        "template_missing",
        "roi_too_small",
    }
)

# ---------------------------------------------------------------------------
# 2. 894×1674 基准标定 ROI 与安全点击坐标
# ---------------------------------------------------------------------------

WEEK_ORDER_TITLE_ROI: tuple[int, int, int, int] = (45, 110, 330, 195)
WEEK_ORDER_PROGRESS_ROI: tuple[int, int, int, int] = (45, 280, 440, 345)
# 整行进度文本偶发 OCR 粘连（如实机 `13/32` 误识为 `13月2`）时的右侧数字兜底子区
WEEK_ORDER_PROGRESS_NUM_ROI: tuple[int, int, int, int] = (315, 280, 435, 345)
WEEK_ORDER_REMAINING_ROI: tuple[int, int, int, int] = (730, 280, 875, 345)
WEEK_ORDER_HINT_ROI: tuple[int, int, int, int] = (250, 1230, 650, 1295)

# 底部「全部交货」按钮精确边框与右半区安全点击点（严避 factory_auto_produce_vip x2=480）
WEEK_ORDER_SUBMIT_BTN_BBOX: tuple[int, int, int, int] = (334, 1528, 563, 1617)
WEEK_ORDER_SUBMIT_BTN_PT: tuple[float, float] = (525.0, 1572.0)
WEEK_ORDER_SUBMIT_BADGE_ROI: tuple[int, int, int, int] = (530, 1500, 585, 1555)

# 「跳过动画」复选框安全点击点与绿对勾检测 ROI（严避 resident_active_refresh x1=730）
WEEK_ORDER_SKIP_ANIM_PT: tuple[float, float] = (675.0, 1572.0)
WEEK_ORDER_SKIP_ANIM_ROI: tuple[int, int, int, int] = (645, 1540, 705, 1605)

# 中间 6×6 轮盘中心 2×2 大奖安全点击点与状态检测 ROI
WEEK_ORDER_GRAND_PRIZE_PT: tuple[float, float] = (447.0, 795.0)
WEEK_ORDER_GRAND_PRIZE_ROI: tuple[int, int, int, int] = (370, 710, 525, 875)
WEEK_ORDER_GRAND_PRIZE_BADGE_ROI: tuple[int, int, int, int] = (490, 695, 545, 745)

# 下方固定 5 槽基准卡片 ROI 与数字条纵轴区间
WEEK_ORDER_SLOT_CARD_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (66, 1324, 200, 1439),
    (225, 1324, 359, 1439),
    (383, 1324, 517, 1439),
    (542, 1324, 676, 1439),
    (700, 1324, 835, 1439),
)
WEEK_ORDER_SLOT_COUNT_Y_RANGE: tuple[int, int] = (1440, 1485)
WEEK_ORDER_SLOT_COUNT_ROIS: tuple[tuple[int, int, int, int], ...] = tuple(
    (x1, WEEK_ORDER_SLOT_COUNT_Y_RANGE[0], x2, WEEK_ORDER_SLOT_COUNT_Y_RANGE[1])
    for x1, _y1, x2, _y2 in WEEK_ORDER_SLOT_CARD_ROIS
)
# 槽位状态异常留证诊断 ROI：完整覆盖下方提示栏、5 槽卡片/数字条 (y=1324..1485) 与底部按钮区
WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI: tuple[int, int, int, int] = (40, 1230, 860, 1630)
WEEK_ORDER_TOTAL_ORDERS_DEFAULT: int = 32


# ---------------------------------------------------------------------------
# 3. 数据结构与开关判定
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeekOrderSlotState:
    """不差钱商人下方单个订单槽位的亮绿/纯白数字状态。"""

    index: int
    card_roi: tuple[int, int, int, int]
    count_roi: tuple[int, int, int, int]
    green_px: int
    white_px: int
    is_active: bool
    is_sufficient: bool
    is_missing: bool


@dataclass(frozen=True)
class WeekOrderPanelSnapshot:
    """「不差钱商人」主面板单帧结构化视觉观测。"""

    is_panel: bool
    title_text: str = ""
    progress_text: str = ""
    hint_text: str = ""
    remaining_text: str = ""
    orders_done: int | None = None
    orders_total: int | None = None
    remaining_seconds: int | None = None
    slots: tuple[WeekOrderSlotState, ...] = ()
    has_submit_badge: bool = False
    skip_animation_checked: bool = False
    grand_prize_claimed: bool = False
    grand_prize_claimable: bool = False

    @property
    def active_slots(self) -> tuple[WeekOrderSlotState, ...]:
        return tuple(slot for slot in self.slots if slot.is_active)

    @property
    def missing_slot_indices(self) -> tuple[int, ...]:
        return tuple(slot.index for slot in self.slots if slot.is_missing)

    @property
    def all_slots_sufficient(self) -> bool:
        active = self.active_slots
        return bool(active) and all(
            slot.is_sufficient and not slot.is_missing for slot in active
        )

    @property
    def is_all_orders_done(self) -> bool:
        return (
            self.orders_done is not None
            and self.orders_total is not None
            and self.orders_total > 0
            and self.orders_done >= self.orders_total
        )

    @property
    def can_submit(self) -> bool:
        return bool(
            self.is_panel
            and self.all_slots_sufficient
            and not self.is_all_orders_done
        )


@dataclass
class WeekOrderRunResult:
    """不差钱商人单次巡检的结构化执行回执。"""

    enabled: bool = False
    verified: bool = True
    event_open: bool = True
    orders_done: int | None = None
    orders_total: int | None = None
    remaining_seconds: int | None = None
    remaining_text: str = ""
    submitted_count: int = 0
    grand_prize_claimed: bool = False
    grand_prize_claimed_now: bool = False
    grand_prize_claimable: bool = False
    skip_animation_checked: bool = False
    missing_deficits: dict[str, int] = field(default_factory=dict)
    table_demands: dict[str, int] = field(default_factory=dict)
    yielded_to_higher_priority: bool = False
    yielding_sources: tuple[str, ...] = ()
    preempted: bool = False
    cooldown_kind: str = ""
    next_due_at_ms: int | None = None
    skipped_reason: str = ""
    error_reason: str = ""
    notes: tuple[str, ...] = ()

    @property
    def is_outer_complete(self) -> bool:
        return (
            self.orders_done is not None
            and self.orders_total is not None
            and self.orders_total > 0
            and self.orders_done >= self.orders_total
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "eventOpen": bool(self.event_open),
            "ordersDone": self.orders_done,
            "ordersTotal": self.orders_total,
            "remainingSeconds": self.remaining_seconds,
            "remainingText": self.remaining_text,
            "submittedCount": int(self.submitted_count),
            "grandPrizeClaimed": bool(self.grand_prize_claimed),
            "grandPrizeClaimable": bool(self.grand_prize_claimable),
            "missingDeficits": dict(self.missing_deficits),
            "yieldedToHigherPriority": bool(self.yielded_to_higher_priority),
            "yieldingSources": list(self.yielding_sources),
            "cooldownKind": self.cooldown_kind,
            "nextDueAtMs": self.next_due_at_ms,
            "skippedReason": self.skipped_reason,
            "errorReason": self.error_reason,
        }


def is_week_order_enabled(cfg_or_ctx: Any) -> bool:
    """读取 `desired_config["world"]["weekOrder"]["enabled"]`（严禁受 `buyMissing`/`speedUp` 影响）。"""
    if isinstance(cfg_or_ctx, Mapping):
        world = cfg_or_ctx.get("world")
    else:
        desired = getattr(cfg_or_ctx, "desired_config", None)
        if isinstance(desired, Mapping):
            world = desired.get("world")
        elif hasattr(cfg_or_ctx, "get_config_slice"):
            world = cfg_or_ctx.get_config_slice("world")
        else:
            world = None
    if not isinstance(world, Mapping):
        return False
    week_order = world.get("weekOrder")
    if not isinstance(week_order, Mapping):
        return False
    return bool(week_order.get("enabled", False))


__all__ = [
    "ACTIVITY_CARD_NAME",
    "ENTRY_DIAG_HARD_FAIL_REASONS",
    "FACT_FACTORY_SNAPSHOT",
    "MAX_RIGHT_COL_SCROLLS",
    "MAX_WEEK_ORDER_LOOP_ITERATIONS",
    "MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT",
    "RIGHT_COL_BOTTOM_MAD_THRESHOLD",
    "RIGHT_COL_DIFF_ROI",
    "RIGHT_COL_NUDGE_END_Y",
    "RIGHT_COL_NUDGE_START_Y",
    "RIGHT_COL_SCROLL_DURATION_S",
    "RIGHT_COL_SCROLL_END_Y",
    "RIGHT_COL_SCROLL_MAX_BEND_PX",
    "RIGHT_COL_SCROLL_START_Y",
    "WEEK_ORDER_COMPLETED_BUFFER_MS",
    "WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS",
    "WEEK_ORDER_COOLDOWN_KEY",
    "WEEK_ORDER_COOLDOWN_KIND_COMPLETED",
    "WEEK_ORDER_COOLDOWN_KIND_INACTIVE",
    "WEEK_ORDER_COOLDOWN_KIND_KEY",
    "WEEK_ORDER_GRAND_PRIZE_BADGE_ROI",
    "WEEK_ORDER_GRAND_PRIZE_PT",
    "WEEK_ORDER_GRAND_PRIZE_ROI",
    "WEEK_ORDER_HINT_ROI",
    "WEEK_ORDER_INACTIVE_SLEEP_MS",
    "WEEK_ORDER_MODULE_ID",
    "WEEK_ORDER_PROGRESS_NUM_ROI",
    "WEEK_ORDER_PROGRESS_ROI",
    "WEEK_ORDER_REMAINING_ROI",
    "WEEK_ORDER_RUNTIME_SNAPSHOT_KEY",
    "WEEK_ORDER_SKIP_ANIM_PT",
    "WEEK_ORDER_SKIP_ANIM_ROI",
    "WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI",
    "WEEK_ORDER_SLOT_CARD_ROIS",
    "WEEK_ORDER_SLOT_COUNT_ROIS",
    "WEEK_ORDER_SLOT_COUNT_Y_RANGE",
    "WEEK_ORDER_SUBMIT_BADGE_ROI",
    "WEEK_ORDER_SUBMIT_BTN_BBOX",
    "WEEK_ORDER_SUBMIT_BTN_PT",
    "WEEK_ORDER_TASK_ID",
    "WEEK_ORDER_TITLE_ROI",
    "WEEK_ORDER_TOTAL_ORDERS_DEFAULT",
    "WeekOrderPanelSnapshot",
    "WeekOrderRunResult",
    "WeekOrderSlotState",
    "is_week_order_enabled",
]
