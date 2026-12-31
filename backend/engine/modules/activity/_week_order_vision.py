"""不差钱商人（`activity.weekOrder`）纯视觉标定常量与面板解析层（基准 894×1674）。

实机标定依据：`data/runtime-artifacts/fixtures/week_order_live/`（#312 / #313）：
- 标题 `不差钱商人` `(45, 110, 330, 195)`、进度 `完成全部订单领大奖 <done>/<total>` `(45, 280, 440, 345)`、
  剩余时间 `(730, 280, 875, 345)`、下方提示栏 `(250, 1230, 650, 1295)`；
- 底部「全部交货」边框 `x=[334..563], y=[1528..1617]`，安全点击点 `(525.0, 1572.0)` 严格避开
  `factory_auto_produce_vip (x2=480)`，半径 8px 内 0 命中全部 `DEFAULT_FORBIDDEN_CLICK_ZONES`；
- 右上角红 `!` 感叹号检测 ROI `(530, 1500, 585, 1555)`；
- 「跳过动画」复选框 `(675.0, 1572.0)` 与绿对勾检测 ROI `(645, 1540, 705, 1605)`；
- 中心大奖 `(447.0, 795.0)`、卡片 ROI `(370, 710, 525, 875)` 与右上角提示角标 ROI `(490, 695, 545, 745)`；
- 下方 5 槽当前订单区：卡片 ROI 与数字条 `y=1440..1485` 按亮绿色 (`green_px`) vs 纯白色 (`white_px`)
  严格判别够交/缺料，并按有效数字像素兼容更少槽位订单。
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 1. 894×1674 基准标定 ROI 与安全点击坐标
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

# 像素统计阈值（实机：够交 green_px 101~146 / white_px 0；缺料 white_px 89 / green_px 0；
# 红 ! red_px 675 vs 0；跳过动画已勾 green_px 411 vs 0；中心大奖已领绿对勾 >= 250 vs 0）
_SLOT_GREEN_MIN_PX = 40
_SLOT_WHITE_MIN_PX = 30
_SLOT_GREEN_NOISE_MAX_PX = 20
_SUBMIT_RED_BADGE_MIN_PX = 120
_SKIP_ANIM_GREEN_MIN_PX = 100
_GRAND_PRIZE_CLAIMED_GREEN_MIN_PX = 250
_GRAND_PRIZE_BADGE_RED_MIN_PX = 120

_PROGRESS_FRACTION_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_CLOCK_HMS_RE = re.compile(r"(\d{1,3})\s*[:：]\s*(\d{1,2})\s*[:：]\s*(\d{1,2})")
_CLOCK_MS_RE = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{1,2})")
_CN_DAY_RE = re.compile(r"(\d+)\s*天")
_CN_HOUR_RE = re.compile(r"(\d+)\s*(?:小时|小時|时|時)")
_CN_MIN_RE = re.compile(r"(\d+)\s*(?:分钟|分鐘|分)")
_CN_SEC_RE = re.compile(r"(\d+)\s*秒")


# ---------------------------------------------------------------------------
# 2. 数据结构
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


# ---------------------------------------------------------------------------
# 3. 纯图像与文本解析函数
# ---------------------------------------------------------------------------


def _count_red_pixels(roi_bgr: np.ndarray) -> int:
    if roi_bgr is None or roi_bgr.size == 0:
        return 0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([168, 120, 120]), np.array([180, 255, 255]))
    return int(cv2.countNonZero(cv2.bitwise_or(m1, m2)))


def _count_green_pixels(
    roi_bgr: np.ndarray, *, h_lo: int = 35, s_lo: int = 100, v_lo: int = 120
) -> int:
    if roi_bgr is None or roi_bgr.size == 0:
        return 0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([h_lo, s_lo, v_lo]), np.array([85, 255, 255]))
    return int(cv2.countNonZero(mask))


def _count_white_pixels(roi_bgr: np.ndarray) -> int:
    if roi_bgr is None or roi_bgr.size == 0:
        return 0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 215]), np.array([180, 45, 255]))
    return int(cv2.countNonZero(mask))


def has_submit_red_badge(frame_bgr: np.ndarray) -> bool:
    """检测「全部交货」按钮右上角是否存在红色 `!` 感叹号角标。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    roi = crop_ref(frame_bgr, *WEEK_ORDER_SUBMIT_BADGE_ROI)
    return _count_red_pixels(roi) >= _SUBMIT_RED_BADGE_MIN_PX


def is_skip_animation_checked(frame_bgr: np.ndarray) -> bool:
    """检测右下角「跳过动画」复选框是否已点亮亮绿色对勾。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    roi = crop_ref(frame_bgr, *WEEK_ORDER_SKIP_ANIM_ROI)
    return (
        _count_green_pixels(roi, h_lo=32, s_lo=95, v_lo=110) >= _SKIP_ANIM_GREEN_MIN_PX
    )


def is_grand_prize_claimed(frame_bgr: np.ndarray) -> bool:
    """检测中间 2×2 中心大奖是否已打上已领取亮绿色对勾。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    roi = crop_ref(frame_bgr, *WEEK_ORDER_GRAND_PRIZE_ROI)
    return _count_green_pixels(roi) >= _GRAND_PRIZE_CLAIMED_GREEN_MIN_PX


def is_grand_prize_claimable(
    frame_bgr: np.ndarray,
    *,
    orders_done: int | None = None,
    orders_total: int | None = None,
) -> bool:
    """判断中心大奖是否处于可领取态（未打绿对勾，且外圈订单已全部完成或亮出红点角标）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    if is_grand_prize_claimed(frame_bgr):
        return False
    if (
        orders_done is not None
        and orders_total is not None
        and orders_total > 0
    ):
        return orders_done >= orders_total
    badge_roi = crop_ref(frame_bgr, *WEEK_ORDER_GRAND_PRIZE_BADGE_ROI)
    return _count_red_pixels(badge_roi) >= _GRAND_PRIZE_BADGE_RED_MIN_PX


def inspect_week_order_slots(
    frame_bgr: np.ndarray,
    *,
    include_empty: bool = False,
) -> tuple[WeekOrderSlotState, ...]:
    """解析下方订单槽位的亮绿（够交）vs 纯白（缺料）数字态，默认按有效数字像素过滤空槽。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return ()
    slots: list[WeekOrderSlotState] = []
    for idx, (card_roi, count_roi) in enumerate(
        zip(WEEK_ORDER_SLOT_CARD_ROIS, WEEK_ORDER_SLOT_COUNT_ROIS, strict=True)
    ):
        strip = crop_ref(frame_bgr, *count_roi)
        green_px = _count_green_pixels(strip)
        white_px = _count_white_pixels(strip)
        is_sufficient = green_px >= _SLOT_GREEN_MIN_PX and green_px > white_px * 2
        is_missing = (
            not is_sufficient
            and white_px >= _SLOT_WHITE_MIN_PX
            and green_px < _SLOT_GREEN_NOISE_MAX_PX
        )
        is_active = is_sufficient or is_missing
        state = WeekOrderSlotState(
            index=idx,
            card_roi=card_roi,
            count_roi=count_roi,
            green_px=green_px,
            white_px=white_px,
            is_active=is_active,
            is_sufficient=is_sufficient,
            is_missing=is_missing,
        )
        if include_empty or is_active:
            slots.append(state)
    return tuple(slots)


def parse_week_order_progress(text: str) -> tuple[int, int] | None:
    """解析活动完成进度文本，如 `'完成全部订单领大奖12/32'` -> `(12, 32)`。"""
    if not text:
        return None
    m = _PROGRESS_FRACTION_RE.search(text)
    if not m:
        return None
    done = int(m.group(1))
    total = int(m.group(2))
    if total <= 0 or done < 0 or done > total:
        return None
    return done, total


def parse_week_order_remaining_seconds(text: str) -> int | None:
    """解析活动剩余时间文本为剩余秒数（支持 `5天`、`3天10小时`、`10小时43分`、`02:15:30` 等）。"""
    if not text:
        return None
    compact = "".join(str(text).split())
    if not compact:
        return None

    m_hms = _CLOCK_HMS_RE.search(compact)
    if m_hms:
        hours, mins, secs = int(m_hms.group(1)), int(m_hms.group(2)), int(m_hms.group(3))
        if mins < 60 and secs < 60:
            return hours * 3600 + mins * 60 + secs
        return None

    m_ms = _CLOCK_MS_RE.search(compact)
    if m_ms:
        mins, secs = int(m_ms.group(1)), int(m_ms.group(2))
        if secs < 60:
            return mins * 60 + secs
        return None

    days_m = _CN_DAY_RE.search(compact)
    hours_m = _CN_HOUR_RE.search(compact)
    mins_m = _CN_MIN_RE.search(compact)
    secs_m = _CN_SEC_RE.search(compact)
    if not any((days_m, hours_m, mins_m, secs_m)):
        return None

    total = 0
    if days_m:
        total += int(days_m.group(1)) * 86400
    if hours_m:
        total += int(hours_m.group(1)) * 3600
    if mins_m:
        total += int(mins_m.group(1)) * 60
    if secs_m:
        total += int(secs_m.group(1))
    return total


def _join_ocr_text(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
) -> str:
    lines = ocr_roi(ctx, frame, roi, roi_name=roi_name)
    return "".join(str(ln.text or "").strip() for ln in lines if str(ln.text or "").strip())


def observe_week_order_panel(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> WeekOrderPanelSnapshot:
    """综合观测「不差钱商人」主面板：标题、进度、倒计时、槽位齐备态、红 `!` 与跳过动画勾选态。"""
    title_text = _join_ocr_text(
        ctx, frame, WEEK_ORDER_TITLE_ROI, roi_name="week_order_title"
    )
    progress_text = _join_ocr_text(
        ctx, frame, WEEK_ORDER_PROGRESS_ROI, roi_name="week_order_progress"
    )
    remaining_text = _join_ocr_text(
        ctx, frame, WEEK_ORDER_REMAINING_ROI, roi_name="week_order_remaining"
    )
    hint_text = _join_ocr_text(
        ctx, frame, WEEK_ORDER_HINT_ROI, roi_name="week_order_hint"
    )

    is_panel = (
        "不差钱商人" in title_text
        or "不差钱" in title_text
        or ("完成全部订单" in progress_text and "交付下列物品" in hint_text)
    )
    if not is_panel:
        return WeekOrderPanelSnapshot(
            is_panel=False,
            title_text=title_text,
            progress_text=progress_text,
            hint_text=hint_text,
            remaining_text=remaining_text,
        )

    parsed_progress = parse_week_order_progress(progress_text)
    if parsed_progress is None:
        # 实机偶发整行 OCR 粘连（如 13/32 -> 13月2），兜底读取右侧数字子区
        num_text = _join_ocr_text(
            ctx, frame, WEEK_ORDER_PROGRESS_NUM_ROI, roi_name="week_order_progress_num"
        )
        parsed_progress = parse_week_order_progress(num_text)
        if parsed_progress is not None and not progress_text:
            progress_text = num_text

    orders_done = parsed_progress[0] if parsed_progress is not None else None
    orders_total = parsed_progress[1] if parsed_progress is not None else None
    remaining_seconds = parse_week_order_remaining_seconds(remaining_text)
    slots = inspect_week_order_slots(frame.frame_bgr)
    submit_badge = has_submit_red_badge(frame.frame_bgr)
    skip_checked = is_skip_animation_checked(frame.frame_bgr)
    grand_claimed = is_grand_prize_claimed(frame.frame_bgr)
    grand_claimable = is_grand_prize_claimable(
        frame.frame_bgr,
        orders_done=orders_done,
        orders_total=orders_total,
    )

    return WeekOrderPanelSnapshot(
        is_panel=True,
        title_text=title_text,
        progress_text=progress_text,
        hint_text=hint_text,
        remaining_text=remaining_text,
        orders_done=orders_done,
        orders_total=orders_total,
        remaining_seconds=remaining_seconds,
        slots=slots,
        has_submit_badge=submit_badge,
        skip_animation_checked=skip_checked,
        grand_prize_claimed=grand_claimed,
        grand_prize_claimable=grand_claimable,
    )


__all__ = [
    "WEEK_ORDER_GRAND_PRIZE_BADGE_ROI",
    "WEEK_ORDER_GRAND_PRIZE_PT",
    "WEEK_ORDER_GRAND_PRIZE_ROI",
    "WEEK_ORDER_HINT_ROI",
    "WEEK_ORDER_PROGRESS_NUM_ROI",
    "WEEK_ORDER_PROGRESS_ROI",
    "WEEK_ORDER_REMAINING_ROI",
    "WEEK_ORDER_SKIP_ANIM_PT",
    "WEEK_ORDER_SKIP_ANIM_ROI",
    "WEEK_ORDER_SLOT_CARD_ROIS",
    "WEEK_ORDER_SLOT_COUNT_ROIS",
    "WEEK_ORDER_SLOT_COUNT_Y_RANGE",
    "WEEK_ORDER_SLOTS_DIAGNOSTIC_ROI",
    "WEEK_ORDER_SUBMIT_BADGE_ROI",
    "WEEK_ORDER_SUBMIT_BTN_BBOX",
    "WEEK_ORDER_SUBMIT_BTN_PT",
    "WEEK_ORDER_TITLE_ROI",
    "WEEK_ORDER_TOTAL_ORDERS_DEFAULT",
    "WeekOrderPanelSnapshot",
    "WeekOrderSlotState",
    "has_submit_red_badge",
    "inspect_week_order_slots",
    "is_grand_prize_claimable",
    "is_grand_prize_claimed",
    "is_skip_animation_checked",
    "observe_week_order_panel",
    "parse_week_order_progress",
    "parse_week_order_remaining_seconds",
]
