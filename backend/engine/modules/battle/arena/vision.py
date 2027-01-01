"""竞技场定时扫荡视觉解析、按钮三态分类、零黑名单安全点选择与冷却计算（ADR-0025 / #369）。"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.battle._challenge_vision import (
    TICKET_RATIO_RE,
    count_hsv_red_pixels,
    parse_challenge_tickets,
    parse_self_rank,
    read_battle_keep_tickets,
)
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    read_module_cooldown_ms,
)
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    crop_ref,
)
from backend.vision.ports import OcrLine

ARENA_MODULE_ID: str = "battle.arena"
ARENA_SWEEP_TASK_ID: str = "battle.arena:sweep"
ARENA_CARD_NAME: str = "竞技场"
ARENA_SWEEP_COOLDOWN_KEY: str = "sweep_next_due_at"
ARENA_SWEEP_COOLDOWN_FULL_KEY: str = f"{ARENA_MODULE_ID}:{ARENA_SWEEP_COOLDOWN_KEY}"

ARENA_SWEEP_INTERVAL_HOURS: int = 9
ARENA_SWEEP_INTERVAL_MS: int = ARENA_SWEEP_INTERVAL_HOURS * 3600 * 1000
MAX_ARENA_SWEEPS_PER_RUN: int = 15
ARENA_NO_CHANGE_LIMIT: int = 2

ARENA_DRAWER_ENTRY_PT: tuple[float, float] = (210.0, 1425.0)
ARENA_SWEEP_CLICK_SAFE_RADIUS_PX: float = 4.0

ARENA_TITLE_ROI: tuple[int, int, int, int] = (280, 120, 620, 240)
ARENA_SUBTITLE_ROI: tuple[int, int, int, int] = (250, 270, 650, 325)
ARENA_TICKET_ROI: tuple[int, int, int, int] = (10, 118, 185, 178)
ARENA_OPPONENT_BTNS_ROI: tuple[int, int, int, int] = (610, 350, 845, 1320)
ARENA_SWEEP_TOAST_ROI: tuple[int, int, int, int] = (120, 580, 800, 760)
ARENA_SELF_FOOTER_ROI: tuple[int, int, int, int] = (150, 1330, 520, 1465)

ARENA_BTN_X1: int = 626
ARENA_BTN_X2: int = 827
ARENA_SWEEP_SAFE_X_CANDIDATES: tuple[float, ...] = (680.0, 668.0, 660.0, 642.0, 636.0)

ARENA_BTN_ACTIVE_RED_MIN_PX: int = 4_000
ARENA_BTN_ACTIVE_GREY_MAX_PX: int = 8_000
ARENA_BTN_DISABLED_RED_MAX_PX: int = 1_000
ARENA_BTN_DISABLED_GREY_MIN_PX: int = 6_000

ARENA_TITLE_KEYWORDS: tuple[str, ...] = ("竞技场",)
ARENA_SUBTITLE_KEYWORDS: tuple[str, ...] = ("结算排行奖励", "排行奖励", "23点59分")
ARENA_EXPLICIT_NOOP_KEYWORDS: tuple[str, ...] = ("暂未开启", "未解锁", "结算中", "休赛期")
ARENA_SWEEP_BTN_KEYWORD: str = "扫荡"
ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "挑战",
    "购买",
    "钻石",
    "刷新",
    "商店",
    "充值",
)
ARENA_SWEEP_TOAST_KEYWORDS: tuple[str, ...] = (
    "扫荡成功",
    "今日奖励次数",
    "竞技币",
)

_DAILY_REWARD_COUNT_RE = re.compile(r"今日奖励次数\s*[:：]?\s*(\d+\s*/\s*\d+)")


class ArenaSweepButtonState(str, Enum):
    """竞技场右侧「扫荡」按钮视觉激活态。"""

    ACTIVE_RED = "active_red"
    DISABLED_GREY = "disabled_grey"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ArenaSweepButtonCandidate:
    """竞技场对手列表内检测到的单个「扫荡」按钮候选。"""

    text: str
    text_bbox: tuple[int, int, int, int]
    btn_bbox: tuple[int, int, int, int]
    click_pt: tuple[float, float]
    visual_state: ArenaSweepButtonState
    red_px: int
    grey_px: int


@dataclass(frozen=True)
class ArenaSweepResult:
    """竞技场定时扫荡单轮执行观测与回执。"""

    enabled: bool
    sweeps_done: int = 0
    tickets_before: int | None = None
    tickets_after: int | None = None
    tickets_max: int | None = None
    keep_tickets: int = 0
    rank_text: str | None = None
    daily_reward_progress: str | None = None
    next_due_at_ms: int | None = None
    preempted: bool = False
    skipped_reason: str | None = None


def parse_arena_tickets(text: str) -> tuple[int, int] | None:
    """解析左上角挑战券数量（如 `1/10`、`0/10`、`12/10`，委托挑战域共享解析原语）。"""
    return parse_challenge_tickets(text, allow_overflow=True)


parse_arena_self_rank = parse_self_rank


def parse_arena_daily_reward_progress(text: str) -> str | None:
    """解析扫荡成功飘字中的今日奖励次数（兼容实机 OCR 换行错序）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    m = _DAILY_REWARD_COUNT_RE.search(cleaned)
    if m:
        return re.sub(r"\s+", "", m.group(1))
    if "今日奖励次数" in cleaned:
        ratio_m = TICKET_RATIO_RE.search(cleaned)
        if ratio_m:
            return f"{int(ratio_m.group(1))}/{int(ratio_m.group(2))}"
    return None


def classify_arena_sweep_button(
    frame_bgr: np.ndarray,
    btn_bbox: tuple[int, int, int, int],
) -> tuple[ArenaSweepButtonState, int, int]:
    """基于 HSV 红色/灰色像素统计判断「扫荡」按钮为激活红、禁用灰或未知。"""
    crop = crop_ref(frame_bgr, *btn_bbox)
    if crop is None or crop.size == 0:
        return ArenaSweepButtonState.UNKNOWN, 0, 0
    red_px = count_hsv_red_pixels(
        frame_bgr, btn_bbox, h_low_max=12, h_high_min=168, s_min=80, v_min=80
    )
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    grey_px = int(np.sum((s < 40) & (v >= 50) & (v <= 170)))
    if red_px >= ARENA_BTN_ACTIVE_RED_MIN_PX and grey_px < ARENA_BTN_ACTIVE_GREY_MAX_PX:
        return ArenaSweepButtonState.ACTIVE_RED, red_px, grey_px
    if red_px < ARENA_BTN_DISABLED_RED_MAX_PX and grey_px >= ARENA_BTN_DISABLED_GREY_MIN_PX:
        return ArenaSweepButtonState.DISABLED_GREY, red_px, grey_px
    return ArenaSweepButtonState.UNKNOWN, red_px, grey_px


def _is_point_outside_forbidden_zones(
    x: float,
    y: float,
    *,
    safe_radius_px: float = ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
) -> bool:
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        if (
            (x + safe_radius_px >= zone.x1)
            and (x - safe_radius_px <= zone.x2)
            and (y + safe_radius_px >= zone.y1)
            and (y - safe_radius_px <= zone.y2)
        ):
            return False
    return True


def pick_safe_arena_sweep_click(
    y_center: float,
    *,
    safe_radius_px: float = ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
) -> tuple[float, float] | None:
    """为任意行高的「扫荡」按钮选择按钮左侧、且半径外 0 命中全部 10 类付费硬黑名单的安全点击点。"""
    clamped_y = max(360.0, min(float(REF_WIN_H - 120), float(y_center)))
    for x in ARENA_SWEEP_SAFE_X_CANDIDATES:
        if _is_point_outside_forbidden_zones(x, clamped_y, safe_radius_px=safe_radius_px):
            return (x, clamped_y)
    return None


def _to_full_frame_bbox(
    line_bbox: tuple[int, int, int, int],
    roi: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    rx1, ry1, rx2, ry2 = roi
    bx1, by1, bx2, by2 = line_bbox
    if bx2 <= (rx2 - rx1 + 8) and by2 <= (ry2 - ry1 + 8):
        return (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)
    return (bx1, by1, bx2, by2)


def find_arena_sweep_buttons(
    lines: Sequence[OcrLine],
    roi: tuple[int, int, int, int],
    frame_bgr: np.ndarray,
) -> tuple[ArenaSweepButtonCandidate, ...]:
    """从右侧按钮列 OCR 结果中定位全部「扫荡」按钮并附带安全点击点与视觉激活态。"""
    candidates: list[ArenaSweepButtonCandidate] = []
    for line in lines:
        txt = str(line.text or "").strip()
        if not txt or ARENA_SWEEP_BTN_KEYWORD not in txt:
            continue
        if any(bad in txt for bad in ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS):
            continue
        tx1, ty1, tx2, ty2 = _to_full_frame_bbox(line.bbox, roi)
        if tx2 < ARENA_BTN_X1 - 20 or ty1 < 340 or ty2 > 1330:
            continue
        btn_y1 = max(350, min(REF_WIN_H - 2, ty1 - 13))
        btn_y2 = max(btn_y1 + 40, min(1320, ty1 + 78))
        btn_bbox = (
            max(0, ARENA_BTN_X1),
            btn_y1,
            min(REF_WIN_W, ARENA_BTN_X2),
            btn_y2,
        )
        raw_y_mid = (ty1 + ty2) / 2.0 + 12.0
        y_mid = max(float(btn_y1 + 14), min(float(btn_y2 - 14), raw_y_mid))
        click_pt = pick_safe_arena_sweep_click(y_mid)
        if click_pt is None:
            continue
        vis_state, red_px, grey_px = classify_arena_sweep_button(frame_bgr, btn_bbox)
        candidates.append(
            ArenaSweepButtonCandidate(
                text=txt,
                text_bbox=(tx1, ty1, tx2, ty2),
                btn_bbox=btn_bbox,
                click_pt=click_pt,
                visual_state=vis_state,
                red_px=red_px,
                grey_px=grey_px,
            )
        )
    return tuple(candidates)


def compute_next_arena_sweep_due_ms(
    now_ms: int,
    *,
    remaining_tickets: int | None = None,
    max_tickets: int | None = None,
) -> int:
    """计算下一次竞技场扫荡到期时间戳（默认 0 余票时精确 9 小时；留票 >0 时防满 10 溢出）。"""
    now_i = int(now_ms)
    if (
        remaining_tickets is not None
        and max_tickets is not None
        and not isinstance(remaining_tickets, bool)
        and not isinstance(max_tickets, bool)
        and int(remaining_tickets) > 0
        and int(max_tickets) >= 2
    ):
        safe_hours = max(
            1,
            min(ARENA_SWEEP_INTERVAL_HOURS, int(max_tickets) - 1 - int(remaining_tickets)),
        )
        return now_i + safe_hours * 3600 * 1000
    return now_i + ARENA_SWEEP_INTERVAL_MS


def is_arena_sweep_enabled(cfg_source: Any) -> bool:
    arena_cfg = cfg_source.get_config_slice("battle", "arena")
    if not isinstance(arena_cfg, Mapping):
        return False
    return bool(arena_cfg.get("enabled", False)) and bool(arena_cfg.get("sweep", False))


def read_arena_keep_tickets(cfg_source: Any) -> int:
    return read_battle_keep_tickets(cfg_source, "arena")


def read_arena_sweep_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = ARENA_MODULE_ID,
) -> int | None:
    """读取持久化或内存态中的竞技场扫荡下次到期时间戳（ms）。"""
    return read_module_cooldown_ms(runtime_state, module_id, ARENA_SWEEP_COOLDOWN_KEY)


async def persist_arena_sweep_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """将下次竞技场扫荡冷却时间戳持久化写入 `cooldowns_json` 并同步上下文。"""
    await persist_module_cooldowns(
        ctx,
        module_id,
        {ARENA_SWEEP_COOLDOWN_KEY: int(next_due_at_ms)},
    )


__all__ = [
    "ARENA_BTN_ACTIVE_GREY_MAX_PX",
    "ARENA_BTN_ACTIVE_RED_MIN_PX",
    "ARENA_BTN_DISABLED_GREY_MIN_PX",
    "ARENA_BTN_DISABLED_RED_MAX_PX",
    "ARENA_BTN_X1",
    "ARENA_BTN_X2",
    "ARENA_CARD_NAME",
    "ARENA_DRAWER_ENTRY_PT",
    "ARENA_EXPLICIT_NOOP_KEYWORDS",
    "ARENA_MODULE_ID",
    "ARENA_NO_CHANGE_LIMIT",
    "ARENA_OPPONENT_BTNS_ROI",
    "ARENA_SELF_FOOTER_ROI",
    "ARENA_SUBTITLE_KEYWORDS",
    "ARENA_SUBTITLE_ROI",
    "ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS",
    "ARENA_SWEEP_BTN_KEYWORD",
    "ARENA_SWEEP_CLICK_SAFE_RADIUS_PX",
    "ARENA_SWEEP_COOLDOWN_FULL_KEY",
    "ARENA_SWEEP_COOLDOWN_KEY",
    "ARENA_SWEEP_INTERVAL_HOURS",
    "ARENA_SWEEP_INTERVAL_MS",
    "ARENA_SWEEP_SAFE_X_CANDIDATES",
    "ARENA_SWEEP_TASK_ID",
    "ARENA_SWEEP_TOAST_KEYWORDS",
    "ARENA_SWEEP_TOAST_ROI",
    "ARENA_TICKET_ROI",
    "ARENA_TITLE_KEYWORDS",
    "ARENA_TITLE_ROI",
    "ArenaSweepButtonCandidate",
    "ArenaSweepButtonState",
    "ArenaSweepResult",
    "MAX_ARENA_SWEEPS_PER_RUN",
    "classify_arena_sweep_button",
    "compute_next_arena_sweep_due_ms",
    "find_arena_sweep_buttons",
    "is_arena_sweep_enabled",
    "parse_arena_daily_reward_progress",
    "parse_arena_self_rank",
    "parse_arena_tickets",
    "persist_arena_sweep_cooldown",
    "pick_safe_arena_sweep_click",
    "read_arena_keep_tickets",
    "read_arena_sweep_next_due_ms",
]
