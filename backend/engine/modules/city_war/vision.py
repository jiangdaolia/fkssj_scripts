"""城战（`cityWar.core`）纯视觉与 OCR 解析模块（无 I/O、无点击副作用，便于实机帧与合成帧单测）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence

import cv2
import numpy as np

from backend.engine.modules.city_war.layout import (
    CITY_POPUP_ACTION_RING_DY,
    CITY_WAR_CHEST_CIRCLE_Y,
    CITY_WAR_CHEST_COUNTDOWN_Y,
    CITY_WAR_CHEST_TRACK_ROI,
    CITY_WAR_FIRST_SHORTCUT_ICON_ROI,
    CITY_WAR_FIRST_SHORTCUT_MAX_Y,
    CITY_WAR_FIRST_SHORTCUT_PT,
    CITY_WAR_SHORTCUT_ICON_DY,
)
from backend.engine.modules.world import _io
from backend.engine.modules.world.layout import (
    FLEET_SELECT_MAX_ROWS,
    FLEET_SELECT_ROW_HEIGHT,
    WORLD_FLEET_BAR_SLOT0_X,
    WORLD_FLEET_BAR_SLOT0_X_3FLEETS,
    WORLD_FLEET_BAR_SLOT_PITCH,
    fleet_select_row_top,
)

_MMSS_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
_HHMMSS_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:\s*[:：]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：]\s*)(\d{2})(?!\d)"
)
_IDLE_TEXT_RE = re.compile(r"空.{0,2}中|空闲")
_GARRISON_KEYWORDS: tuple[str, ...] = ("驻防", "驻守")

# 宝箱视觉判别阈值（实测自 2026-12-22 城市争夺战弹窗实机帧）
_CHEST_GREEN_CHECK_HSV = ((35, 110, 120), (85, 255, 255))
_CHEST_GREEN_CHECK_MIN_PX = 350
_CHEST_GOLD_RING_HSV = ((14, 120, 140), (34, 255, 255))
_CHEST_GOLD_RING_MIN_PX = 400
# 宝箱间右侧 `>` 白色/浅紫箭头像素（位于圆心右方 [cx+50, cx+102]）
_CHEVRON_WHITE_HSV = ((0, 0, 210), (180, 65, 255))
_CHEVRON_WHITE_MIN_PX = 45
_CHEST_MIN_FULL_X = 165
_CHEST_MAX_FULL_X = 735
_CHEST_RIGHT_CLIPPED_X = 720
_CHEST_CIRCLE_RADIUS = 50


class CityWarFleetState(str, Enum):
    """世界大地图左下「我的舰队」单槽城战细分状态。"""

    IDLE = "idle"
    GARRISONED = "garrisoned"  # 驻防中（城战期间可响应左上第 1 顺位快捷入口直接转场出征）
    COUNTDOWN = "countdown"
    ACTIVE_BUSY = "active_busy"  # 备战中 / 交战中 / 战斗中 / 行军 / 维修（非空闲非驻防且非倒计时 -> 5 秒轮询）
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CityWarFleetSlot:
    index: int
    state: CityWarFleetState
    countdown_s: int | None = None
    raw_text: str = ""


@dataclass(frozen=True)
class CityWarShortcut:
    """世界大地图左上城战攻防快捷入口（只操作第一个）。"""

    label: str
    action: Literal["attack", "defend"]
    click_pt: tuple[float, float]
    bbox: tuple[int, int, int, int]
    is_visual_fallback: bool = False


@dataclass(frozen=True)
class CityPopupAction:
    """城市弹窗底部圆环动作（进攻 / 防守）。"""

    city_title: str
    action: Literal["attack", "defend"]
    action_word: str
    click_pt: tuple[float, float]


@dataclass(frozen=True)
class FleetDurabilityRow:
    """`选择舰队` 弹窗单行耐久与维修按钮观测。"""

    index: int
    is_idle: bool
    has_countdown: bool
    low_durability: bool
    has_repair_button: bool
    repair_pt: tuple[float, float] | None = None
    is_garrisoned: bool = False


class ChestState(str, Enum):
    CLAIMED = "claimed"
    CLAIMABLE = "claimable"
    COUNTDOWN = "countdown"
    LOCKED = "locked"


@dataclass(frozen=True)
class ChestSlot:
    """`城市争夺战` 在线奖励轨道中单个可见宝箱状态。"""

    center_x: int
    center_y: int
    state: ChestState
    has_right_chevron: bool
    right_edge_clipped: bool = False
    countdown_s: int | None = None

    @property
    def is_last_chest(self) -> bool:
        """第 7 个（最后一个）宝箱右侧不存在 `>` 箭头且未被视口右缘裁切，严禁领取。"""
        return (not self.has_right_chevron) and (not self.right_edge_clipped)

    @property
    def safe_to_claim(self) -> bool:
        """仅当可领且右侧明确存在 `>` 箭头（绝非第 7 个）时允许领取。"""
        return self.state is ChestState.CLAIMABLE and self.has_right_chevron


@dataclass(frozen=True)
class ChestModalScan:
    """`城市争夺战` 弹窗整体观测结果。"""

    modal_open: bool
    war_active: bool
    slots: tuple[ChestSlot, ...] = ()
    next_claimable_countdown_s: int | None = None

    @property
    def claimable_non_last(self) -> tuple[ChestSlot, ...]:
        return tuple(s for s in self.slots if s.safe_to_claim)

    @property
    def has_unverified_right_claimable(self) -> bool:
        return any(
            s.state is ChestState.CLAIMABLE and s.right_edge_clipped for s in self.slots
        )


# ---------------------------------------------------------------------------
# 1. 世界大地图左下「我的舰队」三态细分解析
# ---------------------------------------------------------------------------


def parse_fleet_bar_state(text: str) -> tuple[CityWarFleetState, int | None] | None:
    """解析单槽状态文本：空闲 / 驻防 / 倒计时 MM:SS / 非空闲非驻防非倒计时（备战/交战/行军/维修）。"""
    compact = re.sub(r"\s+", "", str(text or ""))
    if not compact:
        return None
    if _IDLE_TEXT_RE.search(compact):
        return CityWarFleetState.IDLE, None
    match = _MMSS_RE.search(compact)
    if match is not None:
        return CityWarFleetState.COUNTDOWN, int(match.group(1)) * 60 + int(
            match.group(2)
        )
    if any(kw in compact for kw in _GARRISON_KEYWORDS):
        return CityWarFleetState.GARRISONED, None
    if any(kw in compact for kw in ("备战", "交战", "战斗", "行军", "维修")):
        return CityWarFleetState.ACTIVE_BUSY, None
    return None


def _select_slot0_x(centers_x: Sequence[float], *, max_fleets: int) -> float:
    candidates = (WORLD_FLEET_BAR_SLOT0_X, WORLD_FLEET_BAR_SLOT0_X_3FLEETS)
    best_x = WORLD_FLEET_BAR_SLOT0_X_3FLEETS
    best_score = float("inf")
    for anchor_x in candidates:
        residual = 0.0
        valid = True
        for cx in centers_x:
            idx = int(round((cx - anchor_x) / WORLD_FLEET_BAR_SLOT_PITCH))
            if idx < 0 or idx >= max_fleets:
                valid = False
                break
            expected = anchor_x + idx * WORLD_FLEET_BAR_SLOT_PITCH
            residual += (cx - expected) ** 2
        if valid and residual < best_score:
            best_score = residual
            best_x = anchor_x
    return best_x


def parse_city_war_fleet_bar(
    lines: Sequence[_io.WorldOcrLine],
    *,
    max_fleets: int = 3,
) -> tuple[CityWarFleetSlot, ...] | None:
    """从左下 `WORLD_FLEET_BAR_ROI` OCR 行中解析最多 3 支舰队的城战状态。"""
    compact_all = "".join(ln.compact for ln in lines)
    if not ("舰队" in compact_all or "我的" in compact_all):
        return None
    parsed: list[tuple[float, CityWarFleetState, int | None, str]] = []
    for ln in lines:
        res = parse_fleet_bar_state(ln.compact)
        if res is None:
            continue
        st, sec = res
        parsed.append((float(ln.center[0]), st, sec, ln.compact))
    if not parsed:
        return None
    slot0_x = _select_slot0_x([p[0] for p in parsed], max_fleets=max_fleets)
    slots: dict[int, CityWarFleetSlot] = {}
    for cx, st, sec, raw in parsed:
        idx = int(round((cx - slot0_x) / WORLD_FLEET_BAR_SLOT_PITCH))
        if idx < 0 or idx >= max_fleets or idx in slots:
            continue
        slots[idx] = CityWarFleetSlot(
            index=idx, state=st, countdown_s=sec, raw_text=raw
        )
    if not slots:
        return None
    count = max(max(slots) + 1, min(max_fleets, len(slots)))
    return tuple(
        slots.get(i, CityWarFleetSlot(index=i, state=CityWarFleetState.UNKNOWN))
        for i in range(count)
    )


# ---------------------------------------------------------------------------
# 2. 世界大地图左上城战状态与攻防快捷入口
# ---------------------------------------------------------------------------


def parse_city_war_status_active(lines: Sequence[_io.WorldOcrLine]) -> bool:
    """检测左上小地图下方是否显示「城战进行中」。"""
    joined = "".join(ln.compact for ln in lines)
    return "城战进行" in joined or "城战进" in joined


# 第 1 槽快捷入口图标红/蓝斜纹视觉判定阈值（实测进攻红条纹 >2100px、防守蓝条纹 >2500px、空背景 0px）
_SHORTCUT_ICON_MIN_PX = 400


def _detect_first_shortcut_icon_action(
    frame_bgr: np.ndarray,
) -> Literal["attack", "defend"] | None:
    """检测左上第 1 个快捷入口槽位是否存在红黑（进攻）或蓝黑（防守）图标。"""
    x1, y1, x2, y2 = CITY_WAR_FIRST_SHORTCUT_ICON_ROI
    if frame_bgr.shape[0] < y2 or frame_bgr.shape[1] < x2:
        return None
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 150, 120]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 150, 120]), np.array([180, 255, 255]))
    red_px = int(cv2.countNonZero(cv2.bitwise_or(red1, red2)))
    blue_px = int(
        cv2.countNonZero(
            cv2.inRange(hsv, np.array([105, 150, 140]), np.array([130, 255, 255]))
        )
    )
    if red_px >= _SHORTCUT_ICON_MIN_PX and red_px > blue_px:
        return "attack"
    if blue_px >= _SHORTCUT_ICON_MIN_PX and blue_px > red_px:
        return "defend"
    return None


def find_first_city_war_shortcut(
    lines: Sequence[_io.WorldOcrLine],
    *,
    frame_bgr: np.ndarray | None = None,
) -> CityWarShortcut | None:
    """仅锁定左上最上方第 1 个「进攻* / 防守*」快捷入口，严禁因第 1 条 OCR 失识别而静默降级点第 2 条。"""
    candidates: list[CityWarShortcut] = []
    for ln in lines:
        if ln.bbox[1] >= CITY_WAR_FIRST_SHORTCUT_MAX_Y:
            continue
        text = ln.compact
        if not text:
            continue
        action: Literal["attack", "defend"] | None = None
        if (
            text.startswith("进攻")
            or "进攻要塞" in text
            or "进攻堡垒" in text
            or "进攻城市" in text
            or "进攻营地" in text
            or any(kw in text for kw in ("攻要塞", "攻堡垒", "攻城市", "攻营地"))
        ):
            action = "attack"
        elif (
            text.startswith("防守")
            or "防守要塞" in text
            or "防守堡垒" in text
            or "防守城市" in text
            or "防守营地" in text
            or any(kw in text for kw in ("守要塞", "守堡垒", "守城市", "守营地"))
        ):
            action = "defend"
        if action is None:
            continue
        cx, cy = ln.center
        click_pt = (float(cx), max(450.0, float(cy) + CITY_WAR_SHORTCUT_ICON_DY))
        candidates.append(
            CityWarShortcut(
                label=text,
                action=action,
                click_pt=click_pt,
                bbox=ln.bbox,
            )
        )
    if candidates:
        candidates.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return candidates[0]
    if frame_bgr is not None:
        icon_action = _detect_first_shortcut_icon_action(frame_bgr)
        if icon_action is not None:
            return CityWarShortcut(
                label="首个攻城入口(视觉兜底)"
                if icon_action == "attack"
                else "首个守城入口(视觉兜底)",
                action=icon_action,
                click_pt=CITY_WAR_FIRST_SHORTCUT_PT,
                bbox=CITY_WAR_FIRST_SHORTCUT_ICON_ROI,
                is_visual_fallback=True,
            )
    return None


# ---------------------------------------------------------------------------
# 3. 城市弹窗底部圆环动作（进攻 / 防守）
# ---------------------------------------------------------------------------


def find_city_popup_action(
    title_lines: Sequence[_io.WorldOcrLine],
    ring_lines: Sequence[_io.WorldOcrLine],
    *,
    preferred_action: Literal["attack", "defend"] | None = None,
) -> CityPopupAction | None:
    """正向验明城市弹窗（`城市/要塞/堡垒/港口/据点`）并定位底部 `进攻` 或 `防守` 圆环按钮中心。

    过滤大世界顶部飘过的系统/联盟广播横幅（如 `斩获/连胜/宣战/宣占/集结/下令/恭喜/系统`），
    优先提取纯净的 `城市:xxx` 弹窗标题。
    """
    _TITLE_KEYWORDS = ("城市", "要塞", "堡垒", "港口", "城池", "据点")
    _BROADCAST_NOISE = (
        "斩获",
        "连胜",
        "宣战",
        "宣占",
        "集结",
        "下令",
        "副盟主",
        "盟主",
        "恭喜",
        "成功占领",
        "系统",
    )
    candidates = [
        ln for ln in title_lines if any(kw in ln.compact for kw in _TITLE_KEYWORDS)
    ]
    clean_candidates = [
        ln
        for ln in candidates
        if not any(noise in ln.compact for noise in _BROADCAST_NOISE)
    ]
    pool = clean_candidates or candidates
    title_line = min(
        pool,
        key=lambda ln: (0 if ln.compact.startswith("城市") else 1, len(ln.compact)),
        default=None,
    )
    if title_line is None:
        return None
    action_order: tuple[tuple[Literal["attack", "defend"], str], ...] = (
        (("defend", "防守"), ("defend", "前往"), ("defend", "驻防"), ("attack", "进攻"))
        if preferred_action == "defend"
        else (("attack", "进攻"), ("defend", "防守"), ("defend", "前往"))
    )
    for act, word in action_order:
        matched = next(
            (
                ln
                for ln in ring_lines
                if ln.compact == word or (word in ln.compact and len(ln.compact) <= 4)
            ),
            None,
        )
        if matched is None:
            continue
        cx = float(matched.center[0])
        ring_y = float(matched.bbox[1]) + CITY_POPUP_ACTION_RING_DY
        return CityPopupAction(
            city_title=title_line.compact,
            action=act,
            action_word=word,
            click_pt=(cx, ring_y),
        )
    return None


# ---------------------------------------------------------------------------
# 4. `选择舰队` 弹窗耐久与免费维修观测
# ---------------------------------------------------------------------------


def inspect_fleet_select_durability(
    lines: Sequence[_io.WorldOcrLine],
    *,
    max_rows: int = FLEET_SELECT_MAX_ROWS,
) -> dict[int, FleetDurabilityRow]:
    """从 `选择舰队` 弹窗 OCR 行中逐行提取空闲态、`耐久不足` 与右侧 `维修` 按钮。"""
    result: dict[int, FleetDurabilityRow] = {}
    for idx in range(max(1, int(max_rows))):
        top = fleet_select_row_top(idx)
        bottom = top + FLEET_SELECT_ROW_HEIGHT + 12
        row_lines = [ln for ln in lines if top <= ln.center[1] < bottom]
        if not row_lines:
            continue
        is_idle = any(_IDLE_TEXT_RE.search(ln.compact) for ln in row_lines)
        is_garrisoned = any(
            kw in ln.compact for ln in row_lines for kw in _GARRISON_KEYWORDS
        )
        has_countdown = any(_MMSS_RE.search(ln.compact) for ln in row_lines)
        low_dur = any(
            "耐久不足" in ln.compact or "耐久" in ln.compact for ln in row_lines
        )
        repair_line = next(
            (
                ln
                for ln in row_lines
                if ln.compact == "维修" and 710.0 <= ln.center[0] <= 855.0
            ),
            None,
        )
        result[idx] = FleetDurabilityRow(
            index=idx,
            is_idle=is_idle and not has_countdown,
            has_countdown=has_countdown,
            low_durability=low_dur,
            has_repair_button=repair_line is not None,
            repair_pt=repair_line.center if repair_line is not None else None,
            is_garrisoned=is_garrisoned and not has_countdown and not is_idle,
        )
    return result


# ---------------------------------------------------------------------------
# 5. `城市争夺战` 在线奖励 7 宝箱视觉解析（严格排除第 7 个）
# ---------------------------------------------------------------------------


def _parse_hhmmss(text: str) -> int | None:
    match = _HHMMSS_RE.search(str(text or ""))
    if match is None:
        return None
    raw_m = match.group(2) if match.group(2) is not None else match.group(3)
    h, m, s = int(match.group(1)), int(raw_m), int(match.group(4))
    return h * 3600 + m * 60 + s


def _detect_chest_centers_x(frame_bgr: np.ndarray) -> list[int]:
    """在宝箱轨道内沿 x 轴定位完整可见的圆形宝箱中心横坐标（兼容金色已领/可领、倒计时与灰色未解锁）。"""
    x1, y1, x2, y2 = CITY_WAR_CHEST_TRACK_ROI
    # 取圆心上下带 [1005, 1060]，宝箱主体（彩色或深灰）与深青背景对比显著
    band = frame_bgr[CITY_WAR_CHEST_CIRCLE_Y - 38 : CITY_WAR_CHEST_CIRCLE_Y + 38, x1:x2]
    if band.size == 0:
        return []
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    # 深青轨道背景：H∈[80, 105], S∈[90, 210], V∈[75, 160]；宝箱/金圈/灰箱落在其外
    bg_mask = cv2.inRange(hsv, np.array([82, 85, 75]), np.array([105, 225, 165]))
    fg_mask = cv2.bitwise_not(bg_mask)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # 沿列统计前景占比，找宽度 >= 68px 的连通段（排除窄 `>` 箭头宽约 25px）
    col_ratio = (fg_mask > 0).mean(axis=0)
    active = col_ratio >= 0.42
    centers: list[int] = []
    start: int | None = None
    for col, flag in enumerate(active):
        if flag and start is None:
            start = col
        elif not flag and start is not None:
            width = col - start
            if width >= 68:
                cx = x1 + (start + col) // 2
                if _CHEST_MIN_FULL_X <= cx <= _CHEST_MAX_FULL_X:
                    centers.append(cx)
            start = None
    if start is not None:
        width = len(active) - start
        if width >= 68:
            cx = x1 + (start + len(active)) // 2
            if _CHEST_MIN_FULL_X <= cx <= _CHEST_MAX_FULL_X:
                centers.append(cx)
    return centers


def _has_right_chevron(frame_bgr: np.ndarray, cx: int, cy: int) -> bool:
    """检查宝箱圆心右侧 `[cx+48, cx+102]` 是否存在 `>` 箭头（第 7 个宝箱右侧无箭头）。"""
    rx1 = max(0, cx + 48)
    rx2 = min(frame_bgr.shape[1], cx + 102)
    ry1 = max(0, cy - 28)
    ry2 = min(frame_bgr.shape[0], cy + 28)
    if rx2 - rx1 < 20 or ry2 <= ry1:
        return False
    patch = frame_bgr[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(
        hsv, np.array(_CHEVRON_WHITE_HSV[0]), np.array(_CHEVRON_WHITE_HSV[1])
    )
    return int(cv2.countNonZero(white)) >= _CHEVRON_WHITE_MIN_PX


def _classify_chest_circle(
    frame_bgr: np.ndarray,
    cx: int,
    cy: int,
    *,
    countdown_s: int | None,
) -> ChestState:
    r = _CHEST_CIRCLE_RADIUS
    x1 = max(0, cx - r)
    y1 = max(0, cy - r)
    x2 = min(frame_bgr.shape[1], cx + r)
    y2 = min(frame_bgr.shape[0], cy + r)
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return ChestState.LOCKED
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green_px = int(
        cv2.countNonZero(
            cv2.inRange(
                hsv,
                np.array(_CHEST_GREEN_CHECK_HSV[0]),
                np.array(_CHEST_GREEN_CHECK_HSV[1]),
            )
        )
    )
    if green_px >= _CHEST_GREEN_CHECK_MIN_PX:
        return ChestState.CLAIMED
    if countdown_s is not None:
        return ChestState.COUNTDOWN
    gold_px = int(
        cv2.countNonZero(
            cv2.inRange(
                hsv,
                np.array(_CHEST_GOLD_RING_HSV[0]),
                np.array(_CHEST_GOLD_RING_HSV[1]),
            )
        )
    )
    mean_sat = float(hsv[:, :, 1].mean())
    if gold_px >= _CHEST_GOLD_RING_MIN_PX and mean_sat >= 65.0:
        return ChestState.CLAIMABLE
    return ChestState.LOCKED


def parse_city_war_chest_modal(
    frame_bgr: np.ndarray,
    title_lines: Sequence[_io.WorldOcrLine],
    status_lines: Sequence[_io.WorldOcrLine],
    header_lines: Sequence[_io.WorldOcrLine],
    track_lines: Sequence[_io.WorldOcrLine],
) -> ChestModalScan:
    """解析 `城市争夺战` 弹窗：识别在线奖励宝箱、倒计时与右侧 `>` 箭头，严格排除第 7 个宝箱。"""
    title_hit = any(
        "城市争" in ln.compact or "争夺战" in ln.compact for ln in title_lines
    )
    header_hit = any(
        "城战在线奖励" in ln.compact or "在线奖励" in ln.compact for ln in header_lines
    )
    if not (title_hit or header_hit):
        return ChestModalScan(modal_open=False, war_active=False)

    war_active = any("城战进行" in ln.compact for ln in status_lines)
    countdown_entries: list[tuple[float, int]] = []
    for ln in track_lines:
        if (
            CITY_WAR_CHEST_COUNTDOWN_Y[0]
            <= ln.center[1]
            <= CITY_WAR_CHEST_COUNTDOWN_Y[1]
        ):
            sec = _parse_hhmmss(ln.compact)
            if sec is not None:
                countdown_entries.append((float(ln.center[0]), sec))

    centers_x = _detect_chest_centers_x(frame_bgr)
    slots: list[ChestSlot] = []
    next_cd: int | None = None
    for cx in centers_x:
        matched_cd = next(
            (sec for tx, sec in countdown_entries if abs(tx - float(cx)) <= 65.0),
            None,
        )
        state = _classify_chest_circle(
            frame_bgr, cx, CITY_WAR_CHEST_CIRCLE_Y, countdown_s=matched_cd
        )
        clipped = cx >= _CHEST_RIGHT_CLIPPED_X
        has_chev = _has_right_chevron(frame_bgr, cx, CITY_WAR_CHEST_CIRCLE_Y)
        slot = ChestSlot(
            center_x=cx,
            center_y=CITY_WAR_CHEST_CIRCLE_Y,
            state=state,
            has_right_chevron=has_chev,
            right_edge_clipped=clipped,
            countdown_s=matched_cd,
        )
        slots.append(slot)
        # 仅统计前 6 个宝箱（右侧存在 `>` 箭头或未确认末尾）的倒计时，第 7 个不领也不为它唤醒
        if (
            state is ChestState.COUNTDOWN
            and matched_cd is not None
            and not slot.is_last_chest
        ):
            if next_cd is None or matched_cd < next_cd:
                next_cd = matched_cd

    return ChestModalScan(
        modal_open=True,
        war_active=war_active,
        slots=tuple(slots),
        next_claimable_countdown_s=next_cd,
    )


__all__ = [
    "ChestModalScan",
    "ChestSlot",
    "ChestState",
    "CityPopupAction",
    "CityWarFleetSlot",
    "CityWarFleetState",
    "CityWarShortcut",
    "FleetDurabilityRow",
    "find_city_popup_action",
    "find_first_city_war_shortcut",
    "inspect_fleet_select_durability",
    "parse_city_war_chest_modal",
    "parse_city_war_fleet_bar",
    "parse_city_war_status_active",
    "parse_fleet_bar_state",
]
