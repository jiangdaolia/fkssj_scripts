"""跨服积分赛挑战弹窗、免费重新匹配双门禁、战力选人与战果解析视觉原语（ADR-0025 / #369）。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from backend.engine.modules.battle._challenge_vision import count_hsv_red_pixels
from backend.engine.modules.battle.league_challenge.policy import BattleOutcomeKind
from backend.vision.calibration import crop_ref

LEAGUE_START_MATCH_PT: tuple[float, float] = (695.0, 1365.0)
LEAGUE_START_MATCH_SAFE_RADIUS_PX: float = 4.0

LEAGUE_MATCH_MODAL_TITLE_ROI: tuple[int, int, int, int] = (330, 415, 565, 480)
LEAGUE_MATCH_MODAL_TICKET_ROI: tuple[int, int, int, int] = (620, 505, 840, 570)
LEAGUE_MATCH_MODAL_TITLE_KEYWORDS: tuple[str, ...] = ("挑战",)

LEAGUE_REMATCH_BTN_OCR_ROI: tuple[int, int, int, int] = (320, 1195, 575, 1295)
LEAGUE_REMATCH_COST_STRIP_ROI: tuple[int, int, int, int] = (350, 1270, 545, 1290)
LEAGUE_REMATCH_FREE_PT: tuple[float, float] = (447.0, 1207.0)
LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX: float = 2.0
LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX: int = 60
LEAGUE_REMATCH_FORBIDDEN_KEYWORDS: tuple[str, ...] = ("钻", "💎", "元", "购买", "充值")

LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX: int = 4000
LEAGUE_BTN_TEXTURE_MIN_STD: float = 10.0

LEAGUE_LINEUP_TITLE_ROI: tuple[int, int, int, int] = (310, 385, 585, 455)
LEAGUE_LINEUP_CONFIRM_ROI: tuple[int, int, int, int] = (475, 1230, 705, 1325)
LEAGUE_LINEUP_CONFIRM_PT: tuple[float, float] = (640.0, 1277.0)
LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX: float = 4.0
LEAGUE_LINEUP_TITLE_KEYWORDS: tuple[str, ...] = ("敌方阵容", "阵容")

LEAGUE_BATTLE_RESULT_HEADER_ROI: tuple[int, int, int, int] = (220, 310, 675, 445)
LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS: tuple[str, ...] = (
    "休赛期",
    "未解锁",
    "暂未开启",
    "编组队伍数不满足",
    "无法进行挑战",
    "无法挑战",
)

_SCORE_INT_RE = re.compile(r"(?<!\d)(\d{1,7})(?!\d)")
_DIGIT_RE = re.compile(r"\d")


@dataclass(frozen=True)
class LeagueOpponentRowSpec:
    """跨服积分赛「挑战」弹窗单行对手的 ROI 与零黑名单安全点击坐标。"""

    row_index: int
    power_roi: tuple[int, int, int, int]
    score_roi: tuple[int, int, int, int]
    button_roi: tuple[int, int, int, int]
    click_pt: tuple[float, float]
    safe_radius_px: float


LEAGUE_OPPONENT_ROWS: tuple[LeagueOpponentRowSpec, ...] = (
    LeagueOpponentRowSpec(
        row_index=0,
        power_roi=(240, 635, 435, 710),
        score_roi=(490, 635, 625, 710),
        button_roi=(633, 603, 834, 695),
        click_pt=(656.0, 649.0),
        safe_radius_px=4.0,
    ),
    LeagueOpponentRowSpec(
        row_index=1,
        power_roi=(240, 780, 435, 855),
        score_roi=(490, 780, 625, 855),
        button_roi=(633, 751, 834, 842),
        click_pt=(695.0, 796.0),
        safe_radius_px=4.0,
    ),
    LeagueOpponentRowSpec(
        row_index=2,
        power_roi=(240, 925, 435, 1000),
        score_roi=(490, 925, 625, 1000),
        button_roi=(633, 898, 834, 990),
        click_pt=(695.0, 904.0),
        safe_radius_px=2.0,
    ),
    LeagueOpponentRowSpec(
        row_index=3,
        power_roi=(240, 1070, 435, 1145),
        score_roi=(490, 1070, 625, 1145),
        button_roi=(633, 1046, 834, 1137),
        click_pt=(695.0, 1091.0),
        safe_radius_px=4.0,
    ),
)


@dataclass(frozen=True)
class LeagueOpponentSnapshot:
    """匹配弹窗中单名对手的战力、积分与按钮可点击状态。"""

    row_index: int
    power: int
    score: int | None
    click_pt: tuple[float, float]
    safe_radius_px: float
    red_px: int = 0
    button_disabled: bool = False


def parse_opponent_score(text: str) -> int | None:
    """解析对手行积分数字（自动忽略左侧勋章引发的误前缀字符如 `¥1055`）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _SCORE_INT_RE.search(cleaned)
    return int(m.group(1)) if m else None


def count_rematch_cost_strip_white_px(frame_bgr: np.ndarray | None) -> int | None:
    """统计「重新匹配」按钮底部代价带 `(350, 1270, 545, 1290)` 白/青像素数（空帧返回 None fail-closed）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    crop = crop_ref(frame_bgr, *LEAGUE_REMATCH_COST_STRIP_ROI)
    if crop is None or crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 2] >= 180) & (hsv[:, :, 1] <= 120)
    return int(np.sum(mask))


def count_challenge_btn_red_px(
    frame_bgr: np.ndarray | None,
    button_roi: tuple[int, int, int, int],
) -> int:
    """统计对手行「挑战」按钮红色像素数（委托挑战域共享 HSV 红像素统计原语）。"""
    return count_hsv_red_pixels(
        frame_bgr, button_roi, h_low_max=12, h_high_min=165, s_min=80, v_min=100
    )


def is_challenge_button_disabled(
    frame_bgr: np.ndarray | None,
    button_roi: tuple[int, int, int, int],
    *,
    red_px: int | None = None,
) -> bool:
    """判定真实游戏帧上对手行「挑战」按钮是否处于无票置灰态（灰度空间 std>=10 且 red_px<4000）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return False
    crop = crop_ref(frame_bgr, *button_roi)
    if crop is None or crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(np.std(gray)) < LEAGUE_BTN_TEXTURE_MIN_STD:
        return False
    resolved_red = red_px if red_px is not None else count_challenge_btn_red_px(frame_bgr, button_roi)
    return resolved_red < LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX


def is_rematch_button_free(
    frame_bgr: np.ndarray | None,
    ocr_text: str,
) -> bool:
    """双门禁正交判断「重新匹配」按钮是否为免费态（fail-closed，绝不放行空帧或 💎100 付费按钮）。"""
    cleaned = str(ocr_text or "").strip()
    if "重新匹配" not in cleaned:
        return False
    if _DIGIT_RE.search(cleaned):
        return False
    if any(kw in cleaned for kw in LEAGUE_REMATCH_FORBIDDEN_KEYWORDS):
        return False
    cost_px = count_rematch_cost_strip_white_px(frame_bgr)
    if cost_px is None:
        return False
    return cost_px <= LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX


def should_try_free_rematch(
    opponents: Sequence[LeagueOpponentSnapshot],
    my_power: int | None,
) -> bool:
    """仅当已识别自身战力、4 名对手全部识别完整且战力全部严格高于自身战力时，允许尝试免费重新匹配。"""
    if my_power is None or my_power <= 0 or len(opponents) != len(LEAGUE_OPPONENT_ROWS):
        return False
    return all(opp.power > my_power for opp in opponents)


def select_lowest_power_opponent(
    opponents: Sequence[LeagueOpponentSnapshot],
) -> LeagueOpponentSnapshot | None:
    """选出战力最低的可点击对手（过滤无票置灰行；同战力优先积分更高者，再按行号稳定打破）。"""
    if not opponents:
        return None
    enabled_pool = [opp for opp in opponents if not opp.button_disabled]
    if not enabled_pool:
        return None
    max_red = max(opp.red_px for opp in enabled_pool)
    pool = (
        [opp for opp in enabled_pool if opp.red_px >= LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX]
        if max_red >= LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX
        else enabled_pool
    )
    if not pool:
        return None
    if any(opp.power >= 100_000 for opp in pool):
        sane_pool = [opp for opp in pool if opp.power >= 10_000]
        if sane_pool:
            pool = sane_pool
    return min(
        pool,
        key=lambda opp: (opp.power, -(opp.score if opp.score is not None else -1), opp.row_index),
    )


def parse_battle_outcome(text: str) -> BattleOutcomeKind:
    """解析多队自动结算横幅（`胜利` / `失败` / `平局`）。"""
    cleaned = str(text or "").strip()
    if "胜利" in cleaned:
        return "win"
    if "平局" in cleaned:
        return "draw"
    if "失败" in cleaned:
        return "lose"
    return "unknown"


__all__ = [
    "LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX",
    "LEAGUE_BATTLE_RESULT_HEADER_ROI",
    "LEAGUE_BTN_TEXTURE_MIN_STD",
    "LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS",
    "LEAGUE_LINEUP_CONFIRM_PT",
    "LEAGUE_LINEUP_CONFIRM_ROI",
    "LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX",
    "LEAGUE_LINEUP_TITLE_KEYWORDS",
    "LEAGUE_LINEUP_TITLE_ROI",
    "LEAGUE_MATCH_MODAL_TICKET_ROI",
    "LEAGUE_MATCH_MODAL_TITLE_KEYWORDS",
    "LEAGUE_MATCH_MODAL_TITLE_ROI",
    "LEAGUE_OPPONENT_ROWS",
    "LEAGUE_REMATCH_BTN_OCR_ROI",
    "LEAGUE_REMATCH_COST_STRIP_ROI",
    "LEAGUE_REMATCH_FORBIDDEN_KEYWORDS",
    "LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX",
    "LEAGUE_REMATCH_FREE_PT",
    "LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX",
    "LEAGUE_START_MATCH_PT",
    "LEAGUE_START_MATCH_SAFE_RADIUS_PX",
    "LeagueOpponentRowSpec",
    "LeagueOpponentSnapshot",
    "count_challenge_btn_red_px",
    "count_rematch_cost_strip_white_px",
    "is_challenge_button_disabled",
    "is_rematch_button_free",
    "parse_battle_outcome",
    "parse_opponent_score",
    "select_lowest_power_opponent",
    "should_try_free_rematch",
]
