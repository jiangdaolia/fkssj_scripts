"""挑战 · 跨服积分赛自动挑战（每 9 小时左右 + 每日 23:00 前清票保底，按战力最低选人，Issue #200 / ADR-0025）。

职责边界：
- 归属 `battle.league` 模块，暴露一等自治任务单元 `battle.league:challenge`（`P3` / `CYCLE` /
  `preemptible=True`（票间安全检查点可让权）/ `leaves_clean_hud=True`）；
- 配置门控：`battle.league.enabled == True` 且 `battle.league.challenge == True`，严格遵守
  `battle.league.keepTickets`（默认 `0` = 清空所有可用票；严守零钻石红线绝不买票、绝不付费刷新）；
- 开放时段门控：仅在 `Asia/Shanghai 06:00–23:59:30` 开放期内执行；休赛期零点击直接 `waiting_schedule` 至次日 `06:01`；
- 双唤醒候选取最小值（遵循 `CODING_STANDARDS.md` #5）：
  1. 常规周期 `9h ± 10%`（`8.1h ~ 9.9h`，持久化键 `battle.league:challenge_next_due_at`）；
  2. 每日 `23:00` 前保底清票（`22:45` 北京时间，每日最多一次，持久化标记 `battle.league:challenge_pre23_drained_day`）；
- 选人与免费重新匹配策略（全部坐标经实机标定且 0 命中 10 类付费硬黑名单）：
  1. 进场读取自身战力与挑战券 `cur/cap`；若 `cur <= keepTickets` 直接顺延下次唤醒；
  2. 点击「开始匹配」`(695, 1365)` 打开「挑战」4 人弹窗，OCR 4 名对手战力与积分；
  3. 仅当 4 名对手**战力全部高于自身战力**且底部「重新匹配」通过 **OCR 无数字 + 底部代价带零白青像素**
     双门禁验真为免费态时，允许先点击一次免费「重新匹配」`(447, 1207)` 并重新 OCR；
  4. 选当前 4 人中**战力最低**者（同战力优先积分更高者），点击其零黑名单安全走廊 → 「敌方阵容」确认窗点红「挑战 1/1」
     `(640, 1277)` → 轮询多队快进演算至出现「返回」→ 点击「返回」`(452, 1465)` 回到主面板；
  5. 循环打完所有可用票后持久化下次唤醒并经 `withdraw_league_panel` 规范撤退回干净主界面。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.battle._league_common import (
    LEAGUE_BATTLE_RETURN_PT,
    LEAGUE_BATTLE_RETURN_ROI,
    LEAGUE_CARD_NAME,
    LEAGUE_MODULE_ID,
    LeagueMainPanelFields,
    enter_league_main_panel,
    format_power_display,
    inspect_league_main_panel,
    parse_league_power,
    parse_league_tickets,
    persist_league_cooldowns,
    read_league_cooldown_ms,
    read_league_cooldown_str,
    read_league_main_panel_fields,
    withdraw_league_panel,
)
from backend.engine.shared.time_utils import (
    SHANGHAI_TZ,
    format_shanghai_day,
    format_shanghai_day_int,
    format_shanghai_hhmmss,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 标识、调度周期与实机标定 ROI / 零黑名单安全坐标（894×1674 基准）
# ---------------------------------------------------------------------------

LEAGUE_CHALLENGE_TASK_ID: str = "battle.league:challenge"
LEAGUE_CHALLENGE_COOLDOWN_KEY: str = "challenge_next_due_at"
LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}"
LEAGUE_CHALLENGE_PRE23_DAY_KEY: str = "challenge_pre23_drained_day"
LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_PRE23_DAY_KEY}"

LEAGUE_NINE_HOUR_BASE_MS: int = 9 * 3600 * 1000
LEAGUE_NINE_HOUR_JITTER_RATIO: float = 0.10  # 8.1h ~ 9.9h

# 每日开放时间：Asia/Shanghai 06:00:00 ~ 23:59:30；休赛期唤醒取 06:01:00
LEAGUE_OPEN_HOUR: int = 6
LEAGUE_OPEN_RESUME_MINUTE: int = 1
LEAGUE_CLOSE_HOUR: int = 23
LEAGUE_CLOSE_MINUTE: int = 59
LEAGUE_CLOSE_SECOND: int = 30

# 每日 23:00 前清票保底时刻（22:45:00 北京时间）；22:30 后已清票则视为满足当日保底
LEAGUE_PRE23_DRAIN_HOUR: int = 22
LEAGUE_PRE23_DRAIN_MINUTE: int = 45
LEAGUE_PRE23_SATISFIED_HOUR: int = 22
LEAGUE_PRE23_SATISFIED_MINUTE: int = 30

LEAGUE_MAX_TICKETS_PER_CYCLE: int = 12
LEAGUE_BATTLE_POLL_MAX_ATTEMPTS: int = 24

# 主面板「开始匹配」安全走廊（避开 right_shop_and_packs_col x>=755 与 resource_storage_fill_all y>=1390）
LEAGUE_START_MATCH_PT: tuple[float, float] = (695.0, 1365.0)
LEAGUE_START_MATCH_SAFE_RADIUS_PX: float = 4.0

# 「挑战」4 人匹配弹窗
LEAGUE_MATCH_MODAL_TITLE_ROI: tuple[int, int, int, int] = (330, 415, 565, 480)
LEAGUE_MATCH_MODAL_TICKET_ROI: tuple[int, int, int, int] = (620, 505, 840, 570)
LEAGUE_MATCH_MODAL_TITLE_KEYWORDS: tuple[str, ...] = ("挑战",)

# 底部「重新匹配」按钮（实机免费态 y=1270..1290 白青像素=0；付费💎100态=485）
LEAGUE_REMATCH_BTN_OCR_ROI: tuple[int, int, int, int] = (320, 1195, 575, 1295)
LEAGUE_REMATCH_COST_STRIP_ROI: tuple[int, int, int, int] = (350, 1270, 545, 1290)
# 严守 y < 1215（安全半径 2px -> y<=1209 < 1215），完全避开 shortage_modal_buy_diamond
LEAGUE_REMATCH_FREE_PT: tuple[float, float] = (447.0, 1207.0)
LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX: float = 2.0
LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX: int = 60
LEAGUE_REMATCH_FORBIDDEN_KEYWORDS: tuple[str, ...] = ("钻", "💎", "元", "购买", "充值")

# 活跃红色「挑战」按钮 HSV 红色像素阈值（实机 1/10=14985，0/10 灰态=133）
LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX: int = 4000

# 「敌方阵容」二级确认窗
LEAGUE_LINEUP_TITLE_ROI: tuple[int, int, int, int] = (310, 385, 585, 455)
LEAGUE_LINEUP_CONFIRM_ROI: tuple[int, int, int, int] = (475, 1230, 705, 1325)
# 严守 x > 585 且 x < 740，完全避开 shortage_modal_buy_diamond 与 farm_auto_plant_vip
LEAGUE_LINEUP_CONFIRM_PT: tuple[float, float] = (640.0, 1277.0)
LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX: float = 4.0
LEAGUE_LINEUP_TITLE_KEYWORDS: tuple[str, ...] = ("敌方阵容", "阵容")

# 战斗结算页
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
        # 严守 x < 675（避开 trial_sweep_diamond_btn x1=675 与 right_shop_and_packs_col x1=755）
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
        # 严守 y < 910（安全半径 2px -> y<=906 < 910），完全避开 material_selectable_pack_use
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

BattleOutcomeKind = Literal["win", "lose", "draw", "unknown"]
ChallengeStopReason = Literal[
    "tickets_drained",
    "soft_preempted",
    "match_modal_not_opened",
    "no_selectable_opponent",
    "lineup_modal_not_opened",
    "battle_settlement_unverified",
    "ticket_count_unchanged",
]

# 真实游戏按钮空间灰度标准差门槛（实机 0/10 灰按钮 ≈37、1/10 红按钮 ≈66，纯色合成测试帧=0.0）
LEAGUE_BTN_TEXTURE_MIN_STD: float = 10.0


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


@dataclass(frozen=True)
class _MatchModalObservation:
    """跨服积分赛「挑战」4 人匹配弹窗观测快照。"""

    modal_open: bool
    tickets: tuple[int, int] | None
    opponents: tuple[LeagueOpponentSnapshot, ...]
    rematch_text: str


@dataclass(frozen=True)
class LeagueChallengeResult:
    """跨服积分赛自动挑战单轮执行结果。"""

    enabled: bool
    battles_completed: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    rematches_used: int = 0
    tickets_before: int | None = None
    tickets_after: int | None = None
    tickets_cap: int | None = None
    keep_tickets: int = 0
    my_power: int | None = None
    last_opponent_power: int | None = None
    dan_text: str | None = None
    rank_text: str | None = None
    score_text: str | None = None
    next_due_at_ms: int | None = None
    skipped_reason: str | None = None


# ---------------------------------------------------------------------------
# 纯配置门控、开放时段与双唤醒时刻计算（CODING_STANDARDS #5 单一真源）
# ---------------------------------------------------------------------------


def is_league_challenge_enabled(cfg_source: Any) -> bool:
    """判断「挑战 › 积分赛」总开关与「自动挑战」是否同时开启。"""
    if hasattr(cfg_source, "get_config_slice"):
        league_cfg = cfg_source.get_config_slice("battle", "league")
    elif isinstance(cfg_source, Mapping):
        battle_cfg = cfg_source.get("battle")
        league_cfg = battle_cfg.get("league") if isinstance(battle_cfg, Mapping) else None
    else:
        league_cfg = None
    if not isinstance(league_cfg, Mapping):
        return False
    return bool(league_cfg.get("enabled", False)) and bool(league_cfg.get("challenge", False))


def read_league_keep_tickets(cfg_source: Any) -> int:
    """读取 `battle.league.keepTickets`（非负整数，默认 `0` = 清空所有票）。"""
    if hasattr(cfg_source, "get_config_slice"):
        league_cfg = cfg_source.get_config_slice("battle", "league")
    elif isinstance(cfg_source, Mapping):
        battle_cfg = cfg_source.get("battle")
        league_cfg = battle_cfg.get("league") if isinstance(battle_cfg, Mapping) else None
    else:
        league_cfg = None
    if not isinstance(league_cfg, Mapping):
        return 0
    raw = league_cfg.get("keepTickets", 0)
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def read_league_challenge_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = LEAGUE_MODULE_ID,
) -> int | None:
    """读取持久化或内存态中的积分赛常规 9h 挑战冷却到期时间戳（ms）。"""
    return read_league_cooldown_ms(
        runtime_state,
        cooldown_key=LEAGUE_CHALLENGE_COOLDOWN_KEY,
        module_id=module_id,
    )


def read_league_challenge_pre23_drained_day(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = LEAGUE_MODULE_ID,
) -> str | None:
    """读取已完成 23:00 前清票保底的上海自然日（`YYYY-MM-DD`）。"""
    return read_league_cooldown_str(
        runtime_state,
        cooldown_key=LEAGUE_CHALLENGE_PRE23_DAY_KEY,
        module_id=module_id,
    )


def is_league_open_time(ts_ms: int) -> bool:
    """判断给定时间戳是否处于跨服积分赛开放时段（Asia/Shanghai 06:00:00 ~ 23:59:30）。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    sec_of_day = dt.hour * 3600 + dt.minute * 60 + dt.second
    open_sec = LEAGUE_OPEN_HOUR * 3600
    close_sec = LEAGUE_CLOSE_HOUR * 3600 + LEAGUE_CLOSE_MINUTE * 60 + LEAGUE_CLOSE_SECOND
    return open_sec <= sec_of_day < close_sec


def next_league_open_at_ms(ts_ms: int) -> int:
    """返回给定休赛期时间戳之后的下一个合法开赛唤醒点（Asia/Shanghai 06:01:00）。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    today_open = dt.replace(
        hour=LEAGUE_OPEN_HOUR,
        minute=LEAGUE_OPEN_RESUME_MINUTE,
        second=0,
        microsecond=0,
    )
    if dt.hour < LEAGUE_OPEN_HOUR:
        return int(today_open.timestamp() * 1000)
    next_day_open = today_open + timedelta(days=1)
    return int(next_day_open.timestamp() * 1000)


def clamp_to_league_open_window_ms(ts_ms: int) -> int:
    """若计划时间戳落入休赛期（23:59:30 ~ 次日 06:00），自动顺延至下一个 06:01:00。"""
    if is_league_open_time(ts_ms):
        return int(ts_ms)
    return next_league_open_at_ms(ts_ms)


def compute_pre23_drain_at_ms(ts_ms: int) -> int:
    """返回时间戳所属上海自然日的 23:00 前清票保底时刻（22:45:00 Asia/Shanghai）。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    target = dt.replace(
        hour=LEAGUE_PRE23_DRAIN_HOUR,
        minute=LEAGUE_PRE23_DRAIN_MINUTE,
        second=0,
        microsecond=0,
    )
    return int(target.timestamp() * 1000)


def is_in_pre23_satisfaction_window(ts_ms: int) -> bool:
    """判断给定完成时刻是否已满足当日 23:00 前清票保底（22:30:00 ~ 23:59:30）。"""
    if not is_league_open_time(ts_ms):
        return False
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return (dt.hour, dt.minute) >= (LEAGUE_PRE23_SATISFIED_HOUR, LEAGUE_PRE23_SATISFIED_MINUTE)


def compute_league_challenge_effective_due_ms(
    now_ms: int,
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = LEAGUE_MODULE_ID,
) -> int | None:
    """单源计算积分赛自动挑战下次有效唤醒时刻；返回 `None` 表示当前即可立即运行。

    规则（遵循 CODING_STANDARDS #5）：
    1. 休赛期（23:59:30 ~ 06:00）不可运行，返回下一个 06:01:00；
    2. 开放期内若无持久化冷却、常规 9h 冷却已到期、或已过 22:45 且当日尚未执行 23 点前清票保底 -> 返回 `None`（立即可跑）；
    3. 否则在「顺延至开放窗的常规 9h 到期时刻」与「当日未完成的 22:45 保底时刻」间取 `min(...)`。
    """
    now_i = int(now_ms)
    stored_due = read_league_challenge_next_due_ms(runtime_state, module_id=module_id)
    if not is_league_open_time(now_i):
        next_open = next_league_open_at_ms(now_i)
        if stored_due is not None and stored_due > now_i:
            return max(next_open, clamp_to_league_open_window_ms(stored_due))
        return next_open

    if stored_due is None or now_i >= stored_due:
        return None

    today_str = format_shanghai_day(now_i)
    pre23_day = read_league_challenge_pre23_drained_day(runtime_state, module_id=module_id)
    pre23_due_ms = compute_pre23_drain_at_ms(now_i)

    if pre23_day != today_str and now_i >= pre23_due_ms:
        return None

    candidates: list[int] = [clamp_to_league_open_window_ms(stored_due)]
    if pre23_day != today_str and pre23_due_ms > now_i:
        candidates.append(pre23_due_ms)
    return min(candidates)


def _sample_9h_cooldown_ms(ctx: TaskExecutionContext | CycleContext) -> int:
    factor = ctx.rng.uniform(
        1.0 - LEAGUE_NINE_HOUR_JITTER_RATIO,
        1.0 + LEAGUE_NINE_HOUR_JITTER_RATIO,
    )
    return int(round(LEAGUE_NINE_HOUR_BASE_MS * factor))


# ---------------------------------------------------------------------------
# 纯视觉判定与按战力选人函数
# ---------------------------------------------------------------------------


def parse_opponent_score(text: str) -> int | None:
    """解析对手行积分数字（自动忽略左侧勋章引发的误前缀字符如 `¥1055`）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _SCORE_INT_RE.search(cleaned)
    return int(m.group(1)) if m else None


def count_rematch_cost_strip_white_px(frame_bgr: np.ndarray | None) -> int | None:
    """统计「重新匹配」按钮底部代价带 `(350, 1270, 545, 1290)` 白/青像素数（免费=0，💎100=485；空帧返回 None fail-closed）。"""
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
    """统计对手行「挑战」按钮红色像素数（有票红按钮 ≈14,985；无票灰按钮 ≈133）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return 0
    crop = crop_ref(frame_bgr, *button_roi)
    if crop is None or crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    red = ((h <= 12) | (h >= 165)) & (s >= 80) & (v >= 100)
    return int(np.sum(red))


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
    """双门禁正交判断「重新匹配」按钮是否为免费态（fail-closed，绝不放行空帧或 💎100 付费按钮）。

    必须同时满足：
    1. OCR 文本包含「重新匹配」且不含任何数字或付费关键词（钻/💎/元/购买/充值）；
    2. 按钮底部代价带 `(350, 1270, 545, 1290)` 有效裁剪且白/青像素数 <= 60。
    """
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
    # 同屏量级防呆：当存在 >= 10万 战力对手时，剔除疑似 OCR 漏识「万」字的 < 1万 异常低值（如 "489.73万" 误识为 490）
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


# ---------------------------------------------------------------------------
# 一等自治任务单元：battle.league:challenge
# ---------------------------------------------------------------------------


class BattleLeagueChallengeTask(BaseAutonomousTask):
    """跨服积分赛每 9h 左右 + 每日 23:00 前清票、按战力最低挑战一等自治任务单元。"""

    descriptor = TaskDescriptor(
        task_id=LEAGUE_CHALLENGE_TASK_ID,
        display_name="积分赛自动挑战",
        group_display_name=LEAGUE_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=36,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("battle", "league"),),
        implemented_config_paths=(
            "battle.league.enabled",
            "battle.league.challenge",
            "battle.league.keepTickets",
        ),
    )

    def __init__(self, *, module_id: str = LEAGUE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_league_challenge_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = compute_league_challenge_effective_due_ms(
            view.now_ms,
            view.runtime_state,
            module_id=self._module_id,
        )
        if next_due is not None and view.now_ms < next_due:
            reason = (
                "league_closed_window"
                if not is_league_open_time(view.now_ms)
                else "cooldown_active"
            )
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=reason,
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报跨服积分赛自动挑战下次最早唤醒时刻（含 9h 冷却、休赛期 06:01 与 22:45 清票保底）。"""
        if not is_league_challenge_enabled(view.desired_config):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self.descriptor.task_id)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > view.now_ms:
                candidates.append(due_out)

        eff_due = compute_league_challenge_effective_due_ms(
            view.now_ms,
            view.runtime_state,
            module_id=self._module_id,
        )
        if eff_due is not None and eff_due > view.now_ms:
            candidates.append(eff_due)

        if not candidates:
            return None
        return WakeupCandidate(
            wake_at_ms=min(candidates),
            source="league_challenge_due",
            reason="跨服积分赛挑战冷却/开赛/23点前保底唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return await enter_league_main_panel(
            ctx,
            label_prefix="battle:league:challenge",
            include_tickets_and_power=True,
        )

    def _observe_match_modal(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> _MatchModalObservation:
        title_lines = ocr_roi(
            ctx, frame, LEAGUE_MATCH_MODAL_TITLE_ROI, roi_name="league_match_modal_title"
        )
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        modal_ticket_lines = ocr_roi(
            ctx, frame, LEAGUE_MATCH_MODAL_TICKET_ROI, roi_name="league_match_modal_tickets"
        )
        modal_tickets = parse_league_tickets(
            " ".join(ln.text.strip() for ln in modal_ticket_lines if ln.text.strip())
        )
        rematch_lines = ocr_roi(
            ctx, frame, LEAGUE_REMATCH_BTN_OCR_ROI, roi_name="league_match_rematch_btn"
        )
        rematch_text = " ".join(ln.text.strip() for ln in rematch_lines if ln.text.strip())

        opponents: list[LeagueOpponentSnapshot] = []
        for row in LEAGUE_OPPONENT_ROWS:
            pwr_lines = ocr_roi(
                ctx, frame, row.power_roi, roi_name=f"league_opponent_power_{row.row_index}"
            )
            power = parse_league_power(
                " ".join(ln.text.strip() for ln in pwr_lines if ln.text.strip())
            )
            if power is None:
                continue
            scr_lines = ocr_roi(
                ctx, frame, row.score_roi, roi_name=f"league_opponent_score_{row.row_index}"
            )
            score = parse_opponent_score(
                " ".join(ln.text.strip() for ln in scr_lines if ln.text.strip())
            )
            red_px = count_challenge_btn_red_px(frame.frame_bgr, row.button_roi)
            disabled = is_challenge_button_disabled(frame.frame_bgr, row.button_roi, red_px=red_px)
            opponents.append(
                LeagueOpponentSnapshot(
                    row_index=row.row_index,
                    power=power,
                    score=score,
                    click_pt=row.click_pt,
                    safe_radius_px=row.safe_radius_px,
                    red_px=red_px,
                    button_disabled=disabled,
                )
            )

        modal_open = bool(
            any(kw in title_text for kw in LEAGUE_MATCH_MODAL_TITLE_KEYWORDS)
            or ("重新匹配" in rematch_text)
            or (len(opponents) >= 2)
        )
        return _MatchModalObservation(
            modal_open=modal_open,
            tickets=modal_tickets,
            opponents=tuple(opponents),
            rematch_text=rematch_text,
        )

    def _observe_lineup_confirm_modal(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> bool:
        title_lines = ocr_roi(
            ctx, frame, LEAGUE_LINEUP_TITLE_ROI, roi_name="league_lineup_modal_title"
        )
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        if any(kw in title_text for kw in LEAGUE_LINEUP_TITLE_KEYWORDS):
            return True
        btn_lines = ocr_roi(
            ctx, frame, LEAGUE_LINEUP_CONFIRM_ROI, roi_name="league_lineup_confirm_btn"
        )
        btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
        return "挑战" in btn_text and ("1/1" in btn_text or "阵容" in title_text)

    def _read_main_panel_snapshot(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> LeagueMainPanelFields:
        return read_league_main_panel_fields(
            ctx,
            frame,
            include_hangup_fields=False,
            include_tickets_and_power=True,
        )

    async def _persist_next_schedule(
        self,
        ctx: TaskExecutionContext,
        *,
        now_ms: int,
    ) -> int:
        raw_9h_due = clamp_to_league_open_window_ms(now_ms + _sample_9h_cooldown_ms(ctx))
        updates: dict[str, int] = {LEAGUE_CHALLENGE_COOLDOWN_KEY: int(raw_9h_due)}
        if is_in_pre23_satisfaction_window(now_ms):
            updates[LEAGUE_CHALLENGE_PRE23_DAY_KEY] = format_shanghai_day_int(
                format_shanghai_day(now_ms)
            )
        await persist_league_cooldowns(ctx, module_id=self._module_id, updates=updates)
        effective_due = compute_league_challenge_effective_due_ms(
            now_ms,
            ctx.runtime_state,
            module_id=self._module_id,
        )
        return int(effective_due if effective_due is not None else raw_9h_due)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        keep_tickets = read_league_keep_tickets(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        entry_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        banner_text = str(ps.get("banner_text") or "")
        dan_text: str | None = ps.get("dan_text")
        rank_text: str | None = ps.get("rank_text")
        score_text: str | None = ps.get("score_text")
        tickets_before: int | None = ps.get("tickets_before")
        tickets_cap: int | None = ps.get("tickets_cap")
        my_power: int | None = ps.get("my_power")

        # 显式休赛期/未解锁/编组不足 -> ADR-0014 合法静默完结，不写误降级
        if banner_text and any(kw in banner_text for kw in LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS):
            res_noop = LeagueChallengeResult(
                enabled=True,
                tickets_before=tickets_before,
                tickets_after=tickets_before,
                tickets_cap=tickets_cap,
                keep_tickets=keep_tickets,
                my_power=my_power,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="challenge_unavailable",
            )
            ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_noop)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="跨服积分赛当前处于休赛期或未满足挑战条件",
            )

        # 若进场已明确无可用票（cur <= keepTickets），零盲点顺延至下次计划窗口
        if tickets_before is not None and tickets_before <= keep_tickets:
            now_ts = ctx.now_ms()
            next_due = await self._persist_next_schedule(ctx, now_ms=now_ts)
            res_zero = LeagueChallengeResult(
                enabled=True,
                tickets_before=tickets_before,
                tickets_after=tickets_before,
                tickets_cap=tickets_cap,
                keep_tickets=keep_tickets,
                my_power=my_power,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                next_due_at_ms=next_due,
                skipped_reason="no_available_tickets",
            )
            ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_zero)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {tickets_before}/{tickets_cap or 10}（保留 {keep_tickets}），"
                    f"下次 {format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        tickets_cur = tickets_before
        battles_completed = 0
        wins = 0
        draws = 0
        losses = 0
        rematches_used = 0
        last_opponent_power: int | None = None
        last_frame: CapturedFrame = entry_frame
        evidences: list[ActionEvidence] = []
        stop_reason: ChallengeStopReason | None = None
        preempted_mid_drain = False

        poll_sleep_s = min(0.8, max(0.0, wait_s * 2.5))
        retry_sleep_s = min(0.25, max(0.0, wait_s))

        for step_idx in range(LEAGUE_MAX_TICKETS_PER_CYCLE):
            raise_if_interrupted(ctx)
            if battles_completed > 0 and ctx.should_preempt():
                preempted_mid_drain = True
                stop_reason = "soft_preempted"
                break
            if tickets_cur is not None and tickets_cur <= keep_tickets:
                stop_reason = "tickets_drained"
                break

            ticket_start_before = tickets_cur
            ticket_start_frame = last_frame

            # 1. 点击主面板「开始匹配」并稳态验真「挑战」4 人弹窗
            modal_frame = ticket_start_frame
            modal_obs = _MatchModalObservation(
                modal_open=False,
                tickets=None,
                opponents=(),
                rematch_text="",
            )

            for open_attempt in range(2):
                safe_click(
                    ctx,
                    LEAGUE_START_MATCH_PT[0],
                    LEAGUE_START_MATCH_PT[1],
                    label=f"battle:league:challenge:start_match_{step_idx}_{open_attempt}",
                    safe_radius_px=LEAGUE_START_MATCH_SAFE_RADIUS_PX,
                    settle_s=wait_s,
                )
                modal_frame = capture_frame(ctx)
                modal_obs = self._observe_match_modal(ctx, modal_frame)
                if modal_obs.modal_open and modal_obs.opponents:
                    break
                if retry_sleep_s > 0.0:
                    sleep_interruptible(ctx, retry_sleep_s)
                    modal_frame = capture_frame(ctx)
                    modal_obs = self._observe_match_modal(ctx, modal_frame)
                    if modal_obs.modal_open and modal_obs.opponents:
                        break

            if modal_obs.tickets is not None:
                tickets_cur = modal_obs.tickets[0]
                if tickets_cap is None:
                    tickets_cap = modal_obs.tickets[1]
                if tickets_before is None:
                    tickets_before = modal_obs.tickets[0]
                if tickets_cur <= keep_tickets:
                    stop_reason = "tickets_drained"
                    break

            if not modal_obs.modal_open or not modal_obs.opponents:
                stop_reason = "match_modal_not_opened"
                break

            opponents = modal_obs.opponents

            # 2. 若 4 名对手战力全高于自身且「重新匹配」双门禁验真免费，先免费刷新一次再重读
            if should_try_free_rematch(opponents, my_power) and is_rematch_button_free(
                modal_frame.frame_bgr, modal_obs.rematch_text
            ):
                safe_click(
                    ctx,
                    LEAGUE_REMATCH_FREE_PT[0],
                    LEAGUE_REMATCH_FREE_PT[1],
                    label=f"battle:league:challenge:free_rematch_{step_idx}",
                    safe_radius_px=LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX,
                    settle_s=wait_s,
                )
                rematches_used += 1
                modal_frame = capture_frame(ctx)
                rematch_obs = self._observe_match_modal(ctx, modal_frame)
                if rematch_obs.tickets is not None:
                    tickets_cur = rematch_obs.tickets[0]
                if rematch_obs.opponents:
                    opponents = rematch_obs.opponents

            # 3. 选取当前 4 人中战力最低的可点击对手（过滤置灰无票行；同战力优先积分更高者）
            target = select_lowest_power_opponent(opponents)
            if target is None:
                stop_reason = "no_selectable_opponent"
                break

            # 4. 点击该对手行「挑战」安全走廊，并验真进入「敌方阵容」确认窗
            lineup_open = False
            for row_attempt in range(2):
                safe_click(
                    ctx,
                    target.click_pt[0],
                    target.click_pt[1],
                    label=(
                        f"battle:league:challenge:pick_row{target.row_index}_{step_idx}_{row_attempt}"
                    ),
                    safe_radius_px=target.safe_radius_px,
                    settle_s=wait_s,
                )
                lineup_frame = capture_frame(ctx)
                if self._observe_lineup_confirm_modal(ctx, lineup_frame):
                    lineup_open = True
                    break
                if retry_sleep_s > 0.0:
                    sleep_interruptible(ctx, retry_sleep_s)
                    lineup_frame = capture_frame(ctx)
                    if self._observe_lineup_confirm_modal(ctx, lineup_frame):
                        lineup_open = True
                        break

            if not lineup_open:
                stop_reason = "lineup_modal_not_opened"
                break

            # 5. 点击「敌方阵容」右下红色「挑战 1/1」安全走廊开战
            safe_click(
                ctx,
                LEAGUE_LINEUP_CONFIRM_PT[0],
                LEAGUE_LINEUP_CONFIRM_PT[1],
                label=f"battle:league:challenge:confirm_fight_{step_idx}",
                safe_radius_px=LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX,
                settle_s=wait_s,
            )

            # 6. 轮询多队快进演算，等待底部「返回」按钮出现（或直接回主面板）
            battle_outcome: BattleOutcomeKind = "unknown"
            return_btn_seen = False
            returned_main = False
            post_battle_frame = capture_frame(ctx)

            for _poll in range(LEAGUE_BATTLE_POLL_MAX_ATTEMPTS):
                raise_if_interrupted(ctx)
                ret_lines = ocr_roi(
                    ctx, post_battle_frame, LEAGUE_BATTLE_RETURN_ROI, roi_name="league_battle_return"
                )
                ret_text = " ".join(ln.text.strip() for ln in ret_lines if ln.text.strip())
                hdr_lines = ocr_roi(
                    ctx,
                    post_battle_frame,
                    LEAGUE_BATTLE_RESULT_HEADER_ROI,
                    roi_name="league_battle_result_header",
                )
                hdr_text = " ".join(ln.text.strip() for ln in hdr_lines if ln.text.strip())
                parsed_outcome = parse_battle_outcome(hdr_text)
                if parsed_outcome != "unknown":
                    battle_outcome = parsed_outcome
                if "返回" in ret_text:
                    return_btn_seen = True
                    break
                main_obs = inspect_league_main_panel(ctx, post_battle_frame)
                if main_obs.panel_ready and not self._observe_lineup_confirm_modal(
                    ctx, post_battle_frame
                ):
                    returned_main = True
                    break
                if poll_sleep_s > 0.0:
                    sleep_interruptible(ctx, poll_sleep_s)
                post_battle_frame = capture_frame(ctx)

            post_fields: LeagueMainPanelFields | None = None
            if return_btn_seen:
                safe_click(
                    ctx,
                    LEAGUE_BATTLE_RETURN_PT[0],
                    LEAGUE_BATTLE_RETURN_PT[1],
                    label=f"battle:league:challenge:battle_return_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                post_battle_frame = capture_frame(ctx)
                for _back_try in range(2):
                    snap = self._read_main_panel_snapshot(ctx, post_battle_frame)
                    if snap.panel_ready:
                        returned_main = True
                        post_fields = snap
                        break
                    if retry_sleep_s > 0.0:
                        sleep_interruptible(ctx, retry_sleep_s)
                    post_battle_frame = capture_frame(ctx)
            elif returned_main:
                post_fields = self._read_main_panel_snapshot(ctx, post_battle_frame)

            observed_tickets_after: int | None = None
            if post_fields is not None:
                observed_tickets_after = post_fields.tickets_cur
                if post_fields.tickets_cap is not None:
                    tickets_cap = post_fields.tickets_cap
                if post_fields.my_power is not None:
                    my_power = post_fields.my_power
                if post_fields.rank_text is not None:
                    rank_text = post_fields.rank_text
                if post_fields.score_text is not None:
                    score_text = post_fields.score_text

            tickets_decreased = bool(
                ticket_start_before is not None
                and observed_tickets_after is not None
                and observed_tickets_after < ticket_start_before
            )
            battle_verified = bool(
                tickets_decreased
                or (return_btn_seen and returned_main)
                or (battle_outcome != "unknown" and returned_main)
            )
            if not battle_verified:
                stop_reason = "battle_settlement_unverified"
                break

            # 精确更新战后票数：优先采信实测 OCR 票数；OCR 漏读时按已验真消耗 1 票推算；
            # 若回主面板后 OCR 明确读到票数未降且无胜负证据，则立即停手防死循环
            if observed_tickets_after is not None:
                if (
                    ticket_start_before is not None
                    and observed_tickets_after >= ticket_start_before
                    and battle_outcome == "unknown"
                ):
                    stop_reason = "ticket_count_unchanged"
                    break
                tickets_cur = observed_tickets_after
            elif ticket_start_before is not None:
                tickets_cur = max(0, ticket_start_before - 1)

            battles_completed += 1
            last_opponent_power = target.power
            last_frame = post_battle_frame
            if battle_outcome == "win":
                wins += 1
            elif battle_outcome == "draw":
                draws += 1
            elif battle_outcome == "lose":
                losses += 1

            evidences.append(
                ActionEvidence(
                    kind="league_challenge_battle",
                    summary=(
                        f"row={target.row_index} opp_power={format_power_display(target.power)} "
                        f"outcome={battle_outcome} tickets={ticket_start_before}->{tickets_cur}"
                    ),
                    before=ticket_start_before,
                    after=tickets_cur,
                    delta=(
                        (tickets_cur - ticket_start_before)
                        if (ticket_start_before is not None and tickets_cur is not None)
                        else -1
                    ),
                    verified=True,
                    frame_id=post_battle_frame.frame_id,
                    meta={
                        "beforeFrameId": ticket_start_frame.frame_id,
                        "rowIndex": target.row_index,
                        "opponentPower": target.power,
                        "opponentScore": target.score,
                        "outcome": battle_outcome,
                    },
                )
            )

        tickets_fully_drained = bool(
            stop_reason == "tickets_drained"
            or (tickets_cur is not None and tickets_cur <= keep_tickets)
        )

        # 未完成任何有效战斗且未达到余票清空 -> 严禁写 9h 冷却，按无进展收口
        if battles_completed == 0 and not tickets_fully_drained:
            res_fail = LeagueChallengeResult(
                enabled=True,
                battles_completed=0,
                rematches_used=rematches_used,
                tickets_before=tickets_before,
                tickets_after=tickets_cur,
                tickets_cap=tickets_cap,
                keep_tickets=keep_tickets,
                my_power=my_power,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason=stop_reason or "challenge_no_observable_change",
            )
            ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_fail)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        # 票间被高优任务软抢占且仍有余票 -> 不写 9h 冷却，留待让权返回后继续打完余票
        if preempted_mid_drain and not tickets_fully_drained:
            res_partial = LeagueChallengeResult(
                enabled=True,
                battles_completed=battles_completed,
                wins=wins,
                draws=draws,
                losses=losses,
                rematches_used=rematches_used,
                tickets_before=tickets_before,
                tickets_after=tickets_cur,
                tickets_cap=tickets_cap,
                keep_tickets=keep_tickets,
                my_power=my_power,
                last_opponent_power=last_opponent_power,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="soft_preempted",
            )
            ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_partial)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
            )

        # 多票中途异常中断且仍有余票 -> 记录本轮真实进展但不写 9h 冷却与 pre23 标记，避免吞掉余票
        if not tickets_fully_drained:
            res_incomplete = LeagueChallengeResult(
                enabled=True,
                battles_completed=battles_completed,
                wins=wins,
                draws=draws,
                losses=losses,
                rematches_used=rematches_used,
                tickets_before=tickets_before,
                tickets_after=tickets_cur,
                tickets_cap=tickets_cap,
                keep_tickets=keep_tickets,
                my_power=my_power,
                last_opponent_power=last_opponent_power,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason=stop_reason or "partial_drain_interrupted",
            )
            ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_incomplete)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
            )

        now_ts = ctx.now_ms()
        next_due = await self._persist_next_schedule(ctx, now_ms=now_ts)
        res_ok = LeagueChallengeResult(
            enabled=True,
            battles_completed=battles_completed,
            wins=wins,
            draws=draws,
            losses=losses,
            rematches_used=rematches_used,
            tickets_before=tickets_before,
            tickets_after=tickets_cur,
            tickets_cap=tickets_cap,
            keep_tickets=keep_tickets,
            my_power=my_power,
            last_opponent_power=last_opponent_power,
            dan_text=dan_text,
            rank_text=rank_text,
            score_text=score_text,
            next_due_at_ms=next_due,
            skipped_reason=None if battles_completed > 0 else "no_available_tickets",
        )
        ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, res_ok)

        if battles_completed == 0:
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {tickets_cur}/{tickets_cap or 10}（保留 {keep_tickets}），"
                    f"下次 {format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        wdl_parts: list[str] = []
        if wins:
            wdl_parts.append(f"{wins}胜")
        if draws:
            wdl_parts.append(f"{draws}平")
        if losses:
            wdl_parts.append(f"{losses}负")
        wdl_text = "/".join(wdl_parts) if wdl_parts else f"共 {battles_completed} 场"
        rem_text = (
            f"余票 {tickets_cur}/{tickets_cap or 10}"
            if tickets_cur is not None
            else f"消耗 {battles_completed} 票"
        )
        desc_parts = [
            f"按最低战力完成 {battles_completed} 场积分赛挑战（{wdl_text}）",
            rem_text,
        ]
        if rematches_used > 0:
            desc_parts.append(f"免费重新匹配 {rematches_used} 次")
        desc_parts.append(f"下次挑战 {format_shanghai_hhmmss(next_due)}")

        return TaskExecutionDraft.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary=(
                f"积分赛完成 {battles_completed} 场（{wdl_text}），下次 {format_shanghai_hhmmss(next_due)}"
            ),
            claimed_made_progress=True,
            action_evidences=tuple(evidences),
            event=TaskEventContribution(
                module=LEAGUE_CARD_NAME,
                title=f"积分赛自动挑战完成（{battles_completed} 场）",
                desc=" · ".join(desc_parts),
                status="success",
                meta={
                    "battlesCompleted": battles_completed,
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                    "rematchesUsed": rematches_used,
                    "ticketsBefore": tickets_before,
                    "ticketsAfter": tickets_cur,
                    "keepTickets": keep_tickets,
                    "myPower": my_power,
                    "lastOpponentPower": last_opponent_power,
                    "danText": dan_text,
                    "rankText": rank_text,
                    "scoreText": score_text,
                    "nextDueAt": next_due,
                },
            ),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        await withdraw_league_panel(
            ctx,
            label_prefix="battle:league:challenge",
            max_steps=6,
            handle_battle_return=True,
        )


__all__ = [
    "BattleLeagueChallengeTask",
    "BattleOutcomeKind",
    "ChallengeStopReason",
    "LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX",
    "LEAGUE_BATTLE_POLL_MAX_ATTEMPTS",
    "LEAGUE_BATTLE_RESULT_HEADER_ROI",
    "LEAGUE_BTN_TEXTURE_MIN_STD",
    "LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY",
    "LEAGUE_CHALLENGE_COOLDOWN_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_KEY",
    "LEAGUE_CHALLENGE_TASK_ID",
    "LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS",
    "LEAGUE_CLOSE_HOUR",
    "LEAGUE_CLOSE_MINUTE",
    "LEAGUE_CLOSE_SECOND",
    "LEAGUE_LINEUP_CONFIRM_PT",
    "LEAGUE_LINEUP_CONFIRM_ROI",
    "LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX",
    "LEAGUE_LINEUP_TITLE_KEYWORDS",
    "LEAGUE_LINEUP_TITLE_ROI",
    "LEAGUE_MATCH_MODAL_TICKET_ROI",
    "LEAGUE_MATCH_MODAL_TITLE_KEYWORDS",
    "LEAGUE_MATCH_MODAL_TITLE_ROI",
    "LEAGUE_MAX_TICKETS_PER_CYCLE",
    "LEAGUE_NINE_HOUR_BASE_MS",
    "LEAGUE_NINE_HOUR_JITTER_RATIO",
    "LEAGUE_OPEN_HOUR",
    "LEAGUE_OPEN_RESUME_MINUTE",
    "LEAGUE_OPPONENT_ROWS",
    "LEAGUE_PRE23_DRAIN_HOUR",
    "LEAGUE_PRE23_DRAIN_MINUTE",
    "LEAGUE_PRE23_SATISFIED_HOUR",
    "LEAGUE_PRE23_SATISFIED_MINUTE",
    "LEAGUE_REMATCH_BTN_OCR_ROI",
    "LEAGUE_REMATCH_COST_STRIP_ROI",
    "LEAGUE_REMATCH_FORBIDDEN_KEYWORDS",
    "LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX",
    "LEAGUE_REMATCH_FREE_PT",
    "LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX",
    "LEAGUE_START_MATCH_PT",
    "LEAGUE_START_MATCH_SAFE_RADIUS_PX",
    "LeagueChallengeResult",
    "LeagueOpponentRowSpec",
    "LeagueOpponentSnapshot",
    "clamp_to_league_open_window_ms",
    "compute_league_challenge_effective_due_ms",
    "compute_pre23_drain_at_ms",
    "count_challenge_btn_red_px",
    "count_rematch_cost_strip_white_px",
    "is_challenge_button_disabled",
    "is_in_pre23_satisfaction_window",
    "is_league_challenge_enabled",
    "is_league_open_time",
    "is_rematch_button_free",
    "next_league_open_at_ms",
    "parse_battle_outcome",
    "parse_opponent_score",
    "read_league_challenge_next_due_ms",
    "read_league_challenge_pre23_drained_day",
    "read_league_keep_tickets",
    "select_lowest_power_opponent",
    "should_try_free_rematch",
]
