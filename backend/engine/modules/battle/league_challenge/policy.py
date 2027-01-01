"""跨服积分赛自动挑战配置门控、开放时段与双唤醒策略（`battle.league:challenge`，ADR-0025 / #369）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.battle._challenge_vision import read_battle_keep_tickets
from backend.engine.modules.battle._league_common import (
    LEAGUE_MODULE_ID,
    read_league_cooldown_ms,
    read_league_cooldown_str,
)
from backend.engine.shared.time_utils import (
    SHANGHAI_TZ,
    format_shanghai_day,
    sample_jittered_cooldown_ms,
)

LEAGUE_CHALLENGE_TASK_ID: str = "battle.league:challenge"
LEAGUE_CHALLENGE_COOLDOWN_KEY: str = "challenge_next_due_at"
LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}"
LEAGUE_CHALLENGE_PRE23_DAY_KEY: str = "challenge_pre23_drained_day"
LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_PRE23_DAY_KEY}"

LEAGUE_NINE_HOUR_BASE_MS: int = 9 * 3600 * 1000
LEAGUE_NINE_HOUR_JITTER_RATIO: float = 0.10  # 8.1h ~ 9.9h

LEAGUE_OPEN_HOUR: int = 6
LEAGUE_OPEN_RESUME_MINUTE: int = 1
LEAGUE_CLOSE_HOUR: int = 23
LEAGUE_CLOSE_MINUTE: int = 59
LEAGUE_CLOSE_SECOND: int = 30

LEAGUE_PRE23_DRAIN_HOUR: int = 22
LEAGUE_PRE23_DRAIN_MINUTE: int = 45
LEAGUE_PRE23_SATISFIED_HOUR: int = 22
LEAGUE_PRE23_SATISFIED_MINUTE: int = 30

LEAGUE_MAX_TICKETS_PER_CYCLE: int = 12
LEAGUE_BATTLE_POLL_MAX_ATTEMPTS: int = 24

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
    return read_battle_keep_tickets(cfg_source, "league")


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
    """单源计算积分赛自动挑战下次有效唤醒时刻；返回 `None` 表示当前即可立即运行（CODING_STANDARDS #5）。"""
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


def sample_league_9h_cooldown_ms(ctx: TaskExecutionContext | CycleContext) -> int:
    return sample_jittered_cooldown_ms(
        ctx, LEAGUE_NINE_HOUR_BASE_MS, jitter_ratio=LEAGUE_NINE_HOUR_JITTER_RATIO
    )


__all__ = [
    "BattleOutcomeKind",
    "ChallengeStopReason",
    "LEAGUE_BATTLE_POLL_MAX_ATTEMPTS",
    "LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY",
    "LEAGUE_CHALLENGE_COOLDOWN_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_KEY",
    "LEAGUE_CHALLENGE_TASK_ID",
    "LEAGUE_CLOSE_HOUR",
    "LEAGUE_CLOSE_MINUTE",
    "LEAGUE_CLOSE_SECOND",
    "LEAGUE_MAX_TICKETS_PER_CYCLE",
    "LEAGUE_NINE_HOUR_BASE_MS",
    "LEAGUE_NINE_HOUR_JITTER_RATIO",
    "LEAGUE_OPEN_HOUR",
    "LEAGUE_OPEN_RESUME_MINUTE",
    "LEAGUE_PRE23_DRAIN_HOUR",
    "LEAGUE_PRE23_DRAIN_MINUTE",
    "LEAGUE_PRE23_SATISFIED_HOUR",
    "LEAGUE_PRE23_SATISFIED_MINUTE",
    "LeagueChallengeResult",
    "clamp_to_league_open_window_ms",
    "compute_league_challenge_effective_due_ms",
    "compute_pre23_drain_at_ms",
    "is_in_pre23_satisfaction_window",
    "is_league_challenge_enabled",
    "is_league_open_time",
    "next_league_open_at_ms",
    "read_league_challenge_next_due_ms",
    "read_league_challenge_pre23_drained_day",
    "read_league_keep_tickets",
    "sample_league_9h_cooldown_ms",
]
