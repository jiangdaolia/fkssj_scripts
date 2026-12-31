"""周活动「活动日门控」共享策略与当日持久化估算积分台账（ADR-0035 / ADR-0036 / ADR-0037）。

职责边界：
- 唯一配置真值源：仅读取 `activity.weekly.*`（绝不启用 4 组历史隐藏 `.weekly` 字段）；
- 统一按 `Asia/Shanghai` 自然星期、`timeRange`、`stopCondition` / `scoreTarget` / `customScore`
  计算周二海兽（`pet`）、周三藏品（`antique`）、周五装备（`equipment`）、周日英雄（`hero`）
  的当日有效门控态、品质顺序覆盖与下一个活动日窗口起点；
- 借助 `real_engine_daily_ledgers.module_states_json["activity.weekly"]` 按 `Asia/Shanghai` 自然日
  持久化当日估算积分台账，跨 0 点自动归零、进程重启/重连不丢失；
- 预留二期游戏内周活动面板 OCR 真值积分注入接口（支持参数/提供者注入与当日台账持久化写入两种方式），
  一期卡片与事件摘要统一明确标注为「估算积分」。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import re
from typing import Any, Literal, Protocol

from backend.engine.mock_engine import SHANGHAI_TZ, format_shanghai_day

WEEKLY_LEDGER_MODULE_ID = "activity.weekly"

WeeklySubKey = Literal["farming", "pet", "antique", "orders", "equipment", "hero"]
WeeklyQualityOrder = Literal["asc", "desc"]
WeeklyGatingPhase = Literal[
    "disabled",
    "non_event_day",
    "before_window",
    "active_window",
    "after_window",
    "score_reached",
]
WeeklyScoreSource = Literal["estimated", "panel_truth"]

_WEEKDAY_LABELS: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


@dataclass(frozen=True)
class WeeklySubEventSpec:
    """单个周活动主题的自然星期与能力元数据。"""

    sub_key: WeeklySubKey
    weekday: int  # datetime.weekday(): 0=周一 .. 6=周日
    weekday_label: str
    display_name: str
    has_quality_order: bool = False


WEEKLY_SUB_EVENT_SPECS: Mapping[str, WeeklySubEventSpec] = {
    "farming": WeeklySubEventSpec("farming", 0, "周一", "种田发育", False),
    "pet": WeeklySubEventSpec("pet", 1, "周二", "海兽培育", True),
    "antique": WeeklySubEventSpec("antique", 2, "周三", "藏品培养", False),
    "orders": WeeklySubEventSpec("orders", 3, "周四", "基地订单", False),
    "equipment": WeeklySubEventSpec("equipment", 4, "周五", "装备锻造", True),
    "hero": WeeklySubEventSpec("hero", 6, "周日", "英雄培育", False),
}

# 一期本地估算积分攻略分值表（ADR-0035 / ADR-0036 / ADR-0037）
EQUIP_WEEKLY_SCORES: Mapping[str, int] = {
    "BLUE": 60,
    "PURPLE": 960,
    "ORANGE": 9_600,
    "RED": 72_000,
}
PET_WEEKLY_SCORES: Mapping[str, int] = {
    "BLUE": 100,
    "PURPLE": 2_000,
    "ORANGE": 16_000,
    "RED": 100_000,
}
HERO_STARUP_WEEKLY_SCORES: Mapping[str, int] = {
    "BLUE": 500,
    "PURPLE": 1_000,
    "ORANGE": 1_500,
    "RED": 2_000,
}
HERO_RECRUIT_CARD_WEEKLY_SCORE: int = 60
ANTIQUE_STARUP_WEEKLY_SCORES: Mapping[str, int] = {
    "BLUE": 200,
    "PURPLE": 400,
    "ORANGE": 600,
    "RED": 600,
}


def get_equip_quality_score(quality_code: str | None) -> int:
    """返回指定品质装备在周五周活动中的单次估算分值。"""
    return int(EQUIP_WEEKLY_SCORES.get(str(quality_code or "").strip().upper(), 0))


def get_pet_quality_score(quality_code: str | None) -> int:
    """返回指定品质海兽在周二周活动中的单次估算分值。"""
    return int(PET_WEEKLY_SCORES.get(str(quality_code or "").strip().upper(), 0))


def get_hero_starup_score(quality_code: str | None) -> int:
    """返回指定品质英雄在周日周活动中的单次升星估算分值。"""
    return int(HERO_STARUP_WEEKLY_SCORES.get(str(quality_code or "").strip().upper(), 0))


def get_antique_starup_score(quality_code: str | None) -> int:
    """返回指定品质藏品在周三周活动中的单次升星估算分值。"""
    return int(
        ANTIQUE_STARUP_WEEKLY_SCORES.get(str(quality_code or "").strip().upper(), 0)
    )


def _require_sub_spec(sub_key: str) -> WeeklySubEventSpec:
    clean = str(sub_key or "").strip()
    spec = WEEKLY_SUB_EVENT_SPECS.get(clean)
    if spec is None:
        raise ValueError(f"未知的周活动主题标识: {sub_key!r}")
    return spec


def weekly_implemented_config_paths(sub_key: str) -> tuple[str, ...]:
    """返回某周活动主题在 ADR-0029 能力矩阵中应申报的精确可见配置路径。"""
    spec = _require_sub_spec(sub_key)
    prefix = f"activity.weekly.{spec.sub_key}"
    paths: list[str] = [
        "activity.weekly.enabled",
        f"{prefix}.enabled",
    ]
    if spec.has_quality_order:
        paths.append(f"{prefix}.qualityOrder")
    paths.extend(
        (
            f"{prefix}.timeRange",
            f"{prefix}.stopCondition",
            f"{prefix}.scoreTarget",
            f"{prefix}.customScore",
        )
    )
    return tuple(paths)


def weekly_watched_config_paths(sub_key: str) -> tuple[tuple[str, ...], ...]:
    """返回某周活动主题需登记至 `TaskDescriptor.watched_config_paths` 的配置路径元组。"""
    return tuple(
        tuple(path.split(".")) for path in weekly_implemented_config_paths(sub_key)
    )


@dataclass(frozen=True)
class WeeklyTimeRange:
    """周活动当日参与时间段（北京时间 `Asia/Shanghai`，左闭右开 `[start, end)`）。"""

    start_minutes: int = 0
    end_minutes: int = 24 * 60
    start_text: str = "00:00"
    end_text: str = "24:00"


@dataclass(frozen=True)
class WeeklyScoreRecord:
    """当日持久化周活动积分台账记录（支持一期估算积分与二期面板真值积分）。"""

    sub_key: str
    day_key: str
    estimated_score: int = 0
    verified_score: int | None = None
    verified_at_ms: int | None = None
    action_count: int = 0
    breakdown: Mapping[str, int] = field(default_factory=dict)
    updated_at_ms: int | None = None

    @property
    def score_source(self) -> WeeklyScoreSource:
        return "panel_truth" if self.verified_score is not None else "estimated"

    @property
    def effective_score(self) -> int:
        return (
            int(self.verified_score)
            if self.verified_score is not None
            else int(self.estimated_score)
        )


class WeeklyTruthScoreProvider(Protocol):
    """二期游戏内周活动面板 OCR 真值积分提供者协议（按需注入覆盖本地估算积分）。"""

    def get_verified_score(
        self,
        sub_key: str,
        *,
        day_key: str,
        now_ms: int,
    ) -> int | None: ...


@dataclass(frozen=True)
class WeeklyGatingDecision:
    """单个周活动主题在给定时刻的只读活动日门控裁决结果。"""

    sub_key: str
    day_key: str
    gating_active: bool
    suppressed: bool
    phase: WeeklyGatingPhase
    reason: str
    summary: str
    stop_condition: str
    target_score: int | None
    score_record: WeeklyScoreRecord
    effective_score: int
    score_source: WeeklyScoreSource
    score_reached: bool
    quality_order_override: WeeklyQualityOrder | None
    time_range: WeeklyTimeRange
    window_start_ms: int | None
    window_end_ms: int | None
    next_window_start_ms: int | None
    wake_at_ms: int | None


def _parse_hhmm_minutes(raw: Any, *, allow_24: bool) -> int | None:
    text = str(raw or "").strip()
    m = _HHMM_RE.match(text)
    if m is None:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2))
    if minute < 0 or minute >= 60:
        return None
    if hour == 24 and minute == 0 and allow_24:
        return 24 * 60
    if 0 <= hour <= 23:
        return hour * 60 + minute
    return None


def _format_minutes(total_minutes: int) -> str:
    if total_minutes >= 24 * 60:
        return "24:00"
    h, m = divmod(max(0, int(total_minutes)), 60)
    return f"{h:02d}:{m:02d}"


def parse_weekly_time_range(raw: Any) -> WeeklyTimeRange:
    """解析 `activity.weekly.<sub_key>.timeRange`，非法或缺失时安全回退至 `00:00-24:00`。"""
    if not isinstance(raw, Mapping):
        return WeeklyTimeRange()
    start_min = _parse_hhmm_minutes(raw.get("start"), allow_24=False)
    end_min = _parse_hhmm_minutes(raw.get("end"), allow_24=True)
    if start_min is None or end_min is None or end_min <= start_min:
        return WeeklyTimeRange()
    return WeeklyTimeRange(
        start_minutes=start_min,
        end_minutes=end_min,
        start_text=_format_minutes(start_min),
        end_text=_format_minutes(end_min),
    )


def format_shanghai_window_label(ts_ms: int | None) -> str:
    """将唤醒时间戳格式化为面向卡片/日志的北京时间星期与时刻标签（如 `周五 08:30`）。"""
    if ts_ms is None or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    weekday_label = _WEEKDAY_LABELS[dt.weekday()]
    return f"{weekday_label} {dt.strftime('%H:%M')}"


def compute_weekly_window_bounds(
    sub_key: str,
    *,
    now_ms: int,
    time_range: WeeklyTimeRange,
) -> tuple[bool, int | None, int | None, int]:
    """按 `Asia/Shanghai` 自然星期计算当日窗口与下一个窗口起点。

    返回 `(is_event_day, today_start_ms, today_end_ms, next_window_start_ms)`：
    - 非目标活动日：`is_event_day=False`，`next_window_start_ms` 为即将到来的目标活动日 `timeRange.start`；
    - 目标活动日且早于 `today_start_ms`：`next_window_start_ms == today_start_ms`；
    - 目标活动日且已进入或越过 `today_start_ms`：`next_window_start_ms` 为下周同一活动日 `timeRange.start`。
    """
    spec = _require_sub_spec(sub_key)
    now_i = int(now_ms)
    dt_now = datetime.fromtimestamp(now_i / 1000.0, tz=SHANGHAI_TZ)
    day_start = dt_now.replace(hour=0, minute=0, second=0, microsecond=0)

    if dt_now.weekday() == spec.weekday:
        today_start_ms = int(
            (day_start + timedelta(minutes=time_range.start_minutes)).timestamp() * 1000
        )
        today_end_ms = int(
            (day_start + timedelta(minutes=time_range.end_minutes)).timestamp() * 1000
        )
        if now_i < today_start_ms:
            next_start_ms = today_start_ms
        else:
            next_start_ms = int(
                (
                    day_start + timedelta(days=7, minutes=time_range.start_minutes)
                ).timestamp()
                * 1000
            )
        return True, today_start_ms, today_end_ms, next_start_ms

    days_ahead = (spec.weekday - dt_now.weekday()) % 7
    if days_ahead <= 0:
        days_ahead = 7
    next_start_ms = int(
        (
            day_start + timedelta(days=days_ahead, minutes=time_range.start_minutes)
        ).timestamp()
        * 1000
    )
    return False, None, None, next_start_ms


def _extract_weekly_cfg(
    *,
    desired_config: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> Mapping[str, Any]:
    if desired_config is not None:
        activity = desired_config.get("activity")
        if isinstance(activity, Mapping):
            weekly = activity.get("weekly")
            if isinstance(weekly, Mapping):
                return weekly
        return {}
    for src in (view, ctx):
        if src is None:
            continue
        getter = getattr(src, "get_config_slice", None)
        if callable(getter):
            raw = getter("activity", "weekly")
            if isinstance(raw, Mapping):
                return raw
        dc = getattr(src, "desired_config", None)
        if isinstance(dc, Mapping):
            activity = dc.get("activity")
            if isinstance(activity, Mapping):
                weekly = activity.get("weekly")
                if isinstance(weekly, Mapping):
                    return weekly
    return {}


def _opt_nonneg_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        val = int(value)
    except (TypeError, ValueError):
        return None
    return val if val >= 0 else None


def _extract_weekly_ledger_state(
    *,
    day_key: str,
    daily_state: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> Mapping[str, Any]:
    if isinstance(daily_state, Mapping):
        return daily_state

    if isinstance(daily_ledger, Mapping):
        ledger_day = str(daily_ledger.get("dayKey") or "").strip()
        if not ledger_day or ledger_day == day_key:
            mod_states = daily_ledger.get("moduleStates")
            if isinstance(mod_states, Mapping):
                raw = mod_states.get(WEEKLY_LEDGER_MODULE_ID)
                if isinstance(raw, Mapping):
                    return raw

    if view is not None:
        view_day = str(getattr(view, "day_key", "") or "").strip()
        if not view_day or view_day == day_key:
            getter = getattr(view, "get_module_daily_state", None)
            if callable(getter):
                raw = getter(WEEKLY_LEDGER_MODULE_ID)
                if isinstance(raw, Mapping) and raw:
                    return raw
        v_ledger = getattr(view, "daily_ledger", None)
        if isinstance(v_ledger, Mapping):
            ledger_day = str(v_ledger.get("dayKey") or "").strip()
            if not ledger_day or ledger_day == day_key:
                mod_states = v_ledger.get("moduleStates")
                if isinstance(mod_states, Mapping):
                    raw = mod_states.get(WEEKLY_LEDGER_MODULE_ID)
                    if isinstance(raw, Mapping):
                        return raw

    if ctx is not None:
        c_ledger = getattr(ctx, "daily_ledger", None)
        if isinstance(c_ledger, Mapping):
            ledger_day = str(c_ledger.get("dayKey") or "").strip()
            if ledger_day == day_key:
                mod_states = c_ledger.get("moduleStates")
                if isinstance(mod_states, Mapping):
                    raw = mod_states.get(WEEKLY_LEDGER_MODULE_ID)
                    if isinstance(raw, Mapping):
                        return raw
        sink = getattr(ctx, "sink", None)
        store = getattr(sink, "store", None) if sink is not None else None
        if store is not None and hasattr(store, "get_module_daily_state"):
            try:
                raw = store.get_module_daily_state(
                    int(getattr(ctx, "account_id", 0)),
                    WEEKLY_LEDGER_MODULE_ID,
                    day_key=day_key,
                )
                if isinstance(raw, Mapping):
                    return raw
            except Exception:
                pass
        if isinstance(c_ledger, Mapping) and not str(c_ledger.get("dayKey") or "").strip():
            mod_states = c_ledger.get("moduleStates")
            if isinstance(mod_states, Mapping):
                raw = mod_states.get(WEEKLY_LEDGER_MODULE_ID)
                if isinstance(raw, Mapping):
                    return raw
    return {}


def read_weekly_score_record(
    sub_key: str,
    *,
    day_key: str,
    daily_state: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> WeeklyScoreRecord:
    """只读读取指定自然日与周活动主题的积分台账记录（跨日不串联）。"""
    spec = _require_sub_spec(sub_key)
    root = _extract_weekly_ledger_state(
        day_key=day_key,
        daily_state=daily_state,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
    )
    entry = root.get(spec.sub_key)
    if not isinstance(entry, Mapping):
        return WeeklyScoreRecord(sub_key=spec.sub_key, day_key=day_key)

    entry_day = str(entry.get("dayKey") or "").strip()
    if entry_day and entry_day != day_key:
        return WeeklyScoreRecord(sub_key=spec.sub_key, day_key=day_key)

    est = _opt_nonneg_int(entry.get("estimatedScore")) or 0
    ver = _opt_nonneg_int(entry.get("verifiedScore"))
    ver_at = _opt_nonneg_int(entry.get("verifiedAt"))
    act_cnt = _opt_nonneg_int(entry.get("actionCount")) or 0
    upd_at = _opt_nonneg_int(entry.get("updatedAt"))
    raw_bd = entry.get("breakdown")
    breakdown: dict[str, int] = {}
    if isinstance(raw_bd, Mapping):
        for k, v in raw_bd.items():
            clean_k = str(k or "").strip()
            clean_v = _opt_nonneg_int(v)
            if clean_k and clean_v is not None:
                breakdown[clean_k] = clean_v

    return WeeklyScoreRecord(
        sub_key=spec.sub_key,
        day_key=day_key,
        estimated_score=est,
        verified_score=ver,
        verified_at_ms=ver_at,
        action_count=act_cnt,
        breakdown=breakdown,
        updated_at_ms=upd_at,
    )


def _resolve_target_score(sub_cfg: Mapping[str, Any]) -> tuple[str, int | None]:
    raw_stop = str(sub_cfg.get("stopCondition") or "time").strip().lower()
    stop_condition = "score" if raw_stop == "score" else "time"
    if stop_condition != "score":
        return "time", None
    raw_target = str(sub_cfg.get("scoreTarget") or "unlimited").strip().lower()
    if raw_target == "unlimited" or not raw_target:
        return "score", None
    if raw_target == "custom":
        custom_val = _opt_nonneg_int(sub_cfg.get("customScore"))
        # Fail-Closed：schema 要求 customScore 必填，若运行态意外为 None 按 0 处理禁止盲目消耗
        return "score", custom_val if custom_val is not None else 0
    parsed = _opt_nonneg_int(raw_target)
    return "score", parsed


def _normalize_quality_order(raw: Any) -> WeeklyQualityOrder:
    text = str(raw or "asc").strip().lower()
    return "desc" if text == "desc" else "asc"


def _score_label(source: WeeklyScoreSource) -> str:
    return "面板积分" if source == "panel_truth" else "估算积分"


def evaluate_weekly_gating(
    sub_key: str,
    *,
    now_ms: int,
    desired_config: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
    daily_ledger: Mapping[str, Any] | None = None,
    daily_state: Mapping[str, Any] | None = None,
    verified_score: int | None = None,
    truth_score_provider: WeeklyTruthScoreProvider | None = None,
) -> WeeklyGatingDecision:
    """纯只读评估指定周活动主题在 `now_ms` 时刻的活动日门控状态。"""
    spec = _require_sub_spec(sub_key)
    now_i = int(now_ms)
    day_key = format_shanghai_day(now_i)

    weekly_cfg = _extract_weekly_cfg(
        desired_config=desired_config, view=view, ctx=ctx
    )
    sub_cfg_raw = weekly_cfg.get(spec.sub_key)
    sub_cfg: Mapping[str, Any] = (
        sub_cfg_raw if isinstance(sub_cfg_raw, Mapping) else {}
    )
    gating_active = bool(weekly_cfg.get("enabled", False)) and bool(
        sub_cfg.get("enabled", False)
    )

    time_range = parse_weekly_time_range(sub_cfg.get("timeRange"))
    base_record = read_weekly_score_record(
        spec.sub_key,
        day_key=day_key,
        daily_state=daily_state,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
    )

    # 二期面板真值积分注入优先覆盖本地估算积分（显式参数 > 提供者 > 台账持久化真值 > 估算值）
    injected_verified = _opt_nonneg_int(verified_score)
    if injected_verified is None and truth_score_provider is not None:
        injected_verified = _opt_nonneg_int(
            truth_score_provider.get_verified_score(
                spec.sub_key, day_key=day_key, now_ms=now_i
            )
        )
    if injected_verified is not None:
        score_record = WeeklyScoreRecord(
            sub_key=base_record.sub_key,
            day_key=base_record.day_key,
            estimated_score=base_record.estimated_score,
            verified_score=injected_verified,
            verified_at_ms=now_i,
            action_count=base_record.action_count,
            breakdown=base_record.breakdown,
            updated_at_ms=base_record.updated_at_ms,
        )
    else:
        score_record = base_record

    stop_condition, target_score = _resolve_target_score(sub_cfg)
    effective_score = score_record.effective_score
    score_source = score_record.score_source
    score_tag = _score_label(score_source)
    score_reached = target_score is not None and effective_score >= target_score

    if not gating_active:
        return WeeklyGatingDecision(
            sub_key=spec.sub_key,
            day_key=day_key,
            gating_active=False,
            suppressed=False,
            phase="disabled",
            reason="weekly_gating_disabled",
            summary="周活动门控未启用",
            stop_condition=stop_condition,
            target_score=target_score,
            score_record=score_record,
            effective_score=effective_score,
            score_source=score_source,
            score_reached=False,
            quality_order_override=None,
            time_range=time_range,
            window_start_ms=None,
            window_end_ms=None,
            next_window_start_ms=None,
            wake_at_ms=None,
        )

    is_event_day, today_start_ms, today_end_ms, next_start_ms = (
        compute_weekly_window_bounds(spec.sub_key, now_ms=now_i, time_range=time_range)
    )
    next_label = format_shanghai_window_label(next_start_ms)

    if not is_event_day:
        return WeeklyGatingDecision(
            sub_key=spec.sub_key,
            day_key=day_key,
            gating_active=True,
            suppressed=True,
            phase="non_event_day",
            reason=f"weekly_{spec.sub_key}_non_event_day",
            summary=f"非{spec.weekday_label}{spec.display_name}日，抑制中（下次：{next_label}）",
            stop_condition=stop_condition,
            target_score=target_score,
            score_record=score_record,
            effective_score=effective_score,
            score_source=score_source,
            score_reached=False,
            quality_order_override=None,
            time_range=time_range,
            window_start_ms=None,
            window_end_ms=None,
            next_window_start_ms=next_start_ms,
            wake_at_ms=next_start_ms,
        )

    assert today_start_ms is not None and today_end_ms is not None

    if now_i < today_start_ms:
        return WeeklyGatingDecision(
            sub_key=spec.sub_key,
            day_key=day_key,
            gating_active=True,
            suppressed=True,
            phase="before_window",
            reason=f"weekly_{spec.sub_key}_before_window",
            summary=f"未到{spec.weekday_label}活动时段，抑制中（窗口：{next_label}）",
            stop_condition=stop_condition,
            target_score=target_score,
            score_record=score_record,
            effective_score=effective_score,
            score_source=score_source,
            score_reached=False,
            quality_order_override=None,
            time_range=time_range,
            window_start_ms=today_start_ms,
            window_end_ms=today_end_ms,
            next_window_start_ms=next_start_ms,
            wake_at_ms=next_start_ms,
        )

    if now_i >= today_end_ms:
        return WeeklyGatingDecision(
            sub_key=spec.sub_key,
            day_key=day_key,
            gating_active=True,
            suppressed=True,
            phase="after_window",
            reason=f"weekly_{spec.sub_key}_after_window",
            summary=(
                f"已过{spec.weekday_label}活动时段，恢复抑制（{score_tag} {effective_score}，"
                f"下次：{next_label}）"
            ),
            stop_condition=stop_condition,
            target_score=target_score,
            score_record=score_record,
            effective_score=effective_score,
            score_source=score_source,
            score_reached=score_reached,
            quality_order_override=None,
            time_range=time_range,
            window_start_ms=today_start_ms,
            window_end_ms=today_end_ms,
            next_window_start_ms=next_start_ms,
            wake_at_ms=next_start_ms,
        )

    if score_reached:
        return WeeklyGatingDecision(
            sub_key=spec.sub_key,
            day_key=day_key,
            gating_active=True,
            suppressed=True,
            phase="score_reached",
            reason=f"weekly_{spec.sub_key}_score_reached",
            summary=(
                f"{score_tag} {effective_score}/{target_score} 已达标，切回抑制"
                f"（下次：{next_label}）"
            ),
            stop_condition=stop_condition,
            target_score=target_score,
            score_record=score_record,
            effective_score=effective_score,
            score_source=score_source,
            score_reached=True,
            quality_order_override=None,
            time_range=time_range,
            window_start_ms=today_start_ms,
            window_end_ms=today_end_ms,
            next_window_start_ms=next_start_ms,
            wake_at_ms=next_start_ms,
        )

    quality_override = (
        _normalize_quality_order(sub_cfg.get("qualityOrder"))
        if spec.has_quality_order
        else None
    )
    score_desc = (
        f"{score_tag} {effective_score}/{target_score}"
        if target_score is not None
        else f"{score_tag} {effective_score}"
    )
    return WeeklyGatingDecision(
        sub_key=spec.sub_key,
        day_key=day_key,
        gating_active=True,
        suppressed=False,
        phase="active_window",
        reason=f"weekly_{spec.sub_key}_active_window",
        summary=(
            f"{spec.weekday_label}活动窗口放行中（{time_range.start_text}-{time_range.end_text}，"
            f"{score_desc}）"
        ),
        stop_condition=stop_condition,
        target_score=target_score,
        score_record=score_record,
        effective_score=effective_score,
        score_source=score_source,
        score_reached=False,
        quality_order_override=quality_override,
        time_range=time_range,
        window_start_ms=today_start_ms,
        window_end_ms=today_end_ms,
        next_window_start_ms=next_start_ms,
        wake_at_ms=None,
    )


async def persist_module_daily_state(
    ctx: Any,
    module_id: str,
    patch: Mapping[str, Any],
    *,
    day_key: str,
    now_ms: int,
) -> None:
    """将模块当日状态补丁持久化写入 SQLite 日台账，并同步刷新 `ctx.daily_ledger` 与 legacy 上下文。"""
    clean_patch = dict(patch)
    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_module_daily_state"):
        await sink.update_module_daily_state(
            int(getattr(ctx, "account_id", 0)),
            module_id,
            clean_patch,
            day_key=day_key,
            now_ms=int(now_ms),
        )
        if hasattr(sink, "get_daily_ledger"):
            refreshed = await sink.get_daily_ledger(
                int(getattr(ctx, "account_id", 0)),
                day_key=day_key,
                now_ms=int(now_ms),
            )
            ctx.day_key = day_key
            ctx.daily_ledger = refreshed
            legacy = (
                ctx.as_legacy_cycle_context()
                if hasattr(ctx, "as_legacy_cycle_context")
                else None
            )
            if legacy is not None:
                legacy.day_key = day_key
                legacy.daily_ledger = dict(refreshed)
            return

    if hasattr(ctx, "update_module_daily_state"):
        await ctx.update_module_daily_state(module_id, clean_patch)
        if isinstance(getattr(ctx, "daily_ledger", None), dict):
            ctx.daily_ledger.setdefault("dayKey", day_key)
        return

    # 纯内存兜底（无 sink 且无 update_module_daily_state）
    ledger = dict(getattr(ctx, "daily_ledger", None) or {})
    if str(ledger.get("dayKey") or "").strip() not in ("", day_key):
        ledger["moduleStates"] = {}
    ledger["dayKey"] = day_key
    mod_states = dict(ledger.get("moduleStates") or {})
    cur = dict(mod_states.get(module_id) or {})
    cur.update(clean_patch)
    mod_states[module_id] = cur
    ledger["moduleStates"] = mod_states
    ctx.daily_ledger = ledger


def read_module_daily_state(
    module_id: str,
    *,
    day_key: str,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> Mapping[str, Any]:
    """按 `daily_ledger` → `view` → `ctx` 顺序读取指定模块在 `day_key` 当日的持久化状态。"""
    if isinstance(daily_ledger, Mapping):
        ledger_day = str(daily_ledger.get("dayKey") or "").strip()
        if not ledger_day or ledger_day == day_key:
            ms = daily_ledger.get("moduleStates")
            if isinstance(ms, Mapping):
                raw = ms.get(module_id)
                if isinstance(raw, Mapping):
                    return raw
    if view is not None:
        v_day = str(getattr(view, "day_key", "") or "").strip()
        if not v_day or v_day == day_key:
            getter = getattr(view, "get_module_daily_state", None)
            if callable(getter):
                raw = getter(module_id)
                if isinstance(raw, Mapping) and raw:
                    return raw
        v_ledger = getattr(view, "daily_ledger", None)
        if isinstance(v_ledger, Mapping):
            ledger_day = str(v_ledger.get("dayKey") or "").strip()
            if not ledger_day or ledger_day == day_key:
                ms = v_ledger.get("moduleStates")
                if isinstance(ms, Mapping):
                    raw = ms.get(module_id)
                    if isinstance(raw, Mapping):
                        return raw
    if ctx is not None:
        c_ledger = getattr(ctx, "daily_ledger", None)
        if isinstance(c_ledger, Mapping):
            ledger_day = str(c_ledger.get("dayKey") or "").strip()
            if not ledger_day or ledger_day == day_key:
                ms = c_ledger.get("moduleStates")
                if isinstance(ms, Mapping):
                    raw = ms.get(module_id)
                    if isinstance(raw, Mapping):
                        return raw
    return {}


async def _persist_weekly_sub_entry(
    ctx: Any,
    *,
    sub_key: str,
    day_key: str,
    now_ms: int,
    entry: Mapping[str, Any],
) -> None:
    await persist_module_daily_state(
        ctx,
        WEEKLY_LEDGER_MODULE_ID,
        {sub_key: dict(entry)},
        day_key=day_key,
        now_ms=now_ms,
    )


def _serialize_score_record(
    record: WeeklyScoreRecord,
    *,
    verified_source: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dayKey": record.day_key,
        "estimatedScore": int(record.estimated_score),
        "actionCount": int(record.action_count),
        "breakdown": {str(k): int(v) for k, v in record.breakdown.items()},
        "updatedAt": record.updated_at_ms,
    }
    if record.verified_score is not None:
        payload["verifiedScore"] = int(record.verified_score)
        payload["verifiedAt"] = record.verified_at_ms
        if verified_source:
            payload["verifiedSource"] = verified_source
    return payload


async def record_weekly_estimated_score(
    ctx: Any,
    sub_key: str,
    *,
    delta: int,
    now_ms: int,
    category: str = "",
    count: int = 1,
) -> WeeklyScoreRecord:
    """累加指定周活动主题的当日估算积分并持久化落盘（按 `Asia/Shanghai` 自然日隔离）。"""
    spec = _require_sub_spec(sub_key)
    now_i = int(now_ms)
    day_key = format_shanghai_day(now_i)
    add_score = max(0, int(delta))
    add_count = max(0, int(count))

    current = read_weekly_score_record(spec.sub_key, day_key=day_key, ctx=ctx)
    new_breakdown = dict(current.breakdown)
    clean_cat = str(category or "").strip()
    if clean_cat and add_count > 0:
        new_breakdown[clean_cat] = int(new_breakdown.get(clean_cat, 0)) + add_count

    updated = WeeklyScoreRecord(
        sub_key=spec.sub_key,
        day_key=day_key,
        estimated_score=current.estimated_score + add_score,
        verified_score=current.verified_score,
        verified_at_ms=current.verified_at_ms,
        action_count=current.action_count + add_count,
        breakdown=new_breakdown,
        updated_at_ms=now_i,
    )
    await _persist_weekly_sub_entry(
        ctx,
        sub_key=spec.sub_key,
        day_key=day_key,
        now_ms=now_i,
        entry=_serialize_score_record(updated),
    )
    return updated


async def record_weekly_verified_score(
    ctx: Any,
    sub_key: str,
    *,
    verified_score: int,
    now_ms: int,
    source_note: str = "panel_ocr",
) -> WeeklyScoreRecord:
    """二期面板真值积分注入：将游戏内周活动面板实测真值积分写入当日台账并覆盖本地估算。"""
    spec = _require_sub_spec(sub_key)
    now_i = int(now_ms)
    day_key = format_shanghai_day(now_i)
    clean_score = max(0, int(verified_score))

    current = read_weekly_score_record(spec.sub_key, day_key=day_key, ctx=ctx)
    updated = WeeklyScoreRecord(
        sub_key=spec.sub_key,
        day_key=day_key,
        estimated_score=current.estimated_score,
        verified_score=clean_score,
        verified_at_ms=now_i,
        action_count=current.action_count,
        breakdown=dict(current.breakdown),
        updated_at_ms=now_i,
    )
    await _persist_weekly_sub_entry(
        ctx,
        sub_key=spec.sub_key,
        day_key=day_key,
        now_ms=now_i,
        entry=_serialize_score_record(updated, verified_source=source_note),
    )
    return updated


def format_weekly_score_display(decision: WeeklyGatingDecision) -> str:
    """格式化面向卡片/事件的周活动积分展示文案（一期明确标注「估算积分」）。"""
    tag = _score_label(decision.score_source)
    if decision.target_score is not None:
        suffix = "（已达标）" if decision.score_reached else ""
        return f"{decision.effective_score}/{decision.target_score}（{tag}{suffix}）"
    return f"{decision.effective_score}（{tag}）"


def read_module_cooldown_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    cooldown_key: str,
) -> int | None:
    """兼容扁平 `cooldowns` 与嵌套 `moduleCooldowns` 读取模块持久化冷却时间戳。"""
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        raw = cooldowns.get(f"{module_id}:{cooldown_key}")
        if not isinstance(raw, bool) and raw is not None:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        m_cd = mod_cds.get(module_id)
        if isinstance(m_cd, Mapping):
            raw = m_cd.get(cooldown_key)
            if not isinstance(raw, bool) and raw is not None:
                try:
                    val = int(raw)
                    if val > 0:
                        return val
                except (TypeError, ValueError):
                    pass
    return None


WEEKLY_DEFAULT_TIER_LADDER: tuple[int, ...] = (24_000, 20_000, 16_000)
WEEKLY_DEFAULT_STOP_LOSS_FLOOR: int = 16_000

WeeklyTieredPlanReason = Literal[
    "time_window",
    "unlimited_target",
    "already_reached",
    "target_feasible",
    "downgraded",
    "below_stop_loss_floor",
]


@dataclass(frozen=True)
class WeeklyTieredTargetPlan:
    """跨模块共享的周活动阶梯降档（24000 → 20000 → 16000）与 16,000 止损底线规划结果。"""

    should_proceed: bool
    configured_target_score: int | None
    effective_target_score: int | None
    current_score: int
    projected_total_score: int
    remaining_score_gap: int | None
    downgraded: bool
    stop_loss_triggered: bool
    reason: WeeklyTieredPlanReason


def plan_weekly_tiered_target(
    *,
    gating_active: bool = True,
    stop_condition: str,
    score_target_raw: str | None = None,
    configured_target_score: int | None,
    current_score: int,
    projected_total_score: int,
    tier_ladder: tuple[int, ...] = WEEKLY_DEFAULT_TIER_LADDER,
    stop_loss_floor: int = WEEKLY_DEFAULT_STOP_LOSS_FLOOR,
) -> WeeklyTieredTargetPlan:
    """统一周活动阶梯降档与 16,000 分止损底线纯领域裁决（供周日英雄与周三藏品共同复用）。

    统一规范边界：
    - `not gating_active` 或 `stop_condition != "score"`：按时间段放行，豁免止损底线；
    - `score_target_raw == "unlimited"` 或 `configured_target_score is None`：不设上限放行，豁免止损底线；
    - `configured_target_score <= 0` 或 `current_score >= configured_target_score`：已达标停手；
    - `custom` 与标准档统一逻辑：
      - 若 `configured_target_score >= stop_loss_floor`：先判断 `projected_total_score >= configured_target_score`；
        不足则沿 `tier_ladder`（`24000 -> 20000 -> 16000`）降档至满足 `stop_loss_floor <= tier <= configured_target_score`
        且 `projected_total_score >= tier` 的最高档；若仍无满足档位（含 `< stop_loss_floor`），触发止损；
      - 若用户显式设置了低于 `stop_loss_floor` 的自定义目标（`custom` 且 `0 < configured_target_score < stop_loss_floor`）：
        达标可行则按自定义目标执行，否则触发止损。
    - 降档后若 `current_score >= chosen_target`，直接判 `already_reached` 避免无效多耗。
    """
    cur = max(0, int(current_score))
    projected = max(0, int(projected_total_score))
    clean_stop = str(stop_condition or "time").strip().lower()
    clean_raw = str(score_target_raw or "").strip().lower()

    if not gating_active or clean_stop != "score":
        return WeeklyTieredTargetPlan(
            should_proceed=True,
            configured_target_score=None,
            effective_target_score=None,
            current_score=cur,
            projected_total_score=projected,
            remaining_score_gap=None,
            downgraded=False,
            stop_loss_triggered=False,
            reason="time_window",
        )

    if clean_raw == "unlimited" or configured_target_score is None:
        return WeeklyTieredTargetPlan(
            should_proceed=True,
            configured_target_score=None,
            effective_target_score=None,
            current_score=cur,
            projected_total_score=projected,
            remaining_score_gap=None,
            downgraded=False,
            stop_loss_triggered=False,
            reason="unlimited_target",
        )

    cfg_target = max(0, int(configured_target_score))
    if cfg_target <= 0 or cur >= cfg_target:
        return WeeklyTieredTargetPlan(
            should_proceed=False,
            configured_target_score=cfg_target,
            effective_target_score=cfg_target,
            current_score=cur,
            projected_total_score=projected,
            remaining_score_gap=0,
            downgraded=False,
            stop_loss_triggered=False,
            reason="already_reached",
        )

    floor = max(0, int(stop_loss_floor))
    chosen_target: int | None = None
    if cfg_target < floor:
        if projected >= cfg_target:
            chosen_target = cfg_target
    elif projected >= cfg_target:
        chosen_target = cfg_target
    elif projected >= floor:
        for tier in tier_ladder:
            if floor <= tier <= cfg_target and projected >= tier:
                chosen_target = tier
                break

    if chosen_target is None:
        return WeeklyTieredTargetPlan(
            should_proceed=False,
            configured_target_score=cfg_target,
            effective_target_score=None,
            current_score=cur,
            projected_total_score=projected,
            remaining_score_gap=None,
            downgraded=False,
            stop_loss_triggered=True,
            reason="below_stop_loss_floor",
        )

    downgraded = chosen_target < cfg_target
    if cur >= chosen_target:
        return WeeklyTieredTargetPlan(
            should_proceed=False,
            configured_target_score=cfg_target,
            effective_target_score=chosen_target,
            current_score=cur,
            projected_total_score=projected,
            remaining_score_gap=0,
            downgraded=downgraded,
            stop_loss_triggered=False,
            reason="already_reached",
        )

    return WeeklyTieredTargetPlan(
        should_proceed=True,
        configured_target_score=cfg_target,
        effective_target_score=chosen_target,
        current_score=cur,
        projected_total_score=projected,
        remaining_score_gap=max(0, chosen_target - cur),
        downgraded=downgraded,
        stop_loss_triggered=False,
        reason="downgraded" if downgraded else "target_feasible",
    )


async def persist_module_cooldowns(
    ctx: Any,
    module_id: str,
    updates: Mapping[str, int | None],
) -> None:
    """将模块冷却补丁同步写入 `ctx.runtime_state`（扁平 + 嵌套）、legacy 上下文及持久化 sink。"""
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    for key, val in updates.items():
        ns_key = f"{module_id}:{key}"
        if val is None:
            cooldowns.pop(ns_key, None)
        else:
            cooldowns[ns_key] = int(val)

    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns

    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = (
        dict(mod_cds.get(module_id) or {})
        if isinstance(mod_cds.get(module_id), Mapping)
        else {}
    )
    for key, val in updates.items():
        if val is None:
            cur_mod_cd.pop(key, None)
        else:
            cur_mod_cd[key] = int(val)
    mod_cds[module_id] = cur_mod_cd
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt

    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        sink = getattr(ctx, "sink", None)
        if sink is None or hasattr(sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, dict(updates))


def align_due_with_weekly_window(
    raw_due_ms: int,
    decision: WeeklyGatingDecision,
) -> tuple[int, int | None]:
    """当周活动门控激活且计算冷却将越过当日窗口终点或已达标时，将冷却精准对齐下一个活动日窗口起点。

    返回 `(effective_due_ms, weekly_aligned_due_at)`：
    - 若未受周活动对齐，`weekly_aligned_due_at` 为 `None`；
    - 若已对齐至下个活动日起点，两者相等，便于关闭周活动或调整 `timeRange` 时识别并解除旧对齐冷却。
    """
    if not decision.gating_active:
        return int(raw_due_ms), None
    if decision.suppressed and decision.wake_at_ms is not None:
        return int(decision.wake_at_ms), int(decision.wake_at_ms)
    if (
        decision.window_end_ms is not None
        and decision.next_window_start_ms is not None
        and int(raw_due_ms) >= int(decision.window_end_ms)
    ):
        return int(decision.next_window_start_ms), int(decision.next_window_start_ms)
    return int(raw_due_ms), None


__all__ = [
    "ANTIQUE_STARUP_WEEKLY_SCORES",
    "EQUIP_WEEKLY_SCORES",
    "HERO_RECRUIT_CARD_WEEKLY_SCORE",
    "HERO_STARUP_WEEKLY_SCORES",
    "PET_WEEKLY_SCORES",
    "WEEKLY_DEFAULT_STOP_LOSS_FLOOR",
    "WEEKLY_DEFAULT_TIER_LADDER",
    "WEEKLY_LEDGER_MODULE_ID",
    "WEEKLY_SUB_EVENT_SPECS",
    "WeeklyGatingDecision",
    "WeeklyGatingPhase",
    "WeeklyQualityOrder",
    "WeeklyScoreRecord",
    "WeeklyScoreSource",
    "WeeklySubEventSpec",
    "WeeklySubKey",
    "WeeklyTieredPlanReason",
    "WeeklyTieredTargetPlan",
    "WeeklyTimeRange",
    "WeeklyTruthScoreProvider",
    "align_due_with_weekly_window",
    "compute_weekly_window_bounds",
    "evaluate_weekly_gating",
    "format_shanghai_window_label",
    "format_weekly_score_display",
    "get_antique_starup_score",
    "get_equip_quality_score",
    "get_hero_starup_score",
    "get_pet_quality_score",
    "parse_weekly_time_range",
    "persist_module_cooldowns",
    "persist_module_daily_state",
    "plan_weekly_tiered_target",
    "read_module_cooldown_ms",
    "read_module_daily_state",
    "read_weekly_score_record",
    "record_weekly_estimated_score",
    "record_weekly_verified_score",
    "weekly_implemented_config_paths",
    "weekly_watched_config_paths",
]
