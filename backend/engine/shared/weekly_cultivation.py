"""跨玩法周培育共享日态管理、配置签名、阶梯目标规划与唤醒解析深模块（Spec #356 / #369 / ADR-0040）。

职责边界：
- 坚持组合优先原则，不建跨玩法任务基类继承树；由周日英雄培育（`hero`）与周三藏品培养（`antique`）
  各自声明 `WeeklyCultivationSpec` 组合复用；
- 收口两类周培育完全同构的五项纯领域/持久化契约：
  1. 配置签名计算（周活动公共配置 + 领域专属扩展项，热更新配置自动解锁旧止损/降档锁）；
  2. 当日决策快照读写与跨自然日隔离（`WeeklyCultivationDailyState`）；
  3. 阶梯降档（`24000 → 20000 → 16000`）与 `16,000` 分止损底线规划及票数缺口估算；
  4. 当日已结案（达标/止损）准入裁决（对齐下周活动日窗口起点）；
  5. 多等待源最短唤醒计算（`min(...)` 合并周活动门控、当日结案态、内存输出与非对齐冷却）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.engine.core.contracts import EligibilityView, TaskEligibility
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    persist_module_daily_state,
    read_module_cooldown_ms,
    read_module_daily_state,
)
from backend.engine.shared.weekly_policy import (
    WEEKLY_DEFAULT_STOP_LOSS_FLOOR,
    WEEKLY_DEFAULT_TIER_LADDER,
    WeeklyGatingDecision,
    WeeklySubKey,
    WeeklyTieredPlanReason,
    evaluate_weekly_gating,
    plan_weekly_tiered_target,
)


@dataclass(frozen=True)
class WeeklyCultivationSpec:
    """声明单一周培育主题的日态前缀、配置签名扩展与冷却唤醒元数据（组合规格）。"""

    sub_key: WeeklySubKey
    module_id: str
    task_id: str
    state_prefix: str
    config_sig_sub_flag: str
    cooldown_key: str
    weekly_aligned_key: str
    score_per_ticket: int
    stop_loss_eligibility_reason: str
    downgraded_reached_eligibility_reason: str
    extra_sig_parts: Callable[[Mapping[str, Any]], Sequence[str]]
    tier_ladder: tuple[int, ...] = WEEKLY_DEFAULT_TIER_LADDER
    stop_loss_floor: int = WEEKLY_DEFAULT_STOP_LOSS_FLOOR


@dataclass(frozen=True)
class WeeklyCultivationDailyState:
    """当日持久化的周培育降档/止损/达标决策快照（带配置签名用于热改配置自动解锁）。"""

    day_key: str
    config_sig: str
    effective_target_score: int | None
    downgraded: bool
    target_reached: bool
    stop_loss_skipped: bool
    summary: str = ""


@dataclass(frozen=True)
class WeeklyCultivationPlan:
    """周培育阶梯降档（24000 → 20000 → 16000）与 16,000 分止损规划统一结果。"""

    should_proceed: bool
    configured_target_score: int | None
    effective_target_score: int | None
    current_score: int
    pending_starup_score: int
    ticket_balance: int
    expected_ticket_score: int
    projected_total_score: int
    remaining_score_gap: int | None
    recommended_tickets: int | None
    downgraded: bool
    stop_loss_triggered: bool
    reason: WeeklyTieredPlanReason


def build_weekly_cultivation_config_sig(
    desired_config: Mapping[str, Any] | None,
    *,
    spec: WeeklyCultivationSpec,
) -> str:
    """计算影响指定周培育策略的配置签名，用于热更新配置后自动解除旧止损/降档锁。"""
    if not isinstance(desired_config, Mapping):
        return ""
    act_cfg = desired_config.get("activity")
    act_m = act_cfg if isinstance(act_cfg, Mapping) else {}
    wk_cfg = act_m.get("weekly")
    wk_m = wk_cfg if isinstance(wk_cfg, Mapping) else {}
    sub_cfg = wk_m.get(spec.sub_key)
    sub_m = sub_cfg if isinstance(sub_cfg, Mapping) else {}

    tr = sub_m.get("timeRange")
    tr_str = (
        f"{tr.get('start', '00:00')}-{tr.get('end', '24:00')}"
        if isinstance(tr, Mapping)
        else "00:00-24:00"
    )
    parts: list[str] = [
        f"wk={int(bool(wk_m.get('enabled', False)))}",
        f"{spec.config_sig_sub_flag}={int(bool(sub_m.get('enabled', False)))}",
        f"tr={tr_str}",
        f"sc={str(sub_m.get('stopCondition') or 'time').strip().lower()}",
        f"st={str(sub_m.get('scoreTarget') or 'unlimited').strip().lower()}",
        f"cs={sub_m.get('customScore')}",
    ]
    parts.extend(str(item) for item in spec.extra_sig_parts(desired_config))
    return "|".join(parts)


def read_weekly_cultivation_daily_state(
    spec: WeeklyCultivationSpec,
    *,
    day_key: str,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
    module_id: str | None = None,
) -> WeeklyCultivationDailyState | None:
    """读取当日周培育降档/止损/达标决策；跨日或配置签名变化时返回 None（热更新自动解锁）。"""
    resolved_module_id = module_id or spec.module_id
    raw = read_module_daily_state(
        resolved_module_id,
        day_key=day_key,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
    )
    if not raw:
        return None
    prefix = spec.state_prefix
    stored_day = str(raw.get(f"{prefix}DayKey") or "").strip()
    if stored_day != day_key:
        return None
    cfg = desired_config
    if cfg is None and view is not None:
        cfg = getattr(view, "desired_config", None)
    if cfg is None and ctx is not None:
        cfg = getattr(ctx, "desired_config", None)
    cur_sig = build_weekly_cultivation_config_sig(cfg, spec=spec)
    stored_sig = str(raw.get(f"{prefix}ConfigSig") or "").strip()
    if cur_sig and stored_sig and stored_sig != cur_sig:
        return None
    raw_target = raw.get(f"{prefix}EffectiveTarget")
    eff_target = (
        int(raw_target)
        if isinstance(raw_target, (int, float))
        and not isinstance(raw_target, bool)
        and int(raw_target) > 0
        else None
    )
    return WeeklyCultivationDailyState(
        day_key=stored_day,
        config_sig=stored_sig,
        effective_target_score=eff_target,
        downgraded=bool(raw.get(f"{prefix}Downgraded", False)),
        target_reached=bool(raw.get(f"{prefix}TargetReached", False)),
        stop_loss_skipped=bool(raw.get(f"{prefix}StopLossSkipped", False)),
        summary=str(raw.get(f"{prefix}Summary") or ""),
    )


async def persist_weekly_cultivation_daily_state(
    ctx: Any,
    spec: WeeklyCultivationSpec,
    *,
    day_key: str,
    now_ms: int,
    effective_target_score: int | None,
    downgraded: bool,
    target_reached: bool,
    stop_loss_skipped: bool,
    summary: str,
    module_id: str | None = None,
) -> None:
    """将当日周培育降档/止损/达标决策持久化至 SQLite 日台账。"""
    resolved_module_id = module_id or spec.module_id
    prefix = spec.state_prefix
    sig = build_weekly_cultivation_config_sig(
        getattr(ctx, "desired_config", None), spec=spec
    )
    patch: dict[str, Any] = {
        f"{prefix}DayKey": day_key,
        f"{prefix}ConfigSig": sig,
        f"{prefix}EffectiveTarget": effective_target_score,
        f"{prefix}Downgraded": bool(downgraded),
        f"{prefix}TargetReached": bool(target_reached),
        f"{prefix}StopLossSkipped": bool(stop_loss_skipped),
        f"{prefix}Summary": summary,
        "updatedAt": int(now_ms),
    }
    await persist_module_daily_state(
        ctx,
        resolved_module_id,
        patch,
        day_key=day_key,
        now_ms=now_ms,
    )


def plan_weekly_cultivation_target(
    *,
    gating_active: bool = True,
    stop_condition: str,
    score_target_raw: str | None = None,
    configured_target_score: int | None,
    current_score: int,
    pending_starup_score: int,
    ticket_balance: int | None,
    score_per_ticket: int,
    tier_ladder: tuple[int, ...] = WEEKLY_DEFAULT_TIER_LADDER,
    stop_loss_floor: int = WEEKLY_DEFAULT_STOP_LOSS_FLOOR,
) -> WeeklyCultivationPlan:
    """统一周培育预估总分计算、阶梯降档与 16,000 分止损裁决（不耦合具体玩法展示文案）。"""
    cur = max(0, int(current_score))
    pending = max(0, int(pending_starup_score))
    tickets = max(0, int(ticket_balance)) if ticket_balance is not None else 0
    unit_score = max(0, int(score_per_ticket))
    expected_ticket_score = tickets * unit_score
    projected_total = cur + pending + expected_ticket_score

    tiered = plan_weekly_tiered_target(
        gating_active=gating_active,
        stop_condition=stop_condition,
        score_target_raw=score_target_raw,
        configured_target_score=configured_target_score,
        current_score=cur,
        projected_total_score=projected_total,
        tier_ladder=tier_ladder,
        stop_loss_floor=stop_loss_floor,
    )

    if tiered.reason in ("time_window", "unlimited_target"):
        recommended_tickets: int | None = None
    elif tiered.reason in ("already_reached", "below_stop_loss_floor"):
        recommended_tickets = 0
    else:
        gap = tiered.remaining_score_gap or 0
        recommended_tickets = (
            (gap + unit_score - 1) // unit_score if unit_score > 0 else 0
        )

    return WeeklyCultivationPlan(
        should_proceed=tiered.should_proceed,
        configured_target_score=tiered.configured_target_score,
        effective_target_score=tiered.effective_target_score,
        current_score=cur,
        pending_starup_score=pending,
        ticket_balance=tickets,
        expected_ticket_score=expected_ticket_score,
        projected_total_score=projected_total,
        remaining_score_gap=tiered.remaining_score_gap,
        recommended_tickets=recommended_tickets,
        downgraded=tiered.downgraded,
        stop_loss_triggered=tiered.stop_loss_triggered,
        reason=tiered.reason,
    )


def evaluate_weekly_cultivation_settled_eligibility(
    view: EligibilityView,
    decision: WeeklyGatingDecision,
    spec: WeeklyCultivationSpec,
    *,
    recheck_cooldown_s: int,
    module_id: str | None = None,
) -> TaskEligibility | None:
    """若周培育当日已达标或已触发 16,000 分止损，返回对齐下周活动窗口起点的等待状态；否则返回 None。"""
    if not decision.gating_active or decision.suppressed:
        return None
    daily_state = read_weekly_cultivation_daily_state(
        spec,
        day_key=decision.day_key,
        view=view,
        module_id=module_id,
    )
    if daily_state is None or not (
        daily_state.target_reached or daily_state.stop_loss_skipped
    ):
        return None
    wake_ms = (
        int(decision.next_window_start_ms)
        if decision.next_window_start_ms is not None
        else int(view.now_ms) + int(recheck_cooldown_s) * 1000
    )
    reason = (
        spec.stop_loss_eligibility_reason
        if daily_state.stop_loss_skipped
        else spec.downgraded_reached_eligibility_reason
    )
    return TaskEligibility.waiting_schedule(
        wake_ms,
        reason=reason,
        persistent=True,
    )


async def persist_weekly_cultivation_cooldown(
    ctx: Any,
    spec: WeeklyCultivationSpec,
    *,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
    module_id: str | None = None,
) -> None:
    """持久化周培育任务下次唤醒时间戳及周活动对齐标记。"""
    resolved_module_id = module_id or spec.module_id
    updates: dict[str, int] = {
        spec.cooldown_key: int(next_due_at_ms),
        spec.weekly_aligned_key: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    await persist_module_cooldowns(ctx, resolved_module_id, updates)


def resolve_weekly_cultivation_due_ms(
    ctx: Any,
    spec: WeeklyCultivationSpec,
    *,
    is_enabled: Callable[[Mapping[str, Any]], bool],
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    now_ms: int | None = None,
    module_id: str | None = None,
) -> int | None:
    """计算周培育任务的下一次最早唤醒时刻（多等待源取 `min(...)`，自动解锁失效的周对齐冷却）。"""
    resolved_module_id = module_id or spec.module_id
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(getattr(ctx, "desired_config", None), Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(getattr(ctx, "runtime_state", None), Mapping):
        rt_map = ctx.runtime_state

    candidates: list[int] = []
    weekly_suppressed = False

    if now_ms is not None and isinstance(cfg, Mapping):
        decision = evaluate_weekly_gating(
            spec.sub_key,
            now_ms=int(now_ms),
            desired_config=cfg,
            daily_ledger=daily_ledger,
            view=view,
            ctx=ctx,
        )
        if decision.gating_active and decision.suppressed:
            weekly_suppressed = True
            if decision.wake_at_ms is not None:
                candidates.append(int(decision.wake_at_ms))
        elif decision.gating_active:
            daily_state = read_weekly_cultivation_daily_state(
                spec,
                day_key=decision.day_key,
                desired_config=cfg,
                daily_ledger=daily_ledger,
                view=view,
                ctx=ctx,
                module_id=resolved_module_id,
            )
            if daily_state is not None and (
                daily_state.target_reached or daily_state.stop_loss_skipped
            ):
                weekly_suppressed = True
                if decision.next_window_start_ms is not None:
                    candidates.append(int(decision.next_window_start_ms))

    if not weekly_suppressed:
        if ctx is not None and hasattr(ctx, "get_module_output"):
            raw_out = ctx.get_module_output(spec.task_id)
            raw_due = getattr(raw_out, "next_due_at_ms", None)
            if (
                raw_due is not None
                and not isinstance(raw_due, bool)
                and int(raw_due) > 0
            ):
                candidates.append(int(raw_due))
        stored_due = read_module_cooldown_ms(rt_map, resolved_module_id, spec.cooldown_key)
        if stored_due is not None:
            aligned_due = read_module_cooldown_ms(
                rt_map, resolved_module_id, spec.weekly_aligned_key
            )
            if aligned_due is None or stored_due != aligned_due:
                candidates.append(stored_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


__all__ = [
    "WeeklyCultivationDailyState",
    "WeeklyCultivationPlan",
    "WeeklyCultivationSpec",
    "build_weekly_cultivation_config_sig",
    "evaluate_weekly_cultivation_settled_eligibility",
    "persist_weekly_cultivation_cooldown",
    "persist_weekly_cultivation_daily_state",
    "plan_weekly_cultivation_target",
    "read_weekly_cultivation_daily_state",
    "resolve_weekly_cultivation_due_ms",
]
