"""周三藏品培养纯领域策略、阶梯自动降档、16,000 分整包止损与冷却持久化（ADR-0037 / ADR-0040 / #369）。

职责边界：
- 组合复用 `backend.engine.shared.weekly_cultivation` 共享周培育日态管理、配置签名、阶梯规划与唤醒解析深模块；
- 严格遵守模块总开关（`antique.enabled`）与子开关（`antique.upgrade`、`antique.activate`），
  绝不越权强开用户关闭的模块，且绝不触碰 `antique.suit` 套装配置；
- 在周三 `stopCondition == "score"` 下，按「当前有效分 + 确定性可升星分 + 藏品券保守期望分」
  与 `24000 → 20000 → 16000` 阶梯自动降档；总预估不足 `16,000` 分时整包止损憋到下周三、一分不动
  （`scoreTarget == "unlimited"` 与 `stopCondition == "time"` 除外）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import EligibilityView, TaskEligibility
from backend.engine.shared.module_state import read_module_cooldown_ms
from backend.engine.shared.weekly_cultivation import (
    WeeklyCultivationDailyState,
    WeeklyCultivationSpec,
    build_weekly_cultivation_config_sig,
    evaluate_weekly_cultivation_settled_eligibility,
    persist_weekly_cultivation_cooldown,
    persist_weekly_cultivation_daily_state,
    plan_weekly_cultivation_target,
    read_weekly_cultivation_daily_state,
    resolve_weekly_cultivation_due_ms,
)
from backend.engine.shared.weekly_policy import (
    WEEKLY_DEFAULT_STOP_LOSS_FLOOR,
    WEEKLY_DEFAULT_TIER_LADDER,
    WeeklyGatingDecision,
)

ANTIQUE_CORE_MODULE_ID: str = "antique.core"
ANTIQUE_CULTIVATION_TASK_ID: str = "antique.core:cultivate"
ANTIQUE_CULTIVATION_COOLDOWN_KEY: str = "cultivate_next_due_at"
ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY: str = "cultivate_weekly_aligned_due_at"
ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S: int = 1800  # 30 分钟常规复检

# ADR-0037 阶梯降档与 16,000 分整包止损底线（统一复用 weekly_policy 常量）
ANTIQUE_WEEKLY_TIER_LADDER: tuple[int, ...] = WEEKLY_DEFAULT_TIER_LADDER
ANTIQUE_WEEKLY_STOP_LOSS_FLOOR: int = WEEKLY_DEFAULT_STOP_LOSS_FLOOR

# 每张藏品券保守期望升星分（每 10 连保守 250 分、每 50 连保守 1,250 分，绝不虚高误触发）
ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET: int = 25

AntiqueWeeklyDailyState = WeeklyCultivationDailyState


def _antique_extra_config_sig_parts(desired_config: Mapping[str, Any]) -> tuple[str, ...]:
    ant_cfg = desired_config.get("antique")
    ant_m = ant_cfg if isinstance(ant_cfg, Mapping) else {}
    rec_cfg = ant_m.get("recruit")
    rec_m = rec_cfg if isinstance(rec_cfg, Mapping) else {}
    return (
        f"ae={int(bool(ant_m.get('enabled', False)))}",
        f"up={int(bool(ant_m.get('upgrade', False)))}",
        f"ac={int(bool(ant_m.get('activate', False)))}",
        f"re={int(bool(rec_m.get('enabled', False)))}",
        f"rp={int(bool(rec_m.get('paid', False)))}",
    )


ANTIQUE_WEEKLY_CULTIVATION_SPEC = WeeklyCultivationSpec(
    sub_key="antique",
    module_id=ANTIQUE_CORE_MODULE_ID,
    task_id=ANTIQUE_CULTIVATION_TASK_ID,
    state_prefix="wednesday",
    config_sig_sub_flag="wka",
    cooldown_key=ANTIQUE_CULTIVATION_COOLDOWN_KEY,
    weekly_aligned_key=ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY,
    score_per_ticket=ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET,
    stop_loss_eligibility_reason="weekly_antique_stop_loss_below_16000",
    downgraded_reached_eligibility_reason="weekly_antique_downgraded_target_reached",
    extra_sig_parts=_antique_extra_config_sig_parts,
    tier_ladder=ANTIQUE_WEEKLY_TIER_LADDER,
    stop_loss_floor=ANTIQUE_WEEKLY_STOP_LOSS_FLOOR,
)


@dataclass(frozen=True)
class AntiqueWeeklyPlan:
    """周三藏品培养启动前阶梯降档与整包止损决策结果。"""

    should_proceed: bool
    configured_target_score: int | None
    effective_target_score: int | None
    current_score: int
    deterministic_starup_score: int
    ticket_balance: int
    expected_ticket_score: int
    projected_total_score: int
    downgraded: bool
    stop_loss_triggered: bool
    reason: str
    summary: str


def compute_antique_weekly_config_sig(desired_config: Mapping[str, Any] | None) -> str:
    """计算影响周三藏品培养策略的配置签名，用于热更新配置后立即解除旧止损/对齐锁。"""
    return build_weekly_cultivation_config_sig(
        desired_config, spec=ANTIQUE_WEEKLY_CULTIVATION_SPEC
    )


def read_antique_weekly_daily_state(
    *,
    day_key: str,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> AntiqueWeeklyDailyState | None:
    """读取当日周三藏品培养止损/达标决策；跨日或配置签名变化时返回 None（自动热更新解锁）。"""
    return read_weekly_cultivation_daily_state(
        ANTIQUE_WEEKLY_CULTIVATION_SPEC,
        day_key=day_key,
        desired_config=desired_config,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
        module_id=module_id,
    )


async def persist_antique_weekly_daily_state(
    ctx: TaskExecutionContext,
    *,
    day_key: str,
    now_ms: int,
    effective_target_score: int | None,
    downgraded: bool,
    target_reached: bool,
    stop_loss_skipped: bool,
    summary: str,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> None:
    """将当日周三藏品培养止损/降档/达标决策持久化至 SQLite 日台账。"""
    await persist_weekly_cultivation_daily_state(
        ctx,
        ANTIQUE_WEEKLY_CULTIVATION_SPEC,
        day_key=day_key,
        now_ms=now_ms,
        effective_target_score=effective_target_score,
        downgraded=downgraded,
        target_reached=target_reached,
        stop_loss_skipped=stop_loss_skipped,
        summary=summary,
        module_id=module_id,
    )


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def is_antique_upgrade_enabled(cfg_or_view: Any) -> bool:
    """校验「藏品 › 自动升星」开关（须同时开启 `antique.enabled` 与 `antique.upgrade`）。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    return (
        isinstance(antique_cfg, Mapping)
        and bool(antique_cfg.get("enabled", False))
        and bool(antique_cfg.get("upgrade", False))
    )


def is_antique_activate_enabled(cfg_or_view: Any) -> bool:
    """校验「藏品 › 自动激活」开关（须同时开启 `antique.enabled` 与 `antique.activate`）。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    return (
        isinstance(antique_cfg, Mapping)
        and bool(antique_cfg.get("enabled", False))
        and bool(antique_cfg.get("activate", False))
    )


def is_antique_cultivation_enabled(cfg_or_view: Any) -> bool:
    """校验藏品培养任一允许子项（升星或激活）已启用且藏品总开关已开启（绝不计入套装开关）。"""
    return is_antique_upgrade_enabled(cfg_or_view) or is_antique_activate_enabled(
        cfg_or_view
    )


def plan_antique_weekly_cultivation(
    decision: WeeklyGatingDecision,
    *,
    deterministic_starup_score: int,
    ticket_balance: int,
    paid_recruit_enabled: bool,
    conservative_score_per_ticket: int = ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET,
    stop_loss_floor: int = ANTIQUE_WEEKLY_STOP_LOSS_FLOOR,
) -> AntiqueWeeklyPlan:
    """按 ADR-0037 计算周三藏品培养的有效目标档位与 16,000 分整包止损裁决（委托共享周培育规划深模块）。"""
    safe_tickets = max(0, int(ticket_balance)) if paid_recruit_enabled else 0
    shared = plan_weekly_cultivation_target(
        gating_active=decision.gating_active,
        stop_condition=decision.stop_condition,
        configured_target_score=decision.target_score,
        current_score=decision.effective_score,
        pending_starup_score=deterministic_starup_score,
        ticket_balance=safe_tickets,
        score_per_ticket=conservative_score_per_ticket,
        tier_ladder=ANTIQUE_WEEKLY_TIER_LADDER,
        stop_loss_floor=stop_loss_floor,
    )

    if shared.reason in ("time_window", "unlimited_target"):
        return AntiqueWeeklyPlan(
            should_proceed=True,
            configured_target_score=decision.target_score,
            effective_target_score=None,
            current_score=shared.current_score,
            deterministic_starup_score=shared.pending_starup_score,
            ticket_balance=shared.ticket_balance,
            expected_ticket_score=shared.expected_ticket_score,
            projected_total_score=shared.projected_total_score,
            downgraded=False,
            stop_loss_triggered=False,
            reason="unlimited_or_time_mode",
            summary=(
                f"无积分上限约束，直接执行专属碎片培养"
                f"（当前 {shared.current_score}，确定性可升星 {shared.pending_starup_score}）"
            ),
        )
    if shared.reason == "already_reached":
        return AntiqueWeeklyPlan(
            should_proceed=False,
            configured_target_score=shared.configured_target_score,
            effective_target_score=shared.effective_target_score,
            current_score=shared.current_score,
            deterministic_starup_score=shared.pending_starup_score,
            ticket_balance=shared.ticket_balance,
            expected_ticket_score=shared.expected_ticket_score,
            projected_total_score=shared.projected_total_score,
            downgraded=shared.downgraded,
            stop_loss_triggered=False,
            reason="weekly_antique_score_reached",
            summary=(
                f"当日有效积分 {shared.current_score}/{shared.effective_target_score} 已达目标，停止操作"
            ),
        )
    if shared.stop_loss_triggered:
        floor = max(0, int(stop_loss_floor))
        return AntiqueWeeklyPlan(
            should_proceed=False,
            configured_target_score=shared.configured_target_score,
            effective_target_score=None,
            current_score=shared.current_score,
            deterministic_starup_score=shared.pending_starup_score,
            ticket_balance=shared.ticket_balance,
            expected_ticket_score=shared.expected_ticket_score,
            projected_total_score=shared.projected_total_score,
            downgraded=False,
            stop_loss_triggered=True,
            reason="weekly_antique_stop_loss_below_16000",
            summary=(
                f"总预估 {shared.projected_total_score} 分（已有 {shared.current_score} + "
                f"可升星 {shared.pending_starup_score} + "
                f"藏品券保守期望 {shared.expected_ticket_score}）不足 {floor} 分底线，"
                "整包憋到下周三（一分不动）"
            ),
        )
    if shared.downgraded:
        return AntiqueWeeklyPlan(
            should_proceed=True,
            configured_target_score=shared.configured_target_score,
            effective_target_score=shared.effective_target_score,
            current_score=shared.current_score,
            deterministic_starup_score=shared.pending_starup_score,
            ticket_balance=shared.ticket_balance,
            expected_ticket_score=shared.expected_ticket_score,
            projected_total_score=shared.projected_total_score,
            downgraded=True,
            stop_loss_triggered=False,
            reason=f"downgraded_to_{shared.effective_target_score}",
            summary=(
                f"总预估 {shared.projected_total_score} 分不足原目标 {shared.configured_target_score}，"
                f"自动降档至 {shared.effective_target_score} 分执行小步迭代闭环"
            ),
        )
    return AntiqueWeeklyPlan(
        should_proceed=True,
        configured_target_score=shared.configured_target_score,
        effective_target_score=shared.effective_target_score,
        current_score=shared.current_score,
        deterministic_starup_score=shared.pending_starup_score,
        ticket_balance=shared.ticket_balance,
        expected_ticket_score=shared.expected_ticket_score,
        projected_total_score=shared.projected_total_score,
        downgraded=False,
        stop_loss_triggered=False,
        reason="target_reachable",
        summary=(
            f"总预估 {shared.projected_total_score} 分满足目标 {shared.effective_target_score} 分，"
            "启动周三小步迭代省券闭环"
        ),
    )


def evaluate_antique_weekly_settled_eligibility(
    view: EligibilityView,
    decision: WeeklyGatingDecision,
    *,
    recheck_cooldown_s: int = ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> TaskEligibility | None:
    """若周三藏品培养当日已达标或已触发 16,000 分止损，返回对齐下周三的等待状态；否则返回 None。"""
    return evaluate_weekly_cultivation_settled_eligibility(
        view,
        decision,
        ANTIQUE_WEEKLY_CULTIVATION_SPEC,
        recheck_cooldown_s=recheck_cooldown_s,
        module_id=module_id,
    )


def read_antique_cultivation_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> int | None:
    """读取藏品培养任务持久化冷却到期时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, module_id, ANTIQUE_CULTIVATION_COOLDOWN_KEY
    )


def read_antique_cultivation_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> int | None:
    """读取藏品培养任务由周活动门控或整包止损对齐写入的冷却标记时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, module_id, ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY
    )


async def persist_antique_cultivation_cooldown(
    ctx: TaskExecutionContext,
    *,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
) -> None:
    """持久化藏品培养任务下次唤醒时间戳及周活动对齐标记。"""
    await persist_weekly_cultivation_cooldown(
        ctx,
        ANTIQUE_WEEKLY_CULTIVATION_SPEC,
        next_due_at_ms=next_due_at_ms,
        weekly_aligned_due_at_ms=weekly_aligned_due_at_ms,
        module_id=module_id,
    )


def resolve_antique_cultivation_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    now_ms: int | None = None,
) -> int | None:
    """计算藏品培养任务（`antique.core:cultivate`）的下一次最早唤醒时刻（多等待源取 `min(...)`）。"""
    return resolve_weekly_cultivation_due_ms(
        ctx,
        ANTIQUE_WEEKLY_CULTIVATION_SPEC,
        is_enabled=is_antique_cultivation_enabled,
        runtime_state=runtime_state,
        desired_config=desired_config,
        daily_ledger=daily_ledger,
        view=view,
        now_ms=now_ms,
    )


__all__ = [
    "ANTIQUE_CORE_MODULE_ID",
    "ANTIQUE_CULTIVATION_COOLDOWN_KEY",
    "ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S",
    "ANTIQUE_CULTIVATION_TASK_ID",
    "ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY",
    "ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET",
    "ANTIQUE_WEEKLY_CULTIVATION_SPEC",
    "ANTIQUE_WEEKLY_STOP_LOSS_FLOOR",
    "ANTIQUE_WEEKLY_TIER_LADDER",
    "AntiqueWeeklyDailyState",
    "AntiqueWeeklyPlan",
    "compute_antique_weekly_config_sig",
    "evaluate_antique_weekly_settled_eligibility",
    "is_antique_activate_enabled",
    "is_antique_cultivation_enabled",
    "is_antique_upgrade_enabled",
    "persist_antique_cultivation_cooldown",
    "persist_antique_weekly_daily_state",
    "plan_antique_weekly_cultivation",
    "read_antique_cultivation_next_due_ms",
    "read_antique_cultivation_weekly_aligned_due_ms",
    "read_antique_weekly_daily_state",
    "resolve_antique_cultivation_due_ms",
]
