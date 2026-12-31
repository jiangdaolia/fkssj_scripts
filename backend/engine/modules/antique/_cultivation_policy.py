"""周三藏品培养纯领域策略、阶梯自动降档、16,000 分整包止损与冷却持久化（ADR-0037 / Issue #322）。

职责边界：
- 严格遵守模块总开关（`antique.enabled`）与子开关（`antique.upgrade`、`antique.activate`），
  绝不越权强开用户关闭的模块，且绝不触碰 `antique.suit` 套装配置；
- 在周三 `stopCondition == "score"` 下，按「当前有效分 + 确定性可升星分 + 藏品券保守期望分」
  与 `24000 → 20000 → 16000` 阶梯自动降档；总预估不足 `16,000` 分时整包止损憋到下周三、一分不动
  （`scoreTarget == "unlimited"` 与 `stopCondition == "time"` 除外）；
- 提供持久化冷却与周活动对齐标记读写，并在多等待源场景下遵循 `min(...)` 唤醒规则。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.activity.weekly_policy import (
    WeeklyGatingDecision,
    evaluate_weekly_gating,
    read_module_cooldown_ms,
)

ANTIQUE_CORE_MODULE_ID: str = "antique.core"
ANTIQUE_CULTIVATION_TASK_ID: str = "antique.core:cultivate"
ANTIQUE_CULTIVATION_COOLDOWN_KEY: str = "cultivate_next_due_at"
ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY: str = "cultivate_weekly_aligned_due_at"
ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S: int = 1800  # 30 分钟常规复检

# ADR-0037 阶梯降档与 16,000 分整包止损底线
ANTIQUE_WEEKLY_TIER_LADDER: tuple[int, ...] = (24_000, 20_000, 16_000)
ANTIQUE_WEEKLY_STOP_LOSS_FLOOR: int = 16_000

# 每张藏品券保守期望升星分（每 10 连保守 250 分、每 50 连保守 1,250 分，绝不虚高误触发）
ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET: int = 25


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
    """按 ADR-0037 计算周三藏品培养的有效目标档位与 16,000 分整包止损裁决。

    规则：
    - 非周活动门控激活、`stopCondition == "time"` 或 `scoreTarget == "unlimited"` 时，
      豁免 16,000 止损底线，按常规升星（及必要时补抽）执行；
    - `stopCondition == "score"` 且存在有限 `target_score` 时：
      - 若当日有效积分已达标或目标为 0，直接停手；
      - 预估总可达分 = `effective_score + deterministic_starup_score + (ticket_balance * per_ticket if paid_recruit_enabled else 0)`；
      - 若预估总分 < `stop_loss_floor`（16,000 分），触发整包止损，连同已有专属碎片升星一并憋到下周三、一分不动；
      - 若预估总分 >= 目标分，按目标分执行；否则沿 `24000 → 20000 → 16000` 阶梯降档至最高可达成档位。
    """
    cur_score = max(0, int(decision.effective_score))
    det_score = max(0, int(deterministic_starup_score))
    safe_tickets = max(0, int(ticket_balance)) if paid_recruit_enabled else 0
    per_ticket = max(0, int(conservative_score_per_ticket))
    expected_ticket_score = safe_tickets * per_ticket
    projected_total = cur_score + det_score + expected_ticket_score

    if (
        not decision.gating_active
        or decision.stop_condition != "score"
        or decision.target_score is None
    ):
        return AntiqueWeeklyPlan(
            should_proceed=True,
            configured_target_score=decision.target_score,
            effective_target_score=None,
            current_score=cur_score,
            deterministic_starup_score=det_score,
            ticket_balance=safe_tickets,
            expected_ticket_score=expected_ticket_score,
            projected_total_score=projected_total,
            downgraded=False,
            stop_loss_triggered=False,
            reason="unlimited_or_time_mode",
            summary=(
                f"无积分上限约束，直接执行专属碎片培养"
                f"（当前 {cur_score}，确定性可升星 {det_score}）"
            ),
        )

    configured_target = int(decision.target_score)
    if configured_target <= 0 or cur_score >= configured_target:
        return AntiqueWeeklyPlan(
            should_proceed=False,
            configured_target_score=configured_target,
            effective_target_score=configured_target,
            current_score=cur_score,
            deterministic_starup_score=det_score,
            ticket_balance=safe_tickets,
            expected_ticket_score=expected_ticket_score,
            projected_total_score=projected_total,
            downgraded=False,
            stop_loss_triggered=False,
            reason="weekly_antique_score_reached",
            summary=f"当日有效积分 {cur_score}/{configured_target} 已达目标，停止操作",
        )

    floor = max(0, int(stop_loss_floor))
    if projected_total < floor:
        return AntiqueWeeklyPlan(
            should_proceed=False,
            configured_target_score=configured_target,
            effective_target_score=None,
            current_score=cur_score,
            deterministic_starup_score=det_score,
            ticket_balance=safe_tickets,
            expected_ticket_score=expected_ticket_score,
            projected_total_score=projected_total,
            downgraded=False,
            stop_loss_triggered=True,
            reason="weekly_antique_stop_loss_below_16000",
            summary=(
                f"总预估 {projected_total} 分（已有 {cur_score} + 可升星 {det_score} + "
                f"藏品券保守期望 {expected_ticket_score}）不足 {floor} 分底线，"
                f"整包憋到下周三（一分不动）"
            ),
        )

    if projected_total >= configured_target:
        return AntiqueWeeklyPlan(
            should_proceed=True,
            configured_target_score=configured_target,
            effective_target_score=configured_target,
            current_score=cur_score,
            deterministic_starup_score=det_score,
            ticket_balance=safe_tickets,
            expected_ticket_score=expected_ticket_score,
            projected_total_score=projected_total,
            downgraded=False,
            stop_loss_triggered=False,
            reason="target_reachable",
            summary=(
                f"总预估 {projected_total} 分满足目标 {configured_target} 分，"
                f"启动周三小步迭代省券闭环"
            ),
        )

    # 沿 24000 -> 20000 -> 16000 阶梯自动降档至最高可达成档位
    for tier in ANTIQUE_WEEKLY_TIER_LADDER:
        if tier < configured_target and tier >= floor and projected_total >= tier:
            return AntiqueWeeklyPlan(
                should_proceed=True,
                configured_target_score=configured_target,
                effective_target_score=tier,
                current_score=cur_score,
                deterministic_starup_score=det_score,
                ticket_balance=safe_tickets,
                expected_ticket_score=expected_ticket_score,
                projected_total_score=projected_total,
                downgraded=True,
                stop_loss_triggered=False,
                reason=f"downgraded_to_{tier}",
                summary=(
                    f"总预估 {projected_total} 分不足原目标 {configured_target}，"
                    f"自动降档至 {tier} 分执行小步迭代闭环"
                ),
            )

    return AntiqueWeeklyPlan(
        should_proceed=False,
        configured_target_score=configured_target,
        effective_target_score=None,
        current_score=cur_score,
        deterministic_starup_score=det_score,
        ticket_balance=safe_tickets,
        expected_ticket_score=expected_ticket_score,
        projected_total_score=projected_total,
        downgraded=False,
        stop_loss_triggered=True,
        reason="weekly_antique_stop_loss_below_16000",
        summary=f"总预估 {projected_total} 分无法达成任何目标档位，整包憋到下周三",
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
    updates: dict[str, int] = {
        ANTIQUE_CULTIVATION_COOLDOWN_KEY: int(next_due_at_ms),
        ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    for key, val in updates.items():
        cooldowns[f"{module_id}:{key}"] = val
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns

    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = (
        dict(mod_cds.get(module_id) or {})
        if isinstance(mod_cds.get(module_id), Mapping)
        else {}
    )
    cur_mod_cd.update(updates)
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
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, updates)


def resolve_antique_cultivation_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """计算藏品培养任务（`antique.core:cultivate`）的下一次最早唤醒时刻（多等待源取 `min(...)`）。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_antique_cultivation_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    candidates: list[int] = []
    weekly_suppressed = False
    weekly_active = False

    if now_ms is not None and isinstance(cfg, Mapping):
        decision = evaluate_weekly_gating(
            "antique",
            now_ms=int(now_ms),
            desired_config=cfg,
            ctx=ctx,
        )
        weekly_active = decision.gating_active
        if decision.gating_active and decision.suppressed:
            weekly_suppressed = True
            if decision.wake_at_ms is not None:
                candidates.append(int(decision.wake_at_ms))

    if not weekly_suppressed:
        if ctx is not None:
            raw_out = ctx.get_module_output(ANTIQUE_CULTIVATION_TASK_ID)
            raw_due = getattr(raw_out, "next_due_at_ms", None)
            if (
                raw_due is not None
                and not isinstance(raw_due, bool)
                and int(raw_due) > 0
            ):
                candidates.append(int(raw_due))
        stored_due = read_antique_cultivation_next_due_ms(rt_map)
        if stored_due is not None:
            aligned_due = read_antique_cultivation_weekly_aligned_due_ms(rt_map)
            # 若此前因周活动对齐（如非周三或整包止损）写入，但当前已关闭周活动，则忽略旧对齐冷却
            if aligned_due is not None and stored_due == aligned_due and not weekly_active:
                pass
            else:
                candidates.append(stored_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


__all__ = [
    "ANTIQUE_CORE_MODULE_ID",
    "ANTIQUE_CULTIVATION_COOLDOWN_KEY",
    "ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S",
    "ANTIQUE_CULTIVATION_TASK_ID",
    "ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY",
    "ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET",
    "ANTIQUE_WEEKLY_STOP_LOSS_FLOOR",
    "ANTIQUE_WEEKLY_TIER_LADDER",
    "AntiqueWeeklyPlan",
    "is_antique_activate_enabled",
    "is_antique_cultivation_enabled",
    "is_antique_upgrade_enabled",
    "persist_antique_cultivation_cooldown",
    "plan_antique_weekly_cultivation",
    "read_antique_cultivation_next_due_ms",
    "read_antique_cultivation_weekly_aligned_due_ms",
    "resolve_antique_cultivation_due_ms",
]
