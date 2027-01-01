"""英雄/藏品付费批量招募卡片融合转发与招募唤醒时刻解析（共享底座已迁至 `backend.engine.shared.recruit`）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.shared.recruit import (
    ANTIQUE_BATCH_RECRUIT_MODULE_ID,
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    ANTIQUE_FREE_RECRUIT_MODULE_ID,
    ANTIQUE_FREE_RECRUIT_TASK_ID,
    BATCH_RECRUIT_COOLDOWN_KEY,
    BATCH_RECRUIT_RECHECK_COOLDOWN_S,
    BATCH_RECRUIT_WEEKLY_ALIGNED_KEY,
    HERO_BATCH_RECRUIT_MODULE_ID,
    HERO_BATCH_RECRUIT_TASK_ID,
    HERO_FREE_RECRUIT_MODULE_ID,
    HERO_FREE_RECRUIT_TASK_ID,
    BatchRecruitOutcomeSnapshot,
    is_antique_free_recruit_enabled,
    is_antique_paid_recruit_enabled,
    is_hero_free_recruit_enabled,
    is_hero_paid_recruit_enabled,
    is_hero_recruit_task_enabled,
    merge_batch_recruit_into_card,
    persist_batch_recruit_cooldown,
    read_batch_recruit_next_due_ms,
    read_batch_recruit_weekly_aligned_due_ms,
    read_free_recruit_next_due_ms,
)
from backend.engine.shared.weekly_policy import evaluate_weekly_gating


def _extract_positive_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def resolve_free_and_paid_recruit_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
    allowed_module_ids: Sequence[str] | None = None,
) -> int | None:
    """读取英雄/藏品纯免费与付费批量招募下一次最早计划唤醒时间戳（仅计入已启用且被白名单放行的模块）。"""
    from backend.engine.modules.hero.sunday_cultivation import (
        read_sunday_hero_daily_state,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    allowed_set = (
        {str(m).strip() for m in allowed_module_ids if str(m).strip()}
        if allowed_module_ids is not None
        else None
    )

    module_specs = (
        (
            HERO_FREE_RECRUIT_MODULE_ID,
            HERO_FREE_RECRUIT_TASK_ID,
            is_hero_free_recruit_enabled,
            HERO_BATCH_RECRUIT_TASK_ID,
            is_hero_paid_recruit_enabled,
            "hero",
        ),
        (
            ANTIQUE_FREE_RECRUIT_MODULE_ID,
            ANTIQUE_FREE_RECRUIT_TASK_ID,
            is_antique_free_recruit_enabled,
            ANTIQUE_BATCH_RECRUIT_TASK_ID,
            is_antique_paid_recruit_enabled,
            "antique",
        ),
    )
    candidates: list[int] = []

    for (
        mod_id,
        task_id,
        is_enabled_fn,
        paid_task_id,
        is_paid_enabled_fn,
        weekly_sub_key,
    ) in module_specs:
        if allowed_set is not None and mod_id not in allowed_set:
            continue
        if not isinstance(cfg, Mapping) or is_enabled_fn(cfg):
            if ctx is not None:
                raw_out = ctx.get_module_output(task_id)
                due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
                if due_out is not None:
                    candidates.append(due_out)

            stored_due = read_free_recruit_next_due_ms(rt_map, mod_id)
            if stored_due is not None:
                candidates.append(stored_due)

        if isinstance(cfg, Mapping) and is_paid_enabled_fn(cfg):
            weekly_suppressed = False
            if now_ms is not None:
                weekly_decision = evaluate_weekly_gating(
                    weekly_sub_key,
                    now_ms=int(now_ms),
                    desired_config=cfg,
                    ctx=ctx,
                )
                if weekly_decision.gating_active and weekly_decision.suppressed:
                    weekly_suppressed = True
                    if weekly_decision.wake_at_ms is not None:
                        candidates.append(int(weekly_decision.wake_at_ms))
                elif weekly_decision.gating_active and weekly_sub_key == "hero":
                    sunday_state = read_sunday_hero_daily_state(
                        day_key=weekly_decision.day_key,
                        desired_config=cfg,
                        ctx=ctx,
                    )
                    if sunday_state is not None and (
                        sunday_state.target_reached or sunday_state.stop_loss_skipped
                    ):
                        weekly_suppressed = True
                        if weekly_decision.next_window_start_ms is not None:
                            candidates.append(int(weekly_decision.next_window_start_ms))

            if not weekly_suppressed:
                if ctx is not None:
                    raw_paid_out = ctx.get_module_output(paid_task_id)
                    paid_due_out = _extract_positive_int(
                        getattr(raw_paid_out, "next_due_at_ms", None)
                    )
                    if paid_due_out is not None:
                        candidates.append(paid_due_out)
                stored_paid_due = read_batch_recruit_next_due_ms(rt_map, mod_id)
                if stored_paid_due is not None:
                    aligned_paid_due = read_batch_recruit_weekly_aligned_due_ms(
                        rt_map, mod_id
                    )
                    if aligned_paid_due is None or stored_paid_due != aligned_paid_due:
                        candidates.append(stored_paid_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BatchRecruitOutcomeSnapshot",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "is_antique_paid_recruit_enabled",
    "is_hero_paid_recruit_enabled",
    "is_hero_recruit_task_enabled",
    "merge_batch_recruit_into_card",
    "persist_batch_recruit_cooldown",
    "read_batch_recruit_next_due_ms",
    "read_batch_recruit_weekly_aligned_due_ms",
    "resolve_free_and_paid_recruit_due_ms",
]
