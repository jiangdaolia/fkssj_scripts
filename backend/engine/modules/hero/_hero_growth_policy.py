"""周日英雄培育共享任务编排桥接与英雄成长唤醒时刻解析（ADR-0036 / CODING_STANDARDS 规则 3）。

职责边界：
- 为 `HeroStarUpTask`（`hero.growth:star_up`）与 `HeroBatchRecruitTask`（`hero.recruit:paid`）提供单一共享的
  周日英雄培育窗口编排序列（日台账已结案判停 → `run_sunday_hero_cultivation` → 双写冷却与快照 → 产出 `TaskExecutionDraft`），
  彻底消除两处 150 行重复流程序列漂移；
- 承接下沉后的 `resolve_hero_growth_due_ms(...)` 英雄成长最短唤醒计算。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.modules.hero.sunday_cultivation import (
    HERO_GROWTH_LEDGER_MODULE_ID,
    SundayHeroCultivationResult,
    read_sunday_hero_daily_state,
    run_sunday_hero_cultivation,
)
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    read_module_cooldown_ms,
)
from backend.engine.shared.recruit import (
    BATCH_RECRUIT_RECHECK_COOLDOWN_S,
    HERO_BATCH_RECRUIT_MODULE_ID,
    persist_batch_recruit_cooldown,
)
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
)
from backend.vision.ports import CapturedFrame

HERO_GROWTH_MODULE_ID: str = HERO_GROWTH_LEDGER_MODULE_ID
HERO_STARUP_TASK_ID: str = "hero.growth:star_up"
HERO_STARUP_COOLDOWN_KEY: str = "star_up_next_due_at"
HERO_STARUP_WEEKLY_ALIGNED_KEY: str = "star_up_weekly_aligned_due_at"
HERO_STARUP_RECHECK_COOLDOWN_S: int = 1800


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def is_hero_starup_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 自动升星」开关 `hero.starUp`。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    return isinstance(hero_cfg, Mapping) and bool(hero_cfg.get("starUp", False))


def get_hero_whitelist(cfg_or_view: Any) -> tuple[str, ...]:
    """读取 `hero.heroes` 白名单（空元组表示默认对全部满足专属碎片条件的英雄放行）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return ()
    raw = hero_cfg.get("heroes")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def read_hero_starup_next_due_ms(runtime_state: Mapping[str, Any] | None) -> int | None:
    """读取英雄自动升星持久化冷却到期时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, HERO_GROWTH_MODULE_ID, HERO_STARUP_COOLDOWN_KEY
    )


def read_hero_starup_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
) -> int | None:
    """读取由周活动门控对齐写入的英雄自动升星冷却标记时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, HERO_GROWTH_MODULE_ID, HERO_STARUP_WEEKLY_ALIGNED_KEY
    )


async def persist_hero_starup_cooldown(
    ctx: TaskExecutionContext,
    *,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
) -> None:
    """将英雄自动升星下次唤醒时间戳持久化写入 `runtime_state` 与底层存储。"""
    updates: dict[str, int] = {
        HERO_STARUP_COOLDOWN_KEY: int(next_due_at_ms),
        HERO_STARUP_WEEKLY_ALIGNED_KEY: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    await persist_module_cooldowns(ctx, HERO_GROWTH_MODULE_ID, updates)


def evaluate_sunday_hero_settled_eligibility(
    view: EligibilityView,
    decision: WeeklyGatingDecision,
    *,
    recheck_cooldown_s: int = BATCH_RECRUIT_RECHECK_COOLDOWN_S,
) -> TaskEligibility | None:
    """若周日英雄培育当日已达标或已触发 16,000 止损，返回对齐下周日的等待状态；否则返回 None。"""
    if not decision.gating_active or decision.suppressed:
        return None
    sunday_state = read_sunday_hero_daily_state(
        day_key=decision.day_key, view=view
    )
    if sunday_state is None or not (
        sunday_state.target_reached or sunday_state.stop_loss_skipped
    ):
        return None
    wake_ms = (
        int(decision.next_window_start_ms)
        if decision.next_window_start_ms is not None
        else int(view.now_ms) + int(recheck_cooldown_s) * 1000
    )
    reason = (
        "weekly_hero_stop_loss_16000"
        if sunday_state.stop_loss_skipped
        else "weekly_hero_downgraded_target_reached"
    )
    return TaskEligibility.waiting_schedule(
        wake_ms,
        reason=reason,
        persistent=True,
    )


async def execute_sunday_hero_cultivation_for_task(
    ctx: TaskExecutionContext,
    *,
    task_id: str,
    module_id: str,
    card_name: str,
    decision: WeeklyGatingDecision,
    allow_star_up: bool,
    allow_paid_recruit: bool,
    claim_task_chest: bool,
    recheck_cooldown_s: int,
    initial_hero_list_frame: CapturedFrame | None = None,
    initial_recruit_frame: CapturedFrame | None = None,
    build_event_title: Callable[[SundayHeroCultivationResult, int], str],
    build_event_meta: Callable[[SundayHeroCultivationResult], dict[str, Any]],
    build_snapshot: Callable[[SundayHeroCultivationResult, bool, int | None], Any],
    persist_primary_cooldown: Callable[[int, int | None], Any],
    persist_secondary_cooldown: Callable[[int, int | None], Any] | None = None,
    record_snapshot_on_preempt_or_degraded: bool = False,
) -> TaskExecutionDraft:
    """共享周日英雄培育执行编排（由 `HeroStarUpTask` 与 `HeroBatchRecruitTask` 统一调用）。"""
    now_ms = ctx.now_ms()
    sunday_state = read_sunday_hero_daily_state(day_key=decision.day_key, ctx=ctx)
    if sunday_state is not None and (
        sunday_state.target_reached or sunday_state.stop_loss_skipped
    ):
        wake_ms = (
            int(decision.next_window_start_ms)
            if decision.next_window_start_ms is not None
            else now_ms + int(recheck_cooldown_s) * 1000
        )
        await persist_primary_cooldown(wake_ms, wake_ms)
        return TaskExecutionDraft.waiting_schedule(
            wake_ms,
            persistent=True,
            wait_summary=sunday_state.summary or decision.summary,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="weekly_hero_sunday_settled",
        )

    sun_res = await run_sunday_hero_cultivation(
        ctx,
        module_id=module_id,
        allow_star_up=allow_star_up,
        allow_paid_recruit=allow_paid_recruit,
        claim_task_chest=claim_task_chest,
        decision=decision,
        initial_hero_list_frame=initial_hero_list_frame,
        initial_recruit_frame=initial_recruit_frame,
    )
    total_stars = sun_res.pre_starups + sun_res.post_starups
    has_progress = (
        total_stars > 0 or sun_res.cards_consumed > 0 or sun_res.chest_claims > 0
    )
    event: TaskEventContribution | None = (
        TaskEventContribution(
            module=card_name,
            title=build_event_title(sun_res, total_stars),
            desc=sun_res.summary,
            status="success",
            meta=build_event_meta(sun_res),
        )
        if has_progress
        else None
    )

    if sun_res.preempted:
        if record_snapshot_on_preempt_or_degraded:
            ctx.set_module_output(task_id, build_snapshot(sun_res, True, None))
        return TaskExecutionDraft.preempted(
            claimed_made_progress=has_progress,
            action_evidences=sun_res.action_evidences,
            event=event,
        )

    if sun_res.degraded:
        if record_snapshot_on_preempt_or_degraded:
            ctx.set_module_output(task_id, build_snapshot(sun_res, False, None))
        return TaskExecutionDraft.degraded(
            sun_res.summary,
            claimed_made_progress=has_progress,
            action_evidences=sun_res.action_evidences,
            event=event,
        )

    finish_now = ctx.now_ms()
    if (sun_res.target_reached or sun_res.skipped_stop_loss) and (
        decision.next_window_start_ms is not None
    ):
        effective_due = int(decision.next_window_start_ms)
        aligned_due: int | None = effective_due
    else:
        raw_due = finish_now + int(recheck_cooldown_s) * 1000
        post_dec = evaluate_weekly_gating("hero", now_ms=finish_now, ctx=ctx)
        effective_due, aligned_due = align_due_with_weekly_window(raw_due, post_dec)

    await persist_primary_cooldown(effective_due, aligned_due)
    if persist_secondary_cooldown is not None:
        await persist_secondary_cooldown(effective_due, aligned_due)

    ctx.set_module_output(task_id, build_snapshot(sun_res, True, effective_due))
    if not has_progress:
        return TaskExecutionDraft.waiting_schedule(
            effective_due,
            persistent=True,
            wait_summary=sun_res.summary,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason=(
                "weekly_hero_stop_loss_16000"
                if sun_res.skipped_stop_loss
                else sun_res.summary
            ),
        )
    return TaskExecutionDraft.waiting_schedule(
        effective_due,
        persistent=True,
        wait_summary=sun_res.summary,
        claimed_made_progress=True,
        action_evidences=sun_res.action_evidences,
        event=event,
    )


def resolve_hero_growth_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    now_ms: int | None = None,
) -> int | None:
    """读取英雄自动升星（`hero.growth:star_up`）下一次计划唤醒时间戳；感知周活动日门控、降档止损与冷却并取 min(...)。"""
    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    if isinstance(cfg, Mapping) and not is_hero_starup_enabled(cfg):
        return None

    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    candidates: list[int] = []
    weekly_suppressed = False
    if now_ms is not None and isinstance(cfg, Mapping):
        decision = evaluate_weekly_gating(
            "hero",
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
            sunday_state = read_sunday_hero_daily_state(
                day_key=decision.day_key,
                desired_config=cfg,
                daily_ledger=daily_ledger,
                view=view,
                ctx=ctx,
            )
            if sunday_state is not None and (
                sunday_state.target_reached or sunday_state.stop_loss_skipped
            ):
                weekly_suppressed = True
                if decision.next_window_start_ms is not None:
                    candidates.append(int(decision.next_window_start_ms))

    if not weekly_suppressed:
        if ctx is not None:
            raw_out = ctx.get_module_output(HERO_STARUP_TASK_ID)
            raw_due = getattr(raw_out, "next_due_at_ms", None)
            if (
                raw_due is not None
                and not isinstance(raw_due, bool)
                and int(raw_due) > 0
            ):
                candidates.append(int(raw_due))
        stored_due = read_hero_starup_next_due_ms(rt_map)
        if stored_due is not None:
            aligned_due = read_hero_starup_weekly_aligned_due_ms(rt_map)
            if aligned_due is None or stored_due != aligned_due:
                candidates.append(stored_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


async def persist_hero_paid_recruit_cooldown_bridge(
    ctx: TaskExecutionContext,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None,
) -> None:
    """辅助双写 `hero.recruit` 批量招募冷却。"""
    await persist_batch_recruit_cooldown(
        ctx,
        module_id=HERO_BATCH_RECRUIT_MODULE_ID,
        next_due_at_ms=next_due_at_ms,
        weekly_aligned_due_at_ms=weekly_aligned_due_at_ms,
    )


__all__ = [
    "HERO_GROWTH_MODULE_ID",
    "HERO_STARUP_COOLDOWN_KEY",
    "HERO_STARUP_RECHECK_COOLDOWN_S",
    "HERO_STARUP_TASK_ID",
    "HERO_STARUP_WEEKLY_ALIGNED_KEY",
    "evaluate_sunday_hero_settled_eligibility",
    "execute_sunday_hero_cultivation_for_task",
    "get_hero_whitelist",
    "is_hero_starup_enabled",
    "persist_hero_paid_recruit_cooldown_bridge",
    "persist_hero_starup_cooldown",
    "read_hero_starup_next_due_ms",
    "read_hero_starup_weekly_aligned_due_ms",
    "resolve_hero_growth_due_ms",
]
