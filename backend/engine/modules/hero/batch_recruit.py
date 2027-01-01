"""英雄 · 招募卡右按钮批量招募与积分宝箱自治任务模块（Issue #320 / ADR-0039）。

承接 `backend.engine.shared.recruit.BaseBatchRecruitTask` 显式公开基类与共享批量招募执行底座，
消除与 `antique` 域之间的双向跨包耦合（`AntiqueBatchRecruitTask` 已归属 `antique/free_recruit.py`）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskRole,
    WakeupQueryView,
)
from backend.engine.modules.hero._hero_growth_policy import (
    evaluate_sunday_hero_settled_eligibility,
    execute_sunday_hero_cultivation_for_task,
)
from backend.engine.modules.hero.sunday_cultivation import read_sunday_hero_daily_state
from backend.engine.shared.recruit import (
    ANTIQUE_BATCH_RECRUIT_MODULE_ID,
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    BATCH_RECRUIT_COOLDOWN_KEY,
    BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP,
    BATCH_RECRUIT_RECHECK_COOLDOWN_S,
    BATCH_RECRUIT_WEEKLY_ALIGNED_KEY,
    HERO_BATCH_RECRUIT_MODULE_ID,
    HERO_BATCH_RECRUIT_TASK_ID,
    HERO_TAB_SAFE_PT,
    TASK_CHEST_MAX_CLAIMS_PER_RUN,
    BaseBatchRecruitTask,
    BatchRecruitOutcomeSnapshot,
    BatchRecruitRunResult,
    BatchStopReason,
    RecruitTarget,
    can_afford_quota as _can_afford_quota,
    claim_recruit_task_chest_if_ready,
    is_antique_paid_recruit_enabled,
    is_hero_paid_recruit_enabled,
    is_hero_recruit_task_enabled,
    merge_batch_recruit_into_card,
    persist_batch_recruit_cooldown,
    read_batch_recruit_next_due_ms,
    read_batch_recruit_weekly_aligned_due_ms,
    run_shared_batch_recruit,
)
from backend.engine.shared.vision_io import raise_if_interrupted
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    WeeklySubKey,
    evaluate_weekly_gating,
    weekly_watched_config_paths,
)
from backend.vision.ports import CapturedFrame


class HeroBatchRecruitTask(BaseBatchRecruitTask):
    """英雄 · 招募卡右按钮批量招募与积分宝箱任务（`hero.recruit:paid`）。"""

    recruit_target: RecruitTarget = "hero"
    weekly_sub_key: WeeklySubKey = "hero"
    target_label: str = "英雄批量招募"
    card_name: str = "英雄"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=HERO_BATCH_RECRUIT_TASK_ID,
        display_name="英雄招募卡批量招募",
        group_display_name="英雄免费招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=56,
        priority_group="hero.recruit:free",
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("hero", "recruit", "enabled"),
            ("hero", "recruit", "paid"),
            ("hero", "recruit", "task"),
            *weekly_watched_config_paths("hero"),
        ),
        implemented_config_paths=(
            "hero.recruit.enabled",
            "hero.recruit.paid",
            "hero.recruit.task",
        ),
    )

    def __init__(self, *, module_id: str = HERO_BATCH_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_hero_paid_recruit_enabled(cfg_or_view)

    def _should_claim_task_chest(self, ctx: TaskExecutionContext) -> bool:
        return is_hero_recruit_task_enabled(ctx)

    def _resolve_weekly_settled_wakeup(
        self,
        view: WakeupQueryView,
        decision: WeeklyGatingDecision,
    ) -> tuple[bool, int | None, str]:
        sunday_state = read_sunday_hero_daily_state(
            day_key=decision.day_key,
            desired_config=view.desired_config,
            daily_ledger=view.daily_ledger,
            view=view,
            ctx=view.ctx,
        )
        if sunday_state is not None and (
            sunday_state.target_reached or sunday_state.stop_loss_skipped
        ):
            reason = (
                "weekly_hero_stop_loss_16000"
                if sunday_state.stop_loss_skipped
                else "weekly_hero_downgraded_target_reached"
            )
            return True, decision.next_window_start_ms, reason
        return False, None, ""

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        base = super().evaluate_eligibility(view)
        if base.status.value != "runnable":
            return base
        decision = evaluate_weekly_gating("hero", now_ms=view.now_ms, view=view)
        settled = evaluate_sunday_hero_settled_eligibility(
            view,
            decision,
            recheck_cooldown_s=BATCH_RECRUIT_RECHECK_COOLDOWN_S,
        )
        return settled if settled is not None else base

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return await super().execute(ctx, entry=entry, session=session)

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
        if not decision.gating_active or decision.suppressed:
            return await super().execute(ctx, entry=entry, session=session)

        # 周日英雄活动窗口放行：调用共享周日英雄培育编排 helper（严守 hero.starUp 开关）
        from backend.engine.modules.hero.star_up import (
            is_hero_starup_enabled,
            persist_hero_starup_cooldown,
        )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_frame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else None
        )
        starup_on = is_hero_starup_enabled(ctx)

        async def _persist_primary(due_ms: int, aligned_ms: int | None) -> None:
            await persist_batch_recruit_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=due_ms,
                weekly_aligned_due_at_ms=aligned_ms,
            )

        async def _persist_secondary(due_ms: int, aligned_ms: int | None) -> None:
            await persist_hero_starup_cooldown(
                ctx,
                next_due_at_ms=due_ms,
                weekly_aligned_due_at_ms=aligned_ms,
            )

        return await execute_sunday_hero_cultivation_for_task(
            ctx,
            task_id=self.descriptor.task_id,
            module_id=self._module_id,
            card_name=self.card_name,
            decision=decision,
            allow_star_up=starup_on,
            allow_paid_recruit=True,
            claim_task_chest=self._should_claim_task_chest(ctx),
            recheck_cooldown_s=BATCH_RECRUIT_RECHECK_COOLDOWN_S,
            initial_recruit_frame=init_frame,
            build_event_title=lambda sun_res, total_stars: (
                f"{self.target_label}消耗 {sun_res.cards_consumed} 张招募卡"
                if sun_res.cards_consumed > 0
                else (
                    f"周日英雄培育升星 {total_stars} 次"
                    if total_stars > 0
                    else f"{self.target_label}领取积分宝箱 {sun_res.chest_claims} 次"
                )
            ),
            build_event_meta=lambda sun_res: {
                "taskId": self.descriptor.task_id,
                "cardsConsumed": sun_res.cards_consumed,
                "chestClaims": sun_res.chest_claims,
                "finalScore": sun_res.final_score,
                "effectiveTarget": sun_res.effective_target_score,
                "downgraded": sun_res.downgraded,
                "targetReached": sun_res.target_reached,
            },
            build_snapshot=lambda sun_res, verified, due_ms: BatchRecruitOutcomeSnapshot(
                verified=verified,
                rounds_executed=1 if sun_res.cards_consumed > 0 else 0,
                cards_consumed=sun_res.cards_consumed,
                remaining_balance=sun_res.remaining_ticket_balance,
                chest_claims=sun_res.chest_claims,
                stop_reason=(
                    "quota_reached"
                    if sun_res.target_reached
                    else "insufficient_balance"
                ),
                next_due_at_ms=due_ms,
                summary=sun_res.summary,
            ),
            persist_primary_cooldown=_persist_primary,
            persist_secondary_cooldown=_persist_secondary if starup_on else None,
        )


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BaseBatchRecruitTask",
    "BatchRecruitOutcomeSnapshot",
    "BatchRecruitRunResult",
    "BatchStopReason",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "HeroBatchRecruitTask",
    "TASK_CHEST_MAX_CLAIMS_PER_RUN",
    "_can_afford_quota",
    "claim_recruit_task_chest_if_ready",
    "is_antique_paid_recruit_enabled",
    "is_hero_paid_recruit_enabled",
    "is_hero_recruit_task_enabled",
    "merge_batch_recruit_into_card",
    "persist_batch_recruit_cooldown",
    "read_batch_recruit_next_due_ms",
    "read_batch_recruit_weekly_aligned_due_ms",
    "run_shared_batch_recruit",
]
