"""英雄/藏品共享批量招募与搜集自治任务模块（Issue #320 / CODING_STANDARDS 规则 3 拆包入口）。

模块职责划分（对外保持全部历史公开符号兼容导出）：
- `hero/_batch_recruit_runner.py`：共享右按钮 10/50 连批量抽核心执行引擎与积分宝箱 helper；
- `hero/_batch_recruit_card.py`：开关门禁、冷却持久化、卡片增量融合与招募唤醒解析；
- `hero/_hero_growth_policy.py`：周日英雄培育共享编排序列（与 `HeroStarUpTask` 共享零拷贝）与英雄成长唤醒解析；
- 本文件：承载 `_BaseBatchRecruitTask`、`HeroBatchRecruitTask` 与 `AntiqueBatchRecruitTask` 三个自治任务类。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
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
    WithdrawReason,
)
from backend.engine.modules.activity.weekly_policy import (
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    WeeklySubKey,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    record_weekly_estimated_score,
    weekly_watched_config_paths,
)
from backend.engine.modules.hero._batch_recruit_card import (
    ANTIQUE_BATCH_RECRUIT_MODULE_ID,
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    BATCH_RECRUIT_COOLDOWN_KEY,
    BATCH_RECRUIT_RECHECK_COOLDOWN_S,
    BATCH_RECRUIT_WEEKLY_ALIGNED_KEY,
    HERO_BATCH_RECRUIT_MODULE_ID,
    HERO_BATCH_RECRUIT_TASK_ID,
    BatchRecruitOutcomeSnapshot,
    is_antique_paid_recruit_enabled,
    is_hero_paid_recruit_enabled,
    is_hero_recruit_task_enabled,
    merge_batch_recruit_into_card,
    persist_batch_recruit_cooldown,
    read_batch_recruit_next_due_ms,
    read_batch_recruit_weekly_aligned_due_ms,
)
from backend.engine.modules.hero._batch_recruit_runner import (
    BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP,
    TASK_CHEST_MAX_CLAIMS_PER_RUN,
    BatchRecruitRunResult,
    BatchStopReason,
    _can_afford_quota,
    _ticket_display_name,
    claim_recruit_task_chest_if_ready,
    run_shared_batch_recruit,
)
from backend.engine.modules.hero._hero_growth_policy import (
    evaluate_sunday_hero_settled_eligibility,
    execute_sunday_hero_cultivation_for_task,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_SAFE_PT,
    HERO_TAB_SAFE_PT,
    RecruitTarget,
    enter_recruit_panel,
    withdraw_recruit_panel,
)
from backend.engine.modules.island._vision_helpers import raise_if_interrupted
from backend.vision.ports import CapturedFrame


class _BaseBatchRecruitTask(BaseAutonomousTask):
    """英雄招募卡批量招募与藏品券批量搜集共享的自治任务基类。"""

    recruit_target: RecruitTarget
    weekly_sub_key: WeeklySubKey
    target_label: str
    card_name: str
    tab_safe_pt: tuple[float, float]

    def __init__(self, *, module_id: str) -> None:
        self._module_id = module_id

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        raise NotImplementedError

    def _should_claim_task_chest(self, ctx: TaskExecutionContext) -> bool:
        return False

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not self._is_enabled(view):
            return TaskEligibility.disabled(f"{self.recruit_target}_recruit_paid_disabled")

        decision = evaluate_weekly_gating(
            self.weekly_sub_key,
            now_ms=view.now_ms,
            view=view,
        )
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=decision.reason,
                persistent=True,
            )

        next_due = read_batch_recruit_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            aligned_due = read_batch_recruit_weekly_aligned_due_ms(
                view.runtime_state, self._module_id
            )
            if aligned_due is not None and next_due == aligned_due:
                # 曾因周活动对齐休眠，但当前已关闭周活动或已进入活动窗口 -> 立即放行
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=f"{self._module_id}_batch_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_recruit_panel(
            ctx,
            target=self.recruit_target,
            tab_safe_pt=self.tab_safe_pt,
            module_id=self._module_id,
            target_label=self.target_label,
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 零业务点击",
            )

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating(self.weekly_sub_key, now_ms=now_ms, ctx=ctx)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else now_ms + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            )
            await persist_batch_recruit_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=decision.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=decision.reason,
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_frame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else None
        )

        res = run_shared_batch_recruit(
            ctx,
            target=self.recruit_target,
            module_id=self._module_id,
            initial_frame=init_frame,
            claim_task_chest=self._should_claim_task_chest(ctx),
        )

        finish_now_ms = ctx.now_ms()
        # 周日英雄活动窗口内按 ADR-0036 累加招募卡估算积分（60 分/张）
        if (
            self.recruit_target == "hero"
            and res.cards_consumed > 0
            and decision.gating_active
            and not decision.suppressed
        ):
            await record_weekly_estimated_score(
                ctx,
                "hero",
                delta=res.cards_consumed * HERO_RECRUIT_CARD_WEEKLY_SCORE,
                now_ms=finish_now_ms,
                category="recruit_card",
                count=res.cards_consumed,
            )

        has_progress = res.cards_consumed > 0 or res.chest_claims > 0
        event: TaskEventContribution | None = None
        if has_progress:
            ticket_name = _ticket_display_name(self.recruit_target)
            event = TaskEventContribution(
                module=self.card_name,
                title=(
                    f"{self.target_label}消耗 {res.cards_consumed} 张{ticket_name}"
                    if res.cards_consumed > 0
                    else f"{self.target_label}领取积分宝箱 {res.chest_claims} 次"
                ),
                desc=res.summary,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "roundsExecuted": res.rounds_executed,
                    "cardsConsumed": res.cards_consumed,
                    "remainingBalance": res.remaining_balance,
                    "chestClaims": res.chest_claims,
                    "stopReason": res.stop_reason,
                },
            )

        if res.preempted:
            ctx.set_module_output(
                self.descriptor.task_id,
                BatchRecruitOutcomeSnapshot(
                    verified=True,
                    rounds_executed=res.rounds_executed,
                    cards_consumed=res.cards_consumed,
                    remaining_balance=res.remaining_balance,
                    chest_claims=res.chest_claims,
                    stop_reason=res.stop_reason,
                    next_due_at_ms=None,
                    summary=res.summary,
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=res.action_evidences,
                event=event,
                resume_context={"cardsConsumed": res.cards_consumed},
            )

        if res.degraded:
            ctx.set_module_output(
                self.descriptor.task_id,
                BatchRecruitOutcomeSnapshot(
                    verified=False,
                    rounds_executed=res.rounds_executed,
                    cards_consumed=res.cards_consumed,
                    remaining_balance=res.remaining_balance,
                    chest_claims=res.chest_claims,
                    stop_reason=res.stop_reason,
                    next_due_at_ms=None,
                    summary=res.summary,
                ),
            )
            return TaskExecutionDraft.degraded(
                res.summary,
                claimed_made_progress=has_progress,
                action_evidences=res.action_evidences,
                event=event,
            )

        raw_due_ms = finish_now_ms + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
        post_decision = evaluate_weekly_gating(
            self.weekly_sub_key, now_ms=finish_now_ms, ctx=ctx
        )
        effective_due_ms, aligned_due_ms = align_due_with_weekly_window(
            raw_due_ms, post_decision
        )
        await persist_batch_recruit_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=effective_due_ms,
            weekly_aligned_due_at_ms=aligned_due_ms,
        )

        ctx.set_module_output(
            self.descriptor.task_id,
            BatchRecruitOutcomeSnapshot(
                verified=True,
                rounds_executed=res.rounds_executed,
                cards_consumed=res.cards_consumed,
                remaining_balance=res.remaining_balance,
                chest_claims=res.chest_claims,
                stop_reason=res.stop_reason,
                next_due_at_ms=effective_due_ms,
                summary=res.summary,
            ),
        )

        if not has_progress:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=res.summary,
            )

        return TaskExecutionDraft.waiting_schedule(
            effective_due_ms,
            persistent=True,
            wait_summary=res.summary,
            claimed_made_progress=True,
            action_evidences=res.action_evidences,
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_recruit_panel(
            ctx,
            module_id=self._module_id,
            check_ad_overlay=False,
            dismiss_settlement_modal=True,
        )


class HeroBatchRecruitTask(_BaseBatchRecruitTask):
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


class AntiqueBatchRecruitTask(_BaseBatchRecruitTask):
    """藏品 · 藏品券右按钮批量搜集任务（`antique.recruit:paid`）。"""

    recruit_target: RecruitTarget = "antique"
    weekly_sub_key: WeeklySubKey = "antique"
    target_label: str = "藏品批量搜集"
    card_name: str = "藏品"
    tab_safe_pt: tuple[float, float] = ANTIQUE_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_BATCH_RECRUIT_TASK_ID,
        display_name="藏品券批量搜集",
        group_display_name="藏品免费搜集",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
        priority_group="antique.recruit:free",
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("antique", "enabled"),
            ("antique", "upgrade"),
            ("antique", "activate"),
            ("antique", "recruit", "enabled"),
            ("antique", "recruit", "paid"),
            *weekly_watched_config_paths("antique"),
        ),
        implemented_config_paths=(
            "antique.enabled",
            "antique.recruit.enabled",
            "antique.recruit.paid",
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_BATCH_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_antique_paid_recruit_enabled(cfg_or_view)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        base_el = super().evaluate_eligibility(view)
        if base_el.status.value != "runnable":
            return base_el
        # ADR-0037：周三藏品活动窗口内若开启了藏品升星/激活，藏品券补抽由 `antique.core:cultivate`
        # 按「先升星 → 抽 1 轮 → 升星核分」小步迭代统一接管，防止独立批量抽一口气抽光藏品券或破坏 16,000 止损
        from backend.engine.modules.antique._cultivation_policy import (
            is_antique_cultivation_enabled,
        )

        if is_antique_cultivation_enabled(view):
            decision = evaluate_weekly_gating("antique", now_ms=view.now_ms, view=view)
            if decision.gating_active and not decision.suppressed:
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason="weekly_antique_delegated_to_cultivation",
                    persistent=True,
                )
        return base_el


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "AntiqueBatchRecruitTask",
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BatchRecruitOutcomeSnapshot",
    "BatchRecruitRunResult",
    "BatchStopReason",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "HeroBatchRecruitTask",
    "TASK_CHEST_MAX_CLAIMS_PER_RUN",
    "_BaseBatchRecruitTask",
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
