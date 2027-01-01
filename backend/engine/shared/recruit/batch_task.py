"""英雄/藏品共享批量招募冷却读写、卡片融合与显式公开任务基类 `BaseBatchRecruitTask`（ADR-0039）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.module_state import (
    persist_module_cooldowns,
    read_module_cooldown_ms,
)
from backend.engine.shared.recruit.batch_runner import (
    BatchStopReason,
    run_shared_batch_recruit,
    target_display_name,
    ticket_display_name,
)
from backend.engine.shared.recruit.panel import (
    RecruitTarget,
    enter_recruit_panel,
    withdraw_recruit_panel,
)
from backend.engine.shared.time_utils import format_shanghai_hhmm
from backend.engine.shared.vision_io import raise_if_interrupted
from backend.engine.shared.weekly_policy import (
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    WeeklyGatingDecision,
    WeeklySubKey,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    format_weekly_score_display,
    record_weekly_estimated_score,
)
from backend.vision.ports import CapturedFrame

BATCH_RECRUIT_COOLDOWN_KEY: str = "batch_next_due_at"
BATCH_RECRUIT_WEEKLY_ALIGNED_KEY: str = "batch_weekly_aligned_due_at"
BATCH_RECRUIT_RECHECK_COOLDOWN_S: int = 1800


@dataclass(frozen=True)
class BatchRecruitOutcomeSnapshot:
    """当轮付费批量招募/搜集结果快照（供卡片投影消费）。"""

    verified: bool
    rounds_executed: int
    cards_consumed: int
    remaining_balance: int | None
    chest_claims: int
    stop_reason: BatchStopReason
    next_due_at_ms: int | None
    summary: str = ""


def read_batch_recruit_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """读取批量招募/搜集任务的持久化冷却到期时间戳（ms）。"""
    return read_module_cooldown_ms(runtime_state, module_id, BATCH_RECRUIT_COOLDOWN_KEY)


def read_batch_recruit_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """读取由周活动门控对齐写入的批量招募/搜集冷却标记时间戳（ms）。"""
    return read_module_cooldown_ms(runtime_state, module_id, BATCH_RECRUIT_WEEKLY_ALIGNED_KEY)


async def persist_batch_recruit_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
) -> None:
    """将批量招募/搜集下次到期时间戳持久化写入 `runtime_state` 与底层存储。"""
    updates: dict[str, int] = {
        BATCH_RECRUIT_COOLDOWN_KEY: int(next_due_at_ms),
        BATCH_RECRUIT_WEEKLY_ALIGNED_KEY: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    await persist_module_cooldowns(ctx, module_id, updates)


def merge_batch_recruit_into_card(
    base_card: CardContribution,
    ctx: CycleContext,
    *,
    target: RecruitTarget,
    module_id: str,
    task_id: str,
    paid_enabled: bool,
) -> CardContribution:
    """将付费批量招募/搜集状态平滑叠加至「英雄」/「藏品」卡片，未开启付费且无快照时零改动原卡片。"""
    _ = module_id
    raw_out = ctx.get_module_output(task_id)
    snap = raw_out if isinstance(raw_out, BatchRecruitOutcomeSnapshot) else None
    if not paid_enabled and snap is None:
        return base_card

    now_ms = ctx.now_ms()
    ticket_name = ticket_display_name(target)
    sub_key: WeeklySubKey = "hero" if target == "hero" else "antique"
    decision = evaluate_weekly_gating(sub_key, now_ms=now_ms, ctx=ctx)

    builder = CardBuilder.from_existing(base_card, updated_at=now_ms)

    score_kv_label = (
        "周活动（面板积分）"
        if decision.score_source == "panel_truth"
        else "周活动（估算积分）"
    )
    if decision.gating_active and decision.suppressed:
        builder.add_header_stat(f"{ticket_name}批量", "活动日抑制", color="blue")
        builder.add_kv(f"{ticket_name}批量门控", decision.summary)
        if decision.effective_score > 0 or decision.target_score is not None:
            builder.add_kv(score_kv_label, format_weekly_score_display(decision))
    else:
        bal_str = (
            f"{snap.remaining_balance} 张"
            if snap is not None and snap.remaining_balance is not None
            else "待巡检"
        )
        builder.add_header_stat(
            f"{ticket_name}余额",
            bal_str,
            color="green" if (snap is not None and snap.cards_consumed > 0) else "gray",
        )
        if snap is not None:
            builder.add_kv(
                f"{ticket_name}批量抽",
                (
                    f"本轮消耗 {snap.cards_consumed} 张（余 {snap.remaining_balance}）"
                    if snap.remaining_balance is not None
                    else f"本轮消耗 {snap.cards_consumed} 张"
                ),
            )
            if target == "hero" and snap.chest_claims > 0:
                builder.add_kv("招募积分宝箱", f"本轮领取 {snap.chest_claims} 次")
            if snap.next_due_at_ms is not None and now_ms < snap.next_due_at_ms:
                builder.add_kv(f"{ticket_name}复检", format_shanghai_hhmm(snap.next_due_at_ms))
            if snap.cards_consumed > 0 or snap.chest_claims > 0 or not snap.verified:
                builder.latest(
                    "warning" if not snap.verified else "success",
                    (
                        f"{target_display_name(target)}消耗 {snap.cards_consumed} 张{ticket_name}"
                        if snap.cards_consumed > 0
                        else (
                            f"领取招募积分宝箱 {snap.chest_claims} 次"
                            if snap.chest_claims > 0
                            else f"{target_display_name(target)}状态异常"
                        )
                    ),
                    snap.summary,
                    ts=now_ms,
                )
        else:
            builder.add_kv(f"{ticket_name}批量抽", "已启用（右按钮 10/50 连）")
        if decision.gating_active:
            builder.add_kv(score_kv_label, format_weekly_score_display(decision))

    return builder.build()


class BaseBatchRecruitTask(BaseAutonomousTask):
    """英雄招募卡批量招募与藏品券批量搜集共享的显式公开自治任务基类。"""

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
        _ = ctx
        return False

    def _resolve_weekly_settled_wakeup(
        self,
        view: WakeupQueryView,
        decision: WeeklyGatingDecision,
    ) -> tuple[bool, int | None, str]:
        """子类覆写钩子：在活动日窗口内若当日已达标或触发整包止损，返回 `(True, wake_at_ms, reason)`。"""
        _ = (view, decision)
        return False, None, ""

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报付费批量招募下次最早唤醒时刻（含周活动门控、活动日结案对齐与常规冷却）。"""
        if not self._is_enabled(view.desired_config):
            return None

        weekly_decision = evaluate_weekly_gating(
            self.weekly_sub_key,
            now_ms=view.now_ms,
            desired_config=view.desired_config,
            daily_ledger=view.daily_ledger,
            view=view,
            ctx=view.ctx,
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            wake_ms = weekly_decision.wake_at_ms
            if wake_ms is not None and int(wake_ms) > view.now_ms:
                return WakeupCandidate(
                    wake_at_ms=int(wake_ms),
                    source="free_recruit_due",
                    reason=weekly_decision.reason,
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )
            return None

        if weekly_decision.gating_active:
            settled, settled_wake, settled_reason = self._resolve_weekly_settled_wakeup(
                view, weekly_decision
            )
            if settled:
                if settled_wake is not None and int(settled_wake) > view.now_ms:
                    return WakeupCandidate(
                        wake_at_ms=int(settled_wake),
                        source="free_recruit_due",
                        reason=settled_reason or weekly_decision.reason,
                        module_id=self._module_id,
                        task_id=self.descriptor.task_id,
                    )
                return None

        candidates: list[int] = []
        raw_paid_out = view.get_module_output(self.descriptor.task_id)
        raw_paid_due = getattr(raw_paid_out, "next_due_at_ms", None)
        if raw_paid_due is not None and not isinstance(raw_paid_due, bool):
            try:
                paid_due_out = int(raw_paid_due)
            except (TypeError, ValueError):
                paid_due_out = 0
            if paid_due_out > 0:
                candidates.append(paid_due_out)

        stored_paid_due = read_batch_recruit_next_due_ms(
            view.runtime_state, self._module_id
        )
        if stored_paid_due is not None:
            aligned_paid_due = read_batch_recruit_weekly_aligned_due_ms(
                view.runtime_state, self._module_id
            )
            if aligned_paid_due is None or stored_paid_due != aligned_paid_due:
                candidates.append(stored_paid_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="free_recruit_due",
            reason=f"{self.target_label}冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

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
            ticket_name = ticket_display_name(self.recruit_target)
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


__all__ = [
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BaseBatchRecruitTask",
    "BatchRecruitOutcomeSnapshot",
    "merge_batch_recruit_into_card",
    "persist_batch_recruit_cooldown",
    "read_batch_recruit_next_due_ms",
    "read_batch_recruit_weekly_aligned_due_ms",
]
