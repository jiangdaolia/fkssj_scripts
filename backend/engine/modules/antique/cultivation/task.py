"""藏品 · 零万能碎片专属碎片升星/激活与周三藏品培养全闭环自治任务（`antique.core` → `antique.core:cultivate`）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.antique.cultivation.card import (
    ANTIQUE_CARD_NAME,
    AntiqueCultivationOutcomeSnapshot,
    build_antique_cultivation_card,
)
from backend.engine.modules.antique.cultivation.policy import (
    ANTIQUE_CORE_MODULE_ID,
    ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S,
    ANTIQUE_CULTIVATION_TASK_ID,
    evaluate_antique_weekly_settled_eligibility,
    is_antique_activate_enabled,
    is_antique_cultivation_enabled,
    is_antique_upgrade_enabled,
    persist_antique_cultivation_cooldown,
    persist_antique_weekly_daily_state,
    plan_antique_weekly_cultivation,
    read_antique_cultivation_next_due_ms,
    read_antique_cultivation_weekly_aligned_due_ms,
    resolve_antique_cultivation_due_ms,
)
from backend.engine.modules.antique.cultivation.sweep_ops import (
    enter_antique_list_panel,
    sweep_ready_antiques_on_list,
    withdraw_antique_to_hud,
)
from backend.engine.modules.antique.cultivation.vision import (
    scan_antique_list_ready_cards,
)
from backend.engine.shared.recruit import (
    ANTIQUE_TAB_SAFE_PT,
    enter_recruit_panel,
    is_antique_paid_recruit_enabled,
    probe_ticket_balance,
    run_shared_batch_recruit,
    withdraw_recruit_panel,
)
from backend.engine.shared.vision_io import capture_frame, raise_if_interrupted
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.vision.ports import CapturedFrame

MAX_SMALL_STEP_ITERATIONS: int = 12


@dataclass
class _PrecheckOutcome:
    early_draft: TaskExecutionDraft | None = None
    effective_target_score: int | None = None
    downgraded_target: int | None = None
    projected_total: int | None = None
    cur_list_frame: CapturedFrame | None = None
    cur_recruit_frame: CapturedFrame | None = None
    in_recruit_panel: bool = False


class AntiqueCultivationTask(BaseAutonomousTask):
    """藏品 · 零万能碎片专属碎片升星/激活与周三小步迭代培养自治任务（`antique.core:cultivate`）。"""

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_CULTIVATION_TASK_ID,
        display_name="藏品升星与培养",
        group_display_name="藏品升星与培养",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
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
            "antique.upgrade",
            "antique.activate",
            *weekly_implemented_config_paths("antique"),
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_CORE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_antique_cultivation_enabled(view):
            return TaskEligibility.disabled("antique_cultivation_disabled")

        decision = evaluate_weekly_gating("antique", now_ms=view.now_ms, view=view)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else int(view.now_ms) + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=decision.reason,
                persistent=True,
            )

        settled = evaluate_antique_weekly_settled_eligibility(
            view,
            decision,
            recheck_cooldown_s=ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S,
            module_id=self._module_id,
        )
        if settled is not None:
            return settled

        next_due = read_antique_cultivation_next_due_ms(
            view.runtime_state, self._module_id
        )
        if next_due is not None and view.now_ms < next_due:
            aligned_due = read_antique_cultivation_weekly_aligned_due_ms(
                view.runtime_state, self._module_id
            )
            if aligned_due is not None and next_due == aligned_due:
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=f"{self._module_id}_cultivation_cooldown",
                persistent=True,
            )

        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报藏品培养下次最早唤醒时刻（含周三活动日门控、16,000 止损结案与常规冷却）。"""
        due_ms = resolve_antique_cultivation_due_ms(
            view.ctx,
            runtime_state=view.runtime_state,
            desired_config=view.desired_config,
            daily_ledger=view.daily_ledger,
            view=view,
            now_ms=view.now_ms,
        )
        if due_ms is None or due_ms <= view.now_ms:
            return None
        return WakeupCandidate(
            wake_at_ms=due_ms,
            source="antique_cultivation_due",
            reason="藏品培养冷却/周活动唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_antique_list_panel(ctx, module_id=self._module_id)

    async def _run_weekly_score_precheck(
        self,
        ctx: TaskExecutionContext,
        *,
        decision: WeeklyGatingDecision,
        now_ms: int,
        cur_list_frame: CapturedFrame,
        paid_recruit_enabled: bool,
    ) -> _PrecheckOutcome:
        """Step 0: 只读启动前预算 + 阶梯自动降档与 16,000 分整包止损。"""
        out = _PrecheckOutcome(cur_list_frame=cur_list_frame)
        initial_cards = scan_antique_list_ready_cards(ctx, cur_list_frame)
        deterministic_score = sum(c.estimated_score for c in initial_cards)
        if not (
            decision.gating_active
            and decision.stop_condition == "score"
            and decision.target_score is not None
        ):
            return out

        ticket_balance: int | None = 0
        ticket_check_error: str | None = None
        need_ticket_check = (
            decision.effective_score + deterministic_score < decision.target_score
            and paid_recruit_enabled
        )
        if need_ticket_check:
            ticket_balance = None
            if not withdraw_antique_to_hud(
                ctx,
                module_id=self._module_id,
                known_non_hud_frame=cur_list_frame,
            ):
                ticket_check_error = "查询藏品券余额前未能安全退回主界面（Fail-Closed 短冷却重试）"
            else:
                rec_entry = enter_recruit_panel(
                    ctx,
                    target="antique",
                    tab_safe_pt=ANTIQUE_TAB_SAFE_PT,
                    module_id=self._module_id,
                    target_label="藏品批量搜集",
                )
                if not rec_entry.verified:
                    ticket_check_error = (
                        f"查询藏品券余额进入搜集页失败（Fail-Closed 短冷却重试）：{rec_entry.reason}"
                    )
                else:
                    rec_ps = (
                        rec_entry.panel_session
                        if isinstance(rec_entry.panel_session, Mapping)
                        else {}
                    )
                    if isinstance(rec_ps.get("recruit_frame"), CapturedFrame):
                        out.cur_recruit_frame = rec_ps["recruit_frame"]
                        out.in_recruit_panel = True
                        bal_probe = probe_ticket_balance(ctx, out.cur_recruit_frame)
                        if bal_probe.verified and bal_probe.balance is not None:
                            ticket_balance = bal_probe.balance
                        else:
                            ticket_check_error = (
                                f"顶栏藏品券余额读取失败（Fail-Closed 短冷却重试，不误锁止损）：{bal_probe.reason}"
                            )
                    else:
                        ticket_check_error = "查询藏品券余额未获取到搜集页画面（Fail-Closed 短冷却重试）"

        if need_ticket_check and ticket_balance is None:
            err_msg = (
                ticket_check_error
                or "顶栏藏品券余额读取失败（Fail-Closed 短冷却重试，不误锁止损）"
            )
            retry_now_ms = ctx.now_ms()
            raw_retry_ms = retry_now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            retry_due_ms, retry_aligned_ms = align_due_with_weekly_window(
                raw_retry_ms, decision
            )
            await persist_antique_cultivation_cooldown(
                ctx,
                next_due_at_ms=retry_due_ms,
                weekly_aligned_due_at_ms=retry_aligned_ms,
                module_id=self._module_id,
            )
            ctx.set_module_output(
                self.descriptor.task_id,
                AntiqueCultivationOutcomeSnapshot(
                    verified=False,
                    upgrade_count=0,
                    activate_count=0,
                    score_gained=0,
                    recruit_rounds=0,
                    tickets_consumed=0,
                    stop_loss_triggered=False,
                    downgraded_target=None,
                    projected_total_score=None,
                    next_due_at_ms=retry_due_ms,
                    summary=err_msg,
                ),
            )
            out.early_draft = TaskExecutionDraft.waiting_schedule(
                retry_due_ms,
                persistent=True,
                wait_summary=err_msg,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="antique_ticket_balance_unreadable",
            )
            return out

        plan = plan_antique_weekly_cultivation(
            decision,
            deterministic_starup_score=deterministic_score,
            ticket_balance=int(ticket_balance or 0),
            paid_recruit_enabled=paid_recruit_enabled,
        )
        out.projected_total = plan.projected_total_score
        if not plan.should_proceed:
            wake_ms = (
                int(decision.next_window_start_ms)
                if decision.next_window_start_ms is not None
                else now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            )
            await persist_antique_weekly_daily_state(
                ctx,
                day_key=decision.day_key,
                now_ms=ctx.now_ms(),
                effective_target_score=plan.effective_target_score,
                downgraded=plan.downgraded,
                target_reached=not plan.stop_loss_triggered,
                stop_loss_skipped=plan.stop_loss_triggered,
                summary=plan.summary,
                module_id=self._module_id,
            )
            await persist_antique_cultivation_cooldown(
                ctx,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
                module_id=self._module_id,
            )
            ctx.set_module_output(
                self.descriptor.task_id,
                AntiqueCultivationOutcomeSnapshot(
                    verified=True,
                    upgrade_count=0,
                    activate_count=0,
                    score_gained=0,
                    recruit_rounds=0,
                    tickets_consumed=0,
                    stop_loss_triggered=plan.stop_loss_triggered,
                    downgraded_target=None,
                    projected_total_score=plan.projected_total_score,
                    next_due_at_ms=wake_ms,
                    summary=plan.summary,
                ),
            )
            out.early_draft = TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=plan.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=plan.reason,
            )
            return out

        out.effective_target_score = plan.effective_target_score
        if plan.downgraded:
            out.downgraded_target = plan.effective_target_score

        if out.in_recruit_panel and initial_cards:
            withdraw_recruit_panel(
                ctx,
                module_id=self._module_id,
                check_ad_overlay=False,
                dismiss_settlement_modal=True,
            )
            out.in_recruit_panel = False
            out.cur_recruit_frame = None
            re_entry = enter_antique_list_panel(ctx, module_id=self._module_id)
            if not re_entry.verified:
                out.early_draft = TaskExecutionDraft.degraded(
                    f"查余额后返回藏品列表页失败：{re_entry.reason}",
                    claimed_made_progress=False,
                )
                return out
            re_ps = (
                re_entry.panel_session
                if isinstance(re_entry.panel_session, Mapping)
                else {}
            )
            out.cur_list_frame = (
                re_ps["list_frame"]
                if isinstance(re_ps.get("list_frame"), CapturedFrame)
                else capture_frame(ctx)
            )
        return out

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
        if ctx.should_preempt():
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={"phase": "before_execute"},
            )

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating("antique", now_ms=now_ms, ctx=ctx)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            )
            await persist_antique_cultivation_cooldown(
                ctx,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
                module_id=self._module_id,
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=decision.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=decision.reason,
            )

        allow_upgrade = is_antique_upgrade_enabled(ctx)
        allow_activate = is_antique_activate_enabled(ctx)
        paid_recruit_enabled = is_antique_paid_recruit_enabled(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_list_frame: CapturedFrame = (
            ps["list_frame"]
            if isinstance(ps.get("list_frame"), CapturedFrame)
            else capture_frame(ctx)
        )

        precheck = await self._run_weekly_score_precheck(
            ctx,
            decision=decision,
            now_ms=now_ms,
            cur_list_frame=init_list_frame,
            paid_recruit_enabled=paid_recruit_enabled,
        )
        if precheck.early_draft is not None:
            return precheck.early_draft

        cur_list_frame = precheck.cur_list_frame
        cur_recruit_frame = precheck.cur_recruit_frame
        in_recruit_panel = precheck.in_recruit_panel
        effective_target_score = precheck.effective_target_score
        downgraded_target = precheck.downgraded_target
        projected_total = precheck.projected_total

        total_upgrades = 0
        total_activates = 0
        total_score_gained = 0
        total_recruit_rounds = 0
        total_tickets_consumed = 0
        all_evidences: list[ActionEvidence] = []
        last_panel_frame: CapturedFrame | None = cur_list_frame
        preempted = False
        degraded = False
        degraded_reason = ""
        target_reached = False

        for _iter_idx in range(MAX_SMALL_STEP_ITERATIONS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            if not in_recruit_panel and cur_list_frame is not None:
                cur_dec = evaluate_weekly_gating(
                    "antique", now_ms=ctx.now_ms(), ctx=ctx
                )
                sweep = await sweep_ready_antiques_on_list(
                    ctx,
                    module_id=self._module_id,
                    list_frame=cur_list_frame,
                    allow_upgrade=allow_upgrade,
                    allow_activate=allow_activate,
                    weekly_active=decision.gating_active,
                    effective_target_score=effective_target_score,
                    current_score=cur_dec.effective_score,
                )
                total_upgrades += sweep.upgrade_count
                total_activates += sweep.activate_count
                total_score_gained += sweep.score_gained
                all_evidences.extend(sweep.evidences)
                last_panel_frame = sweep.last_frame or cur_list_frame

                if sweep.preempted:
                    preempted = True
                    break
                if sweep.degraded:
                    degraded = True
                    degraded_reason = sweep.degraded_reason
                    break
                if sweep.target_reached:
                    target_reached = True
                    break

            post_dec = evaluate_weekly_gating("antique", now_ms=ctx.now_ms(), ctx=ctx)
            if effective_target_score is not None and post_dec.effective_score >= effective_target_score:
                target_reached = True
                break
            if post_dec.gating_active and post_dec.suppressed:
                target_reached = post_dec.score_reached
                break

            if not decision.gating_active or not paid_recruit_enabled:
                break

            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            if not in_recruit_panel:
                if not withdraw_antique_to_hud(
                    ctx,
                    module_id=self._module_id,
                    known_non_hud_frame=last_panel_frame,
                ):
                    degraded = True
                    degraded_reason = "小步迭代切换至藏品搜集页前未能返回干净主界面"
                    break
                rec_entry = enter_recruit_panel(
                    ctx,
                    target="antique",
                    tab_safe_pt=ANTIQUE_TAB_SAFE_PT,
                    module_id=self._module_id,
                    target_label="藏品批量搜集",
                )
                if not rec_entry.verified:
                    degraded = True
                    degraded_reason = f"小步补抽进入藏品搜集页失败：{rec_entry.reason}"
                    break
                rec_ps = (
                    rec_entry.panel_session
                    if isinstance(rec_entry.panel_session, Mapping)
                    else {}
                )
                cur_recruit_frame = (
                    rec_ps["recruit_frame"]
                    if isinstance(rec_ps.get("recruit_frame"), CapturedFrame)
                    else capture_frame(ctx)
                )
                in_recruit_panel = True

            batch_res = run_shared_batch_recruit(
                ctx,
                target="antique",
                module_id=self._module_id,
                initial_frame=cur_recruit_frame,
                max_rounds=1,
                claim_task_chest=False,
            )
            total_recruit_rounds += batch_res.rounds_executed
            total_tickets_consumed += batch_res.cards_consumed
            all_evidences.extend(batch_res.action_evidences)
            last_panel_frame = batch_res.last_frame or cur_recruit_frame

            if batch_res.preempted:
                preempted = True
                break
            if batch_res.degraded:
                degraded = True
                degraded_reason = batch_res.summary
                break
            if batch_res.cards_consumed <= 0:
                break

            withdraw_recruit_panel(
                ctx,
                module_id=self._module_id,
                check_ad_overlay=False,
                dismiss_settlement_modal=True,
            )
            in_recruit_panel = False
            cur_recruit_frame = None
            next_list_entry = enter_antique_list_panel(ctx, module_id=self._module_id)
            if not next_list_entry.verified:
                degraded = True
                degraded_reason = f"小步补抽后返回藏品列表页失败：{next_list_entry.reason}"
                break
            nl_ps = (
                next_list_entry.panel_session
                if isinstance(next_list_entry.panel_session, Mapping)
                else {}
            )
            cur_list_frame = (
                nl_ps["list_frame"]
                if isinstance(nl_ps.get("list_frame"), CapturedFrame)
                else capture_frame(ctx)
            )
            last_panel_frame = cur_list_frame

        has_progress = (
            total_upgrades > 0
            or total_activates > 0
            or total_tickets_consumed > 0
        )
        summary_parts: list[str] = []
        if total_upgrades > 0:
            summary_parts.append(f"升星 {total_upgrades} 次")
        if total_activates > 0:
            summary_parts.append(f"激活 {total_activates} 次")
        if total_recruit_rounds > 0:
            summary_parts.append(
                f"小步补抽 {total_recruit_rounds} 轮（消耗 {total_tickets_consumed} 张藏品券）"
            )
        if total_score_gained > 0 and decision.gating_active:
            summary_parts.append(f"累加 {total_score_gained} 估算积分")
        if target_reached:
            summary_parts.append("已达标即停")
        summary_text = (
            "藏品培养完成：" + "，".join(summary_parts)
            if summary_parts
            else "当前无满足三重零万能碎片条件的藏品可升星/激活"
        )

        event: TaskEventContribution | None = (
            TaskEventContribution(
                module=ANTIQUE_CARD_NAME,
                title=f"藏品培养（升星 {total_upgrades} · 激活 {total_activates}）",
                desc=summary_text,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "upgradeCount": total_upgrades,
                    "activateCount": total_activates,
                    "scoreGained": total_score_gained,
                    "recruitRounds": total_recruit_rounds,
                    "ticketsConsumed": total_tickets_consumed,
                    "targetReached": target_reached,
                },
            )
            if has_progress
            else None
        )

        def _snapshot(verified: bool, next_due: int | None, text: str) -> AntiqueCultivationOutcomeSnapshot:
            return AntiqueCultivationOutcomeSnapshot(
                verified=verified,
                upgrade_count=total_upgrades,
                activate_count=total_activates,
                score_gained=total_score_gained,
                recruit_rounds=total_recruit_rounds,
                tickets_consumed=total_tickets_consumed,
                stop_loss_triggered=False,
                downgraded_target=downgraded_target,
                projected_total_score=projected_total,
                next_due_at_ms=next_due,
                summary=text,
            )

        if preempted:
            ctx.set_module_output(
                self.descriptor.task_id,
                _snapshot(True, None, f"安全检查点响应软抢占；{summary_text}"),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=tuple(all_evidences),
                event=event,
                resume_context={
                    "upgradeCount": total_upgrades,
                    "activateCount": total_activates,
                    "recruitRounds": total_recruit_rounds,
                },
            )

        if degraded:
            ctx.set_module_output(
                self.descriptor.task_id,
                _snapshot(False, None, degraded_reason or summary_text),
            )
            return TaskExecutionDraft.degraded(
                degraded_reason or "藏品培养执行异常",
                claimed_made_progress=has_progress,
                action_evidences=tuple(all_evidences),
                event=event,
            )

        finish_now_ms = ctx.now_ms()
        final_dec = evaluate_weekly_gating("antique", now_ms=finish_now_ms, ctx=ctx)
        raw_due_ms = finish_now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
        if target_reached and final_dec.gating_active and final_dec.next_window_start_ms is not None:
            effective_due_ms = int(final_dec.next_window_start_ms)
            aligned_due_ms: int | None = effective_due_ms
            await persist_antique_weekly_daily_state(
                ctx,
                day_key=final_dec.day_key,
                now_ms=finish_now_ms,
                effective_target_score=effective_target_score,
                downgraded=downgraded_target is not None,
                target_reached=True,
                stop_loss_skipped=False,
                summary=summary_text,
                module_id=self._module_id,
            )
        else:
            effective_due_ms, aligned_due_ms = align_due_with_weekly_window(
                raw_due_ms, final_dec
            )

        await persist_antique_cultivation_cooldown(
            ctx,
            next_due_at_ms=effective_due_ms,
            weekly_aligned_due_at_ms=aligned_due_ms,
            module_id=self._module_id,
        )
        ctx.set_module_output(
            self.descriptor.task_id,
            _snapshot(True, effective_due_ms, summary_text),
        )

        if not has_progress:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=summary_text,
            )

        return TaskExecutionDraft.waiting_schedule(
            effective_due_ms,
            persistent=True,
            wait_summary=summary_text,
            claimed_made_progress=True,
            action_evidences=tuple(all_evidences),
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
        withdraw_antique_to_hud(ctx, module_id=self._module_id)


class AntiqueCoreModule(BaseGameplayModule):
    """藏品 · 核心培养薄宿主模块（`antique.core`，投影至「藏品」复合卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=ANTIQUE_CORE_MODULE_ID,
        domain="antique",
        target_card=ANTIQUE_CARD_NAME,
        priority=58,
        capability_status="partial",
    )
    tasks: tuple[TaskDescriptor, ...] = (AntiqueCultivationTask.descriptor,)

    def __init__(self) -> None:
        self._cultivation_unit = AntiqueCultivationTask(
            module_id=self.descriptor.module_id
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._cultivation_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_antique_cultivation_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._cultivation_unit.descriptor.task_id,
        )


__all__ = [
    "ANTIQUE_CORE_MODULE_ID",
    "ANTIQUE_CULTIVATION_TASK_ID",
    "AntiqueCoreModule",
    "AntiqueCultivationTask",
    "MAX_SMALL_STEP_ITERATIONS",
]
