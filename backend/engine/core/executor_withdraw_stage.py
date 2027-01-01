"""任务管线执行器 Stage 6 协作者：幂等规范撤退四规则、退场强门禁、`post_withdraw_sync` 与日台账延迟落盘。"""

from __future__ import annotations

import copy
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    EntryVerificationResult,
    FinishScope,
    TaskEvidenceReport,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskPipelineReport,
    WithdrawReason,
)
from backend.engine.core.executor_judging import (
    PanelBatchSession,
    is_black_screen_reload_recovery,
    is_external_system_popup_only,
    is_zero_click_hud_settled,
    judge_task_draft,
)
from backend.engine.core.executor_stages import (
    JudgeStageResult,
    PipelineRuntimePort,
    PipelineStageRecorder,
)
from backend.engine.minigame_recovery import detect_black_screen
from backend.vision.hud_gate import FaultCode, HudGateResult
from backend.vision.ports import CapturedFrame

logger = logging.getLogger("backend.engine.core.executor")


@dataclass(frozen=True)
class WithdrawStageResult:
    """Stage 6a `withdraw` 子阶段结构化输出。"""

    withdraw_reason: WithdrawReason
    withdraw_called: bool = False
    withdraw_timed_out: bool = False


@dataclass
class WithdrawAndExitResult:
    """Stage 6 完整收口结果（汇总 withdraw / exit_gate / post_withdraw_sync / daily_commit）。"""

    outcome: TaskExecutionOutcome
    evidence_report: TaskEvidenceReport
    peer_reports: dict[str, TaskPipelineReport]
    withdraw_reason: WithdrawReason
    withdraw_called: bool
    withdraw_timed_out: bool
    exit_gate_fallback_used: bool
    degraded_reason_to_report: str | None
    degraded_stage_to_report: str
    degraded_exc_type: str
    degraded_snapshot_path: str | None


class WithdrawAndExitGateStage:
    """Stage 6: 幂等规范撤退四规则、退场强门禁、`post_withdraw_sync` 与日台账延迟落盘。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    async def run_withdraw(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        entry_result: EntryVerificationResult,
        draft: TaskExecutionDraft | None,
        recoverable_exc: Exception | None,
        session: PanelBatchSession | None,
        dry_run: bool,
        module_card: str,
        recorder: PipelineStageRecorder,
    ) -> WithdrawStageResult:
        desc = unit.descriptor
        task_id = desc.task_id
        recorder.notify("withdraw")
        withdraw_reason = self._runtime.resolve_withdraw_reason(
            task_ctx,
            dry_run=dry_run,
            entry_failed=not entry_result.verified,
            recoverable_error=recoverable_exc is not None,
            draft=draft,
        )
        withdraw_called = False
        withdraw_timed_out = False

        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)
        if not desc.leaves_clean_hud:
            recorder.record_timing(
                stage="withdraw",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="in_place_noop",
            )
            return WithdrawStageResult(withdraw_reason=withdraw_reason)

        # 规则 ①：首帧必检 check_clean_hud，已自动回主界面则零点击短路；
        # 若已检出小游戏纯黑渲染崩溃且具备自动重载恢复能力，直接短路至 exit_gate 触发重载，避免盲点黑屏画布。
        already_clean = False
        pre_withdraw_black_screen = False
        if self._runtime.config.enforce_hud_gates and task_ctx.ports is not None:
            already_clean, pre_withdraw_frame = (
                await self._runtime.capture_and_check_clean_hud(task_ctx)
            )
            if (
                not already_clean
                and task_ctx.safety is not None
                and callable(
                    getattr(task_ctx.safety, "try_recover_hud_gate_failure", None)
                )
                and detect_black_screen(pre_withdraw_frame.frame_bgr).is_black_screen
            ):
                pre_withdraw_black_screen = True

        if already_clean:
            recorder.record_timing(
                stage="withdraw",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="already_clean_hud_zero_click_short_circuit",
            )
            return WithdrawStageResult(withdraw_reason=withdraw_reason)

        if pre_withdraw_black_screen:
            recorder.record_timing(
                stage="withdraw",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="black_screen_short_circuit_to_exit_gate",
            )
            return WithdrawStageResult(withdraw_reason=withdraw_reason)

        # 规则 ②：自内向外分层幂等撤退，全程受外层硬中断保护
        withdraw_called = True
        withdraw_err: Exception | None = None
        try:
            maybe_wd = unit.withdraw(
                task_ctx,
                reason=withdraw_reason,
                session=session,
            )
            if inspect.isawaitable(maybe_wd):
                await maybe_wd
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            raise
        except Exception as exc:
            await self._runtime.maybe_trip_external_jump_breaker(
                task_ctx,
                exc,
                stage="withdraw",
                task_id=task_id,
                module_card=module_card,
            )
            withdraw_err = exc
            warn_msg = f"任务 {task_id} withdraw 异常({type(exc).__name__}): {exc}"
            recorder.add_warning(warn_msg)
            logger.warning(warn_msg, exc_info=True)

        t1 = task_ctx.now_ms()
        elapsed_s = max(0.0, (t1 - t0) / 1000.0)
        # 规则 ④：15s 软抢占/规范撤退超时告警预算
        if elapsed_s > self._runtime.config.withdraw_timeout_s:
            withdraw_timed_out = True
            timeout_msg = (
                f"任务 {task_id} 规范撤退耗时 {elapsed_s:.2f}s 超过预算 "
                f"{self._runtime.config.withdraw_timeout_s:.1f}s"
            )
            recorder.add_warning(timeout_msg)
            logger.warning(timeout_msg)

        recorder.record_timing(
            stage="withdraw",
            started_ms=t0,
            ended_ms=t1,
            status="failed" if withdraw_err is not None else "ok",
            detail=(
                str(withdraw_err)
                if withdraw_err is not None
                else f"reason={withdraw_reason.value}"
            ),
        )
        return WithdrawStageResult(
            withdraw_reason=withdraw_reason,
            withdraw_called=withdraw_called,
            withdraw_timed_out=withdraw_timed_out,
        )

    async def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        entry_result: EntryVerificationResult,
        draft: TaskExecutionDraft | None,
        recoverable_exc: Exception | None,
        judged: JudgeStageResult,
        session: PanelBatchSession | None,
        dry_run: bool,
        module_card: str,
        recorder: PipelineStageRecorder,
    ) -> WithdrawAndExitResult:
        desc = unit.descriptor
        task_id = desc.task_id

        wd_res = await self.run_withdraw(
            unit,
            task_ctx,
            entry_result=entry_result,
            draft=draft,
            recoverable_exc=recoverable_exc,
            session=session,
            dry_run=dry_run,
            module_card=module_card,
            recorder=recorder,
        )

        # 规则 ③：exit_gate 出场干净 HUD 强验真与二级升级兜底
        recorder.notify("exit_gate")
        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)

        outcome = judged.outcome
        evidence_report = judged.evidence_report
        peer_outcomes = judged.peer_outcomes
        peer_reports = judged.peer_reports
        pending_daily_commit = judged.pending_daily_commit
        pending_peer_daily_commits = judged.pending_peer_daily_commits
        degraded_reason_to_report = judged.degraded_reason_to_report
        degraded_stage_to_report = judged.degraded_stage_to_report
        degraded_exc_type = judged.degraded_exc_type
        degraded_snapshot_path = judged.degraded_snapshot_path

        exit_gate_fallback_used = False
        is_black_screen_recovery = False
        black_screen_pardoned = False

        if self._runtime.config.enforce_hud_gates and task_ctx.ports is not None:
            is_clean_after, after_frame = (
                await self._runtime.capture_and_check_clean_hud(task_ctx)
            )
            if not is_clean_after:
                gate_res = await self._runtime.ensure_clean_hud_with_gate(
                    task_ctx,
                    stage=f"exit_gate:{task_id}",
                    initial_frame=after_frame,
                )
                if gate_res.passed:
                    (
                        outcome,
                        evidence_report,
                        pending_daily_commit,
                        pending_peer_daily_commits,
                        degraded_reason_to_report,
                        degraded_stage_to_report,
                        degraded_snapshot_path,
                        exit_gate_fallback_used,
                        is_black_screen_recovery,
                        black_screen_pardoned,
                    ) = await self._handle_exit_gate_recovery(
                        task_id=task_id,
                        task_ctx=task_ctx,
                        entry_result=entry_result,
                        gate_res=gate_res,
                        after_frame=after_frame,
                        t0=t0,
                        outcome=outcome,
                        evidence_report=evidence_report,
                        peer_reports=peer_reports,
                        pending_daily_commit=pending_daily_commit,
                        pending_peer_daily_commits=pending_peer_daily_commits,
                        degraded_reason_to_report=degraded_reason_to_report,
                        degraded_stage_to_report=degraded_stage_to_report,
                        degraded_snapshot_path=degraded_snapshot_path,
                        recorder=recorder,
                    )
                else:
                    recorder.record_timing(
                        stage="exit_gate",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="circuit_breaker",
                        detail=gate_res.reason,
                    )
                    await self._runtime.trip_circuit_breaker(
                        task_ctx,
                        fault_code=gate_res.fault_code
                        or FaultCode.UNKNOWN_BLOCKING_MODAL,
                        reason=gate_res.reason
                        or f"任务 {task_id} 退场补跑 HudGate 仍失败",
                        stage=f"exit_gate:{task_id}",
                        frame=gate_res.last_frame or after_frame,
                    )
            else:
                recorder.record_timing(
                    stage="exit_gate",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="ok",
                    detail="clean_hud_verified",
                )
        else:
            recorder.record_timing(
                stage="exit_gate",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="no_ports",
            )

        # 规则 ④ 后半段：退回干净 HUD 后允许零点击增量/事实回写与延迟证据终裁
        (
            outcome,
            evidence_report,
            pending_daily_commit,
            degraded_reason_to_report,
            degraded_stage_to_report,
        ) = await self._run_post_withdraw_sync(
            unit=unit,
            task_ctx=task_ctx,
            entry_result=entry_result,
            recoverable_exc=recoverable_exc,
            withdraw_reason=wd_res.withdraw_reason,
            session=session,
            dry_run=dry_run,
            module_card=module_card,
            exit_gate_fallback_used=exit_gate_fallback_used,
            black_screen_pardoned=black_screen_pardoned,
            outcome=outcome,
            evidence_report=evidence_report,
            peer_outcomes=peer_outcomes,
            pending_daily_commit=pending_daily_commit,
            degraded_reason_to_report=degraded_reason_to_report,
            degraded_stage_to_report=degraded_stage_to_report,
            recorder=recorder,
        )

        # 仅在 withdraw + exit_gate 完整通过、未发生硬中断/熔断/兜底降级且最终仍为 DAILY 或持久化长冷却时落盘台账
        if not dry_run and not exit_gate_fallback_used:
            await self._commit_pending_daily_ledgers(
                task_ctx=task_ctx,
                outcome=outcome,
                peer_outcomes=peer_outcomes,
                pending_daily_commit=pending_daily_commit,
                pending_peer_daily_commits=pending_peer_daily_commits,
            )

        if (
            not is_black_screen_recovery
            and outcome.status is not TaskOutcomeStatus.DEGRADED
        ):
            self._runtime.consecutive_black_screen_retries.pop(
                (task_ctx.epoch, task_id), None
            )

        if degraded_reason_to_report is not None:
            await self._runtime.record_degraded(
                task_ctx,
                descriptor=desc,
                reason=degraded_reason_to_report,
                stage=degraded_stage_to_report,
                module_card=module_card,
                exception_type=degraded_exc_type,
                snapshot_path=degraded_snapshot_path,
            )

        return WithdrawAndExitResult(
            outcome=outcome,
            evidence_report=evidence_report,
            peer_reports=peer_reports,
            withdraw_reason=wd_res.withdraw_reason,
            withdraw_called=wd_res.withdraw_called,
            withdraw_timed_out=wd_res.withdraw_timed_out,
            exit_gate_fallback_used=exit_gate_fallback_used,
            degraded_reason_to_report=degraded_reason_to_report,
            degraded_stage_to_report=degraded_stage_to_report,
            degraded_exc_type=degraded_exc_type,
            degraded_snapshot_path=degraded_snapshot_path,
        )

    async def _handle_exit_gate_recovery(
        self,
        *,
        task_id: str,
        task_ctx: TaskExecutionContext,
        entry_result: EntryVerificationResult,
        gate_res: HudGateResult,
        after_frame: CapturedFrame,
        t0: int,
        outcome: TaskExecutionOutcome,
        evidence_report: TaskEvidenceReport,
        peer_reports: dict[str, TaskPipelineReport],
        pending_daily_commit: Callable[[], Any] | None,
        pending_peer_daily_commits: list[tuple[str, Callable[[], Any]]],
        degraded_reason_to_report: str | None,
        degraded_stage_to_report: str,
        degraded_snapshot_path: str | None,
        recorder: PipelineStageRecorder,
    ) -> tuple[
        TaskExecutionOutcome,
        TaskEvidenceReport,
        Callable[[], Any] | None,
        list[tuple[str, Callable[[], Any]]],
        str | None,
        str,
        str | None,
        bool,
        bool,
        bool,
    ]:
        exit_gate_fallback_used = False
        is_black_screen_recovery = False
        black_screen_pardoned = False
        black_screen_streak_exceeded = False
        black_screen_streak = 0

        if is_black_screen_reload_recovery(gate_res):
            is_black_screen_recovery = True
            streak_key = (task_ctx.epoch, task_id)
            retries_map = self._runtime.consecutive_black_screen_retries
            black_screen_streak = retries_map.get(streak_key, 0) + 1
            max_retries = self._runtime.config.max_consecutive_black_screen_retries
            if black_screen_streak <= max_retries:
                retries_map[streak_key] = black_screen_streak
                if outcome.status is TaskOutcomeStatus.DEGRADED:
                    black_screen_pardoned = True
                    degraded_reason_to_report = None
                    degraded_snapshot_path = None
                    pending_daily_commit = None
                    pending_peer_daily_commits = []
                    retry_wake_at_ms = task_ctx.now_ms() + int(
                        round(self._runtime.config.black_screen_retry_delay_s * 1000.0)
                    )
                    retry_wait_summary = (
                        "执行期间遭遇小游戏黑屏并已自动重载恢复"
                        f"（第 {black_screen_streak}/{max_retries} 次），稍后自动重试"
                    )
                    pardoned_peers = self._pardon_degraded_peers(
                        outcome.peer_outcomes,
                        peer_reports=peer_reports,
                        retry_wake_at_ms=retry_wake_at_ms,
                        retry_wait_summary=retry_wait_summary,
                    )
                    outcome = TaskExecutionOutcome.waiting_schedule(
                        wake_at_ms=retry_wake_at_ms,
                        persistent=False,
                        wait_summary=retry_wait_summary,
                        made_progress=outcome.made_progress,
                        event=outcome.event,
                        peer_outcomes=pardoned_peers,
                    )
                    evidence_report = TaskEvidenceReport(
                        entry_verified=entry_result.verified,
                        entry_target=entry_result.target_name,
                        action_evidences=evidence_report.action_evidences,
                        verified_noop=True,
                        verified_noop_reason=retry_wait_summary,
                    )
                    logger.info(
                        "任务 %s 执行期间遭遇小游戏黑屏并已自动重载恢复（第 %d/%d 次），豁免本次降级并安排稍后重试",
                        task_id,
                        black_screen_streak,
                        max_retries,
                    )
                    recorder.record_timing(
                        stage="exit_gate",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="ok",
                        detail="hud_gate_recovered_black_screen_reload_retry",
                    )
                else:
                    logger.info(
                        "任务 %s 退场阶段遭遇小游戏黑屏并已自动重载恢复（第 %d/%d 次，steps=%d），保留既有执行结果且不记任务降级",
                        task_id,
                        black_screen_streak,
                        max_retries,
                        gate_res.steps_taken,
                    )
                    recorder.record_timing(
                        stage="exit_gate",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="ok",
                        detail="hud_gate_recovered_black_screen_reload",
                    )
            else:
                black_screen_streak_exceeded = True
        elif is_external_system_popup_only(gate_res):
            action_names = ", ".join(a.action for a in gate_res.actions)
            logger.info(
                "任务 %s 退场主界面恰逢系统级突发弹窗（%s），HudGate 已安全收起（steps=%d），不记任务降级",
                task_id,
                action_names,
                gate_res.steps_taken,
            )
            recorder.record_timing(
                stage="exit_gate",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="ok",
                detail="hud_gate_dismissed_external_system_popup",
            )
        elif is_zero_click_hud_settled(gate_res):
            logger.info(
                "任务 %s 退场首帧处于过渡动画，HudGate 零点击防抖复检已确认干净主界面，不记任务降级",
                task_id,
            )
            recorder.record_timing(
                stage="exit_gate",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="ok",
                detail="hud_gate_zero_click_debounce_settled",
            )

        if (
            (not is_black_screen_recovery or black_screen_streak_exceeded)
            and not is_external_system_popup_only(gate_res)
            and not is_zero_click_hud_settled(gate_res)
        ):
            exit_gate_fallback_used = True
            exit_gate_dirty_snapshot = await self._runtime.capture_degraded_snapshot(
                task_ctx,
                stage=f"exit_gate:{task_id}",
                frame_bgr=getattr(after_frame, "frame_bgr", None),
            )
            if black_screen_streak_exceeded:
                warn_msg = (
                    f"任务 {task_id} 连续 {black_screen_streak} 次遭遇小游戏黑屏重载"
                    f"（超过自动重试上限 {self._runtime.config.max_consecutive_black_screen_retries}），"
                    "已告警并记本会话任务降级"
                )
            else:
                warn_msg = (
                    f"任务 {task_id} 撤退后未回到干净主界面，内核补跑 HudGate 收敛成功"
                    f"（steps={gate_res.steps_taken}），已告警并记本会话任务降级"
                )
            recorder.add_warning(warn_msg)
            logger.warning(warn_msg)
            resolved_snap = exit_gate_dirty_snapshot or degraded_snapshot_path
            degraded_snapshot_path = resolved_snap
            outcome = TaskExecutionOutcome(
                status=TaskOutcomeStatus.DEGRADED,
                finish_scope=None,
                made_progress=outcome.made_progress,
                error_reason=warn_msg,
                snapshot_path=resolved_snap,
                event=outcome.event,
                peer_outcomes=dict(outcome.peer_outcomes),
            )
            degraded_reason_to_report = warn_msg
            degraded_stage_to_report = "exit_gate"
            recorder.record_timing(
                stage="exit_gate",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="degraded",
                detail=(
                    "hud_gate_black_screen_retry_limit_exceeded"
                    if black_screen_streak_exceeded
                    else "hud_gate_fallback_recovered_and_degraded"
                ),
            )

        return (
            outcome,
            evidence_report,
            pending_daily_commit,
            pending_peer_daily_commits,
            degraded_reason_to_report,
            degraded_stage_to_report,
            degraded_snapshot_path,
            exit_gate_fallback_used,
            is_black_screen_recovery,
            black_screen_pardoned,
        )

    @staticmethod
    def _pardon_degraded_peers(
        peer_outcomes: dict[str, TaskExecutionOutcome],
        *,
        peer_reports: dict[str, TaskPipelineReport],
        retry_wake_at_ms: int,
        retry_wait_summary: str,
    ) -> dict[str, TaskExecutionOutcome]:
        pardoned_peers: dict[str, TaskExecutionOutcome] = {}
        for pid, p_out in peer_outcomes.items():
            if p_out.status is TaskOutcomeStatus.DEGRADED:
                p_retry = TaskExecutionOutcome.waiting_schedule(
                    wake_at_ms=retry_wake_at_ms,
                    persistent=False,
                    wait_summary=retry_wait_summary,
                    made_progress=p_out.made_progress,
                    event=p_out.event,
                )
                pardoned_peers[pid] = p_retry
                if pid in peer_reports:
                    prev_pr = peer_reports[pid]
                    peer_reports[pid] = TaskPipelineReport(
                        task_id=prev_pr.task_id,
                        outcome=p_retry,
                        evidence=TaskEvidenceReport(
                            entry_verified=prev_pr.evidence.entry_verified,
                            entry_target=prev_pr.evidence.entry_target,
                            action_evidences=prev_pr.evidence.action_evidences,
                            verified_noop=True,
                            verified_noop_reason=retry_wait_summary,
                        ),
                        stage_timings=prev_pr.stage_timings,
                        entry_result=prev_pr.entry_result,
                        dry_run=prev_pr.dry_run,
                        panel_group=prev_pr.panel_group,
                    )
            else:
                pardoned_peers[pid] = p_out
        return pardoned_peers

    async def _run_post_withdraw_sync(
        self,
        *,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        entry_result: EntryVerificationResult,
        recoverable_exc: Exception | None,
        withdraw_reason: WithdrawReason,
        session: PanelBatchSession | None,
        dry_run: bool,
        module_card: str,
        exit_gate_fallback_used: bool,
        black_screen_pardoned: bool,
        outcome: TaskExecutionOutcome,
        evidence_report: TaskEvidenceReport,
        peer_outcomes: dict[str, TaskExecutionOutcome],
        pending_daily_commit: Callable[[], Any] | None,
        degraded_reason_to_report: str | None,
        degraded_stage_to_report: str,
        recorder: PipelineStageRecorder,
    ) -> tuple[
        TaskExecutionOutcome,
        TaskEvidenceReport,
        Callable[[], Any] | None,
        str | None,
        str,
    ]:
        desc = unit.descriptor
        task_id = desc.task_id
        post_sync_fn = getattr(unit, "post_withdraw_sync", None)
        if not callable(post_sync_fn) or dry_run:
            return (
                outcome,
                evidence_report,
                pending_daily_commit,
                degraded_reason_to_report,
                degraded_stage_to_report,
            )

        self._runtime.raise_if_hard_interrupted(task_ctx)
        try:
            maybe_sync = post_sync_fn(
                task_ctx,
                reason=withdraw_reason,
                session=session,
            )
            post_sync_result = (
                await maybe_sync if inspect.isawaitable(maybe_sync) else maybe_sync
            )
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            raise
        except Exception as exc:
            await self._runtime.maybe_trip_external_jump_breaker(
                task_ctx,
                exc,
                stage="post_withdraw_sync",
                task_id=task_id,
                module_card=module_card,
            )
            post_sync_result = None
            warn_msg = f"任务 {task_id} post_withdraw_sync 异常: {exc}"
            recorder.add_warning(warn_msg)
            logger.warning(warn_msg, exc_info=True)

        if (
            isinstance(post_sync_result, TaskExecutionDraft)
            and recoverable_exc is None
            and entry_result.verified
            and not exit_gate_fallback_used
            and not black_screen_pardoned
            and outcome.status is not TaskOutcomeStatus.DEGRADED
        ):
            post_outcome, post_evidence, post_should_commit_daily = judge_task_draft(
                desc,
                entry_result,
                post_sync_result,
                max_consecutive_no_change=self._runtime.config.max_consecutive_no_change,
            )
            if peer_outcomes:
                post_outcome = TaskExecutionOutcome(
                    status=post_outcome.status,
                    finish_scope=post_outcome.finish_scope,
                    made_progress=post_outcome.made_progress,
                    wake_at_ms=post_outcome.wake_at_ms,
                    persistent_schedule=post_outcome.persistent_schedule,
                    wait_summary=post_outcome.wait_summary,
                    error_reason=post_outcome.error_reason,
                    event=post_outcome.event,
                    resume_context=copy.deepcopy(post_outcome.resume_context),
                    peer_outcomes=peer_outcomes,
                )
            outcome = post_outcome
            evidence_report = post_evidence
            if (
                post_should_commit_daily
                and post_sync_result.daily_commit_fn is not None
            ):
                pending_daily_commit = post_sync_result.daily_commit_fn
            elif not post_should_commit_daily:
                pending_daily_commit = None

            if outcome.status is TaskOutcomeStatus.DEGRADED:
                degraded_reason_to_report = (
                    outcome.error_reason or "退场复采证据裁决降级"
                )
                degraded_stage_to_report = "post_withdraw_sync"

        return (
            outcome,
            evidence_report,
            pending_daily_commit,
            degraded_reason_to_report,
            degraded_stage_to_report,
        )

    async def _commit_pending_daily_ledgers(
        self,
        *,
        task_ctx: TaskExecutionContext,
        outcome: TaskExecutionOutcome,
        peer_outcomes: dict[str, TaskExecutionOutcome],
        pending_daily_commit: Callable[[], Any] | None,
        pending_peer_daily_commits: list[tuple[str, Callable[[], Any]]],
    ) -> None:
        self._runtime.raise_if_hard_interrupted(task_ctx)
        can_commit_primary = outcome.finish_scope is FinishScope.DAILY or (
            outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
            and outcome.persistent_schedule
        )
        if (
            pending_daily_commit is not None
            and can_commit_primary
            and outcome.status is not TaskOutcomeStatus.DEGRADED
        ):
            maybe_commit = pending_daily_commit()
            if inspect.isawaitable(maybe_commit):
                await maybe_commit
        for pid, p_commit_fn in pending_peer_daily_commits:
            p_out = peer_outcomes.get(pid)
            can_commit_peer = p_out is not None and (
                p_out.finish_scope is FinishScope.DAILY
                or (
                    p_out.status is TaskOutcomeStatus.WAITING_SCHEDULE
                    and p_out.persistent_schedule
                )
            )
            if (
                can_commit_peer
                and p_out is not None
                and p_out.status is not TaskOutcomeStatus.DEGRADED
            ):
                maybe_p_commit = p_commit_fn()
                if inspect.isawaitable(maybe_p_commit):
                    await maybe_p_commit


__all__ = [
    "WithdrawAndExitGateStage",
    "WithdrawAndExitResult",
    "WithdrawStageResult",
]
