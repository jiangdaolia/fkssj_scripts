"""任务管线执行器 L1：六大阶段可独立测试协作者（ADR-0014 / Spec #364）。

六阶段职责边界：
1. `PreflightStage`：纯内存资格评估与硬前置事实校验（零截帧、零点击）；
2. `EntryGateStage`：入场干净 HUD 强门禁与内置前置事实零点击自动补齐；
3. `EnterStage`：离场进场导航与目标界面正交验真（原地任务自动 no-op）；
4. `ExecuteStage`：主体动作循环与证据草稿采集（进场失败/dry_run 短路）；
5. `JudgeStage`：主任务与同面板兄弟三档正交证据硬裁决与首现场脱敏留证；
6. `WithdrawAndExitGateStage`：幂等规范撤退四规则、退场强门禁（含黑屏重载豁免与外部弹窗白名单）、
   `post_withdraw_sync` 延迟终裁与日台账延迟落盘。
"""

from __future__ import annotations

import copy
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    EntryVerificationResult,
    FinishScope,
    StageTiming,
    TaskDescriptor,
    TaskEligibilityStatus,
    TaskEvidenceReport,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskPipelineReport,
    WithdrawReason,
)
from backend.engine.core.executor_judging import (
    PanelBatchSession,
    TaskPipelineConfig,
    judge_task_draft,
)
from backend.vision.hud_gate import FaultCode, HudGateResult
from backend.vision.ports import CapturedFrame

# 与 TaskPipelineExecutor 共享权威 logger 名称，确保既有日志监控与测试断言 100% 兼容
logger = logging.getLogger("backend.engine.core.executor")


class PipelineRuntimePort(Protocol):
    """六阶段协作者依赖的底层门禁、中断与降级原语端口（由 `TaskPipelineExecutor` 实现）。"""

    config: TaskPipelineConfig

    @property
    def consecutive_black_screen_retries(self) -> dict[tuple[str, str], int]: ...

    def raise_if_hard_interrupted(self, ctx: TaskExecutionContext) -> None: ...

    async def capture_and_check_clean_hud(
        self, ctx: TaskExecutionContext
    ) -> tuple[bool, CapturedFrame]: ...

    async def ensure_clean_hud_with_gate(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult: ...

    async def trip_circuit_breaker(
        self,
        ctx: TaskExecutionContext,
        *,
        fault_code: FaultCode | str,
        reason: str,
        stage: str,
        frame: CapturedFrame | None = None,
        frame_bgr: Any = None,
        module: str = "登录与连接",
        title: str | None = None,
    ) -> None: ...

    async def maybe_trip_external_jump_breaker(
        self,
        ctx: TaskExecutionContext,
        exc: BaseException,
        *,
        stage: str,
        task_id: str,
        module_card: str = "",
    ) -> None: ...

    async def capture_degraded_snapshot(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        frame_bgr: Any = None,
    ) -> str | None: ...

    async def record_degraded(
        self,
        ctx: TaskExecutionContext,
        *,
        descriptor: TaskDescriptor,
        reason: str,
        stage: str,
        module_card: str = "",
        exception_type: str = "",
        frame_bgr: Any = None,
        snapshot_path: str | None = None,
    ) -> None: ...

    def resolve_withdraw_reason(
        self,
        ctx: TaskExecutionContext,
        *,
        dry_run: bool,
        entry_failed: bool,
        recoverable_error: bool,
        draft: TaskExecutionDraft | None,
    ) -> WithdrawReason: ...


@dataclass
class PipelineStageRecorder:
    """单次任务管线执行的阶段观察器、耗时明细与告警收集器。"""

    stage_observer: Callable[[str], None] | None = None
    timings: list[StageTiming] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def notify(self, stage_name: str) -> None:
        if self.stage_observer is not None:
            self.stage_observer(stage_name)

    def record_timing(
        self,
        *,
        stage: str,
        started_ms: int,
        ended_ms: int,
        status: str,
        detail: str = "",
    ) -> None:
        self.timings.append(
            StageTiming(
                stage=stage,
                started_at_ms=started_ms,
                ended_at_ms=ended_ms,
                duration_ms=max(0, ended_ms - started_ms),
                status=status,
                detail=detail,
            )
        )

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)


@dataclass(frozen=True)
class EnterStageResult:
    """Stage 3 `enter` 阶段结构化输出。"""

    entry_result: EntryVerificationResult
    recoverable_exc: Exception | None = None
    recoverable_stage: str = ""


@dataclass(frozen=True)
class ExecuteStageResult:
    """Stage 4 `execute` 阶段结构化输出。"""

    draft: TaskExecutionDraft | None
    recoverable_exc: Exception | None = None
    recoverable_stage: str = ""


@dataclass
class JudgeStageResult:
    """Stage 5 `judge` 阶段结构化输出（承载待 Stage 6 收口后的延迟提交与降级元数据）。"""

    outcome: TaskExecutionOutcome
    evidence_report: TaskEvidenceReport
    peer_outcomes: dict[str, TaskExecutionOutcome] = field(default_factory=dict)
    peer_reports: dict[str, TaskPipelineReport] = field(default_factory=dict)
    pending_daily_commit: Callable[[], Any] | None = None
    pending_peer_daily_commits: list[tuple[str, Callable[[], Any]]] = field(
        default_factory=list
    )
    degraded_reason_to_report: str | None = None
    degraded_stage_to_report: str = "judge"
    degraded_exc_type: str = ""
    degraded_snapshot_path: str | None = None


class PreflightStage:
    """Stage 1: 纯内存资格评估与硬前置事实检查（零截帧、零点击）。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        skip_preflight: bool,
        auto_fulfill_builtin_facts: bool,
        dry_run: bool,
        recorder: PipelineStageRecorder,
    ) -> TaskPipelineReport | None:
        desc = unit.descriptor
        task_id = desc.task_id
        recorder.notify("preflight")
        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)

        if not skip_preflight:
            elig = unit.evaluate_eligibility(task_ctx.to_eligibility_view())
            if elig.status is not TaskEligibilityStatus.RUNNABLE:
                t1 = task_ctx.now_ms()
                recorder.record_timing(
                    stage="preflight",
                    started_ms=t0,
                    ended_ms=t1,
                    status="skipped",
                    detail=f"{elig.status.value}: {elig.reason}",
                )
                if elig.status is TaskEligibilityStatus.WAITING_SCHEDULE:
                    pre_outcome = TaskExecutionOutcome.waiting_schedule(
                        wake_at_ms=int(elig.wake_at_ms or t1),
                        persistent=elig.persistent_schedule,
                        wait_summary=elig.reason,
                    )
                elif elig.status is TaskEligibilityStatus.FINISHED_DAILY:
                    pre_outcome = TaskExecutionOutcome.completed(
                        finish_scope=FinishScope.DAILY,
                        made_progress=False,
                    )
                else:
                    pre_outcome = TaskExecutionOutcome.completed(
                        finish_scope=FinishScope.CYCLE,
                        made_progress=False,
                    )
                return TaskPipelineReport(
                    task_id=task_id,
                    outcome=pre_outcome,
                    evidence=TaskEvidenceReport(
                        entry_verified=False,
                        verified_noop=True,
                        verified_noop_reason=elig.reason or elig.status.value,
                    ),
                    stage_timings=tuple(recorder.timings),
                    dry_run=bool(dry_run),
                    panel_group=desc.panel_group,
                )

            missing_hard_facts = self._find_missing_hard_facts(
                desc,
                task_ctx,
                auto_fulfill_builtin_facts=auto_fulfill_builtin_facts,
            )
            if missing_hard_facts:
                t1 = task_ctx.now_ms()
                detail = f"missing_required_facts: {', '.join(missing_hard_facts)}"
                recorder.record_timing(
                    stage="preflight",
                    started_ms=t0,
                    ended_ms=t1,
                    status="blocked",
                    detail=detail,
                )
                return TaskPipelineReport(
                    task_id=task_id,
                    outcome=TaskExecutionOutcome.waiting_fact(
                        made_progress=False,
                        wait_summary=f"缺失必需硬前置事实: {', '.join(missing_hard_facts)}",
                    ),
                    evidence=TaskEvidenceReport(
                        entry_verified=False,
                        verified_noop=True,
                        verified_noop_reason=detail,
                    ),
                    stage_timings=tuple(recorder.timings),
                    dry_run=bool(dry_run),
                    panel_group=desc.panel_group,
                )

        recorder.record_timing(
            stage="preflight",
            started_ms=t0,
            ended_ms=task_ctx.now_ms(),
            status="ok",
            detail="skipped_by_caller" if skip_preflight else "runnable",
        )
        return None

    @staticmethod
    def _find_missing_hard_facts(
        desc: TaskDescriptor,
        task_ctx: TaskExecutionContext,
        *,
        auto_fulfill_builtin_facts: bool,
    ) -> list[str]:
        if task_ctx.fact_store is None or not desc.requires_facts:
            return []
        is_fresh_fn = getattr(task_ctx.fact_store, "is_fresh", None)
        if not callable(is_fresh_fn):
            return []
        get_prov_fn = getattr(task_ctx.fact_store, "get_provider_for_fact", None)
        missing: list[str] = []
        for req in desc.requires_facts:
            if not req.hard:
                continue
            if is_fresh_fn(
                req.fact_key,
                now_ms=task_ctx.now_ms(),
                day_key=task_ctx.day_key,
            ):
                continue
            has_builtin = callable(get_prov_fn) and (
                get_prov_fn(req.fact_key) is not None
            )
            if auto_fulfill_builtin_facts and has_builtin:
                continue
            missing.append(req.fact_key)
        return missing


class EntryGateStage:
    """Stage 2: 内核强制干净 HUD 入场门禁与零点击内置前置事实补齐。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    async def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        session: PanelBatchSession | None,
        auto_fulfill_builtin_facts: bool,
        recorder: PipelineStageRecorder,
    ) -> CapturedFrame | None:
        desc = unit.descriptor
        task_id = desc.task_id
        recorder.notify("entry_gate")
        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)

        entry_clean_frame: CapturedFrame | None = None
        enforced = bool(
            self._runtime.config.enforce_hud_gates and task_ctx.ports is not None
        )
        if enforced:
            is_clean, frame = await self._runtime.capture_and_check_clean_hud(task_ctx)
            if not is_clean:
                gate_res = await self._runtime.ensure_clean_hud_with_gate(
                    task_ctx,
                    stage=f"entry_gate:{task_id}",
                    initial_frame=frame,
                )
                if not gate_res.passed:
                    recorder.record_timing(
                        stage="entry_gate",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="circuit_breaker",
                        detail=gate_res.reason,
                    )
                    await self._runtime.trip_circuit_breaker(
                        task_ctx,
                        fault_code=gate_res.fault_code
                        or FaultCode.UNKNOWN_BLOCKING_MODAL,
                        reason=gate_res.reason or f"任务 {task_id} 入场干净 HUD 门禁失败",
                        stage=f"entry_gate:{task_id}",
                        frame=gate_res.last_frame or frame,
                    )
                entry_clean_frame = gate_res.last_frame or frame
            else:
                entry_clean_frame = frame

        if session is not None and entry_clean_frame is not None:
            session.shared_state["entry_clean_frame"] = entry_clean_frame

        recorder.record_timing(
            stage="entry_gate",
            started_ms=t0,
            ended_ms=task_ctx.now_ms(),
            status="ok" if enforced else "skipped",
            detail="clean_hud_verified" if enforced else "no_ports",
        )

        # 复用 entry_gate 干净主界面帧按需自动补齐内置前置事实（零点击、零多余截帧）
        if (
            auto_fulfill_builtin_facts
            and task_ctx.fact_store is not None
            and desc.requires_facts
        ):
            ensure_fn = getattr(task_ctx.fact_store, "ensure_fact", None)
            get_prov_fn = getattr(task_ctx.fact_store, "get_provider_for_fact", None)
            is_fresh_fn = getattr(task_ctx.fact_store, "is_fresh", None)
            if callable(ensure_fn) and callable(get_prov_fn) and callable(is_fresh_fn):
                for req in desc.requires_facts:
                    if (
                        not is_fresh_fn(
                            req.fact_key,
                            now_ms=task_ctx.now_ms(),
                            day_key=task_ctx.day_key,
                        )
                        and get_prov_fn(req.fact_key) is not None
                    ):
                        await ensure_fn(
                            req.fact_key,
                            task_ctx,
                            hud_frame=entry_clean_frame,
                        )

        return entry_clean_frame


class EnterStage:
    """Stage 3: 离场进场导航与目标界面正交验真（原地任务自动 no-op）。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    async def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        session: PanelBatchSession | None,
        module_card: str,
        recorder: PipelineStageRecorder,
    ) -> EnterStageResult:
        desc = unit.descriptor
        task_id = desc.task_id
        recorder.notify("enter")
        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)

        if not desc.leaves_clean_hud:
            entry_result = EntryVerificationResult.in_place(target_name=task_id)
            recorder.record_timing(
                stage="enter",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="in_place_noop",
            )
            return EnterStageResult(entry_result=entry_result)

        recoverable_exc: Exception | None = None
        recoverable_stage = ""
        try:
            raw_entry = unit.enter(task_ctx, session=session)
            entry_result = (
                await raw_entry if inspect.isawaitable(raw_entry) else raw_entry
            )
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            # 外层硬中断 / 熔断 / 禁区误点：直接穿透，绝不触发 withdraw
            raise
        except Exception as exc:
            await self._runtime.maybe_trip_external_jump_breaker(
                task_ctx,
                exc,
                stage="enter",
                task_id=task_id,
                module_card=module_card,
            )
            recoverable_exc = exc
            recoverable_stage = "enter"
            entry_result = EntryVerificationResult.failed(
                str(exc) or type(exc).__name__,
                target_name=desc.display_name,
            )

        recorder.record_timing(
            stage="enter",
            started_ms=t0,
            ended_ms=task_ctx.now_ms(),
            status="ok" if entry_result.verified else "failed",
            detail=(
                entry_result.target_name
                if entry_result.verified
                else entry_result.reason
            ),
        )
        return EnterStageResult(
            entry_result=entry_result,
            recoverable_exc=recoverable_exc,
            recoverable_stage=recoverable_stage,
        )


class ExecuteStage:
    """Stage 4: 主体动作循环与证据采集（进场失败绝不执行；dry_run 零点击短路）。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    async def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        entry_result: EntryVerificationResult,
        session: PanelBatchSession | None,
        dry_run: bool,
        prior_recoverable_exc: Exception | None,
        prior_recoverable_stage: str,
        module_card: str,
        recorder: PipelineStageRecorder,
    ) -> ExecuteStageResult:
        task_id = unit.descriptor.task_id
        recorder.notify("execute")
        t0 = task_ctx.now_ms()
        self._runtime.raise_if_hard_interrupted(task_ctx)

        if prior_recoverable_exc is not None or not entry_result.verified:
            recorder.record_timing(
                stage="execute",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="entry_verification_failed",
            )
            return ExecuteStageResult(
                draft=None,
                recoverable_exc=prior_recoverable_exc,
                recoverable_stage=prior_recoverable_stage,
            )

        if dry_run:
            draft = TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 仅验真进场与规范撤退，零业务点击",
            )
            recorder.record_timing(
                stage="execute",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="skipped",
                detail="dry_run",
            )
            return ExecuteStageResult(draft=draft)

        recoverable_exc: Exception | None = None
        recoverable_stage = ""
        draft_result: TaskExecutionDraft | None = None
        try:
            raw_draft = unit.execute(task_ctx, entry=entry_result, session=session)
            draft_result = (
                await raw_draft if inspect.isawaitable(raw_draft) else raw_draft
            )
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            # 外层硬中断红线：零点击穿透，绝不触发 withdraw
            raise
        except Exception as exc:
            await self._runtime.maybe_trip_external_jump_breaker(
                task_ctx,
                exc,
                stage="execute",
                task_id=task_id,
                module_card=module_card,
            )
            recoverable_exc = exc
            recoverable_stage = "execute"
            draft_result = None
            logger.warning(
                "Task execution degraded (task_id=%s stage=%s account_id=%s): %s",
                task_id,
                recoverable_stage,
                task_ctx.account_id,
                exc,
                exc_info=True,
            )

        recorder.record_timing(
            stage="execute",
            started_ms=t0,
            ended_ms=task_ctx.now_ms(),
            status="ok" if recoverable_exc is None else "failed",
            detail=(
                ""
                if recoverable_exc is None
                else (str(recoverable_exc) or type(recoverable_exc).__name__)
            ),
        )
        return ExecuteStageResult(
            draft=draft_result,
            recoverable_exc=recoverable_exc,
            recoverable_stage=recoverable_stage,
        )


class JudgeStage:
    """Stage 5: 三档正交证据硬裁决、首现场留证与同面板兄弟独立裁决。"""

    def __init__(self, runtime: PipelineRuntimePort) -> None:
        self._runtime = runtime

    async def run(
        self,
        unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
        *,
        entry_result: EntryVerificationResult,
        draft: TaskExecutionDraft | None,
        recoverable_exc: Exception | None,
        recoverable_stage: str,
        active_peers: Sequence[AutonomousTaskUnit],
        dry_run: bool,
        module_card: str,
        recorder: PipelineStageRecorder,
    ) -> JudgeStageResult:
        desc = unit.descriptor
        task_id = desc.task_id
        recorder.notify("judge")
        t0 = task_ctx.now_ms()

        if recoverable_exc is not None:
            err_msg = str(recoverable_exc) or type(recoverable_exc).__name__
            degraded_snapshot_path = await self._runtime.capture_degraded_snapshot(
                task_ctx,
                stage=f"{recoverable_stage}:{task_id}",
            )
            outcome = TaskExecutionOutcome.degraded(
                err_msg,
                snapshot_path=degraded_snapshot_path,
            )
            evidence_report = TaskEvidenceReport(
                entry_verified=entry_result.verified,
                entry_target=entry_result.target_name,
                judge_notes=(f"阶段 {recoverable_stage} 发生可恢复异常: {err_msg}",),
            )
            recorder.record_timing(
                stage="judge",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="degraded",
                detail=err_msg,
            )
            return JudgeStageResult(
                outcome=outcome,
                evidence_report=evidence_report,
                degraded_reason_to_report=err_msg,
                degraded_stage_to_report=recoverable_stage,
                degraded_exc_type=type(recoverable_exc).__name__,
                degraded_snapshot_path=degraded_snapshot_path,
            )

        if not entry_result.verified:
            err_msg = (
                entry_result.reason or f"任务 {task_id} 目标界面进场正交验真失败"
            )
            degraded_snapshot_path = await self._runtime.capture_degraded_snapshot(
                task_ctx,
                stage=f"enter:{task_id}",
            )
            outcome = TaskExecutionOutcome.degraded(
                err_msg,
                snapshot_path=degraded_snapshot_path,
            )
            evidence_report = TaskEvidenceReport(
                entry_verified=False,
                entry_target=entry_result.target_name,
                judge_notes=(err_msg,),
            )
            recorder.record_timing(
                stage="judge",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="degraded",
                detail=err_msg,
            )
            return JudgeStageResult(
                outcome=outcome,
                evidence_report=evidence_report,
                degraded_reason_to_report=err_msg,
                degraded_stage_to_report="enter",
                degraded_snapshot_path=degraded_snapshot_path,
            )

        assert draft is not None
        outcome, evidence_report, should_commit_daily = judge_task_draft(
            desc,
            entry_result,
            draft,
            max_consecutive_no_change=self._runtime.config.max_consecutive_no_change,
        )
        pending_daily_commit: Callable[[], Any] | None = None
        if should_commit_daily and draft.daily_commit_fn is not None and not dry_run:
            # 严格延后至 Stage 6 withdraw + exit_gate 完整通过且未降级/熔断后才落盘
            pending_daily_commit = draft.daily_commit_fn

        degraded_reason_to_report: str | None = None
        degraded_stage_to_report = "judge"
        degraded_snapshot_path: str | None = None
        if outcome.status is TaskOutcomeStatus.DEGRADED:
            degraded_reason_to_report = outcome.error_reason or "证据裁决降级"
            if outcome.snapshot_path is None:
                degraded_snapshot_path = await self._runtime.capture_degraded_snapshot(
                    task_ctx,
                    stage=f"judge:{task_id}",
                )
                if degraded_snapshot_path is not None:
                    outcome = TaskExecutionOutcome.degraded(
                        degraded_reason_to_report,
                        made_progress=outcome.made_progress,
                        snapshot_path=degraded_snapshot_path,
                        event=outcome.event,
                        peer_outcomes=outcome.peer_outcomes,
                    )
            else:
                degraded_snapshot_path = outcome.snapshot_path

        peer_outcomes, peer_reports, pending_peer_daily_commits = (
            await self._judge_peers(
                desc=desc,
                task_ctx=task_ctx,
                entry_result=entry_result,
                draft=draft,
                active_peers=active_peers,
                dry_run=dry_run,
                module_card=module_card,
            )
        )

        if peer_outcomes:
            outcome = TaskExecutionOutcome(
                status=outcome.status,
                finish_scope=outcome.finish_scope,
                made_progress=outcome.made_progress,
                wake_at_ms=outcome.wake_at_ms,
                persistent_schedule=outcome.persistent_schedule,
                wait_summary=outcome.wait_summary,
                error_reason=outcome.error_reason,
                event=outcome.event,
                resume_context=copy.deepcopy(outcome.resume_context),
                peer_outcomes=peer_outcomes,
            )

        recorder.record_timing(
            stage="judge",
            started_ms=t0,
            ended_ms=task_ctx.now_ms(),
            status="degraded" if outcome.status is TaskOutcomeStatus.DEGRADED else "ok",
            detail="; ".join(evidence_report.judge_notes),
        )
        return JudgeStageResult(
            outcome=outcome,
            evidence_report=evidence_report,
            peer_outcomes=peer_outcomes,
            peer_reports=peer_reports,
            pending_daily_commit=pending_daily_commit,
            pending_peer_daily_commits=pending_peer_daily_commits,
            degraded_reason_to_report=degraded_reason_to_report,
            degraded_stage_to_report=degraded_stage_to_report,
            degraded_snapshot_path=degraded_snapshot_path,
        )

    async def _judge_peers(
        self,
        *,
        desc: TaskDescriptor,
        task_ctx: TaskExecutionContext,
        entry_result: EntryVerificationResult,
        draft: TaskExecutionDraft,
        active_peers: Sequence[AutonomousTaskUnit],
        dry_run: bool,
        module_card: str,
    ) -> tuple[
        dict[str, TaskExecutionOutcome],
        dict[str, TaskPipelineReport],
        list[tuple[str, Callable[[], Any]]],
    ]:
        peer_outcomes: dict[str, TaskExecutionOutcome] = {}
        peer_reports: dict[str, TaskPipelineReport] = {}
        pending_peer_daily_commits: list[tuple[str, Callable[[], Any]]] = []

        # 同 panel_group 兄弟任务逐个独立走 judge 裁决（单个兄弟假阳性不影响其他兄弟）
        for peer in active_peers:
            pid = peer.descriptor.task_id
            if pid not in draft.peer_drafts:
                continue
            peer_draft = draft.peer_drafts[pid]
            p_outcome, p_evidence, p_commit = judge_task_draft(
                peer.descriptor,
                entry_result,
                peer_draft,
                max_consecutive_no_change=self._runtime.config.max_consecutive_no_change,
            )
            if p_commit and peer_draft.daily_commit_fn is not None and not dry_run:
                pending_peer_daily_commits.append((pid, peer_draft.daily_commit_fn))
            if p_outcome.status is TaskOutcomeStatus.DEGRADED:
                await self._runtime.record_degraded(
                    task_ctx,
                    descriptor=peer.descriptor,
                    reason=p_outcome.error_reason or "兄弟任务证据裁决降级",
                    stage="judge",
                    module_card=module_card,
                )
            peer_outcomes[pid] = p_outcome
            peer_reports[pid] = TaskPipelineReport(
                task_id=pid,
                outcome=p_outcome,
                evidence=p_evidence,
                entry_result=entry_result,
                dry_run=bool(dry_run),
                panel_group=desc.panel_group,
            )

        # 同模块非 panel_group 兄弟任务的纯定时重排联动（如货轮清空后立即唤醒同模块修船任务）
        mod_prefix = f"{desc.task_id.split(':', 1)[0]}:" if ":" in desc.task_id else ""
        if mod_prefix and draft.peer_drafts:
            for pid, peer_draft in draft.peer_drafts.items():
                if pid in peer_outcomes or pid == desc.task_id:
                    continue
                if not str(pid).startswith(mod_prefix):
                    continue
                if (
                    peer_draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
                    and peer_draft.wake_at_ms is not None
                ):
                    peer_outcomes[pid] = TaskExecutionOutcome.waiting_schedule(
                        peer_draft.wake_at_ms,
                        persistent=peer_draft.persistent_schedule,
                        wait_summary=peer_draft.wait_summary,
                        made_progress=False,
                    )

        return peer_outcomes, peer_reports, pending_peer_daily_commits



__all__ = [
    "EnterStage",
    "EnterStageResult",
    "EntryGateStage",
    "ExecuteStage",
    "ExecuteStageResult",
    "JudgeStage",
    "JudgeStageResult",
    "PipelineRuntimePort",
    "PipelineStageRecorder",
    "PreflightStage",
]
