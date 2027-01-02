"""一等自治任务单元六阶段强制门禁执行器与三档正交证据裁决引擎（ADR-0014 / Spec #364）。

六阶段强制管线（各阶段由 `executor_stages.py` 独立协作者承载）：
    preflight -> entry_gate -> enter -> execute -> judge -> withdraw + exit_gate

核心安全与裁决红线：
1. 外层硬中断（人工退让、手动暂停、停止托管、急停、跨出托管窗）零额外点击直接穿透，绝不调用 withdraw；
2. 内层软抢占、单任务暂停、配置热关闭与可恢复异常必经幂等规范撤退四规则与出场干净 HUD 强验真；
3. 进场正交验真失败严禁进入 execute，直转 withdraw 并记入本会话任务降级；
4. 三档正交证据硬裁决杜绝无正向证据标 daily 与无状态跃迁标 made_progress=True。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Sequence

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskPipelineReport,
    WithdrawReason,
)
from backend.engine.core.executor_judging import (
    DEFAULT_BLACK_SCREEN_RETRY_DELAY_S,
    DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES,
    DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
    DEFAULT_WITHDRAW_TIMEOUT_S,
    PanelBatchSession,
    TaskPipelineConfig,
    judge_task_draft,
)
from backend.engine.core.executor_stages import (
    EnterStage,
    EntryGateStage,
    ExecuteStage,
    JudgeStage,
    PipelineStageRecorder,
    PreflightStage,
)
from backend.engine.core.executor_withdraw_stage import WithdrawAndExitGateStage
from backend.engine.rewarded_ad_ledger import extract_external_jump_fault
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
)
from backend.vision.hud_gate import FaultCode, HudGate, HudGateResult
from backend.vision.ports import CapturedFrame, OperationInterruptedError

logger = logging.getLogger(__name__)


class TaskPipelineExecutor:
    """调度器与单任务独立运行器共用的六阶段强制门禁执行引擎（ADR-0014）。"""

    def __init__(
        self,
        *,
        config: TaskPipelineConfig | None = None,
        hud_gate_factory: Callable[[TaskExecutionContext], HudGate] | None = None,
        preempt_reason_fn: Callable[[TaskExecutionContext], WithdrawReason | None]
        | None = None,
    ) -> None:
        self.config = config if config is not None else TaskPipelineConfig()
        self._hud_gate_factory = hud_gate_factory
        self._preempt_reason_fn = preempt_reason_fn
        self._consecutive_black_screen_retries: dict[tuple[str, str], int] = {}

        # 六阶段正交协作者（显式组合）
        self.preflight_stage = PreflightStage(self)
        self.entry_gate_stage = EntryGateStage(self)
        self.enter_stage = EnterStage(self)
        self.execute_stage = ExecuteStage(self)
        self.judge_stage = JudgeStage(self)
        self.withdraw_exit_stage = WithdrawAndExitGateStage(self)

    @property
    def consecutive_black_screen_retries(self) -> dict[tuple[str, str], int]:
        return self._consecutive_black_screen_retries

    # ------------------------------------------------------------------
    # Interrupt, HudGate & Degradation Runtime Primitives (PipelineRuntimePort)
    # ------------------------------------------------------------------

    def _check_hard_interrupt(self, ctx: TaskExecutionContext) -> str | None:
        if ctx.safety is not None:
            return ctx.safety.check_interrupt()
        if ctx.ports is not None:
            monitor = ctx.ports.activity_monitor
            if monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = monitor.poll_interrupt()
            if ev is not None:
                return ev.kind
        return None

    def raise_if_hard_interrupted(self, ctx: TaskExecutionContext) -> None:
        reason = self._check_hard_interrupt(ctx)
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    async def _run_sync(
        self,
        ctx: TaskExecutionContext,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        is_virtual = bool(
            ctx.ports is not None and getattr(ctx.ports.clock, "is_virtual", False)
        )
        if is_virtual or ctx.ports is None:
            return fn(*args, **kwargs)
        return await asyncio.to_thread(fn, *args, **kwargs)

    def _get_hud_gate(self, ctx: TaskExecutionContext) -> HudGate:
        if (
            ctx.safety is not None
            and getattr(ctx.safety, "hud_gate", None) is not None
        ):
            return ctx.safety.hud_gate
        if self._hud_gate_factory is not None:
            return self._hud_gate_factory(ctx)
        assert ctx.ports is not None
        return HudGate(
            ctx.ports, interrupt_check=lambda: self._check_hard_interrupt(ctx)
        )

    async def capture_and_check_clean_hud(
        self,
        ctx: TaskExecutionContext,
    ) -> tuple[bool, CapturedFrame]:
        """无点击检测当前帧是否已处于干净主界面（四锚点命中 + 无红返回 + 无缺货模态 + 无强制引导）。"""
        self.raise_if_hard_interrupted(ctx)
        assert ctx.ports is not None
        frame = await self._run_sync(ctx, ctx.ports.window.capture_frame)
        self.raise_if_hard_interrupted(ctx)

        gate = self._get_hud_gate(ctx)
        tutorial_reason = await self._run_sync(ctx, gate.detect_forced_tutorial, frame)
        if tutorial_reason is not None:
            return False, frame

        hud_check = await self._run_sync(
            ctx, ctx.ports.vision.check_clean_hud, frame.frame_bgr
        )
        try:
            has_shortage, _ = await self._run_sync(
                ctx,
                ctx.ports.vision.detect_shortage_modal,
                frame.frame_bgr,
                frame_id=frame.frame_id,
            )
        except RuntimeError:
            has_shortage = False

        is_clean = bool(hud_check.is_clean_hud and not has_shortage)
        if is_clean:
            ctx.last_clean_hud_frame = frame
            if ctx.safety is not None:
                ctx.safety.last_clean_hud_frame = frame
        return is_clean, frame

    async def ensure_clean_hud_with_gate(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        self.raise_if_hard_interrupted(ctx)
        gate = self._get_hud_gate(ctx)
        result: HudGateResult = await self._run_sync(
            ctx,
            gate.ensure_clean_hud,
            account_id=ctx.account_id,
            epoch=ctx.epoch,
            stage=stage,
            initial_frame=initial_frame,
        )
        if not result.passed and ctx.safety is not None:
            recover_fn = getattr(ctx.safety, "try_recover_hud_gate_failure", None)
            if callable(recover_fn):
                result = await recover_fn(
                    result,
                    stage=stage,
                    initial_frame=initial_frame,
                )
        if result.passed and result.last_frame is not None:
            ctx.last_clean_hud_frame = result.last_frame
            if ctx.safety is not None:
                ctx.safety.last_clean_hud_frame = result.last_frame
        return result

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
    ) -> None:
        resolved_bgr = (
            frame_bgr
            if frame_bgr is not None
            else (frame.frame_bgr if frame is not None else None)
        )
        if ctx.safety is not None:
            kwargs: dict[str, Any] = {
                "fault_code": fault_code,
                "reason": reason,
                "stage": stage,
                "frame_bgr": resolved_bgr,
                "module": module,
            }
            if title is not None:
                kwargs["title"] = title
            breaker = await ctx.safety.trigger_circuit_breaker(**kwargs)
        else:
            breaker = CircuitBreakerReport(
                fault_code=fault_code,
                reason=reason,
                stage=stage,
                snapshot_path=None,
                tripped_at_ms=ctx.now_ms(),
                notified=False,
            )
        raise CircuitBreakerTrippedError(breaker, reason)

    async def maybe_trip_external_jump_breaker(
        self,
        ctx: TaskExecutionContext,
        exc: BaseException,
        *,
        stage: str,
        task_id: str,
        module_card: str = "",
    ) -> None:
        """若异常携带 `AD_EXTERNAL_JUMP` 熔断码，零点击直接触发全局安全熔断并穿透。"""
        jump_fault = extract_external_jump_fault(
            exc,
            default_reason=f"任务 {task_id} 检测到非人工激励广告外跳",
        )
        if jump_fault is None:
            return
        await self.trip_circuit_breaker(
            ctx,
            fault_code=jump_fault.fault_code,
            reason=jump_fault.reason,
            stage=f"{stage}:{task_id}",
            frame=(
                jump_fault.frame
                if isinstance(jump_fault.frame, CapturedFrame)
                else None
            ),
            frame_bgr=jump_fault.frame_bgr,
            module=module_card or "福利",
            title=jump_fault.title,
        )

    async def capture_degraded_snapshot(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        frame_bgr: Any = None,
    ) -> str | None:
        """在 withdraw 关闭异常页面前立即保存脱敏现场帧，为局部降级提供第一现场证据。"""
        safety = ctx.safety
        if safety is None or getattr(safety, "snapshot_store", None) is None:
            return None
        save_fn = getattr(safety, "_save_sanitized_snapshot", None)
        if not callable(save_fn):
            return None
        live_bgr = frame_bgr
        if live_bgr is None and ctx.ports is not None:
            window = ctx.ports.window
            peek_fn = getattr(window, "peek_last_frame", None)
            if callable(peek_fn):
                try:
                    peeked = peek_fn()
                    live_bgr = getattr(peeked, "frame_bgr", None)
                except Exception:
                    live_bgr = None
            else:
                try:
                    captured = await self._run_sync(ctx, window.capture_frame)
                    live_bgr = getattr(captured, "frame_bgr", None)
                except Exception:
                    live_bgr = None
        if live_bgr is None:
            return None
        try:
            saved = save_fn(
                fault_code="TASK_RECOVERABLE_DEGRADED",
                stage=stage,
                frame_bgr=live_bgr,
            )
            return str(saved) if saved else None
        except Exception:
            return None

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
    ) -> None:
        if not self.config.record_degradation_on_safety:
            return
        mod_id = descriptor.task_id.split(":", 1)[0]
        if ctx.safety is not None and hasattr(ctx.safety, "report_task_degraded"):
            await ctx.safety.report_task_degraded(
                descriptor.task_id,
                module_id=mod_id,
                module_card=module_card or "登录与连接",
                display_name=descriptor.display_name,
                reason=reason,
                stage=stage,
                exception_type=exception_type,
                frame_bgr=frame_bgr,
                snapshot_path=snapshot_path,
            )
        else:
            ctx.degradation.mark_task_degraded(
                descriptor.task_id,
                module_id=mod_id,
                module_card=module_card or "登录与连接",
                display_name=descriptor.display_name,
                reason=reason,
                stage=stage,
                recorded_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
                exception_type=exception_type,
                snapshot_path=snapshot_path,
            )

    def resolve_withdraw_reason(
        self,
        ctx: TaskExecutionContext,
        *,
        dry_run: bool,
        entry_failed: bool,
        recoverable_error: bool,
        draft: TaskExecutionDraft | None,
    ) -> WithdrawReason:
        if dry_run:
            return WithdrawReason.DRY_RUN
        if recoverable_error:
            return WithdrawReason.RECOVERABLE_ERROR
        if entry_failed:
            return WithdrawReason.ENTRY_VERIFICATION_FAILED
        if self._preempt_reason_fn is not None:
            explicit = self._preempt_reason_fn(ctx)
            if explicit is not None:
                return explicit
        if draft is not None:
            if draft.status is TaskOutcomeStatus.PREEMPTED:
                return WithdrawReason.PREEMPTED
            if draft.status is TaskOutcomeStatus.WAITING_SCHEDULE:
                return WithdrawReason.WAITING_SCHEDULE
            if draft.status is TaskOutcomeStatus.DEGRADED:
                return WithdrawReason.RECOVERABLE_ERROR
        return WithdrawReason.COMPLETED

    # ------------------------------------------------------------------
    # Public Six-Stage Pipeline Entrypoint
    # ------------------------------------------------------------------

    async def run_task_unit(
        self,
        unit: AutonomousTaskUnit,
        ctx: TaskExecutionContext | CycleContext,
        *,
        dry_run: bool = False,
        allow_panel_batch: bool = False,
        peer_units: Sequence[AutonomousTaskUnit] = (),
        skip_preflight: bool = False,
        module_card: str = "",
        auto_fulfill_builtin_facts: bool = True,
        stage_observer: Callable[[str], None] | None = None,
    ) -> TaskPipelineReport:
        """强制驱动单个自治任务单元（及可选同 panel_group 兄弟）走完六阶段门禁管线。"""
        desc = unit.descriptor
        task_id = desc.task_id
        mod_id = task_id.split(":", 1)[0]
        task_ctx = (
            ctx.to_task_context(module_id=mod_id)
            if hasattr(ctx, "to_task_context")
            else ctx
        )
        prev_task_id = task_ctx.current_task_id
        prev_peers = task_ctx.active_panel_peers
        prev_dry_run = task_ctx.dry_run
        task_ctx.current_task_id = task_id
        task_ctx.dry_run = bool(dry_run)

        # 仅当显式允许批处理且 panel_group 非空时接纳同组兄弟任务；单跑模式严格单任务隔离
        active_peers: tuple[AutonomousTaskUnit, ...] = ()
        if allow_panel_batch and desc.panel_group:
            active_peers = tuple(
                p
                for p in peer_units
                if p.descriptor.task_id != task_id
                and p.descriptor.panel_group == desc.panel_group
            )
        task_ctx.active_panel_peers = tuple(p.descriptor.task_id for p in active_peers)

        session: PanelBatchSession | None = (
            PanelBatchSession(
                panel_group=desc.panel_group,
                primary_task_id=task_id,
                peer_task_ids=task_ctx.active_panel_peers,
                allow_panel_batch=bool(allow_panel_batch and active_peers),
                dry_run=bool(dry_run),
            )
            if (desc.panel_group or active_peers)
            else None
        )
        recorder = PipelineStageRecorder(stage_observer=stage_observer)

        try:
            # Stage 1: preflight
            preflight_report = self.preflight_stage.run(
                unit,
                task_ctx,
                skip_preflight=skip_preflight,
                auto_fulfill_builtin_facts=auto_fulfill_builtin_facts,
                dry_run=dry_run,
                recorder=recorder,
            )
            if preflight_report is not None:
                return preflight_report

            # Stage 2: entry_gate
            await self.entry_gate_stage.run(
                unit,
                task_ctx,
                session=session,
                auto_fulfill_builtin_facts=auto_fulfill_builtin_facts,
                recorder=recorder,
            )

            # Stage 3: enter
            enter_res = await self.enter_stage.run(
                unit,
                task_ctx,
                session=session,
                module_card=module_card,
                recorder=recorder,
            )

            # Stage 4: execute
            exec_res = await self.execute_stage.run(
                unit,
                task_ctx,
                entry_result=enter_res.entry_result,
                session=session,
                dry_run=dry_run,
                prior_recoverable_exc=enter_res.recoverable_exc,
                prior_recoverable_stage=enter_res.recoverable_stage,
                module_card=module_card,
                recorder=recorder,
            )

            # Stage 5: judge
            judged = await self.judge_stage.run(
                unit,
                task_ctx,
                entry_result=enter_res.entry_result,
                draft=exec_res.draft,
                recoverable_exc=exec_res.recoverable_exc,
                recoverable_stage=exec_res.recoverable_stage,
                active_peers=active_peers,
                dry_run=dry_run,
                module_card=module_card,
                recorder=recorder,
            )

            # Stage 6: withdraw + exit_gate + post_withdraw_sync + daily_commit
            final_res = await self.withdraw_exit_stage.run(
                unit,
                task_ctx,
                entry_result=enter_res.entry_result,
                draft=exec_res.draft,
                recoverable_exc=exec_res.recoverable_exc,
                judged=judged,
                session=session,
                dry_run=dry_run,
                module_card=module_card,
                recorder=recorder,
            )

            return TaskPipelineReport(
                task_id=task_id,
                outcome=final_res.outcome,
                evidence=final_res.evidence_report,
                stage_timings=tuple(recorder.timings),
                entry_result=enter_res.entry_result,
                withdraw_reason=final_res.withdraw_reason,
                withdraw_called=final_res.withdraw_called,
                withdraw_timed_out=final_res.withdraw_timed_out,
                exit_gate_fallback_used=final_res.exit_gate_fallback_used,
                dry_run=bool(dry_run),
                panel_group=desc.panel_group,
                peer_reports=final_res.peer_reports,
                warnings=tuple(recorder.warnings),
            )
        finally:
            task_ctx.current_task_id = prev_task_id
            task_ctx.active_panel_peers = prev_peers
            task_ctx.dry_run = prev_dry_run


__all__ = [
    "DEFAULT_BLACK_SCREEN_RETRY_DELAY_S",
    "DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES",
    "DEFAULT_MAX_CONSECUTIVE_NO_CHANGE",
    "DEFAULT_WITHDRAW_TIMEOUT_S",
    "EnterStage",
    "EntryGateStage",
    "ExecuteStage",
    "JudgeStage",
    "PanelBatchSession",
    "PipelineStageRecorder",
    "PreflightStage",
    "TaskPipelineConfig",
    "TaskPipelineExecutor",
    "WithdrawAndExitGateStage",
    "judge_task_draft",
]
