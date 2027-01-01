"""扁平任务调度器单步派发编排协作者（将 371 行 step_once 拆解为清晰阶段，Spec #364）。"""

from __future__ import annotations

import copy
import inspect
import logging
from typing import Any, Callable, Protocol

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import (
    SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY,
    CycleContext,
)
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    CycleLoopPolicy,
    TaskDescriptor,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskPipelineReport,
    TaskRole,
    TaskState,
)
from backend.engine.core.demand_table import (
    SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
    ModuleDemandTable,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_coordination import FactWakeupCoordinator
from backend.engine.core.scheduler_policy import TaskSlot
from backend.engine.core.scheduler_projection import TaskStepRecord
from backend.engine.rewarded_ad_ledger import (
    extract_external_jump_fault,
    get_rewarded_ad_ledger,
    set_rewarded_ad_ledger,
)
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
)
from backend.vision.ports import OperationInterruptedError

# 与 TaskScheduler 共享权威 logger 名称，保持既有告警与测试断言 100% 兼容
logger = logging.getLogger("backend.engine.core.scheduler")


class SchedulerDispatchHost(Protocol):
    """`TaskStepDispatcher` 依赖的调度器宿主受限接口（严格单向，零循环导入）。"""

    @property
    def registry(self) -> ModuleRegistry: ...

    @property
    def executor(self) -> TaskPipelineExecutor: ...

    @property
    def coordinator(self) -> FactWakeupCoordinator: ...

    @property
    def cycle_loop_policy(self) -> CycleLoopPolicy | None: ...

    @property
    def ledger(self) -> Any: ...

    @property
    def fact_store(self) -> FactStore: ...

    @property
    def rewarded_ad_ledger(self) -> Any: ...

    @property
    def slots(self) -> dict[str, TaskSlot]: ...

    @property
    def paused_targets(self) -> set[str]: ...

    @property
    def default_preempt_timeout_ms(self) -> int: ...

    def now_ms(self, ctx: CycleContext | None = None) -> int: ...

    def sync_demand_table_to_context(self, ctx: CycleContext) -> ModuleDemandTable: ...

    def resolve_demand_table(
        self, ctx: CycleContext | None = None
    ) -> ModuleDemandTable | None: ...

    def sync_policy_to_context(self, ctx: CycleContext) -> None: ...

    def sync_fact_dependencies(self, now_ms: int) -> None: ...

    def derive_slot_state(
        self, slot: TaskSlot, now_ms: int
    ) -> tuple[TaskState, str]: ...

    def discard_manual_trigger(self, task_id: str) -> None: ...

    def probe_clean_hud_wakeups_if_needed(
        self, ctx: CycleContext, now_ms: int
    ) -> list[str]: ...

    def ready_schedulable_slots(self, now_ms: int) -> list[TaskSlot]: ...

    def ready_bootstrap_slots(self, now_ms: int) -> list[TaskSlot]: ...

    def resolve_fact_prerequisite_slot(
        self, slot: TaskSlot, now_ms: int
    ) -> TaskSlot | None: ...

    async def finalize_bootstrap_if_ready(
        self, ctx: CycleContext, now_ms: int
    ) -> bool: ...

    def collect_ready_panel_group_peers(
        self, primary_slot: TaskSlot, now_ms: int
    ) -> tuple[AutonomousTaskUnit, ...]: ...

    def should_preempt_running(self, *, now_ms: int | None = None) -> bool: ...

    def mark_task_degraded(
        self,
        task_id: str,
        *,
        reason: str,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
        stage: str = "task_execution",
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> None: ...

    def apply_outcome_to_slot(
        self,
        slot: TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None: ...

    def finalize_manual_triggered_slot(
        self,
        slot: TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None: ...

    def finalize_independent_group_if_complete(
        self,
        task_id: str,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None: ...

    def normalize_task_event(
        self,
        slot: TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
        preempt_timed_out: bool,
        withdrawal_ms: int | None,
    ) -> dict[str, Any] | None: ...


class TaskStepDispatcher:
    """聚焦单步派发编排协作者：选单 -> 绑定执行 -> 异常收口 -> 回写与事件发射。"""

    def __init__(self, host: SchedulerDispatchHost) -> None:
        self._host = host

    async def step_once(
        self,
        ctx: CycleContext,
        *,
        on_task_running: Callable[[TaskDescriptor, CycleContext], Any] | None = None,
        only_task_id: str | None = None,
        manual_trigger: bool = False,
    ) -> TaskStepRecord | None:
        self._ensure_dispatch_context(ctx)
        now_ms = self._host.now_ms(ctx)
        clean_only_id = str(only_task_id or "").strip() if only_task_id else ""

        selection = await self._select_target_slot(
            ctx, now_ms=now_ms, clean_only_id=clean_only_id
        )
        if selection is None:
            return None
        target_slot, baseline_observed = selection

        is_executing_manual_target = bool(
            manual_trigger
            and clean_only_id
            and target_slot.descriptor.task_id == clean_only_id
        )
        if is_executing_manual_target:
            self._host.discard_manual_trigger(clean_only_id)

        tdesc = target_slot.descriptor
        module = self._host.registry.module_for_task(tdesc.task_id)
        unit = self._host.registry.get_task_unit(tdesc.task_id)
        if module is None or unit is None:
            return None

        await self._host.coordinator.ensure_builtin_facts_for_offline_task(
            tdesc, ctx, now_ms
        )
        peer_units: tuple[AutonomousTaskUnit, ...] = (
            ()
            if is_executing_manual_target
            else self._host.collect_ready_panel_group_peers(target_slot, now_ms)
        )

        exec_result = await self._bind_and_execute_slot(
            ctx=ctx,
            target_slot=target_slot,
            module=module,
            unit=unit,
            peer_units=peer_units,
            now_ms=now_ms,
            baseline_observed=baseline_observed,
            manual_trigger=manual_trigger,
            is_executing_manual_target=is_executing_manual_target,
            on_task_running=on_task_running,
        )
        if isinstance(exec_result, TaskStepRecord):
            return exec_result

        outcome, pipeline_report = exec_result
        return await self._finalize_step_outcome(
            ctx=ctx,
            target_slot=target_slot,
            module=module,
            outcome=outcome,
            pipeline_report=pipeline_report,
            started_at_ms=now_ms,
            baseline_observed=baseline_observed,
            is_executing_manual_target=is_executing_manual_target,
        )

    def _ensure_dispatch_context(self, ctx: CycleContext) -> None:
        if ctx.safety is not None:
            sig = ctx.safety.check_interrupt()
            if sig is not None:
                raise OperationInterruptedError(
                    f"TaskScheduler interrupted before dispatch ({sig})",
                    signal_kind=sig,
                )
        if self._host.ledger is not None and ctx.ledger is None:
            ctx.ledger = self._host.ledger
        if ctx.fact_store is None:
            ctx.fact_store = self._host.fact_store
        if (
            self._host.rewarded_ad_ledger is not None
            and get_rewarded_ad_ledger(ctx) is None
        ):
            set_rewarded_ad_ledger(ctx, self._host.rewarded_ad_ledger)
        self._host.sync_demand_table_to_context(ctx)
        self._host.sync_policy_to_context(ctx)

    async def _select_target_slot(
        self,
        ctx: CycleContext,
        *,
        now_ms: int,
        clean_only_id: str,
    ) -> tuple[TaskSlot, bool] | None:
        baseline_observed = False
        if clean_only_id:
            self._host.sync_fact_dependencies(now_ms)
            top_sched_opt = self._host.slots.get(clean_only_id)
            if (
                top_sched_opt is None
                or top_sched_opt.descriptor.role is TaskRole.BOOTSTRAP
                or top_sched_opt.manual_paused
                or top_sched_opt.degraded
                or top_sched_opt.is_running
            ):
                self._host.discard_manual_trigger(clean_only_id)
                return None
            st_only, _ = self._host.derive_slot_state(top_sched_opt, now_ms)
            if st_only is not TaskState.READY:
                self._host.discard_manual_trigger(clean_only_id)
                return None
            top_sched = top_sched_opt
        else:
            self._host.probe_clean_hud_wakeups_if_needed(ctx, now_ms)
            ready_sched = self._host.ready_schedulable_slots(now_ms)
            if not ready_sched:
                return None
            top_sched = ready_sched[0]

        fact_prereq = self._host.resolve_fact_prerequisite_slot(top_sched, now_ms)
        if fact_prereq is not None:
            return fact_prereq, baseline_observed

        if (
            top_sched.descriptor.requires_facts
            and not self._host.coordinator.baseline_observed
            and not self._host.ready_bootstrap_slots(now_ms)
        ):
            baseline_observed = await self._host.finalize_bootstrap_if_ready(
                ctx, now_ms
            )
        return top_sched, baseline_observed

    async def _bind_and_execute_slot(
        self,
        *,
        ctx: CycleContext,
        target_slot: TaskSlot,
        module: Any,
        unit: AutonomousTaskUnit,
        peer_units: tuple[AutonomousTaskUnit, ...],
        now_ms: int,
        baseline_observed: bool,
        manual_trigger: bool,
        is_executing_manual_target: bool,
        on_task_running: Callable[[TaskDescriptor, CycleContext], Any] | None,
    ) -> tuple[TaskExecutionOutcome, TaskPipelineReport | None] | TaskStepRecord:
        tdesc = target_slot.descriptor
        saved_resume = copy.deepcopy(target_slot.resume_context)
        target_slot.is_running = True
        target_slot.running_started_at_ms = now_ms
        target_slot.dwell_started_at_ms = None
        target_slot.preempt_requested_at_ms = None
        target_slot.force_exit_running = False

        def _mark_dwell(ts_override: int | None = None) -> None:
            target_slot.dwell_started_at_ms = (
                self._host.now_ms(ctx) if ts_override is None else int(ts_override)
            )

        def _get_resume(req_tid: str | None = None) -> dict[str, Any]:
            if req_tid is None or req_tid == tdesc.task_id:
                return copy.deepcopy(saved_resume)
            other = self._host.slots.get(str(req_tid))
            return copy.deepcopy(other.resume_context) if other is not None else {}

        ctx.set_output(
            SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
            tuple(sorted(self._host.paused_targets)),
        )
        prev_manual_flag = bool(
            ctx.get_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, False)
        )
        if manual_trigger:
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, True)
        ctx.bind_task_execution_hooks(
            task_id=tdesc.task_id,
            preempt_check_fn=(
                (
                    lambda: bool(
                        target_slot.force_exit_running
                        or target_slot.manual_paused
                        or target_slot.degraded
                    )
                )
                if manual_trigger
                else (
                    lambda: self._host.should_preempt_running(
                        now_ms=self._host.now_ms(ctx)
                    )
                )
            ),
            dwell_start_fn=_mark_dwell,
            resume_ctx_fn=_get_resume,
        )

        if on_task_running is not None:
            maybe_cb = on_task_running(tdesc, ctx)
            if inspect.isawaitable(maybe_cb):
                await maybe_cb

        try:
            card_name = module.descriptor.target_card or "登录与连接"
            pipeline_report = await self._host.executor.run_task_unit(
                unit,
                ctx,
                allow_panel_batch=not is_executing_manual_target,
                peer_units=peer_units,
                skip_preflight=True,
                module_card=card_name,
            )
            outcome = pipeline_report.outcome
            ctx.executed_tasks.append(tdesc.task_id)
            for peer_tid in outcome.peer_outcomes:
                ctx.executed_tasks.append(str(peer_tid).strip())
            ctx.executed_modules.append(module.descriptor.module_id)
            return outcome, pipeline_report
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            self._clear_running_state(target_slot, ctx, prev_manual_flag)
            raise
        except Exception as exc:
            jump_fault = extract_external_jump_fault(
                exc,
                default_reason=f"任务 {tdesc.task_id} 检测到非人工激励广告外跳",
            )
            if jump_fault is not None:
                self._clear_running_state(target_slot, ctx, prev_manual_flag)
                if ctx.safety is not None:
                    breaker = await ctx.safety.trigger_circuit_breaker(
                        fault_code=jump_fault.fault_code,
                        reason=jump_fault.reason,
                        stage=f"task_execution:{tdesc.task_id}",
                        frame_bgr=jump_fault.frame_bgr,
                        module=module.descriptor.target_card or "福利",
                        title=jump_fault.title,
                    )
                else:
                    breaker = CircuitBreakerReport(
                        fault_code=jump_fault.fault_code,
                        reason=jump_fault.reason,
                        stage=f"task_execution:{tdesc.task_id}",
                        snapshot_path=None,
                        tripped_at_ms=self._host.now_ms(ctx),
                        notified=False,
                    )
                raise CircuitBreakerTrippedError(breaker, jump_fault.reason) from exc

            logger.warning(
                "Task execution degraded (task_id=%s account_id=%s): %s",
                tdesc.task_id,
                ctx.account_id,
                exc,
                exc_info=True,
            )
            end_ms = self._host.now_ms(ctx)
            target_slot.is_running = False
            if ctx.safety is not None and hasattr(ctx.safety, "report_task_degraded"):
                card_name = module.descriptor.target_card or "登录与连接"
                await ctx.safety.report_task_degraded(
                    tdesc.task_id,
                    module_id=module.descriptor.module_id,
                    module_card=card_name,
                    display_name=tdesc.display_name,
                    reason=str(exc) or type(exc).__name__,
                    stage="task_execution",
                    exception_type=type(exc).__name__,
                )
            self._host.mark_task_degraded(
                tdesc.task_id,
                reason=str(exc) or type(exc).__name__,
                ctx=ctx,
                now_ms=end_ms,
                exception_type=type(exc).__name__,
            )
            ctx.bind_task_execution_hooks(task_id=None)
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)
            degraded_outcome = TaskExecutionOutcome.degraded(
                str(exc) or type(exc).__name__
            )
            st_after, rsn_after = self._host.derive_slot_state(target_slot, end_ms)
            return TaskStepRecord(
                task_id=tdesc.task_id,
                role=tdesc.role,
                outcome=degraded_outcome,
                state_after=st_after,
                reason_after=rsn_after,
                baseline_observed=baseline_observed,
                display_name=tdesc.display_name,
                module_card=module.descriptor.target_card or "登录与连接",
                started_at_ms=now_ms,
                ended_at_ms=end_ms,
                duration_ms=max(0, end_ms - now_ms),
            )
        finally:
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)

    @staticmethod
    def _clear_running_state(
        slot: TaskSlot, ctx: CycleContext, prev_manual_flag: bool
    ) -> None:
        slot.is_running = False
        slot.running_started_at_ms = None
        slot.dwell_started_at_ms = None
        slot.preempt_requested_at_ms = None
        ctx.bind_task_execution_hooks(task_id=None)
        ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)

    async def _finalize_step_outcome(
        self,
        *,
        ctx: CycleContext,
        target_slot: TaskSlot,
        module: Any,
        outcome: TaskExecutionOutcome,
        pipeline_report: TaskPipelineReport | None,
        started_at_ms: int,
        baseline_observed: bool,
        is_executing_manual_target: bool,
    ) -> TaskStepRecord:
        tdesc = target_slot.descriptor
        end_ms = self._host.now_ms(ctx)
        preempt_req_ms = target_slot.preempt_requested_at_ms
        withdrawal_ms = (
            (end_ms - preempt_req_ms) if preempt_req_ms is not None else None
        )
        effective_preempt_timeout_ms = (
            tdesc.preempt_withdrawal_timeout_ms
            if tdesc.preempt_withdrawal_timeout_ms is not None
            else self._host.default_preempt_timeout_ms
        )
        preempt_timed_out = (
            withdrawal_ms is not None and withdrawal_ms > effective_preempt_timeout_ms
        )

        target_slot.is_running = False
        target_slot.running_started_at_ms = None
        target_slot.dwell_started_at_ms = None
        target_slot.preempt_requested_at_ms = None
        target_slot.force_exit_running = False
        ctx.bind_task_execution_hooks(task_id=None)

        if target_slot.remove_after_running:
            demand_table = self._host.resolve_demand_table(ctx)
            if demand_table is not None:
                demand_table.clear_source(tdesc.task_id)
            self._host.slots.pop(tdesc.task_id, None)
            self._host.sync_fact_dependencies(end_ms)
            return TaskStepRecord(
                task_id=tdesc.task_id,
                role=tdesc.role,
                outcome=outcome,
                state_after=TaskState.FINISHED,
                reason_after="removed",
                preempt_timed_out=preempt_timed_out,
                preempt_withdrawal_ms=withdrawal_ms,
                pipeline_report=pipeline_report,
                display_name=tdesc.display_name,
                module_card=module.descriptor.target_card or "登录与连接",
                started_at_ms=started_at_ms,
                ended_at_ms=end_ms,
                duration_ms=max(0, end_ms - started_at_ms),
            )

        self._host.apply_outcome_to_slot(
            target_slot,
            outcome,
            ctx=ctx,
            now_ms=end_ms,
        )
        for peer_tid, peer_outcome in outcome.peer_outcomes.items():
            clean_ptid = str(peer_tid).strip()
            peer_slot = self._host.slots.get(clean_ptid)
            if peer_slot is not None and not peer_slot.is_running:
                self._host.apply_outcome_to_slot(
                    peer_slot,
                    peer_outcome,
                    ctx=ctx,
                    now_ms=end_ms,
                )

        if tdesc.role is TaskRole.BOOTSTRAP:
            if await self._host.finalize_bootstrap_if_ready(ctx, end_ms):
                baseline_observed = True

        policy = self._host.cycle_loop_policy
        if (
            policy is not None
            and policy.is_post_triggered_task(tdesc.task_id)
            and outcome.status is not TaskOutcomeStatus.PREEMPTED
        ):
            self._host.coordinator.disarm_post_trigger_task(tdesc.task_id)

        if is_executing_manual_target:
            self._host.finalize_manual_triggered_slot(
                target_slot,
                outcome,
                ctx=ctx,
                now_ms=end_ms,
            )
        else:
            self._host.finalize_independent_group_if_complete(
                tdesc.task_id,
                outcome,
                ctx=ctx,
                now_ms=end_ms,
            )

        self._host.sync_fact_dependencies(end_ms)

        primary_ev = self._host.normalize_task_event(
            target_slot,
            outcome,
            ctx=ctx,
            now_ms=end_ms,
            preempt_timed_out=preempt_timed_out,
            withdrawal_ms=withdrawal_ms,
        )
        all_emitted: list[dict[str, Any]] = []
        if primary_ev is not None:
            all_emitted.append(primary_ev)
        for peer_tid, peer_outcome in outcome.peer_outcomes.items():
            clean_ptid = str(peer_tid).strip()
            peer_slot = self._host.slots.get(clean_ptid)
            if peer_slot is None:
                continue
            peer_ev = self._host.normalize_task_event(
                peer_slot,
                peer_outcome,
                ctx=ctx,
                now_ms=end_ms,
                preempt_timed_out=False,
                withdrawal_ms=None,
            )
            if peer_ev is not None:
                all_emitted.append(peer_ev)

        emitted_ev = all_emitted[0] if all_emitted else None
        st_after, rsn_after = self._host.derive_slot_state(target_slot, end_ms)
        return TaskStepRecord(
            task_id=tdesc.task_id,
            role=tdesc.role,
            outcome=outcome,
            state_after=st_after,
            reason_after=rsn_after,
            preempt_timed_out=preempt_timed_out,
            preempt_withdrawal_ms=withdrawal_ms,
            emitted_event=emitted_ev,
            emitted_events=tuple(all_emitted),
            baseline_observed=baseline_observed,
            pipeline_report=pipeline_report,
            display_name=tdesc.display_name,
            module_card=module.descriptor.target_card or "登录与连接",
            started_at_ms=started_at_ms,
            ended_at_ms=end_ms,
            duration_ms=max(0, end_ms - started_at_ms),
        )


__all__ = ["SchedulerDispatchHost", "TaskStepDispatcher"]
