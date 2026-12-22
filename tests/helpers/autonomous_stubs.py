"""测试专用原生 `AutonomousTaskUnit` 桩辅助器（零双轨收口后供单元测试构造精简自治任务）。"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    GameplayModule,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor


def outcome_to_draft(
    outcome: TaskExecutionOutcome,
    *,
    default_finish_scope: FinishScope | None = None,
) -> TaskExecutionDraft:
    """将测试桩返回的 `TaskExecutionOutcome` 规范转换为带正交证据的 `TaskExecutionDraft`。"""
    effective_scope = outcome.finish_scope or default_finish_scope
    evidences = (
        (ActionEvidence(kind="test_stub_progress", summary="stub reported progress"),)
        if outcome.made_progress
        else ()
    )
    daily_ev = (
        DailyExhaustionEvidence(
            kind="test_stub_daily",
            observed_text="stub reported daily completion",
            verified_on_target=True,
            source="daily_ledger",
        )
        if effective_scope is FinishScope.DAILY
        else None
    )
    is_noop = (
        outcome.status is TaskOutcomeStatus.COMPLETED
        and not outcome.made_progress
    )
    peer_drafts = {
        ptid: outcome_to_draft(pout)
        for ptid, pout in (outcome.peer_outcomes or {}).items()
    }
    return TaskExecutionDraft(
        status=outcome.status,
        finish_scope=outcome.finish_scope,
        claimed_made_progress=outcome.made_progress,
        action_evidences=evidences,
        daily_exhaustion=daily_ev,
        verified_noop=is_noop,
        verified_noop_reason="stub_noop" if is_noop else "",
        wake_at_ms=outcome.wake_at_ms,
        persistent_schedule=outcome.persistent_schedule,
        wait_summary=outcome.wait_summary,
        error_reason=outcome.error_reason,
        event=outcome.event,
        resume_context=outcome.resume_context,
        peer_drafts=peer_drafts,
    )


class FunctionTaskUnit(BaseAutonomousTask):
    """基于回调的轻量原生 `AutonomousTaskUnit` 测试桩（实现完整六阶段自治契约）。"""

    def __init__(
        self,
        descriptor: TaskDescriptor,
        *,
        execute_fn: Callable[[Any], Any] | None = None,
        eligibility_fn: Callable[[EligibilityView], TaskEligibility] | None = None,
        has_idle_work_fn: Callable[[TaskExecutionContext], bool] | None = None,
        enter_fn: Callable[[TaskExecutionContext, Any], Any] | None = None,
        withdraw_fn: Callable[[TaskExecutionContext, WithdrawReason, Any], Any] | None = None,
    ) -> None:
        self.descriptor = descriptor
        self._execute_fn = execute_fn
        self._eligibility_fn = eligibility_fn
        self._has_idle_work_fn = has_idle_work_fn
        self._enter_fn = enter_fn
        self._withdraw_fn = withdraw_fn

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if self._eligibility_fn is not None:
            return self._eligibility_fn(view)
        return TaskEligibility.runnable()

    def has_idle_work(self, ctx: TaskExecutionContext) -> bool:
        if self._has_idle_work_fn is not None:
            return bool(self._has_idle_work_fn(ctx))
        return False

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        if self._enter_fn is not None:
            res = self._enter_fn(ctx, session)
            return await res if inspect.isawaitable(res) else res
        if not self.descriptor.leaves_clean_hud:
            return EntryVerificationResult.in_place(target_name=self.descriptor.task_id)
        return EntryVerificationResult.ok(target_name=self.descriptor.task_id)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        if self._execute_fn is None:
            return TaskExecutionDraft.completed(
                finish_scope=self.descriptor.finish_scope,
                verified_noop=True,
                verified_noop_reason="stub_default_noop",
            )
        raw_ctx: Any = ctx.as_legacy_cycle_context() or ctx
        res = self._execute_fn(raw_ctx)
        if inspect.isawaitable(res):
            res = await res
        if isinstance(res, TaskExecutionDraft):
            return res
        if isinstance(res, TaskExecutionOutcome):
            return outcome_to_draft(
                res, default_finish_scope=self.descriptor.finish_scope
            )
        return outcome_to_draft(
            TaskExecutionOutcome.completed(made_progress=bool(res)),
            default_finish_scope=self.descriptor.finish_scope,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        if self._withdraw_fn is not None:
            raw_ctx: Any = ctx.as_legacy_cycle_context() or ctx
            res = self._withdraw_fn(raw_ctx, reason, session)
            if inspect.isawaitable(res):
                await res


async def run_task_unit_direct(
    unit: AutonomousTaskUnit,
    ctx: CycleContext | TaskExecutionContext,
    *,
    enforce_hud_gates: bool = False,
    skip_preflight: bool = True,
    module_card: str = "农田",
) -> TaskExecutionOutcome:
    """在测试中通过统一 `TaskPipelineExecutor` 直接执行单个 `AutonomousTaskUnit` 实例（如内部阶段单元）。"""
    executor = TaskPipelineExecutor(
        config=TaskPipelineConfig(enforce_hud_gates=enforce_hud_gates)
    )
    report = await executor.run_task_unit(
        unit,
        ctx,
        skip_preflight=skip_preflight,
        module_card=module_card,
    )
    return report.outcome


async def run_module_task_unit(
    module: GameplayModule,
    task_id: str,
    ctx: CycleContext | TaskExecutionContext,
    *,
    enforce_hud_gates: bool = False,
    skip_preflight: bool = True,
) -> TaskExecutionOutcome:
    """在测试中通过统一 `TaskPipelineExecutor` 执行指定模块的单个原生 `AutonomousTaskUnit`。"""
    target: AutonomousTaskUnit | None = None
    for unit in module.task_units():
        if unit.descriptor.task_id == task_id:
            target = unit
            break
    if target is None:
        raise ValueError(f"模块 {module.descriptor.module_id!r} 未声明任务 {task_id!r}")
    executor = TaskPipelineExecutor(
        config=TaskPipelineConfig(enforce_hud_gates=enforce_hud_gates)
    )
    report = await executor.run_task_unit(
        target,
        ctx,
        skip_preflight=skip_preflight,
        module_card=module.descriptor.target_card,
    )
    return report.outcome


class DemandSeedModule(BaseGameplayModule):
    """测试专用静默需求声明桩：向注册表提供一个远期等待态 CONSUMER 任务供账本合法登记测试需求/预留。"""

    descriptor = ModuleDescriptor(
        module_id="test.demand_seed",
        capability_id="",
        domain="test",
        target_card="",
        priority=999,
    )

    def __init__(
        self,
        task_id: str = "test.demand_seed:consumer",
        *,
        default_tier: PriorityTier = PriorityTier.P1,
    ) -> None:
        self.task_id = task_id
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id=task_id,
                    display_name="测试需求预置桩",
                    role=TaskRole.STANDALONE,
                    default_tier=default_tier,
                    default_order=999,
                    finish_scope=FinishScope.CYCLE,
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=lambda _v: TaskEligibility.waiting_schedule(
                    wake_at_ms=9_999_999_999_999,
                    reason="test_seed_hold",
                ),
            ),
        )

    def seed(
        self,
        demand_table: Any,
        demands: dict[str, int],
        *,
        hold_reservation: bool = False,
        demand_source: str | None = None,
    ) -> None:
        """向被动模块需求表登记测试总需量。"""
        _ = hold_reservation
        payload = {str(k): int(v) for k, v in demands.items() if int(v) > 0}
        if payload:
            demand_table.set_demands(
                self.task_id,
                payload,
                demand_source=demand_source or "trade",
            )
