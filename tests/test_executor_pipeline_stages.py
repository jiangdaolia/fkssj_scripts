"""任务管线执行器六大阶段协作者聚焦行为单测（Spec #356 / #364 / ADR-0014）。

直接测试六阶段协作者公开契约接缝：
- Stage 1 `PreflightStage`
- Stage 2 `EntryGateStage`
- Stage 3 `EnterStage`
- Stage 4 `ExecuteStage`
- Stage 5 `JudgeStage`
- Stage 6 `WithdrawAndExitGateStage`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    DailyExhaustionEvidence,
    EntryVerificationResult,
    FactRequirement,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.executor_judging import PanelBatchSession, TaskPipelineConfig
from backend.engine.core.executor_stages import (
    EnterStage,
    EntryGateStage,
    ExecuteStage,
    JudgeStage,
    PipelineStageRecorder,
    PreflightStage,
)
from backend.engine.core.executor_withdraw_stage import WithdrawAndExitGateStage
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
)
from backend.vision.hud_gate import FaultCode, GateResolutionAction, HudGateResult
from backend.vision.ports import CapturedFrame, OperationInterruptedError


def _make_frame(bgr_value: int = 128, frame_id: str = "f1") -> CapturedFrame:
    arr = np.full((64, 64, 3), bgr_value, dtype=np.uint8)
    return CapturedFrame(frame_bgr=arr, timestamp_s=10.0, frame_id=frame_id)


@dataclass
class _FakeFactStore:
    fresh_keys: set[str] = field(default_factory=set)
    providers: set[str] = field(default_factory=set)
    ensured: list[tuple[str, Any]] = field(default_factory=list)

    def is_fresh(self, fact_key: str, *, now_ms: int = 0, day_key: str = "") -> bool:
        _ = (now_ms, day_key)
        return fact_key in self.fresh_keys

    def get_provider_for_fact(self, fact_key: str) -> Any:
        return object() if fact_key in self.providers else None

    async def ensure_fact(
        self, fact_key: str, ctx: Any, *, hud_frame: Any = None
    ) -> None:
        _ = ctx
        self.ensured.append((fact_key, hud_frame))
        self.fresh_keys.add(fact_key)

    def snapshot_records(self) -> dict[str, Any]:
        return {}


class _StubRuntime:
    """满足 `PipelineRuntimePort` 的轻量测试桩。"""

    def __init__(self, *, config: TaskPipelineConfig | None = None) -> None:
        self.config = config or TaskPipelineConfig()
        self.hard_interrupt: str | None = None
        self.clean_checks: list[tuple[bool, CapturedFrame]] = []
        self.gate_results: list[HudGateResult] = []
        self.breaker_calls: list[dict[str, Any]] = []
        self.degraded_calls: list[dict[str, Any]] = []
        self.snapshot_path: str | None = "/tmp/fake_degraded.png"
        self.explicit_withdraw_reason: WithdrawReason | None = None
        self.external_jump_triggered: bool = False
        self._black_screen_retries: dict[tuple[str, str], int] = {}

    def raise_if_hard_interrupted(self, ctx: TaskExecutionContext) -> None:
        _ = ctx
        if self.hard_interrupt is not None:
            raise OperationInterruptedError(
                self.hard_interrupt, signal_kind=self.hard_interrupt
            )

    async def capture_and_check_clean_hud(
        self, ctx: TaskExecutionContext
    ) -> tuple[bool, CapturedFrame]:
        _ = ctx
        if self.clean_checks:
            return self.clean_checks.pop(0)
        return True, _make_frame()

    async def ensure_clean_hud_with_gate(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        _ = (ctx, stage, initial_frame)
        if self.gate_results:
            return self.gate_results.pop(0)
        return HudGateResult(passed=True, steps_taken=0, last_frame=_make_frame())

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
        self.breaker_calls.append(
            {
                "fault_code": fault_code,
                "reason": reason,
                "stage": stage,
                "module": module,
                "title": title,
            }
        )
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
        if getattr(exc, "fault_code", None) == FaultCode.AD_EXTERNAL_JUMP:
            self.external_jump_triggered = True
            await self.trip_circuit_breaker(
                ctx,
                fault_code=FaultCode.AD_EXTERNAL_JUMP,
                reason=str(exc),
                stage=f"{stage}:{task_id}",
                module=module_card or "福利",
            )

    async def capture_degraded_snapshot(
        self,
        ctx: TaskExecutionContext,
        *,
        stage: str,
        frame_bgr: Any = None,
    ) -> str | None:
        _ = (ctx, stage, frame_bgr)
        return self.snapshot_path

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
        _ = (ctx, frame_bgr)
        self.degraded_calls.append(
            {
                "task_id": descriptor.task_id,
                "reason": reason,
                "stage": stage,
                "module_card": module_card,
                "exception_type": exception_type,
                "snapshot_path": snapshot_path,
            }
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
        _ = ctx
        if dry_run:
            return WithdrawReason.DRY_RUN
        if recoverable_error:
            return WithdrawReason.RECOVERABLE_ERROR
        if entry_failed:
            return WithdrawReason.ENTRY_VERIFICATION_FAILED
        if self.explicit_withdraw_reason is not None:
            return self.explicit_withdraw_reason
        if draft is not None and draft.status is TaskOutcomeStatus.PREEMPTED:
            return WithdrawReason.PREEMPTED
        return WithdrawReason.COMPLETED

    @property
    def consecutive_black_screen_retries(self) -> dict[tuple[str, str], int]:
        return self._black_screen_retries


class _FakeClock:
    def __init__(self, now: int = 10_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def _make_ctx(
    *,
    clock: _FakeClock | None = None,
    fact_store: Any = None,
    with_ports: bool = True,
) -> TaskExecutionContext:
    clk = clock or _FakeClock()
    ports = object() if with_ports else None
    return TaskExecutionContext(
        account_id=1,
        epoch="ep-stage-test",
        day_key="2027-01-02",
        clock_fn=clk,
        ports=ports,
        fact_store=fact_store,
    )


class _SampleTask(BaseAutonomousTask):
    def __init__(
        self,
        task_id: str = "demo.mod:work",
        *,
        leaves_clean_hud: bool = True,
        panel_group: str = "",
        finish_scope: FinishScope = FinishScope.CYCLE,
        requires_facts: tuple[FactRequirement, ...] = (),
        eligibility: TaskEligibility | None = None,
        enter_result: EntryVerificationResult | Exception | None = None,
        execute_result: TaskExecutionDraft | Exception | None = None,
        withdraw_fn: Any = None,
        post_sync_fn: Any = None,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=f"示例任务({task_id})",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            finish_scope=finish_scope,
            leaves_clean_hud=leaves_clean_hud,
            panel_group=panel_group,
            requires_facts=requires_facts,
        )
        self._eligibility = eligibility or TaskEligibility.runnable()
        self._enter_result = enter_result or EntryVerificationResult.ok(
            target_name="demo_panel"
        )
        self._execute_result = execute_result or TaskExecutionDraft.completed(
            finish_scope=finish_scope,
            verified_noop=True,
        )
        self._withdraw_fn = withdraw_fn
        self._post_sync_fn = post_sync_fn
        self.withdraw_calls: list[WithdrawReason] = []

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        _ = view
        return self._eligibility

    async def enter(self, ctx: Any, *, session: Any = None) -> EntryVerificationResult:
        _ = (ctx, session)
        if isinstance(self._enter_result, BaseException):
            raise self._enter_result
        return self._enter_result

    async def execute(
        self, ctx: Any, *, entry: EntryVerificationResult, session: Any = None
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        if isinstance(self._execute_result, BaseException):
            raise self._execute_result
        return self._execute_result

    async def withdraw(
        self, ctx: Any, *, reason: WithdrawReason, session: Any = None
    ) -> None:
        self.withdraw_calls.append(reason)
        if self._withdraw_fn is not None:
            res = self._withdraw_fn(ctx, reason=reason, session=session)
            if hasattr(res, "__await__"):
                await res

    async def post_withdraw_sync(
        self, ctx: Any, *, reason: WithdrawReason, session: Any = None
    ) -> Any:
        if self._post_sync_fn is not None:
            res = self._post_sync_fn(ctx, reason=reason, session=session)
            if hasattr(res, "__await__"):
                return await res
            return res
        return None


# ---------------------------------------------------------------------------
# Stage 1: PreflightStage
# ---------------------------------------------------------------------------


def test_preflight_stage_short_circuits_non_runnable_and_missing_hard_facts() -> None:
    runtime = _StubRuntime()
    stage = PreflightStage(runtime)

    # 1. WAITING_SCHEDULE 直接短路
    ctx = _make_ctx()
    rec = PipelineStageRecorder()
    unit_wait = _SampleTask(
        eligibility=TaskEligibility.waiting_schedule(wake_at_ms=55_000, reason="冷却中")
    )
    report = stage.run(
        unit_wait,
        ctx,
        skip_preflight=False,
        auto_fulfill_builtin_facts=True,
        dry_run=False,
        recorder=rec,
    )
    assert report is not None
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.wake_at_ms == 55_000
    assert rec.timings[-1].status == "skipped"

    # 2. 缺失非内置硬前置事实 -> WAITING_FACT 阻塞
    fs = _FakeFactStore(fresh_keys=set(), providers={"builtin.fact"})
    ctx_block = _make_ctx(fact_store=fs)
    rec_block = PipelineStageRecorder()
    unit_req = _SampleTask(
        requires_facts=(
            FactRequirement(fact_key="builtin.fact", hard=True),
            FactRequirement(fact_key="external.missing", hard=True),
        )
    )
    blocked = stage.run(
        unit_req,
        ctx_block,
        skip_preflight=False,
        auto_fulfill_builtin_facts=True,
        dry_run=False,
        recorder=rec_block,
    )
    assert blocked is not None
    assert blocked.outcome.status is TaskOutcomeStatus.WAITING_FACT
    assert "external.missing" in blocked.outcome.wait_summary
    assert rec_block.timings[-1].status == "blocked"

    # 3. 仅缺内置硬事实且允许自动补齐 -> 放行返回 None
    rec_pass = PipelineStageRecorder()
    unit_builtin = _SampleTask(
        requires_facts=(FactRequirement(fact_key="builtin.fact", hard=True),)
    )
    passed = stage.run(
        unit_builtin,
        ctx_block,
        skip_preflight=False,
        auto_fulfill_builtin_facts=True,
        dry_run=False,
        recorder=rec_pass,
    )
    assert passed is None
    assert rec_pass.timings[-1].status == "ok"


# ---------------------------------------------------------------------------
# Stage 2: EntryGateStage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_entry_gate_stage_verifies_hud_fulfills_builtin_facts_and_trips_on_failure() -> None:
    runtime = _StubRuntime()
    dirty_frame = _make_frame(50, frame_id="dirty")
    clean_frame = _make_frame(200, frame_id="clean")
    runtime.clean_checks.append((False, dirty_frame))
    runtime.gate_results.append(
        HudGateResult(passed=True, steps_taken=1, last_frame=clean_frame)
    )
    fs = _FakeFactStore(fresh_keys=set(), providers={"hud.top_bar"})
    ctx = _make_ctx(fact_store=fs)
    session = PanelBatchSession(panel_group="grp", primary_task_id="demo.mod:work")
    unit = _SampleTask(
        panel_group="grp",
        requires_facts=(FactRequirement(fact_key="hud.top_bar", hard=True),),
    )
    rec = PipelineStageRecorder()

    frame = await EntryGateStage(runtime).run(
        unit,
        ctx,
        session=session,
        auto_fulfill_builtin_facts=True,
        recorder=rec,
    )
    assert frame is clean_frame
    assert session.shared_state["entry_clean_frame"] is clean_frame
    assert fs.ensured == [("hud.top_bar", clean_frame)]
    assert rec.timings[-1].status == "ok"

    # 门禁失败必须触发安全熔断
    runtime.clean_checks.append((False, dirty_frame))
    runtime.gate_results.append(
        HudGateResult(
            passed=False,
            steps_taken=2,
            fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
            reason="未知全屏阻挡",
            last_frame=dirty_frame,
        )
    )
    with pytest.raises(CircuitBreakerTrippedError):
        await EntryGateStage(runtime).run(
            unit,
            ctx,
            session=None,
            auto_fulfill_builtin_facts=False,
            recorder=PipelineStageRecorder(),
        )
    assert runtime.breaker_calls[-1]["fault_code"] is FaultCode.UNKNOWN_BLOCKING_MODAL


# ---------------------------------------------------------------------------
# Stage 3: EnterStage & Stage 4: ExecuteStage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_stage_in_place_noop_and_recoverable_vs_fatal_exceptions() -> None:
    runtime = _StubRuntime()
    stage = EnterStage(runtime)
    ctx = _make_ctx()

    # 原地任务自动 no-op
    rec = PipelineStageRecorder()
    in_place_unit = _SampleTask(leaves_clean_hud=False)
    res_in_place = await stage.run(
        in_place_unit, ctx, session=None, module_card="", recorder=rec
    )
    assert res_in_place.entry_result.skipped_in_place is True
    assert res_in_place.recoverable_exc is None
    assert rec.timings[-1].status == "skipped"

    # 可恢复异常转 failed entry_result
    err_unit = _SampleTask(enter_result=RuntimeError("入口按钮未命中"))
    res_err = await stage.run(
        err_unit, ctx, session=None, module_card="基地", recorder=PipelineStageRecorder()
    )
    assert res_err.entry_result.verified is False
    assert isinstance(res_err.recoverable_exc, RuntimeError)
    assert res_err.recoverable_stage == "enter"

    # 硬中断异常直接穿透
    fatal_unit = _SampleTask(
        enter_result=OperationInterruptedError("human_yield", signal_kind="human_yield")
    )
    with pytest.raises(OperationInterruptedError):
        await stage.run(
            fatal_unit, ctx, session=None, module_card="", recorder=PipelineStageRecorder()
        )


@pytest.mark.asyncio
async def test_execute_stage_skips_on_entry_failure_or_dry_run_and_logs_on_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _StubRuntime()
    stage = ExecuteStage(runtime)
    ctx = _make_ctx()
    unit = _SampleTask(execute_result=ValueError("模拟执行异常"))

    # 进场失败时跳过 execute
    rec_skip = PipelineStageRecorder()
    res_skip = await stage.run(
        unit,
        ctx,
        entry_result=EntryVerificationResult.failed("进场失败"),
        session=None,
        dry_run=False,
        prior_recoverable_exc=None,
        prior_recoverable_stage="",
        module_card="基地",
        recorder=rec_skip,
    )
    assert res_skip.draft is None
    assert rec_skip.timings[-1].detail == "entry_verification_failed"

    # dry_run 零点击跳过
    rec_dry = PipelineStageRecorder()
    res_dry = await stage.run(
        unit,
        ctx,
        entry_result=EntryVerificationResult.ok("panel"),
        session=None,
        dry_run=True,
        prior_recoverable_exc=None,
        prior_recoverable_stage="",
        module_card="基地",
        recorder=rec_dry,
    )
    assert res_dry.draft is not None
    assert res_dry.draft.verified_noop is True
    assert rec_dry.timings[-1].detail == "dry_run"

    # 异常捕获且保持 `backend.engine.core.executor` warning logger 名称兼容
    with caplog.at_level(logging.WARNING):
        caplog.clear()
        res_err = await stage.run(
            unit,
            ctx,
            entry_result=EntryVerificationResult.ok("panel"),
            session=None,
            dry_run=False,
            prior_recoverable_exc=None,
            prior_recoverable_stage="",
            module_card="基地",
            recorder=PipelineStageRecorder(),
        )
    assert isinstance(res_err.recoverable_exc, ValueError)
    assert res_err.recoverable_stage == "execute"
    assert any(
        r.name == "backend.engine.core.executor" and r.levelno == logging.WARNING
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# Stage 5: JudgeStage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_judge_stage_handles_primary_and_independent_peer_judging() -> None:
    runtime = _StubRuntime()
    stage = JudgeStage(runtime)
    ctx = _make_ctx()

    primary = _SampleTask(
        "demo.mod:primary",
        panel_group="shared_panel",
        finish_scope=FinishScope.DAILY,
    )
    peer_ok = _SampleTask(
        "demo.mod:peer_ok",
        panel_group="shared_panel",
        finish_scope=FinishScope.DAILY,
    )
    peer_bad = _SampleTask(
        "demo.mod:peer_bad",
        panel_group="shared_panel",
        finish_scope=FinishScope.DAILY,
    )

    committed: list[str] = []
    draft = TaskExecutionDraft.completed(
        finish_scope=FinishScope.DAILY,
        claimed_made_progress=True,
        action_evidences=(ActionEvidence(kind="claim", delta=1),),
        daily_exhaustion=DailyExhaustionEvidence(
            kind="remaining_zero", remaining=0, observed_text="0/3"
        ),
        daily_commit_fn=lambda: committed.append("primary"),
        peer_drafts={
            "demo.mod:peer_ok": TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="remaining_zero", remaining=0, observed_text="已领完"
                ),
                daily_commit_fn=lambda: committed.append("peer_ok"),
            ),
            # 假阳性 daily（无证据）：仅降级该兄弟，不影响主任务与 peer_ok
            "demo.mod:peer_bad": TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                daily_commit_fn=lambda: committed.append("peer_bad"),
            ),
            # 同模块非 panel_group 兄弟定时重排联动
            "demo.mod:repair": TaskExecutionDraft.waiting_schedule(
                wake_at_ms=88_000, wait_summary="触发修船"
            ),
        },
    )

    judged = await stage.run(
        primary,
        ctx,
        entry_result=EntryVerificationResult.ok("shared_panel"),
        draft=draft,
        recoverable_exc=None,
        recoverable_stage="",
        active_peers=(peer_ok, peer_bad),
        dry_run=False,
        module_card="演示卡",
        recorder=PipelineStageRecorder(),
    )

    assert judged.outcome.status is TaskOutcomeStatus.COMPLETED
    assert judged.outcome.finish_scope is FinishScope.DAILY
    assert judged.pending_daily_commit is not None
    assert judged.peer_outcomes["demo.mod:peer_ok"].status is TaskOutcomeStatus.COMPLETED
    assert judged.peer_outcomes["demo.mod:peer_bad"].status is TaskOutcomeStatus.DEGRADED
    assert judged.peer_outcomes["demo.mod:repair"].status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert judged.peer_outcomes["demo.mod:repair"].wake_at_ms == 88_000
    assert [pid for pid, _ in judged.pending_peer_daily_commits] == ["demo.mod:peer_ok"]
    assert any(c["task_id"] == "demo.mod:peer_bad" for c in runtime.degraded_calls)
    assert committed == []  # 严格延后至 Stage 6 后落盘


# ---------------------------------------------------------------------------
# Stage 6: WithdrawAndExitGateStage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_withdraw_and_exit_gate_stage_handles_popup_exemption_and_black_screen_pardon() -> None:
    clock = _FakeClock(20_000)
    runtime = _StubRuntime(
        config=TaskPipelineConfig(
            max_consecutive_black_screen_retries=1,
            black_screen_retry_delay_s=30.0,
        )
    )
    stage = WithdrawAndExitGateStage(runtime)
    ctx = _make_ctx(clock=clock)

    # 1. 外部系统突发弹窗白名单豁免 + 延迟日台账落盘
    committed: list[str] = []
    unit = _SampleTask("demo.mod:claim", finish_scope=FinishScope.DAILY)
    runtime.clean_checks.extend(
        [
            (False, _make_frame(120, frame_id="in_panel")),
            (False, _make_frame(120, frame_id="popup_frame")),
        ]
    )
    runtime.gate_results.append(
        HudGateResult(
            passed=True,
            steps_taken=1,
            actions=(
                GateResolutionAction(
                    step=1,
                    priority="P1",
                    action="dismiss_promo_modal_close_x",
                    coords=((0.9, 0.1),),
                    frame_id="popup_frame",
                    detail="关闭活动弹窗",
                ),
            ),
            last_frame=_make_frame(200, frame_id="clean_after_popup"),
        )
    )
    judged = await JudgeStage(runtime).run(
        unit,
        ctx,
        entry_result=EntryVerificationResult.ok("panel"),
        draft=TaskExecutionDraft.completed(
            finish_scope=FinishScope.DAILY,
            daily_exhaustion=DailyExhaustionEvidence(
                kind="remaining_zero", remaining=0, observed_text="0/1"
            ),
            daily_commit_fn=lambda: committed.append("done"),
        ),
        recoverable_exc=None,
        recoverable_stage="",
        active_peers=(),
        dry_run=False,
        module_card="演示卡",
        recorder=PipelineStageRecorder(),
    )

    rec = PipelineStageRecorder()
    final_res = await stage.run(
        unit,
        ctx,
        entry_result=EntryVerificationResult.ok("panel"),
        draft=None,
        recoverable_exc=None,
        judged=judged,
        session=None,
        dry_run=False,
        module_card="演示卡",
        recorder=rec,
    )
    assert unit.withdraw_calls == [WithdrawReason.COMPLETED]
    assert final_res.exit_gate_fallback_used is False
    assert final_res.outcome.status is TaskOutcomeStatus.COMPLETED
    assert committed == ["done"]

    # 2. 黑屏自动重载恢复豁免降级（第 1/1 次转 WAITING_SCHEDULE 稍后重试）
    unit_bs = _SampleTask("demo.mod:blackscreen")
    runtime.clean_checks.extend(
        [
            (False, _make_frame(0, frame_id="black_pre")),
            (False, _make_frame(0, frame_id="black_post")),
        ]
    )
    runtime.gate_results.append(
        HudGateResult(
            passed=True,
            steps_taken=1,
            recovery_kind="black_screen_reload",
            last_frame=_make_frame(200, frame_id="reloaded"),
        )
    )
    judged_err = await JudgeStage(runtime).run(
        unit_bs,
        ctx,
        entry_result=EntryVerificationResult.failed("黑屏无法验真"),
        draft=None,
        recoverable_exc=None,
        recoverable_stage="",
        active_peers=(),
        dry_run=False,
        module_card="演示卡",
        recorder=PipelineStageRecorder(),
    )
    res_pardon = await stage.run(
        unit_bs,
        ctx,
        entry_result=EntryVerificationResult.failed("黑屏无法验真"),
        draft=None,
        recoverable_exc=None,
        judged=judged_err,
        session=None,
        dry_run=False,
        module_card="演示卡",
        recorder=PipelineStageRecorder(),
    )
    assert res_pardon.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert res_pardon.outcome.wake_at_ms == 50_000
    assert res_pardon.degraded_reason_to_report is None
    assert runtime.consecutive_black_screen_retries[(ctx.epoch, unit_bs.descriptor.task_id)] == 1
