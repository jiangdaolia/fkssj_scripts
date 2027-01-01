"""一等自治任务单元六阶段强制门禁执行器与三档正交证据裁决引擎（ADR-0014）。

六阶段强制管线：
    preflight -> entry_gate -> enter -> execute -> judge -> withdraw + exit_gate

核心安全与裁决红线：
1. 外层硬中断（人工退让、手动暂停、停止托管、急停、跨出托管窗）零额外点击直接穿透，绝不调用 withdraw；
2. 内层软抢占、单任务暂停、配置热关闭与可恢复异常必经幂等规范撤退四规则与出场干净 HUD 强验真；
3. 进场正交验真失败严禁进入 execute，直转 withdraw 并记入本会话任务降级；
4. 三档正交证据硬裁决杜绝无正向证据标 daily 与无状态跃迁标 made_progress=True。
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import CycleContext, TaskExecutionContext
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
from backend.engine.minigame_recovery import detect_black_screen
from backend.engine.rewarded_ad_ledger import extract_external_jump_fault
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
)
from backend.vision.hud_gate import FaultCode, HudGate, HudGateResult
from backend.vision.ports import CapturedFrame, OperationInterruptedError

logger = logging.getLogger(__name__)

DEFAULT_WITHDRAW_TIMEOUT_S: float = 15.0
DEFAULT_MAX_CONSECUTIVE_NO_CHANGE: int = 3
DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES: int = 2
DEFAULT_BLACK_SCREEN_RETRY_DELAY_S: float = 30.0


@dataclass(frozen=True)
class TaskPipelineConfig:
    """六阶段执行器运行参数。"""

    withdraw_timeout_s: float = DEFAULT_WITHDRAW_TIMEOUT_S
    max_consecutive_no_change: int = DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
    enforce_hud_gates: bool = True
    record_degradation_on_safety: bool = True
    max_consecutive_black_screen_retries: int = DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES
    black_screen_retry_delay_s: float = DEFAULT_BLACK_SCREEN_RETRY_DELAY_S

    def __post_init__(self) -> None:
        if self.withdraw_timeout_s <= 0.0:
            raise ValueError(f"withdraw_timeout_s 必须为正数: {self.withdraw_timeout_s!r}")
        if self.max_consecutive_no_change < 1:
            raise ValueError(
                f"max_consecutive_no_change 必须 >= 1: {self.max_consecutive_no_change!r}"
            )
        if self.max_consecutive_black_screen_retries < 0:
            raise ValueError(
                "max_consecutive_black_screen_retries 必须 >= 0: "
                f"{self.max_consecutive_black_screen_retries!r}"
            )
        if self.black_screen_retry_delay_s <= 0.0:
            raise ValueError(
                f"black_screen_retry_delay_s 必须为正数: {self.black_screen_retry_delay_s!r}"
            )


@dataclass
class PanelBatchSession:
    """同 `panel_group` 任务合并进场时的共享会话句柄（单任务独立运行下严格禁止批处理）。"""

    panel_group: str
    primary_task_id: str
    peer_task_ids: tuple[str, ...] = ()
    allow_panel_batch: bool = False
    dry_run: bool = False
    shared_state: dict[str, Any] = field(default_factory=dict)

    @property
    def all_task_ids(self) -> tuple[str, ...]:
        if not self.allow_panel_batch or not self.peer_task_ids:
            return (self.primary_task_id,)
        return (self.primary_task_id, *self.peer_task_ids)


def judge_task_draft(
    descriptor: TaskDescriptor,
    entry: EntryVerificationResult,
    draft: TaskExecutionDraft,
    *,
    max_consecutive_no_change: int = DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
) -> tuple[TaskExecutionOutcome, TaskEvidenceReport, bool]:
    """内核三档正交证据硬裁决（纯函数，无副作用）。

    Returns:
        `(outcome, evidence_report, should_commit_daily)`
    """
    notes: list[str] = []
    judge_rejected_daily = False
    judge_rejected_progress = False
    should_commit_daily = False

    valid_transitions = [ev for ev in draft.action_evidences if ev.has_state_transition]
    has_valid_transition = len(valid_transitions) > 0

    no_change_limit_hit = bool(
        draft.no_change_limit_hit
        or (
            draft.no_change_attempts >= max_consecutive_no_change
            and not has_valid_transition
        )
    )
    if no_change_limit_hit and not has_valid_transition:
        notes.append(
            f"单动作连续无变化达到上限({draft.no_change_attempts}/{max_consecutive_no_change})，禁止虚报进展"
        )

    # 规则 2：严禁无状态跃迁证据标 made_progress=True
    if draft.claimed_made_progress and not has_valid_transition:
        judge_rejected_progress = True
        final_made_progress = False
        notes.append("缺少可审计前后状态跃迁正交证据，已驳回 made_progress=True")
    else:
        final_made_progress = bool(draft.claimed_made_progress and has_valid_transition)

    # 规则 1：严禁无正向耗尽/上限证据标 FinishScope.DAILY
    effective_scope = draft.finish_scope
    if (
        draft.status is TaskOutcomeStatus.COMPLETED
        and effective_scope is None
        and descriptor.finish_scope is FinishScope.DAILY
    ):
        effective_scope = FinishScope.DAILY

    final_status = draft.status
    final_scope = effective_scope
    final_error = draft.error_reason

    if final_status is TaskOutcomeStatus.COMPLETED and final_scope is FinishScope.DAILY:
        daily_ev = draft.daily_exhaustion
        ledger_trusted = daily_ev is not None and daily_ev.source == "daily_ledger"
        entry_ok = entry.verified or ledger_trusted
        if daily_ev is None:
            judge_rejected_daily = True
            notes.append("声明当日完结(daily)但未提供 DailyExhaustionEvidence，已转任务降级")
        elif not entry_ok:
            judge_rejected_daily = True
            notes.append("目标界面未通过正交进场验真，拒绝判定当日完结(daily)并转任务降级")
        elif daily_ev.ocr_empty:
            judge_rejected_daily = True
            notes.append("OCR 空读严禁判定当日完结(daily)，已转任务降级且不写入当日台账")
        elif daily_ev.unclassified_text:
            judge_rejected_daily = True
            notes.append("文案无法分类严禁判定当日完结(daily)，已转任务降级且不写入当日台账")
        elif not daily_ev.is_positive_evidence:
            judge_rejected_daily = True
            notes.append("耗尽证据不满足正向判定标准，拒绝标 daily 并转任务降级")
        else:
            should_commit_daily = True

        if judge_rejected_daily:
            final_status = TaskOutcomeStatus.DEGRADED
            final_scope = None
            final_error = "; ".join(notes)

    elif (
        final_status is TaskOutcomeStatus.WAITING_SCHEDULE
        and draft.persistent_schedule
        and draft.daily_commit_fn is not None
    ):
        daily_ev = draft.daily_exhaustion
        if daily_ev is not None:
            ledger_trusted = daily_ev.source == "daily_ledger"
            entry_ok = entry.verified or ledger_trusted
            if not entry_ok:
                judge_rejected_daily = True
                notes.append("目标界面未通过正交进场验真，拒绝写入持久化耗尽冷却并转任务降级")
            elif daily_ev.ocr_empty:
                judge_rejected_daily = True
                notes.append("OCR 空读严禁写入持久化耗尽冷却，已转任务降级")
            elif daily_ev.unclassified_text:
                judge_rejected_daily = True
                notes.append("文案无法分类严禁写入持久化耗尽冷却，已转任务降级")
            elif not daily_ev.is_positive_evidence:
                judge_rejected_daily = True
                notes.append("耗尽证据不满足正向判定标准，拒绝写入持久化耗尽冷却并转任务降级")
            else:
                should_commit_daily = True

            if judge_rejected_daily:
                final_status = TaskOutcomeStatus.DEGRADED
                final_scope = None
                final_error = "; ".join(notes)
        else:
            should_commit_daily = True

    # 规则 3：区分「已验真无事可做」静默完结与「有目标无净增量」no_progress 收敛
    if (
        final_status in (TaskOutcomeStatus.COMPLETED, TaskOutcomeStatus.WAITING_SCHEDULE)
        and not final_made_progress
        and draft.verified_noop
        and entry.verified
    ):
        if draft.verified_noop_reason:
            notes.append(f"已验真无事可做静默完结: {draft.verified_noop_reason}")
        else:
            notes.append("已验真无事可做静默完结")
    elif (draft.unmet_goal_without_progress or no_change_limit_hit) and not final_made_progress:
        notes.append("存在明确目标或需求缺口但无净增量，归口 no_progress 收敛")

    if final_status is TaskOutcomeStatus.COMPLETED:
        outcome = TaskExecutionOutcome.completed(
            finish_scope=final_scope,
            made_progress=final_made_progress,
            event=draft.event,
        )
    elif final_status is TaskOutcomeStatus.WAITING_FACT:
        outcome = TaskExecutionOutcome.waiting_fact(
            wait_summary=draft.wait_summary,
            made_progress=final_made_progress,
            event=draft.event,
        )
    elif final_status is TaskOutcomeStatus.WAITING_SCHEDULE:
        if draft.wake_at_ms is None:
            outcome = TaskExecutionOutcome.degraded(
                "WAITING_SCHEDULE 缺少 wake_at_ms",
                made_progress=final_made_progress,
                event=draft.event,
            )
            notes.append("WAITING_SCHEDULE 缺少 wake_at_ms，转任务降级")
        else:
            outcome = TaskExecutionOutcome.waiting_schedule(
                wake_at_ms=draft.wake_at_ms,
                persistent=draft.persistent_schedule,
                wait_summary=draft.wait_summary,
                made_progress=final_made_progress,
                event=draft.event,
            )
    elif final_status is TaskOutcomeStatus.PREEMPTED:
        outcome = TaskExecutionOutcome.preempted(
            made_progress=final_made_progress,
            resume_context=draft.resume_context,
            event=draft.event,
        )
    else:
        outcome = TaskExecutionOutcome.degraded(
            final_error or "子任务执行异常",
            made_progress=final_made_progress,
            event=draft.event,
        )

    evidence_report = TaskEvidenceReport(
        entry_verified=entry.verified,
        entry_target=entry.target_name,
        action_evidences=tuple(draft.action_evidences),
        daily_exhaustion=draft.daily_exhaustion,
        verified_noop=bool(draft.verified_noop and entry.verified),
        verified_noop_reason=draft.verified_noop_reason,
        unmet_goal_without_progress=bool(
            (draft.unmet_goal_without_progress or no_change_limit_hit)
            and not final_made_progress
        ),
        no_change_attempts=draft.no_change_attempts,
        no_change_limit_hit=no_change_limit_hit,
        judge_rejected_daily=judge_rejected_daily,
        judge_rejected_progress=judge_rejected_progress,
        judge_notes=tuple(notes),
    )
    return outcome, evidence_report, should_commit_daily


# 仅当 exit_gate 补跑 HudGate 消解的全部动作都属于外部系统突发/跨天/推广/随机事件弹窗时，
# 视为任务已正常退回主界面但恰好遭遇系统级弹窗，不将该任务误判为本会话局部降级。
_EXIT_GATE_EXTERNAL_POPUP_ACTIONS: frozenset[str] = frozenset(
    {
        "dismiss_cross_day_poster",
        "dismiss_promo_poster_dim_margin",
        "dismiss_mid_activity_banner",
        "dismiss_promo_modal_close_x",
        "dismiss_activity_countdown_poster",
        "resolve_resident_choice_event",
    }
)


def _is_external_system_popup_only(gate_res: HudGateResult) -> bool:
    """判断 HudGate 兜底是否仅消解了明确的白名单外部系统级突发弹窗。"""
    if not gate_res.passed or gate_res.recovery_kind or not gate_res.actions:
        return False
    return all(action.action in _EXIT_GATE_EXTERNAL_POPUP_ACTIONS for action in gate_res.actions)


def _is_zero_click_hud_settled(gate_res: HudGateResult) -> bool:
    """判断 HudGate 兜底是否在零点击、无重载下仅经防抖复检即自然落回干净主界面。"""
    return bool(
        gate_res.passed
        and not gate_res.recovery_kind
        and gate_res.steps_taken == 0
        and not gate_res.actions
    )


def _is_black_screen_reload_recovery(gate_res: HudGateResult) -> bool:
    """判断 exit_gate 是否由外部小游戏画布黑屏触发自动重载小程序并成功恢复干净主界面。"""
    return bool(gate_res.passed and gate_res.recovery_kind == "black_screen_reload")


class TaskPipelineExecutor:
    """调度器与单任务独立运行器共用的六阶段强制门禁执行引擎（ADR-0014）。"""

    def __init__(
        self,
        *,
        config: TaskPipelineConfig | None = None,
        hud_gate_factory: Callable[[TaskExecutionContext], HudGate] | None = None,
        preempt_reason_fn: Callable[[TaskExecutionContext], WithdrawReason | None] | None = None,
    ) -> None:
        self.config = config if config is not None else TaskPipelineConfig()
        self._hud_gate_factory = hud_gate_factory
        self._preempt_reason_fn = preempt_reason_fn
        self._consecutive_black_screen_retries: dict[tuple[str, str], int] = {}

    # ------------------------------------------------------------------
    # Interrupt, HudGate & Degradation Helpers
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

    def _raise_if_hard_interrupted(self, ctx: TaskExecutionContext) -> None:
        reason = self._check_hard_interrupt(ctx)
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    async def _run_sync(self, ctx: TaskExecutionContext, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        is_virtual = bool(
            ctx.ports is not None and getattr(ctx.ports.clock, "is_virtual", False)
        )
        if is_virtual or ctx.ports is None:
            return fn(*args, **kwargs)
        return await asyncio.to_thread(fn, *args, **kwargs)

    def _get_hud_gate(self, ctx: TaskExecutionContext) -> HudGate:
        if ctx.safety is not None and getattr(ctx.safety, "hud_gate", None) is not None:
            return ctx.safety.hud_gate
        if self._hud_gate_factory is not None:
            return self._hud_gate_factory(ctx)
        assert ctx.ports is not None
        return HudGate(ctx.ports, interrupt_check=lambda: self._check_hard_interrupt(ctx))

    async def capture_and_check_clean_hud(
        self,
        ctx: TaskExecutionContext,
    ) -> tuple[bool, CapturedFrame]:
        """无点击检测当前帧是否已处于干净主界面（四锚点命中 + 无红返回 + 无缺货模态 + 无强制引导）。"""
        self._raise_if_hard_interrupted(ctx)
        assert ctx.ports is not None
        frame = await self._run_sync(ctx, ctx.ports.window.capture_frame)
        self._raise_if_hard_interrupted(ctx)

        gate = self._get_hud_gate(ctx)
        tutorial_reason = await self._run_sync(ctx, gate.detect_forced_tutorial, frame)
        if tutorial_reason is not None:
            return False, frame

        hud_check = await self._run_sync(ctx, ctx.ports.vision.check_clean_hud, frame.frame_bgr)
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
        self._raise_if_hard_interrupted(ctx)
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
        resolved_bgr = frame_bgr if frame_bgr is not None else (
            frame.frame_bgr if frame is not None else None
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

    async def _maybe_trip_external_jump_breaker(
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
            frame=jump_fault.frame if isinstance(jump_fault.frame, CapturedFrame) else None,
            frame_bgr=jump_fault.frame_bgr,
            module=module_card or "福利",
            title=jump_fault.title,
        )

    async def _capture_degraded_snapshot(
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

    async def _record_degraded(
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

    def _resolve_withdraw_reason(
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

    @staticmethod
    def _record_timing(
        timings: list[StageTiming],
        *,
        stage: str,
        started_ms: int,
        ended_ms: int,
        status: str,
        detail: str = "",
    ) -> None:
        timings.append(
            StageTiming(
                stage=stage,
                started_at_ms=started_ms,
                ended_at_ms=ended_ms,
                duration_ms=max(0, ended_ms - started_ms),
                status=status,
                detail=detail,
            )
        )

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
            ctx
            if isinstance(ctx, TaskExecutionContext)
            else TaskExecutionContext.from_cycle_context(ctx, module_id=mod_id)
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

        timings: list[StageTiming] = []
        warnings: list[str] = []

        def _notify_stage(stage_name: str) -> None:
            if stage_observer is not None:
                stage_observer(stage_name)

        try:
            # ----------------------------------------------------------
            # Stage 1: preflight（纯内存资格评估，零截帧零点击）
            # ----------------------------------------------------------
            _notify_stage("preflight")
            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            if not skip_preflight:
                elig = unit.evaluate_eligibility(task_ctx.to_eligibility_view())
                if elig.status is not TaskEligibilityStatus.RUNNABLE:
                    t1 = task_ctx.now_ms()
                    self._record_timing(
                        timings,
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
                        stage_timings=tuple(timings),
                        dry_run=bool(dry_run),
                        panel_group=desc.panel_group,
                    )
                if task_ctx.fact_store is not None and desc.requires_facts:
                    is_fresh_fn = getattr(task_ctx.fact_store, "is_fresh", None)
                    get_prov_fn = getattr(task_ctx.fact_store, "get_provider_for_fact", None)
                    if callable(is_fresh_fn):
                        missing_hard_facts: list[str] = []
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
                            missing_hard_facts.append(req.fact_key)
                        if missing_hard_facts:
                            t1 = task_ctx.now_ms()
                            detail = f"missing_required_facts: {', '.join(missing_hard_facts)}"
                            self._record_timing(
                                timings,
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
                                stage_timings=tuple(timings),
                                dry_run=bool(dry_run),
                                panel_group=desc.panel_group,
                            )
            self._record_timing(
                timings,
                stage="preflight",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="ok",
                detail="skipped_by_caller" if skip_preflight else "runnable",
            )

            # ----------------------------------------------------------
            # Stage 2: entry_gate（内核强制干净 HUD 门禁）
            # ----------------------------------------------------------
            _notify_stage("entry_gate")
            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            entry_clean_frame: CapturedFrame | None = None
            if self.config.enforce_hud_gates and task_ctx.ports is not None:
                is_clean, frame = await self.capture_and_check_clean_hud(task_ctx)
                if not is_clean:
                    gate_res = await self.ensure_clean_hud_with_gate(
                        task_ctx,
                        stage=f"entry_gate:{task_id}",
                        initial_frame=frame,
                    )
                    if not gate_res.passed:
                        self._record_timing(
                            timings,
                            stage="entry_gate",
                            started_ms=t0,
                            ended_ms=task_ctx.now_ms(),
                            status="circuit_breaker",
                            detail=gate_res.reason,
                        )
                        await self.trip_circuit_breaker(
                            task_ctx,
                            fault_code=gate_res.fault_code or FaultCode.UNKNOWN_BLOCKING_MODAL,
                            reason=gate_res.reason or f"任务 {task_id} 入场干净 HUD 门禁失败",
                            stage=f"entry_gate:{task_id}",
                            frame=gate_res.last_frame or frame,
                        )
                    entry_clean_frame = gate_res.last_frame or frame
                else:
                    entry_clean_frame = frame
            if session is not None and entry_clean_frame is not None:
                session.shared_state["entry_clean_frame"] = entry_clean_frame
            self._record_timing(
                timings,
                stage="entry_gate",
                started_ms=t0,
                ended_ms=task_ctx.now_ms(),
                status="ok" if (self.config.enforce_hud_gates and task_ctx.ports is not None) else "skipped",
                detail="clean_hud_verified" if (self.config.enforce_hud_gates and task_ctx.ports is not None) else "no_ports",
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
                            not is_fresh_fn(req.fact_key, now_ms=task_ctx.now_ms(), day_key=task_ctx.day_key)
                            and get_prov_fn(req.fact_key) is not None
                        ):
                            await ensure_fn(
                                req.fact_key,
                                task_ctx,
                                hud_frame=entry_clean_frame,
                            )

            # ----------------------------------------------------------
            # Stage 3: enter（离场进场导航 + 目标界面正交验真；原地自动 no-op）
            # ----------------------------------------------------------
            _notify_stage("enter")
            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            entry_result: EntryVerificationResult
            recoverable_exc: Exception | None = None
            recoverable_stage: str = ""

            if not desc.leaves_clean_hud:
                entry_result = EntryVerificationResult.in_place(target_name=task_id)
                self._record_timing(
                    timings,
                    stage="enter",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="skipped",
                    detail="in_place_noop",
                )
            else:
                try:
                    raw_entry = unit.enter(task_ctx, session=session)
                    entry_result = (
                        await raw_entry if inspect.isawaitable(raw_entry) else raw_entry
                    )
                except FATAL_PASSTHROUGH_EXCEPTIONS:
                    # 外层硬中断 / 熔断 / 禁区误点：直接穿透，绝不触发 withdraw
                    raise
                except Exception as exc:
                    await self._maybe_trip_external_jump_breaker(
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
                self._record_timing(
                    timings,
                    stage="enter",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="ok" if entry_result.verified else "failed",
                    detail=entry_result.target_name if entry_result.verified else entry_result.reason,
                )

            # ----------------------------------------------------------
            # Stage 4: execute（主体动作循环与证据采集；进场失败绝不执行；dry_run 跳过）
            # ----------------------------------------------------------
            _notify_stage("execute")
            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            draft: TaskExecutionDraft | None = None

            if recoverable_exc is not None or not entry_result.verified:
                self._record_timing(
                    timings,
                    stage="execute",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="skipped",
                    detail="entry_verification_failed",
                )
            elif dry_run:
                draft = TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="dry_run: 仅验真进场与规范撤退，零业务点击",
                )
                self._record_timing(
                    timings,
                    stage="execute",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="skipped",
                    detail="dry_run",
                )
            else:
                try:
                    raw_draft = unit.execute(task_ctx, entry=entry_result, session=session)
                    draft = (
                        await raw_draft if inspect.isawaitable(raw_draft) else raw_draft
                    )
                except FATAL_PASSTHROUGH_EXCEPTIONS:
                    # 外层硬中断红线：零点击穿透，绝不触发 withdraw
                    raise
                except Exception as exc:
                    await self._maybe_trip_external_jump_breaker(
                        task_ctx,
                        exc,
                        stage="execute",
                        task_id=task_id,
                        module_card=module_card,
                    )
                    recoverable_exc = exc
                    recoverable_stage = "execute"
                    draft = None
                    logger.warning(
                        "Task execution degraded (task_id=%s stage=%s account_id=%s): %s",
                        task_id,
                        recoverable_stage,
                        task_ctx.account_id,
                        exc,
                        exc_info=True,
                    )
                self._record_timing(
                    timings,
                    stage="execute",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="ok" if recoverable_exc is None else "failed",
                    detail="" if recoverable_exc is None else (str(recoverable_exc) or type(recoverable_exc).__name__),
                )

            # ----------------------------------------------------------
            # Stage 5: judge（三档正交证据硬裁决 + 同面板兄弟逐个独立裁决）
            # ----------------------------------------------------------
            _notify_stage("judge")
            t0 = task_ctx.now_ms()
            peer_outcomes: dict[str, TaskExecutionOutcome] = {}
            peer_reports: dict[str, TaskPipelineReport] = {}
            pending_daily_commit: Callable[[], Any] | None = None
            pending_peer_daily_commits: list[tuple[str, Callable[[], Any]]] = []
            degraded_reason_to_report: str | None = None
            degraded_stage_to_report = "judge"
            degraded_exc_type = ""
            degraded_snapshot_path: str | None = None

            if recoverable_exc is not None:
                err_msg = str(recoverable_exc) or type(recoverable_exc).__name__
                degraded_snapshot_path = await self._capture_degraded_snapshot(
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
                degraded_reason_to_report = err_msg
                degraded_stage_to_report = recoverable_stage
                degraded_exc_type = type(recoverable_exc).__name__
                self._record_timing(
                    timings,
                    stage="judge",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="degraded",
                    detail=err_msg,
                )
            elif not entry_result.verified:
                err_msg = entry_result.reason or f"任务 {task_id} 目标界面进场正交验真失败"
                degraded_snapshot_path = await self._capture_degraded_snapshot(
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
                degraded_reason_to_report = err_msg
                degraded_stage_to_report = "enter"
                self._record_timing(
                    timings,
                    stage="judge",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="degraded",
                    detail=err_msg,
                )
            else:
                assert draft is not None
                outcome, evidence_report, should_commit_daily = judge_task_draft(
                    desc,
                    entry_result,
                    draft,
                    max_consecutive_no_change=self.config.max_consecutive_no_change,
                )
                if should_commit_daily and draft.daily_commit_fn is not None and not dry_run:
                    # 严格延后至 Stage 6 withdraw + exit_gate 完整通过且未降级/熔断后才落盘
                    pending_daily_commit = draft.daily_commit_fn

                if outcome.status is TaskOutcomeStatus.DEGRADED:
                    degraded_reason_to_report = outcome.error_reason or "证据裁决降级"
                    degraded_stage_to_report = "judge"
                    if outcome.snapshot_path is None:
                        degraded_snapshot_path = await self._capture_degraded_snapshot(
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
                        max_consecutive_no_change=self.config.max_consecutive_no_change,
                    )
                    if p_commit and peer_draft.daily_commit_fn is not None and not dry_run:
                        pending_peer_daily_commits.append((pid, peer_draft.daily_commit_fn))
                    if p_outcome.status is TaskOutcomeStatus.DEGRADED:
                        await self._record_degraded(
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

                self._record_timing(
                    timings,
                    stage="judge",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="degraded" if outcome.status is TaskOutcomeStatus.DEGRADED else "ok",
                    detail="; ".join(evidence_report.judge_notes),
                )

            # ----------------------------------------------------------
            # Stage 6: withdraw + exit_gate（幂等规范撤退四规则 + 出场强门禁）
            # ----------------------------------------------------------
            _notify_stage("withdraw")
            withdraw_reason = self._resolve_withdraw_reason(
                task_ctx,
                dry_run=dry_run,
                entry_failed=not entry_result.verified,
                recoverable_error=recoverable_exc is not None,
                draft=draft,
            )
            withdraw_called = False
            withdraw_timed_out = False
            exit_gate_fallback_used = False

            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            if not desc.leaves_clean_hud:
                self._record_timing(
                    timings,
                    stage="withdraw",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="skipped",
                    detail="in_place_noop",
                )
            else:
                # 规则 ①：首帧必检 check_clean_hud，已自动回主界面则零点击短路；
                # 若已检出小游戏纯黑渲染崩溃且具备自动重载恢复能力，直接短路至 exit_gate 触发重载，避免盲点黑屏画布。
                already_clean = False
                pre_withdraw_black_screen = False
                if self.config.enforce_hud_gates and task_ctx.ports is not None:
                    already_clean, pre_withdraw_frame = await self.capture_and_check_clean_hud(
                        task_ctx
                    )
                    if (
                        not already_clean
                        and task_ctx.safety is not None
                        and callable(getattr(task_ctx.safety, "try_recover_hud_gate_failure", None))
                        and detect_black_screen(pre_withdraw_frame.frame_bgr).is_black_screen
                    ):
                        pre_withdraw_black_screen = True

                if already_clean:
                    self._record_timing(
                        timings,
                        stage="withdraw",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="skipped",
                        detail="already_clean_hud_zero_click_short_circuit",
                    )
                elif pre_withdraw_black_screen:
                    self._record_timing(
                        timings,
                        stage="withdraw",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="skipped",
                        detail="black_screen_short_circuit_to_exit_gate",
                    )
                else:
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
                        await self._maybe_trip_external_jump_breaker(
                            task_ctx,
                            exc,
                            stage="withdraw",
                            task_id=task_id,
                            module_card=module_card,
                        )
                        withdraw_err = exc
                        warn_msg = f"任务 {task_id} withdraw 异常({type(exc).__name__}): {exc}"
                        warnings.append(warn_msg)
                        logger.warning(warn_msg, exc_info=True)

                    t1 = task_ctx.now_ms()
                    elapsed_s = max(0.0, (t1 - t0) / 1000.0)
                    # 规则 ④：15s 软抢占/规范撤退超时告警预算
                    if elapsed_s > self.config.withdraw_timeout_s:
                        withdraw_timed_out = True
                        timeout_msg = (
                            f"任务 {task_id} 规范撤退耗时 {elapsed_s:.2f}s 超过预算 "
                            f"{self.config.withdraw_timeout_s:.1f}s"
                        )
                        warnings.append(timeout_msg)
                        logger.warning(timeout_msg)

                    self._record_timing(
                        timings,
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

            # 规则 ③：exit_gate 出场干净 HUD 强验真与二级升级兜底
            _notify_stage("exit_gate")
            t0 = task_ctx.now_ms()
            self._raise_if_hard_interrupted(task_ctx)
            is_black_screen_recovery = False
            black_screen_pardoned = False
            if self.config.enforce_hud_gates and task_ctx.ports is not None:
                is_clean_after, after_frame = await self.capture_and_check_clean_hud(task_ctx)
                if not is_clean_after:
                    gate_res = await self.ensure_clean_hud_with_gate(
                        task_ctx,
                        stage=f"exit_gate:{task_id}",
                        initial_frame=after_frame,
                    )
                    if gate_res.passed:
                        black_screen_streak_exceeded = False
                        black_screen_streak = 0
                        if _is_black_screen_reload_recovery(gate_res):
                            is_black_screen_recovery = True
                            streak_key = (task_ctx.epoch, task_id)
                            black_screen_streak = (
                                self._consecutive_black_screen_retries.get(streak_key, 0) + 1
                            )
                            if black_screen_streak <= self.config.max_consecutive_black_screen_retries:
                                self._consecutive_black_screen_retries[streak_key] = (
                                    black_screen_streak
                                )
                                if outcome.status is TaskOutcomeStatus.DEGRADED:
                                    black_screen_pardoned = True
                                    degraded_reason_to_report = None
                                    degraded_snapshot_path = None
                                    pending_daily_commit = None
                                    pending_peer_daily_commits = []
                                    retry_wake_at_ms = task_ctx.now_ms() + int(
                                        round(self.config.black_screen_retry_delay_s * 1000.0)
                                    )
                                    retry_wait_summary = (
                                        "执行期间遭遇小游戏黑屏并已自动重载恢复"
                                        f"（第 {black_screen_streak}/"
                                        f"{self.config.max_consecutive_black_screen_retries} 次），"
                                        "稍后自动重试"
                                    )
                                    pardoned_peers: dict[str, TaskExecutionOutcome] = {}
                                    for pid, p_out in outcome.peer_outcomes.items():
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
                                        self.config.max_consecutive_black_screen_retries,
                                    )
                                    self._record_timing(
                                        timings,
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
                                        self.config.max_consecutive_black_screen_retries,
                                        gate_res.steps_taken,
                                    )
                                    self._record_timing(
                                        timings,
                                        stage="exit_gate",
                                        started_ms=t0,
                                        ended_ms=task_ctx.now_ms(),
                                        status="ok",
                                        detail="hud_gate_recovered_black_screen_reload",
                                    )
                            else:
                                black_screen_streak_exceeded = True
                        elif _is_external_system_popup_only(gate_res):
                            action_names = ", ".join(a.action for a in gate_res.actions)
                            logger.info(
                                "任务 %s 退场主界面恰逢系统级突发弹窗（%s），HudGate 已安全收起（steps=%d），不记任务降级",
                                task_id,
                                action_names,
                                gate_res.steps_taken,
                            )
                            self._record_timing(
                                timings,
                                stage="exit_gate",
                                started_ms=t0,
                                ended_ms=task_ctx.now_ms(),
                                status="ok",
                                detail="hud_gate_dismissed_external_system_popup",
                            )
                        elif _is_zero_click_hud_settled(gate_res):
                            logger.info(
                                "任务 %s 退场首帧处于过渡动画，HudGate 零点击防抖复检已确认干净主界面，不记任务降级",
                                task_id,
                            )
                            self._record_timing(
                                timings,
                                stage="exit_gate",
                                started_ms=t0,
                                ended_ms=task_ctx.now_ms(),
                                status="ok",
                                detail="hud_gate_zero_click_debounce_settled",
                            )
                        else:
                            black_screen_streak_exceeded = False

                        if (
                            (not is_black_screen_recovery or black_screen_streak_exceeded)
                            and not _is_external_system_popup_only(gate_res)
                            and not _is_zero_click_hud_settled(gate_res)
                        ):
                            exit_gate_fallback_used = True
                            exit_gate_dirty_snapshot = await self._capture_degraded_snapshot(
                                task_ctx,
                                stage=f"exit_gate:{task_id}",
                                frame_bgr=getattr(after_frame, "frame_bgr", None),
                            )
                            if black_screen_streak_exceeded:
                                warn_msg = (
                                    f"任务 {task_id} 连续 {black_screen_streak} 次遭遇小游戏黑屏重载"
                                    f"（超过自动重试上限 {self.config.max_consecutive_black_screen_retries}），"
                                    "已告警并记本会话任务降级"
                                )
                            else:
                                warn_msg = (
                                    f"任务 {task_id} 撤退后未回到干净主界面，内核补跑 HudGate 收敛成功"
                                    f"（steps={gate_res.steps_taken}），已告警并记本会话任务降级"
                                )
                            warnings.append(warn_msg)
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
                            self._record_timing(
                                timings,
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
                    else:
                        self._record_timing(
                            timings,
                            stage="exit_gate",
                            started_ms=t0,
                            ended_ms=task_ctx.now_ms(),
                            status="circuit_breaker",
                            detail=gate_res.reason,
                        )
                        await self.trip_circuit_breaker(
                            task_ctx,
                            fault_code=gate_res.fault_code or FaultCode.UNKNOWN_BLOCKING_MODAL,
                            reason=gate_res.reason or f"任务 {task_id} 退场补跑 HudGate 仍失败",
                            stage=f"exit_gate:{task_id}",
                            frame=gate_res.last_frame or after_frame,
                        )
                else:
                    self._record_timing(
                        timings,
                        stage="exit_gate",
                        started_ms=t0,
                        ended_ms=task_ctx.now_ms(),
                        status="ok",
                        detail="clean_hud_verified",
                    )
            else:
                self._record_timing(
                    timings,
                    stage="exit_gate",
                    started_ms=t0,
                    ended_ms=task_ctx.now_ms(),
                    status="skipped",
                    detail="no_ports",
                )

            # 规则 ④ 后半段：退回干净 HUD 后允许零点击增量/事实回写与延迟证据终裁
            post_sync_fn = getattr(unit, "post_withdraw_sync", None)
            if callable(post_sync_fn) and not dry_run:
                self._raise_if_hard_interrupted(task_ctx)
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
                    await self._maybe_trip_external_jump_breaker(
                        task_ctx,
                        exc,
                        stage="post_withdraw_sync",
                        task_id=task_id,
                        module_card=module_card,
                    )
                    post_sync_result = None
                    warn_msg = f"任务 {task_id} post_withdraw_sync 异常: {exc}"
                    warnings.append(warn_msg)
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
                        max_consecutive_no_change=self.config.max_consecutive_no_change,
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
                    if post_should_commit_daily and post_sync_result.daily_commit_fn is not None:
                        pending_daily_commit = post_sync_result.daily_commit_fn
                    elif not post_should_commit_daily:
                        pending_daily_commit = None

                    if outcome.status is TaskOutcomeStatus.DEGRADED:
                        degraded_reason_to_report = outcome.error_reason or "退场复采证据裁决降级"
                        degraded_stage_to_report = "post_withdraw_sync"

            # 仅在 withdraw + exit_gate 完整通过、未发生硬中断/熔断/兜底降级且最终仍为 DAILY 或持久化长冷却时落盘台账
            if not dry_run and not exit_gate_fallback_used:
                self._raise_if_hard_interrupted(task_ctx)
                can_commit_primary = (
                    outcome.finish_scope is FinishScope.DAILY
                    or (
                        outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
                        and outcome.persistent_schedule
                    )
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

            if not is_black_screen_recovery and outcome.status is not TaskOutcomeStatus.DEGRADED:
                self._consecutive_black_screen_retries.pop((task_ctx.epoch, task_id), None)

            if degraded_reason_to_report is not None:
                await self._record_degraded(
                    task_ctx,
                    descriptor=desc,
                    reason=degraded_reason_to_report,
                    stage=degraded_stage_to_report,
                    module_card=module_card,
                    exception_type=degraded_exc_type,
                    snapshot_path=degraded_snapshot_path,
                )

            return TaskPipelineReport(
                task_id=task_id,
                outcome=outcome,
                evidence=evidence_report,
                stage_timings=tuple(timings),
                entry_result=entry_result,
                withdraw_reason=withdraw_reason,
                withdraw_called=withdraw_called,
                withdraw_timed_out=withdraw_timed_out,
                exit_gate_fallback_used=exit_gate_fallback_used,
                dry_run=bool(dry_run),
                panel_group=desc.panel_group,
                peer_reports=peer_reports,
                warnings=tuple(warnings),
            )
        finally:
            task_ctx.current_task_id = prev_task_id
            task_ctx.active_panel_peers = prev_peers
            task_ctx.dry_run = prev_dry_run


__all__ = [
    "DEFAULT_MAX_CONSECUTIVE_NO_CHANGE",
    "DEFAULT_WITHDRAW_TIMEOUT_S",
    "PanelBatchSession",
    "TaskPipelineConfig",
    "TaskPipelineExecutor",
    "judge_task_draft",
]
