"""任务管线执行器 L0：配置参数、同面板会话句柄、三档正交证据纯裁决与退场门禁分类器（ADR-0014）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.contracts import (
    EntryVerificationResult,
    FinishScope,
    TaskDescriptor,
    TaskEvidenceReport,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
)
from backend.vision.hud_gate import HudGateResult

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
    max_consecutive_black_screen_retries: int = (
        DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES
    )
    black_screen_retry_delay_s: float = DEFAULT_BLACK_SCREEN_RETRY_DELAY_S

    def __post_init__(self) -> None:
        if self.withdraw_timeout_s <= 0.0:
            raise ValueError(
                f"withdraw_timeout_s 必须为正数: {self.withdraw_timeout_s!r}"
            )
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

    valid_transitions = [
        ev for ev in draft.action_evidences if ev.has_state_transition
    ]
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
            notes.append(
                "声明当日完结(daily)但未提供 DailyExhaustionEvidence，已转任务降级"
            )
        elif not entry_ok:
            judge_rejected_daily = True
            notes.append(
                "目标界面未通过正交进场验真，拒绝判定当日完结(daily)并转任务降级"
            )
        elif daily_ev.ocr_empty:
            judge_rejected_daily = True
            notes.append(
                "OCR 空读严禁判定当日完结(daily)，已转任务降级且不写入当日台账"
            )
        elif daily_ev.unclassified_text:
            judge_rejected_daily = True
            notes.append(
                "文案无法分类严禁判定当日完结(daily)，已转任务降级且不写入当日台账"
            )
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
                notes.append(
                    "目标界面未通过正交进场验真，拒绝写入持久化耗尽冷却并转任务降级"
                )
            elif daily_ev.ocr_empty:
                judge_rejected_daily = True
                notes.append("OCR 空读严禁写入持久化耗尽冷却，已转任务降级")
            elif daily_ev.unclassified_text:
                judge_rejected_daily = True
                notes.append("文案无法分类严禁写入持久化耗尽冷却，已转任务降级")
            elif not daily_ev.is_positive_evidence:
                judge_rejected_daily = True
                notes.append(
                    "耗尽证据不满足正向判定标准，拒绝写入持久化耗尽冷却并转任务降级"
                )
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
    elif (
        draft.unmet_goal_without_progress or no_change_limit_hit
    ) and not final_made_progress:
        notes.append("存在明确目标或待满足需求但无净增量，归口 no_progress 收敛")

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
EXIT_GATE_EXTERNAL_POPUP_ACTIONS: frozenset[str] = frozenset(
    {
        "dismiss_cross_day_poster",
        "dismiss_promo_poster_dim_margin",
        "dismiss_mid_activity_banner",
        "dismiss_promo_modal_close_x",
        "dismiss_activity_countdown_poster",
        "resolve_resident_choice_event",
    }
)


def is_external_system_popup_only(gate_res: HudGateResult) -> bool:
    """判断 HudGate 兜底是否仅消解了明确的白名单外部系统级突发弹窗。"""
    if not gate_res.passed or gate_res.recovery_kind or not gate_res.actions:
        return False
    return all(
        action.action in EXIT_GATE_EXTERNAL_POPUP_ACTIONS for action in gate_res.actions
    )


def is_zero_click_hud_settled(gate_res: HudGateResult) -> bool:
    """判断 HudGate 兜底是否在零点击、无重载下仅经防抖复检即自然落回干净主界面。"""
    return bool(
        gate_res.passed
        and not gate_res.recovery_kind
        and gate_res.steps_taken == 0
        and not gate_res.actions
    )


def is_black_screen_reload_recovery(gate_res: HudGateResult) -> bool:
    """判断 exit_gate 是否由外部小游戏画布黑屏触发自动重载小程序并成功恢复干净主界面。"""
    return bool(gate_res.passed and gate_res.recovery_kind == "black_screen_reload")


__all__ = [
    "DEFAULT_BLACK_SCREEN_RETRY_DELAY_S",
    "DEFAULT_MAX_CONSECUTIVE_BLACK_SCREEN_RETRIES",
    "DEFAULT_MAX_CONSECUTIVE_NO_CHANGE",
    "DEFAULT_WITHDRAW_TIMEOUT_S",
    "EXIT_GATE_EXTERNAL_POPUP_ACTIONS",
    "PanelBatchSession",
    "TaskPipelineConfig",
    "is_black_screen_reload_recovery",
    "is_external_system_popup_only",
    "is_zero_click_hud_settled",
    "judge_task_draft",
]
