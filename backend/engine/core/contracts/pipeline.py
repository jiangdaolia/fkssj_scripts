"""执行引擎核心契约 L2：六阶段管线进场验真、正交证据、执行草稿与管线回执。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Iterable, Mapping

from backend.engine.core.contracts.tasks import (
    FinishScope,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
)


class WithdrawReason(str, Enum):
    """离场任务触发规范撤退的结构化原因枚举（外层硬中断绝不进入撤退）。"""

    COMPLETED = "completed"
    DRY_RUN = "dry_run"
    ENTRY_VERIFICATION_FAILED = "entry_verification_failed"
    PREEMPTED = "preempted"
    TASK_PAUSED = "task_paused"
    CONFIG_DISABLED = "config_disabled"
    WAITING_SCHEDULE = "waiting_schedule"
    RECOVERABLE_ERROR = "recoverable_error"


@dataclass(frozen=True)
class EntryVerificationResult:
    """`enter` 阶段目标界面正交验真结果。"""

    verified: bool
    target_name: str = ""
    matched_anchors: tuple[str, ...] = ()
    ocr_summary: str = ""
    reason: str = ""
    frame_id: str = ""
    skipped_in_place: bool = False
    panel_session: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "verified", bool(self.verified))
        object.__setattr__(self, "target_name", str(self.target_name or "").strip())
        object.__setattr__(
            self,
            "matched_anchors",
            tuple(
                str(a).strip() for a in (self.matched_anchors or ()) if str(a).strip()
            ),
        )
        object.__setattr__(self, "ocr_summary", str(self.ocr_summary or "").strip())
        object.__setattr__(self, "reason", str(self.reason or "").strip())
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "skipped_in_place", bool(self.skipped_in_place))
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @classmethod
    def ok(
        cls,
        target_name: str = "",
        *,
        matched_anchors: Iterable[str] = (),
        ocr_summary: str = "",
        frame_id: str = "",
        panel_session: Any = None,
        meta: Mapping[str, Any] | None = None,
    ) -> EntryVerificationResult:
        return cls(
            verified=True,
            target_name=target_name,
            matched_anchors=tuple(matched_anchors),
            ocr_summary=ocr_summary,
            frame_id=frame_id,
            panel_session=panel_session,
            meta=dict(meta or {}),
        )

    @classmethod
    def failed(
        cls,
        reason: str,
        *,
        target_name: str = "",
        matched_anchors: Iterable[str] = (),
        ocr_summary: str = "",
        frame_id: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> EntryVerificationResult:
        return cls(
            verified=False,
            target_name=target_name,
            matched_anchors=tuple(matched_anchors),
            ocr_summary=ocr_summary,
            reason=str(reason or "目标界面进场正交验真失败"),
            frame_id=frame_id,
            meta=dict(meta or {}),
        )

    @classmethod
    def in_place(
        cls,
        target_name: str = "clean_hud",
        *,
        frame_id: str = "",
    ) -> EntryVerificationResult:
        return cls(
            verified=True,
            target_name=target_name,
            frame_id=frame_id,
            skipped_in_place=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "targetName": self.target_name,
            "matchedAnchors": list(self.matched_anchors),
            "ocrSummary": self.ocr_summary,
            "reason": self.reason,
            "frameId": self.frame_id,
            "skippedInPlace": self.skipped_in_place,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class ActionEvidence:
    """独立于点击动作本身的可审计状态跃迁正交证据（第二档防假阳性硬约束）。"""

    kind: str
    summary: str = ""
    before: Any = None
    after: Any = None
    delta: int | float | None = None
    verified: bool = True
    frame_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind or "").strip())
        object.__setattr__(self, "summary", str(self.summary or "").strip())
        object.__setattr__(self, "verified", bool(self.verified))
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @property
    def has_state_transition(self) -> bool:
        """仅当显式验真且存在非零增量、前后态差异或明确正交佐证说明时返回 True。"""
        if not self.verified or not self.kind:
            return False
        if self.delta is not None:
            return self.delta != 0
        if self.before is not None or self.after is not None:
            return self.before != self.after
        return bool(self.summary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "summary": self.summary,
            "before": copy.deepcopy(self.before),
            "after": copy.deepcopy(self.after),
            "delta": self.delta,
            "verified": self.verified,
            "hasStateTransition": self.has_state_transition,
            "frameId": self.frame_id,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class DailyExhaustionEvidence:
    """`FinishScope.DAILY` 判定必需的正向耗尽/上限证据（第一档防假阳性硬约束）。"""

    kind: str
    observed_text: str = ""
    current_count: int | None = None
    daily_cap: int | None = None
    remaining: int | None = None
    verified_on_target: bool = True
    source: str = "ui"
    ocr_empty: bool = False
    unclassified_text: bool = False
    frame_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind or "").strip())
        object.__setattr__(
            self, "observed_text", str(self.observed_text or "").strip()
        )
        object.__setattr__(self, "verified_on_target", bool(self.verified_on_target))
        object.__setattr__(self, "source", str(self.source or "ui").strip() or "ui")
        object.__setattr__(self, "ocr_empty", bool(self.ocr_empty))
        object.__setattr__(self, "unclassified_text", bool(self.unclassified_text))
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @property
    def is_positive_evidence(self) -> bool:
        """严禁 OCR 空读、无法分类文本或未验真目标界面伪造当日耗尽证据。"""
        if self.ocr_empty or self.unclassified_text:
            return False
        if not self.kind:
            return False
        if self.source != "daily_ledger" and not self.verified_on_target:
            return False
        if self.remaining is not None and self.remaining <= 0:
            return True
        if (
            self.current_count is not None
            and self.daily_cap is not None
            and self.daily_cap > 0
            and self.current_count >= self.daily_cap
        ):
            return True
        return bool(self.observed_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "observedText": self.observed_text,
            "currentCount": self.current_count,
            "dailyCap": self.daily_cap,
            "remaining": self.remaining,
            "verifiedOnTarget": self.verified_on_target,
            "source": self.source,
            "ocrEmpty": self.ocr_empty,
            "unclassifiedText": self.unclassified_text,
            "isPositiveEvidence": self.is_positive_evidence,
            "frameId": self.frame_id,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class TaskEvidenceReport:
    """内核 `judge` 阶段汇总的正交证据与裁决审计报告。"""

    entry_verified: bool = False
    entry_target: str = ""
    action_evidences: tuple[ActionEvidence, ...] = ()
    daily_exhaustion: DailyExhaustionEvidence | None = None
    verified_noop: bool = False
    verified_noop_reason: str = ""
    unmet_goal_without_progress: bool = False
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    judge_rejected_daily: bool = False
    judge_rejected_progress: bool = False
    judge_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entryVerified": self.entry_verified,
            "entryTarget": self.entry_target,
            "actionEvidences": [ev.to_dict() for ev in self.action_evidences],
            "dailyExhaustion": (
                self.daily_exhaustion.to_dict()
                if self.daily_exhaustion is not None
                else None
            ),
            "verifiedNoop": self.verified_noop,
            "verifiedNoopReason": self.verified_noop_reason,
            "unmetGoalWithoutProgress": self.unmet_goal_without_progress,
            "noChangeAttempts": self.no_change_attempts,
            "noChangeLimitHit": self.no_change_limit_hit,
            "judgeRejectedDaily": self.judge_rejected_daily,
            "judgeRejectedProgress": self.judge_rejected_progress,
            "judgeNotes": list(self.judge_notes),
        }


DailyCommitCallback = Callable[[], Awaitable[None] | None]


@dataclass
class TaskExecutionDraft:
    """`AutonomousTaskUnit.execute` 返回的待裁决执行草稿（须经内核 `judge` 三档证据强裁决）。"""

    status: TaskOutcomeStatus = TaskOutcomeStatus.COMPLETED
    finish_scope: FinishScope | None = None
    claimed_made_progress: bool = False
    action_evidences: tuple[ActionEvidence, ...] = ()
    daily_exhaustion: DailyExhaustionEvidence | None = None
    verified_noop: bool = False
    verified_noop_reason: str = ""
    unmet_goal_without_progress: bool = False
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    wake_at_ms: int | None = None
    persistent_schedule: bool = True
    wait_summary: str = ""
    error_reason: str = ""
    snapshot_path: str | None = None
    event: TaskEventContribution | Mapping[str, Any] | None = None
    resume_context: dict[str, Any] = field(default_factory=dict)
    daily_commit_fn: DailyCommitCallback | None = field(default=None, repr=False)
    peer_drafts: dict[str, TaskExecutionDraft] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = (
            self.status
            if isinstance(self.status, TaskOutcomeStatus)
            else TaskOutcomeStatus(str(self.status))
        )
        if self.finish_scope is not None and not isinstance(
            self.finish_scope, FinishScope
        ):
            self.finish_scope = FinishScope(str(self.finish_scope))
        self.claimed_made_progress = bool(self.claimed_made_progress)
        self.action_evidences = tuple(self.action_evidences or ())
        self.verified_noop = bool(self.verified_noop)
        self.verified_noop_reason = str(self.verified_noop_reason or "").strip()
        self.unmet_goal_without_progress = bool(self.unmet_goal_without_progress)
        self.no_change_attempts = max(0, int(self.no_change_attempts))
        self.no_change_limit_hit = bool(self.no_change_limit_hit)
        if self.wake_at_ms is not None:
            self.wake_at_ms = int(self.wake_at_ms)
        self.resume_context = copy.deepcopy(dict(self.resume_context or {}))
        self.peer_drafts = dict(self.peer_drafts or {})

    @classmethod
    def completed(
        cls,
        *,
        finish_scope: FinishScope | None = None,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        daily_exhaustion: DailyExhaustionEvidence | None = None,
        verified_noop: bool = False,
        verified_noop_reason: str = "",
        unmet_goal_without_progress: bool = False,
        no_change_attempts: int = 0,
        no_change_limit_hit: bool = False,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        daily_commit_fn: DailyCommitCallback | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.COMPLETED,
            finish_scope=finish_scope,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            daily_exhaustion=daily_exhaustion,
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            unmet_goal_without_progress=unmet_goal_without_progress,
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=no_change_limit_hit,
            event=event,
            daily_commit_fn=daily_commit_fn,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def waiting_schedule(
        cls,
        wake_at_ms: int,
        *,
        persistent: bool = True,
        wait_summary: str = "",
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        daily_exhaustion: DailyExhaustionEvidence | None = None,
        verified_noop: bool = False,
        verified_noop_reason: str = "",
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        daily_commit_fn: DailyCommitCallback | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.WAITING_SCHEDULE,
            wake_at_ms=int(wake_at_ms),
            persistent_schedule=bool(persistent),
            wait_summary=str(wait_summary or ""),
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            daily_exhaustion=daily_exhaustion,
            verified_noop=verified_noop,
            verified_noop_reason=str(verified_noop_reason or ""),
            event=event,
            daily_commit_fn=daily_commit_fn,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def preempted(
        cls,
        *,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        resume_context: Mapping[str, Any] | None = None,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.PREEMPTED,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            resume_context=dict(resume_context or {}),
            event=event,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def degraded(
        cls,
        reason: str,
        *,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.DEGRADED,
            error_reason=str(reason or "子任务执行异常"),
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            event=event,
            peer_drafts=dict(peer_drafts or {}),
        )


@dataclass(frozen=True)
class StageTiming:
    """六阶段执行器单个阶段的起止时间戳与耗时诊断记录。"""

    stage: str
    started_at_ms: int
    ended_at_ms: int
    duration_ms: int
    status: str = "ok"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "startedAtMs": self.started_at_ms,
            "endedAtMs": self.ended_at_ms,
            "durationMs": self.duration_ms,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TaskPipelineReport:
    """六阶段执行器单次任务执行的结构化综合回执（供调度器与 CLI 诊断报告共用）。"""

    task_id: str
    outcome: TaskExecutionOutcome
    evidence: TaskEvidenceReport
    stage_timings: tuple[StageTiming, ...] = ()
    entry_result: EntryVerificationResult | None = None
    withdraw_reason: WithdrawReason | None = None
    withdraw_called: bool = False
    withdraw_timed_out: bool = False
    exit_gate_fallback_used: bool = False
    dry_run: bool = False
    panel_group: str = ""
    peer_reports: dict[str, TaskPipelineReport] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "taskId": self.task_id,
            "outcome": {
                "status": self.outcome.status.value,
                "finishScope": (
                    self.outcome.finish_scope.value
                    if self.outcome.finish_scope is not None
                    else None
                ),
                "madeProgress": self.outcome.made_progress,
                "wakeAtMs": self.outcome.wake_at_ms,
                "waitSummary": self.outcome.wait_summary,
                "errorReason": self.outcome.error_reason,
            },
            "evidence": self.evidence.to_dict(),
            "stageTimings": [st.to_dict() for st in self.stage_timings],
            "entryResult": (
                self.entry_result.to_dict() if self.entry_result is not None else None
            ),
            "withdrawReason": (
                self.withdraw_reason.value if self.withdraw_reason is not None else None
            ),
            "withdrawCalled": self.withdraw_called,
            "withdrawTimedOut": self.withdraw_timed_out,
            "exitGateFallbackUsed": self.exit_gate_fallback_used,
            "dryRun": self.dry_run,
            "panelGroup": self.panel_group,
            "peerReports": {
                tid: rep.to_dict() for tid, rep in self.peer_reports.items()
            },
            "warnings": list(self.warnings),
        }


__all__ = [
    "ActionEvidence",
    "DailyCommitCallback",
    "DailyExhaustionEvidence",
    "EntryVerificationResult",
    "StageTiming",
    "TaskEvidenceReport",
    "TaskExecutionDraft",
    "TaskPipelineReport",
    "WithdrawReason",
]
