"""真实执行引擎模块化注册内核统一协议、扁平任务描述符、自治任务单元与正交证据契约子包（ADR-0009 / ADR-0014 / ADR-0027 / ADR-0040）。

严格单向分层 DAG（L0 -> L1 -> L2 -> L3 -> L4）：
- L0 `facts.py`：基础别名、子状态文案、前置事实与配置路径归一化；
- L1 `tasks.py`：任务角色/优先级/状态枚举、TaskDescriptor、TaskEligibility、TaskExecutionOutcome、EligibilityView；
- L1 `wakeup.py`：CycleLoopPolicy、ExclusiveWindowSpec、WakeupCandidate、WakeupQueryView 与唤醒归一化/选优；
- L2 `pipeline.py`：WithdrawReason、EntryVerificationResult、ActionEvidence、DailyExhaustionEvidence、TaskExecutionDraft、TaskPipelineReport；
- L3 `protocols.py`：ModuleDescriptor、CardContribution、AutonomousTaskUnit、BaseAutonomousTask、GameplayModule、BaseGameplayModule；
- L4 `__init__.py`：完整兼容重导出既有全部公开契约符号。
"""

from __future__ import annotations

from backend.engine.core.contracts.facts import (
    DemandSwitchResolver,
    ExecutionContextLike,
    FactProvision,
    FactRecord,
    FactRequirement,
    FactScope,
    REAL_STATUS_LABELS,
)
from backend.engine.core.contracts.pipeline import (
    ActionEvidence,
    DailyCommitCallback,
    DailyExhaustionEvidence,
    EntryVerificationResult,
    StageTiming,
    TaskEvidenceReport,
    TaskExecutionDraft,
    TaskPipelineReport,
    WithdrawReason,
)
from backend.engine.core.contracts.protocols import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    GameplayModule,
    ModuleDescriptor,
)
from backend.engine.core.contracts.tasks import (
    EligibilityView,
    FinishScope,
    PriorityTier,
    SuspendedReason,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    TaskState,
    WaitingReason,
)
from backend.engine.core.contracts.wakeup import (
    CycleLoopPolicy,
    ExclusiveWindowSpec,
    WakeupCandidate,
    WakeupQueryView,
    normalize_wakeup_candidate,
    select_earliest_wakeup,
)

__all__ = [
    "ActionEvidence",
    "AutonomousTaskUnit",
    "BaseAutonomousTask",
    "BaseGameplayModule",
    "CardContribution",
    "CycleLoopPolicy",
    "DailyCommitCallback",
    "DailyExhaustionEvidence",
    "DemandSwitchResolver",
    "EligibilityView",
    "EntryVerificationResult",
    "ExclusiveWindowSpec",
    "ExecutionContextLike",
    "FactProvision",
    "FactRecord",
    "FactRequirement",
    "FactScope",
    "FinishScope",
    "GameplayModule",
    "ModuleDescriptor",
    "PriorityTier",
    "REAL_STATUS_LABELS",
    "StageTiming",
    "SuspendedReason",
    "TaskDescriptor",
    "TaskEligibility",
    "TaskEligibilityStatus",
    "TaskEventContribution",
    "TaskEvidenceReport",
    "TaskExecutionDraft",
    "TaskExecutionOutcome",
    "TaskOutcomeStatus",
    "TaskPipelineReport",
    "TaskRole",
    "TaskState",
    "WaitingReason",
    "WakeupCandidate",
    "WakeupQueryView",
    "WithdrawReason",
    "normalize_wakeup_candidate",
    "select_earliest_wakeup",
]
