"""真实执行引擎模块化内核导出门面（ADR-0009）。"""

from __future__ import annotations

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS, CardAssembler
from backend.engine.core.context import CycleContext, ModuleStateProxy
from backend.engine.core.contracts import (
    STAGE_EXECUTION_ORDER,
    BaseGameplayModule,
    CardContribution,
    DemandSwitchResolver,
    FinishScope,
    GameplayModule,
    ModuleDescriptor,
    PriorityTier,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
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
from backend.engine.core.ledger import (
    LedgerFreshness,
    SharedResourceLedger,
    SupplyInheritanceInfo,
    UNSATISFIABLE_REASON_LABELS,
    UnsatisfiableReason,
)
from backend.engine.core.orchestrator import CheckpointCallback, CycleOrchestrator
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.core.scheduler import (
    ConfiguredTaskPriority,
    PREEMPT_WITHDRAWAL_TIMEOUT_MS,
    TaskRuntimeView,
    TaskScheduler,
    TaskStepRecord,
    resolve_configured_task_priorities,
)

__all__ = [
    "BaseGameplayModule",
    "CardAssembler",
    "CardContribution",
    "CheckpointCallback",
    "ConfiguredTaskPriority",
    "CycleContext",
    "CycleOrchestrator",
    "DemandSwitchResolver",
    "FATAL_PASSTHROUGH_EXCEPTIONS",
    "FinishScope",
    "GameplayModule",
    "LedgerFreshness",
    "ModuleDescriptor",
    "ModuleRegistry",
    "ModuleStateProxy",
    "PREEMPT_WITHDRAWAL_TIMEOUT_MS",
    "PriorityTier",
    "STAGE_EXECUTION_ORDER",
    "SharedResourceLedger",
    "StageEventContribution",
    "StageModuleOutcome",
    "StageSlot",
    "SupplyInheritanceInfo",
    "SuspendedReason",
    "TaskDescriptor",
    "TaskEligibility",
    "TaskEligibilityStatus",
    "TaskEventContribution",
    "TaskExecutionOutcome",
    "TaskOutcomeStatus",
    "TaskRole",
    "TaskRuntimeView",
    "TaskScheduler",
    "TaskState",
    "TaskStepRecord",
    "UNSATISFIABLE_REASON_LABELS",
    "UnsatisfiableReason",
    "WaitingReason",
    "build_default_module_registry",
    "resolve_configured_task_priorities",
]
