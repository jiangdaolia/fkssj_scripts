"""真实执行引擎模块化内核导出门面（ADR-0009）。"""

from __future__ import annotations

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS, CardAssembler
from backend.engine.core.context import CycleContext, ModuleStateProxy
from backend.engine.core.contracts import (
    STAGE_EXECUTION_ORDER,
    BaseGameplayModule,
    CardContribution,
    DemandSwitchResolver,
    GameplayModule,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.core.orchestrator import CheckpointCallback, CycleOrchestrator
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry

__all__ = [
    "BaseGameplayModule",
    "CardAssembler",
    "CardContribution",
    "CheckpointCallback",
    "CycleContext",
    "CycleOrchestrator",
    "DemandSwitchResolver",
    "FATAL_PASSTHROUGH_EXCEPTIONS",
    "GameplayModule",
    "ModuleDescriptor",
    "ModuleRegistry",
    "ModuleStateProxy",
    "STAGE_EXECUTION_ORDER",
    "StageEventContribution",
    "StageModuleOutcome",
    "StageSlot",
    "build_default_module_registry",
]
