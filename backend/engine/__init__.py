"""执行引擎与状态推送写入协议模块。"""

from backend.engine.real_engine import RealExecutionEngine, WeChatVisionEngine
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    DegradedBuildingRecord,
    EpochDegradationRegistry,
    GuardedCycleOutcome,
    SafetyRuntime,
    SafetyRuntimeConfig,
)
from backend.engine.scheduling_projector import (
    SchedulingProjection,
    TopologicalGapPlan,
    compute_topological_net_gaps,
    normalize_factory_to_official,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
    plan_seed_factory_restock,
    project_scheduling_config,
)

__all__ = [
    "CircuitBreakerReport",
    "DegradedBuildingRecord",
    "EpochDegradationRegistry",
    "GuardedCycleOutcome",
    "RealExecutionEngine",
    "SafetyRuntime",
    "SafetyRuntimeConfig",
    "SchedulingProjection",
    "TopologicalGapPlan",
    "WeChatVisionEngine",
    "compute_topological_net_gaps",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "plan_arsenal_factory_restock",
    "plan_seed_factory_restock",
    "project_scheduling_config",
]
