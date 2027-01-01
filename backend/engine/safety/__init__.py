"""安全运行态正交协作者子包（Spec #330 / #349）。

单向依赖结构：
- `models`：纯数据契约、常量、非阻塞时钟/轨迹工具；
- `degradation_breaker`：建筑/模块/子任务分级降级台账与全局安全熔断上报协作者；
- `takeover_yield`：启动缓冲、人工退让、手动暂停与前置窗口接管守卫协作者；
- `connectivity_hud`：断线/顶号重连、小程序重载与干净 HUD 恢复协作者。
"""

from backend.engine.safety.connectivity_hud import (
    RELOAD_RECOVERABLE_HUD_FAULTS,
    ConnectivityHudRecovery,
)
from backend.engine.safety.degradation_breaker import (
    DegradationBreakerReporter,
    DegradedBuildingRecord,
    DegradedModuleRecord,
    DegradedTaskRecord,
    EpochDegradationRegistry,
    EpochMaterialCapCache,
)
from backend.engine.safety.models import (
    DISCONNECT_KEYWORDS,
    KICKOFF_KEYWORDS,
    LOADING_KEYWORDS,
    NETWORK_STATUS_ROI,
    RECONNECT_CONFIRM_SAFE_PT,
    STARTUP_GRACE_OVERLAY_LABEL,
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
    ForegroundFailureContext,
    GuardedCycleOutcome,
    SafetyRuntimeConfig,
    format_shanghai_hhmmss,
)
from backend.engine.safety.takeover_yield import TakeoverYieldGuard

__all__ = [
    "CircuitBreakerReport",
    "CircuitBreakerTrippedError",
    "ConnectivityHudRecovery",
    "DISCONNECT_KEYWORDS",
    "DegradationBreakerReporter",
    "DegradedBuildingRecord",
    "DegradedModuleRecord",
    "DegradedTaskRecord",
    "EpochDegradationRegistry",
    "EpochMaterialCapCache",
    "ForegroundFailureContext",
    "GuardedCycleOutcome",
    "KICKOFF_KEYWORDS",
    "LOADING_KEYWORDS",
    "NETWORK_STATUS_ROI",
    "RECONNECT_CONFIRM_SAFE_PT",
    "RELOAD_RECOVERABLE_HUD_FAULTS",
    "STARTUP_GRACE_OVERLAY_LABEL",
    "SafetyRuntimeConfig",
    "TakeoverYieldGuard",
    "format_shanghai_hhmmss",
]
