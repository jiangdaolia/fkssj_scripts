"""真实执行引擎运行期正交协作者子包（Spec #330 / #348）。"""

from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver, drive_duty_loop
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import (
    DEFAULT_MANUAL_TRIGGER_DELAY_S,
    DEFAULT_RESUME_DELAY_S,
    DEFAULT_STARTUP_DELAY_S,
    RealAccountSession,
    RealSchedulerConfig,
    default_clock_ms,
    default_platform_ports_factory,
    extract_hosting_time,
    set_session_startup_buffer,
)
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.runtime.wakeup_aggregator import WakeupAggregator

__all__ = [
    "DEFAULT_MANUAL_TRIGGER_DELAY_S",
    "DEFAULT_RESUME_DELAY_S",
    "DEFAULT_STARTUP_DELAY_S",
    "DutyCycleDriver",
    "PlatformOverlayBridge",
    "RealAccountSession",
    "RealSchedulerConfig",
    "SnapshotWaveStreamer",
    "WakeupAggregator",
    "default_clock_ms",
    "default_platform_ports_factory",
    "drive_duty_loop",
    "extract_hosting_time",
    "set_session_startup_buffer",
]
