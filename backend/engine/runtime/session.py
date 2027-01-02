"""真实执行引擎运行期配置与账号会话状态模型（Spec #330 / #348）。

单向依赖底层模块：仅承载纯数据结构、配置工厂与通用轻量辅助，供 `PlatformOverlayBridge`、
`SnapshotWaveStreamer`、`DutyCycleDriver` 与 `RealExecutionEngine` 共享，严禁反向依赖上层协作者。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from backend.engine.core import (
    CycleContext,
    CycleLoopPolicy,
    FactStore,
    ModuleDemandTable,
    SharedResourceLedger,
    TaskScheduler,
)
from backend.engine.core.loop_policy import (
    DEFAULT_EXCLUDED_TASK_IDS,
    DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
    build_single_module_loop_policy,
)
from backend.engine.factory_progress_ledger import FactoryProgressStore
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.wave_log_tracker import WaveLogTracker
from backend.vision.hud_gate import HudGateConfig
from backend.vision.ports import PlatformPorts

DEFAULT_STARTUP_DELAY_S: float = 3.0
DEFAULT_RESUME_DELAY_S: float = 3.0
DEFAULT_MANUAL_TRIGGER_DELAY_S: float = 5.0


def default_platform_ports_factory() -> PlatformPorts:
    """按当前运行平台延迟装配真实视觉执行端口（模块导入期零 PyObjC 依赖）。"""
    from backend.vision.macos.factory import build_macos_platform_ports

    return build_macos_platform_ports()


def default_clock_ms() -> int:
    return int(time.time() * 1000)


def extract_hosting_time(desired_config: Mapping[str, Any]) -> str:
    basic = desired_config.get("basic")
    if isinstance(basic, Mapping):
        return str(basic.get("hostingTime", "") or "")
    return ""


def set_session_startup_buffer(
    session: "RealAccountSession", *, now_ms: int, delay_s: float = 0.0
) -> None:
    session.startup_ready_at_ms = now_ms + round(delay_s * 1000) if delay_s > 0 else None
    session.last_startup_countdown_s = math.ceil(delay_s) if delay_s > 0 else None
    session.startup_grace_waiting = False


@dataclass(frozen=True)
class RealSchedulerConfig:
    """真实视觉执行引擎扁平调度、工厂到期驱动/统一 5~10 分钟队列静止轮间冷却与托管窗首抖动参数配置（ADR-0012 / ADR-0020）。"""

    quiescent_cooldown_min_s: float = 300.0  # 统一 5 分钟轮间冷却下界
    quiescent_cooldown_max_s: float = 600.0  # 统一 10 分钟轮间冷却上界
    factory_wakeup_min_cooldown_s: float = 10.0  # 工厂到期驱动唤醒的最小防抖底线（秒）
    window_open_jitter_min_s: float = 60.0  # 1 分钟
    window_open_jitter_max_s: float = 300.0  # 5 分钟
    idle_poll_s: float = 0.25
    # 启动缓冲（秒）：真实时钟默认启动 3 秒、Web 继续 3 秒、单任务立即启动 5 秒。虚拟时钟默认 0 秒。
    startup_delay_s: float | None = None
    resume_delay_s: float | None = None
    manual_trigger_delay_s: float | None = None
    post_click_settle_s: float = 0.20
    module_params: Mapping[str, Any] = field(default_factory=dict)
    max_restarts_per_cycle: int = 8
    safety_config: SafetyRuntimeConfig | None = None
    hud_gate_config: HudGateConfig | None = None
    cycle_loop_policy: CycleLoopPolicy | None = None
    prevent_display_sleep: bool = True

    @classmethod
    def for_single_module_loop(
        cls,
        *,
        fallback_cooldown_s: float = DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
        prevent_display_sleep: bool = True,
        allowed_module_ids: Sequence[str] | None = None,
        allowed_task_ids: Sequence[str] = (),
        excluded_module_ids: Sequence[str] = (),
        excluded_task_ids: Sequence[str] = DEFAULT_EXCLUDED_TASK_IDS,
        module_params: Mapping[str, Any] | None = None,
        gather_trigger_ratio_threshold: float | None = DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
        independent_module_loops: bool = True,
        **kwargs: Any,
    ) -> "RealSchedulerConfig":
        """构造基于显式 `ModuleRegistry` 的声明式单模块独立循环配置（全量/排除集或显式子集，ADR-0040）。"""
        return cls(
            cycle_loop_policy=build_single_module_loop_policy(
                fallback_cooldown_s=fallback_cooldown_s,
                allowed_module_ids=allowed_module_ids,
                allowed_task_ids=allowed_task_ids,
                excluded_module_ids=excluded_module_ids,
                excluded_task_ids=excluded_task_ids,
                module_params=module_params,
                gather_trigger_ratio_threshold=gather_trigger_ratio_threshold,
                independent_module_loops=independent_module_loops,
            ),
            prevent_display_sleep=prevent_display_sleep,
            module_params=dict(module_params or {}),
            **kwargs,
        )


@dataclass
class RealAccountSession:
    """单个角色在真实执行引擎中的运行期会话状态容器。"""

    account_id: int
    epoch: str
    config_revision: int
    desired_config: dict[str, Any]
    projection: SchedulingProjection
    projection_version: int
    run_status: str
    started_at_ms: int
    account_name: str = ""
    paused: bool = False
    stopped: bool = False
    requires_clean_hud_restart: bool = False
    startup_ready_at_ms: int | None = None
    last_startup_countdown_s: int | None = None
    startup_grace_waiting: bool = False
    pending_window_open_jitter_until_ms: int | None = None
    completed_cycles: int = 0
    wave_seq: int = 0
    active_wave_tracker: WaveLogTracker | None = None
    last_cooldown_tier: str = ""
    next_wake_min_at: int | None = None
    next_wake_max_at: int | None = None
    next_wake_at: int | None = None
    next_wake_kind: str | None = None
    regular_wake_at_ms: int | None = None
    pending_guard_recovery: Literal["human", "non_human"] | None = None
    cached_module_cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_checkpoint: str = "init"
    safety: SafetyRuntime | None = None
    duty_task: asyncio.Task[None] | None = None
    wake_event: asyncio.Event = field(default_factory=asyncio.Event)
    cycle_event: asyncio.Event = field(default_factory=asyncio.Event)
    status_event: asyncio.Event = field(default_factory=asyncio.Event)
    hud_gate_runs_total: int = 0
    modular_ctx: CycleContext | None = None
    scheduler: TaskScheduler | None = None
    ledger: SharedResourceLedger | None = None
    demand_table: ModuleDemandTable | None = None
    fact_store: FactStore | None = None
    rewarded_ad_ledger: RewardedAdSessionLedger | None = None
    factory_progress_store: FactoryProgressStore | None = None
    factory_progress_restart_invalidated: bool = False
    anchor_stage_completed_at_ms: int | None = None
    task_completed_at_ms: dict[str, int] = field(default_factory=dict)
    last_overlay_signature: tuple[Any, ...] | None = None
    manual_single_bypass_hosting_window: bool = False
    pending_manual_single_wave: bool = False

    def set_wake_window(
        self,
        *,
        cooldown_tier: str,
        next_wake_min_at: int | None,
        next_wake_max_at: int | None,
        next_wake_at: int | None,
        next_wake_kind: str | None = None,
        regular_wake_at_ms: int | None = None,
    ) -> None:
        self.last_cooldown_tier = cooldown_tier
        self.next_wake_min_at = next_wake_min_at
        self.next_wake_max_at = next_wake_max_at
        self.next_wake_at = next_wake_at
        if regular_wake_at_ms is not None:
            self.regular_wake_at_ms = regular_wake_at_ms
        elif next_wake_at is None or cooldown_tier == "resting":
            self.regular_wake_at_ms = None
        else:
            self.regular_wake_at_ms = next_wake_at
        if next_wake_kind is not None:
            self.next_wake_kind = next_wake_kind
        elif next_wake_at is None:
            self.next_wake_kind = None
        else:
            self.next_wake_kind = "regular"


__all__ = [
    "DEFAULT_MANUAL_TRIGGER_DELAY_S",
    "DEFAULT_RESUME_DELAY_S",
    "DEFAULT_STARTUP_DELAY_S",
    "RealAccountSession",
    "RealSchedulerConfig",
    "default_clock_ms",
    "default_platform_ports_factory",
    "extract_hosting_time",
    "set_session_startup_buffer",
]
