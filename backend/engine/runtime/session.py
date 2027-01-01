"""真实执行引擎运行期配置与账号会话状态模型（Spec #330 / #348）。

单向依赖底层模块：仅承载纯数据结构、配置工厂与通用轻量辅助，供 `PlatformOverlayBridge`、
`SnapshotWaveStreamer`、`DutyCycleDriver` 与 `RealExecutionEngine` 共享，严禁反向依赖上层协作者。
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from backend.engine.core import (
    DEFAULT_GATHER_POLL_INTERVAL_S,
    CycleContext,
    CycleLoopPolicy,
    FactStore,
    ModuleDemandTable,
    SharedResourceLedger,
    TaskScheduler,
)
from backend.engine.core.loop_policy import (
    ANTIQUE_CORE_ALLOWED_MODULE_IDS,
    ARENA_ALLOWED_MODULE_IDS,
    BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    DAILY_TASKS_ALLOWED_TASK_IDS,
    DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
    EQUIP_ALLOWED_MODULE_IDS,
    FLOATER_ALLOWED_MODULE_IDS,
    FREE_RECRUIT_ALLOWED_MODULE_IDS,
    HERO_GROWTH_ALLOWED_MODULE_IDS,
    HOMELAND_ALLOWED_MODULE_IDS,
    LEAGUE_ALLOWED_MODULE_IDS,
    MUSEUM_ALLOWED_MODULE_IDS,
    ORDER_MODULES_ALLOWED_MODULE_IDS,
    PET_BREED_ALLOWED_MODULE_IDS,
    RADAR_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    STAGE_AFK_ALLOWED_TASK_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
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
    ship_depart_settle_s: float = 2.0
    floater_scan_frames: int = 12
    post_click_settle_s: float = 0.20
    verify_hud_on_gather_return: bool = True
    gather_poll_interval_s: float = DEFAULT_GATHER_POLL_INTERVAL_S
    gather_max_dwell_s: float = 300.0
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
        include_rewarded_ad: bool = False,
        include_museum: bool = False,
        include_equip: bool = False,
        include_pet_breed: bool = False,
        include_treasure_loot: bool = False,
        include_free_recruit: bool = False,
        include_antique_core: bool = False,
        include_hero_growth: bool = False,
        include_stage_afk: bool = False,
        include_league: bool = False,
        include_arena: bool = False,
        include_homeland: bool = False,
        include_radar: bool = False,
        include_floater: bool = False,
        include_city_war: bool = False,
        include_trial: bool = False,
        include_order_modules: bool = False,
        include_building: bool = False,
        include_daily_tasks: bool = False,
        gather_trigger_ratio_threshold: float | None = DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
        independent_module_loops: bool = True,
        **kwargs: Any,
    ) -> "RealSchedulerConfig":
        """构造单模块独立循环配置（农场独立循环 + 工厂独立循环 + 工厂后置 `< 80%` 低水位补采，ADR-0024 / ADR-0025）。"""
        extra_allowed: list[str] = []
        if include_rewarded_ad:
            extra_allowed.extend(REWARDED_AD_ALLOWED_MODULE_IDS)
        if include_museum:
            extra_allowed.extend(MUSEUM_ALLOWED_MODULE_IDS)
        if include_equip:
            extra_allowed.extend(EQUIP_ALLOWED_MODULE_IDS)
        if include_pet_breed:
            extra_allowed.extend(PET_BREED_ALLOWED_MODULE_IDS)
        if include_treasure_loot:
            extra_allowed.extend(TREASURE_LOOT_ALLOWED_MODULE_IDS)
        if include_free_recruit:
            extra_allowed.extend(FREE_RECRUIT_ALLOWED_MODULE_IDS)
        if include_antique_core:
            extra_allowed.extend(ANTIQUE_CORE_ALLOWED_MODULE_IDS)
        if include_hero_growth:
            extra_allowed.extend(HERO_GROWTH_ALLOWED_MODULE_IDS)
        if include_league:
            extra_allowed.extend(LEAGUE_ALLOWED_MODULE_IDS)
        if include_arena:
            extra_allowed.extend(ARENA_ALLOWED_MODULE_IDS)
        if include_homeland:
            extra_allowed.extend(HOMELAND_ALLOWED_MODULE_IDS)
        if include_radar:
            extra_allowed.extend(RADAR_ALLOWED_MODULE_IDS)
        if include_floater:
            extra_allowed.extend(FLOATER_ALLOWED_MODULE_IDS)
        if include_city_war:
            extra_allowed.extend(CITY_WAR_ALLOWED_MODULE_IDS)
        if include_trial:
            extra_allowed.extend(TRIAL_ALLOWED_MODULE_IDS)
        if include_order_modules:
            extra_allowed.extend(ORDER_MODULES_ALLOWED_MODULE_IDS)
        extra_tasks: list[str] = []
        if include_stage_afk:
            extra_tasks.extend(STAGE_AFK_ALLOWED_TASK_IDS)
        if include_daily_tasks:
            extra_tasks.extend(DAILY_TASKS_ALLOWED_TASK_IDS)
        if include_building:
            extra_tasks.extend(BUILDING_BUBBLES_ALLOWED_TASK_IDS)
        return cls(
            cycle_loop_policy=build_single_module_loop_policy(
                fallback_cooldown_s=fallback_cooldown_s,
                extra_allowed_module_ids=tuple(extra_allowed),
                extra_allowed_task_ids=tuple(extra_tasks),
                gather_trigger_ratio_threshold=gather_trigger_ratio_threshold,
                independent_module_loops=independent_module_loops,
            ),
            prevent_display_sleep=prevent_display_sleep,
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
    farm_stage_completed_at_ms: int | None = None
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
