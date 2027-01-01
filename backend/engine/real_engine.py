"""后端真实执行引擎适配器（RealExecutionEngine / WeChatVisionEngine）。

职责边界（ADR-0005 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0011 / ADR-0012）：
1. 显式实现 ExecutionEngine 异步协议并由显式 `ModuleRegistry` 动态推导全量 `CapabilityModuleId` 实现状态
   （默认通过 `build_default_module_registry()` 装配全部 13 类已实现玩法模块，其余未实现模块显式推导为 `unimplemented`）。
2. 将扁平五态 `TaskScheduler`、共享资源需求账本 `SharedResourceLedger`、`CardAssembler` 与 `SafetyRuntime` 完整接入后台值守循环：
   - 进程内单窗口互斥锁 + 路由层 HTTP 409 Conflict 双重互斥；
   - 排空至队列静止（含主动补采空闲补满兜底复检）后立即停 `SCStream` 释放焦点，优先对齐工厂最早到期时间进入轮间冷却（不设上封顶并允许更高优先级定时事件提前唤醒，否则回退统一 5~10 分钟随机轮间冷却）；
   - `P0` `waiting_schedule` 继续以 `"p0_schedule"` 轻量提前截断休眠（保留常规 `T_regular`，跨过 `T_regular` 自动转全量排空），
     极端 0 `ready` 纯内存静默重算下次唤醒（零拉窗、零截屏、零门禁），冷却与托管休息期零窗口可见性探测杜绝误熔断；
   - 托管时间窗外置 `resting`（禁止含 `P0` 在内的任何唤醒，运行中途跨出托管窗纳入 50ms 切片硬中断），窗首 1~5 分钟随机复工抖动仅对到期 `P0` 豁免；
   - 悬浮状态条 ↔ Web 控制台双向 `pause` / `resume`、人工退让自动恢复重开（重过干净 HUD 门禁后统一清场重算，人工中断额外清贸易船内存返航倒计时），
     以及原子安全熔断与会话内存销毁。
3. 执行双边界快照推盘与实效任务事件：
   - 任务进入 `running` 仅推送轻量调度元数据并递增 `revision`（不动 25 张业务卡片）；
   - 任务退出回干净主界面增量刷新受影响业务卡片与调度态，达成队列静止前全量刷盘；
   - 仅真实业务动作或异常告警（局部降级 / 软抢占撤回超 15 秒超时告警）发射至多 1 条任务事件，零空扫噪音事件。
"""

from __future__ import annotations

import asyncio
import copy
import math
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Literal, Mapping

from backend.engine.assembly import build_default_fact_store
from backend.engine.capabilities import CapabilityStatus
from backend.engine.core import (
    DEFAULT_GATHER_POLL_INTERVAL_S,
    CardAssembler,
    CycleContext,
    CycleLoopPolicy,
    FactStore,
    GameplayModule,
    ModuleDemandTable,
    ModuleRegistry,
    SharedResourceLedger,
    TaskControlConflictError,
    TaskDescriptor,
    TaskScheduler,
    TaskStepRecord,
    FileWindowLockProbe,
    WindowLockHandle,
    WindowLockProbe,
    apply_paused_target_mutation,
    build_default_module_registry,
    build_static_scheduler_snapshot,
    default_window_lock_path,
    detect_changed_task_targets,
    resolve_clear_degradation_target,
    resolve_effective_task_registry,
    resolve_trigger_task_target,
)
from backend.engine.core.contracts import (
    PriorityTier,
    TaskState,
    WakeupCandidate,
    WakeupQueryView,
    normalize_wakeup_candidate,
    select_earliest_wakeup,
)
from backend.engine.display_sleep_guard import (
    DisplaySleepGuard,
    MacOSDisplaySleepGuard,
)
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    invalidate_factory_progress_on_human_yield,
    invalidate_factory_progress_on_restart,
    resolve_earliest_factory_claim_ms,
)
from backend.engine.factory_progress_ledger import FactoryProgressStore
from backend.engine.mock_engine import format_shanghai_day, is_within_hosting_window
from backend.engine.core.time_window import (
    is_city_war_exclusive_active,
)
from backend.engine.modules.island.basic import (
    REAL_STATUS_LABELS,
    next_hosting_window_open_ms,
)
from backend.engine.modules.island.farm import (
    invalidate_farm_progress_on_human_yield,
)
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.safety_runtime import (
    STARTUP_GRACE_OVERLAY_LABEL,
    GuardedCycleOutcome,
    SafetyRuntime,
    SafetyRuntimeConfig,
    format_shanghai_hhmmss,
)
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_NATIVE_STOCK_CAP,
    SchedulingProjection,
    project_scheduling_config,
)
from backend.engine.three_module_loop import (
    ARENA_ALLOWED_MODULE_IDS,
    BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    ANTIQUE_CORE_ALLOWED_MODULE_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    DAILY_TASKS_ALLOWED_TASK_IDS,
    DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
    EQUIP_ALLOWED_MODULE_IDS,
    PET_BREED_ALLOWED_MODULE_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    FACTORY_LOOP_GROUP_ID,
    FARM_LOOP_GROUP_ID,
    FLOATER_ALLOWED_MODULE_IDS,
    FREE_RECRUIT_ALLOWED_MODULE_IDS,
    HERO_GROWTH_ALLOWED_MODULE_IDS,
    HOMELAND_ALLOWED_MODULE_IDS,
    LEAGUE_ALLOWED_MODULE_IDS,
    MUSEUM_ALLOWED_MODULE_IDS,
    ORDER_MODULES_ALLOWED_MODULE_IDS,
    RADAR_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    STAGE_AFK_ALLOWED_TASK_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
    build_single_module_loop_policy,
    compute_factory_independent_wake_at_ms,
    compute_farm_independent_wake_at_ms,
    compute_farm_wakeup_at_ms,
    compute_shortest_production_wake_at_ms,
    is_farm_linked_cycle_enabled,
    resolve_default_independent_group_wake_ms,
    resolve_earliest_antique_cultivation_due_ms,
    resolve_earliest_arena_sweep_due_ms,
    resolve_earliest_equip_due_ms,
    resolve_earliest_pet_breed_due_ms,
    resolve_earliest_treasure_loot_due_ms,
    resolve_earliest_factory_claim_ms as resolve_three_module_factory_claim_ms,
    resolve_earliest_farm_due_ms,
    resolve_earliest_farm_mature_ms,
    resolve_earliest_floater_due_ms,
    resolve_earliest_free_recruit_due_ms,
    resolve_earliest_hero_growth_due_ms,
    resolve_earliest_homeland_workshop_due_ms,
    resolve_earliest_idle_chest_due_ms,
    resolve_earliest_league_challenge_due_ms,
    resolve_earliest_league_hangup_due_ms,
    resolve_earliest_museum_due_ms,
    resolve_earliest_radar_due_ms,
    resolve_earliest_resident_due_ms,
)
from backend.engine.wave_log_tracker import (
    WaveLogTracker,
    build_incident_wave_kwargs,
)
from backend.store.database import EngineWindowConflictError
from backend.vision.artifacts import (
    RollingJsonlTrajectoryLogger,
    SanitizedSnapshotStore,
    TrajectoryContextClickAuditSink,
)
from backend.vision.hud_gate import FaultCode, HudGateConfig
from backend.vision.macos.overlay_bar import format_overlay_scheduler_label
from backend.vision.ports import ForbiddenClickError, OverlayState, PlatformPorts


def default_platform_ports_factory() -> PlatformPorts:
    """按当前运行平台延迟装配真实视觉执行端口（模块导入期零 PyObjC 依赖）。"""
    from backend.vision.macos.factory import build_macos_platform_ports

    return build_macos_platform_ports()


_FACTORY_PRODUCE_TASK_ID = "island.factory:produce"
_FARM_REPLANT_TASK_ID = "island.farm:replant"
DEFAULT_STARTUP_DELAY_S: float = 3.0
DEFAULT_RESUME_DELAY_S: float = 3.0
DEFAULT_MANUAL_TRIGGER_DELAY_S: float = 5.0


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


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
        fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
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
        """构造单模块独立循环配置（农场独立循环 + 工厂独立循环 + 工厂后置 `< 80%` 低水位补采，ADR-0024 / ADR-0025）。

        当 `include_rewarded_ad=True`（控制台默认模式）时，额外放行 5 个常驻激励广告模块，
        其执行受控制台开关 `welfare.rewardedAd.enabled` 与每日 `FinishScope.DAILY` 持久化门控；
        当 `include_museum=True` 时，额外放行博物馆 4 小时探宝派遣模块（受 `island.museum.enabled` 与冷却门控）；
        当 `include_free_recruit=True` 时，额外放行英雄/藏品纯免费倒计时模块（受各自纯免费开关与实测倒计时冷却门控）；
        当 `include_stage_afk=True` 时，按任务级白名单精准放行 `welfare.daily:idle_chest`（主线闯关 5h±20% 免费挂机奖励）；
        当 `include_league=True` 时，额外放行跨服积分赛 5h±20% 挂机奖励模块（受 `battle.league.enabled && hangupReward` 门控）；
        当 `include_arena=True` 时，额外放行竞技场每 9 小时定时扫荡模块（受 `battle.arena.enabled && sweep` 门控）；
        当 `include_floater=True` 时，额外放行基地外海漂浮物 3 小时巡海打捞模块（受 `gather.floater` 与 3h 持久化冷却门控）；
        当 `include_trial=True` / `include_order_modules=True` / `include_building=True` / `include_daily_tasks=True` 时，
        分别按各自控制台开关放行试炼免费扫荡、贸易/居民/联盟订单、基地建筑气泡与晚间任务/兑换码。
        """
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

    @classmethod
    def for_three_module_loop(
        cls,
        *,
        fallback_cooldown_s: float = DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S,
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
        """兼容旧构造入口，默认委托 `for_single_module_loop`（ADR-0024）。"""
        return cls.for_single_module_loop(
            fallback_cooldown_s=fallback_cooldown_s,
            prevent_display_sleep=prevent_display_sleep,
            include_rewarded_ad=include_rewarded_ad,
            include_museum=include_museum,
            include_equip=include_equip,
            include_pet_breed=include_pet_breed,
            include_treasure_loot=include_treasure_loot,
            include_free_recruit=include_free_recruit,
            include_antique_core=include_antique_core,
            include_hero_growth=include_hero_growth,
            include_stage_afk=include_stage_afk,
            include_league=include_league,
            include_arena=include_arena,
            include_homeland=include_homeland,
            include_radar=include_radar,
            include_floater=include_floater,
            include_city_war=include_city_war,
            include_trial=include_trial,
            include_order_modules=include_order_modules,
            include_building=include_building,
            include_daily_tasks=include_daily_tasks,
            gather_trigger_ratio_threshold=gather_trigger_ratio_threshold,
            independent_module_loops=independent_module_loops,
            **kwargs,
        )


@dataclass
class _RealAccountSession:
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


class RealExecutionEngine:
    """本机真实视觉执行引擎（ModuleRegistry + TaskScheduler + SharedResourceLedger + CardAssembler + SafetyRuntime）。"""

    def __init__(
        self,
        sink: EngineSink,
        *,
        module_registry: ModuleRegistry | None = None,
        engine_type: str = "wechat_vision",
        clock: Callable[[], int] | None = None,
        platform_ports: PlatformPorts | None = None,
        platform_ports_factory: Callable[[], PlatformPorts] | None = None,
        auto_bind_platform_ports: bool = True,
        enable_background_loop: bool | None = None,
        scheduler_config: RealSchedulerConfig | None = None,
        runtime_artifacts_dir: Path | str | None = None,
        factory_progress_state_dir: Path | str | None = None,
        rng: random.Random | None = None,
        native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
        default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
        window_lock_probe: WindowLockProbe | None = None,
        display_sleep_guard: DisplaySleepGuard | None = None,
    ) -> None:
        self._sink = sink
        self._engine_type = str(engine_type or "wechat_vision")
        self._explicit_clock = clock
        self._platform_ports: PlatformPorts | None = platform_ports
        self._platform_ports_injected = platform_ports is not None
        self._factory_progress_state_dir = (
            Path(factory_progress_state_dir).expanduser()
            if factory_progress_state_dir is not None
            else None
        )
        self._platform_ports_factory: Callable[[], PlatformPorts] = (
            default_platform_ports_factory
            if platform_ports_factory is None
            else platform_ports_factory
        )
        self._auto_bind_platform_ports = bool(auto_bind_platform_ports)
        self._enable_background_loop = (
            bool(enable_background_loop)
            if enable_background_loop is not None
            else True
        )
        self._scheduler_config = (
            RealSchedulerConfig() if scheduler_config is None else scheduler_config
        )
        self._runtime_artifacts_dir = (
            Path(runtime_artifacts_dir)
            if runtime_artifacts_dir is not None
            else (self._sink.store.db_path.parent / "runtime-artifacts")
        )
        self._rng = random.Random(20261214) if rng is None else rng
        self._native_stock_cap = max(1, int(native_stock_cap))
        self._default_guild_daily_limit = max(1, int(default_guild_daily_limit))

        self._module_registry: ModuleRegistry = (
            build_default_module_registry() if module_registry is None else module_registry
        )
        self._card_assembler: CardAssembler = CardAssembler(
            self._module_registry, engine_type=self._engine_type
        )

        self._capabilities: dict[str, CapabilityStatus] = {}
        self._sessions: dict[int, _RealAccountSession] = {}
        self._refresh_capabilities()

        self._aux_tasks: set[asyncio.Task[None]] = set()
        self._window_lock = asyncio.Lock()
        self._window_lock_probe: WindowLockProbe = (
            window_lock_probe
            if window_lock_probe is not None
            else FileWindowLockProbe(
                lock_path=default_window_lock_path(self._sink.store.db_path),
                check_sqlite=False,
            )
        )
        self._active_window_lock_handle: WindowLockHandle | None = None
        self._display_sleep_guard: DisplaySleepGuard | None = display_sleep_guard
        self._display_sleep_guard_injected: bool = display_sleep_guard is not None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._epoch_seq: int = 0
        self._redeem_refresh_count: int = 0

    def _now_ms(self) -> int:
        if self._explicit_clock is not None:
            return int(self._explicit_clock())
        if self._platform_ports is not None:
            return int(self._platform_ports.clock.now_ms())
        return _default_clock_ms()

    def _clock(self) -> int:
        return self._now_ms()

    def _refresh_capabilities(self) -> None:
        self._capabilities = self._module_registry.derive_capabilities()
        self._sink.store.upsert_engine_capabilities(
            self._engine_type, self._capabilities, updated_at=self._now_ms()
        )

    @property
    def module_registry(self) -> ModuleRegistry:
        return self._module_registry

    def register_module(self, module: GameplayModule) -> None:
        """动态向 ModuleRegistry 追加玩法模块并即时刷新能力表与活跃会话排产投影。"""
        self._module_registry.register(module)
        self._refresh_capabilities()
        for sess in self._sessions.values():
            sess.projection = self._project_for_config(sess.desired_config)
            sess.projection_version += 1

    def unregister_module(self, module_id: str) -> GameplayModule | None:
        """动态从 ModuleRegistry 移除玩法模块并刷新能力表与活跃会话排产投影。"""
        removed = self._module_registry.unregister(module_id)
        if removed is not None:
            self._refresh_capabilities()
            for sess in self._sessions.values():
                sess.projection = self._project_for_config(sess.desired_config)
                sess.projection_version += 1
        return removed

    def get_capabilities(self) -> Mapping[str, CapabilityStatus]:
        return dict(self._capabilities)

    def get_implemented_config_paths(self) -> frozenset[str]:
        return self._module_registry.derive_implemented_config_paths()

    def get_scheduling_projection(self, account_id: int) -> SchedulingProjection | None:
        session = self._sessions.get(account_id)
        return session.projection if session is not None else None

    def get_active_epoch(self, account_id: int) -> str | None:
        session = self._sessions.get(account_id)
        return session.epoch if session is not None else None

    def get_config_revision(self, account_id: int) -> int | None:
        session = self._sessions.get(account_id)
        return session.config_revision if session is not None else None

    def get_projection_version(self, account_id: int) -> int:
        session = self._sessions.get(account_id)
        return session.projection_version if session is not None else 0

    def get_run_status(self, account_id: int) -> str | None:
        session = self._sessions.get(account_id)
        return session.run_status if session is not None else None

    def get_completed_cycles(self, account_id: int) -> int:
        session = self._sessions.get(account_id)
        return session.completed_cycles if session is not None else 0

    def get_hud_gate_runs(self, account_id: int) -> int:
        session = self._sessions.get(account_id)
        return session.hud_gate_runs_total if session is not None else 0

    def get_safety_runtime(self, account_id: int) -> SafetyRuntime | None:
        session = self._sessions.get(account_id)
        return session.safety if session is not None else None

    def get_task_scheduler(self, account_id: int) -> TaskScheduler | None:
        session = self._sessions.get(account_id)
        return session.scheduler if session is not None else None

    def get_demand_table(self, account_id: int) -> ModuleDemandTable | None:
        session = self._sessions.get(account_id)
        return session.demand_table if session is not None else None

    def get_rewarded_ad_ledger(self, account_id: int) -> RewardedAdSessionLedger | None:
        session = self._sessions.get(account_id)
        return session.rewarded_ad_ledger if session is not None else None

    def _effective_task_registry(self) -> ModuleRegistry:
        return resolve_effective_task_registry(self._module_registry)

    def _build_session_scheduler_snapshot(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        queue_state_override: str | None = None,
    ) -> dict[str, Any]:
        if queue_state_override is not None:
            resolved_q = queue_state_override
        elif session.run_status in ("stopped", "error"):
            resolved_q = "idle"
        elif session.run_status in ("cooling", "resting", "paused", "yielding"):
            resolved_q = "quiescent"
        else:
            resolved_q = None

        if resolved_q == "idle":
            wake_at = None
            wake_kind = None
        elif session.run_status in ("cooling", "resting"):
            wake_at = session.next_wake_at
            wake_kind = session.next_wake_kind
            if wake_at is not None and wake_kind is None:
                p0_due = (
                    session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
                    if session.scheduler is not None
                    else None
                )
                wake_kind = (
                    "p0_schedule" if (p0_due is not None and p0_due <= wake_at) else "regular"
                )
        else:
            wake_at = None
            wake_kind = None

        if session.scheduler is not None:
            snap = session.scheduler.build_scheduler_snapshot(
                now_ms=now_ms,
                queue_state=resolved_q,
                next_wake_at_ms=wake_at,
                next_wake_kind=wake_kind,
                projection=session.projection,
                degradation=(
                    session.safety.degradation if session.safety is not None else None
                ),
                demand_table=session.demand_table,
            )
            if resolved_q == "idle":
                snap["runningTaskId"] = None
                snap["runningDisplayName"] = None
            return snap

        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            session.account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(session.account_id)
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id, include_failed=True
        )
        return build_static_scheduler_snapshot(
            desired_config=session.desired_config,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            now_ms=now_ms,
            queue_state=resolved_q or "draining",
            registry=self._module_registry,
            projection=session.projection,
            pending_redeem_codes=pending_codes,
            next_wake_at_ms=wake_at,
            next_wake_kind=wake_kind,
            demand_table=session.demand_table,
        )

    @property
    def redeem_refresh_count(self) -> int:
        return self._redeem_refresh_count

    @property
    def platform_ports(self) -> PlatformPorts | None:
        """返回已注入或已延迟装配的平台端口容器（未触发装配时返回 None，零 PyObjC 导入）。"""
        return self._platform_ports

    def resolve_platform_ports(self) -> PlatformPorts:
        """延迟装配并缓存六端口 PlatformPorts；显式注入时直接返回注入实例。"""
        if self._platform_ports is None:
            self._platform_ports = self._platform_ports_factory()
        return self._platform_ports

    def notify_clock_advanced(self, account_id: int | None = None) -> None:
        """虚拟时钟推进后唤醒对应会话的值守等待循环。"""
        targets = (
            [self._sessions[account_id]]
            if (account_id is not None and account_id in self._sessions)
            else list(self._sessions.values())
        )
        for sess in targets:
            sess.wake_event.set()

    async def wait_for_cycles(
        self, account_id: int, target_cycles: int, *, timeout_s: float = 5.0
    ) -> int:
        """等待指定角色完成至少 target_cycles 轮巡检（供离线端到端后台协程测试使用）。"""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline:
            session = self._sessions.get(account_id)
            if session is None:
                return 0
            if session.completed_cycles >= target_cycles:
                return session.completed_cycles
            session.cycle_event.clear()
            remaining = max(0.01, deadline - time.monotonic())
            try:
                await asyncio.wait_for(session.cycle_event.wait(), timeout=min(0.1, remaining))
            except asyncio.TimeoutError:
                continue
        session = self._sessions.get(account_id)
        return session.completed_cycles if session is not None else 0

    async def wait_for_status(
        self, account_id: int, expected_status: str, *, timeout_s: float = 5.0
    ) -> str | None:
        """等待指定角色进入目标运行子态（或会话结束）。"""
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline:
            session = self._sessions.get(account_id)
            if session is None:
                return None
            if session.run_status == expected_status:
                return session.run_status
            session.status_event.clear()
            remaining = max(0.01, deadline - time.monotonic())
            try:
                await asyncio.wait_for(session.status_event.wait(), timeout=min(0.05, remaining))
            except asyncio.TimeoutError:
                continue
        session = self._sessions.get(account_id)
        return session.run_status if session is not None else None

    def _sync_overlay_state(
        self,
        *,
        status: str,
        account_name: str = "",
        show: bool = True,
        label_override: str | None = None,
        running_task_name: str | None = None,
        next_wake_at_ms: int | None = None,
        next_wake_kind: str | None = None,
        now_ms: int | None = None,
        session: _RealAccountSession | None = None,
    ) -> None:
        ports = self._platform_ports
        if ports is None:
            return
        if not show:
            if session is not None:
                session.last_overlay_signature = None
            ports.overlay_bar.hide()
            return

        eff_now = self._now_ms() if now_ms is None else int(now_ms)
        eff_task = running_task_name
        eff_wake_at = next_wake_at_ms
        eff_wake_kind = next_wake_kind
        if session is not None:
            if eff_task is None and status == "running" and session.scheduler is not None:
                snap = session.scheduler.build_scheduler_snapshot(now_ms=eff_now)
                eff_task = snap.get("runningDisplayName")
            if eff_wake_at is None and status in ("cooling", "resting"):
                eff_wake_at = session.next_wake_at
            if eff_wake_kind is None and status in ("cooling", "resting"):
                eff_wake_kind = session.next_wake_kind

        label = format_overlay_scheduler_label(
            status,
            running_task_name=eff_task,
            next_wake_at_ms=eff_wake_at,
            next_wake_kind=eff_wake_kind,
            now_ms=eff_now,
            label_override=label_override,
        )
        paused_flag = status == "paused"
        sig = (status, label, account_name, paused_flag, True)
        if session is not None and session.last_overlay_signature == sig:
            return
        if session is not None:
            session.last_overlay_signature = sig

        ports.overlay_bar.show()
        ports.overlay_bar.update(
            OverlayState(
                status=status,
                label=label,
                account_name=account_name,
                paused=paused_flag,
            )
        )

    def sync_overlay_for_scheduler(
        self,
        account_id: int,
        *,
        running_task_name: str | None = None,
        now_ms: int | None = None,
    ) -> None:
        """按当前调度态低频刷新悬浮状态条（仅在子状态、运行任务或休眠倒计时分钟变化时重绘）。"""
        session = self._sessions.get(account_id)
        if session is None or session.stopped:
            return
        self._sync_overlay_state(
            status=session.run_status,
            account_name=session.account_name,
            show=True,
            running_task_name=running_task_name,
            next_wake_at_ms=session.next_wake_at,
            next_wake_kind=session.next_wake_kind,
            now_ms=now_ms,
            session=session,
        )

    def _release_window_mutex(self) -> None:
        handle = self._active_window_lock_handle
        self._active_window_lock_handle = None
        if handle is not None:
            handle.release()

    def _acquire_window_mutex(self, account_id: int, *, account_name: str = "") -> None:
        owner = f"real_engine:account:{account_id}"
        if (
            self._active_window_lock_handle is not None
            and not self._active_window_lock_handle.released
            and self._active_window_lock_handle.owner == owner
        ):
            return
        self._release_window_mutex()
        self._active_window_lock_handle = self._window_lock_probe.acquire(
            owner=owner,
            metadata={
                "accountId": int(account_id),
                "accountNickname": str(account_name or ""),
                "engineType": self._engine_type,
                "runStatus": "running",
            },
            ignore_account_id=int(account_id),
        )

    def _acquire_display_sleep_guard(self) -> None:
        if not self._scheduler_config.prevent_display_sleep:
            return
        if self._display_sleep_guard is None:
            is_virtual_clock = self._explicit_clock is not None or (
                self._platform_ports is not None
                and bool(getattr(self._platform_ports.clock, "is_virtual", False))
            )
            if is_virtual_clock:
                return
            self._display_sleep_guard = MacOSDisplaySleepGuard()
        self._display_sleep_guard.acquire()

    def _ensure_display_sleep_guard(self) -> None:
        """只要存在托管会话（无论运行、冷却、休息、暂停、启动缓冲或退让），均确保防熄屏守护存活并在意外退出时自愈。"""
        if not self._scheduler_config.prevent_display_sleep or not self._sessions:
            return
        if self._display_sleep_guard is not None and self._display_sleep_guard.is_active:
            return
        self._acquire_display_sleep_guard()

    def _release_display_sleep_guard(self) -> None:
        if self._display_sleep_guard is not None:
            self._display_sleep_guard.release()

    def _release_platform_resources(self, *, hide_overlay: bool = True) -> None:
        self._release_display_sleep_guard()
        self._release_window_mutex()
        ports = self._platform_ports
        if ports is None:
            return
        if ports.window.is_streaming():
            ports.window.stop_stream()
        ports.activity_monitor.stop()
        ports.overlay_bar.set_pause_toggle_callback(None)
        if hide_overlay:
            ports.overlay_bar.hide()

    def _track_aux_task(self, task: asyncio.Task[None]) -> None:
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)

    def _next_epoch(self, account_id: int, now_ms: int) -> str:
        self._epoch_seq += 1
        return f"real-{account_id}-{now_ms}-{self._epoch_seq}"

    def _project_for_config(self, desired_config: Mapping[str, Any]) -> SchedulingProjection:
        return project_scheduling_config(
            desired_config,
            capabilities=self._capabilities,
            module_registry=self._module_registry,
            native_stock_cap=self._native_stock_cap,
            default_guild_daily_limit=self._default_guild_daily_limit,
        )

    @staticmethod
    def _extract_hosting_time(desired_config: Mapping[str, Any]) -> str:
        basic = desired_config.get("basic")
        if isinstance(basic, Mapping):
            return str(basic.get("hostingTime", "") or "")
        return ""

    def _compute_resting_wake_window(
        self,
        hosting_time: str,
        now_ms: int,
        *,
        session: _RealAccountSession | None = None,
    ) -> tuple[int | None, int | None, int | None]:
        open_ms = next_hosting_window_open_ms(hosting_time, now_ms)
        if open_ms is None:
            return None, None, None
        cfg = self._scheduler_config
        min_s = max(0.0, float(cfg.window_open_jitter_min_s))
        max_s = max(min_s, float(cfg.window_open_jitter_max_s))
        jitter_s = self._rng.uniform(min_s, max_s)
        wake_min = open_ms + int(round(min_s * 1000.0))
        wake_max = open_ms + int(round(max_s * 1000.0))
        wake_at = open_ms + int(round(jitter_s * 1000.0))
        if session is not None and session.scheduler is not None:
            if session.scheduler.has_due_or_ready_p0(
                now_ms=open_ms, ctx=session.modular_ctx
            ):
                # 窗首已有到期 P0：豁免 1~5 分钟随机复工抖动，但绝不早于窗首 open_ms
                return open_ms, wake_max, open_ms
            p0_due = session.scheduler.earliest_p0_schedule_wake_ms(now_ms=open_ms)
            if p0_due is not None and open_ms <= p0_due < wake_at:
                return open_ms, wake_max, int(p0_due)
        return wake_min, wake_max, wake_at

    def _resolve_factory_earliest_claim_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        """校验工厂启用与任务暂停/降级门禁后，委托 `resolve_earliest_factory_claim_ms` 解析最早未来领取时刻。"""
        ctx = session.modular_ctx
        if ctx is None:
            return None

        desired_cfg = (
            session.desired_config
            if isinstance(session.desired_config, Mapping) and session.desired_config
            else getattr(ctx, "desired_config", None)
        )
        if not isinstance(desired_cfg, Mapping):
            return None
        island_cfg = desired_cfg.get("island")
        factory_cfg = island_cfg.get("factory") if isinstance(island_cfg, Mapping) else None
        if not isinstance(factory_cfg, Mapping) or not bool(factory_cfg.get("enabled", False)):
            return None

        if session.scheduler is not None:
            try:
                produce_view = session.scheduler.get_task_view(
                    _FACTORY_PRODUCE_TASK_ID, now_ms=now_ms
                )
            except KeyError:
                produce_view = None
            if produce_view is not None and produce_view.state is TaskState.SUSPENDED:
                return None
            if (
                produce_view is None
                and _FACTORY_PRODUCE_TASK_ID in session.scheduler.paused_target_ids()
            ):
                return None

        degradation = getattr(ctx, "degradation", None)
        if degradation is not None and degradation.is_task_degraded(_FACTORY_PRODUCE_TASK_ID):
            return None

        raw_disabled = factory_cfg.get("disabledFactories", ())
        disabled_factories: tuple[str, ...] | list[str] | set[str] | frozenset[str] = (
            raw_disabled if isinstance(raw_disabled, (list, tuple, set, frozenset)) else ()
        )
        proj = getattr(ctx, "projection", None)
        if proj is not None and getattr(proj, "factory", None) is not None:
            effective_disabled: list[str] = []
            for entry in disabled_factories:
                b_policy = proj.factory.get_building(str(entry))
                if b_policy is not None and b_policy.produce_enabled:
                    continue
                effective_disabled.append(str(entry))
            disabled_factories = tuple(effective_disabled)
        degraded_buildings = (
            tuple(rec.building_name for rec in degradation.list_degraded_buildings())
            if degradation is not None
            else ()
        )
        return resolve_earliest_factory_claim_ms(
            ctx,
            now_ms=now_ms,
            disabled_factories=disabled_factories,
            degraded_buildings=degraded_buildings,
        )

    def _resolve_farm_wake_context(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        require_policy_allowed: bool,
    ) -> tuple[CycleContext, Mapping[str, Any]] | None:
        """统一校验农田策略白名单、双开关联动启用与暂停/降级门禁。"""
        if require_policy_allowed:
            policy = self._scheduler_config.cycle_loop_policy
            if policy is not None and not policy.is_module_allowed("island.farm"):
                return None
        ctx = session.modular_ctx
        if ctx is None:
            return None
        desired_cfg = (
            session.desired_config
            if isinstance(session.desired_config, Mapping) and session.desired_config
            else getattr(ctx, "desired_config", None)
        )
        if not is_farm_linked_cycle_enabled(desired_cfg):
            return None
        if session.scheduler is not None and hasattr(session.scheduler, "get_task_view"):
            try:
                farm_view = session.scheduler.get_task_view(
                    _FARM_REPLANT_TASK_ID, now_ms=now_ms
                )
            except KeyError:
                farm_view = None
            if farm_view is not None and farm_view.state is TaskState.SUSPENDED:
                return None
            if (
                farm_view is None
                and hasattr(session.scheduler, "paused_target_ids")
                and _FARM_REPLANT_TASK_ID in session.scheduler.paused_target_ids()
            ):
                return None
        degradation = getattr(ctx, "degradation", None)
        if degradation is not None:
            if degradation.is_task_degraded(_FARM_REPLANT_TASK_ID):
                return None
            if degradation.is_building_degraded("农田"):
                return None
        return ctx, desired_cfg

    def _resolve_farm_earliest_mature_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        """校验农田启用与任务暂停/降级门禁后，解析在田作物最早成熟时间戳。"""
        resolved = self._resolve_farm_wake_context(
            session, now_ms=now_ms, require_policy_allowed=False
        )
        if resolved is None:
            return None
        ctx, _ = resolved
        rt_state = ctx.runtime_state if isinstance(ctx.runtime_state, Mapping) else None
        return resolve_earliest_farm_mature_ms(
            ctx,
            runtime_state=rt_state,
            now_ms=now_ms,
        )

    def _resolve_farm_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        """校验农田启用、联动开关与暂停/降级门禁后，读取农田持久化独立循环下次唤醒时刻。"""
        resolved = self._resolve_farm_wake_context(
            session, now_ms=now_ms, require_policy_allowed=True
        )
        if resolved is None:
            return None
        ctx, desired_cfg = resolved
        rt_state = ctx.runtime_state if isinstance(ctx.runtime_state, Mapping) else None
        return resolve_earliest_farm_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=desired_cfg,
            now_ms=now_ms,
        )

    def _resolve_museum_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_module_allowed("island.museum"):
            return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_museum_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_equip_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_module_allowed("island.equip"):
            return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_equip_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_pet_breed_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_module_allowed("island.pet.breed"):
            return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_pet_breed_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_treasure_loot_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_module_allowed("world.treasureLoot"):
            return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_treasure_loot_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_free_recruit_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        allowed: list[str] | None = None
        if policy is not None:
            allowed = [
                mod_id
                for mod_id in FREE_RECRUIT_ALLOWED_MODULE_IDS
                if policy.is_module_allowed(mod_id)
            ]
            if not allowed:
                return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_free_recruit_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
            allowed_module_ids=allowed,
        )

    def _resolve_hero_growth_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_module_allowed("hero.growth"):
            return None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        return resolve_earliest_hero_growth_due_ms(
            ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _check_task_wakeup_gate(
        self,
        session: _RealAccountSession,
        *,
        module_id: str,
        task_id: str,
    ) -> tuple[bool, Mapping[str, Any] | None]:
        """校验单任务是否通过策略白名单、暂停表与降级门禁，返回 `(allowed, runtime_state)`。"""
        policy = self._scheduler_config.cycle_loop_policy
        if policy is not None and not policy.is_task_allowed(module_id, task_id):
            return False, None
        ctx = session.modular_ctx
        rt_state = (
            ctx.runtime_state
            if ctx is not None and isinstance(ctx.runtime_state, Mapping)
            else None
        )
        if isinstance(rt_state, Mapping):
            paused = {
                str(x).strip()
                for x in (rt_state.get("pausedTasks") or [])
                if str(x).strip()
            }
            if task_id in paused:
                return False, None
        if (
            session.safety is not None
            and session.safety.degradation.is_task_degraded(task_id)
        ):
            return False, None
        return True, rt_state

    def _resolve_antique_cultivation_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="antique.core",
            task_id="antique.core:cultivate",
        )
        if not allowed:
            return None
        return resolve_earliest_antique_cultivation_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_idle_chest_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="welfare.daily",
            task_id="welfare.daily:idle_chest",
        )
        if not allowed:
            return None
        return resolve_earliest_idle_chest_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_league_hangup_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="battle.league",
            task_id="battle.league:hangup_reward",
        )
        if not allowed:
            return None
        return resolve_earliest_league_hangup_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_league_challenge_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="battle.league",
            task_id="battle.league:challenge",
        )
        if not allowed:
            return None
        return resolve_earliest_league_challenge_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_arena_sweep_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="battle.arena",
            task_id="battle.arena:sweep",
        )
        if not allowed:
            return None
        return resolve_earliest_arena_sweep_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_homeland_workshop_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="island.homeland",
            task_id="island.homeland:workshop",
        )
        if not allowed:
            return None
        return resolve_earliest_homeland_workshop_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_radar_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="world.radar",
            task_id="world.radar",
        )
        if not allowed:
            return None
        return resolve_earliest_radar_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_floater_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="island.floater",
            task_id="island.floater:scan",
        )
        if not allowed:
            return None
        return resolve_earliest_floater_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_resident_earliest_due_ms(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> int | None:
        allowed, rt_state = self._check_task_wakeup_gate(
            session,
            module_id="island.resident",
            task_id="island.resident:deliver",
        )
        if not allowed:
            return None
        return resolve_earliest_resident_due_ms(
            session.modular_ctx,
            runtime_state=rt_state,
            desired_config=session.desired_config,
            now_ms=now_ms,
        )

    def _resolve_independent_group_wake_ms(
        self,
        session: _RealAccountSession,
        group_id: str,
        ctx: CycleContext,
        now_ms: int,
    ) -> tuple[int, str]:
        """解析单模块独立循环组完成后的独立下次唤醒时刻（校验启停/暂停/降级门禁与 5 分钟保底）。"""
        policy = self._scheduler_config.cycle_loop_policy
        fallback_s = (
            policy.fallback_cooldown_s
            if policy is not None
            else DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S
        )
        clean_gid = str(group_id or "").strip()
        if clean_gid == FARM_LOOP_GROUP_ID:
            earliest_farm_ms = self._resolve_farm_earliest_mature_ms(
                session, now_ms=now_ms
            )
            return compute_farm_independent_wake_at_ms(
                now_ms=now_ms,
                earliest_farm_ms=earliest_farm_ms,
                fallback_cooldown_s=fallback_s,
            )
        if clean_gid == FACTORY_LOOP_GROUP_ID:
            earliest_factory_ms = self._resolve_factory_earliest_claim_ms(
                session, now_ms=now_ms
            )
            if earliest_factory_ms is None:
                rt_state = (
                    ctx.runtime_state if isinstance(ctx.runtime_state, Mapping) else None
                )
                earliest_factory_ms = resolve_three_module_factory_claim_ms(
                    ctx,
                    runtime_state=rt_state,
                )
            factory_min_next_visit_ms: int | None = None
            f_state = getattr(ctx, "factory_progress_state", None)
            f_dyn = getattr(f_state, "dynamic", None) if f_state is not None else None
            if (
                f_dyn is not None
                and getattr(f_dyn, "calibrated", False) is True
                and not getattr(f_dyn, "dirty_reason", None)
            ):
                raw_min_v = getattr(f_dyn, "min_next_visit_at_ms", None)
                if raw_min_v is not None and not isinstance(raw_min_v, bool):
                    factory_min_next_visit_ms = int(raw_min_v)
            return compute_factory_independent_wake_at_ms(
                now_ms=now_ms,
                earliest_production_ms=earliest_factory_ms,
                fallback_cooldown_s=fallback_s,
                factory_min_next_visit_at_ms=factory_min_next_visit_ms,
            )
        return resolve_default_independent_group_wake_ms(
            clean_gid,
            ctx,
            now_ms=now_ms,
            fallback_cooldown_s=fallback_s,
        )

    def _build_wakeup_query_view(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
    ) -> WakeupQueryView:
        """基于当前会话构建零副作用只读 `WakeupQueryView`（兼容轻量测试假会话对象）。"""
        ctx = getattr(session, "modular_ctx", None)
        session_cfg = getattr(session, "desired_config", None)
        desired_cfg: Mapping[str, Any] = (
            session_cfg
            if isinstance(session_cfg, Mapping) and session_cfg
            else (
                ctx.desired_config
                if ctx is not None and isinstance(getattr(ctx, "desired_config", None), Mapping)
                else {}
            )
        )
        rt_state: Mapping[str, Any] = (
            ctx.runtime_state
            if ctx is not None and isinstance(getattr(ctx, "runtime_state", None), Mapping)
            else {}
        )
        daily_ledger: Mapping[str, Any] = (
            ctx.daily_ledger
            if ctx is not None and isinstance(getattr(ctx, "daily_ledger", None), Mapping)
            else {}
        )
        projection = getattr(session, "projection", None)
        if projection is None and ctx is not None:
            projection = getattr(ctx, "projection", None)

        paused_ids: set[str] = set()
        raw_rt_paused = rt_state.get("pausedTasks")
        if isinstance(raw_rt_paused, (list, tuple, set, frozenset)):
            for item in raw_rt_paused:
                clean = str(item or "").strip()
                if clean:
                    paused_ids.add(clean)

        scheduler = getattr(session, "scheduler", None)
        if scheduler is not None:
            paused_targets_fn = getattr(scheduler, "paused_target_ids", None)
            if callable(paused_targets_fn):
                for item in paused_targets_fn():
                    clean = str(item or "").strip()
                    if clean:
                        paused_ids.add(clean)
            get_view_fn = getattr(scheduler, "get_task_view", None)
            if callable(get_view_fn):
                for mod in self._module_registry.modules:
                    for unit in mod.task_units():
                        tid = unit.descriptor.task_id
                        try:
                            tview = get_view_fn(tid, now_ms=now_ms)
                        except KeyError:
                            tview = None
                        if tview is not None and getattr(tview, "state", None) is TaskState.SUSPENDED:
                            paused_ids.add(tid)

        degraded_tasks: set[str] = set()
        degraded_buildings: set[str] = set()
        for holder in (getattr(session, "safety", None), ctx):
            degradation = getattr(holder, "degradation", None) if holder is not None else None
            if degradation is None:
                continue
            list_tasks_fn = getattr(degradation, "list_degraded_tasks", None)
            if callable(list_tasks_fn):
                for rec in list_tasks_fn():
                    tid = getattr(rec, "task_id", None)
                    if tid:
                        degraded_tasks.add(str(tid).strip())
            else:
                is_degraded_fn = getattr(degradation, "is_task_degraded", None)
                if callable(is_degraded_fn):
                    for mod in self._module_registry.modules:
                        for unit in mod.task_units():
                            tid = unit.descriptor.task_id
                            if is_degraded_fn(tid):
                                degraded_tasks.add(tid)
            list_bldgs_fn = getattr(degradation, "list_degraded_buildings", None)
            if callable(list_bldgs_fn):
                for rec in list_bldgs_fn():
                    bname = getattr(rec, "building_name", None)
                    if bname:
                        degraded_buildings.add(str(bname).strip())

        policy = self._scheduler_config.cycle_loop_policy
        fallback_s = (
            policy.fallback_cooldown_s
            if policy is not None
            else DEFAULT_THREE_MODULE_FALLBACK_COOLDOWN_S
        )
        return WakeupQueryView(
            now_ms=int(now_ms),
            desired_config=desired_cfg,
            runtime_state=rt_state,
            daily_ledger=daily_ledger,
            projection=projection,
            ctx=ctx,
            cycle_loop_policy=policy,
            paused_task_ids=frozenset(paused_ids),
            degraded_task_ids=frozenset(degraded_tasks),
            degraded_buildings=frozenset(degraded_buildings),
            independent_module_loops=independent_module_loops,
            anchor_stage_completed_at_ms=getattr(
                session, "anchor_stage_completed_at_ms", None
            ),
            farm_stage_completed_at_ms=getattr(
                session, "farm_stage_completed_at_ms", None
            ),
            fallback_cooldown_s=fallback_s,
        )

    def _collect_registered_module_wakeups(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
    ) -> list[WakeupCandidate]:
        """遍历 `ModuleRegistry` 中全部已注册玩法模块，调用标准只读 `resolve_next_wakeup` 接口汇聚有效唤醒候选。"""
        view = self._build_wakeup_query_view(
            session,
            now_ms=now_ms,
            independent_module_loops=independent_module_loops,
        )
        collected: list[WakeupCandidate] = []
        for module in self._module_registry.modules:
            resolver = getattr(module, "resolve_next_wakeup", None)
            if not callable(resolver):
                continue
            mod_id = module.descriptor.module_id
            units = tuple(module.task_units())
            if units:
                if not any(
                    view.is_task_allowed(mod_id, unit.descriptor.task_id)
                    for unit in units
                ):
                    continue
            else:
                if (
                    not view.is_module_allowed(mod_id)
                    or mod_id in view.paused_task_ids
                    or mod_id in view.degraded_task_ids
                ):
                    continue
            raw = resolver(view)
            cand = normalize_wakeup_candidate(
                raw,
                now_ms=now_ms,
                default_module_id=mod_id,
            )
            if cand is None:
                continue
            if cand.task_id and not view.is_task_allowed(mod_id, cand.task_id):
                continue
            collected.append(cand)
        return collected

    def _compute_quiescent_cooldown_window(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> tuple[str, int, int, int, int, str]:
        """计算队列静止轮间冷却窗口：单模块独立循环取所有已启用单模块的最早独立唤醒时刻，否则走既有最短唤醒或 5~10 分钟策略。"""
        cfg = self._scheduler_config
        policy = cfg.cycle_loop_policy
        if (
            policy is not None
            and policy.independent_module_loops
            and session.scheduler is not None
        ):
            candidates: list[int] = []
            sched_wake = session.scheduler.earliest_any_schedule_wake_ms(
                now_ms=now_ms,
                include_due=True,
            )
            if sched_wake is not None:
                candidates.append(int(sched_wake))
            earliest_farm_due_ms = self._resolve_farm_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_farm_due_ms is not None and int(earliest_farm_due_ms) > now_ms:
                candidates.append(int(earliest_farm_due_ms))
            earliest_museum_ms = self._resolve_museum_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_museum_ms is not None and int(earliest_museum_ms) > now_ms:
                candidates.append(int(earliest_museum_ms))
            earliest_equip_ms = self._resolve_equip_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_equip_ms is not None and int(earliest_equip_ms) > now_ms:
                candidates.append(int(earliest_equip_ms))
            earliest_pet_breed_ms = self._resolve_pet_breed_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_pet_breed_ms is not None and int(earliest_pet_breed_ms) > now_ms:
                candidates.append(int(earliest_pet_breed_ms))
            earliest_treasure_loot_ms = self._resolve_treasure_loot_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_treasure_loot_ms is not None and int(earliest_treasure_loot_ms) > now_ms:
                candidates.append(int(earliest_treasure_loot_ms))
            earliest_free_recruit_ms = self._resolve_free_recruit_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_free_recruit_ms is not None
                and int(earliest_free_recruit_ms) > now_ms
            ):
                candidates.append(int(earliest_free_recruit_ms))
            earliest_antique_cultivation_ms = (
                self._resolve_antique_cultivation_earliest_due_ms(
                    session, now_ms=now_ms
                )
            )
            if (
                earliest_antique_cultivation_ms is not None
                and int(earliest_antique_cultivation_ms) > now_ms
            ):
                candidates.append(int(earliest_antique_cultivation_ms))
            earliest_hero_growth_ms = self._resolve_hero_growth_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_hero_growth_ms is not None
                and int(earliest_hero_growth_ms) > now_ms
            ):
                candidates.append(int(earliest_hero_growth_ms))
            earliest_idle_chest_ms = self._resolve_idle_chest_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_idle_chest_ms is not None and int(earliest_idle_chest_ms) > now_ms:
                candidates.append(int(earliest_idle_chest_ms))
            earliest_league_hangup_ms = self._resolve_league_hangup_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_league_hangup_ms is not None
                and int(earliest_league_hangup_ms) > now_ms
            ):
                candidates.append(int(earliest_league_hangup_ms))
            earliest_league_challenge_ms = self._resolve_league_challenge_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_league_challenge_ms is not None
                and int(earliest_league_challenge_ms) > now_ms
            ):
                candidates.append(int(earliest_league_challenge_ms))
            earliest_arena_sweep_ms = self._resolve_arena_sweep_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_arena_sweep_ms is not None
                and int(earliest_arena_sweep_ms) > now_ms
            ):
                candidates.append(int(earliest_arena_sweep_ms))
            earliest_homeland_ms = self._resolve_homeland_workshop_earliest_due_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_homeland_ms is not None
                and int(earliest_homeland_ms) > now_ms
            ):
                candidates.append(int(earliest_homeland_ms))
            earliest_radar_ms = self._resolve_radar_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_radar_ms is not None and int(earliest_radar_ms) > now_ms:
                candidates.append(int(earliest_radar_ms))
            earliest_floater_ms = self._resolve_floater_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_floater_ms is not None and int(earliest_floater_ms) > now_ms:
                candidates.append(int(earliest_floater_ms))
            earliest_resident_ms = self._resolve_resident_earliest_due_ms(
                session, now_ms=now_ms
            )
            if earliest_resident_ms is not None and int(earliest_resident_ms) > now_ms:
                candidates.append(int(earliest_resident_ms))
            for cand in self._collect_registered_module_wakeups(
                session,
                now_ms=now_ms,
                independent_module_loops=True,
            ):
                candidates.append(int(cand.wake_at_ms))
            if candidates:
                t_regular = min(candidates)
            else:
                t_regular = now_ms + int(
                    round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
                )
            next_wake_at = t_regular
            wake_kind = "regular"
            p0_due = session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
            if p0_due is not None and p0_due < t_regular:
                next_wake_at = max(now_ms, int(p0_due))
                wake_kind = "p0_schedule"
            return (
                "quiescent",
                t_regular,
                t_regular,
                t_regular,
                next_wake_at,
                wake_kind,
            )

        if policy is not None and policy.use_shortest_production_wakeup:
            earliest_factory_ms = self._resolve_factory_earliest_claim_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_factory_ms is None
                and session.anchor_stage_completed_at_ms is not None
            ):
                earliest_factory_ms = self._resolve_factory_earliest_claim_ms(
                    session, now_ms=session.anchor_stage_completed_at_ms
                )
            if earliest_factory_ms is None:
                rt_state = (
                    session.modular_ctx.runtime_state
                    if session.modular_ctx is not None
                    else None
                )
                earliest_factory_ms = resolve_three_module_factory_claim_ms(
                    session.modular_ctx,
                    runtime_state=rt_state,
                )
            factory_min_next_visit_ms: int | None = None
            if session.modular_ctx is not None:
                f_state = getattr(session.modular_ctx, "factory_progress_state", None)
                f_dyn = getattr(f_state, "dynamic", None) if f_state is not None else None
                if (
                    f_dyn is not None
                    and getattr(f_dyn, "calibrated", False) is True
                    and not getattr(f_dyn, "dirty_reason", None)
                ):
                    raw_min_v = getattr(f_dyn, "min_next_visit_at_ms", None)
                    if raw_min_v is not None and not isinstance(raw_min_v, bool):
                        factory_min_next_visit_ms = int(raw_min_v)
            earliest_farm_ms = self._resolve_farm_earliest_mature_ms(
                session, now_ms=now_ms
            )
            if (
                earliest_farm_ms is None
                and session.farm_stage_completed_at_ms is not None
            ):
                earliest_farm_ms = self._resolve_farm_earliest_mature_ms(
                    session, now_ms=session.farm_stage_completed_at_ms
                )
            earliest_museum_ms = self._resolve_museum_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_equip_ms = self._resolve_equip_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_pet_breed_ms = self._resolve_pet_breed_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_treasure_loot_ms = self._resolve_treasure_loot_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_free_recruit_ms = self._resolve_free_recruit_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_antique_cultivation_ms = (
                self._resolve_antique_cultivation_earliest_due_ms(
                    session, now_ms=now_ms
                )
            )
            earliest_hero_growth_ms = self._resolve_hero_growth_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_idle_chest_ms = self._resolve_idle_chest_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_league_hangup_ms = self._resolve_league_hangup_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_league_challenge_ms = self._resolve_league_challenge_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_arena_sweep_ms = self._resolve_arena_sweep_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_homeland_ms = self._resolve_homeland_workshop_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_radar_ms = self._resolve_radar_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_floater_ms = self._resolve_floater_earliest_due_ms(
                session, now_ms=now_ms
            )
            earliest_resident_ms = self._resolve_resident_earliest_due_ms(
                session, now_ms=now_ms
            )
            next_wake_at, legacy_source = compute_shortest_production_wake_at_ms(
                now_ms=now_ms,
                earliest_production_ms=earliest_factory_ms,
                fallback_cooldown_s=policy.fallback_cooldown_s,
                anchor_stage_completed_at_ms=session.anchor_stage_completed_at_ms,
                earliest_farm_ms=earliest_farm_ms,
                farm_stage_completed_at_ms=session.farm_stage_completed_at_ms,
                factory_min_next_visit_at_ms=factory_min_next_visit_ms,
                earliest_museum_ms=earliest_museum_ms,
                earliest_equip_ms=earliest_equip_ms,
                earliest_pet_breed_ms=earliest_pet_breed_ms,
                earliest_treasure_loot_ms=earliest_treasure_loot_ms,
                earliest_free_recruit_ms=earliest_free_recruit_ms,
                earliest_antique_cultivation_ms=earliest_antique_cultivation_ms,
                earliest_hero_growth_ms=earliest_hero_growth_ms,
                earliest_idle_chest_ms=earliest_idle_chest_ms,
                earliest_league_hangup_ms=earliest_league_hangup_ms,
                earliest_league_challenge_ms=earliest_league_challenge_ms,
                earliest_arena_sweep_ms=earliest_arena_sweep_ms,
                earliest_homeland_workshop_ms=earliest_homeland_ms,
                earliest_radar_ms=earliest_radar_ms,
                earliest_floater_ms=earliest_floater_ms,
                earliest_resident_ms=earliest_resident_ms,
            )
            earliest_registered = select_earliest_wakeup(
                self._collect_registered_module_wakeups(
                    session,
                    now_ms=now_ms,
                    independent_module_loops=False,
                )
            )
            if earliest_registered is not None:
                if legacy_source == "fallback_5m":
                    next_wake_at = int(earliest_registered.wake_at_ms)
                else:
                    next_wake_at = min(
                        int(next_wake_at), int(earliest_registered.wake_at_ms)
                    )
            t_regular = next_wake_at
            wake_kind = "regular"
            p0_due = (
                session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
                if session.scheduler is not None
                else None
            )
            if p0_due is not None and p0_due < t_regular:
                next_wake_at = max(now_ms, int(p0_due))
                wake_kind = "p0_schedule"
            return (
                "quiescent",
                t_regular,
                t_regular,
                t_regular,
                next_wake_at,
                wake_kind,
            )

        factory_due = self._resolve_factory_earliest_claim_ms(session, now_ms=now_ms)
        farm_due_raw = self._resolve_farm_earliest_mature_ms(session, now_ms=now_ms)
        farm_wake_raw = compute_farm_wakeup_at_ms(farm_due_raw)
        farm_due = (
            int(farm_wake_raw)
            if (farm_wake_raw is not None and int(farm_wake_raw) > int(now_ms))
            else None
        )
        museum_due = self._resolve_museum_earliest_due_ms(session, now_ms=now_ms)
        equip_due = self._resolve_equip_earliest_due_ms(session, now_ms=now_ms)
        pet_breed_due = self._resolve_pet_breed_earliest_due_ms(session, now_ms=now_ms)
        treasure_loot_due = self._resolve_treasure_loot_earliest_due_ms(session, now_ms=now_ms)
        free_recruit_due = self._resolve_free_recruit_earliest_due_ms(session, now_ms=now_ms)
        antique_cultivation_due = self._resolve_antique_cultivation_earliest_due_ms(
            session, now_ms=now_ms
        )
        hero_growth_due = self._resolve_hero_growth_earliest_due_ms(
            session, now_ms=now_ms
        )
        league_due = self._resolve_league_hangup_earliest_due_ms(session, now_ms=now_ms)
        league_challenge_due = self._resolve_league_challenge_earliest_due_ms(
            session, now_ms=now_ms
        )
        arena_due = self._resolve_arena_sweep_earliest_due_ms(session, now_ms=now_ms)
        homeland_due = self._resolve_homeland_workshop_earliest_due_ms(session, now_ms=now_ms)
        radar_due = self._resolve_radar_earliest_due_ms(session, now_ms=now_ms)
        resident_due = self._resolve_resident_earliest_due_ms(session, now_ms=now_ms)
        production_candidates = [
            int(ts)
            for ts in (
                factory_due,
                farm_due,
                museum_due,
                equip_due,
                pet_breed_due,
                treasure_loot_due,
                free_recruit_due,
                antique_cultivation_due,
                hero_growth_due,
                league_due,
                league_challenge_due,
                arena_due,
                homeland_due,
                radar_due,
                resident_due,
            )
            if ts is not None
        ]
        for cand in self._collect_registered_module_wakeups(
            session,
            now_ms=now_ms,
            independent_module_loops=False,
        ):
            if cand.participates_in_default_quiescent:
                production_candidates.append(int(cand.wake_at_ms))
        earliest_production_due = min(production_candidates) if production_candidates else None
        if earliest_production_due is not None:
            floor_ms = now_ms + int(
                round(max(1.0, float(cfg.factory_wakeup_min_cooldown_s)) * 1000.0)
            )
            target_regular = max(floor_ms, earliest_production_due)
            higher_due = (
                session.scheduler.earliest_higher_priority_schedule_wake_ms(
                    reference_task_id=_FACTORY_PRODUCE_TASK_ID,
                    now_ms=now_ms,
                    include_p0=False,
                    fallback_tier=PriorityTier.P2,
                )
                if session.scheduler is not None
                else None
            )
            if higher_due is not None and higher_due < target_regular:
                target_regular = max(floor_ms, int(higher_due))
            t_regular = target_regular
            wake_min = t_regular
            wake_max = t_regular
        else:
            min_s = max(1.0, float(cfg.quiescent_cooldown_min_s))
            max_s = max(min_s, float(cfg.quiescent_cooldown_max_s))
            chosen_s = self._rng.uniform(min_s, max_s)
            wake_min = now_ms + int(round(min_s * 1000.0))
            wake_max = now_ms + int(round(max_s * 1000.0))
            t_regular = now_ms + int(round(chosen_s * 1000.0))

        p0_due = (
            session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
            if session.scheduler is not None
            else None
        )
        if p0_due is not None and p0_due < t_regular:
            next_wake_at = max(now_ms, int(p0_due))
            wake_kind = "p0_schedule"
        else:
            next_wake_at = t_regular
            wake_kind = "regular"
        return "quiescent", wake_min, wake_max, t_regular, next_wake_at, wake_kind

    def _bind_demand_table_to_degradation(self, session: _RealAccountSession) -> None:
        """将当前会话的 `demand_table` 绑定至 `EpochDegradationRegistry`，确保任意路径降级或切代际即时清理。"""
        if session.demand_table is None or session.safety is None:
            return
        table = session.demand_table
        session.safety.degradation.add_degradation_listeners(
            on_task_degraded=table.clear_source,
            on_module_degraded=table.clear_module,
            on_epoch_reset=table.ensure_epoch,
        )

    def _apply_execution_config_to_ctx(
        self, session: _RealAccountSession, ctx: CycleContext
    ) -> None:
        cfg = self._scheduler_config
        ctx.post_click_settle_s = float(cfg.post_click_settle_s)
        ctx.ship_depart_settle_s = float(cfg.ship_depart_settle_s)
        ctx.floater_scan_frames = int(cfg.floater_scan_frames)
        ctx.verify_hud_on_gather_return = bool(cfg.verify_hud_on_gather_return)
        ctx.gather_poll_interval_s = max(0.0, float(cfg.gather_poll_interval_s))
        ctx.gather_max_dwell_s = max(0.0, float(cfg.gather_max_dwell_s))
        ctx.rng = self._rng
        ctx.clock_fn = self._now_ms
        ctx.ports = self._platform_ports
        ctx.safety = session.safety
        if session.factory_progress_store is not None and ctx.factory_progress_store is None:
            ctx.factory_progress_store = session.factory_progress_store
        if session.ledger is not None:
            ctx.ledger = session.ledger
        if session.demand_table is not None:
            ctx.demand_table = session.demand_table
            self._bind_demand_table_to_degradation(session)

    def _build_factory_progress_store(self) -> FactoryProgressStore | None:
        """按持久化隔离边界创建工厂进度账本磁盘存储。

        仅真机托管运行（未注入离线/测试端口）且存在 `db_path` 时默认落盘
        `db_path.parent / "runtime_cache"`；显式传入目录时始终使用该目录；
        离线测试/未传目录时仅内存（返回 None），绝不向仓库或用户目录写垃圾文件。
        """
        if self._factory_progress_state_dir is not None:
            return FactoryProgressStore(self._factory_progress_state_dir)
        if not self._platform_ports_injected:
            db_path = getattr(self._sink.store, "db_path", None)
            if db_path:
                return FactoryProgressStore(
                    Path(db_path).expanduser().resolve().parent / "runtime_cache"
                )
        return None

    def _bind_factory_progress_ledger(
        self, session: _RealAccountSession, ctx: CycleContext
    ) -> None:
        """为会话挂载工厂进度账本、首启清动态层并绑定同引擎消耗同步回调（ADR-0016 / ADR-0020）。"""
        if session.factory_progress_store is None:
            session.factory_progress_store = self._build_factory_progress_store()
        ctx.factory_progress_store = session.factory_progress_store
        if not session.factory_progress_restart_invalidated:
            session.factory_progress_restart_invalidated = True
            invalidate_factory_progress_on_restart(ctx, reason="engine_restart")
            invalidate_farm_progress_on_human_yield(ctx, reason="engine_restart")
        if session.ledger is not None:
            session.ledger.bind_factory_progress_consumer(
                build_factory_progress_consumer(ctx)
            )

    def _refresh_context_for_snapshot(
        self, session: _RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        acc = self._sink.store.get_account(session.account_id)
        window_title = str((acc or {}).get("engineBinding", {}).get("windowTitle", "") or "")
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id,
            include_failed=True,
        )
        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            session.account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(session.account_id)

        ctx = session.modular_ctx
        if ctx is None:
            ctx = CycleContext.for_snapshot(
                account_id=session.account_id,
                epoch=session.epoch,
                desired_config=session.desired_config,
                projection=session.projection,
                sink=self._sink,
                now_ms=now_ms,
                config_revision=session.config_revision,
                projection_version=session.projection_version,
                run_status=session.run_status,
                window_title=window_title,
                ports=self._platform_ports,
                safety=session.safety,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                pending_redeem_codes=pending_codes,
                completed_cycles=session.completed_cycles,
                last_cooldown_tier=session.last_cooldown_tier,
                next_wake_min_at=session.next_wake_min_at,
                next_wake_max_at=session.next_wake_max_at,
                next_wake_at=session.next_wake_at,
                registered_module_ids=self._module_registry.module_ids,
                clock_fn=self._now_ms,
                ledger=session.ledger,
                demand_table=session.demand_table,
                fact_store=session.fact_store,
                rewarded_ad_ledger=session.rewarded_ad_ledger,
            )
            session.modular_ctx = ctx
        else:
            ctx.epoch = session.epoch
            if ctx.fact_store is None and session.fact_store is not None:
                ctx.fact_store = session.fact_store
            if ctx.ledger is None and session.ledger is not None:
                ctx.ledger = session.ledger
            if session.demand_table is not None:
                session.demand_table.ensure_epoch(session.epoch)
                session.demand_table.ensure_day_key(format_shanghai_day(now_ms))
                ctx.demand_table = session.demand_table
            if session.rewarded_ad_ledger is not None:
                session.rewarded_ad_ledger.ensure_epoch(session.epoch)
                ctx.rewarded_ad_ledger = session.rewarded_ad_ledger
            ctx.refresh_snapshot_view(
                now_ms=now_ms,
                run_status=session.run_status,
                config_revision=session.config_revision,
                projection_version=session.projection_version,
                desired_config=session.desired_config,
                projection=session.projection,
                window_title=window_title,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                pending_redeem_codes=pending_codes,
                completed_cycles=session.completed_cycles,
                last_cooldown_tier=session.last_cooldown_tier,
                next_wake_min_at=session.next_wake_min_at,
                next_wake_max_at=session.next_wake_max_at,
                next_wake_at=session.next_wake_at,
                registered_module_ids=self._module_registry.module_ids,
            )
        self._apply_execution_config_to_ctx(session, ctx)
        return ctx, acc

    async def _push_session_snapshot(self, session: _RealAccountSession, *, now_ms: int) -> None:
        ctx, acc = self._refresh_context_for_snapshot(session, now_ms=now_ms)
        modules = self._card_assembler.assemble_cards(ctx)
        session.cached_module_cards = copy.deepcopy(modules)
        role_card = self._card_assembler.build_role_card(ctx, account_row=acc)
        scheduler_snap = self._build_session_scheduler_snapshot(session, now_ms=now_ms)
        await self._sink.push_scheduling_projection(
            session.account_id,
            engine_type=self._engine_type,
            epoch=session.epoch,
            config_revision=session.config_revision,
            projection_version=session.projection_version,
            projection=session.projection.to_summary_dict(),
            updated_at=now_ms,
        )
        await self._sink.push_snapshot(
            session.account_id,
            epoch=session.epoch,
            online=True,
            limited=False,
            stale=False,
            run_status=session.run_status,
            runtime_metadata={
                "startupReadyAtMs": session.startup_ready_at_ms,
                "startupGraceWaiting": bool(session.startup_grace_waiting) and session.run_status == "running",
                **(
                    {"kickoffCooldown": dict(session.safety.kickoff_cooldown_info)}
                    if session.safety
                    and session.safety.kickoff_cooldown_info
                    and session.run_status == "running"
                    else {}
                ),
                **(session.safety.yield_metadata if session.safety and session.run_status == "yielding" else {}),
            },
            role_card=role_card,
            role_entities=None,
            modules=modules,
            chat_state={},
            updated_at=now_ms,
            scheduler=scheduler_snap,
        )
        self._signal_event_threadsafe(session.status_event)

    async def _push_task_running_metadata(
        self,
        session: _RealAccountSession,
        tdesc: TaskDescriptor,
        *,
        now_ms: int,
    ) -> None:
        """双边界 ①：任务进入 running 仅推送轻量调度元数据并递增 revision（绝不重算或改动 25 张业务卡片）。"""
        if session.stopped or session.account_id not in self._sessions:
            return
        self.sync_overlay_for_scheduler(
            session.account_id,
            running_task_name=tdesc.group_display_name or tdesc.display_name,
            now_ms=now_ms,
        )
        scheduler_snap = self._build_session_scheduler_snapshot(
            session,
            now_ms=now_ms,
            queue_state_override="draining",
        )
        await self._sink.update_snapshot_scheduler(
            session.account_id,
            scheduler_snap,
            updated_at=now_ms,
            run_status="running",
        )
        self._signal_event_threadsafe(session.status_event)

    async def _push_task_exit_incremental_snapshot(
        self,
        session: _RealAccountSession,
        record: TaskStepRecord,
        *,
        now_ms: int,
    ) -> None:
        """双边界 ②：任务退出回干净主界面后增量刷新受影响业务卡片与调度态，并按需发射至多 1 条实效任务事件。"""
        if session.stopped or session.account_id not in self._sessions:
            return
        ctx, acc = self._refresh_context_for_snapshot(session, now_ms=now_ms)

        affected_cards: set[str] = set()
        eff_reg = self._effective_task_registry()
        primary_mod = eff_reg.module_for_task(record.task_id) or self._module_registry.module_for_task(
            record.task_id
        )
        if primary_mod is not None and primary_mod.descriptor.target_card:
            affected_cards.add(primary_mod.descriptor.target_card)
        for peer_tid in record.outcome.peer_outcomes:
            peer_mod = eff_reg.module_for_task(peer_tid) or self._module_registry.module_for_task(
                peer_tid
            )
            if peer_mod is not None and peer_mod.descriptor.target_card:
                affected_cards.add(peer_mod.descriptor.target_card)
        if record.baseline_observed:
            affected_cards.update({"登录与连接", "资源"})
        if ctx.degradation.list_degraded_buildings():
            affected_cards.add("建筑")

        if not session.cached_module_cards:
            session.cached_module_cards = self._card_assembler.assemble_cards(ctx)
        elif affected_cards:
            delta_cards = self._card_assembler.assemble_cards_for_targets(
                ctx, affected_cards
            )
            session.cached_module_cards.update(delta_cards)

        role_card = self._card_assembler.build_role_card(ctx, account_row=acc)
        scheduler_snap = self._build_session_scheduler_snapshot(
            session,
            now_ms=now_ms,
            queue_state_override="draining",
        )
        await self._sink.push_snapshot(
            session.account_id,
            epoch=session.epoch,
            online=True,
            limited=False,
            stale=False,
            run_status=session.run_status,
            runtime_metadata={
                "startupReadyAtMs": session.startup_ready_at_ms,
                "startupGraceWaiting": bool(session.startup_grace_waiting) and session.run_status == "running",
                **(
                    {"kickoffCooldown": dict(session.safety.kickoff_cooldown_info)}
                    if session.safety
                    and session.safety.kickoff_cooldown_info
                    and session.run_status == "running"
                    else {}
                ),
                **(session.safety.yield_metadata if session.safety and session.run_status == "yielding" else {}),
            },
            role_card=role_card,
            role_entities=None,
            modules=copy.deepcopy(session.cached_module_cards),
            chat_state={},
            updated_at=now_ms,
            scheduler=scheduler_snap,
        )
        events_to_emit = (
            record.emitted_events
            if record.emitted_events
            else ((record.emitted_event,) if record.emitted_event is not None else ())
        )
        for ev_item in events_to_emit:
            await self._emit_aggregated_event(session, ev_item)
        self._signal_event_threadsafe(session.status_event)

    def _signal_event_threadsafe(self, ev: asyncio.Event) -> None:
        loop = self._event_loop
        running: asyncio.AbstractEventLoop | None = None
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is not None and not loop.is_closed() and running is not loop:
            loop.call_soon_threadsafe(ev.set)
        else:
            ev.set()

    async def _emit_aggregated_event(
        self, session: _RealAccountSession, event: Mapping[str, Any] | None
    ) -> None:
        if event is None:
            return
        module_name = str(event.get("module") or "登录与连接")
        allowed_cards = set(self._card_assembler.active_card_capabilities().keys())
        if module_name not in allowed_cards:
            module_name = (
                "登录与连接"
                if "登录与连接" in allowed_cards
                else (next(iter(allowed_cards)) if allowed_cards else "登录与连接")
            )
        await self._sink.append_event(
            session.account_id,
            epoch=session.epoch,
            ts=int(event.get("ts") or self._now_ms()),
            module=module_name,
            status=str(event.get("status") or "info"),
            title=str(event.get("title") or ""),
            desc=str(event.get("desc") or ""),
            error_reason=str(event.get("errorReason") or ""),
            wait_reason=str(event.get("waitReason") or ""),
            meta=dict(event.get("meta") or {}),
        )

    def _build_safety_runtime(
        self,
        *,
        ports: PlatformPorts,
        account_id: int,
        epoch: str,
        account_name: str,
    ) -> SafetyRuntime:
        snapshot_store = SanitizedSnapshotStore(
            artifacts_root=self._runtime_artifacts_dir,
            clock=ports.clock,
        )
        trajectory_logger = RollingJsonlTrajectoryLogger(
            artifacts_root=self._runtime_artifacts_dir,
            clock=ports.clock,
        )
        # ADR-0013：强上下文证明越过 Layer B/C 的点击强制并入本账号 JSONL 轨迹审计
        bind_audit_sink = getattr(ports.input_driver, "set_context_click_audit_sink", None)
        if callable(bind_audit_sink):
            bind_audit_sink(
                TrajectoryContextClickAuditSink(
                    trajectory_logger, account_id=account_id, epoch=epoch
                )
            )

        async def _on_substate_change(new_status: str) -> None:
            sess = self._sessions.get(account_id)
            if sess is None or sess.epoch != epoch:
                return
            if sess.run_status == new_status:
                return
            now_ms = self._now_ms()
            sess.run_status = new_status
            if new_status != "running":
                sess.startup_grace_waiting = False
            yield_metadata = safety.yield_metadata if new_status == "yielding" else {}
            if new_status == "paused":
                sess.paused = True
                sess.pending_manual_single_wave = False
                self._set_startup_buffer(sess, now_ms=now_ms)
                sess.requires_clean_hud_restart = True
                sess.pending_guard_recovery = "human"
            elif new_status == "yielding":
                sess.requires_clean_hud_restart = True
                sess.pending_guard_recovery = "human"
                if sess.demand_table is not None:
                    sess.demand_table.clear_all()
                if sess.modular_ctx is not None:
                    if (
                        sess.modular_ctx.factory_progress_store is None
                        and sess.factory_progress_store is not None
                    ):
                        sess.modular_ctx.factory_progress_store = (
                            sess.factory_progress_store
                        )
                    invalidate_factory_progress_on_human_yield(
                        sess.modular_ctx, reason="human_yield"
                    )
                    invalidate_farm_progress_on_human_yield(
                        sess.modular_ctx, reason="human_yield"
                    )
            overlay_label = (
                f"启动缓冲 {math.ceil((sess.startup_ready_at_ms - now_ms) / 1000)}s 后托管"
                if (
                    new_status == "running"
                    and sess.startup_ready_at_ms is not None
                    and now_ms < sess.startup_ready_at_ms
                )
                else None
            )
            self._sync_overlay_state(
                status=new_status,
                account_name=sess.account_name,
                show=True,
                label_override=overlay_label,
            )
            await self._push_session_snapshot(sess, now_ms=now_ms)
            if new_status == "yielding":
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=now_ms,
                    module="登录与连接",
                    status="waiting",
                    title=f"进入人工退让 · {yield_metadata['yieldReason']}",
                    desc=f"{yield_metadata['yieldReason']}，已停止游戏操作并静默等待。",
                    wait_reason=yield_metadata["yieldReason"],
                    meta=yield_metadata,
                )

        def _stop_cycle_check() -> bool:
            sess = self._sessions.get(account_id)
            if sess is None or sess.epoch != epoch:
                return True
            if sess.paused or sess.manual_single_bypass_hosting_window:
                return False
            hosting_time = self._extract_hosting_time(sess.desired_config)
            return not is_within_hosting_window(hosting_time, self._now_ms())

        async def _pending_buffer() -> bool:
            sess = self._sessions.get(account_id)
            return bool(sess is not None and sess.epoch == epoch and await self._startup_buffer_pending(sess))

        async def _on_startup_grace_change(waiting: bool) -> None:
            sess = self._sessions.get(account_id)
            if sess is None or sess.epoch != epoch or sess.stopped:
                return
            flag = bool(waiting)
            if sess.startup_grace_waiting == flag:
                return
            now_ms = self._now_ms()
            sess.startup_grace_waiting = flag
            if flag:
                if sess.paused or safety.is_paused or sess.run_status != "running":
                    sess.startup_grace_waiting = False
                    return
                self._sync_overlay_state(
                    status="running",
                    account_name=sess.account_name,
                    show=True,
                    label_override=STARTUP_GRACE_OVERLAY_LABEL,
                )
                await self._push_session_snapshot(sess, now_ms=now_ms)
                return
            if not sess.paused and not safety.is_paused and sess.run_status == "running":
                self._sync_overlay_state(
                    status="running",
                    account_name=sess.account_name,
                    show=True,
                )
                await self._push_session_snapshot(sess, now_ms=now_ms)

        async def _on_kickoff_cooldown_change(info: dict[str, Any] | None) -> None:
            sess = self._sessions.get(account_id)
            if sess is None or sess.epoch != epoch or sess.stopped:
                return
            now_ms = self._now_ms()
            if info is not None:
                if sess.paused or safety.is_paused or sess.run_status != "running":
                    return
                resume_at_ms = info.get("resumeAtMs")
                hhmmss = (
                    format_shanghai_hhmmss(int(resume_at_ms))
                    if resume_at_ms is not None
                    else ""
                )
                self._sync_overlay_state(
                    status="running",
                    account_name=sess.account_name,
                    show=True,
                    label_override=(
                        f"顶号冷却中（{hhmmss} 重连）" if hhmmss else "顶号冷却中"
                    ),
                )
                await self._push_session_snapshot(sess, now_ms=now_ms)
                return
            if not sess.paused and not safety.is_paused and sess.run_status == "running":
                self._sync_overlay_state(
                    status="running",
                    account_name=sess.account_name,
                    show=True,
                )
                await self._push_session_snapshot(sess, now_ms=now_ms)

        safety = SafetyRuntime(
            ports=ports,
            account_id=account_id,
            epoch=epoch,
            account_name=account_name,
            sink=self._sink,
            snapshot_store=snapshot_store,
            trajectory_logger=trajectory_logger,
            hud_gate_config=self._scheduler_config.hud_gate_config,
            config=self._scheduler_config.safety_config,
            rng=self._rng,
            on_substate_change=_on_substate_change,
            on_startup_grace_change=_on_startup_grace_change,
            on_kickoff_cooldown_change=_on_kickoff_cooldown_change,
            stop_cycle_check=_stop_cycle_check,
            startup_buffer_pending=_pending_buffer,
        )
        # 悬浮条双向暂停回调由 RealExecutionEngine 统一承接，确保 Web 与悬浮条单一真值源
        ports.overlay_bar.set_pause_toggle_callback(
            lambda paused: self._handle_overlay_pause_toggle(account_id, epoch, paused)
        )
        return safety

    def _buffer_delay(self, configured: float | None, default_s: float) -> float:
        if configured is not None:
            return max(0.0, configured)
        ports = self._platform_ports
        return default_s if ports is not None and not getattr(ports.clock, "is_virtual", False) else 0.0

    @staticmethod
    def _set_startup_buffer(session: _RealAccountSession, *, now_ms: int, delay_s: float = 0.0) -> None:
        session.startup_ready_at_ms = now_ms + round(delay_s * 1000) if delay_s > 0 else None
        session.last_startup_countdown_s = math.ceil(delay_s) if delay_s > 0 else None
        session.startup_grace_waiting = False

    async def _startup_buffer_pending(self, session: _RealAccountSession) -> bool:
        deadline = session.startup_ready_at_ms
        if deadline is None:
            return False
        now_ms = self._now_ms()
        if now_ms < deadline:
            remaining_s = math.ceil((deadline - now_ms) / 1000)
            if remaining_s != session.last_startup_countdown_s:
                session.last_startup_countdown_s = remaining_s
                self._sync_overlay_state(
                    status="running", account_name=session.account_name, show=True,
                    label_override=f"启动缓冲 {remaining_s}s 后托管",
                )
            return True

        self._set_startup_buffer(session, now_ms=now_ms)
        self._sync_overlay_state(status="running", account_name=session.account_name, show=True)
        await self._push_session_snapshot(session, now_ms=now_ms)
        return False

    def _prepare_resume_transition(
        self,
        session: _RealAccountSession,
        *,
        source: str,
        now_ms: int,
    ) -> tuple[str, tuple[int, int, int] | None]:
        """公共恢复状态迁移辅助（供 Web /resume 与悬浮条继续按钮共用），窗外恢复时同步计算 resting 抖动唤醒区间。"""
        hosting_time = self._extract_hosting_time(session.desired_config)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        next_status = "running" if in_window else "resting"
        session.paused = False
        session.run_status = next_status
        session.requires_clean_hud_restart = True
        session.next_wake_at = None

        resting_window: tuple[int, int, int] | None = None
        if not in_window:
            wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                hosting_time, now_ms, session=session
            )
            resting_window = (wake_min, wake_max, wake_at)
            session.pending_window_open_jitter_until_ms = wake_at
            session.set_wake_window(
                cooldown_tier="resting",
                next_wake_min_at=wake_min,
                next_wake_max_at=wake_max,
                next_wake_at=wake_at,
            )
        else:
            session.pending_window_open_jitter_until_ms = None

        delay_s = self._buffer_delay(self._scheduler_config.resume_delay_s, DEFAULT_RESUME_DELAY_S) if (
            in_window and source == "web"
        ) else 0.0
        self._set_startup_buffer(session, now_ms=now_ms, delay_s=delay_s)
        if session.safety is not None:
            session.safety.request_resume(
                source="overlay_bar" if source == "overlay" else source,
                skip_next_kickoff_cooldown=in_window,
            )
            session.safety.run_status = next_status
            if not in_window:
                session.safety.cancel_user_takeover()
        self._sync_overlay_state(
            status=next_status,
            account_name=session.account_name,
            show=True,
            label_override=(
                f"启动缓冲 {session.last_startup_countdown_s}s 后托管" if delay_s > 0 else None
            ),
        )
        return next_status, resting_window

    async def _persist_resume_effects(
        self,
        session: _RealAccountSession,
        *,
        source: str,
        now_ms: int,
        next_status: str,
        resting_window: tuple[int, int, int] | None,
    ) -> None:
        if resting_window is not None:
            wake_min, wake_max, wake_at = resting_window
            await self._sink.update_runtime_state(
                session.account_id,
                now_ms=now_ms,
                last_cooldown_tier="resting",
                next_wake_min_at=wake_min,
                next_wake_max_at=wake_max,
                next_wake_at=wake_at,
            )
        await self._push_session_snapshot(session, now_ms=now_ms)
        suffix = "（悬浮状态条）" if source == "overlay" else ""
        await self._sink.append_event(
            session.account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="info" if next_status == "running" else "waiting",
            title=(
                f"真实执行引擎已恢复运行{suffix}"
                if next_status == "running"
                else "已解除手动暂停（当前位于托管休息时间窗）"
            ),
            desc=(
                f"已{'通过桌面悬浮状态条' if source == 'overlay' else ''}解除手动暂停，下一轮巡检将强制重过基地干净 HUD 门禁重新起步。"
                if next_status == "running"
                else "已解除手动暂停，因当前处于托管时间窗之外自动进入托管休息待命。"
            ),
            wait_reason="" if next_status == "running" else "位于托管时间窗之外",
            meta={"source": source},
        )

    def _handle_overlay_pause_toggle(
        self, account_id: int, epoch: str, paused: bool
    ) -> None:
        """承接桌面无焦点悬浮条「暂停 / 继续」回调：跨线程触发时通过 call_soon_threadsafe 安全投递至 asyncio 主循环。"""
        loop = self._event_loop
        running_loop: asyncio.AbstractEventLoop | None = None
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if loop is not None and not loop.is_closed() and running_loop is not loop:
            loop.call_soon_threadsafe(
                self._apply_overlay_pause_toggle_on_loop,
                account_id,
                epoch,
                paused,
            )
            return

        self._apply_overlay_pause_toggle_on_loop(account_id, epoch, paused)

    def _apply_overlay_pause_toggle_on_loop(
        self, account_id: int, epoch: str, paused: bool
    ) -> None:
        session = self._sessions.get(account_id)
        if session is None or session.epoch != epoch:
            return
        self._ensure_display_sleep_guard()
        if paused:
            if session.paused and session.run_status == "paused":
                return
            session.paused = True
            session.run_status = "paused"
            self._set_startup_buffer(session, now_ms=self._now_ms())
            session.requires_clean_hud_restart = True
            session.pending_guard_recovery = "human"
            if session.safety is not None:
                session.safety.request_pause(source="overlay")
            else:
                self._sync_overlay_state(
                    status="paused", account_name=session.account_name, show=True
                )
            session.wake_event.set()
            session.status_event.set()
            self._schedule_overlay_sync(
                account_id,
                epoch,
                paused=True,
                next_status="paused",
                resting_window=None,
            )
        else:
            if not session.paused and session.run_status != "paused":
                return
            now_ms = self._now_ms()
            next_status, resting_window = self._prepare_resume_transition(
                session,
                source="overlay",
                now_ms=now_ms,
            )
            session.wake_event.set()
            session.status_event.set()
            self._schedule_overlay_sync(
                account_id,
                epoch,
                paused=False,
                next_status=next_status,
                resting_window=resting_window,
            )

    def _schedule_overlay_sync(
        self,
        account_id: int,
        epoch: str,
        *,
        paused: bool,
        next_status: str,
        resting_window: tuple[int, int, int] | None,
    ) -> None:
        async def _sync() -> None:
            session = self._sessions.get(account_id)
            if session is None or session.epoch != epoch:
                return
            now_ms = self._now_ms()
            if paused:
                await self._push_session_snapshot(session, now_ms=now_ms)
                await self._sink.append_event(
                    account_id,
                    epoch=epoch,
                    ts=now_ms,
                    module="登录与连接",
                    status="waiting",
                    title="真实执行引擎已手动暂停（悬浮状态条）",
                    desc="已由桌面无焦点悬浮状态条触发手动暂停，停止游戏操作并释放焦点。",
                    wait_reason="悬浮状态条主动触发手动暂停",
                    meta={"source": "overlay"},
                )
            else:
                await self._persist_resume_effects(
                    session,
                    source="overlay",
                    now_ms=now_ms,
                    next_status=next_status,
                    resting_window=resting_window,
                )

        loop = self._event_loop
        if loop is None or loop.is_closed():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        task = loop.create_task(_sync(), name=f"real-overlay-sync-{account_id}")
        self._track_aux_task(task)

    async def _cleanup_after_circuit_breaker(self, account_id: int) -> None:
        session = self._sessions.pop(account_id, None)
        if session is not None:
            session.stopped = True
            idle_sched = self._build_session_scheduler_snapshot(
                session,
                now_ms=self._now_ms(),
                queue_state_override="idle",
            )
            await self._sink.update_snapshot_scheduler(
                account_id,
                idle_sched,
                updated_at=self._now_ms(),
            )
            session.scheduler = None
            session.ledger = None
            if session.demand_table is not None:
                session.demand_table.clear_all()
            session.demand_table = None
            session.rewarded_ad_ledger = None
            session.modular_ctx = None
            session.cached_module_cards.clear()
            self._signal_event_threadsafe(session.status_event)
            self._signal_event_threadsafe(session.cycle_event)
            if not self._sessions:
                self._release_platform_resources(hide_overlay=False)

    # ------------------------------------------------------------------
    # ExecutionEngine Lifecycle Protocol
    # ------------------------------------------------------------------

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        self._event_loop = asyncio.get_running_loop()
        async with self._window_lock:
            for other_id in list(self._sessions.keys()):
                if other_id == account_id:
                    continue
                other_acc = self._sink.store.get_account(other_id)
                if other_acc is None or not other_acc.get("isStarted"):
                    old_sess = self._sessions.pop(other_id, None)
                    if old_sess is not None and old_sess.duty_task is not None:
                        old_sess.duty_task.cancel()
                    continue
                other_name = str(other_acc.get("nickname") or f"角色#{other_id}")
                other_status = str(other_acc.get("runStatus") or self._sessions[other_id].run_status)
                raise EngineWindowConflictError(
                    f"单机单微信窗口互斥：进程内真实视觉引擎当前已被角色「{other_name}」(#{other_id}，状态：{other_status})占用。",
                    conflicting_account_id=other_id,
                    conflicting_nickname=other_name,
                    conflicting_status=other_status,
                )

            # 若同账号重复启动，先清理旧后台任务
            prev_same = self._sessions.pop(account_id, None)
            if prev_same is not None and prev_same.duty_task is not None:
                prev_same.duty_task.cancel()
                await asyncio.gather(prev_same.duty_task, return_exceptions=True)

            acc_row_pre = self._sink.store.get_account(account_id)
            account_name_pre = str((acc_row_pre or {}).get("nickname") or "")
            self._acquire_window_mutex(account_id, account_name=account_name_pre)

            now_ms = self._now_ms()
            cfg_copy = copy.deepcopy(desired_config)
            epoch = self._next_epoch(account_id, now_ms)
            await self._sink.activate_epoch(account_id, epoch)

            if self._platform_ports is None and self._auto_bind_platform_ports:
                from backend.vision.macos.runtime import (
                    MacOSPermissionError,
                    MacOSPlatformError,
                )

                try:
                    self.resolve_platform_ports()
                except (MacOSPermissionError, MacOSPlatformError) as exc:
                    self._release_window_mutex()
                    is_perm = isinstance(exc, MacOSPermissionError)
                    await self._sink.trip_circuit_breaker(
                        account_id,
                        epoch=epoch,
                        reason=str(exc),
                        fault_code="PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE",
                        stage="preflight",
                        module="登录与连接",
                        title="缺少 macOS 权限，已安全停机" if is_perm else "macOS 视觉适配层不可用，已安全停机",
                        ts=now_ms,
                    )
                    await self._sink.upsert_wave_log(
                        account_id,
                        **build_incident_wave_kwargs(
                            epoch=epoch,
                            ts_ms=now_ms,
                            module="登录与连接",
                            title="缺少 macOS 权限，已安全停机" if is_perm else "macOS 视觉适配层不可用，已安全停机",
                            detail=str(exc),
                            fault_code="PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE",
                        ),
                    )
                    return

            projection = self._project_for_config(cfg_copy)
            hosting_time = self._extract_hosting_time(cfg_copy)
            in_window = is_within_hosting_window(hosting_time, now_ms)
            run_status = "running" if in_window else "resting"

            acc_row = self._sink.store.get_account(account_id)
            account_name = str((acc_row or {}).get("nickname") or "")

            session = _RealAccountSession(
                account_id=account_id,
                epoch=epoch,
                config_revision=int(config_revision),
                desired_config=cfg_copy,
                projection=projection,
                projection_version=1,
                run_status=run_status,
                started_at_ms=now_ms,
                account_name=account_name,
            )

            if not in_window:
                if session.pending_guard_recovery != "human":
                    session.pending_guard_recovery = "non_human"
                wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                    hosting_time, now_ms, session=session
                )
                session.pending_window_open_jitter_until_ms = wake_at
                session.set_wake_window(
                    cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                )
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    last_cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                )
            else:
                # 玩家手动重启新会话时忽略停机前残留的 5~10 分钟短休眠，立即冷启动排空
                # （严格保留 paused_tasks_json、farm_plots_json 与持久化长冷却时间戳）
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    last_cooldown_tier="",
                    next_wake_min_at=None,
                    next_wake_max_at=None,
                    next_wake_at=None,
                )

            if self._platform_ports is not None:
                ports = self._platform_ports
                if (
                    self._event_loop is not None
                    and threading.current_thread() is threading.main_thread()
                    and hasattr(ports.overlay_bar, "set_main_thread_dispatcher")
                ):
                    ports.overlay_bar.set_main_thread_dispatcher(
                        self._event_loop.call_soon_threadsafe
                    )
                ports.activity_monitor.reset_emergency_stop()
                session.safety = self._build_safety_runtime(
                    ports=ports,
                    account_id=account_id,
                    epoch=epoch,
                    account_name=account_name,
                )
                session.safety.run_status = run_status
                if in_window:
                    session.safety.request_user_takeover()
                ports.activity_monitor.start()
                geom = ports.window.locate_window()
                if geom is not None:
                    ports.overlay_bar.attach_to_window(geom)

            # 冷启动按 SQLite 台账一次性水合未跨日 finished(daily)、未到期长冷却 waiting_schedule 与持久化 manual_paused
            eff_task_reg = self._effective_task_registry()
            daily_ledger = self._sink.store.get_real_engine_daily_ledger(
                account_id, now_ms=now_ms
            )
            runtime_state = self._sink.store.get_real_engine_runtime_state(account_id)
            window_title = str((acc_row or {}).get("engineBinding", {}).get("windowTitle", "") or "")
            pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
                account_id,
                include_failed=True,
            )
            session.demand_table = ModuleDemandTable(
                registry=eff_task_reg,
                epoch=epoch,
                day_key=format_shanghai_day(now_ms),
            )
            self._bind_demand_table_to_degradation(session)
            session.ledger = SharedResourceLedger()
            session.fact_store = build_default_fact_store(
                day_key=format_shanghai_day(now_ms),
                epoch=epoch,
                clock_fn=self._now_ms,
                registry=eff_task_reg,
            )
            session.rewarded_ad_ledger = RewardedAdSessionLedger(epoch=epoch)
            session.scheduler = TaskScheduler(
                registry=eff_task_reg,
                ledger=session.ledger,
                demand_table=session.demand_table,
                fact_store=session.fact_store,
                clock_fn=self._now_ms,
                observe_hud_on_ledger_fresh=True,
                cycle_loop_policy=self._scheduler_config.cycle_loop_policy,
                rewarded_ad_ledger=session.rewarded_ad_ledger,
                group_wakeup_resolver=(
                    lambda gid, c, ts, _s=session: self._resolve_independent_group_wake_ms(
                        _s, gid, c, ts
                    )
                ),
            )
            session.modular_ctx = CycleContext.for_snapshot(
                account_id=account_id,
                epoch=epoch,
                desired_config=cfg_copy,
                projection=projection,
                sink=self._sink,
                now_ms=now_ms,
                config_revision=int(config_revision),
                projection_version=1,
                run_status=run_status,
                window_title=window_title,
                ports=self._platform_ports,
                safety=session.safety,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                pending_redeem_codes=pending_codes,
                completed_cycles=0,
                last_cooldown_tier=session.last_cooldown_tier,
                next_wake_min_at=session.next_wake_min_at,
                next_wake_max_at=session.next_wake_max_at,
                next_wake_at=session.next_wake_at,
                registered_module_ids=self._module_registry.module_ids,
                clock_fn=self._now_ms,
                ledger=session.ledger,
                demand_table=session.demand_table,
                fact_store=session.fact_store,
                rewarded_ad_ledger=session.rewarded_ad_ledger,
            )
            self._apply_execution_config_to_ctx(session, session.modular_ctx)
            self._bind_factory_progress_ledger(session, session.modular_ctx)
            await session.scheduler.hydrate(
                session.modular_ctx,
                paused_targets=runtime_state.get("pausedTasks", ()),
            )
            if not in_window:
                session.pending_guard_recovery = "non_human"
                wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                    hosting_time, now_ms, session=session
                )
                session.pending_window_open_jitter_until_ms = wake_at
                wake_kind = (
                    "p0_schedule"
                    if session.scheduler.has_due_or_ready_p0(
                        now_ms=wake_at or now_ms, ctx=session.modular_ctx
                    )
                    else "regular"
                )
                session.set_wake_window(
                    cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                    next_wake_kind=wake_kind,
                )
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    last_cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                )

            effective_startup_delay_s = self._buffer_delay(
                self._scheduler_config.startup_delay_s,
                DEFAULT_STARTUP_DELAY_S,
            )
            if in_window:
                self._set_startup_buffer(session, now_ms=self._now_ms(), delay_s=effective_startup_delay_s)

            self._sessions[account_id] = session
            self._acquire_display_sleep_guard()
            startup_label = (
                f"启动缓冲 {session.last_startup_countdown_s}s 后托管"
                if session.startup_ready_at_ms is not None
                else None
            )
            self._sync_overlay_state(
                status=run_status,
                account_name=account_name,
                show=True,
                label_override=startup_label,
                next_wake_at_ms=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
                now_ms=now_ms,
                session=session,
            )
            # 检查点 1：初始子态快照推送
            await self._push_session_snapshot(session, now_ms=now_ms)

            active_sources = list(projection.factory.active_demand_priority)
            delay_suffix = (
                f" · 将在 {int(round(effective_startup_delay_s))} 秒缓冲后开始托管"
                if session.startup_ready_at_ms is not None
                else ""
            )
            await self._sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_ms,
                module="登录与连接",
                status="success" if run_status == "running" else "waiting",
                title="真实执行引擎已启动并生成排产投影",
                desc=(
                    f"分配新代际 {epoch} · 配置修订 #v{config_revision} · "
                    f"生效需求源：{', '.join(active_sources) if active_sources else '无'}"
                    f"{delay_suffix}"
                ),
                meta={
                    "epoch": epoch,
                    "configRevision": int(config_revision),
                    "activeDemandPriority": active_sources,
                    "startupDelaySeconds": effective_startup_delay_s,
                },
            )

            if self._enable_background_loop and self._platform_ports is not None:
                session.duty_task = asyncio.create_task(
                    self._duty_loop(account_id, epoch),
                    name=f"real-engine-duty-{account_id}",
                )

    async def stop(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.pop(account_id, None)
            if session is not None:
                session.stopped = True
                session.startup_grace_waiting = False
                if session.demand_table is not None:
                    session.demand_table.clear_all()
                if session.safety is not None:
                    session.safety.request_stop()
                session.wake_event.set()
                session.status_event.set()
                session.cycle_event.set()
                if session.duty_task is not None and not session.duty_task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(session.duty_task), timeout=1.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        session.duty_task.cancel()
                        await asyncio.gather(session.duty_task, return_exceptions=True)

            if self._aux_tasks:
                pending_aux = list(self._aux_tasks)
                await asyncio.gather(*pending_aux, return_exceptions=True)

            now_ms = self._now_ms()
            if not self._sessions:
                self._release_display_sleep_guard()
                self._release_window_mutex()
            if session is not None and not self._sessions:
                self._release_platform_resources(hide_overlay=True)
            if session is not None:
                tracker = session.active_wave_tracker
                if tracker is not None and not tracker.is_finalized:
                    await self._finalize_and_persist_wave(
                        session,
                        tracker,
                        ended_at_ms=now_ms,
                        outcome_status="stopped",
                        next_state="stopped",
                    )
            await self._sink.clear_scheduling_projection(account_id)
            if session is not None:
                idle_scheduler = self._build_session_scheduler_snapshot(
                    session, now_ms=now_ms, queue_state_override="idle"
                )
                await self._sink.freeze_snapshot(account_id, scheduler=idle_scheduler)
            else:
                await self._sink.freeze_snapshot(account_id)
            if session is not None:
                await self._sink.append_event(
                    account_id,
                    epoch=session.epoch,
                    ts=now_ms,
                    module="登录与连接",
                    status="info",
                    title="真实执行引擎已停止托管",
                    desc="已冻结最后一份已实现模块运行快照并释放截帧流、键鼠监听与悬浮状态条。",
                )

    async def shutdown(self) -> None:
        """应用关闭时清理全部活跃真实引擎会话与后台值守协程。"""
        for account_id in list(self._sessions.keys()):
            await self.stop(account_id)
        self._release_display_sleep_guard()

    async def pause(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or (session.paused and session.run_status == "paused"):
                if session is not None:
                    self._ensure_display_sleep_guard()
                return
            self._ensure_display_sleep_guard()
            now_ms = self._now_ms()
            session.paused = True
            session.run_status = "paused"
            session.pending_manual_single_wave = False
            self._set_startup_buffer(session, now_ms=now_ms)
            session.requires_clean_hud_restart = True
            session.pending_guard_recovery = "human"
            if session.safety is not None:
                session.safety.request_pause(source="web")
            elif self._platform_ports is not None and self._platform_ports.window.is_streaming():
                self._platform_ports.window.stop_stream()
            self._sync_overlay_state(
                status="paused",
                account_name=session.account_name,
                show=True,
                session=session,
            )
            session.wake_event.set()
            await self._push_session_snapshot(session, now_ms=now_ms)
            await self._sink.append_event(
                account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting",
                title="真实执行引擎已手动暂停",
                desc="已立即停止游戏操作并释放窗口焦点，保留当前会话上下文，等待手动继续。",
                wait_reason="玩家主动触发手动暂停",
                meta={"source": "web"},
            )

    async def resume(self, account_id: int) -> None:
        self._event_loop = asyncio.get_running_loop()
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or (not session.paused and session.run_status != "paused"):
                if session is not None:
                    self._ensure_display_sleep_guard()
                return
            self._ensure_display_sleep_guard()
            now_ms = self._now_ms()
            next_status, resting_window = self._prepare_resume_transition(
                session,
                source="web",
                now_ms=now_ms,
            )
            session.wake_event.set()
            await self._persist_resume_effects(
                session,
                source="web",
                now_ms=now_ms,
                next_status=next_status,
                resting_window=resting_window,
            )

    def bind_active_scheduler(
        self,
        account_id: int,
        scheduler: TaskScheduler | None,
        ctx: CycleContext | None = None,
    ) -> None:
        """为活跃角色会话绑定当前扁平调度器与上下文，使活跃排空期热更新、单任务暂停与解除降级共用同一实例。"""
        session = self._sessions.get(account_id)
        if session is None:
            return
        session.scheduler = scheduler
        session.ledger = scheduler.ledger if scheduler is not None else None
        if scheduler is not None and scheduler.demand_table is not None:
            session.demand_table = scheduler.demand_table
        elif ctx is not None and ctx.demand_table is not None:
            session.demand_table = ctx.demand_table
            if scheduler is not None:
                scheduler.bind_demand_table(session.demand_table)
        elif scheduler is not None and session.demand_table is not None:
            scheduler.bind_demand_table(session.demand_table)
        if ctx is not None:
            session.modular_ctx = ctx
        if session.modular_ctx is not None and session.ledger is not None:
            session.modular_ctx.ledger = session.ledger
        if session.modular_ctx is not None and session.demand_table is not None:
            session.modular_ctx.demand_table = session.demand_table
        self._bind_demand_table_to_degradation(session)

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        session = self._sessions.get(account_id)
        if session is None:
            return None

        now_ms = self._now_ms()
        prev_cfg = session.desired_config
        cfg_copy = copy.deepcopy(desired_config)
        session.desired_config = cfg_copy
        session.config_revision = int(config_revision)
        session.projection = self._project_for_config(cfg_copy)
        session.projection_version += 1

        hosting_time = self._extract_hosting_time(cfg_copy)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        should_wake_loop = True

        # 严格守则：配置热更新绝不自动解除手动暂停 paused；休眠期（cooling）热更新绝不提前打破 5~10 分钟休眠（切出托管窗除外）
        if not session.paused and session.run_status != "paused":
            if not in_window:
                session.pending_manual_single_wave = False
                self._set_startup_buffer(session, now_ms=now_ms)
                if self._platform_ports is not None and self._platform_ports.window.is_streaming():
                    self._platform_ports.window.stop_stream()
                session.run_status = "resting"
                if session.safety is not None:
                    session.safety.run_status = "resting"
                    session.safety.cancel_user_takeover()
                if session.pending_guard_recovery != "human":
                    session.pending_guard_recovery = "non_human"
                wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                    hosting_time, now_ms, session=session
                )
                session.pending_window_open_jitter_until_ms = wake_at
                session.set_wake_window(
                    cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                )
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    last_cooldown_tier="resting",
                    next_wake_min_at=wake_min,
                    next_wake_max_at=wake_max,
                    next_wake_at=wake_at,
                )
            elif session.run_status == "cooling":
                # 轮间冷却休眠期间仍在托管时间窗内：仅静默更新投影与配置，严禁打破 5~10 分钟休眠
                should_wake_loop = False
            elif session.run_status == "resting":
                session.run_status = "running"
                session.pending_window_open_jitter_until_ms = None
                session.set_wake_window(
                    cooldown_tier="",
                    next_wake_min_at=None,
                    next_wake_max_at=None,
                    next_wake_at=None,
                )
                if session.safety is not None:
                    session.safety.run_status = "running"
        else:
            should_wake_loop = False

        # 同步活跃调度器与共享资源账本：
        # - 活跃排空期（running）即时应用开关启停、配额扩容、finished(cycle) 参数变更重激活与跨档重算抢占；
        # - 冷却/休息/暂停期静默更新开关与 P0~P3 档位视图（同步刷新 evt-state.scheduler），绝不打破休眠或暂停。
        if session.scheduler is not None and session.modular_ctx is not None:
            changed_targets = detect_changed_task_targets(
                prev_cfg, cfg_copy, registry=session.scheduler.registry
            )
            await session.scheduler.apply_config_update(
                session.modular_ctx,
                desired_config=cfg_copy,
                projection=session.projection,
                changed_task_ids=changed_targets,
            )
        elif session.demand_table is not None:
            session.demand_table.prune_for_projection(session.projection)

        if not session.paused and session.run_status != "paused":
            self._sync_overlay_state(
                status=session.run_status,
                account_name=session.account_name,
                show=True,
                label_override=(
                    STARTUP_GRACE_OVERLAY_LABEL
                    if session.run_status == "running" and session.startup_grace_waiting
                    else None
                ),
                next_wake_at_ms=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
                now_ms=now_ms,
                session=session,
            )

        if should_wake_loop:
            session.wake_event.set()
        await self._push_session_snapshot(session, now_ms=now_ms)
        active_sources = list(session.projection.factory.active_demand_priority)
        status_label = REAL_STATUS_LABELS.get(session.run_status, "运行中")
        await self._sink.append_event(
            account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="info",
            title=f"配置热更新已重算排产投影 (#v{config_revision})",
            desc=(
                f"生效需求源：{', '.join(active_sources) if active_sources else '无'} · "
                f"当前状态：{status_label}"
            ),
            meta={
                "configRevision": int(config_revision),
                "projectionVersion": session.projection_version,
                "activeDemandPriority": active_sources,
            },
        )

    async def on_redeem_codes_updated(self) -> None:
        self._redeem_refresh_count += 1
        now_ms = self._now_ms()
        for session in list(self._sessions.values()):
            await self._push_session_snapshot(session, now_ms=now_ms)

    async def set_task_paused(
        self, account_id: int, target_id: str, paused: bool
    ) -> dict[str, Any]:
        """单任务/折叠分组持久化暂停与恢复：不修改期望配置、不递增配置修订号、停机/休眠/休息期可预设且绝不打破休眠。"""
        now_ms = self._now_ms()
        current_paused = await self._sink.get_paused_tasks(account_id)
        canonical_key, affected_ids, next_paused = apply_paused_target_mutation(
            current_paused,
            self._module_registry,
            target_id,
            bool(paused),
        )
        persisted_paused = await self._sink.set_paused_tasks(
            account_id,
            next_paused,
            now_ms=now_ms,
        )

        session = self._sessions.get(account_id)
        if session is not None:
            if session.modular_ctx is not None:
                session.modular_ctx.runtime_state["pausedTasks"] = list(persisted_paused)
            if paused and session.demand_table is not None:
                session.demand_table.clear_source(canonical_key)
                session.demand_table.clear_sources(affected_ids)
            if session.scheduler is not None:
                session.scheduler.set_task_paused(
                    canonical_key,
                    bool(paused),
                    now_ms=now_ms,
                )
            scheduler_snap = self._build_session_scheduler_snapshot(session, now_ms=now_ms)
            new_rev = await self._sink.update_snapshot_scheduler(
                account_id,
                scheduler_snap,
                updated_at=now_ms,
            )
        else:
            cfg_rec = self._sink.store.get_account_config(account_id)
            desired_cfg = cfg_rec["desiredConfig"] if cfg_rec is not None else {}
            daily_ledger = self._sink.store.get_real_engine_daily_ledger(
                account_id, now_ms=now_ms
            )
            runtime_state = self._sink.store.get_real_engine_runtime_state(account_id)
            pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
                account_id, include_failed=True
            )
            proj = self._project_for_config(desired_cfg) if desired_cfg else None
            scheduler_snap = build_static_scheduler_snapshot(
                desired_config=desired_cfg,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                now_ms=now_ms,
                queue_state="idle",
                registry=self._module_registry,
                projection=proj,
                pending_redeem_codes=pending_codes,
            )
            new_rev = await self._sink.update_snapshot_scheduler(
                account_id,
                scheduler_snap,
                updated_at=now_ms,
            )

        return {
            "accountId": int(account_id),
            "targetId": canonical_key,
            "paused": bool(paused),
            "affectedTaskIds": list(affected_ids),
            "pausedTasks": list(persisted_paused),
            "scheduler": scheduler_snap,
            "revision": int(new_rev or 0),
        }

    @staticmethod
    def _reset_gather_failure_counters(
        session: _RealAccountSession, task_ids: Iterable[str]
    ) -> None:
        if session.modular_ctx is None:
            return
        from backend.engine.modules.island.gather import (
            GATHER_AUTO_CONSECUTIVE_FAILURES_KEY,
        )

        gather_failures = session.modular_ctx.get_output(
            GATHER_AUTO_CONSECUTIVE_FAILURES_KEY
        )
        if isinstance(gather_failures, dict):
            for cleared_tid in task_ids:
                if cleared_tid.startswith("island.gather.") and ":" in cleared_tid:
                    scene_key = cleared_tid.split(":", 1)[0].rsplit(".", 1)[-1].strip()
                    if scene_key in gather_failures:
                        gather_failures[scene_key] = 0

    async def clear_task_degradation(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        """解除当前会话内指定子任务（含单贸易泊位、整组或 bootstrap）的局部降级并立即刷新快照。"""
        now_ms = self._now_ms()
        clean_target, matched_descs = resolve_clear_degradation_target(
            self._module_registry, task_id
        )
        session = self._sessions.get(account_id)
        if session is None:
            snap = self._sink.store.get_runtime_snapshot(account_id)
            return {
                "accountId": int(account_id),
                "targetId": clean_target,
                "cleared": False,
                "clearedTaskIds": [],
                "message": "当前角色未处于活跃会话，无会话内降级状态可解除",
                "scheduler": snap["scheduler"] if snap is not None else None,
                "revision": int(snap["revision"]) if snap is not None else 0,
            }

        cleared_list: list[str] = []
        if session.scheduler is not None:
            cleared_list.extend(
                session.scheduler.clear_task_degradation(
                    clean_target,
                    ctx=session.modular_ctx,
                    now_ms=now_ms,
                )
            )
        # 兜底清理直接记录在 safety.degradation / modular_ctx.degradation 上的子任务与关联建筑降级记录
        for tdesc in matched_descs:
            mod = self._module_registry.module_for_task(tdesc.task_id)
            target_card = mod.descriptor.target_card if mod is not None else ""
            removed = False
            if session.safety is not None:
                if session.safety.degradation.clear_task_degraded(tdesc.task_id) is not None:
                    removed = True
                if target_card and session.safety.degradation.clear_buildings_for_card(target_card):
                    removed = True
            if session.modular_ctx is not None:
                if session.modular_ctx.degradation.clear_task_degraded(tdesc.task_id) is not None:
                    removed = True
                if target_card and session.modular_ctx.degradation.clear_buildings_for_card(
                    target_card
                ):
                    removed = True
            if removed and tdesc.task_id not in cleared_list:
                cleared_list.append(tdesc.task_id)

        if not cleared_list:
            snap = self._sink.store.get_runtime_snapshot(account_id)
            return {
                "accountId": int(account_id),
                "targetId": clean_target,
                "cleared": False,
                "clearedTaskIds": [],
                "message": "指定任务当前未处于降级状态",
                "scheduler": (
                    self._build_session_scheduler_snapshot(session, now_ms=now_ms)
                ),
                "revision": int(snap["revision"]) if snap is not None else 0,
            }

        # 手工解除主动补采子任务降级时，同步清零该子场景本会话内的自动偶发连败计数
        self._reset_gather_failure_counters(session, cleared_list)

        # 刷新完整会话快照（同步更新 evt-state.scheduler 与业务卡片 layout.alert，绝不打破当前休眠/暂停态）
        await self._push_session_snapshot(session, now_ms=now_ms)
        snap_after = self._sink.store.get_runtime_snapshot(account_id)
        return {
            "accountId": int(account_id),
            "targetId": clean_target,
            "cleared": True,
            "clearedTaskIds": cleared_list,
            "message": f"已解除 {len(cleared_list)} 项任务的当前会话降级状态",
            "scheduler": snap_after["scheduler"] if snap_after is not None else None,
            "revision": int(snap_after["revision"]) if snap_after is not None else 0,
        }

    async def trigger_task_now(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        """活跃调度队列单任务一键直接启动（仅执行该单任务及必要前置建账，倒计时按本次执行结果重算）。"""
        now_ms = self._now_ms()
        tdesc = resolve_trigger_task_target(self._module_registry, task_id)
        session = self._sessions.get(account_id)
        if session is None or session.stopped:
            raise TaskControlConflictError(
                "当前角色未处于活跃托管会话，请先启动托管后再直接启动单任务"
            )
        if session.paused or (session.safety is not None and session.safety.is_paused):
            raise TaskControlConflictError(
                "当前角色处于手动暂停状态，请先继续运行后再直接启动单任务"
            )
        if session.run_status in ("starting", "stopping", "error", "stopped"):
            raise TaskControlConflictError(
                "当前角色状态暂不支持单任务直接启动，请等待托管就绪后再试"
            )
        if session.scheduler is None:
            raise TaskControlConflictError("调度器正在初始化，请稍后再试")

        tdesc, cleared_degraded, already_queued = session.scheduler.request_manual_trigger(
            tdesc.task_id,
            ctx=session.modular_ctx,
            now_ms=now_ms,
        )
        if cleared_degraded:
            if session.safety is not None:
                session.safety.degradation.clear_task_degraded(tdesc.task_id)
            if session.modular_ctx is not None:
                session.modular_ctx.degradation.clear_task_degraded(tdesc.task_id)
            self._reset_gather_failure_counters(session, (tdesc.task_id,))

        was_quiescent = session.run_status in ("cooling", "resting")
        was_yielding = session.run_status == "yielding"
        in_startup_buffer = (
            session.startup_ready_at_ms is not None
            and now_ms < session.startup_ready_at_ms
        )
        is_in_active_wave = (
            session.run_status == "running"
            and not session.pending_manual_single_wave
            and not in_startup_buffer
        )

        buffer_delay_s = 0.0
        if (
            was_quiescent
            or was_yielding
            or session.pending_manual_single_wave
            or in_startup_buffer
        ):
            buffer_delay_s = self._buffer_delay(
                self._scheduler_config.manual_trigger_delay_s,
                DEFAULT_MANUAL_TRIGGER_DELAY_S,
            )
            if session.safety is not None:
                session.safety.request_user_takeover()
            if buffer_delay_s > 0:
                if was_quiescent:
                    session.pending_manual_single_wave = True
                    session.run_status = "running"
                    if session.safety is not None:
                        session.safety.run_status = "running"
                self._set_startup_buffer(session, now_ms=now_ms, delay_s=buffer_delay_s)
                self._sync_overlay_state(
                    status=(
                        "running"
                        if (was_quiescent or session.pending_manual_single_wave)
                        else session.run_status
                    ),
                    account_name=session.account_name,
                    show=True,
                    label_override=f"启动缓冲 {session.last_startup_countdown_s}s 后托管",
                )

        if (cleared_degraded and not is_in_active_wave) or buffer_delay_s > 0:
            await self._push_session_snapshot(session, now_ms=now_ms)
            snap_after = self._sink.store.get_runtime_snapshot(account_id)
            scheduler_snap = (
                snap_after["scheduler"]
                if snap_after is not None
                else self._build_session_scheduler_snapshot(session, now_ms=now_ms)
            )
            new_rev = int(snap_after["revision"]) if snap_after is not None else 0
        else:
            scheduler_snap = self._build_session_scheduler_snapshot(session, now_ms=now_ms)
            new_rev = int(
                (
                    await self._sink.update_snapshot_scheduler(
                        account_id,
                        scheduler_snap,
                        updated_at=now_ms,
                    )
                )
                or 0
            )

        self._signal_event_threadsafe(session.wake_event)

        if already_queued:
            msg = f"「{tdesc.display_name}」已在直启队列中，等待立即执行"
        elif is_in_active_wave:
            msg = f"已将「{tdesc.display_name}」加入优先直启，当前步骤完成后立即执行"
        elif buffer_delay_s > 0:
            delay_sec = math.ceil(buffer_delay_s)
            if cleared_degraded:
                msg = f"已解除降级并触发「{tdesc.display_name}」，{delay_sec}s 后将拉起游戏前台执行，请松开键鼠"
            else:
                msg = f"已触发「{tdesc.display_name}」，{delay_sec}s 后将拉起游戏前台执行，请松开键鼠"
        elif cleared_degraded:
            msg = f"已解除降级并触发「{tdesc.display_name}」立即执行"
        else:
            msg = f"已触发「{tdesc.display_name}」立即执行"

        return {
            "accountId": int(account_id),
            "taskId": tdesc.task_id,
            "displayName": tdesc.display_name,
            "triggered": True,
            "clearedDegraded": bool(cleared_degraded),
            "queued": bool(is_in_active_wave or already_queued),
            "message": msg,
            "runStatus": session.run_status,
            "startupReadyAtMs": session.startup_ready_at_ms,
            "serverNowMs": now_ms,
            "scheduler": scheduler_snap,
            "revision": new_rev,
        }

    # ------------------------------------------------------------------
    # Periodic Duty Scheduler (7-Stage Pipeline + Adaptive Cooldown + Resting)
    # ------------------------------------------------------------------

    async def _enter_resting_if_needed(
        self,
        session: _RealAccountSession,
        *,
        hosting_time: str,
        now_ms: int,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        ports = self._platform_ports
        if ports is not None and ports.window.is_streaming():
            ports.window.stop_stream()
        self._ensure_display_sleep_guard()

        need_transition = (
            session.run_status != "resting"
            or session.last_cooldown_tier != "resting"
            or session.next_wake_at is None
        )
        if not need_transition:
            return

        session.pending_manual_single_wave = False
        self._set_startup_buffer(session, now_ms=now_ms)
        was_resting = session.run_status == "resting"
        if session.pending_guard_recovery != "human":
            session.pending_guard_recovery = "non_human"
        wake_min, wake_max, wake_at = self._compute_resting_wake_window(
            hosting_time, now_ms, session=session
        )
        session.pending_window_open_jitter_until_ms = wake_at
        resting_wake_kind = (
            "p0_schedule"
            if (
                wake_at is not None
                and session.scheduler is not None
                and session.scheduler.has_due_or_ready_p0(
                    now_ms=wake_at, ctx=session.modular_ctx
                )
            )
            else "regular"
        )
        session.set_wake_window(
            cooldown_tier="resting",
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
            next_wake_kind=resting_wake_kind,
        )
        await self._sink.update_runtime_state(
            session.account_id,
            now_ms=now_ms,
            last_cooldown_tier="resting",
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        session.run_status = "resting"
        if session.safety is not None:
            session.safety.run_status = "resting"
            session.safety.cancel_user_takeover()
        self._sync_overlay_state(
            status="resting",
            account_name=session.account_name,
            show=True,
            next_wake_at_ms=wake_at,
            next_wake_kind=resting_wake_kind,
            now_ms=now_ms,
            session=session,
        )
        if before_push_snapshot is not None:
            await before_push_snapshot()
        if not was_resting:
            await self._push_session_snapshot(session, now_ms=now_ms)
            await self._sink.append_event(
                session.account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting",
                title="进入托管休息时间窗（零截屏 · 零抢焦）",
                desc="当前时刻位于托管时间窗外，已停止截帧流并静默等待下次窗首复工。",
                wait_reason="位于托管时间窗之外",
                meta={"stage": "resting", "nextWakeAt": wake_at},
            )

    async def step_duty_cycle(self, account_id: int) -> str:
        """执行单步周期值守状态机推进（供后台协程与离线确定性回归测试共用）。

        返回值：
        - "cycled"          — 完成一轮完整 7 阶段巡检并切入轮间冷却/托管休息
        - "cooling_wait"    — 仍在轮间冷却窗口内（零截屏、零抢焦）
        - "resting_wait"    — 仍在托管休息或窗首 1~5 分钟随机抖动等待内（零截屏、零抢焦）
        - "paused_wait"     — 处于手动暂停态（零截屏、零抢焦）
        - "circuit_breaker" — 触发安全熔断保护性停机并释放窗口锁
        - "stopped"         — 会话已停止或失效
        - "no_ports"        — 未注入 PlatformPorts
        """
        session = self._sessions.get(account_id)
        if session is None or session.stopped:
            return "stopped"
        self._ensure_display_sleep_guard()
        ports = self._platform_ports
        if ports is None:
            return "no_ports"
        if session.safety is None:
            session.safety = self._build_safety_runtime(
                ports=ports,
                account_id=account_id,
                epoch=session.epoch,
                account_name=session.account_name,
            )
            session.safety.run_status = session.run_status

        # 1. 全局急停最高优先级（即使在冷却或休息期立即响应）
        ev_poll = ports.activity_monitor.poll_interrupt()
        if ports.activity_monitor.is_emergency_stopped() or (
            ev_poll is not None and ev_poll.kind == "emergency_stop"
        ):
            await self._handle_emergency_stop_incident(session, account_id)
            return "circuit_breaker"

        # 2. 手动暂停：零截屏、零抢焦，不随冷却或空闲自动恢复
        if session.paused or session.safety.is_paused:
            if ports.window.is_streaming():
                ports.window.stop_stream()
            if session.run_status != "paused":
                session.paused = True
                session.run_status = "paused"
                session.safety.run_status = "paused"
                self._sync_overlay_state(
                    status="paused", account_name=session.account_name, show=True
                )
                await self._push_session_snapshot(session, now_ms=self._now_ms())
            return "paused_wait"

        # 3. 托管时间窗与窗首 1~5 分钟随机复工抖动门控（窗外与抖动期零截屏、零抢焦；若存在用户主动直启的单任务则临时放行单任务波次）
        now_ms = self._now_ms()
        hosting_time = self._extract_hosting_time(session.desired_config)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        pending_manual_tid = (
            session.scheduler.peek_manual_trigger()
            if session.scheduler is not None
            else None
        )
        if not in_window and pending_manual_tid is None:
            await self._enter_resting_if_needed(
                session, hosting_time=hosting_time, now_ms=now_ms
            )
            self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
            return "resting_wait"

        if await self._startup_buffer_pending(session):
            return "startup_wait"

        # 确保扁平 TaskScheduler、共享资源账本与上下文已完整绑定
        ctx, _ = self._refresh_context_for_snapshot(session, now_ms=now_ms)
        if session.scheduler is None:
            eff_task_reg = self._effective_task_registry()
            if session.demand_table is None:
                session.demand_table = ModuleDemandTable(
                    registry=eff_task_reg,
                    epoch=session.epoch,
                    day_key=format_shanghai_day(now_ms),
                )
            else:
                session.demand_table.ensure_epoch(session.epoch)
                session.demand_table.ensure_day_key(format_shanghai_day(now_ms))
            self._bind_demand_table_to_degradation(session)
            session.ledger = SharedResourceLedger()
            session.fact_store = build_default_fact_store(
                day_key=format_shanghai_day(now_ms),
                epoch=session.epoch,
                clock_fn=self._now_ms,
                registry=eff_task_reg,
            )
            if session.rewarded_ad_ledger is None:
                session.rewarded_ad_ledger = RewardedAdSessionLedger(epoch=session.epoch)
            else:
                session.rewarded_ad_ledger.ensure_epoch(session.epoch)
            session.scheduler = TaskScheduler(
                registry=eff_task_reg,
                ledger=session.ledger,
                demand_table=session.demand_table,
                fact_store=session.fact_store,
                clock_fn=self._now_ms,
                observe_hud_on_ledger_fresh=True,
                cycle_loop_policy=self._scheduler_config.cycle_loop_policy,
                rewarded_ad_ledger=session.rewarded_ad_ledger,
                group_wakeup_resolver=(
                    lambda gid, c, ts, _s=session: self._resolve_independent_group_wake_ms(
                        _s, gid, c, ts
                    )
                ),
            )
            ctx.fact_store = session.fact_store
            ctx.demand_table = session.demand_table
            ctx.rewarded_ad_ledger = session.rewarded_ad_ledger
            self._apply_execution_config_to_ctx(session, ctx)
            self._bind_factory_progress_ledger(session, ctx)
            await session.scheduler.hydrate(
                ctx,
                paused_targets=ctx.runtime_state.get("pausedTasks", ()),
            )
        assert session.scheduler is not None

        # 3.5 活跃调度队列一键直接启动（冷却/休息态单任务唤醒：仅执行该单任务及必要前置建账，绝不顺带唤醒其余未到期任务）
        pending_manual_tid = session.scheduler.peek_manual_trigger()
        if pending_manual_tid is not None and (
            session.run_status in ("cooling", "resting")
            or session.pending_manual_single_wave
        ):
            was_pending_single = session.pending_manual_single_wave
            session.pending_manual_single_wave = False
            if session.scheduler.prepare_for_manual_trigger_wave(
                task_id=pending_manual_tid,
                now_ms=now_ms,
                ctx=ctx,
            ):
                await ctx.hydrate_persisted_state()
                session.set_wake_window(
                    cooldown_tier="",
                    next_wake_min_at=None,
                    next_wake_max_at=None,
                    next_wake_at=None,
                )
                session.run_status = "running"
                session.safety.run_status = "running"
                self._sync_overlay_state(
                    status="running",
                    account_name=session.account_name,
                    show=True,
                    session=session,
                )
                return await self._run_flat_scheduler_duty_step(
                    session=session,
                    ports=ports,
                    account_id=account_id,
                    initial_drain_mode="manual_single",
                    original_t_regular=None,
                    wake_kind="manual_trigger",
                    manual_target_task_id=pending_manual_tid,
                )
            if was_pending_single:
                if session.safety is not None:
                    session.safety.cancel_user_takeover()
                if not in_window:
                    await self._enter_resting_if_needed(
                        session, hosting_time=hosting_time, now_ms=now_ms
                    )
                    self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                    return "resting_wait"
                await self._enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=False,
                )
                return "cooling_wait"
        elif session.pending_manual_single_wave:
            session.pending_manual_single_wave = False
            if session.safety is not None:
                session.safety.cancel_user_takeover()
            if not in_window:
                await self._enter_resting_if_needed(
                    session, hosting_time=hosting_time, now_ms=now_ms
                )
                self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                return "resting_wait"
            await self._enter_quiescent_cooling(
                session,
                now_ms=now_ms,
                increment_cycle=False,
            )
            return "cooling_wait"

        # 4. 托管休息窗首恢复门控：默认保留 1~5 分钟随机复工抖动，仅当此刻已有到期 P0 任务时豁免抖动（仍不早于窗首）
        if session.run_status == "resting":
            jitter_until = session.pending_window_open_jitter_until_ms
            if jitter_until is not None and now_ms < jitter_until:
                if not session.scheduler.has_due_or_ready_p0(now_ms=now_ms, ctx=ctx):
                    if ports.window.is_streaming():
                        ports.window.stop_stream()
                    self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                    return "resting_wait"
            session.pending_window_open_jitter_until_ms = None
            if session.pending_guard_recovery is None:
                session.pending_guard_recovery = "non_human"

        # 5. 轮间冷却休眠等待与唤醒纯内存预处理（冷却期零窗口探测、零截屏、零抢焦）
        initial_drain_mode: Literal["full", "p0_lightweight"] = "full"
        original_t_regular: int | None = None
        wake_kind = "cold_start" if session.completed_cycles == 0 else "guard_recovery"
        if session.run_status == "cooling":
            wake_at = session.next_wake_at
            if wake_at is not None and now_ms < wake_at:
                if ports.window.is_streaming():
                    ports.window.stop_stream()
                self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                return "cooling_wait"

            is_regular_wake = (
                session.regular_wake_at_ms is None
                or now_ms >= session.regular_wake_at_ms
            )
            session.scheduler.on_wake_tick(
                now_ms=now_ms,
                is_regular_wake=is_regular_wake,
                ctx=ctx,
            )
            await ctx.hydrate_persisted_state()
            await session.scheduler.refresh_eligibility(ctx)

            # 极端 0 ready 静默护栏：绝不拉起游戏窗口、绝不截屏、绝不走干净主界面门禁，静默重算下次唤醒继续休眠
            if not session.scheduler.has_ready_schedulable_tasks(now_ms=now_ms):
                await self._enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=False,
                )
                return "cooling_wait"

            initial_drain_mode = "full" if is_regular_wake else "p0_lightweight"
            wake_kind = "regular" if is_regular_wake else "p0_schedule"
            original_t_regular = None if is_regular_wake else session.regular_wake_at_ms
            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            session.run_status = "running"
            session.safety.run_status = "running"
            self._sync_overlay_state(
                status="running", account_name=session.account_name, show=True, session=session
            )
        else:
            # 冷启动或从 paused / resting 恢复：先纯内存校验是否存在可派发 ready 常态任务
            await ctx.hydrate_persisted_state()
            await session.scheduler.refresh_eligibility(ctx)
            has_work = (
                session.scheduler.would_have_ready_after_guard_recovery(
                    now_ms=now_ms,
                    clear_ephemeral_schedules=(session.pending_guard_recovery == "human"),
                )
                if session.pending_guard_recovery is not None
                else session.scheduler.has_ready_schedulable_tasks(now_ms=now_ms)
            )
            if not has_work:
                if session.pending_guard_recovery is not None:
                    await self._apply_guard_recovery_cleanup(
                        session,
                        now_ms=now_ms,
                        human_interrupted=(session.pending_guard_recovery == "human"),
                    )
                    session.pending_guard_recovery = None
                session.safety.cancel_user_takeover()
                await self._enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=True,
                )
                return "cycled"

            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            if session.run_status != "running":
                session.run_status = "running"
                session.safety.run_status = "running"
                self._sync_overlay_state(
                    status="running", account_name=session.account_name, show=True, session=session
                )

        # 6. 通过扁平 TaskScheduler 排空至队列静止（双边界推盘 + 静止前空闲补满复检 + 5~10m 统一冷却）
        return await self._run_flat_scheduler_duty_step(
            session=session,
            ports=ports,
            account_id=account_id,
            initial_drain_mode=initial_drain_mode,
            original_t_regular=original_t_regular,
            wake_kind=wake_kind,
        )

    async def _apply_guard_recovery_cleanup(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        human_interrupted: bool,
    ) -> None:
        """外层角色护栏重过干净主界面门禁后的统一清场重算（保留 manual_paused / 未跨日 degraded / 未跨日 daily / 持久化定时）。"""
        assert session.scheduler is not None
        ctx, _ = self._refresh_context_for_snapshot(session, now_ms=now_ms)
        if human_interrupted:
            if (
                ctx.factory_progress_store is None
                and session.factory_progress_store is not None
            ):
                ctx.factory_progress_store = session.factory_progress_store
            invalidate_factory_progress_on_human_yield(ctx, reason="human_yield")
            invalidate_farm_progress_on_human_yield(ctx, reason="human_yield")
            if session.demand_table is not None:
                session.demand_table.clear_all()
        session.scheduler.on_guard_recovered(
            now_ms=now_ms,
            clear_ephemeral_schedules=human_interrupted,
            ctx=ctx,
        )
        await ctx.hydrate_persisted_state()
        await session.scheduler.refresh_eligibility(ctx)

    async def _enter_quiescent_cooling(
        self,
        session: _RealAccountSession,
        *,
        now_ms: int,
        increment_cycle: bool,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        ports = self._platform_ports
        if ports is not None and ports.window.is_streaming():
            ports.window.stop_stream()
        self._ensure_display_sleep_guard()

        tier, wake_min, wake_max, t_reg, wake_at, wake_kind = (
            self._compute_quiescent_cooldown_window(session, now_ms=now_ms)
        )
        session.anchor_stage_completed_at_ms = None
        session.farm_stage_completed_at_ms = None
        session.pending_window_open_jitter_until_ms = None
        if increment_cycle:
            session.completed_cycles += 1
        session.last_checkpoint = "quiescent_cooldown"
        session.set_wake_window(
            cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
            next_wake_kind=wake_kind,
            regular_wake_at_ms=t_reg,
        )
        await self._sink.update_runtime_state(
            session.account_id,
            now_ms=now_ms,
            last_cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        session.pending_manual_single_wave = False
        session.run_status = "cooling"
        if session.safety is not None:
            session.safety.run_status = "cooling"
        self._sync_overlay_state(
            status="cooling",
            account_name=session.account_name,
            show=True,
            next_wake_at_ms=wake_at,
            next_wake_kind=wake_kind,
            now_ms=now_ms,
            session=session,
        )
        if before_push_snapshot is not None:
            await before_push_snapshot()
        await self._push_session_snapshot(session, now_ms=now_ms)
        if increment_cycle:
            self._signal_event_threadsafe(session.cycle_event)

    async def _handle_emergency_stop_incident(
        self, session: _RealAccountSession, account_id: int
    ) -> None:
        assert session.safety is not None
        breaker = await session.safety.trigger_circuit_breaker(
            fault_code=FaultCode.EMERGENCY_STOP,
            reason="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
            stage="scheduler",
            title="已触发全局急停，保护性停机",
        )
        await self._sink.upsert_wave_log(
            account_id,
            **build_incident_wave_kwargs(
                epoch=session.epoch,
                ts_ms=self._now_ms(),
                module="登录与连接",
                title="已触发全局急停，保护性停机",
                detail="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
                fault_code=FaultCode.EMERGENCY_STOP.value,
                snapshot_path=breaker.snapshot_path,
            ),
        )
        await self._cleanup_after_circuit_breaker(account_id)

    async def _persist_wave_tracker(
        self,
        session: _RealAccountSession,
        tracker: WaveLogTracker,
        *,
        now_ms: int,
        allow_finalized: bool = False,
    ) -> None:
        # 并发保护：stop() 已封账后，在途后台线程不得以旧 running 状态覆写已终态波次
        if not allow_finalized and (session.stopped or tracker.is_finalized):
            return
        await self._sink.upsert_wave_log(
            session.account_id,
            **tracker.to_store_kwargs(now_ms=now_ms),
        )

    async def _finalize_and_persist_wave(
        self,
        session: _RealAccountSession,
        tracker: WaveLogTracker,
        *,
        ended_at_ms: int,
        outcome_status: str,
        outcome: Any = None,
        next_state: str = "",
        next_wake_at: int | None = None,
        next_wake_kind: str | None = None,
    ) -> None:
        changed = tracker.finalize(
            ended_at_ms=ended_at_ms,
            outcome_status=outcome_status,
            rounds_started=(outcome.rounds_started if outcome is not None else None),
            hud_gate_runs=(outcome.hud_gate_runs if outcome is not None else None),
            yield_count=(outcome.yield_count if outcome is not None else None),
            pause_count=(outcome.pause_count if outcome is not None else None),
            reconnect_count=(outcome.reconnect_count if outcome is not None else None),
            breaker=(outcome.breaker if outcome is not None else None),
            next_state=next_state,
            next_wake_at=next_wake_at,
            next_wake_kind=next_wake_kind,
        )
        if changed:
            await self._persist_wave_tracker(
                session, tracker, now_ms=ended_at_ms, allow_finalized=True
            )
        if session.active_wave_tracker is tracker:
            session.active_wave_tracker = None

    @staticmethod
    def _should_allow_periodic_reload_for_wave(
        *,
        initial_drain_mode: Literal["full", "p0_lightweight", "manual_single"],
        wake_kind: str,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> bool:
        """仅在常规全量巡检波次且非联盟城战独占期时放行预防性定期重载。"""
        if initial_drain_mode != "full":
            return False
        if wake_kind == "p0_schedule":
            return False
        if is_city_war_exclusive_active(desired_config, now_ms):
            return False
        return True

    async def _run_flat_scheduler_duty_step(
        self,
        *,
        session: _RealAccountSession,
        ports: PlatformPorts,
        account_id: int,
        initial_drain_mode: Literal["full", "p0_lightweight", "manual_single"] = "full",
        original_t_regular: int | None = None,
        wake_kind: str = "regular",
        manual_target_task_id: str | None = None,
    ) -> str:
        """通过扁平 `TaskScheduler` 在 `SafetyRuntime` 安全护栏内排空任务至队列静止（支持单任务手动直启波次）。"""
        assert session.safety is not None
        assert session.scheduler is not None
        scheduler = session.scheduler
        is_manual_single_wave = initial_drain_mode == "manual_single"

        wave_start_ms = self._now_ms()
        session.wave_seq += 1
        daily_wave_no = await self._sink.next_daily_wave_no(
            account_id, started_at_ms=wave_start_ms
        )
        tracker = WaveLogTracker(
            account_id=account_id,
            epoch=session.epoch,
            wave_no=daily_wave_no,
            wake_kind=wake_kind,
            started_at_ms=wave_start_ms,
            wave_id=f"{session.epoch}:w{session.wave_seq}",
        )
        session.active_wave_tracker = tracker
        session.safety.set_wave_observer(tracker)
        await self._persist_wave_tracker(session, tracker, now_ms=wave_start_ms)

        state_box: dict[str, Any] = {
            "drain_mode": initial_drain_mode,
            "t_regular": original_t_regular,
            "executed_lightweight": set(),
            "idle_fill_rechecked": set(),
            "manual_target_task_id": manual_target_task_id,
            "manual_target_executed": False,
        }

        async def _on_clean_hud_ready(
            _rounds_started: int,
            guard_recovered: bool,
            human_interrupted: bool,
        ) -> None:
            ext_guard = session.pending_guard_recovery
            session.pending_guard_recovery = None
            if guard_recovered or ext_guard is not None:
                is_human = bool(human_interrupted or ext_guard == "human")
                if state_box["drain_mode"] == "manual_single":
                    cur_tid = state_box.get("manual_target_task_id") or scheduler.peek_manual_trigger()
                    if cur_tid:
                        scheduler.prepare_for_manual_trigger_wave(
                            task_id=cur_tid,
                            now_ms=self._now_ms(),
                            ctx=session.modular_ctx,
                        )
                else:
                    await self._apply_guard_recovery_cleanup(
                        session,
                        now_ms=self._now_ms(),
                        human_interrupted=is_human,
                    )
                    state_box["drain_mode"] = "full"
                    state_box["t_regular"] = None
                    state_box["executed_lightweight"].clear()
                state_box["idle_fill_rechecked"].clear()
            else:
                state_box["idle_fill_rechecked"].clear()

        async def _on_task_running(tdesc: TaskDescriptor, _ctx: CycleContext) -> None:
            tracker.set_running_task(tdesc.display_name)
            await self._push_task_running_metadata(
                session,
                tdesc,
                now_ms=self._now_ms(),
            )

        async def _drain_wave_on_clean_hud(_round_idx: int) -> CycleContext:
            ctx, _ = self._refresh_context_for_snapshot(session, now_ms=self._now_ms())
            scheduler.begin_wave()
            session.anchor_stage_completed_at_ms = None
            session.farm_stage_completed_at_ms = None
            policy = self._scheduler_config.cycle_loop_policy
            anchor_task_ids = (
                frozenset(policy.stage_task_ids(policy.wakeup_anchor_stage_index))
                if (policy is not None and policy.wakeup_anchor_stage_index is not None)
                else frozenset()
            )
            max_steps = 256
            for _ in range(max_steps):
                cur_ms = self._now_ms()
                if state_box["drain_mode"] == "manual_single":
                    active_manual_tid = (
                        state_box.get("manual_target_task_id")
                        if not state_box.get("manual_target_executed")
                        else None
                    )
                    if active_manual_tid is None:
                        next_manual_tid = scheduler.peek_manual_trigger()
                        if next_manual_tid is None:
                            break
                        scheduler.prepare_for_manual_trigger_wave(
                            task_id=next_manual_tid,
                            now_ms=cur_ms,
                            ctx=ctx,
                        )
                        state_box["manual_target_task_id"] = next_manual_tid
                        state_box["manual_target_executed"] = False
                        active_manual_tid = next_manual_tid

                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                        only_task_id=active_manual_tid,
                        manual_trigger=True,
                    )
                    if rec is None:
                        state_box["manual_target_executed"] = True
                        continue
                    step_end_ms = self._now_ms()
                    if anchor_task_ids and rec.task_id in anchor_task_ids:
                        session.anchor_stage_completed_at_ms = step_end_ms
                    if rec.task_id == _FARM_REPLANT_TASK_ID:
                        session.farm_stage_completed_at_ms = step_end_ms
                    if rec.task_id == active_manual_tid:
                        state_box["manual_target_executed"] = True
                    session.last_checkpoint = f"task:{rec.task_id}"
                    tracker.record_task_step(
                        rec,
                        registry=self._effective_task_registry(),
                        now_ms=step_end_ms,
                    )
                    await self._persist_wave_tracker(session, tracker, now_ms=step_end_ms)
                    await self._push_task_exit_incremental_snapshot(
                        session,
                        rec,
                        now_ms=step_end_ms,
                    )
                    continue

                if (
                    state_box["drain_mode"] == "p0_lightweight"
                    and state_box["t_regular"] is not None
                    and cur_ms >= int(state_box["t_regular"])
                ):
                    state_box["drain_mode"] = "full"
                    state_box["t_regular"] = None
                    scheduler.upgrade_lightweight_wake_to_regular(
                        now_ms=cur_ms,
                        executed_task_ids=state_box["executed_lightweight"],
                        ctx=ctx,
                    )
                    await ctx.hydrate_persisted_state()
                    await scheduler.refresh_eligibility(ctx)

                queued_manual_tid = scheduler.peek_manual_trigger()
                if queued_manual_tid is not None:
                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                        only_task_id=queued_manual_tid,
                        manual_trigger=True,
                    )
                else:
                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                    )
                if rec is not None:
                    step_end_ms = self._now_ms()
                    if anchor_task_ids and rec.task_id in anchor_task_ids:
                        session.anchor_stage_completed_at_ms = step_end_ms
                    if rec.task_id == _FARM_REPLANT_TASK_ID:
                        session.farm_stage_completed_at_ms = step_end_ms
                    if state_box["drain_mode"] == "p0_lightweight":
                        state_box["executed_lightweight"].add(rec.task_id)
                        for peer_tid in rec.outcome.peer_outcomes:
                            state_box["executed_lightweight"].add(str(peer_tid).strip())
                    session.last_checkpoint = f"task:{rec.task_id}"
                    tracker.record_task_step(
                        rec,
                        registry=self._effective_task_registry(),
                        now_ms=step_end_ms,
                    )
                    await self._persist_wave_tracker(session, tracker, now_ms=step_end_ms)
                    await self._push_task_exit_incremental_snapshot(
                        session,
                        rec,
                        now_ms=step_end_ms,
                    )
                    continue

                if (
                    state_box["drain_mode"] == "p0_lightweight"
                    and state_box["t_regular"] is not None
                    and self._now_ms() >= int(state_box["t_regular"])
                ):
                    continue

                if state_box["drain_mode"] == "full":
                    reactivated = await scheduler.recheck_idle_fill_before_quiescence(
                        ctx,
                        rechecked_task_ids=state_box["idle_fill_rechecked"],
                        now_ms=self._now_ms(),
                    )
                    if reactivated:
                        continue

                break
            return ctx

        async def _execute_guarded() -> Any:
            assert session.safety is not None
            return await session.safety.run_guarded_cycle(
                _drain_wave_on_clean_hud,
                desired_config=session.desired_config,
                max_restarts=self._scheduler_config.max_restarts_per_cycle,
                on_clean_hud_ready=_on_clean_hud_ready,
                allow_periodic_reload=lambda: self._should_allow_periodic_reload_for_wave(
                    initial_drain_mode=initial_drain_mode,
                    wake_kind=wake_kind,
                    desired_config=session.desired_config,
                    now_ms=self._now_ms(),
                ),
            )

        if is_manual_single_wave:
            session.manual_single_bypass_hosting_window = True
        try:
            if getattr(ports.clock, "is_virtual", False):
                outcome = await _execute_guarded()
            else:
                outcome = await asyncio.to_thread(lambda: asyncio.run(_execute_guarded()))
        except ForbiddenClickError as exc:
            breaker = None
            if session.safety is not None:
                breaker = await session.safety.trigger_circuit_breaker(
                    fault_code=FaultCode.FORBIDDEN_CLICK_BLOCKED,
                    reason=(
                        f"点击命中防误触硬黑名单禁区（{exc.zone_name}，stage={exc.stage}，"
                        f"({exc.x:.0f},{exc.y:.0f})），已触发安全熔断停止托管"
                    ),
                    stage="round_execution",
                    module="登录与连接",
                    title="防误触禁区拦截熔断",
                )
            outcome = GuardedCycleOutcome(
                status="circuit_breaker",
                rounds_started=1,
                hud_gate_runs=0,
                yield_count=0,
                pause_count=0,
                reconnect_count=0,
                breaker=breaker,
            )
        finally:
            if is_manual_single_wave:
                session.manual_single_bypass_hosting_window = False
            if session.safety is not None:
                session.safety.set_wave_observer(None)
        session.hud_gate_runs_total += outcome.hud_gate_runs

        if outcome.status == "circuit_breaker":
            await self._finalize_and_persist_wave(
                session,
                tracker,
                ended_at_ms=self._now_ms(),
                outcome_status="circuit_breaker",
                outcome=outcome,
                next_state="error",
            )
            await self._cleanup_after_circuit_breaker(account_id)
            return "circuit_breaker"

        if (
            outcome.status == "stopped"
            or account_id not in self._sessions
            or self._sessions[account_id].epoch != session.epoch
        ):
            end_ms = self._now_ms()
            next_st = "stopped"
            if account_id in self._sessions and self._sessions[account_id].epoch == session.epoch:
                ht = self._extract_hosting_time(session.desired_config)
                if not is_within_hosting_window(ht, end_ms):
                    next_st = "resting"

                    async def _finalize_stopped_resting_wave() -> None:
                        await self._finalize_and_persist_wave(
                            session,
                            tracker,
                            ended_at_ms=end_ms,
                            outcome_status="stopped",
                            outcome=outcome,
                            next_state="resting",
                            next_wake_at=session.next_wake_at,
                            next_wake_kind=session.next_wake_kind,
                        )

                    await self._enter_resting_if_needed(
                        session,
                        hosting_time=ht,
                        now_ms=end_ms,
                        before_push_snapshot=_finalize_stopped_resting_wave,
                    )
            if not tracker.is_finalized:
                await self._finalize_and_persist_wave(
                    session,
                    tracker,
                    ended_at_ms=end_ms,
                    outcome_status="stopped",
                    outcome=outcome,
                    next_state=next_st,
                    next_wake_at=session.next_wake_at if next_st == "resting" else None,
                    next_wake_kind=session.next_wake_kind if next_st == "resting" else None,
                )
            return "resting_wait" if next_st == "resting" else "stopped"

        if ports.window.is_streaming():
            ports.window.stop_stream()

        end_ms = self._now_ms()
        ht_after = self._extract_hosting_time(session.desired_config)
        if not is_within_hosting_window(ht_after, end_ms):
            session.completed_cycles += 1

            async def _finalize_resting_wave() -> None:
                await self._finalize_and_persist_wave(
                    session,
                    tracker,
                    ended_at_ms=end_ms,
                    outcome_status=outcome.status,
                    outcome=outcome,
                    next_state="resting",
                    next_wake_at=session.next_wake_at,
                    next_wake_kind=session.next_wake_kind,
                )

            await self._enter_resting_if_needed(
                session,
                hosting_time=ht_after,
                now_ms=end_ms,
                before_push_snapshot=_finalize_resting_wave,
            )
            if not tracker.is_finalized:
                await _finalize_resting_wave()
            self._signal_event_threadsafe(session.cycle_event)
            return "cycled"

        async def _finalize_cooling_wave() -> None:
            await self._finalize_and_persist_wave(
                session,
                tracker,
                ended_at_ms=end_ms,
                outcome_status=outcome.status,
                outcome=outcome,
                next_state="cooling",
                next_wake_at=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
            )

        await self._enter_quiescent_cooling(
            session,
            now_ms=end_ms,
            increment_cycle=True,
            before_push_snapshot=_finalize_cooling_wave,
        )
        return "cycled"

    async def _duty_loop(self, account_id: int, epoch: str) -> None:
        """后台周期值守协程：在活跃窗持续巡检，冷却/休息/暂停期通过 asyncio.Event 零阻塞挂起。"""
        poll_s = max(0.005, float(self._scheduler_config.idle_poll_s))
        try:
            while True:
                session = self._sessions.get(account_id)
                if session is None or session.epoch != epoch:
                    return
                step_result = await self.step_duty_cycle(account_id)
                if step_result in ("circuit_breaker", "stopped", "no_ports"):
                    return
                if step_result in ("cooling_wait", "resting_wait", "paused_wait", "startup_wait"):
                    session = self._sessions.get(account_id)
                    if session is None or session.epoch != epoch:
                        return
                    session.wake_event.clear()
                    try:
                        await asyncio.wait_for(session.wake_event.wait(), timeout=poll_s)
                    except asyncio.TimeoutError:
                        pass
                else:
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except ForbiddenClickError as exc:
            session = self._sessions.get(account_id)
            if session is not None and session.epoch == epoch:
                if session.safety is not None:
                    await session.safety.trigger_circuit_breaker(
                        fault_code=FaultCode.FORBIDDEN_CLICK_BLOCKED,
                        reason=(
                            f"点击命中防误触硬黑名单禁区（{exc.zone_name}，stage={exc.stage}，"
                            f"({exc.x:.0f},{exc.y:.0f})），已触发安全熔断停止托管"
                        ),
                        stage="round_execution",
                        module="登录与连接",
                        title="防误触禁区拦截熔断",
                    )
                await self._cleanup_after_circuit_breaker(account_id)


WeChatVisionEngine = RealExecutionEngine

__all__ = [
    "RealExecutionEngine",
    "RealSchedulerConfig",
    "WeChatVisionEngine",
    "default_platform_ports_factory",
]
