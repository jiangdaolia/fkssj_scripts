"""后端真实执行引擎适配器（RealExecutionEngine / WeChatVisionEngine）。

职责边界（ADR-0005 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0011 / ADR-0012 / ADR-0039）：
1. 对外保留稳定 `RealExecutionEngine` 会话生命周期与外部控制面门面
   （`start`/`stop`/`shutdown`/`pause`/`resume`/`on_config_updated`/`set_task_paused`/
   `clear_task_degradation`/`trigger_task_now`/`step_duty_cycle`/`wait_for_cycles`/
   `wait_for_status` 及只读状态查询器）。
2. 内部按正交职责委托 `backend/engine/runtime/` 三个高内聚协作者深模块：
   - `PlatformOverlayBridge`：平台端口延迟装配、窗口互斥锁、防熄屏守护与悬浮条状态/暂停回调桥接；
   - `SnapshotWaveStreamer`：运行快照双边界推流、调度投影构建、聚合事件归一化与波次日志持久化；
   - `DutyCycleDriver`：值守巡检主循环、零硬编码注册表模块唤醒 `min(...)` 汇聚、托管休息与扁平波次排空。
"""

from __future__ import annotations

import asyncio
import copy
import math
import random
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Literal, Mapping

from backend.engine.capabilities import CapabilityStatus
from backend.engine.core import (
    CardAssembler,
    CycleContext,
    FileWindowLockProbe,
    GameplayModule,
    ModuleDemandTable,
    ModuleRegistry,
    TaskControlConflictError,
    TaskDescriptor,
    TaskScheduler,
    TaskStepRecord,
    WindowLockHandle,
    WindowLockProbe,
    apply_paused_target_mutation,
    build_default_module_registry,
    default_window_lock_path,
    detect_changed_task_targets,
    resolve_clear_degradation_target,
    resolve_effective_task_registry,
    resolve_trigger_task_target,
)
from backend.engine.core.contracts import WakeupCandidate, WakeupQueryView
from backend.engine.display_sleep_guard import DisplaySleepGuard
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    invalidate_factory_progress_on_human_yield,
    invalidate_factory_progress_on_restart,
)
from backend.engine.factory_progress_ledger import FactoryProgressStore
from backend.engine.mock_engine import is_within_hosting_window
from backend.engine.modules.island.basic import REAL_STATUS_LABELS
from backend.engine.modules.island.farm import invalidate_farm_progress_on_human_yield
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.runtime import (
    DEFAULT_MANUAL_TRIGGER_DELAY_S,
    DEFAULT_RESUME_DELAY_S,
    DEFAULT_STARTUP_DELAY_S,
    DutyCycleDriver,
    PlatformOverlayBridge,
    RealAccountSession,
    RealSchedulerConfig,
    SnapshotWaveStreamer,
    default_platform_ports_factory,
    drive_duty_loop,
    extract_hosting_time,
    set_session_startup_buffer,
)
from backend.engine.safety_runtime import (
    STARTUP_GRACE_OVERLAY_LABEL,
    SafetyRuntime,
    format_shanghai_hhmmss,
)
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_NATIVE_STOCK_CAP,
    SchedulingProjection,
    project_scheduling_config,
)
from backend.engine.wave_log_tracker import WaveLogTracker, build_incident_wave_kwargs
from backend.store.database import EngineWindowConflictError
from backend.vision.artifacts import (
    RollingJsonlTrajectoryLogger,
    SanitizedSnapshotStore,
    TrajectoryContextClickAuditSink,
)
from backend.vision.ports import PlatformPorts

# 兼容旧私有会话类型别名
_RealAccountSession = RealAccountSession


class RealExecutionEngine:
    """本机真实视觉执行引擎外部门面（装配平台桥接、快照推流与值守循环三大协作者）。"""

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
        self._factory_progress_state_dir = (
            Path(factory_progress_state_dir).expanduser()
            if factory_progress_state_dir is not None
            else None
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
        self._sessions: dict[int, RealAccountSession] = {}
        self._window_lock = asyncio.Lock()
        self._epoch_seq: int = 0
        self._redeem_refresh_count: int = 0

        resolved_lock_probe: WindowLockProbe = (
            window_lock_probe
            if window_lock_probe is not None
            else FileWindowLockProbe(
                lock_path=default_window_lock_path(self._sink.store.db_path),
                check_sqlite=False,
            )
        )

        # 1. 平台资源与桌面悬浮条桥接协作者
        self._platform_bridge = PlatformOverlayBridge(
            engine_type=self._engine_type,
            clock=clock,
            platform_ports=platform_ports,
            platform_ports_factory=platform_ports_factory,
            get_scheduler_config=lambda: self._scheduler_config,
            window_lock_probe=resolved_lock_probe,
            display_sleep_guard=display_sleep_guard,
            get_session=lambda aid: self._sessions.get(aid),
            has_active_sessions=lambda: bool(self._sessions),
            prepare_resume_transition=self._prepare_resume_transition,
            on_overlay_paused=self._on_overlay_paused_sync,
            persist_resume_effects=self._persist_resume_effects,
        )

        # 2. 运行快照与波次日志推流协作者
        self._snapshot_streamer = SnapshotWaveStreamer(
            sink=self._sink,
            engine_type=self._engine_type,
            module_registry=self._module_registry,
            card_assembler=self._card_assembler,
            now_ms=self._now_ms,
            get_platform_ports=lambda: self._platform_bridge.platform_ports,
            is_session_active=lambda aid: aid in self._sessions,
            sync_overlay_for_scheduler=self.sync_overlay_for_scheduler,
            signal_status_event=self._platform_bridge.signal_event_threadsafe,
            apply_execution_config_to_ctx=self._apply_execution_config_to_ctx,
            refresh_context_override=lambda sess, *, now_ms: self._refresh_context_for_snapshot(
                sess, now_ms=now_ms
            ),
        )

        # 3. 值守巡检循环驱动协作者
        self._duty_driver = DutyCycleDriver(
            sink=self._sink,
            module_registry=self._module_registry,
            platform_bridge=self._platform_bridge,
            snapshot_streamer=self._snapshot_streamer,
            get_scheduler_config=lambda: self._scheduler_config,
            rng=self._rng,
            get_session=lambda aid: self._sessions.get(aid),
            get_sessions_map=lambda: self._sessions,
            build_safety_runtime=self._build_safety_runtime,
            startup_buffer_pending=self._startup_buffer_pending,
            apply_execution_config_to_ctx=self._apply_execution_config_to_ctx,
            bind_demand_table_to_degradation=self._bind_demand_table_to_degradation,
            bind_factory_progress_ledger=self._bind_factory_progress_ledger,
            cleanup_after_circuit_breaker=lambda aid: self._cleanup_after_circuit_breaker(aid),
            refresh_context_for_snapshot=lambda sess, *, now_ms: self._refresh_context_for_snapshot(
                sess, now_ms=now_ms
            ),
            push_session_snapshot=lambda sess, *, now_ms: self._push_session_snapshot(
                sess, now_ms=now_ms
            ),
        )

        self._refresh_capabilities()

    # ------------------------------------------------------------------
    # Collaborator State Properties (Single Source of Truth)
    # ------------------------------------------------------------------

    @property
    def _platform_ports(self) -> PlatformPorts | None:
        return self._platform_bridge.platform_ports

    @_platform_ports.setter
    def _platform_ports(self, value: PlatformPorts | None) -> None:
        self._platform_bridge.platform_ports = value

    @property
    def _platform_ports_factory(self) -> Callable[[], PlatformPorts]:
        return self._platform_bridge.platform_ports_factory

    @_platform_ports_factory.setter
    def _platform_ports_factory(self, factory: Callable[[], PlatformPorts]) -> None:
        self._platform_bridge.platform_ports_factory = factory

    @property
    def _event_loop(self) -> asyncio.AbstractEventLoop | None:
        return self._platform_bridge.event_loop

    @_event_loop.setter
    def _event_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._platform_bridge.set_event_loop(loop)

    @property
    def _active_window_lock_handle(self) -> WindowLockHandle | None:
        return self._platform_bridge.active_window_lock_handle

    @property
    def _display_sleep_guard(self) -> DisplaySleepGuard | None:
        return self._platform_bridge.display_sleep_guard

    def _now_ms(self) -> int:
        return self._platform_bridge.now_ms()

    def _clock(self) -> int:
        return self._now_ms()

    # ------------------------------------------------------------------
    # Capabilities, Registry & Read-Only Queries
    # ------------------------------------------------------------------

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

    @property
    def redeem_refresh_count(self) -> int:
        return self._redeem_refresh_count

    @property
    def platform_ports(self) -> PlatformPorts | None:
        """返回已注入或已延迟装配的平台端口容器（未触发装配时返回 None，零 PyObjC 导入）。"""
        return self._platform_bridge.platform_ports

    def resolve_platform_ports(self) -> PlatformPorts:
        """延迟装配并缓存六端口 PlatformPorts；显式注入时直接返回注入实例。"""
        return self._platform_bridge.resolve_platform_ports()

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
                await asyncio.wait_for(
                    session.cycle_event.wait(), timeout=min(0.1, remaining)
                )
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
                await asyncio.wait_for(
                    session.status_event.wait(), timeout=min(0.05, remaining)
                )
            except asyncio.TimeoutError:
                continue
        session = self._sessions.get(account_id)
        return session.run_status if session is not None else None

    def sync_overlay_for_scheduler(
        self,
        account_id: int,
        *,
        running_task_name: str | None = None,
        now_ms: int | None = None,
    ) -> None:
        """按当前调度态低频刷新悬浮状态条（仅在子状态、运行任务或休眠倒计时分钟变化时重绘）。"""
        self._platform_bridge.sync_overlay_for_scheduler(
            self._sessions.get(account_id),
            running_task_name=running_task_name,
            now_ms=now_ms,
        )

    # ------------------------------------------------------------------
    # Thin Compatibility Delegation Wrappers to Collaborators
    # ------------------------------------------------------------------

    def _sync_overlay_state(self, **kwargs: Any) -> None:
        self._platform_bridge.sync_overlay_state(**kwargs)

    def _apply_overlay_pause_toggle_on_loop(
        self, account_id: int, epoch: str, paused: bool
    ) -> None:
        self._platform_bridge.apply_overlay_pause_toggle_on_loop(account_id, epoch, paused)

    def _build_session_scheduler_snapshot(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        queue_state_override: str | None = None,
    ) -> dict[str, Any]:
        return self._snapshot_streamer.build_session_scheduler_snapshot(
            session,
            now_ms=now_ms,
            queue_state_override=queue_state_override,
        )

    def _refresh_context_for_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        return self._snapshot_streamer.refresh_context_for_snapshot(session, now_ms=now_ms)

    async def _push_session_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> None:
        await self._snapshot_streamer.push_session_snapshot(session, now_ms=now_ms)

    async def _push_task_running_metadata(
        self, session: RealAccountSession, tdesc: TaskDescriptor, *, now_ms: int
    ) -> None:
        await self._snapshot_streamer.push_task_running_metadata(
            session, tdesc, now_ms=now_ms
        )

    async def _push_task_exit_incremental_snapshot(
        self, session: RealAccountSession, record: TaskStepRecord, *, now_ms: int
    ) -> None:
        await self._snapshot_streamer.push_task_exit_incremental_snapshot(
            session, record, now_ms=now_ms
        )

    async def _emit_aggregated_event(
        self, session: RealAccountSession, event: Mapping[str, Any] | None
    ) -> None:
        await self._snapshot_streamer.emit_aggregated_event(session, event)

    async def _persist_wave_tracker(
        self,
        session: RealAccountSession,
        tracker: WaveLogTracker,
        *,
        now_ms: int,
        allow_finalized: bool = False,
    ) -> None:
        await self._snapshot_streamer.persist_wave_tracker(
            session, tracker, now_ms=now_ms, allow_finalized=allow_finalized
        )

    async def _finalize_and_persist_wave(
        self,
        session: RealAccountSession,
        tracker: WaveLogTracker,
        *,
        ended_at_ms: int,
        outcome_status: str,
        outcome: Any = None,
        next_state: str = "",
        next_wake_at: int | None = None,
        next_wake_kind: str | None = None,
    ) -> None:
        await self._snapshot_streamer.finalize_and_persist_wave(
            session,
            tracker,
            ended_at_ms=ended_at_ms,
            outcome_status=outcome_status,
            outcome=outcome,
            next_state=next_state,
            next_wake_at=next_wake_at,
            next_wake_kind=next_wake_kind,
        )

    def _compute_resting_wake_window(
        self,
        hosting_time: str,
        now_ms: int,
        *,
        session: RealAccountSession | None = None,
    ) -> tuple[int | None, int | None, int | None]:
        return self._duty_driver.compute_resting_wake_window(
            hosting_time, now_ms, session=session
        )

    def _build_wakeup_query_view(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
        ctx_override: CycleContext | None = None,
    ) -> WakeupQueryView:
        return self._duty_driver.build_wakeup_query_view(
            session,
            now_ms=now_ms,
            independent_module_loops=independent_module_loops,
            ctx_override=ctx_override,
        )

    def _collect_registered_module_wakeups(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
    ) -> list[WakeupCandidate]:
        return self._duty_driver.collect_registered_module_wakeups(
            session,
            now_ms=now_ms,
            independent_module_loops=independent_module_loops,
        )

    def _resolve_independent_group_wake_ms(
        self,
        session: RealAccountSession,
        group_id: str,
        ctx: CycleContext,
        now_ms: int,
    ) -> tuple[int, str]:
        return self._duty_driver.resolve_independent_group_wake_ms(
            session, group_id, ctx, now_ms
        )

    def _compute_quiescent_cooldown_window(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[str, int, int, int, int, str]:
        return self._duty_driver.compute_quiescent_cooldown_window(
            session, now_ms=now_ms
        )

    async def _enter_resting_if_needed(
        self,
        session: RealAccountSession,
        *,
        hosting_time: str,
        now_ms: int,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        await self._duty_driver.enter_resting_if_needed(
            session,
            hosting_time=hosting_time,
            now_ms=now_ms,
            before_push_snapshot=before_push_snapshot,
        )

    async def _apply_guard_recovery_cleanup(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        human_interrupted: bool,
    ) -> None:
        await self._duty_driver.apply_guard_recovery_cleanup(
            session,
            now_ms=now_ms,
            human_interrupted=human_interrupted,
        )

    async def _enter_quiescent_cooling(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        increment_cycle: bool,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        await self._duty_driver.enter_quiescent_cooling(
            session,
            now_ms=now_ms,
            increment_cycle=increment_cycle,
            before_push_snapshot=before_push_snapshot,
        )

    @staticmethod
    def _should_allow_periodic_reload_for_wave(
        *,
        initial_drain_mode: Literal["full", "p0_lightweight", "manual_single"],
        wake_kind: str,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> bool:
        return DutyCycleDriver.should_allow_periodic_reload_for_wave(
            initial_drain_mode=initial_drain_mode,
            wake_kind=wake_kind,
            desired_config=desired_config,
            now_ms=now_ms,
        )

    async def step_duty_cycle(self, account_id: int) -> str:
        """执行单步周期值守状态机推进（供后台协程与离线确定性回归测试共用）。"""
        return await self._duty_driver.step_duty_cycle(account_id)

    async def _duty_loop(self, account_id: int, epoch: str) -> None:
        driver = getattr(self, "_duty_driver", None)
        if driver is not None:
            await driver.run_duty_loop(
                account_id,
                epoch,
                step_duty_cycle_override=self.step_duty_cycle,
            )
            return
        await drive_duty_loop(
            account_id,
            epoch,
            get_session=lambda aid: self._sessions.get(aid),
            get_idle_poll_s=lambda: self._scheduler_config.idle_poll_s,
            step_duty_cycle=self.step_duty_cycle,
            cleanup_after_circuit_breaker=self._cleanup_after_circuit_breaker,
        )

    # ------------------------------------------------------------------
    # Internal Session & Safety Assembly Helpers
    # ------------------------------------------------------------------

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

    def _bind_demand_table_to_degradation(self, session: RealAccountSession) -> None:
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
        self, session: RealAccountSession, ctx: CycleContext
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
        ctx.ports = self._platform_bridge.platform_ports
        ctx.safety = session.safety
        if session.factory_progress_store is not None and ctx.factory_progress_store is None:
            ctx.factory_progress_store = session.factory_progress_store
        if session.ledger is not None:
            ctx.ledger = session.ledger
        if session.demand_table is not None:
            ctx.demand_table = session.demand_table
            self._bind_demand_table_to_degradation(session)

    def _build_factory_progress_store(self) -> FactoryProgressStore | None:
        """按持久化隔离边界创建工厂进度账本磁盘存储。"""
        if self._factory_progress_state_dir is not None:
            return FactoryProgressStore(self._factory_progress_state_dir)
        if not self._platform_bridge.platform_ports_injected:
            db_path = getattr(self._sink.store, "db_path", None)
            if db_path:
                return FactoryProgressStore(
                    Path(db_path).expanduser().resolve().parent / "runtime_cache"
                )
        return None

    def _bind_factory_progress_ledger(
        self, session: RealAccountSession, ctx: CycleContext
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
                set_session_startup_buffer(sess, now_ms=now_ms)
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
            self._platform_bridge.sync_overlay_state(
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
            hosting_time = extract_hosting_time(sess.desired_config)
            return not is_within_hosting_window(hosting_time, self._now_ms())

        async def _pending_buffer() -> bool:
            sess = self._sessions.get(account_id)
            return bool(
                sess is not None
                and sess.epoch == epoch
                and await self._startup_buffer_pending(sess)
            )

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
                self._platform_bridge.sync_overlay_state(
                    status="running",
                    account_name=sess.account_name,
                    show=True,
                    label_override=STARTUP_GRACE_OVERLAY_LABEL,
                )
                await self._push_session_snapshot(sess, now_ms=now_ms)
                return
            if not sess.paused and not safety.is_paused and sess.run_status == "running":
                self._platform_bridge.sync_overlay_state(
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
                self._platform_bridge.sync_overlay_state(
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
                self._platform_bridge.sync_overlay_state(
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
        ports.overlay_bar.set_pause_toggle_callback(
            lambda paused: self._platform_bridge.handle_overlay_pause_toggle(
                account_id, epoch, paused
            )
        )
        return safety

    async def _startup_buffer_pending(self, session: RealAccountSession) -> bool:
        deadline = session.startup_ready_at_ms
        if deadline is None:
            return False
        now_ms = self._now_ms()
        if now_ms < deadline:
            remaining_s = math.ceil((deadline - now_ms) / 1000)
            if remaining_s != session.last_startup_countdown_s:
                session.last_startup_countdown_s = remaining_s
                self._platform_bridge.sync_overlay_state(
                    status="running",
                    account_name=session.account_name,
                    show=True,
                    label_override=f"启动缓冲 {remaining_s}s 后托管",
                )
            return True

        set_session_startup_buffer(session, now_ms=now_ms)
        self._platform_bridge.sync_overlay_state(
            status="running", account_name=session.account_name, show=True
        )
        await self._push_session_snapshot(session, now_ms=now_ms)
        return False

    def _prepare_resume_transition(
        self,
        session: RealAccountSession,
        *,
        source: str,
        now_ms: int,
    ) -> tuple[str, tuple[int, int, int] | None]:
        """公共恢复状态迁移辅助（供 Web /resume 与悬浮条继续按钮共用），窗外恢复时同步计算 resting 抖动唤醒区间。"""
        hosting_time = extract_hosting_time(session.desired_config)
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

        delay_s = (
            self._platform_bridge.buffer_delay(
                self._scheduler_config.resume_delay_s, DEFAULT_RESUME_DELAY_S
            )
            if (in_window and source == "web")
            else 0.0
        )
        set_session_startup_buffer(session, now_ms=now_ms, delay_s=delay_s)
        if session.safety is not None:
            session.safety.request_resume(
                source="overlay_bar" if source == "overlay" else source,
                skip_next_kickoff_cooldown=in_window,
            )
            session.safety.run_status = next_status
            if not in_window:
                session.safety.cancel_user_takeover()
        self._platform_bridge.sync_overlay_state(
            status=next_status,
            account_name=session.account_name,
            show=True,
            label_override=(
                f"启动缓冲 {session.last_startup_countdown_s}s 后托管"
                if delay_s > 0
                else None
            ),
        )
        return next_status, resting_window

    async def _persist_resume_effects(
        self,
        session: RealAccountSession,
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

    async def _on_overlay_paused_sync(
        self, session: RealAccountSession, now_ms: int
    ) -> None:
        await self._push_session_snapshot(session, now_ms=now_ms)
        await self._sink.append_event(
            session.account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="waiting",
            title="真实执行引擎已手动暂停（悬浮状态条）",
            desc="已由桌面无焦点悬浮状态条触发手动暂停，停止游戏操作并释放焦点。",
            wait_reason="悬浮状态条主动触发手动暂停",
            meta={"source": "overlay"},
        )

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
            self._platform_bridge.signal_event_threadsafe(session.status_event)
            self._platform_bridge.signal_event_threadsafe(session.cycle_event)
            if not self._sessions:
                self._platform_bridge.release_platform_resources(hide_overlay=False)

    # ------------------------------------------------------------------
    # ExecutionEngine Lifecycle Protocol
    # ------------------------------------------------------------------

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        self._platform_bridge.set_event_loop(asyncio.get_running_loop())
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
                other_status = str(
                    other_acc.get("runStatus") or self._sessions[other_id].run_status
                )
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
            self._platform_bridge.acquire_window_mutex(
                account_id, account_name=account_name_pre
            )

            now_ms = self._now_ms()
            cfg_copy = copy.deepcopy(desired_config)
            epoch = self._next_epoch(account_id, now_ms)
            await self._sink.activate_epoch(account_id, epoch)

            if self._platform_bridge.platform_ports is None and self._auto_bind_platform_ports:
                from backend.vision.macos.runtime import (
                    MacOSPermissionError,
                    MacOSPlatformError,
                )

                try:
                    self.resolve_platform_ports()
                except (MacOSPermissionError, MacOSPlatformError) as exc:
                    self._platform_bridge.release_window_mutex()
                    is_perm = isinstance(exc, MacOSPermissionError)
                    await self._sink.trip_circuit_breaker(
                        account_id,
                        epoch=epoch,
                        reason=str(exc),
                        fault_code="PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE",
                        stage="preflight",
                        module="登录与连接",
                        title=(
                            "缺少 macOS 权限，已安全停机"
                            if is_perm
                            else "macOS 视觉适配层不可用，已安全停机"
                        ),
                        ts=now_ms,
                    )
                    await self._sink.upsert_wave_log(
                        account_id,
                        **build_incident_wave_kwargs(
                            epoch=epoch,
                            ts_ms=now_ms,
                            module="登录与连接",
                            title=(
                                "缺少 macOS 权限，已安全停机"
                                if is_perm
                                else "macOS 视觉适配层不可用，已安全停机"
                            ),
                            detail=str(exc),
                            fault_code=(
                                "PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE"
                            ),
                        ),
                    )
                    return

            projection = self._project_for_config(cfg_copy)
            hosting_time = extract_hosting_time(cfg_copy)
            in_window = is_within_hosting_window(hosting_time, now_ms)
            run_status = "running" if in_window else "resting"

            acc_row = self._sink.store.get_account(account_id)
            account_name = str((acc_row or {}).get("nickname") or "")

            session = RealAccountSession(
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
                await self._sink.update_runtime_state(
                    account_id,
                    now_ms=now_ms,
                    last_cooldown_tier="",
                    next_wake_min_at=None,
                    next_wake_max_at=None,
                    next_wake_at=None,
                )

            self._platform_bridge.bind_session_platform_ports(
                session,
                in_window=in_window,
                build_safety_runtime=self._build_safety_runtime,
            )
            ports = self._platform_bridge.platform_ports

            # 冷启动按 SQLite 台账一次性水合调度状态
            ctx, _ = self._refresh_context_for_snapshot(session, now_ms=now_ms)
            await self._duty_driver.ensure_session_scheduler_ready(
                session, ctx, now_ms=now_ms
            )
            assert session.scheduler is not None
            assert session.modular_ctx is not None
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

            effective_startup_delay_s = self._platform_bridge.buffer_delay(
                self._scheduler_config.startup_delay_s,
                DEFAULT_STARTUP_DELAY_S,
            )
            if in_window:
                set_session_startup_buffer(
                    session, now_ms=self._now_ms(), delay_s=effective_startup_delay_s
                )

            self._sessions[account_id] = session
            self._platform_bridge.acquire_display_sleep_guard()
            startup_label = (
                f"启动缓冲 {session.last_startup_countdown_s}s 后托管"
                if session.startup_ready_at_ms is not None
                else None
            )
            self._platform_bridge.sync_overlay_state(
                status=run_status,
                account_name=account_name,
                show=True,
                label_override=startup_label,
                next_wake_at_ms=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
                now_ms=now_ms,
                session=session,
            )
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

            if self._enable_background_loop and ports is not None:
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
                        await asyncio.wait_for(
                            asyncio.shield(session.duty_task), timeout=1.0
                        )
                    except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                        session.duty_task.cancel()
                        await asyncio.gather(session.duty_task, return_exceptions=True)

            await self._platform_bridge.drain_aux_tasks()

            now_ms = self._now_ms()
            if not self._sessions:
                self._platform_bridge.release_display_sleep_guard()
                self._platform_bridge.release_window_mutex()
            if session is not None and not self._sessions:
                self._platform_bridge.release_platform_resources(hide_overlay=True)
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
        self._platform_bridge.release_display_sleep_guard()

    async def pause(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or (session.paused and session.run_status == "paused"):
                if session is not None:
                    self._platform_bridge.ensure_display_sleep_guard()
                return
            self._platform_bridge.ensure_display_sleep_guard()
            now_ms = self._now_ms()
            session.paused = True
            session.run_status = "paused"
            session.pending_manual_single_wave = False
            set_session_startup_buffer(session, now_ms=now_ms)
            session.requires_clean_hud_restart = True
            session.pending_guard_recovery = "human"
            if session.safety is not None:
                session.safety.request_pause(source="web")
            else:
                self._platform_bridge.stop_stream_if_streaming()
            self._platform_bridge.sync_overlay_state(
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
        self._platform_bridge.set_event_loop(asyncio.get_running_loop())
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or (not session.paused and session.run_status != "paused"):
                if session is not None:
                    self._platform_bridge.ensure_display_sleep_guard()
                return
            self._platform_bridge.ensure_display_sleep_guard()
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

    # ------------------------------------------------------------------
    # External Control Plane: Scheduler Binding, Hot Config, Task Control
    # ------------------------------------------------------------------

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

        hosting_time = extract_hosting_time(cfg_copy)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        should_wake_loop = True

        # 严格守则：配置热更新绝不自动解除手动暂停 paused；休眠期（cooling）热更新绝不提前打破休眠（切出托管窗除外）
        if not session.paused and session.run_status != "paused":
            if not in_window:
                session.pending_manual_single_wave = False
                set_session_startup_buffer(session, now_ms=now_ms)
                self._platform_bridge.stop_stream_if_streaming()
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
            self._platform_bridge.sync_overlay_state(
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
        else:
            scheduler_snap = self._snapshot_streamer.build_idle_static_scheduler_snapshot(
                account_id,
                now_ms=now_ms,
                project_config_fn=self._project_for_config,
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
        session: RealAccountSession, task_ids: Iterable[str]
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
        for tdesc in matched_descs:
            mod = self._module_registry.module_for_task(tdesc.task_id)
            target_card = mod.descriptor.target_card if mod is not None else ""
            removed = False
            if session.safety is not None:
                if session.safety.degradation.clear_task_degraded(tdesc.task_id) is not None:
                    removed = True
                if target_card and session.safety.degradation.clear_buildings_for_card(
                    target_card
                ):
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
                "scheduler": self._build_session_scheduler_snapshot(session, now_ms=now_ms),
                "revision": int(snap["revision"]) if snap is not None else 0,
            }

        self._reset_gather_failure_counters(session, cleared_list)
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
            buffer_delay_s = self._platform_bridge.buffer_delay(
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
                set_session_startup_buffer(session, now_ms=now_ms, delay_s=buffer_delay_s)
                self._platform_bridge.sync_overlay_state(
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

        self._platform_bridge.signal_event_threadsafe(session.wake_event)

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


WeChatVisionEngine = RealExecutionEngine

__all__ = [
    "RealExecutionEngine",
    "RealSchedulerConfig",
    "WeChatVisionEngine",
    "default_platform_ports_factory",
]
