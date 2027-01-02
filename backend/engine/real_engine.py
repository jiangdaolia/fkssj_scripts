"""后端真实执行引擎适配器（RealExecutionEngine / WeChatVisionEngine）。

职责边界（ADR-0005 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0011 / ADR-0012 / ADR-0039 / ADR-0040）：
1. 对外提供清晰稳定的 `RealExecutionEngine` 会话控制面与只读查询门面
   （`start`/`stop`/`shutdown`/`pause`/`resume`/`on_config_updated`/`set_task_paused`/
   `clear_task_degradation`/`trigger_task_now`/`step_duty_cycle`/`wait_for_cycles`/
   `wait_for_status` 及只读状态查询器）。
2. 内部按正交职责组合 `backend/engine/runtime/` 五大高内聚运行时协作者：
   - `PlatformOverlayBridge`：平台端口延迟装配、窗口互斥锁、防熄屏守护与悬浮条状态/暂停回调桥接；
   - `SnapshotWaveStreamer`：运行快照双边界推流、调度投影构建、聚合事件归一化与波次日志持久化；
   - `DutyCycleDriver`：值守巡检主循环、零硬编码注册表模块唤醒 `min(...)` 汇聚、托管休息与扁平波次排空；
   - `SessionLifecycleManager`：会话安全运行时装配、启停/暂停/恢复生命周期与熔断后清理；
   - `EngineCommandController`：配置热更新、单任务暂停、解除降级与一键直启命令控制面。
"""

from __future__ import annotations

import asyncio
import random
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Mapping

from backend.engine.assembly import (
    build_default_module_registry,
    get_default_module_registry,
)
from backend.engine.capabilities import CapabilityStatus
from backend.engine.core import (
    CardAssembler,
    CycleContext,
    GameplayModule,
    ModuleDemandTable,
    ModuleRegistry,
    TaskScheduler,
    WindowLockHandle,
    WindowLockProbe,
    resolve_effective_task_registry,
)
from backend.engine.core.contracts import WakeupCandidate
from backend.engine.display_sleep_guard import DisplaySleepGuard
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.runtime import (
    DEFAULT_MANUAL_TRIGGER_DELAY_S,
    DEFAULT_RESUME_DELAY_S,
    DEFAULT_STARTUP_DELAY_S,
    DutyCycleDriver,
    EngineCommandController,
    FileWindowLockProbe,
    PlatformOverlayBridge,
    RealAccountSession,
    RealSchedulerConfig,
    SessionLifecycleDeps,
    SessionLifecycleManager,
    SnapshotWaveStreamer,
    default_platform_ports_factory,
    default_window_lock_path,
    drive_duty_loop,
)
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_NATIVE_STOCK_CAP,
    SchedulingProjection,
    project_scheduling_config,
)
from backend.vision.ports import PlatformPorts

# 兼容旧私有会话类型别名
_RealAccountSession = RealAccountSession


class RealExecutionEngine:
    """本机真实视觉执行引擎外部门面（组合平台桥接、快照推流、值守循环、生命周期与命令控制面五大协作者）。"""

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
            build_default_module_registry()
            if module_registry is None
            else module_registry
        )
        self._card_assembler: CardAssembler = CardAssembler(
            self._module_registry, engine_type=self._engine_type
        )

        self._capabilities: dict[str, CapabilityStatus] = {}
        self._sessions: dict[int, RealAccountSession] = {}
        self._window_lock = asyncio.Lock()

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
            prepare_resume_transition=lambda sess, *, source, now_ms: (
                self._lifecycle.prepare_resume_transition(
                    sess, source=source, now_ms=now_ms
                )
            ),
            on_overlay_paused=lambda sess, now_ms: (
                self._lifecycle.on_overlay_paused_sync(sess, now_ms)
            ),
            persist_resume_effects=lambda sess, **kw: (
                self._lifecycle.persist_resume_effects(sess, **kw)
            ),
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
            apply_execution_config_to_ctx=lambda sess, ctx: (
                self._lifecycle.apply_execution_config_to_ctx(sess, ctx)
            ),
            refresh_context_override=lambda sess, *, now_ms: (
                self._refresh_context_for_snapshot(sess, now_ms=now_ms)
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
            build_safety_runtime=lambda **kw: self._lifecycle.build_safety_runtime(**kw),
            startup_buffer_pending=lambda sess: self._lifecycle.startup_buffer_pending(
                sess
            ),
            apply_execution_config_to_ctx=lambda sess, ctx: (
                self._lifecycle.apply_execution_config_to_ctx(sess, ctx)
            ),
            bind_demand_table_to_degradation=lambda sess: (
                self._lifecycle.bind_demand_table_to_degradation(sess)
            ),
            bind_factory_progress_ledger=lambda sess, ctx: (
                self._bind_factory_progress_ledger(sess, ctx)
            ),
            cleanup_after_circuit_breaker=lambda aid: (
                self._cleanup_after_circuit_breaker(aid)
            ),
            refresh_context_for_snapshot=lambda sess, *, now_ms: (
                self._refresh_context_for_snapshot(sess, now_ms=now_ms)
            ),
            push_session_snapshot=lambda sess, *, now_ms: self._push_session_snapshot(
                sess, now_ms=now_ms
            ),
        )

        # 4. 会话启停与安全运行时生命周期协作者
        self._lifecycle = SessionLifecycleManager(
            SessionLifecycleDeps(
                sink=self._sink,
                module_registry=self._module_registry,
                platform_bridge=self._platform_bridge,
                snapshot_streamer=self._snapshot_streamer,
                duty_driver=self._duty_driver,
                window_lock=self._window_lock,
                get_scheduler_config=lambda: self._scheduler_config,
                rng=self._rng,
                runtime_artifacts_dir=self._runtime_artifacts_dir,
                factory_progress_state_dir=self._factory_progress_state_dir,
                auto_bind_platform_ports=self._auto_bind_platform_ports,
                enable_background_loop=self._enable_background_loop,
                project_for_config=self._project_for_config,
                now_ms=self._now_ms,
                refresh_context_for_snapshot=lambda sess, *, now_ms: (
                    self._refresh_context_for_snapshot(sess, now_ms=now_ms)
                ),
                push_session_snapshot=lambda sess, *, now_ms: self._push_session_snapshot(
                    sess, now_ms=now_ms
                ),
                start_duty_loop=lambda aid, ep: self._duty_loop(aid, ep),
                get_sessions=lambda: self._sessions,
            )
        )

        # 5. 外部命令控制面协作者
        self._command_controller = EngineCommandController(
            sink=self._sink,
            module_registry=self._module_registry,
            platform_bridge=self._platform_bridge,
            snapshot_streamer=self._snapshot_streamer,
            duty_driver=self._duty_driver,
            lifecycle=self._lifecycle,
            get_scheduler_config=lambda: self._scheduler_config,
            project_for_config=self._project_for_config,
            now_ms=self._now_ms,
            push_session_snapshot=lambda sess, *, now_ms: self._push_session_snapshot(
                sess, now_ms=now_ms
            ),
            get_sessions=lambda: self._sessions,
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

    def _project_for_config(
        self, desired_config: Mapping[str, Any]
    ) -> SchedulingProjection:
        return project_scheduling_config(
            desired_config,
            capabilities=self._capabilities,
            module_registry=self._module_registry,
            native_stock_cap=self._native_stock_cap,
            default_guild_daily_limit=self._default_guild_daily_limit,
        )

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

    def get_rewarded_ad_ledger(
        self, account_id: int
    ) -> RewardedAdSessionLedger | None:
        session = self._sessions.get(account_id)
        return session.rewarded_ad_ledger if session is not None else None

    @property
    def redeem_refresh_count(self) -> int:
        return self._command_controller.redeem_refresh_count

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
    # Public Lifecycle & External Command Control Plane
    # ------------------------------------------------------------------

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        await self._lifecycle.start(account_id, desired_config, config_revision)

    async def stop(self, account_id: int) -> None:
        await self._lifecycle.stop(account_id)

    async def shutdown(self) -> None:
        """应用关闭时清理全部活跃真实引擎会话与后台值守协程。"""
        for account_id in list(self._sessions.keys()):
            await self.stop(account_id)
        self._platform_bridge.release_display_sleep_guard()

    async def pause(self, account_id: int) -> None:
        await self._lifecycle.pause(account_id)

    async def resume(self, account_id: int) -> None:
        await self._lifecycle.resume(account_id)

    def bind_active_scheduler(
        self,
        account_id: int,
        scheduler: TaskScheduler | None,
        ctx: CycleContext | None = None,
    ) -> None:
        self._command_controller.bind_active_scheduler(account_id, scheduler, ctx)

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        await self._command_controller.on_config_updated(
            account_id, desired_config, config_revision
        )

    async def on_redeem_codes_updated(self) -> None:
        await self._command_controller.on_redeem_codes_updated()

    async def set_task_paused(
        self, account_id: int, target_id: str, paused: bool
    ) -> dict[str, Any]:
        return await self._command_controller.set_task_paused(
            account_id, target_id, paused
        )

    async def clear_task_degradation(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        return await self._command_controller.clear_task_degradation(
            account_id, task_id
        )

    async def trigger_task_now(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        return await self._command_controller.trigger_task_now(account_id, task_id)

    async def step_duty_cycle(self, account_id: int) -> str:
        """执行单步周期值守状态机推进（供后台协程与离线确定性回归测试共用）。"""
        return await self._duty_driver.step_duty_cycle(account_id)

    # ------------------------------------------------------------------
    # Focused Internal Hooks Retained for Existing Regression Test Seams
    # ------------------------------------------------------------------

    def _effective_task_registry(self) -> ModuleRegistry:
        return resolve_effective_task_registry(self._module_registry)

    async def _startup_buffer_pending(self, session: RealAccountSession) -> bool:
        return await self._lifecycle.startup_buffer_pending(session)

    def _apply_overlay_pause_toggle_on_loop(
        self, account_id: int, epoch: str, paused: bool
    ) -> None:
        self._platform_bridge.apply_overlay_pause_toggle_on_loop(
            account_id, epoch, paused
        )

    def _refresh_context_for_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        return self._snapshot_streamer.refresh_context_for_snapshot(
            session, now_ms=now_ms
        )

    async def _push_session_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> None:
        await self._snapshot_streamer.push_session_snapshot(session, now_ms=now_ms)

    def _bind_factory_progress_ledger(
        self, session: RealAccountSession, ctx: CycleContext
    ) -> None:
        self._lifecycle.bind_factory_progress_ledger(session, ctx)

    async def _cleanup_after_circuit_breaker(self, account_id: int) -> None:
        await self._lifecycle.cleanup_after_circuit_breaker(account_id)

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

    def _compute_quiescent_cooldown_window(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[str, int, int, int, int, str]:
        return self._duty_driver.compute_quiescent_cooldown_window(
            session, now_ms=now_ms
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
        registry: ModuleRegistry | None = None,
    ) -> bool:
        return DutyCycleDriver.should_allow_periodic_reload_for_wave(
            initial_drain_mode=initial_drain_mode,
            wake_kind=wake_kind,
            desired_config=desired_config,
            now_ms=now_ms,
            registry=(
                registry if registry is not None else get_default_module_registry()
            ),
        )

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


WeChatVisionEngine = RealExecutionEngine

__all__ = [
    "DEFAULT_MANUAL_TRIGGER_DELAY_S",
    "DEFAULT_RESUME_DELAY_S",
    "DEFAULT_STARTUP_DELAY_S",
    "RealExecutionEngine",
    "RealSchedulerConfig",
    "WeChatVisionEngine",
    "default_platform_ports_factory",
]
