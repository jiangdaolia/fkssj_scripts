"""后端真实执行引擎适配器（RealExecutionEngine / WeChatVisionEngine）。

职责边界（ADR-0005 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 显式实现 ExecutionEngine 异步协议并由显式 `ModuleRegistry` 动态推导全量 `CapabilityModuleId` 实现状态
   （默认通过 `build_default_module_registry()` 装配全部 10 类已实现玩法模块与 `island.floater`，
   其余未实现模块显式推导为 `unimplemented`）。
2. 将 `CycleOrchestrator`、`CardAssembler` 与 `SafetyRuntime` 完整接入后台周期值守调度循环：
   - 进程内单窗口互斥锁 + 路由层 HTTP 409 Conflict 双重互斥；
   - 双档自适应轮间冷却（忙碌追赶 4~8 分钟 / 平稳值守 12~20 分钟），冷却与托管休息期零截屏、零抢焦，
     持久化预计下轮唤醒区间至 `real_engine_runtime_state`；
   - 托管时间窗外置 `resting`，窗首叠加 1~5 分钟随机复工抖动；
   - 悬浮状态条 ↔ Web 控制台双向 `pause` / `resume`（单一真值源，配置热更新不解除 `paused`）、
     人工退让自动恢复重开（强制重过干净 HUD 门禁）、以及原子安全熔断与资源释放。
3. 严格控制单轮 4 个快照检查点（子状态切换 / 阶段 1 完成 / 阶段 5 完成 / 阶段 6 进入冷却），
   仅向 `EngineSink` 推送由 `CardAssembler` 合成的活跃模块原生 `LogModuleCard` 快照
   （零 `layout.metrics`、零 `unimplemented` 键、零假数据、联盟复合卡片自动聚合 `partial` / `connected`）
   与每阶段至多 1 条业务聚合事件。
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
from typing import Any, Callable, Mapping

from backend.engine.capabilities import CapabilityStatus
from backend.engine.core import (
    CardAssembler,
    CycleContext,
    CycleOrchestrator,
    GameplayModule,
    ModuleRegistry,
    SharedResourceLedger,
    StageSlot,
    TaskScheduler,
    apply_paused_target_mutation,
    build_default_module_registry,
    build_static_scheduler_snapshot,
    detect_changed_task_targets,
    resolve_clear_degradation_target,
    resolve_effective_task_registry,
)
from backend.engine.mock_engine import is_within_hosting_window
from backend.engine.modules.island.basic import (
    REAL_STATUS_LABELS,
    next_hosting_window_open_ms,
)
from backend.engine.pipeline_types import (
    FixedReductionCalibration,
    TopBarObservation,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import (
    STARTUP_GRACE_OVERLAY_LABEL,
    SafetyRuntime,
    SafetyRuntimeConfig,
)
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
    DEFAULT_NATIVE_STOCK_CAP,
    SchedulingProjection,
    project_scheduling_config,
)
from backend.store.database import EngineWindowConflictError
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.hud_gate import FaultCode, HudGateConfig
from backend.vision.macos.overlay_bar import format_overlay_scheduler_label
from backend.vision.ports import OverlayState, PlatformPorts


def default_platform_ports_factory() -> PlatformPorts:
    """按当前运行平台延迟装配真实视觉执行端口（模块导入期零 PyObjC 依赖）。"""
    from backend.vision.macos.factory import build_macos_platform_ports

    return build_macos_platform_ports()


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


@dataclass(frozen=True)
class RealSchedulerConfig:
    """真实视觉执行引擎周期值守、双档自适应轮间冷却与托管窗首抖动参数配置（ADR-0006）。"""

    busy_cooldown_min_s: float = 240.0  # 4 分钟
    busy_cooldown_max_s: float = 480.0  # 8 分钟
    calm_cooldown_min_s: float = 720.0  # 12 分钟
    calm_cooldown_max_s: float = 1200.0  # 20 分钟
    window_open_jitter_min_s: float = 60.0  # 1 分钟
    window_open_jitter_max_s: float = 300.0  # 5 分钟
    idle_poll_s: float = 0.25
    # 启动缓冲（秒）：真实时钟默认启动 10 秒、Web 继续 3 秒。虚拟时钟默认 0 秒。
    startup_delay_s: float | None = None
    resume_delay_s: float | None = None
    ship_depart_settle_s: float = 2.0
    floater_scan_frames: int = 12
    post_click_settle_s: float = 0.20
    verify_hud_on_gather_return: bool = True
    gather_poll_interval_s: float = 60.0
    gather_max_dwell_s: float = 300.0
    max_restarts_per_cycle: int = 8
    safety_config: SafetyRuntimeConfig | None = None
    hud_gate_config: HudGateConfig | None = None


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
    top_bar: TopBarObservation | None = None
    calibration: FixedReductionCalibration | None = None
    completed_cycles: int = 0
    last_cooldown_tier: str = ""
    next_wake_min_at: int | None = None
    next_wake_max_at: int | None = None
    next_wake_at: int | None = None
    next_wake_kind: str | None = None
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
    last_overlay_signature: tuple[Any, ...] | None = None

    def set_wake_window(
        self,
        *,
        cooldown_tier: str,
        next_wake_min_at: int | None,
        next_wake_max_at: int | None,
        next_wake_at: int | None,
        next_wake_kind: str | None = None,
    ) -> None:
        self.last_cooldown_tier = cooldown_tier
        self.next_wake_min_at = next_wake_min_at
        self.next_wake_max_at = next_wake_max_at
        self.next_wake_at = next_wake_at
        if next_wake_kind is not None:
            self.next_wake_kind = next_wake_kind
        elif next_wake_at is None:
            self.next_wake_kind = None
        else:
            self.next_wake_kind = "regular"


class RealExecutionEngine:
    """本机真实视觉执行引擎（ModuleRegistry + CycleOrchestrator + CardAssembler + SafetyRuntime）。"""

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
        rng: random.Random | None = None,
        native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
        default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
        default_guild_slot_quantity_limit: int = DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
    ) -> None:
        self._sink = sink
        self._engine_type = str(engine_type or "wechat_vision")
        self._explicit_clock = clock
        self._platform_ports: PlatformPorts | None = platform_ports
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
        self._default_guild_slot_quantity_limit = max(1, int(default_guild_slot_quantity_limit))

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
            )
            if resolved_q == "idle":
                snap["runningTaskId"] = None
                snap["runningDisplayName"] = None
            return snap

        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            session.account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(session.account_id)
        return build_static_scheduler_snapshot(
            desired_config=session.desired_config,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            now_ms=now_ms,
            queue_state=resolved_q or "draining",
            registry=self._module_registry,
            projection=session.projection,
            next_wake_at_ms=wake_at,
            next_wake_kind=wake_kind,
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

    def _release_platform_resources(self, *, hide_overlay: bool = True) -> None:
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
            default_guild_slot_quantity_limit=self._default_guild_slot_quantity_limit,
        )

    @staticmethod
    def _extract_hosting_time(desired_config: Mapping[str, Any]) -> str:
        basic = desired_config.get("basic")
        if isinstance(basic, Mapping):
            return str(basic.get("hostingTime", "") or "")
        return ""

    def _compute_resting_wake_window(
        self, hosting_time: str, now_ms: int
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
        return wake_min, wake_max, wake_at

    def _compute_adaptive_cooldown_window(
        self, *, is_busy: bool, now_ms: int
    ) -> tuple[str, int, int, int]:
        cfg = self._scheduler_config
        if is_busy:
            tier = "busy"
            min_s = max(1.0, float(cfg.busy_cooldown_min_s))
            max_s = max(min_s, float(cfg.busy_cooldown_max_s))
        else:
            tier = "calm"
            min_s = max(1.0, float(cfg.calm_cooldown_min_s))
            max_s = max(min_s, float(cfg.calm_cooldown_max_s))
        chosen_s = self._rng.uniform(min_s, max_s)
        wake_min = now_ms + int(round(min_s * 1000.0))
        wake_max = now_ms + int(round(max_s * 1000.0))
        wake_at = now_ms + int(round(chosen_s * 1000.0))
        return tier, wake_min, wake_max, wake_at

    async def _push_session_snapshot(self, session: _RealAccountSession, *, now_ms: int) -> None:
        acc = self._sink.store.get_account(session.account_id)
        window_title = str((acc or {}).get("engineBinding", {}).get("windowTitle", "") or "")
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id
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
            )
            if session.top_bar is not None:
                ctx.top_bar = session.top_bar
            if session.calibration is not None:
                ctx.calibration = session.calibration
            session.modular_ctx = ctx
        else:
            ctx.epoch = session.epoch
            ctx.ports = self._platform_ports
            ctx.safety = session.safety
            ctx.clock_fn = self._now_ms
            if ctx.top_bar is None and session.top_bar is not None:
                ctx.top_bar = session.top_bar
            if ctx.calibration is None and session.calibration is not None:
                ctx.calibration = session.calibration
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
        modules = self._card_assembler.assemble_cards(ctx)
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
                self._set_startup_buffer(sess, now_ms=now_ms)
                sess.requires_clean_hud_restart = True
            elif new_status == "yielding":
                sess.requires_clean_hud_restart = True
            self._sync_overlay_state(
                status=new_status,
                account_name=sess.account_name,
                show=True,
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
            if sess.paused:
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
                hosting_time, now_ms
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

        delay_s = self._buffer_delay(self._scheduler_config.resume_delay_s, 3.0) if (
            in_window and source == "web"
        ) else 0.0
        self._set_startup_buffer(session, now_ms=now_ms, delay_s=delay_s)
        if session.safety is not None:
            session.safety.request_resume(source="overlay_bar" if source == "overlay" else source)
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
        if paused:
            if session.paused and session.run_status == "paused":
                return
            session.paused = True
            session.run_status = "paused"
            self._set_startup_buffer(session, now_ms=self._now_ms())
            session.requires_clean_hud_restart = True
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
            session.status_event.set()
            session.cycle_event.set()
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
                wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                    hosting_time, now_ms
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
                account_id
            )
            session.ledger = SharedResourceLedger(
                registry=eff_task_reg,
                projection=projection,
                desired_config=cfg_copy,
            )
            session.scheduler = TaskScheduler(
                registry=eff_task_reg,
                ledger=session.ledger,
                clock_fn=self._now_ms,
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
            )
            session.modular_ctx.ledger = session.ledger
            await session.scheduler.hydrate(
                session.modular_ctx,
                paused_targets=runtime_state.get("pausedTasks", ()),
            )

            effective_startup_delay_s = self._buffer_delay(self._scheduler_config.startup_delay_s, 10.0)
            if in_window:
                self._set_startup_buffer(session, now_ms=self._now_ms(), delay_s=effective_startup_delay_s)

            self._sessions[account_id] = session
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
            if session is not None and not self._sessions:
                self._release_platform_resources(hide_overlay=True)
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

    async def pause(self, account_id: int) -> None:
        async with self._window_lock:
            session = self._sessions.get(account_id)
            if session is None or (session.paused and session.run_status == "paused"):
                return
            now_ms = self._now_ms()
            session.paused = True
            session.run_status = "paused"
            self._set_startup_buffer(session, now_ms=now_ms)
            session.requires_clean_hud_restart = True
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
                return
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
        if ctx is not None:
            session.modular_ctx = ctx
        if session.modular_ctx is not None and session.ledger is not None:
            session.modular_ctx.ledger = session.ledger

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
                self._set_startup_buffer(session, now_ms=now_ms)
                if self._platform_ports is not None and self._platform_ports.window.is_streaming():
                    self._platform_ports.window.stop_stream()
                session.run_status = "resting"
                if session.safety is not None:
                    session.safety.run_status = "resting"
                    session.safety.cancel_user_takeover()
                wake_min, wake_max, wake_at = self._compute_resting_wake_window(
                    hosting_time, now_ms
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
            changed_targets = detect_changed_task_targets(prev_cfg, cfg_copy)
            await session.scheduler.apply_config_update(
                session.modular_ctx,
                desired_config=cfg_copy,
                projection=session.projection,
                changed_task_ids=changed_targets,
            )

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
            proj = self._project_for_config(desired_cfg) if desired_cfg else None
            scheduler_snap = build_static_scheduler_snapshot(
                desired_config=desired_cfg,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                now_ms=now_ms,
                queue_state="idle",
                registry=self._module_registry,
                projection=proj,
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
        # 兜底清理直接记录在 safety.degradation / modular_ctx.degradation 上的子任务降级记录
        for tdesc in matched_descs:
            if tdesc.task_id in cleared_list:
                continue
            removed = False
            if (
                session.safety is not None
                and session.safety.degradation.clear_task_degraded(tdesc.task_id) is not None
            ):
                removed = True
            if (
                session.modular_ctx is not None
                and session.modular_ctx.degradation.clear_task_degraded(tdesc.task_id) is not None
            ):
                removed = True
            if removed:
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

    # ------------------------------------------------------------------
    # Periodic Duty Scheduler (7-Stage Pipeline + Adaptive Cooldown + Resting)
    # ------------------------------------------------------------------

    async def _enter_resting_if_needed(
        self, session: _RealAccountSession, *, hosting_time: str, now_ms: int
    ) -> None:
        ports = self._platform_ports
        if ports is not None and ports.window.is_streaming():
            ports.window.stop_stream()

        need_transition = (
            session.run_status != "resting"
            or session.last_cooldown_tier != "resting"
            or session.next_wake_at is None
        )
        if not need_transition:
            return

        self._set_startup_buffer(session, now_ms=now_ms)
        was_resting = session.run_status == "resting"
        wake_min, wake_max, wake_at = self._compute_resting_wake_window(hosting_time, now_ms)
        session.pending_window_open_jitter_until_ms = wake_at
        session.set_wake_window(
            cooldown_tier="resting",
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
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
            next_wake_kind="regular",
            now_ms=now_ms,
            session=session,
        )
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
        if ports.activity_monitor.is_emergency_stopped():
            await session.safety.trigger_circuit_breaker(
                fault_code=FaultCode.EMERGENCY_STOP,
                reason="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
                stage="scheduler",
                title="已触发全局急停，保护性停机",
            )
            await self._cleanup_after_circuit_breaker(account_id)
            return "circuit_breaker"
        ev_poll = ports.activity_monitor.poll_interrupt()
        if ev_poll is not None and ev_poll.kind == "emergency_stop":
            await session.safety.trigger_circuit_breaker(
                fault_code=FaultCode.EMERGENCY_STOP,
                reason="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
                stage="scheduler",
                title="已触发全局急停，保护性停机",
            )
            await self._cleanup_after_circuit_breaker(account_id)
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

        # 3. 托管时间窗与窗首 1~5 分钟随机复工抖动门控（窗外与抖动期零截屏、零抢焦）
        now_ms = self._now_ms()
        hosting_time = self._extract_hosting_time(session.desired_config)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        if not in_window:
            await self._enter_resting_if_needed(
                session, hosting_time=hosting_time, now_ms=now_ms
            )
            self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
            return "resting_wait"

        if await self._startup_buffer_pending(session):
            return "startup_wait"

        if session.run_status == "resting":
            jitter_until = session.pending_window_open_jitter_until_ms
            if jitter_until is not None and now_ms < jitter_until:
                if ports.window.is_streaming():
                    ports.window.stop_stream()
                self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                return "resting_wait"
            session.pending_window_open_jitter_until_ms = None
            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            # 检查点 1：窗首复工切入 running
            session.run_status = "running"
            session.safety.run_status = "running"
            self._sync_overlay_state(
                status="running", account_name=session.account_name, show=True, session=session
            )
            await self._push_session_snapshot(session, now_ms=now_ms)

        # 4. 轮间冷却等待门控（冷却期零截屏、零抢焦）
        if session.run_status == "cooling":
            wake_at = session.next_wake_at
            if wake_at is not None and now_ms < wake_at:
                if ports.window.is_streaming():
                    ports.window.stop_stream()
                self.sync_overlay_for_scheduler(account_id, now_ms=now_ms)
                return "cooling_wait"
            # 冷却期满，检查点 1：切回 running 开启新一轮巡检
            session.run_status = "running"
            session.safety.run_status = "running"
            self._sync_overlay_state(
                status="running", account_name=session.account_name, show=True, session=session
            )
            await self._push_session_snapshot(session, now_ms=now_ms)

        # 5. 通过 CycleOrchestrator 与 CardAssembler 执行完整 7 阶段单轮巡检（含检查点 2、3、4）
        return await self._run_modular_duty_cycle_step(
            session=session,
            ports=ports,
            account_id=account_id,
        )

    async def _run_modular_duty_cycle_step(
        self,
        *,
        session: _RealAccountSession,
        ports: PlatformPorts,
        account_id: int,
    ) -> str:
        """通过 `CycleOrchestrator` 与 `CardAssembler` 驱动完整 7 阶段模块化周期巡检与 4 检查点推送。"""
        assert session.safety is not None

        acc = self._sink.store.get_account(account_id)
        window_title = str((acc or {}).get("engineBinding", {}).get("windowTitle", "") or "")
        assembler = self._card_assembler

        orchestrator = CycleOrchestrator(
            registry=self._module_registry,
            ports=ports,
            safety=session.safety,
            sink=self._sink,
            account_id=account_id,
            projection=session.projection,
            rng=self._rng,
            config_revision=session.config_revision,
            projection_version=session.projection_version,
            window_title=window_title,
            completed_cycles=session.completed_cycles,
            post_click_settle_s=self._scheduler_config.post_click_settle_s,
            ship_depart_settle_s=self._scheduler_config.ship_depart_settle_s,
            floater_scan_frames=self._scheduler_config.floater_scan_frames,
            verify_hud_on_gather_return=self._scheduler_config.verify_hud_on_gather_return,
            gather_poll_interval_s=self._scheduler_config.gather_poll_interval_s,
            gather_max_dwell_s=self._scheduler_config.gather_max_dwell_s,
            clock_fn=self._now_ms,
        )

        async def _on_modular_stage1_completed(ctx: CycleContext) -> None:
            if account_id not in self._sessions or self._sessions[account_id].epoch != session.epoch:
                return
            session.modular_ctx = ctx
            session.top_bar = ctx.top_bar
            session.calibration = ctx.calibration
            session.last_checkpoint = "stage1"
            ts_s1 = self._now_ms()
            # 检查点 2：阶段 1 收货建账完成
            await self._push_session_snapshot(session, now_ms=ts_s1)
            await self._emit_aggregated_event(
                session, assembler.build_stage_event(StageSlot.CALIBRATION, ctx, now_ms=ts_s1)
            )
            await self._emit_aggregated_event(
                session, assembler.build_stage_event(StageSlot.OBSERVATION, ctx, now_ms=ts_s1)
            )

        async def _on_modular_stage5_completed(ctx: CycleContext) -> None:
            if account_id not in self._sessions or self._sessions[account_id].epoch != session.epoch:
                return
            session.modular_ctx = ctx
            session.top_bar = ctx.top_bar
            session.calibration = ctx.calibration
            session.last_checkpoint = "stage5"
            ts_s5 = self._now_ms()
            # 检查点 3：阶段 5 交单排产完成
            await self._push_session_snapshot(session, now_ms=ts_s5)
            for slot in (
                StageSlot.FULFILLMENT,
                StageSlot.GATHER,
                StageSlot.PRODUCTION,
                StageSlot.BACKTRACK,
            ):
                await self._emit_aggregated_event(
                    session, assembler.build_stage_event(slot, ctx, now_ms=ts_s5)
                )

        run_kwargs = dict(
            desired_config=session.desired_config,
            max_restarts=self._scheduler_config.max_restarts_per_cycle,
            on_stage1_completed=_on_modular_stage1_completed,
            on_stage5_completed=_on_modular_stage5_completed,
        )
        if getattr(ports.clock, "is_virtual", False):
            outcome = await orchestrator.run_guarded_cycle(**run_kwargs)
        else:
            # 真实时钟/真实 I/O 巡检整体下沉至独立工作线程运行，确保 FastAPI 主事件循环零阻塞
            outcome = await asyncio.to_thread(
                lambda: asyncio.run(orchestrator.run_guarded_cycle(**run_kwargs))
            )
        session.hud_gate_runs_total += outcome.hud_gate_runs

        if outcome.status == "circuit_breaker":
            await self._cleanup_after_circuit_breaker(account_id)
            return "circuit_breaker"

        if (
            outcome.status == "stopped"
            or account_id not in self._sessions
            or self._sessions[account_id].epoch != session.epoch
        ):
            if account_id in self._sessions and self._sessions[account_id].epoch == session.epoch:
                end_ms = self._now_ms()
                ht = self._extract_hosting_time(session.desired_config)
                if not is_within_hosting_window(ht, end_ms):
                    await self._enter_resting_if_needed(
                        session, hosting_time=ht, now_ms=end_ms
                    )
                    return "resting_wait"
            return "stopped"

        ctx_done: CycleContext = outcome.result
        session.modular_ctx = ctx_done
        session.top_bar = ctx_done.top_bar
        session.calibration = ctx_done.calibration
        if ports.window.is_streaming():
            ports.window.stop_stream()

        end_ms = self._now_ms()
        await self._emit_aggregated_event(
            session, assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_done, now_ms=end_ms)
        )

        ht_after = self._extract_hosting_time(session.desired_config)
        if not is_within_hosting_window(ht_after, end_ms):
            tier = "resting"
            wake_min, wake_max, wake_at = self._compute_resting_wake_window(ht_after, end_ms)
            session.pending_window_open_jitter_until_ms = wake_at
            next_status = "resting"
        else:
            tier, wake_min, wake_max, wake_at = self._compute_adaptive_cooldown_window(
                is_busy=ctx_done.compute_has_active_work_for_busy_cooldown(),
                now_ms=end_ms,
            )
            session.pending_window_open_jitter_until_ms = None
            next_status = "cooling"

        session.completed_cycles += 1
        session.last_checkpoint = "stage6_cooldown"
        session.set_wake_window(
            cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        await self._sink.update_runtime_state(
            account_id,
            now_ms=end_ms,
            last_cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        session.run_status = next_status
        session.safety.run_status = next_status
        self._sync_overlay_state(
            status=next_status,
            account_name=session.account_name,
            show=True,
            next_wake_at_ms=wake_at,
            next_wake_kind=session.next_wake_kind,
            now_ms=end_ms,
            session=session,
        )
        # 检查点 4：阶段 6 低频收尾完成并进入冷却/托管休息
        await self._push_session_snapshot(session, now_ms=end_ms)
        session.cycle_event.set()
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


WeChatVisionEngine = RealExecutionEngine

__all__ = [
    "RealExecutionEngine",
    "RealSchedulerConfig",
    "WeChatVisionEngine",
    "default_platform_ports_factory",
]
