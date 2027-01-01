"""真实执行引擎运行期会话装配与启停生命周期协作者（ADR-0039 / ADR-0040 / Spec #364）。

收敛自 `RealExecutionEngine` 的启停与安全装配职责：
- `start` / `stop` / `pause` / `resume` 会话启停生命周期与单机单微信窗口互斥校验；
- `build_safety_runtime`（拆解子状态变迁、启动宽限与顶号冷却回调）；
- `bind_demand_table_to_degradation`、`apply_execution_config_to_ctx`、`bind_factory_progress_ledger`；
- `startup_buffer_pending`、`prepare_resume_transition`、`persist_resume_effects`、`cleanup_after_circuit_breaker`。
"""

from __future__ import annotations

import asyncio
import copy
import math
import random
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
)
from backend.engine.core.time_window import is_within_hosting_window
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    get_factory_progress_store,
    set_factory_progress_store,
)
from backend.engine.factory_progress_ledger import FactoryProgressStore
from backend.engine.protocol import EngineSink
from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import (
    DEFAULT_RESUME_DELAY_S,
    DEFAULT_STARTUP_DELAY_S,
    RealAccountSession,
    RealSchedulerConfig,
    extract_hosting_time,
    set_session_startup_buffer,
)
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.safety_runtime import (
    STARTUP_GRACE_OVERLAY_LABEL,
    SafetyRuntime,
    format_shanghai_hhmmss,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.wave_log_tracker import build_incident_wave_kwargs
from backend.store.database import EngineWindowConflictError
from backend.vision.artifacts import (
    RollingJsonlTrajectoryLogger,
    SanitizedSnapshotStore,
    TrajectoryContextClickAuditSink,
)
from backend.vision.ports import PlatformPorts


class SessionLifecycleManager:
    """真实执行引擎会话装配、安全运行时构建与启停/暂停/恢复生命周期协作者。"""

    def __init__(
        self,
        *,
        sink: EngineSink,
        module_registry: ModuleRegistry,
        platform_bridge: PlatformOverlayBridge,
        snapshot_streamer: SnapshotWaveStreamer,
        duty_driver: DutyCycleDriver,
        window_lock: asyncio.Lock,
        get_scheduler_config: Callable[[], RealSchedulerConfig],
        rng: random.Random,
        runtime_artifacts_dir: Path,
        factory_progress_state_dir: Path | None,
        auto_bind_platform_ports: bool,
        enable_background_loop: bool,
        project_for_config: Callable[[Mapping[str, Any]], SchedulingProjection],
        now_ms: Callable[[], int],
        refresh_context_for_snapshot: Callable[
            [RealAccountSession, int], tuple[CycleContext, dict[str, Any] | None]
        ]
        | Any,
        push_session_snapshot: Callable[..., Awaitable[None]],
        start_duty_loop: Callable[[int, str], Awaitable[None]],
        sessions: dict[int, RealAccountSession] | None = None,
        get_sessions: Callable[[], dict[int, RealAccountSession]] | None = None,
    ) -> None:
        self._sink = sink
        self._module_registry = module_registry
        self._platform_bridge = platform_bridge
        self._snapshot_streamer = snapshot_streamer
        self._duty_driver = duty_driver
        self._window_lock = window_lock
        self._get_scheduler_config = get_scheduler_config
        self._rng = rng
        self._runtime_artifacts_dir = runtime_artifacts_dir
        self._factory_progress_state_dir = factory_progress_state_dir
        self._auto_bind_platform_ports = bool(auto_bind_platform_ports)
        self._enable_background_loop = bool(enable_background_loop)
        self._project_for_config = project_for_config
        self._now_ms = now_ms
        self._refresh_context_for_snapshot = refresh_context_for_snapshot
        self._push_session_snapshot = push_session_snapshot
        self._start_duty_loop = start_duty_loop
        self._sessions_fallback: dict[int, RealAccountSession] = (
            sessions if sessions is not None else {}
        )
        self._get_sessions = get_sessions
        self._epoch_seq: int = 0

    @property
    def _sessions(self) -> dict[int, RealAccountSession]:
        if self._get_sessions is not None:
            return self._get_sessions()
        return self._sessions_fallback

    def next_epoch(self, account_id: int, now_ms: int) -> str:
        self._epoch_seq += 1
        return f"real-{account_id}-{now_ms}-{self._epoch_seq}"

    # ------------------------------------------------------------------
    # Execution Context, Factory Progress & Degradation Bindings
    # ------------------------------------------------------------------

    def bind_demand_table_to_degradation(self, session: RealAccountSession) -> None:
        """将当前会话的 `demand_table` 绑定至 `EpochDegradationRegistry`，确保任意路径降级或切代际即时清理。"""
        if session.demand_table is None or session.safety is None:
            return
        table = session.demand_table
        session.safety.degradation.add_degradation_listeners(
            on_task_degraded=table.clear_source,
            on_module_degraded=table.clear_module,
            on_epoch_reset=table.ensure_epoch,
        )

    def apply_execution_config_to_ctx(
        self, session: RealAccountSession, ctx: CycleContext
    ) -> None:
        cfg = self._get_scheduler_config()
        ctx.post_click_settle_s = float(cfg.post_click_settle_s)
        if cfg.module_params:
            ctx.update_module_params(cfg.module_params)
        ctx.rng = self._rng
        ctx.clock_fn = self._now_ms
        ctx.ports = self._platform_bridge.platform_ports
        ctx.safety = session.safety
        if (
            session.factory_progress_store is not None
            and get_factory_progress_store(ctx) is None
        ):
            set_factory_progress_store(ctx, session.factory_progress_store)
        if session.ledger is not None:
            ctx.ledger = session.ledger
        if session.demand_table is not None:
            ctx.demand_table = session.demand_table
            self.bind_demand_table_to_degradation(session)

    def _build_factory_progress_store(self) -> FactoryProgressStore | None:
        if self._factory_progress_state_dir is not None:
            return FactoryProgressStore(self._factory_progress_state_dir)
        if not self._platform_bridge.platform_ports_injected:
            db_path = getattr(self._sink.store, "db_path", None)
            if db_path:
                return FactoryProgressStore(
                    Path(db_path).expanduser().resolve().parent / "runtime_cache"
                )
        return None

    def bind_factory_progress_ledger(
        self, session: RealAccountSession, ctx: CycleContext
    ) -> None:
        """为会话挂载工厂进度账本、首启清动态层并绑定同引擎消耗同步回调（ADR-0016 / ADR-0020）。"""
        if session.factory_progress_store is None:
            session.factory_progress_store = self._build_factory_progress_store()
        set_factory_progress_store(ctx, session.factory_progress_store)
        if not session.factory_progress_restart_invalidated:
            session.factory_progress_restart_invalidated = True
            self._module_registry.notify_human_yield(ctx, reason="engine_restart")
        if session.ledger is not None:
            session.ledger.bind_factory_progress_consumer(
                build_factory_progress_consumer(ctx)
            )

    # ------------------------------------------------------------------
    # SafetyRuntime Assembly
    # ------------------------------------------------------------------

    def build_safety_runtime(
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
        bind_audit_sink = getattr(
            ports.input_driver, "set_context_click_audit_sink", None
        )
        if callable(bind_audit_sink):
            bind_audit_sink(
                TrajectoryContextClickAuditSink(
                    trajectory_logger, account_id=account_id, epoch=epoch
                )
            )

        safety_holder: list[SafetyRuntime] = []

        async def _on_substate_change(new_status: str) -> None:
            await self._handle_substate_change(
                account_id=account_id,
                epoch=epoch,
                new_status=new_status,
                safety=safety_holder[0],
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
                and await self.startup_buffer_pending(sess)
            )

        async def _on_startup_grace_change(waiting: bool) -> None:
            await self._handle_startup_grace_change(
                account_id=account_id,
                epoch=epoch,
                waiting=waiting,
                safety=safety_holder[0],
            )

        async def _on_kickoff_cooldown_change(info: dict[str, Any] | None) -> None:
            await self._handle_kickoff_cooldown_change(
                account_id=account_id,
                epoch=epoch,
                info=info,
                safety=safety_holder[0],
            )

        cfg = self._get_scheduler_config()
        safety = SafetyRuntime(
            ports=ports,
            account_id=account_id,
            epoch=epoch,
            account_name=account_name,
            sink=self._sink,
            snapshot_store=snapshot_store,
            trajectory_logger=trajectory_logger,
            hud_gate_config=cfg.hud_gate_config,
            config=cfg.safety_config,
            rng=self._rng,
            on_substate_change=_on_substate_change,
            on_startup_grace_change=_on_startup_grace_change,
            on_kickoff_cooldown_change=_on_kickoff_cooldown_change,
            stop_cycle_check=_stop_cycle_check,
            startup_buffer_pending=_pending_buffer,
        )
        safety_holder.append(safety)
        ports.overlay_bar.set_pause_toggle_callback(
            lambda paused: self._platform_bridge.handle_overlay_pause_toggle(
                account_id, epoch, paused
            )
        )
        return safety

    async def _handle_substate_change(
        self,
        *,
        account_id: int,
        epoch: str,
        new_status: str,
        safety: SafetyRuntime,
    ) -> None:
        sess = self._sessions.get(account_id)
        if sess is None or sess.epoch != epoch or sess.run_status == new_status:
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
                    get_factory_progress_store(sess.modular_ctx) is None
                    and sess.factory_progress_store is not None
                ):
                    set_factory_progress_store(
                        sess.modular_ctx, sess.factory_progress_store
                    )
                self._module_registry.notify_human_yield(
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

    async def _handle_startup_grace_change(
        self,
        *,
        account_id: int,
        epoch: str,
        waiting: bool,
        safety: SafetyRuntime,
    ) -> None:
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

    async def _handle_kickoff_cooldown_change(
        self,
        *,
        account_id: int,
        epoch: str,
        info: dict[str, Any] | None,
        safety: SafetyRuntime,
    ) -> None:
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

    # ------------------------------------------------------------------
    # Startup Buffer, Resume Transitions & Circuit Breaker Cleanup
    # ------------------------------------------------------------------

    async def startup_buffer_pending(self, session: RealAccountSession) -> bool:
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

    def prepare_resume_transition(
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
            wake_min, wake_max, wake_at = self._duty_driver.compute_resting_wake_window(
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
                self._get_scheduler_config().resume_delay_s, DEFAULT_RESUME_DELAY_S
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

    async def persist_resume_effects(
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

    async def on_overlay_paused_sync(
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

    async def cleanup_after_circuit_breaker(self, account_id: int) -> None:
        session = self._sessions.pop(account_id, None)
        if session is not None:
            session.stopped = True
            idle_sched = self._snapshot_streamer.build_session_scheduler_snapshot(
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
    # Primary Lifecycle Operations: start / stop / pause / resume
    # ------------------------------------------------------------------

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        self._platform_bridge.set_event_loop(asyncio.get_running_loop())
        async with self._window_lock:
            self._ensure_single_window_exclusivity(account_id)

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
            epoch = self.next_epoch(account_id, now_ms)
            await self._sink.activate_epoch(account_id, epoch)

            if not await self._maybe_bind_platform_ports_or_trip(
                account_id=account_id, epoch=epoch, now_ms=now_ms
            ):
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
                wake_min, wake_max, wake_at = (
                    self._duty_driver.compute_resting_wake_window(
                        hosting_time, now_ms, session=session
                    )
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
                build_safety_runtime=self.build_safety_runtime,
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
                wake_min, wake_max, wake_at = (
                    self._duty_driver.compute_resting_wake_window(
                        hosting_time, now_ms, session=session
                    )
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
                self._get_scheduler_config().startup_delay_s,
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
                    self._start_duty_loop(account_id, epoch),
                    name=f"real-engine-duty-{account_id}",
                )

    def _ensure_single_window_exclusivity(self, account_id: int) -> None:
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

    async def _maybe_bind_platform_ports_or_trip(
        self, *, account_id: int, epoch: str, now_ms: int
    ) -> bool:
        if (
            self._platform_bridge.platform_ports is not None
            or not self._auto_bind_platform_ports
        ):
            return True

        from backend.vision.macos.runtime import (
            MacOSPermissionError,
            MacOSPlatformError,
        )

        try:
            self._platform_bridge.resolve_platform_ports()
            return True
        except (MacOSPermissionError, MacOSPlatformError) as exc:
            self._platform_bridge.release_window_mutex()
            is_perm = isinstance(exc, MacOSPermissionError)
            title = (
                "缺少 macOS 权限，已安全停机"
                if is_perm
                else "macOS 视觉适配层不可用，已安全停机"
            )
            fault_code = "PERMISSION_DENIED" if is_perm else "PLATFORM_UNAVAILABLE"
            await self._sink.trip_circuit_breaker(
                account_id,
                epoch=epoch,
                reason=str(exc),
                fault_code=fault_code,
                stage="preflight",
                module="登录与连接",
                title=title,
                ts=now_ms,
            )
            await self._sink.upsert_wave_log(
                account_id,
                **build_incident_wave_kwargs(
                    epoch=epoch,
                    ts_ms=now_ms,
                    module="登录与连接",
                    title=title,
                    detail=str(exc),
                    fault_code=fault_code,
                ),
            )
            return False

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
                    await self._snapshot_streamer.finalize_and_persist_wave(
                        session,
                        tracker,
                        ended_at_ms=now_ms,
                        outcome_status="stopped",
                        next_state="stopped",
                    )
            await self._sink.clear_scheduling_projection(account_id)
            if session is not None:
                idle_scheduler = (
                    self._snapshot_streamer.build_session_scheduler_snapshot(
                        session, now_ms=now_ms, queue_state_override="idle"
                    )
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
            if session is None or (
                not session.paused and session.run_status != "paused"
            ):
                if session is not None:
                    self._platform_bridge.ensure_display_sleep_guard()
                return
            self._platform_bridge.ensure_display_sleep_guard()
            now_ms = self._now_ms()
            next_status, resting_window = self.prepare_resume_transition(
                session,
                source="web",
                now_ms=now_ms,
            )
            session.wake_event.set()
            await self.persist_resume_effects(
                session,
                source="web",
                now_ms=now_ms,
                next_status=next_status,
                resting_window=resting_window,
            )


__all__ = ["SessionLifecycleManager"]
