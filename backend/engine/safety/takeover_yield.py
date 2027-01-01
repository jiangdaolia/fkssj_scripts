"""启动缓冲、人工退让、手动暂停与前置接管守卫协作者（Spec #330 / #349）。

职责：
1. 管理双向手动暂停/恢复（Web 控制台与桌面悬浮条共享真值源）及人工接管请求标记；
2. 提供运行期零盲点中断检测（急停、手动暂停、锁屏/最小化、窗口消失、宿主托管窗关闭、键鼠活动与失焦）；
3. 执行启动缓冲等待、前台撤手短顺延、窗口尺寸/比例校验与三层前置升级链；
4. 驱动手动暂停、无限静默人工退让、锁屏/最小化挂起与窗口消失 30s 恢复等待状态机，
   并统一分发运行期中断信号。
"""

from __future__ import annotations

import inspect
import math
import random
from typing import Any, Awaitable, Callable, Literal

from backend.engine.protocol import EngineSink
from backend.engine.safety.models import (
    STARTUP_GRACE_OVERLAY_LABEL,
    CircuitBreakerReport,
    ForegroundFailureContext,
    SafetyRuntimeConfig,
    apply_reconnect_jitter,
    log_safety_trajectory,
    run_sync_with_ports,
    sleep_nonblocking_with_ports,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import (
    ForegroundRaiseDiagnostics,
    OperationInterruptedError,
    OverlayState,
    PlatformPorts,
    WindowGeometryValidation,
    validate_window_geometry,
)

TriggerBreakerFn = Callable[..., Awaitable[CircuitBreakerReport]]


class TakeoverYieldGuard:
    """启动缓冲、人工退让、手动暂停与前置窗口接管守卫协作者。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        account_id: int,
        epoch: str,
        account_name: str = "",
        sink: EngineSink | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        config: SafetyRuntimeConfig | None = None,
        rng: random.Random | None = None,
        on_substate_change: Callable[[str], Awaitable[None] | None] | None = None,
        on_startup_grace_change: Callable[[bool], Awaitable[None] | None] | None = None,
        startup_grace_notifier: Callable[[bool], Awaitable[None]] | None = None,
        stop_cycle_check: Callable[[], bool] | None = None,
        startup_buffer_pending: Callable[[], Awaitable[bool]] | None = None,
        trigger_breaker: TriggerBreakerFn | None = None,
        on_pause_requested: Callable[[], None] | None = None,
        on_resume_requested: Callable[[bool], None] | None = None,
        on_stop_requested: Callable[[], None] | None = None,
    ) -> None:
        self.ports = ports
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.account_name = str(account_name)
        self.sink = sink
        self.trajectory_logger = trajectory_logger
        self.config = SafetyRuntimeConfig() if config is None else config
        self.rng = random.Random(42) if rng is None else rng

        self._on_substate_change = on_substate_change
        self._on_startup_grace_change = on_startup_grace_change
        self._startup_grace_notifier = startup_grace_notifier
        self._stop_cycle_check = stop_cycle_check
        self._startup_buffer_pending = startup_buffer_pending
        self._trigger_breaker = trigger_breaker
        self._on_pause_requested = on_pause_requested
        self._on_resume_requested = on_resume_requested
        self._on_stop_requested = on_stop_requested

        self.run_status: str = "running"
        self._paused: bool = False
        self._stopped: bool = False
        self.requires_clean_hud_restart: bool = False
        self._acknowledged_event_ts: float = -math.inf
        self._last_observed_foreground: bool = False
        self.user_takeover_pending: bool = False
        self.last_foreground_failure: ForegroundFailureContext | None = None
        self.last_geometry_failure: WindowGeometryValidation | None = None
        self.yield_metadata: dict[str, Any] = {}
        self.last_yield_reason: str = ""
        self.startup_grace_waiting: bool = False
        self.last_window_raised: bool = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    def set_config(self, config: SafetyRuntimeConfig) -> None:
        self.config = config

    def reset_for_epoch(self, new_epoch: str) -> None:
        self.epoch = str(new_epoch)
        self.requires_clean_hud_restart = True

    def mark_clean_hud_passed(self) -> None:
        self.requires_clean_hud_restart = False

    def mark_circuit_breaker_tripped(self) -> None:
        self.run_status = "error"
        self.yield_metadata = {}

    def is_running_for_overlay(self) -> bool:
        return (not self._paused) and (not self._stopped) and self.run_status == "running"

    def request_stop(self) -> None:
        """请求立即停止当前会话的阻塞等待与值守巡检。"""
        self._stopped = True
        self.yield_metadata = {}
        if self._on_stop_requested is not None:
            self._on_stop_requested()

    def is_window_minimized(self) -> bool:
        geom = self.ports.window.locate_window()
        if geom is not None:
            return geom.w_pt <= 0.0 or geom.h_pt <= 0.0
        is_minimized = getattr(self.ports.window, "is_window_minimized", None)
        return bool(is_minimized and is_minimized())

    # ------------------------------------------------------------------
    # Bidirectional Pause / Resume & Interrupt Detection
    # ------------------------------------------------------------------

    def on_overlay_pause_toggle(self, paused: bool) -> None:
        if paused:
            self.request_pause(source="overlay")
        else:
            self.request_resume(source="overlay")

    def request_pause(self, *, source: str = "web") -> None:
        """从 Web 控制台或桌面悬浮条触发手动暂停；不会随空闲计时自动恢复，且不被人工退让覆盖。"""
        if self._paused:
            return
        self._paused = True
        self.user_takeover_pending = False
        if self._on_pause_requested is not None:
            self._on_pause_requested()
        self.yield_metadata = {}
        self.run_status = "paused"
        self.requires_clean_hud_restart = True
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self.ports.overlay_bar.update(
            OverlayState(
                status="paused",
                label="手动暂停中",
                account_name=self.account_name,
                paused=True,
            )
        )
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="lifecycle",
            action="manual_pause_requested",
            outcome="paused",
            detail=f"手动暂停已激活（来源：{source}）",
            meta={"source": source},
        )

    def request_resume(
        self,
        *,
        source: str = "web",
        skip_next_kickoff_cooldown: bool = True,
    ) -> None:
        """解除手动暂停，标记恢复后必须重走干净 HUD 门禁重开新轮；活跃窗内手动恢复跳过首轮顶号冷却。"""
        if not self._paused:
            return
        self.request_user_takeover()
        self._paused = False
        self.requires_clean_hud_restart = True
        skip_flag = bool(skip_next_kickoff_cooldown)
        if self._on_resume_requested is not None:
            self._on_resume_requested(skip_flag)
        self.ports.overlay_bar.update(
            OverlayState(
                status="running",
                label="准备恢复（待过干净 HUD 门禁）",
                account_name=self.account_name,
                paused=False,
            )
        )
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="lifecycle",
            action="manual_resume_requested",
            outcome="resumed",
            detail=f"手动暂停已解除（来源：{source}），下轮强制重过干净 HUD 门禁",
            meta={
                "source": source,
                "skipNextKickoffCooldown": skip_flag,
            },
        )

    def request_user_takeover(self) -> None:
        self.user_takeover_pending = True

    def cancel_user_takeover(self) -> None:
        self.user_takeover_pending = False

    def acknowledge_non_emergency_interrupt(self) -> None:
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return
        ev = monitor.poll_interrupt()
        if ev is not None and ev.kind != "emergency_stop":
            self._acknowledged_event_ts = max(self._acknowledged_event_ts, float(ev.timestamp_s))
            clear_fn = getattr(monitor, "clear_interrupts", None)
            if callable(clear_fn):
                clear_fn()
        self._last_observed_foreground = monitor.is_foreground_active()

    def _check_interrupt(self, *, executing: bool) -> str | None:
        if self._stopped:
            return "stopped"
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return "emergency_stop"

        poll_snapshot_fn = getattr(monitor, "poll_interrupt_snapshot", None)
        if callable(poll_snapshot_fn):
            ev, screen_locked, window_present, fg_now, geom = poll_snapshot_fn()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                return "manual_pause"
            if screen_locked or (
                ev is not None
                and ev.kind == "screen_locked"
                and ev.timestamp_s > self._acknowledged_event_ts
            ):
                return "screen_locked"
            if geom is not None:
                if geom.w_pt <= 0.0 or geom.h_pt <= 0.0:
                    return "screen_locked"
            elif not window_present:
                is_minimized = getattr(self.ports.window, "is_window_minimized", None)
                if callable(is_minimized) and is_minimized():
                    return "screen_locked"
                return "window_closed"
            if not executing:
                return None
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "hosting_window_closed"
            if self.user_takeover_pending:
                return "takeover_pending"
            if ev is not None and ev.timestamp_s > self._acknowledged_event_ts:
                if ev.kind in ("human_input", "foreground_lost"):
                    return ev.kind
            if self._last_observed_foreground and not fg_now:
                self._last_observed_foreground = False
                return "foreground_lost"
            if fg_now:
                self._last_observed_foreground = True
            return None

        ev = monitor.poll_interrupt()
        if ev is not None and ev.kind == "emergency_stop":
            return "emergency_stop"

        if self._paused or (ev is not None and ev.kind == "manual_pause"):
            return "manual_pause"

        if monitor.is_screen_locked() or (
            ev is not None and ev.kind == "screen_locked" and ev.timestamp_s > self._acknowledged_event_ts
        ):
            return "screen_locked"

        geom = self.ports.window.locate_window()
        if geom is not None:
            if geom.w_pt <= 0.0 or geom.h_pt <= 0.0:
                return "screen_locked"
        else:
            is_minimized = getattr(self.ports.window, "is_window_minimized", None)
            if callable(is_minimized) and is_minimized():
                return "screen_locked"
            return "window_closed"

        if not monitor.is_window_present():
            return "window_closed"

        if not executing:
            return None

        if self._stop_cycle_check is not None and self._stop_cycle_check():
            return "hosting_window_closed"

        if self.user_takeover_pending:
            return "takeover_pending"

        if ev is not None and ev.timestamp_s > self._acknowledged_event_ts:
            if ev.kind in ("human_input", "foreground_lost"):
                return ev.kind

        fg_now = monitor.is_foreground_active()
        if self._last_observed_foreground and not fg_now:
            self._last_observed_foreground = False
            return "foreground_lost"
        if fg_now:
            self._last_observed_foreground = True

        return None

    def check_interrupt(self) -> str | None:
        """检查巡检原子步骤与等待切片的中断。"""
        return self._check_interrupt(executing=True)

    # ------------------------------------------------------------------
    # Startup Grace & Foreground Takeover
    # ------------------------------------------------------------------

    async def _record_degraded_foreground_raise(
        self,
        diag: ForegroundRaiseDiagnostics | None,
        *,
        attempt_idx: int,
        max_attempts: int,
    ) -> None:
        if diag is None:
            return
        hit_layer = diag.hit_layer
        if hit_layer not in ("layer2_system_activate", "layer3_titlebar_click"):
            return
        diag_dict = diag.to_dict()
        meta: dict[str, Any] = {
            **diag_dict,
            "attempt": attempt_idx,
            "maxAttempts": max_attempts,
        }
        prefix = "经短退避复试后，" if attempt_idx > 1 else ""
        if hit_layer == "layer2_system_activate":
            title = "已通过系统级激活前置游戏窗口"
            desc = f"{prefix}已自动将《疯狂水世界》切至前台，继续执行本轮巡检。"
        else:
            title = "已通过标题栏安全激活前置游戏窗口"
            desc = f"{prefix}已通过安全标题栏点击将《疯狂水世界》切至前台，继续执行本轮巡检。"

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="takeover_foreground",
            action="raise_window_degraded",
            outcome="succeeded",
            detail=desc,
            meta=meta,
        )
        if self.sink is not None:
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=self.ports.clock.now_ms(),
                module="登录与连接",
                status="info",
                title=title,
                desc=desc,
                meta=meta,
            )

    async def notify_startup_grace_change(self, waiting: bool) -> None:
        """更新启动缓冲撤手顺延等待状态，并推送至宿主回调或悬浮状态条。"""
        self.startup_grace_waiting = bool(waiting)
        if self._on_startup_grace_change is not None:
            maybe = self._on_startup_grace_change(self.startup_grace_waiting)
            if inspect.isawaitable(maybe):
                await maybe
            return
        if self.startup_grace_waiting:
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label=STARTUP_GRACE_OVERLAY_LABEL,
                    account_name=self.account_name,
                    paused=False,
                )
            )
        elif self.is_running_for_overlay():
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label="运行中",
                    account_name=self.account_name,
                    paused=False,
                )
            )

    async def _emit_startup_grace_change(self, waiting: bool) -> None:
        if self._startup_grace_notifier is not None:
            await self._startup_grace_notifier(waiting)
            return
        await self.notify_startup_grace_change(waiting)

    async def _wait_startup_foreground_grace(
        self,
        *,
        now_s: float,
        hands_off_idle_s: float,
    ) -> str | None:
        """启动缓冲到期且游戏已在前台无遮挡、但近 3s 内仍有键鼠活动时，原地短顺延等待用户撤手。"""
        max_grace_s = max(0.0, float(self.config.startup_foreground_grace_max_s))
        if max_grace_s <= 0.0:
            return "startup_human_active"

        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        grace_started_s = now_s
        initial_idle_s = monitor.seconds_since_last_human_input(now_s)
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="takeover_foreground",
            action="startup_grace_wait_start",
            outcome="waiting",
            detail=(
                f"启动缓冲到期时游戏已在前台且近 {initial_idle_s:.1f}s 有键鼠活动，"
                f"原地顺延等待撤手满 {hands_off_idle_s:g}s（上限 {max_grace_s:g}s）"
            ),
            meta={
                "idleSec": round(initial_idle_s, 3),
                "handsOffIdleSec": hands_off_idle_s,
                "maxGraceSec": max_grace_s,
            },
        )

        grace_cleared = False
        await self._emit_startup_grace_change(True)
        try:
            while True:
                pending = self._check_interrupt(executing=False)
                if pending is not None:
                    return pending
                if self._stop_cycle_check is not None and self._stop_cycle_check():
                    return "stopped"

                cur_geom = await run_sync_with_ports(self.ports, self.ports.window.locate_window)
                pending = self._check_interrupt(executing=False)
                if pending is not None:
                    return pending
                if self._stop_cycle_check is not None and self._stop_cycle_check():
                    return "stopped"
                if cur_geom is None:
                    return "window_closed"
                geom_invalid = self.validate_takeover_geometry(cur_geom)
                if geom_invalid is not None:
                    return geom_invalid
                if not (monitor.is_foreground_active() and not bool(cur_geom.z_occluded_by)):
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="takeover_foreground",
                        action="startup_grace_aborted_foreground_lost",
                        outcome="yielding",
                        detail="启动缓冲撤手顺延期间切离游戏前台或窗口被遮挡，立即转入常规人工退让",
                        meta={"occluders": list(cur_geom.z_occluded_by)},
                    )
                    return "foreground_lost"

                cur_now_s = clock.monotonic()
                cur_idle_s = monitor.seconds_since_last_human_input(cur_now_s)
                if cur_idle_s + 1e-9 >= hands_off_idle_s:
                    grace_cleared = True
                    await self._emit_startup_grace_change(False)
                    self.acknowledge_non_emergency_interrupt()
                    self.last_window_raised = True
                    self._last_observed_foreground = True
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="takeover_foreground",
                        action="startup_grace_succeeded",
                        outcome="succeeded",
                        detail=(
                            f"启动缓冲顺延 {cur_now_s - grace_started_s:.2f}s 后已连续撤手满 "
                            f"{hands_off_idle_s:g}s，直接短路接管"
                        ),
                        meta={
                            "graceElapsedSec": round(cur_now_s - grace_started_s, 3),
                            "idleSec": round(cur_idle_s, 3),
                        },
                    )
                    return self.check_interrupt()

                elapsed_s = cur_now_s - grace_started_s
                if elapsed_s + 1e-9 >= max_grace_s:
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="takeover_foreground",
                        action="startup_grace_timeout",
                        outcome="yielding",
                        detail=(
                            f"启动缓冲顺延已达上限 {max_grace_s:g}s 仍未连续撤手满 "
                            f"{hands_off_idle_s:g}s，转入常规人工退让"
                        ),
                        meta={
                            "graceElapsedSec": round(elapsed_s, 3),
                            "idleSec": round(cur_idle_s, 3),
                        },
                    )
                    return "startup_human_active"

                step = min(self.config.poll_slice_s, max(0.0, max_grace_s - elapsed_s))
                if step <= 1e-9:
                    return "startup_human_active"
                await sleep_nonblocking_with_ports(
                    self.ports,
                    step,
                    interrupt_check=None,
                    slice_s=self.config.poll_slice_s,
                )
        finally:
            self.startup_grace_waiting = False
            if not grace_cleared:
                await self._emit_startup_grace_change(False)

    def validate_takeover_geometry(self, geom: Any) -> str | None:
        """校验窗口尺寸与比例；越界时记录诊断上下文并返回 `window_geometry_invalid`。"""
        validation = validate_window_geometry(geom)
        if not validation.valid:
            self.last_geometry_failure = validation
            return "window_geometry_invalid"
        return None

    async def prepare_takeover(self) -> str | None:
        """在 HUD 门禁前确认本轮接管授权：支持已前台短路、前台撤手短顺延、0.8s 可中断短退避复试与人工输入优先。"""
        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        while True:
            pending = self._check_interrupt(executing=False)
            if pending is not None:
                return pending
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "stopped"
            if self._startup_buffer_pending is None or not await self._startup_buffer_pending():
                break
            await sleep_nonblocking_with_ports(
                self.ports,
                self.config.poll_slice_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

        user_initiated = self.user_takeover_pending
        self.user_takeover_pending = False
        self.last_window_raised = False
        self.last_foreground_failure = None
        self.last_geometry_failure = None

        geom = await run_sync_with_ports(self.ports, self.ports.window.locate_window)
        pending = self._check_interrupt(executing=False)
        if pending is not None:
            return pending
        if self._stop_cycle_check is not None and self._stop_cycle_check():
            return "stopped"
        if geom is None:
            return "window_closed"
        geom_invalid = self.validate_takeover_geometry(geom)
        if geom_invalid is not None:
            return geom_invalid

        now_s = clock.monotonic()
        hands_off_idle_s = max(0.0, float(self.config.startup_hands_off_idle_s))
        fg_active = monitor.is_foreground_active() and not bool(geom.z_occluded_by)
        if fg_active:
            if user_initiated:
                idle_s = monitor.seconds_since_last_human_input(now_s)
                if idle_s < hands_off_idle_s:
                    return await self._wait_startup_foreground_grace(
                        now_s=now_s,
                        hands_off_idle_s=hands_off_idle_s,
                    )
            else:
                event = monitor.poll_interrupt()
                if (
                    event is not None
                    and event.kind == "human_input"
                    and event.timestamp_s > self._acknowledged_event_ts
                ):
                    idle_s = monitor.seconds_since_last_human_input(now_s)
                    if not math.isfinite(idle_s):
                        idle_s = max(0.0, now_s - float(event.timestamp_s))
                    if idle_s < max(0.0, float(self.config.foreground_idle_resume_s)):
                        return "human_input"
            # 已前台无遮挡：零 raise_window 调用短路成功
            self.acknowledge_non_emergency_interrupt()
            self.last_window_raised = True
            self._last_observed_foreground = True
            return self.check_interrupt()

        idle_s = monitor.seconds_since_last_human_input(now_s)
        if user_initiated and idle_s < hands_off_idle_s:
            return "startup_human_active"
        if not user_initiated and idle_s < self.config.background_idle_threshold_s:
            return "wake_background_not_idle"

        self.acknowledge_non_emergency_interrupt()
        takeover_started_s = clock.monotonic()

        def _takeover_interrupt_check() -> str | None:
            pending_inner = self._check_interrupt(executing=False)
            if pending_inner is not None:
                return pending_inner
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "stopped"
            ev = monitor.poll_interrupt()
            if (
                ev is not None
                and ev.kind == "human_input"
                and ev.timestamp_s >= takeover_started_s
            ):
                return "human_input"
            now_cur = clock.monotonic()
            idle_cur = monitor.seconds_since_last_human_input(now_cur)
            if math.isfinite(idle_cur) and (now_cur - idle_cur) >= takeover_started_s - 1e-6:
                return "human_input"
            return None

        max_attempts = max(1, int(self.config.max_foreground_attempts))
        attempt_records: list[dict[str, Any]] = []
        latest_frontmost_app: str | None = monitor.get_frontmost_app_name()
        latest_occluders: list[str] = list(geom.z_occluded_by)
        latest_titlebar_point_pt: tuple[float, float] | None = None
        latest_titlebar_occluders: list[str] = []
        latest_hit_layer: str = "failed"

        bound_interrupt_check = False
        try:
            self.ports.window.set_interrupt_check(_takeover_interrupt_check)
            bound_interrupt_check = True
        except AttributeError:
            bound_interrupt_check = False
        try:
            for attempt_idx in range(1, max_attempts + 1):
                interrupted = _takeover_interrupt_check()
                if interrupted is not None:
                    return interrupted

                cur_geom = (
                    geom
                    if attempt_idx == 1
                    else await run_sync_with_ports(self.ports, self.ports.window.locate_window)
                )
                if cur_geom is None:
                    return "window_closed"
                geom_invalid = self.validate_takeover_geometry(cur_geom)
                if geom_invalid is not None:
                    return geom_invalid

                try:
                    raise_ok = bool(
                        await run_sync_with_ports(
                            self.ports, self.ports.window.raise_window, cur_geom
                        )
                    )
                except OperationInterruptedError as exc:
                    return exc.signal_kind

                try:
                    diag = self.ports.window.last_raise_diagnostics
                except AttributeError:
                    diag = None
                interrupted = _takeover_interrupt_check()
                if interrupted is not None:
                    return interrupted
                if diag is not None and diag.aborted_by:
                    return str(diag.aborted_by)

                after_geom = await run_sync_with_ports(
                    self.ports, self.ports.window.locate_window
                )
                if after_geom is None:
                    return "window_closed"
                geom_invalid_after = self.validate_takeover_geometry(after_geom)
                if geom_invalid_after is not None:
                    return geom_invalid_after
                fg_after = monitor.is_foreground_active() and not bool(after_geom.z_occluded_by)
                if fg_after:
                    self.acknowledge_non_emergency_interrupt()
                    self.last_window_raised = True
                    self._last_observed_foreground = True
                    await self._record_degraded_foreground_raise(
                        diag,
                        attempt_idx=attempt_idx,
                        max_attempts=max_attempts,
                    )
                    return self.check_interrupt()

                front_app = monitor.get_frontmost_app_name()
                if not front_app and diag is not None:
                    front_app = diag.frontmost_app
                if front_app:
                    latest_frontmost_app = front_app

                merged_occluders: list[str] = []
                if diag is not None:
                    for occ in diag.occluders:
                        occ_str = str(occ)
                        if occ_str not in merged_occluders:
                            merged_occluders.append(occ_str)
                for occ in after_geom.z_occluded_by:
                    occ_str = str(occ)
                    if occ_str not in merged_occluders:
                        merged_occluders.append(occ_str)
                latest_occluders = merged_occluders

                if isinstance(diag, ForegroundRaiseDiagnostics):
                    diag_dict = dict(diag.to_dict())
                    latest_hit_layer = diag.hit_layer
                    if diag.titlebar_point_pt is not None:
                        latest_titlebar_point_pt = diag.titlebar_point_pt
                    latest_titlebar_occluders = list(diag.titlebar_occluders)
                    entry: dict[str, Any] = {
                        **diag_dict,
                        "attempt": attempt_idx,
                        "raiseReturned": raise_ok,
                        "foregroundActiveAfter": fg_after,
                    }
                    if not entry.get("frontmostApp") and front_app:
                        entry["frontmostApp"] = front_app
                    if not entry.get("occluders") and merged_occluders:
                        entry["occluders"] = list(merged_occluders)
                else:
                    entry = {
                        "attempt": attempt_idx,
                        "succeeded": False,
                        "hitLayer": "failed",
                        "raiseReturned": raise_ok,
                        "foregroundActiveAfter": fg_after,
                        "frontmostApp": front_app,
                        "occluders": list(merged_occluders),
                    }
                attempt_records.append(entry)

                if attempt_idx < max_attempts:
                    backoff_s = apply_reconnect_jitter(
                        max(0.0, float(self.config.foreground_retry_backoff_s)),
                        jitter_ratio=self.config.reconnect_jitter_ratio,
                        rng=self.rng,
                    )
                    if backoff_s > 0.0:
                        try:
                            await sleep_nonblocking_with_ports(
                                self.ports,
                                backoff_s,
                                interrupt_check=_takeover_interrupt_check,
                                slice_s=self.config.poll_slice_s,
                            )
                        except OperationInterruptedError as exc:
                            return exc.signal_kind

            interrupted = _takeover_interrupt_check()
            if interrupted is not None:
                return interrupted
        finally:
            if bound_interrupt_check:
                self.ports.window.set_interrupt_check(None)

        self.last_foreground_failure = ForegroundFailureContext(
            attempts=tuple(attempt_records),
            max_attempts=max_attempts,
            hit_layer=latest_hit_layer,
            frontmost_app=latest_frontmost_app,
            occluders=tuple(latest_occluders),
            titlebar_point_pt=latest_titlebar_point_pt,
            titlebar_occluders=tuple(latest_titlebar_occluders),
        )
        return "window_foreground_failed"

    def _describe_yield(self, source: str, stage: str) -> dict[str, Any]:
        reason = {
            "human_input": "检测到键鼠活动",
            "foreground_lost": "窗口失焦",
            "startup_human_active": "启动缓冲结束时本机键鼠活跃",
            "wake_background_not_idle": (
                f"唤醒时游戏在后台且未静默满 {self.config.background_idle_threshold_s:g}s"
            ),
        }[source]
        app = None
        if source in ("foreground_lost", "wake_background_not_idle"):
            app = self.ports.activity_monitor.get_frontmost_app_name()
        if app and source == "foreground_lost":
            reason = f"{reason}（{app}）"
        return {
            "yieldSource": source,
            "yieldReason": reason,
            "yieldForegroundApp": app,
            "stage": stage,
        }

    async def publish_substate_if_connected(self, run_status: str) -> None:
        """若挂载了 EngineSink 且状态仓已有角色快照，保留模块数据同步刷新运行子态。"""
        prev_status = self.run_status
        self.run_status = run_status
        if run_status != "yielding":
            self.yield_metadata = {}
        if self._on_substate_change is not None:
            if prev_status == run_status:
                return
            maybe = self._on_substate_change(run_status)
            if inspect.isawaitable(maybe):
                await maybe
            return
        if self.sink is None:
            return
        snap = self.sink.store.get_runtime_snapshot(self.account_id)
        if snap is None:
            return
        await self.sink.push_snapshot(
            self.account_id,
            epoch=self.epoch,
            online=True,
            run_status=run_status,
            runtime_metadata=self.yield_metadata,
            role_card=snap.get("roleCard") or {},
            role_entities=snap.get("roleEntities"),
            modules=snap.get("modules") or {},
            chat_state=snap.get("chatState") or {},
            updated_at=self.ports.clock.now_ms(),
        )

    # ------------------------------------------------------------------
    # Wait Loops: Pause / Human Yield / Screen Lock / Window Lost
    # ------------------------------------------------------------------

    async def wait_while_paused(self) -> bool:
        """保持手动暂停等待直至收到 Web 或悬浮条显式 resume（完全免疫空闲计时与人类键鼠覆盖）。

        返回 True 表示已恢复；返回 False 表示期间收到了全局急停热键或停止指令。
        """
        self._paused = True
        self.requires_clean_hud_restart = True
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        await self.publish_substate_if_connected("paused")
        self.ports.overlay_bar.update(
            OverlayState(
                status="paused",
                label="手动暂停中",
                account_name=self.account_name,
                paused=True,
            )
        )

        while self._paused:
            if self._stopped:
                return False
            if self.ports.activity_monitor.is_emergency_stopped():
                return False
            ev = self.ports.activity_monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return False
            # 手动暂停期间即使收到人类键鼠活动也绝不改写为 yielding，严格维持 paused
            await sleep_nonblocking_with_ports(
                self.ports,
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

        self.requires_clean_hud_restart = True
        self.acknowledge_non_emergency_interrupt()
        return True

    async def wait_while_yielding(
        self, *, source: str = "human_input", stage: str = "human_yield"
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped", "window_closed"]:
        """进入无限静默人工退让（绝不反抢焦点）：后台空闲 60s 或游戏前台空闲 15s 后自动恢复。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self.requires_clean_hud_restart = True
        metadata = self._describe_yield(source, stage)
        self.yield_metadata = metadata
        self.last_yield_reason = str(metadata.get("yieldReason") or "")
        await self.publish_substate_if_connected("yielding")
        self.ports.overlay_bar.update(
            OverlayState(
                status="yielding",
                label="人工退让中（静默等待空闲）",
                account_name=self.account_name,
                paused=False,
            )
        )
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action="enter_yielding",
            outcome="yielding",
            detail=metadata["yieldReason"],
            meta=metadata,
        )

        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        yield_entered_s = clock.monotonic()
        foreground_since_s: float | None = (
            yield_entered_s if monitor.is_foreground_active() else None
        )

        while True:
            if self._stopped:
                return "stopped"
            if monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused"

            if self._stop_cycle_check is not None and self._stop_cycle_check():
                self.yield_metadata = {}
                return "stopped"
            if self.user_takeover_pending:
                return "resumed"
            blocked = monitor.is_screen_locked() or self.is_window_minimized()
            if not blocked and not monitor.is_window_present():
                return "window_closed"

            now_s = clock.monotonic()
            fg_active = monitor.is_foreground_active()
            if fg_active and not blocked:
                if foreground_since_s is None:
                    foreground_since_s = now_s
            else:
                foreground_since_s = None

            if not blocked:
                raw_idle_s = monitor.seconds_since_last_human_input(now_s)
                if fg_active:
                    anchor_s = max(yield_entered_s, foreground_since_s or yield_entered_s)
                    effective_idle_s = min(raw_idle_s, max(0.0, now_s - anchor_s))
                    if effective_idle_s >= self.config.foreground_idle_resume_s:
                        self.acknowledge_non_emergency_interrupt()
                        log_safety_trajectory(
                            self.trajectory_logger,
                            account_id=self.account_id,
                            epoch=self.epoch,
                            stage="human_yield",
                            action="resume_from_yielding",
                            outcome="resumed",
                            detail=f"用户切回游戏前台且静默空闲 {effective_idle_s:.1f}s，准备重走干净 HUD 门禁",
                        )
                        return "resumed"
                else:
                    effective_idle_s = min(raw_idle_s, max(0.0, now_s - yield_entered_s))
                    if effective_idle_s >= self.config.background_idle_threshold_s:
                        self.acknowledge_non_emergency_interrupt()
                        log_safety_trajectory(
                            self.trajectory_logger,
                            account_id=self.account_id,
                            epoch=self.epoch,
                            stage="human_yield",
                            action="resume_from_yielding",
                            outcome="resumed",
                            detail=f"本机静默空闲 {effective_idle_s:.1f}s，准备重走干净 HUD 门禁",
                        )
                        return "resumed"

            await sleep_nonblocking_with_ports(
                self.ports,
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

    async def wait_while_screen_locked_or_minimized(
        self,
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped"]:
        """系统锁屏或窗口最小化期间静默挂起等待，不计入窗口消失超时、不报错、不熔断。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self.requires_clean_hud_restart = True
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="window_guard",
            action="suspend_locked_or_minimized",
            outcome="waiting",
            detail="检测到系统锁屏或游戏窗口最小化，静默挂起等待恢复",
        )
        monitor = self.ports.activity_monitor

        while True:
            if self._stopped:
                return "stopped"
            if monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused"

            if not monitor.is_screen_locked() and not self.is_window_minimized():
                self.acknowledge_non_emergency_interrupt()
                log_safety_trajectory(
                    self.trajectory_logger,
                    account_id=self.account_id,
                    epoch=self.epoch,
                    stage="window_guard",
                    action="resume_from_lock_or_minimized",
                    outcome="resumed",
                    detail="系统已解锁且窗口恢复可见，准备重走干净 HUD 门禁",
                )
                return "resumed"

            await sleep_nonblocking_with_ports(
                self.ports,
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

    async def _invoke_breaker(self, **kwargs: Any) -> CircuitBreakerReport:
        if self._trigger_breaker is None:
            raise RuntimeError("TakeoverYieldGuard 未注入 trigger_breaker 回调，无法触发安全熔断")
        return await self._trigger_breaker(**kwargs)

    async def wait_for_window_recovery(
        self,
    ) -> tuple[
        Literal["recovered", "paused", "emergency_stop", "circuit_breaker", "stopped"],
        CircuitBreakerReport | None,
    ]:
        """窗口消失恢复守卫：30 秒内重现则恢复；超过 30 秒触发安全熔断与本地通知（锁屏期间暂停计时）。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self.requires_clean_hud_restart = True
        monitor = self.ports.activity_monitor
        lost_elapsed_s = 0.0

        while True:
            if self._stopped:
                return "stopped", None
            if monitor.is_emergency_stopped():
                return "emergency_stop", None
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop", None
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused", None

            # 锁屏或窗口最小化属于正常挂起，不计入窗口消失超时
            if monitor.is_screen_locked() or self.is_window_minimized():
                lock_res = await self.wait_while_screen_locked_or_minimized()
                if lock_res != "resumed":
                    return lock_res, None
                continue

            if monitor.is_window_present() and self.ports.window.locate_window() is not None:
                self.acknowledge_non_emergency_interrupt()
                log_safety_trajectory(
                    self.trajectory_logger,
                    account_id=self.account_id,
                    epoch=self.epoch,
                    stage="window_guard",
                    action="window_recovered",
                    outcome="recovered",
                    detail=f"游戏窗口在 {lost_elapsed_s:.1f}s 后重新出现，恢复门禁检查",
                )
                return "recovered", None

            if lost_elapsed_s >= self.config.window_lost_timeout_s:
                breaker = await self._invoke_breaker(
                    fault_code=FaultCode.WINDOW_LOST_TIMEOUT,
                    reason=(
                        f"游戏窗口彻底消失已超过 {self.config.window_lost_timeout_s:.0f} 秒，"
                        "已触发安全熔断保护性停机"
                    ),
                    stage="window_guard",
                    frame_bgr=None,
                )
                return "circuit_breaker", breaker

            step = min(
                self.config.wait_poll_step_s,
                max(0.05, self.config.window_lost_timeout_s - lost_elapsed_s),
            )
            slept = await sleep_nonblocking_with_ports(
                self.ports,
                step,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )
            lost_elapsed_s += slept

    # ------------------------------------------------------------------
    # Interrupt Signal Dispatcher
    # ------------------------------------------------------------------

    async def handle_interrupt_signal(
        self,
        signal_kind: str,
        *,
        stage: str,
    ) -> tuple[
        Literal["restart", "circuit_breaker", "stopped"],
        CircuitBreakerReport | None,
        str,
    ]:
        """处理运行期中断信号；返回动作、可选熔断回执及计数字段类别。"""
        if signal_kind == "stopped" or self._stopped:
            if self.ports.window.is_streaming():
                self.ports.window.stop_stream()
            return "stopped", None, "stopped"

        if signal_kind == "hosting_window_closed":
            self.requires_clean_hud_restart = True
            if self.ports.window.is_streaming():
                self.ports.window.stop_stream()
            return "stopped", None, "hosting_window"

        if signal_kind == "emergency_stop":
            breaker = await self._invoke_breaker(
                fault_code=FaultCode.EMERGENCY_STOP,
                reason="检测到全局急停热键（Ctrl+Shift+Q），已原地零额外点击中断并保护性停机",
                stage=stage,
                title="已触发全局急停，保护性停机",
            )
            return "circuit_breaker", breaker, "emergency"

        if signal_kind == "manual_pause":
            if self.user_takeover_pending and not self._paused:
                return "restart", None, "pause"
            resumed = await self.wait_while_paused()
            if self._stopped:
                return "stopped", None, "stopped"
            if not resumed:
                breaker = await self._invoke_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="手动暂停期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            return "restart", None, "pause"

        if signal_kind == "screen_locked":
            outcome = await self.wait_while_screen_locked_or_minimized()
            if outcome == "stopped":
                return "stopped", None, "stopped"
            if outcome == "emergency_stop":
                breaker = await self._invoke_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="锁屏挂起期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            if outcome == "paused":
                return await self.handle_interrupt_signal("manual_pause", stage=stage)
            return "restart", None, "lock"

        if signal_kind == "window_closed":
            win_outcome, breaker = await self.wait_for_window_recovery()
            if win_outcome == "stopped":
                return "stopped", None, "stopped"
            if win_outcome == "circuit_breaker":
                return "circuit_breaker", breaker, "window_lost"
            if win_outcome == "emergency_stop":
                return await self.handle_interrupt_signal("emergency_stop", stage=stage)
            if win_outcome == "paused":
                return await self.handle_interrupt_signal("manual_pause", stage=stage)
            return "restart", None, "window"

        if signal_kind == "window_foreground_failed":
            failure_ctx = self.last_foreground_failure
            failure_meta = failure_ctx.to_meta() if failure_ctx is not None else {}
            front_app = (
                (failure_ctx.frontmost_app if failure_ctx is not None else None)
                or self.ports.activity_monitor.get_frontmost_app_name()
            )
            if front_app:
                reason = (
                    f"无法将《疯狂水世界》切至前台（当前前台：{front_app}），已保护性停机。"
                    "请检查是否处于全屏空间，切回《疯狂水世界》窗口后再重新启动。"
                )
            else:
                reason = (
                    "无法将《疯狂水世界》切至前台，已保护性停机。"
                    "请检查是否处于全屏空间，切回《疯狂水世界》窗口后再重新启动。"
                )
            breaker = await self._invoke_breaker(
                fault_code=FaultCode.WINDOW_FOREGROUND_FAILED,
                title="无法自动前置游戏窗口，已触发安全熔断",
                reason=reason,
                stage="takeover_foreground",
                frame_bgr=None,
                meta=failure_meta or None,
                overlay_label="安全熔断：无法前置窗口",
            )
            return "circuit_breaker", breaker, "window_foreground"

        if signal_kind == "window_geometry_invalid":
            geom_failure = self.last_geometry_failure
            reason = (
                geom_failure.message
                if geom_failure is not None and geom_failure.message
                else (
                    "当前《疯狂水世界》窗口尺寸过小或比例异常，已保护性停机。"
                    "请将小游戏窗口拉大或恢复正常 9:16 比例后重新启动。"
                )
            )
            breaker = await self._invoke_breaker(
                fault_code=FaultCode.WINDOW_GEOMETRY_INVALID,
                title="游戏窗口尺寸异常，已触发安全熔断",
                reason=reason,
                stage=stage if stage != "pre_cycle" else "takeover_geometry",
                frame_bgr=None,
                meta=(geom_failure.to_meta() if geom_failure is not None else None),
                overlay_label="安全熔断：窗口尺寸异常",
            )
            return "circuit_breaker", breaker, "window_geometry"

        if signal_kind in (
            "human_input",
            "foreground_lost",
            "startup_human_active",
            "wake_background_not_idle",
        ):
            outcome = await self.wait_while_yielding(source=signal_kind, stage=stage)
            if outcome == "stopped":
                return "stopped", None, "stopped"
            if outcome == "emergency_stop":
                breaker = await self._invoke_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="人工退让期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            if outcome == "paused":
                return await self.handle_interrupt_signal("manual_pause", stage=stage)
            await self.publish_substate_if_connected("running")
            if outcome == "window_closed":
                return await self.handle_interrupt_signal("window_closed", stage=stage)
            return "restart", None, "yield"

        return "restart", None, "other"
