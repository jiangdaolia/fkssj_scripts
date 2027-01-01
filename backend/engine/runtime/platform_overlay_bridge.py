"""平台资源与桌面悬浮条桥接协作者（Spec #330 / #348）。

职责：
1. 管理窗口/输入/截屏/OCR 六端口 `PlatformPorts` 的延迟装配、时钟解析与统一释放；
2. 负责跨进程窗口互斥锁（`WindowLockProbe`）与 macOS 防熄屏守护（`DisplaySleepGuard`）的获取、自愈与释放；
3. 负责桌面无焦点悬浮状态条状态格式化、签名去重重绘与隐藏重置；
4. 承接悬浮状态条「暂停 / 继续」跨线程回调，通过事件循环安全投递并触发异步快照/事件同步。
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Awaitable, Callable

from backend.engine.core import WindowLockHandle, WindowLockProbe
from backend.engine.display_sleep_guard import (
    DisplaySleepGuard,
    MacOSDisplaySleepGuard,
)
from backend.engine.runtime.session import (
    RealAccountSession,
    RealSchedulerConfig,
    default_clock_ms,
    default_platform_ports_factory,
    set_session_startup_buffer,
)
from backend.vision.macos.overlay_bar import format_overlay_scheduler_label
from backend.vision.ports import OverlayState, PlatformPorts

PrepareResumeFn = Callable[
    [RealAccountSession, str, int],
    tuple[str, tuple[int, int, int] | None],
]


class PlatformOverlayBridge:
    """平台资源生命周期与桌面无焦点悬浮条状态桥接协作者。"""

    def __init__(
        self,
        *,
        engine_type: str,
        clock: Callable[[], int] | None = None,
        platform_ports: PlatformPorts | None = None,
        platform_ports_factory: Callable[[], PlatformPorts] | None = None,
        get_scheduler_config: Callable[[], RealSchedulerConfig] | None = None,
        window_lock_probe: WindowLockProbe | None = None,
        display_sleep_guard: DisplaySleepGuard | None = None,
        get_session: Callable[[int], RealAccountSession | None] | None = None,
        has_active_sessions: Callable[[], bool] | None = None,
        prepare_resume_transition: Callable[..., tuple[str, tuple[int, int, int] | None]] | None = None,
        on_overlay_paused: Callable[[RealAccountSession, int], Awaitable[None]] | None = None,
        persist_resume_effects: Callable[..., Awaitable[None]] | None = None,
    ) -> None:
        self._engine_type = str(engine_type or "wechat_vision")
        self._explicit_clock = clock
        self._platform_ports: PlatformPorts | None = platform_ports
        self._platform_ports_injected: bool = platform_ports is not None
        self._platform_ports_factory: Callable[[], PlatformPorts] = (
            default_platform_ports_factory
            if platform_ports_factory is None
            else platform_ports_factory
        )
        self._get_scheduler_config = (
            (lambda: RealSchedulerConfig())
            if get_scheduler_config is None
            else get_scheduler_config
        )
        self._window_lock_probe = window_lock_probe
        self._active_window_lock_handle: WindowLockHandle | None = None
        self._display_sleep_guard: DisplaySleepGuard | None = display_sleep_guard
        self._display_sleep_guard_injected: bool = display_sleep_guard is not None

        self._get_session = get_session
        self._has_active_sessions = has_active_sessions
        self._prepare_resume_transition = prepare_resume_transition
        self._on_overlay_paused = on_overlay_paused
        self._persist_resume_effects = persist_resume_effects

        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._aux_tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------
    # Platform Ports & Clock
    # ------------------------------------------------------------------

    @property
    def platform_ports(self) -> PlatformPorts | None:
        return self._platform_ports

    @platform_ports.setter
    def platform_ports(self, ports: PlatformPorts | None) -> None:
        self._platform_ports = ports

    @property
    def platform_ports_injected(self) -> bool:
        return self._platform_ports_injected

    @property
    def platform_ports_factory(self) -> Callable[[], PlatformPorts]:
        return self._platform_ports_factory

    @platform_ports_factory.setter
    def platform_ports_factory(self, factory: Callable[[], PlatformPorts]) -> None:
        self._platform_ports_factory = factory

    @property
    def active_window_lock_handle(self) -> WindowLockHandle | None:
        return self._active_window_lock_handle

    @property
    def display_sleep_guard(self) -> DisplaySleepGuard | None:
        return self._display_sleep_guard

    @property
    def event_loop(self) -> asyncio.AbstractEventLoop | None:
        return self._event_loop

    def set_event_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._event_loop = loop

    def resolve_platform_ports(self) -> PlatformPorts:
        """延迟装配并缓存六端口 PlatformPorts；显式注入时直接返回注入实例。"""
        if self._platform_ports is None:
            self._platform_ports = self._platform_ports_factory()
        return self._platform_ports

    def now_ms(self) -> int:
        if self._explicit_clock is not None:
            return int(self._explicit_clock())
        if self._platform_ports is not None:
            return int(self._platform_ports.clock.now_ms())
        return default_clock_ms()

    def is_virtual_clock(self) -> bool:
        return self._explicit_clock is not None or (
            self._platform_ports is not None
            and bool(getattr(self._platform_ports.clock, "is_virtual", False))
        )

    def buffer_delay(self, configured: float | None, default_s: float) -> float:
        if configured is not None:
            return max(0.0, configured)
        ports = self._platform_ports
        return (
            default_s
            if ports is not None and not getattr(ports.clock, "is_virtual", False)
            else 0.0
        )

    def stop_stream_if_streaming(self) -> None:
        ports = self._platform_ports
        if ports is not None and ports.window.is_streaming():
            ports.window.stop_stream()

    def bind_session_platform_ports(
        self,
        session: RealAccountSession,
        *,
        in_window: bool,
        build_safety_runtime: Callable[..., Any],
    ) -> None:
        """会话冷启动时完成悬浮条主线程派发器、急停复位、安全运行态装配、键鼠监听启动与窗口附着。"""
        ports = self._platform_ports
        if ports is None:
            return
        if (
            self._event_loop is not None
            and threading.current_thread() is threading.main_thread()
            and hasattr(ports.overlay_bar, "set_main_thread_dispatcher")
        ):
            ports.overlay_bar.set_main_thread_dispatcher(
                self._event_loop.call_soon_threadsafe
            )
        ports.activity_monitor.reset_emergency_stop()
        session.safety = build_safety_runtime(
            ports=ports,
            account_id=session.account_id,
            epoch=session.epoch,
            account_name=session.account_name,
        )
        session.safety.run_status = session.run_status
        if in_window:
            session.safety.request_user_takeover()
        ports.activity_monitor.start()
        geom = ports.window.locate_window()
        if geom is not None:
            ports.overlay_bar.attach_to_window(geom)

    # ------------------------------------------------------------------
    # Window Mutex & Display Sleep Guard
    # ------------------------------------------------------------------

    def release_window_mutex(self) -> None:
        handle = self._active_window_lock_handle
        self._active_window_lock_handle = None
        if handle is not None:
            handle.release()

    def acquire_window_mutex(self, account_id: int, *, account_name: str = "") -> None:
        if self._window_lock_probe is None:
            return
        owner = f"real_engine:account:{account_id}"
        if (
            self._active_window_lock_handle is not None
            and not self._active_window_lock_handle.released
            and self._active_window_lock_handle.owner == owner
        ):
            return
        self.release_window_mutex()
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

    def acquire_display_sleep_guard(self) -> None:
        if not self._get_scheduler_config().prevent_display_sleep:
            return
        if self._display_sleep_guard is None:
            if self.is_virtual_clock():
                return
            self._display_sleep_guard = MacOSDisplaySleepGuard()
        self._display_sleep_guard.acquire()

    def ensure_display_sleep_guard(self, *, has_active_sessions: bool | None = None) -> None:
        """只要存在托管会话（无论运行、冷却、休息、暂停、启动缓冲或退让），均确保防熄屏守护存活并在意外退出时自愈。"""
        active = (
            bool(has_active_sessions)
            if has_active_sessions is not None
            else (self._has_active_sessions() if self._has_active_sessions is not None else False)
        )
        if not self._get_scheduler_config().prevent_display_sleep or not active:
            return
        if self._display_sleep_guard is not None and self._display_sleep_guard.is_active:
            return
        self.acquire_display_sleep_guard()

    def release_display_sleep_guard(self) -> None:
        if self._display_sleep_guard is not None:
            self._display_sleep_guard.release()

    def release_platform_resources(self, *, hide_overlay: bool = True) -> None:
        self.release_display_sleep_guard()
        self.release_window_mutex()
        ports = self._platform_ports
        if ports is None:
            return
        if ports.window.is_streaming():
            ports.window.stop_stream()
        ports.activity_monitor.stop()
        ports.overlay_bar.set_pause_toggle_callback(None)
        if hide_overlay:
            ports.overlay_bar.hide()

    # ------------------------------------------------------------------
    # Event Loop Signaling & Aux Tasks
    # ------------------------------------------------------------------

    def track_aux_task(self, task: asyncio.Task[None]) -> None:
        self._aux_tasks.add(task)
        task.add_done_callback(self._aux_tasks.discard)

    async def drain_aux_tasks(self) -> None:
        if self._aux_tasks:
            pending_aux = list(self._aux_tasks)
            await asyncio.gather(*pending_aux, return_exceptions=True)

    def signal_event_threadsafe(self, ev: asyncio.Event) -> None:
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

    # ------------------------------------------------------------------
    # Overlay State Sync & Bidirectional Pause Toggle
    # ------------------------------------------------------------------

    def sync_overlay_state(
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
        session: RealAccountSession | None = None,
    ) -> None:
        ports = self._platform_ports
        if ports is None:
            return
        if not show:
            if session is not None:
                session.last_overlay_signature = None
            ports.overlay_bar.hide()
            return

        eff_now = self.now_ms() if now_ms is None else int(now_ms)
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
        session: RealAccountSession | None,
        *,
        running_task_name: str | None = None,
        now_ms: int | None = None,
    ) -> None:
        """按当前调度态低频刷新悬浮状态条（仅在子状态、运行任务或休眠倒计时分钟变化时重绘）。"""
        if session is None or session.stopped:
            return
        self.sync_overlay_state(
            status=session.run_status,
            account_name=session.account_name,
            show=True,
            running_task_name=running_task_name,
            next_wake_at_ms=session.next_wake_at,
            next_wake_kind=session.next_wake_kind,
            now_ms=now_ms,
            session=session,
        )

    def handle_overlay_pause_toggle(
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
                self.apply_overlay_pause_toggle_on_loop,
                account_id,
                epoch,
                paused,
            )
            return

        self.apply_overlay_pause_toggle_on_loop(account_id, epoch, paused)

    def apply_overlay_pause_toggle_on_loop(
        self, account_id: int, epoch: str, paused: bool
    ) -> None:
        session = self._get_session(account_id) if self._get_session is not None else None
        if session is None or session.epoch != epoch:
            return
        self.ensure_display_sleep_guard()
        if paused:
            if session.paused and session.run_status == "paused":
                return
            session.paused = True
            session.run_status = "paused"
            set_session_startup_buffer(session, now_ms=self.now_ms())
            session.requires_clean_hud_restart = True
            session.pending_guard_recovery = "human"
            if session.safety is not None:
                session.safety.request_pause(source="overlay")
            else:
                self.sync_overlay_state(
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
            now_ms = self.now_ms()
            if self._prepare_resume_transition is not None:
                next_status, resting_window = self._prepare_resume_transition(
                    session,
                    source="overlay",
                    now_ms=now_ms,
                )
            else:
                session.paused = False
                session.run_status = "running"
                next_status, resting_window = "running", None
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
            session = self._get_session(account_id) if self._get_session is not None else None
            if session is None or session.epoch != epoch:
                return
            now_ms = self.now_ms()
            if paused:
                if self._on_overlay_paused is not None:
                    await self._on_overlay_paused(session, now_ms)
            else:
                if self._persist_resume_effects is not None:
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
        self.track_aux_task(task)


__all__ = ["PlatformOverlayBridge"]
