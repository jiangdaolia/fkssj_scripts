"""macOS Quartz.CGEventTap 全局急停、脚本/人类键鼠去重与前台/锁屏/窗口感知器（ADR-0005 / ADR-0007）。

严格禁止调用非线程安全的 Carbon `TISCopyCurrentKeyboardInputSource`：
- 后台守护线程仅运行 `CGEventTapCreate` + `CFRunLoopRun`，回调中只读取整型虚拟键码、修饰键位与
  `kCGEventSourceUserData` 脚本签名标记；
- 自动处理 `kCGEventTapDisabledByTimeout` / `kCGEventTapDisabledByUserInput` 重激活；
- 支持纯逻辑单步 `process_cg_event(...)` 与框架注入，便于 Linux/macOS CI 离线全覆盖单测。
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Mapping

from backend.vision.macos.runtime import (
    SCRIPT_EVENT_USER_DATA_TAG,
    load_macos_framework,
    resolve_frontmost_app,
)
from backend.vision.macos.window_session import TARGET_WECHAT_OWNERS
from backend.vision.ports import ActivityEvent, RuntimeClock, WindowGeometry

KEYCODE_Q: int = 12
KEYCODE_F12: int = 111


class MacOSHumanActivityMonitor:
    """实现 HumanActivityMonitor Protocol 的 macOS 原生 CGEventTap 人类活动与急停监视器。"""

    def __init__(
        self,
        *,
        window_locator: Callable[[], WindowGeometry | None],
        clock: RuntimeClock | None = None,
        frameworks: Mapping[str, Any] | None = None,
        target_owners: tuple[str, ...] = TARGET_WECHAT_OWNERS,
        frontmost_probe: Callable[[], tuple[str | None, int | None]] | None = None,
    ) -> None:
        self._window_locator = window_locator
        self._clock = clock
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        self._target_owners = target_owners
        self._frontmost_probe = frontmost_probe

        self._lock = threading.Lock()
        self._emergency_stopped: bool = False
        self._last_human_input_s: float = -math.inf
        self._script_window_until_s: float = -math.inf
        self._latest_event: ActivityEvent | None = None
        self._last_foreground_active: bool = False

        self._thread: threading.Thread | None = None
        self._run_loop: Any = None
        self._tap: Any = None
        self._ready = threading.Event()
        self._start_error: str | None = None
        self._started: bool = False

    def _fw(self, name: str) -> Any:
        if name in self._injected:
            return self._injected[name]
        if name not in self._loaded:
            self._loaded[name] = load_macos_framework(name)
        return self._loaded[name]

    def _now(self, now_s: float | None = None) -> float:
        if now_s is not None:
            return float(now_s)
        return self._clock.monotonic() if self._clock is not None else time.monotonic()

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._ready.clear()
            self._start_error = None

        # 确保 Quartz 可用
        self._fw("Quartz")
        self._thread = threading.Thread(
            target=self._run_event_tap_loop,
            name="fkssj-cg-activity-tap",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=3.0):
            raise TimeoutError("Quartz CGEventTap 监听线程启动超时")
        if self._start_error:
            raise RuntimeError(self._start_error)
        with self._lock:
            self._started = True

    def stop(self) -> None:
        with self._lock:
            tap = self._tap
            run_loop = self._run_loop
            self._started = False
            self._tap = None
            self._run_loop = None

        if tap is not None or run_loop is not None:
            try:
                q = self._fw("Quartz")
                if tap is not None and hasattr(q, "CGEventTapEnable"):
                    q.CGEventTapEnable(tap, False)
                if run_loop is not None and hasattr(q, "CFRunLoopStop"):
                    q.CFRunLoopStop(run_loop)
            except Exception:
                pass

    def _run_event_tap_loop(self) -> None:
        q = self._fw("Quartz")
        mask = (
            q.CGEventMaskBit(q.kCGEventKeyDown)
            | q.CGEventMaskBit(q.kCGEventLeftMouseDown)
            | q.CGEventMaskBit(q.kCGEventRightMouseDown)
            | q.CGEventMaskBit(q.kCGEventOtherMouseDown)
            | q.CGEventMaskBit(q.kCGEventMouseMoved)
            | q.CGEventMaskBit(q.kCGEventLeftMouseDragged)
            | q.CGEventMaskBit(q.kCGEventScrollWheel)
        )

        def _callback(_proxy: Any, ev_type: int, event: Any, _refcon: Any) -> Any:
            return self.process_cg_event(ev_type, event)

        tap = q.CGEventTapCreate(
            q.kCGSessionEventTap,
            q.kCGHeadInsertEventTap,
            q.kCGEventTapOptionDefault,
            mask,
            _callback,
            None,
        )
        if tap is None:
            self._start_error = (
                "CGEventTapCreate 创建失败，请确认已在「系统设置 -> 隐私与安全性 -> 辅助功能」中授予权限。"
            )
            self._ready.set()
            return

        self._tap = tap
        source = q.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._run_loop = q.CFRunLoopGetCurrent()
        q.CFRunLoopAddSource(self._run_loop, source, q.kCFRunLoopCommonModes)
        q.CGEventTapEnable(tap, True)
        self._ready.set()
        q.CFRunLoopRun()

    def process_cg_event(self, ev_type: int, event: Any) -> Any:
        """处理单个 CGEventTap 回调事件：急停优先吞键、双保险脚本事件过滤与人类活动记时。"""
        q = self._fw("Quartz")

        if ev_type in (q.kCGEventTapDisabledByTimeout, q.kCGEventTapDisabledByUserInput):
            if self._tap is not None and hasattr(q, "CGEventTapEnable"):
                q.CGEventTapEnable(self._tap, True)
            return event

        now = self._now()

        # 1. 全局急停热键（Ctrl+Shift+Q 或 F12）：最高优先级，不受脚本输入窗口期抑制，并吞掉按键
        if ev_type == q.kCGEventKeyDown:
            keycode = int(q.CGEventGetIntegerValueField(event, q.kCGKeyboardEventKeycode))
            flags = int(q.CGEventGetFlags(event))
            has_ctrl = bool(flags & q.kCGEventFlagMaskControl)
            has_shift = bool(flags & q.kCGEventFlagMaskShift)
            if (keycode == KEYCODE_Q and has_ctrl and has_shift) or keycode == KEYCODE_F12:
                reason = "F12" if keycode == KEYCODE_F12 else "Ctrl+Shift+Q"
                with self._lock:
                    self._emergency_stopped = True
                    self._latest_event = ActivityEvent(
                        kind="emergency_stop",
                        timestamp_s=now,
                        detail=reason,
                    )
                return None

        # 2. 第一重过滤：带 SCRIPT_EVENT_USER_DATA_TAG 签名的事件为脚本自身合成，直接放行不计人类输入
        user_data = int(q.CGEventGetIntegerValueField(event, q.kCGEventSourceUserData))
        if user_data == SCRIPT_EVENT_USER_DATA_TAG:
            return event

        # 3. 第二重过滤：处于 mark_script_input_window 窗口期内的鼠标事件不误判为人类输入
        with self._lock:
            in_script_window = now <= self._script_window_until_s
        if in_script_window and ev_type in (
            q.kCGEventLeftMouseDown,
            q.kCGEventRightMouseDown,
            q.kCGEventOtherMouseDown,
            q.kCGEventMouseMoved,
            q.kCGEventLeftMouseDragged,
            q.kCGEventScrollWheel,
        ):
            return event

        # 4. 确认为非脚本人类键鼠活动
        if ev_type in (
            q.kCGEventKeyDown,
            q.kCGEventLeftMouseDown,
            q.kCGEventRightMouseDown,
            q.kCGEventOtherMouseDown,
            q.kCGEventMouseMoved,
            q.kCGEventLeftMouseDragged,
            q.kCGEventScrollWheel,
        ):
            with self._lock:
                self._last_human_input_s = now
                if not self._emergency_stopped:
                    self._latest_event = ActivityEvent(
                        kind="human_input",
                        timestamp_s=now,
                        detail=f"cg_event:{ev_type}",
                    )
        return event

    def clear_interrupts(self) -> None:
        """清除已确认的非急停中断事件，保留急停锁存状态。"""
        with self._lock:
            if self._latest_event is not None and self._latest_event.kind != "emergency_stop":
                self._latest_event = None

    def _is_foreground_for_geometry(self, geom: WindowGeometry | None) -> bool:
        if geom is None or geom.z_occluded_by:
            return False
        front_name, front_pid = self._frontmost_app_info()
        if front_pid is not None and front_pid == geom.pid:
            return True
        if front_name is not None and any(tok in front_name for tok in self._target_owners):
            return True
        return False

    def poll_interrupt_snapshot(
        self,
    ) -> tuple[ActivityEvent | None, bool, bool, bool, WindowGeometry | None]:
        """单次 OS 窗口采样返回 `(event, screen_locked, window_present, fg_active, geom)`。

        避免 `SafetyRuntime._check_interrupt` 在同一 50ms 切片内重复 6 次调用
        `CGWindowListCopyWindowInfo` 与 2 次 `resolve_frontmost_app`。
        """
        with self._lock:
            if self._emergency_stopped and self._latest_event is not None:
                return self._latest_event, False, True, self._last_foreground_active, None
            ev = self._latest_event
            if ev is not None and ev.kind == "human_input":
                return ev, False, True, self._last_foreground_active, None

        if self.is_screen_locked():
            return (
                ActivityEvent(kind="screen_locked", timestamp_s=self._now(), detail="screen_locked"),
                True,
                True,
                False,
                None,
            )

        geom = self._window_locator()
        if geom is None:
            return (
                ActivityEvent(kind="window_closed", timestamp_s=self._now(), detail="window_closed"),
                False,
                False,
                False,
                None,
            )

        fg_now = self._is_foreground_for_geometry(geom)
        with self._lock:
            prev_fg = self._last_foreground_active
            self._last_foreground_active = fg_now
            latest = self._latest_event
        if prev_fg and not fg_now:
            return (
                ActivityEvent(
                    kind="foreground_lost", timestamp_s=self._now(), detail="focus_changed"
                ),
                False,
                True,
                False,
                geom,
            )
        return latest, False, True, fg_now, geom

    def poll_interrupt(self) -> ActivityEvent | None:
        ev, _locked, _present, _fg, _geom = self.poll_interrupt_snapshot()
        return ev

    def is_emergency_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    def reset_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stopped = False
            if self._latest_event is not None and self._latest_event.kind == "emergency_stop":
                self._latest_event = None

    def _frontmost_app_info(self) -> tuple[str | None, int | None]:
        return resolve_frontmost_app(
            self._injected,
            framework_loader=self._fw,
            frontmost_probe=self._frontmost_probe,
        )

    def get_frontmost_app_name(self) -> str | None:
        front_name, _ = self._frontmost_app_info()
        return front_name

    def is_foreground_active(self) -> bool:
        return self._is_foreground_for_geometry(self._window_locator())

    def is_screen_locked(self) -> bool:
        q = self._fw("Quartz")
        session = q.CGSessionCopyCurrentDictionary()
        if not session:
            return False
        if bool(session.get("CGSSessionScreenIsLocked", False)):
            return True
        if "kCGSessionOnConsoleKey" in session and not bool(session["kCGSessionOnConsoleKey"]):
            return True
        return False

    def is_window_present(self) -> bool:
        return self._window_locator() is not None

    def seconds_since_last_human_input(self, now_s: float | None = None) -> float:
        with self._lock:
            last = self._last_human_input_s
        if math.isinf(last):
            return math.inf
        return max(0.0, self._now(now_s) - last)

    def mark_script_input_window(self, duration_s: float = 0.05) -> None:
        now = self._now()
        until = now + max(0.0, float(duration_s))
        with self._lock:
            if until > self._script_window_until_s:
                self._script_window_until_s = until
