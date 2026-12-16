"""macOS Quartz.CGEvent 键鼠输入驱动（基准坐标映射、脚本事件签名标记与中断安全 mouseUp 回收）。

模块加载期零 PyObjC 导入；所有合成 CGEvent 均写入 SCRIPT_EVENT_USER_DATA_TAG 签名，
供 MacOSHumanActivityMonitor 精准识别并过滤脚本自身事件，杜绝自触发人工退让。
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping

from backend.vision.macos.runtime import SCRIPT_EVENT_USER_DATA_TAG, load_macos_framework
from backend.vision.ports import (
    InterruptCheck,
    OperationInterruptedError,
    RuntimeClock,
    WindowGeometry,
)

# macOS 虚拟键码映射（不调用非线程安全的 TISCopyCurrentKeyboardInputSource）
MACOS_KEYCODES: dict[str, int] = {
    "a": 0,
    "s": 1,
    "d": 2,
    "f": 3,
    "h": 4,
    "g": 5,
    "z": 6,
    "x": 7,
    "c": 8,
    "v": 9,
    "b": 11,
    "q": 12,
    "w": 13,
    "e": 14,
    "r": 15,
    "y": 16,
    "t": 17,
    "1": 18,
    "2": 19,
    "3": 20,
    "4": 21,
    "6": 22,
    "5": 23,
    "9": 25,
    "7": 26,
    "8": 28,
    "0": 29,
    "o": 31,
    "u": 32,
    "i": 34,
    "p": 35,
    "return": 36,
    "enter": 36,
    "l": 37,
    "j": 38,
    "k": 40,
    "n": 45,
    "m": 46,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "delete": 51,
    "escape": 53,
    "esc": 53,
    "f5": 96,
    "f6": 97,
    "f7": 98,
    "f3": 99,
    "f8": 100,
    "f9": 101,
    "f11": 103,
    "f10": 109,
    "f12": 111,
    "f4": 118,
    "f2": 120,
    "f1": 122,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
}


class MacOSInputDriver:
    """实现 InputDriver Protocol 的 macOS Quartz.CGEvent 底层输入驱动。"""

    def __init__(
        self,
        *,
        geometry_provider: Callable[[], WindowGeometry | None],
        clock: RuntimeClock | None = None,
        frameworks: Mapping[str, Any] | None = None,
        click_settle_s: float = 0.015,
        click_hold_s: float = 0.035,
        drag_settle_s: float = 0.085,
        interrupt_check: InterruptCheck | None = None,
    ) -> None:
        self._geometry_provider = geometry_provider
        self._clock = clock
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        self._quartz_initialized = False
        self._click_settle_s = max(0.0, float(click_settle_s))
        self._click_hold_s = max(0.0, float(click_hold_s))
        self._drag_settle_s = max(0.0, float(drag_settle_s))
        self._interrupt_check = interrupt_check
        self._mouse_pressed: bool = False
        self._last_screen_pt: tuple[float, float] = (0.0, 0.0)

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        self._interrupt_check = interrupt_check

    def _quartz(self) -> Any:
        if "Quartz" in self._injected:
            mod = self._injected["Quartz"]
        elif "Quartz" in self._loaded:
            mod = self._loaded["Quartz"]
        else:
            mod = load_macos_framework("Quartz")
            self._loaded["Quartz"] = mod
        if not self._quartz_initialized:
            if hasattr(mod, "CGMainDisplayID"):
                mod.CGMainDisplayID()
            self._quartz_initialized = True
        return mod

    def _sleep(self, duration_s: float) -> None:
        if duration_s <= 0.0:
            self._raise_if_interrupted()
            return
        if self._clock is not None:
            self._clock.sleep_interruptible(
                duration_s,
                interrupt_check=self._interrupt_check,
                slice_s=min(0.05, max(0.005, duration_s)),
            )
            return
        self._raise_if_interrupted()
        time.sleep(duration_s)
        self._raise_if_interrupted()

    def _raise_if_interrupted(self) -> None:
        if self._interrupt_check is not None:
            reason = self._interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)

    def _to_screen_pt(self, x_ref: float, y_ref: float) -> tuple[float, float]:
        geom = self._geometry_provider()
        if geom is None:
            raise RuntimeError("无法换算点击坐标：当前未定位到微信小游戏窗口几何")
        return geom.ref_px_to_screen_pt(float(x_ref), float(y_ref))

    def _tag_and_post(self, event: Any) -> None:
        q = self._quartz()
        if hasattr(q, "CGEventSetIntegerValueField") and hasattr(q, "kCGEventSourceUserData"):
            q.CGEventSetIntegerValueField(
                event, q.kCGEventSourceUserData, SCRIPT_EVENT_USER_DATA_TAG
            )
        q.CGEventPost(q.kCGHIDEventTap, event)

    def _post_mouse_screen(self, event_type: int, x_pt: float, y_pt: float) -> None:
        q = self._quartz()
        pt = q.CGPointMake(float(x_pt), float(y_pt))
        ev = q.CGEventCreateMouseEvent(None, event_type, pt, q.kCGMouseButtonLeft)
        self._last_screen_pt = (float(x_pt), float(y_pt))
        self._tag_and_post(ev)

    def click(
        self,
        x: float,
        y: float,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        _ = (safe_radius_px, label)
        self._raise_if_interrupted()
        q = self._quartz()
        sx, sy = self._to_screen_pt(x, y)
        self._post_mouse_screen(q.kCGEventMouseMoved, sx, sy)
        self._sleep(self._click_settle_s)
        self._post_mouse_screen(q.kCGEventLeftMouseDown, sx, sy)
        self._mouse_pressed = True
        try:
            self._sleep(self._click_hold_s)
        finally:
            self._mouse_pressed = False
            self._post_mouse_screen(q.kCGEventLeftMouseUp, sx, sy)

    def mouse_down(self, x: float, y: float) -> None:
        self._raise_if_interrupted()
        q = self._quartz()
        sx, sy = self._to_screen_pt(x, y)
        self._post_mouse_screen(q.kCGEventMouseMoved, sx, sy)
        if self._click_settle_s > 0.0:
            if self._clock is not None:
                self._clock.sleep_interruptible(
                    self._click_settle_s,
                    interrupt_check=None,
                    slice_s=min(0.05, max(0.005, self._click_settle_s)),
                )
            else:
                time.sleep(self._click_settle_s)
        self._post_mouse_screen(q.kCGEventLeftMouseDown, sx, sy)
        self._mouse_pressed = True

    def mouse_move(self, x: float, y: float) -> None:
        self._raise_if_interrupted()
        q = self._quartz()
        sx, sy = self._to_screen_pt(x, y)
        ev_type = q.kCGEventLeftMouseDragged if self._mouse_pressed else q.kCGEventMouseMoved
        self._post_mouse_screen(ev_type, sx, sy)

    def mouse_up(self, x: float, y: float) -> None:
        # mouse_up 属于按压态安全回收动作，绝不被中断检查阻塞
        q = self._quartz()
        try:
            sx, sy = self._to_screen_pt(x, y)
        except RuntimeError:
            sx, sy = self._last_screen_pt
        self._mouse_pressed = False
        self._post_mouse_screen(q.kCGEventLeftMouseUp, sx, sy)

    def drag(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        label: str = "",
    ) -> None:
        _ = label
        self._raise_if_interrupted()
        n_steps = max(1, int(12 if steps is None else steps))
        eff_duration = 0.28 if duration_s is None else max(0.0, float(duration_s))
        step_delay = eff_duration / n_steps if eff_duration > 0.0 else 0.0

        last_x, last_y = float(start_x), float(start_y)
        self.mouse_down(last_x, last_y)
        try:
            for idx in range(1, n_steps + 1):
                self._raise_if_interrupted()
                t = idx / n_steps
                px = float(start_x) + (float(end_x) - float(start_x)) * t
                py = float(start_y) + (float(end_y) - float(start_y)) * t
                if step_delay > 0.0:
                    self._sleep(step_delay)
                self.mouse_move(px, py)
                last_x, last_y = px, py
            if self._drag_settle_s > 0.0:
                self._sleep(self._drag_settle_s)
        finally:
            self.mouse_up(last_x, last_y)

    def type_text(self, text: str) -> None:
        """通过 CGEventKeyboardSetUnicodeString 逐字符输入文本（用于游戏兑换码，零输入法依赖）。"""
        self._raise_if_interrupted()
        q = self._quartz()
        for ch in str(text):
            self._raise_if_interrupted()
            down = q.CGEventCreateKeyboardEvent(None, 0, True)
            up = q.CGEventCreateKeyboardEvent(None, 0, False)
            q.CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            q.CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            self._tag_and_post(down)
            self._tag_and_post(up)

    def press_key(self, key: str) -> None:
        self._raise_if_interrupted()
        normalized = str(key or "").strip().lower()
        if normalized not in MACOS_KEYCODES:
            raise ValueError(f"Unsupported key name for MacOSInputDriver: {key!r}")
        keycode = MACOS_KEYCODES[normalized]
        q = self._quartz()
        down = q.CGEventCreateKeyboardEvent(None, keycode, True)
        up = q.CGEventCreateKeyboardEvent(None, keycode, False)
        self._tag_and_post(down)
        self._tag_and_post(up)
