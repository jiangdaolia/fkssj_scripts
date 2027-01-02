"""macOS WeChat.app 窗口会话协调门面（显式组合几何枚举、三级置前与屏幕采集流，ADR-0001 / ADR-0007 / #363）。

严格延迟导入 Quartz / ApplicationServices / Cocoa / ScreenCaptureKit / CoreMedia / objc，
通过共享 `MacOSFrameworkLoader` 协调三个正交协作者：
- `window_geometry.MacOSWindowEnumerator`：窗口枚举、Z 序遮挡与 AX 窗口探针；
- `window_raiser.MacOSWindowRaiser`：三级置前升级状态机；
- `window_capture.MacOSScreenCaptureStream`：ScreenCaptureKit 单帧截屏与 6 FPS 采集流。
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

from backend.vision.calibration import SIDEBAR_EXPANDED_ASPECT_THRESHOLD
from backend.vision.macos.runtime import MacOSFrameworkLoader, clear_frontmost_app_cache
from backend.vision.macos.window_capture import (
    CV_PIXEL_FORMAT_32BGRA,
    MacOSScreenCaptureStream,
    _get_or_create_stream_output_class,
    _read_pixel_buffer_bytes,
    _resolve_sc_stream_output_protocol,
    decode_bgra_buffer_with_stride,
)
from backend.vision.macos.window_geometry import (
    DEFAULT_WINDOW_TITLE_KEYWORD,
    TARGET_WECHAT_OWNERS,
    TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT,
    TITLEBAR_HEIGHT_PT,
    TITLEBAR_LEFT_SAFE_MARGIN_PT,
    TITLEBAR_RIGHT_SAFE_MARGIN_PT,
    MacOSWindowEnumerator,
    compute_safe_titlebar_click_point,
    find_point_occluders_in_cg_list,
    select_game_window_from_cg_list,
)
from backend.vision.macos.window_raiser import (
    DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S,
    TITLEBAR_CLICK_HOLD_S,
    TITLEBAR_CLICK_SETTLE_S,
    WECHAT_BUNDLE_ID,
    ForegroundProbe,
    MacOSWindowRaiser,
)
from backend.vision.ports import (
    CapturedFrame,
    ForegroundRaiseDiagnostics,
    InterruptCheck,
    RuntimeClock,
    WindowGeometry,
)

_ForegroundProbe = ForegroundProbe


class MacOSWindowSession:
    """实现 WindowSession Protocol 的 macOS ScreenCaptureKit + 三级前置升级链窗口会话门面。"""

    def __init__(
        self,
        *,
        title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
        clock: RuntimeClock | None = None,
        frameworks: Mapping[str, Any] | None = None,
        raise_settle_s: float = 0.20,  # 仅向后兼容保留（已由 raise_poll_timeout_s / raise_poll_interval_s 短轮询取代）
        raise_poll_timeout_s: float = 0.60,
        raise_poll_interval_s: float = 0.05,
        capture_timeout_s: float = 5.0,
        system_activator: Callable[[WindowGeometry], tuple[bool, str]] | None = None,
        command_runner: Callable[[list[str]], int] | None = None,
        script_input_window_marker: Callable[[float], None] | None = None,
        interrupt_check: InterruptCheck | None = None,
        frontmost_probe: Callable[[], tuple[str | None, int | None]] | None = None,
    ) -> None:
        self.title_keyword = str(title_keyword or DEFAULT_WINDOW_TITLE_KEYWORD)
        self._raise_settle_s = max(0.0, float(raise_settle_s))
        self._frameworks = MacOSFrameworkLoader(frameworks)
        self.enumerator = MacOSWindowEnumerator(
            frameworks=self._frameworks,
            title_keyword=self.title_keyword,
        )
        self.raiser = MacOSWindowRaiser(
            frameworks=self._frameworks,
            enumerator=self.enumerator,
            clock=clock,
            raise_poll_timeout_s=raise_poll_timeout_s,
            raise_poll_interval_s=raise_poll_interval_s,
            system_activator=system_activator,
            command_runner=command_runner,
            script_input_window_marker=script_input_window_marker,
            interrupt_check=interrupt_check,
            frontmost_probe=frontmost_probe,
            frontmost_cache_clearer=lambda: clear_frontmost_app_cache(),
        )
        self.capture_stream = MacOSScreenCaptureStream(
            frameworks=self._frameworks,
            enumerator=self.enumerator,
            clock=clock,
            capture_timeout_s=capture_timeout_s,
        )

    def set_script_input_window_marker(
        self, marker: Callable[[float], None] | None
    ) -> None:
        """后绑定脚本输入窗口期标记回调（通常绑定 MacOSHumanActivityMonitor.mark_script_input_window）。"""
        self.raiser.set_script_input_window_marker(marker)

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        """设置或更新前置轮询期间的中断检查回调。"""
        self.raiser.set_interrupt_check(interrupt_check)

    @property
    def last_raise_diagnostics(self) -> ForegroundRaiseDiagnostics | None:
        return self.raiser.last_raise_diagnostics

    @property
    def last_geometry(self) -> WindowGeometry | None:
        return self.enumerator.last_geometry

    @property
    def last_stream_callback_error(self) -> str | None:
        return self.capture_stream.last_stream_callback_error

    def _record_stream_callback_error(self, exc: Exception) -> None:
        self.capture_stream._record_stream_callback_error(exc)

    def locate_window(self, title_keyword: str | None = None) -> WindowGeometry | None:
        return self.enumerator.locate_window(title_keyword=title_keyword)

    def is_window_minimized(self) -> bool:
        return self.enumerator.is_window_minimized()

    def is_game_window_frontmost(self, geometry: WindowGeometry | None = None) -> bool:
        return self.raiser.is_game_window_frontmost(geometry)

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool:
        return self.raiser.raise_window(geometry)

    def capture_frame(self) -> CapturedFrame:
        return self.capture_stream.capture_frame()

    def push_stream_frame_bgr(
        self,
        raw_bgr: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> CapturedFrame:
        return self.capture_stream.push_stream_frame_bgr(raw_bgr, timestamp_s=timestamp_s)

    def start_stream(self, fps: float = 6.0) -> None:
        self.capture_stream.start_stream(fps=fps, callback_target=self)

    def stop_stream(self) -> None:
        self.capture_stream.stop_stream()

    def is_streaming(self) -> bool:
        return self.capture_stream.is_streaming()

    def next_stream_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        return self.capture_stream.next_stream_frame(timeout_s=timeout_s)


__all__ = [
    "CV_PIXEL_FORMAT_32BGRA",
    "DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S",
    "DEFAULT_WINDOW_TITLE_KEYWORD",
    "ForegroundProbe",
    "MacOSScreenCaptureStream",
    "MacOSWindowEnumerator",
    "MacOSWindowRaiser",
    "MacOSWindowSession",
    "SIDEBAR_EXPANDED_ASPECT_THRESHOLD",
    "TARGET_WECHAT_OWNERS",
    "TITLEBAR_CLICK_HOLD_S",
    "TITLEBAR_CLICK_SETTLE_S",
    "TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT",
    "TITLEBAR_HEIGHT_PT",
    "TITLEBAR_LEFT_SAFE_MARGIN_PT",
    "TITLEBAR_RIGHT_SAFE_MARGIN_PT",
    "WECHAT_BUNDLE_ID",
    "_get_or_create_stream_output_class",
    "_read_pixel_buffer_bytes",
    "_resolve_sc_stream_output_protocol",
    "compute_safe_titlebar_click_point",
    "decode_bgra_buffer_with_stride",
    "find_point_occluders_in_cg_list",
    "select_game_window_from_cg_list",
]
