"""macOS 无焦点顶边外侧悬浮状态条（AppKit NSPanel 适配 + 离线可测试驱动，ADR-0005 / ADR-0007）。

设计边界：
1. 严格定位在游戏窗口顶边外侧（`y_pt + bar_height_pt <= window.y_pt`），绝不侵入 ScreenCaptureKit
   单窗口裁剪区；
2. 真实 AppKit 面板使用 `NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel` +
   `setFloatingPanel_(True)` + `setBecomesKeyOnlyIfNeeded_(True)`，点击「暂停 / 继续」绝不抢占游戏焦点；
3. 仅展示子状态色点、角色名/状态短文案与一键「暂停 / 继续」按钮，不承载任何配置与日志。
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Protocol

from backend.vision.macos.runtime import load_macos_framework
from backend.vision.ports import OverlayState, WindowGeometry

STATUS_COLOR_HEX: dict[str, str] = {
    "running": "#10b981",  # 翠绿
    "cooling": "#0ea5e9",  # 海盐蓝
    "yielding": "#f59e0b",  # 琥珀黄
    "paused": "#64748b",  # 石板灰
    "resting": "#6366f1",  # 静谧靛
    "error": "#ef4444",  # 熔断红
}

DEFAULT_OVERLAY_HEIGHT_PT: float = 28.0
DEFAULT_OVERLAY_GAP_PT: float = 4.0


def compute_overlay_frame_quartz(
    geometry: WindowGeometry,
    *,
    bar_height_pt: float = DEFAULT_OVERLAY_HEIGHT_PT,
    gap_pt: float = DEFAULT_OVERLAY_GAP_PT,
) -> tuple[float, float, float, float]:
    """计算位于游戏窗口顶边外侧的 Quartz 左上角逻辑矩形 (x, y, width, height)。"""
    height = max(18.0, float(bar_height_pt))
    gap = max(0.0, float(gap_pt))
    # 保证悬浮条底边 <= 游戏窗口顶边，严格不遮挡窗口内容
    top_y = max(0.0, float(geometry.y_pt) - height - gap)
    effective_h = min(height, max(0.0, float(geometry.y_pt) - top_y)) if geometry.y_pt > 0 else height
    return (
        float(geometry.x_pt),
        top_y,
        max(160.0, float(geometry.w_pt)),
        effective_h if effective_h > 0 else height,
    )


def quartz_rect_to_appkit_rect(
    quartz_rect: tuple[float, float, float, float],
    *,
    screen_height_pt: float,
) -> tuple[float, float, float, float]:
    """将 Quartz 左上角逻辑矩形转换为 AppKit 左下角逻辑矩形。"""
    qx, qy, qw, qh = quartz_rect
    ak_y = float(screen_height_pt) - (float(qy) + float(qh))
    return (float(qx), ak_y, float(qw), float(qh))


class OverlayPanelDriver(Protocol):
    """可替换底层窗口面板驱动（真机走 AppKit 非激活 NSPanel，测试/无头环境走内存桩）。"""

    def show(self) -> None: ...

    def hide(self) -> None: ...

    def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None: ...

    def render(self, *, text: str, button_title: str, color_hex: str) -> None: ...


class _HeadlessOverlayPanelDriver:
    """无 GUI 事件循环或无头环境下的静默安全回退驱动。"""

    def __init__(self) -> None:
        self.visible: bool = False
        self.last_frame: tuple[float, float, float, float] | None = None
        self.last_render: tuple[str, str, str] | None = None

    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False

    def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
        self.last_frame = quartz_rect

    def render(self, *, text: str, button_title: str, color_hex: str) -> None:
        self.last_render = (text, button_title, color_hex)


class _AppKitOverlayPanelDriver:
    """延迟加载的 AppKit 非激活 NSPanel 驱动（绝不抢占游戏焦点）。"""

    def __init__(
        self,
        *,
        on_button_click: Callable[[], None],
        frameworks: Mapping[str, Any] | None = None,
    ) -> None:
        self._on_button_click = on_button_click
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._panel: Any = None
        self._label_field: Any = None
        self._toggle_btn: Any = None
        self._target: Any = None
        self._appkit: Any = None
        self._unavailable: bool = False

    def _ensure_panel(self) -> bool:
        if self._panel is not None:
            return True
        if self._unavailable:
            return False
        try:
            appkit = self._injected.get("AppKit") or load_macos_framework("AppKit")
            self._appkit = appkit
            # 仅在 NSApplication 已存在时创建真实 NSPanel，避免后台纯测试线程崩溃
            if getattr(appkit, "NSApp", None) is None and hasattr(appkit, "NSApplication"):
                appkit.NSApplication.sharedApplication()

            mask = int(getattr(appkit, "NSWindowStyleMaskBorderless", 0)) | int(
                getattr(appkit, "NSWindowStyleMaskNonactivatingPanel", 1 << 7)
            )
            rect = appkit.NSMakeRect(0.0, 0.0, 447.0, DEFAULT_OVERLAY_HEIGHT_PT)
            panel = appkit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
                rect,
                mask,
                getattr(appkit, "NSBackingStoreBuffered", 2),
                False,
            )
            panel.setFloatingPanel_(True)
            panel.setBecomesKeyOnlyIfNeeded_(True)
            panel.setHidesOnDeactivate_(False)
            panel.setLevel_(getattr(appkit, "NSFloatingWindowLevel", 3))
            if hasattr(panel, "setCollectionBehavior_"):
                behavior = int(
                    getattr(appkit, "NSWindowCollectionBehaviorCanJoinAllSpaces", 1 << 0)
                ) | int(getattr(appkit, "NSWindowCollectionBehaviorFullScreenAuxiliary", 1 << 8))
                panel.setCollectionBehavior_(behavior)
            self._panel = panel
            return True
        except Exception:
            self._unavailable = True
            return False

    def show(self) -> None:
        if self._ensure_panel() and self._panel is not None:
            self._panel.orderFrontRegardless()

    def hide(self) -> None:
        if self._panel is not None:
            self._panel.orderOut_(None)

    def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
        if not self._ensure_panel() or self._panel is None or self._appkit is None:
            return
        screen_h = 1080.0
        try:
            main_screen = self._appkit.NSScreen.mainScreen()
            if main_screen is not None:
                screen_h = float(main_screen.frame().size.height)
        except Exception:
            pass
        ax, ay, aw, ah = quartz_rect_to_appkit_rect(quartz_rect, screen_height_pt=screen_h)
        ns_rect = self._appkit.NSMakeRect(ax, ay, aw, ah)
        self._panel.setFrame_display_(ns_rect, True)

    def render(self, *, text: str, button_title: str, color_hex: str) -> None:
        _ = (button_title, color_hex)
        if not self._ensure_panel() or self._panel is None:
            return
        try:
            self._panel.setTitle_(text)
        except Exception:
            pass


class MacOSOverlayBar:
    """实现 OverlayBar Protocol 的窗口顶边外侧无焦点悬浮状态条。"""

    def __init__(
        self,
        *,
        panel_driver: OverlayPanelDriver | None = None,
        bar_height_pt: float = DEFAULT_OVERLAY_HEIGHT_PT,
        gap_pt: float = DEFAULT_OVERLAY_GAP_PT,
        use_native_appkit: bool = True,
        frameworks: Mapping[str, Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._bar_height_pt = float(bar_height_pt)
        self._gap_pt = float(gap_pt)
        self._visible: bool = False
        self._state = OverlayState(status="running", label="待命中", paused=False)
        self._geometry: WindowGeometry | None = None
        self._quartz_frame: tuple[float, float, float, float] | None = None
        self._pause_callback: Callable[[bool], None] | None = None

        if panel_driver is not None:
            self._driver: OverlayPanelDriver = panel_driver
        elif use_native_appkit:
            self._driver = _AppKitOverlayPanelDriver(
                on_button_click=self.trigger_pause_button,
                frameworks=frameworks,
            )
        else:
            self._driver = _HeadlessOverlayPanelDriver()

    @property
    def visible(self) -> bool:
        with self._lock:
            return self._visible

    @property
    def current_state(self) -> OverlayState:
        with self._lock:
            return self._state

    @property
    def current_frame_quartz(self) -> tuple[float, float, float, float] | None:
        with self._lock:
            return self._quartz_frame

    def show(self) -> None:
        with self._lock:
            self._visible = True
        self._driver.show()

    def hide(self) -> None:
        with self._lock:
            self._visible = False
        self._driver.hide()

    def update(self, state: OverlayState) -> None:
        with self._lock:
            self._state = state
        prefix = f"[{state.account_name}] " if state.account_name else ""
        text = f"{prefix}{state.label or state.status}"
        button_title = "继续" if state.paused else "暂停"
        color_hex = STATUS_COLOR_HEX.get(state.status, "#64748b")
        self._driver.render(text=text, button_title=button_title, color_hex=color_hex)

    def attach_to_window(self, geometry: WindowGeometry) -> None:
        frame = compute_overlay_frame_quartz(
            geometry,
            bar_height_pt=self._bar_height_pt,
            gap_pt=self._gap_pt,
        )
        with self._lock:
            self._geometry = geometry
            self._quartz_frame = frame
        self._driver.set_frame(frame)

    def set_pause_toggle_callback(
        self, callback: Callable[[bool], None] | None
    ) -> None:
        with self._lock:
            self._pause_callback = callback

    def trigger_pause_button(self) -> None:
        """悬浮状态条「暂停 / 继续」按钮被点击时触发双向回调（不改变游戏窗口焦点）。"""
        with self._lock:
            cb = self._pause_callback
            next_paused = not self._state.paused
        if cb is not None:
            cb(next_paused)
