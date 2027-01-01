"""macOS 无焦点顶边外侧悬浮状态条（AppKit NSPanel 适配 + 离线可测试驱动，ADR-0005 / ADR-0007）。

设计边界：
1. 严格定位在游戏窗口顶边外侧（`y_pt + bar_height_pt <= window.y_pt`），绝不侵入 ScreenCaptureKit
   单窗口裁剪区；
2. 真实 AppKit 面板使用 `NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel` +
   `setFloatingPanel_(True)` + `setBecomesKeyOnlyIfNeeded_(True)`，点击「暂停 / 继续」绝不抢占游戏焦点；
3. 仅展示子状态色点、角色名/状态短文案与一键「暂停 / 继续」按钮，不承载任何配置与日志。
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Mapping, Protocol

from backend.vision.macos.runtime import MacOSFrameworkLoader
from backend.vision.ports import OverlayState, WindowGeometry

STATUS_COLOR_HEX: dict[str, str] = {
    "running": "#10b981",  # 翠绿
    "cooling": "#0ea5e9",  # 海盐蓝
    "yielding": "#f59e0b",  # 琥珀黄
    "paused": "#64748b",  # 石板灰
    "resting": "#6366f1",  # 静谧靛
    "error": "#ef4444",  # 熔断红
}

OVERLAY_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "error": "安全熔断停机",
    "stopped": "已停止托管",
}

DEFAULT_OVERLAY_HEIGHT_PT: float = 28.0
DEFAULT_OVERLAY_GAP_PT: float = 4.0


def format_overlay_scheduler_label(
    status: str,
    *,
    running_task_name: str | None = None,
    next_wake_at_ms: int | None = None,
    next_wake_kind: str | None = None,
    now_ms: int | None = None,
    label_override: str | None = None,
) -> str:
    """将角色子状态与调度摘要格式化为极简一行低频文案（分钟级倒计时防高频重绘）。"""
    if label_override is not None:
        return str(label_override)

    clean_status = str(status or "").strip()
    clean_task = str(running_task_name or "").strip()

    if clean_status == "running" and clean_task:
        return f"运行中 · {clean_task}"

    if clean_status == "cooling" and next_wake_at_ms is not None and now_ms is not None:
        rem_s = max(0.0, (int(next_wake_at_ms) - int(now_ms)) / 1000.0)
        suffix = "P0 唤醒" if next_wake_kind == "p0_schedule" else "唤醒"
        if rem_s >= 60.0:
            mins = max(1, int(math.ceil(rem_s / 60.0)))
            return f"轮间冷却 · 约 {mins} 分钟后{suffix}"
        if rem_s > 0.0:
            return f"轮间冷却 · 不足 1 分钟后{suffix}"
        return f"轮间冷却 · 即将{suffix}"

    if clean_status == "resting" and next_wake_at_ms is not None and now_ms is not None:
        rem_s = max(0.0, (int(next_wake_at_ms) - int(now_ms)) / 1000.0)
        if rem_s >= 3600.0:
            hrs = max(1, int(round(rem_s / 3600.0)))
            return f"托管休息 · 约 {hrs} 小时后复工"
        if rem_s >= 60.0:
            mins = max(1, int(math.ceil(rem_s / 60.0)))
            return f"托管休息 · 约 {mins} 分钟后复工"
        if rem_s > 0.0:
            return "托管休息 · 不足 1 分钟后复工"
        return "托管休息 · 即将复工"

    return OVERLAY_STATUS_LABELS.get(clean_status, clean_status or "待命中")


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


_OVERLAY_TARGET_CLS_LOCK = threading.Lock()
_OVERLAY_TARGET_CLS_BY_BASE: dict[int, type] = {}


def _parse_hex_color(color_hex: str) -> tuple[float, float, float]:
    """将 #RRGGBB 颜色字符串解析为归一化 (r, g, b) 浮点三元组。"""
    raw = str(color_hex or "").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return (100.0 / 255.0, 116.0 / 255.0, 139.0 / 255.0)
    try:
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
        return (r, g, b)
    except ValueError:
        return (100.0 / 255.0, 116.0 / 255.0, 139.0 / 255.0)


def _get_or_create_overlay_button_target_class(ns_object_cls: type) -> type:
    """模块级惰性缓存悬浮条按钮事件代理 NSObject 子类，防止 PyObjC 同名类重复注册。"""
    key = id(ns_object_cls)
    with _OVERLAY_TARGET_CLS_LOCK:
        cached = _OVERLAY_TARGET_CLS_BY_BASE.get(key)
        if cached is not None:
            return cached

        class _FKSSJOverlayButtonTarget(ns_object_cls):  # type: ignore[misc,valid-type]
            def onToggleClicked_(self, _sender: Any) -> None:
                cb = getattr(self, "_on_button_click", None)
                if callable(cb):
                    cb()

        _OVERLAY_TARGET_CLS_BY_BASE[key] = _FKSSJOverlayButtonTarget
        return _FKSSJOverlayButtonTarget


class _LightweightOverlayButtonTarget:
    """无 Cocoa.NSObject 注入时的轻量按钮事件代理。"""

    def __init__(self, on_button_click: Callable[[], None]) -> None:
        self._on_button_click = on_button_click

    def onToggleClicked_(self, _sender: Any) -> None:
        self._on_button_click()


class _AppKitOverlayPanelDriver:
    """延迟加载的 AppKit 非激活 NSPanel 驱动（绝不抢占游戏焦点）。"""

    def __init__(
        self,
        *,
        on_button_click: Callable[[], None],
        frameworks: Mapping[str, Any] | None = None,
        main_thread_dispatcher: Callable[[Callable[[], None]], None] | None = None,
        enforce_main_thread: bool | None = None,
    ) -> None:
        self._on_button_click = on_button_click
        self._frameworks = MacOSFrameworkLoader(frameworks)
        self._main_thread_dispatcher = main_thread_dispatcher
        # 真实 macOS AppKit 严禁在后台线程操作 NSWindow/NSPanel（否则触发 SIGTRAP）；
        # 注入伪框架单测默认允许任意线程，也可显式传 enforce_main_thread=True 回归校验。
        self._enforce_main_thread: bool = (
            bool(enforce_main_thread)
            if enforce_main_thread is not None
            else (not self._frameworks.has_any_injected)
        )
        self._panel: Any = None
        self._dot_view: Any = None
        self._label_field: Any = None
        self._toggle_btn: Any = None
        self._target: Any = None
        self._appkit: Any = None
        self._unavailable: bool = False
        self._panel_width: float = 447.0
        self._panel_height: float = DEFAULT_OVERLAY_HEIGHT_PT

    def set_main_thread_dispatcher(
        self, dispatcher: Callable[[Callable[[], None]], None] | None
    ) -> None:
        self._main_thread_dispatcher = dispatcher

    def _run_on_main_thread(self, fn: Callable[[], None]) -> None:
        if not self._enforce_main_thread or threading.current_thread() is threading.main_thread():
            fn()
            return
        dispatcher = self._main_thread_dispatcher
        if dispatcher is None:
            return
        try:
            dispatcher(fn)
        except Exception:
            return

    def _create_button_target(self) -> Any:
        cocoa = self._frameworks.get_injected("Cocoa")
        if cocoa is None and not self._frameworks.has_any_injected:
            try:
                cocoa = self._frameworks.get("Cocoa", init_quartz=False)
            except Exception:
                cocoa = None
        ns_object_cls = getattr(cocoa, "NSObject", None) if cocoa is not None else None
        if ns_object_cls is not None:
            target_cls = _get_or_create_overlay_button_target_class(ns_object_cls)
            target = target_cls.alloc().init()
            target._on_button_click = self._on_button_click
            return target
        return _LightweightOverlayButtonTarget(self._on_button_click)

    def _layout_subviews(self, width: float, height: float) -> None:
        if self._appkit is None:
            return
        w = max(160.0, float(width))
        h = max(18.0, float(height))
        dot_size = 10.0
        dot_y = max(2.0, (h - dot_size) / 2.0)
        btn_w = 56.0
        btn_h = max(18.0, min(22.0, h - 4.0))
        btn_y = max(2.0, (h - btn_h) / 2.0)
        btn_x = max(28.0, w - btn_w - 8.0)
        label_x = 26.0
        label_w = max(60.0, btn_x - label_x - 8.0)
        label_h = max(16.0, min(20.0, h - 4.0))
        label_y = max(2.0, (h - label_h) / 2.0)

        if self._dot_view is not None and hasattr(self._dot_view, "setFrame_"):
            self._dot_view.setFrame_(self._appkit.NSMakeRect(10.0, dot_y, dot_size, dot_size))
        if self._label_field is not None and hasattr(self._label_field, "setFrame_"):
            self._label_field.setFrame_(self._appkit.NSMakeRect(label_x, label_y, label_w, label_h))
        if self._toggle_btn is not None and hasattr(self._toggle_btn, "setFrame_"):
            self._toggle_btn.setFrame_(self._appkit.NSMakeRect(btn_x, btn_y, btn_w, btn_h))

    def _ensure_panel(self) -> bool:
        if self._panel is not None:
            return True
        if self._unavailable:
            return False
        try:
            appkit = self._frameworks.get("AppKit", init_quartz=False)
            self._appkit = appkit
            # 仅在 NSApplication 已存在时创建真实 NSPanel，避免后台纯测试线程崩溃
            if getattr(appkit, "NSApp", None) is None and hasattr(appkit, "NSApplication"):
                appkit.NSApplication.sharedApplication()

            mask = int(getattr(appkit, "NSWindowStyleMaskBorderless", 0)) | int(
                getattr(appkit, "NSWindowStyleMaskNonactivatingPanel", 1 << 7)
            )
            rect = appkit.NSMakeRect(0.0, 0.0, self._panel_width, self._panel_height)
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

            content_view = panel.contentView() if hasattr(panel, "contentView") else None
            if content_view is not None:
                # 1. 状态色点视图
                if hasattr(appkit, "NSView"):
                    dot = appkit.NSView.alloc().initWithFrame_(
                        appkit.NSMakeRect(10.0, 9.0, 10.0, 10.0)
                    )
                    if hasattr(dot, "setWantsLayer_"):
                        dot.setWantsLayer_(True)
                    layer = dot.layer() if hasattr(dot, "layer") else None
                    if layer is not None and hasattr(layer, "setCornerRadius_"):
                        layer.setCornerRadius_(5.0)
                    content_view.addSubview_(dot)
                    self._dot_view = dot

                # 2. 状态文案标签（只读无边框）
                if hasattr(appkit, "NSTextField"):
                    label = appkit.NSTextField.alloc().initWithFrame_(
                        appkit.NSMakeRect(26.0, 4.0, 340.0, 20.0)
                    )
                    if hasattr(label, "setEditable_"):
                        label.setEditable_(False)
                    if hasattr(label, "setBezeled_"):
                        label.setBezeled_(False)
                    if hasattr(label, "setDrawsBackground_"):
                        label.setDrawsBackground_(False)
                    if hasattr(label, "setSelectable_"):
                        label.setSelectable_(False)
                    content_view.addSubview_(label)
                    self._label_field = label

                # 3. 一键「暂停 / 继续」NSButton 并接线 target/action -> _on_button_click
                if hasattr(appkit, "NSButton"):
                    btn = appkit.NSButton.alloc().initWithFrame_(
                        appkit.NSMakeRect(383.0, 3.0, 56.0, 22.0)
                    )
                    if hasattr(btn, "setBezelStyle_"):
                        btn.setBezelStyle_(getattr(appkit, "NSBezelStyleRounded", 1))
                    btn.setTitle_("暂停")
                    target = self._create_button_target()
                    btn.setTarget_(target)
                    btn.setAction_("onToggleClicked:")
                    content_view.addSubview_(btn)
                    self._target = target
                    self._toggle_btn = btn

            self._panel = panel
            self._layout_subviews(self._panel_width, self._panel_height)
            return True
        except Exception:
            self._unavailable = True
            return False

    def show(self) -> None:
        def _do_show() -> None:
            if self._ensure_panel() and self._panel is not None:
                self._panel.orderFrontRegardless()

        self._run_on_main_thread(_do_show)

    def hide(self) -> None:
        def _do_hide() -> None:
            if self._panel is not None:
                self._panel.orderOut_(None)

        self._run_on_main_thread(_do_hide)

    def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
        def _do_set_frame() -> None:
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
            self._panel_width = aw
            self._panel_height = ah
            ns_rect = self._appkit.NSMakeRect(ax, ay, aw, ah)
            self._panel.setFrame_display_(ns_rect, True)
            self._layout_subviews(aw, ah)

        self._run_on_main_thread(_do_set_frame)

    def render(self, *, text: str, button_title: str, color_hex: str) -> None:
        def _do_render() -> None:
            if not self._ensure_panel() or self._panel is None:
                return
            try:
                self._panel.setTitle_(text)
            except Exception:
                pass
            if self._label_field is not None:
                try:
                    self._label_field.setStringValue_(text)
                except Exception:
                    pass
            if self._toggle_btn is not None:
                try:
                    self._toggle_btn.setTitle_(button_title)
                except Exception:
                    pass
            if self._dot_view is not None and self._appkit is not None:
                try:
                    r, g, b = _parse_hex_color(color_hex)
                    ns_color_cls = getattr(self._appkit, "NSColor", None)
                    layer = self._dot_view.layer() if hasattr(self._dot_view, "layer") else None
                    if ns_color_cls is not None and layer is not None:
                        color = ns_color_cls.colorWithCalibratedRed_green_blue_alpha_(
                            r, g, b, 1.0
                        )
                        cg_color = color.CGColor() if hasattr(color, "CGColor") else color
                        layer.setBackgroundColor_(cg_color)
                except Exception:
                    pass

        self._run_on_main_thread(_do_render)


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
        self._last_rendered: tuple[str, str, str] | None = None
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

    def set_main_thread_dispatcher(
        self, dispatcher: Callable[[Callable[[], None]], None] | None
    ) -> None:
        """注册主线程派发器（如主线程 asyncio event loop 的 call_soon_threadsafe），避免工作线程触发 AppKit SIGTRAP。"""
        setter = getattr(self._driver, "set_main_thread_dispatcher", None)
        if callable(setter):
            setter(dispatcher)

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
        prefix = f"[{state.account_name}] " if state.account_name else ""
        text = f"{prefix}{state.label or state.status}"
        button_title = "继续" if state.paused else "暂停"
        color_hex = STATUS_COLOR_HEX.get(state.status, "#64748b")
        render_sig = (text, button_title, color_hex)
        with self._lock:
            self._state = state
            if self._last_rendered == render_sig:
                return
            self._last_rendered = render_sig
        self._driver.render(text=text, button_title=button_title, color_hex=color_hex)

    def update_scheduler_summary(
        self,
        *,
        status: str,
        account_name: str = "",
        running_task_name: str | None = None,
        next_wake_at_ms: int | None = None,
        next_wake_kind: str | None = None,
        now_ms: int | None = None,
        paused: bool | None = None,
        label_override: str | None = None,
    ) -> None:
        """按角色子状态、当前运行任务与休眠倒计时分钟档低频刷新极简一行摘要。"""
        label = format_overlay_scheduler_label(
            status,
            running_task_name=running_task_name,
            next_wake_at_ms=next_wake_at_ms,
            next_wake_kind=next_wake_kind,
            now_ms=now_ms,
            label_override=label_override,
        )
        is_paused = (status == "paused") if paused is None else bool(paused)
        self.update(
            OverlayState(
                status=status,
                label=label,
                account_name=account_name,
                paused=is_paused,
            )
        )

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
