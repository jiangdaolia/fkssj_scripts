"""macOS 六端口平台适配层统一工厂函数（延迟加载 PyObjC + 权限自检，ADR-0007）。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable, Mapping

from backend.vision.calibration import LayerAHazardBoard
from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
from backend.vision.macos.activity_monitor import MacOSHumanActivityMonitor
from backend.vision.macos.input_driver import MacOSInputDriver
from backend.vision.macos.notifier import MacOSNotifier
from backend.vision.macos.ocr import AppleVisionOcrBackend
from backend.vision.macos.overlay_bar import MacOSOverlayBar, OverlayPanelDriver
from backend.vision.macos.runtime import SystemRuntimeClock, require_macos_permissions
from backend.vision.macos.window_session import (
    DEFAULT_WINDOW_TITLE_KEYWORD,
    MacOSWindowSession,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import PlatformPorts, RuntimeClock
from backend.vision.templates import VisionTemplateStore


def build_macos_platform_ports(
    *,
    title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
    template_store: VisionTemplateStore | None = None,
    seed_dir: Path | str | None = None,
    override_dir: Path | str | None = None,
    clock: RuntimeClock | None = None,
    humanized_config: HumanizedInputConfig | None = None,
    rng: random.Random | None = None,
    check_permissions: bool = True,
    use_native_overlay: bool = True,
    panel_driver: OverlayPanelDriver | None = None,
    notifier_runner: Callable[[list[str]], int] | None = None,
    frameworks: Mapping[str, Any] | None = None,
) -> PlatformPorts:
    """按需延迟装配完整的 macOS 六端口 PlatformPorts（可选执行屏幕录制/辅助功能权限预检）。"""
    injected = dict(frameworks) if frameworks is not None else None
    if check_permissions:
        require_macos_permissions(
            quartz=injected.get("Quartz") if injected else None,
            app_services=injected.get("ApplicationServices") if injected else None,
        )

    resolved_clock = SystemRuntimeClock() if clock is None else clock
    store = (
        template_store
        if template_store is not None
        else VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
    )

    window = MacOSWindowSession(
        title_keyword=title_keyword,
        clock=resolved_clock,
        frameworks=injected,
    )
    activity_monitor = MacOSHumanActivityMonitor(
        window_locator=window.locate_window,
        clock=resolved_clock,
        frameworks=injected,
    )
    window.set_script_input_window_marker(activity_monitor.mark_script_input_window)
    raw_input = MacOSInputDriver(
        geometry_provider=lambda: window.last_geometry or window.locate_window(),
        clock=resolved_clock,
        frameworks=injected,
    )
    hazard_board = LayerAHazardBoard()
    humanized_input = HumanizedInputDriver(
        inner=raw_input,
        clock=resolved_clock,
        calibration=store.calibration,
        config=humanized_config,
        rng=rng,
        activity_monitor=activity_monitor,
        hazard_board=hazard_board,
    )
    overlay_bar = MacOSOverlayBar(
        panel_driver=panel_driver,
        use_native_appkit=use_native_overlay,
        frameworks=injected,
    )
    ocr_backend = AppleVisionOcrBackend(frameworks=injected)
    vision = OpenCVVisionPipeline(
        template_store=store,
        ocr_backend=ocr_backend,
        clock=resolved_clock,
        hazard_board=hazard_board,
    )
    notifier = MacOSNotifier(command_runner=notifier_runner)

    return PlatformPorts(
        window=window,
        input_driver=humanized_input,
        activity_monitor=activity_monitor,
        overlay_bar=overlay_bar,
        vision=vision,
        clock=resolved_clock,
        notifier=notifier,
    )
