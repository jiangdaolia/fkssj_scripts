"""macOS 延迟导入平台适配层包（零模块导入期 PyObjC 依赖）。"""

from backend.vision.macos.activity_monitor import (
    KEYCODE_F12,
    KEYCODE_Q,
    MacOSHumanActivityMonitor,
)
from backend.vision.macos.factory import build_macos_platform_ports
from backend.vision.macos.input_driver import MACOS_KEYCODES, MacOSInputDriver
from backend.vision.macos.notifier import MacOSNotifier, escape_applescript_string
from backend.vision.macos.ocr import LOCKED_RECOGNITION_LANGUAGES, AppleVisionOcrBackend
from backend.vision.macos.overlay_bar import (
    DEFAULT_OVERLAY_GAP_PT,
    DEFAULT_OVERLAY_HEIGHT_PT,
    STATUS_COLOR_HEX,
    MacOSOverlayBar,
    OverlayPanelDriver,
    compute_overlay_frame_quartz,
    quartz_rect_to_appkit_rect,
)
from backend.vision.macos.runtime import (
    MACOS_FRAMEWORK_MODULES,
    SCRIPT_EVENT_USER_DATA_TAG,
    MacOSPermissionError,
    MacOSPermissions,
    MacOSPlatformError,
    MissingMacOSDependencyError,
    SystemRuntimeClock,
    build_permission_guidance,
    check_macos_permissions,
    load_macos_framework,
    probe_macos_framework_availability,
    require_macos_permissions,
)
from backend.vision.macos.window_session import (
    DEFAULT_WINDOW_TITLE_KEYWORD,
    SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
    TARGET_WECHAT_OWNERS,
    MacOSWindowSession,
    compute_safe_titlebar_click_point,
    decode_bgra_buffer_with_stride,
    find_point_occluders_in_cg_list,
    select_game_window_from_cg_list,
)

__all__ = [
    "AppleVisionOcrBackend",
    "DEFAULT_OVERLAY_GAP_PT",
    "DEFAULT_OVERLAY_HEIGHT_PT",
    "DEFAULT_WINDOW_TITLE_KEYWORD",
    "KEYCODE_F12",
    "KEYCODE_Q",
    "LOCKED_RECOGNITION_LANGUAGES",
    "MACOS_FRAMEWORK_MODULES",
    "MACOS_KEYCODES",
    "MacOSHumanActivityMonitor",
    "MacOSInputDriver",
    "MacOSNotifier",
    "MacOSOverlayBar",
    "MacOSPermissionError",
    "MacOSPermissions",
    "MacOSPlatformError",
    "MacOSWindowSession",
    "MissingMacOSDependencyError",
    "OverlayPanelDriver",
    "SCRIPT_EVENT_USER_DATA_TAG",
    "SIDEBAR_EXPANDED_ASPECT_THRESHOLD",
    "STATUS_COLOR_HEX",
    "SystemRuntimeClock",
    "TARGET_WECHAT_OWNERS",
    "build_macos_platform_ports",
    "build_permission_guidance",
    "check_macos_permissions",
    "compute_overlay_frame_quartz",
    "compute_safe_titlebar_click_point",
    "decode_bgra_buffer_with_stride",
    "escape_applescript_string",
    "find_point_occluders_in_cg_list",
    "load_macos_framework",
    "probe_macos_framework_availability",
    "quartz_rect_to_appkit_rect",
    "require_macos_permissions",
    "select_game_window_from_cg_list",
]
