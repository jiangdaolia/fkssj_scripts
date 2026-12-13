"""macOS 平台延迟导入基础设施、TCC 权限自检中文引导与系统时钟实现（ADR-0007）。

模块加载期绝不导入任何 PyObjC / Quartz / ScreenCaptureKit / Vision / AppKit 框架。
仅在实际运行 macOS 适配能力时按需延迟加载，并在非 macOS 平台、缺少 PyObjC 依赖或
缺少屏幕录制 / 辅助功能权限时抛出结构化中文引导异常。
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from backend.vision.ports import InterruptCheck, OperationInterruptedError

# 脚本自身注入 Quartz CGEvent 时写入 kCGEventSourceUserData 的唯一签名（ASCII "FKSS"），
# 供 HumanActivityMonitor 精准过滤脚本事件，避免自触发人工退让。
SCRIPT_EVENT_USER_DATA_TAG: int = 0x464B5353

MACOS_FRAMEWORK_MODULES: tuple[str, ...] = (
    "Quartz",
    "ApplicationServices",
    "ScreenCaptureKit",
    "Vision",
    "Cocoa",
    "AppKit",
    "CoreMedia",
    "objc",
)

_PERMISSION_LABELS: dict[str, str] = {
    "screen_recording": "屏幕录制（Screen Recording）",
    "accessibility": "辅助功能（Accessibility）",
}


class MacOSPlatformError(RuntimeError):
    """macOS 平台适配层基础错误（非 macOS 运行环境、缺失框架或权限不足）。"""


class MissingMacOSDependencyError(MacOSPlatformError):
    """缺少 PyObjC macOS 框架可选依赖时抛出。"""

    def __init__(self, framework: str, detail: str = "") -> None:
        self.framework = str(framework)
        suffix = f"（原始错误：{detail}）" if detail else ""
        super().__init__(
            f"缺少 macOS 视觉适配依赖框架 {self.framework!r}。"
            f"请在本机 macOS 环境执行 `uv sync --extra macos` 安装 PyObjC 可选依赖后重试{suffix}。"
        )


@dataclass(frozen=True)
class MacOSPermissions:
    """macOS TCC 权限只读预检结果。"""

    screen_recording: bool
    accessibility: bool
    missing: tuple[str, ...]
    guidance: str = ""

    @property
    def all_granted(self) -> bool:
        return self.screen_recording and self.accessibility

    def to_dict(self) -> dict[str, Any]:
        return {
            "screenRecording": self.screen_recording,
            "accessibility": self.accessibility,
            "allGranted": self.all_granted,
            "missing": list(self.missing),
            "guidance": self.guidance,
        }


class MacOSPermissionError(MacOSPlatformError):
    """缺少 macOS 屏幕录制或辅助功能权限时抛出，附清晰中文引导。"""

    def __init__(self, permissions: MacOSPermissions) -> None:
        self.permissions = permissions
        super().__init__(permissions.guidance)


def load_macos_framework(
    module_name: str,
    *,
    platform_name: str | None = None,
    importer: Callable[[str], Any] | None = None,
) -> Any:
    """按需延迟导入单个 macOS PyObjC 框架模块，非 macOS 或缺失依赖时给出中文引导。"""
    current_platform = sys.platform if platform_name is None else str(platform_name)
    if current_platform != "darwin":
        raise MacOSPlatformError(
            f"当前运行平台为 {current_platform!r}，真实微信桌面视觉适配层仅支持 macOS（darwin）；"
            "在非 macOS 或 CI 环境中请使用离线测试基座（PlatformPorts 依赖注入）或 CLI --frame 离线模式。"
        )
    import_fn = importlib.import_module if importer is None else importer
    try:
        return import_fn(module_name)
    except ImportError as exc:
        raise MissingMacOSDependencyError(module_name, str(exc)) from exc


def build_permission_guidance(missing: tuple[str, ...]) -> str:
    """构造面向用户的 macOS 系统设置中文授权引导。"""
    if not missing:
        return ""
    labels = "、".join(_PERMISSION_LABELS.get(item, item) for item in missing)
    return (
        f"缺少 macOS 必需系统权限：{labels}。"
        "请打开「系统设置 -> 隐私与安全性」，分别为当前运行本服务的终端或宿主应用勾选对应权限，"
        "并在授权后重新启动终端/后端进程。"
    )


def check_macos_permissions(
    *,
    quartz: Any | None = None,
    app_services: Any | None = None,
) -> MacOSPermissions:
    """只读预检 macOS 屏幕录制（CGPreflightScreenCaptureAccess）与辅助功能（AXIsProcessTrusted）。"""
    q_mod = quartz if quartz is not None else load_macos_framework("Quartz")
    as_mod = app_services if app_services is not None else load_macos_framework("ApplicationServices")

    screen_ok = bool(q_mod.CGPreflightScreenCaptureAccess())
    ax_ok = bool(as_mod.AXIsProcessTrusted())

    missing_list: list[str] = []
    if not screen_ok:
        missing_list.append("screen_recording")
    if not ax_ok:
        missing_list.append("accessibility")
    missing = tuple(missing_list)
    return MacOSPermissions(
        screen_recording=screen_ok,
        accessibility=ax_ok,
        missing=missing,
        guidance=build_permission_guidance(missing),
    )


def require_macos_permissions(
    *,
    quartz: Any | None = None,
    app_services: Any | None = None,
) -> MacOSPermissions:
    """校验全部 macOS 必需权限；任一缺失则抛出携带中文指引的 MacOSPermissionError。"""
    perms = check_macos_permissions(quartz=quartz, app_services=app_services)
    if not perms.all_granted:
        raise MacOSPermissionError(perms)
    return perms


def probe_macos_framework_availability(
    *,
    platform_name: str | None = None,
    importer: Callable[[str], Any] | None = None,
) -> dict[str, bool]:
    """探测各 macOS PyObjC 框架的可用性（用于 CLI doctor 体检，不抛出异常）。"""
    current_platform = sys.platform if platform_name is None else str(platform_name)
    if current_platform != "darwin":
        return {name: False for name in MACOS_FRAMEWORK_MODULES}
    result: dict[str, bool] = {}
    for name in MACOS_FRAMEWORK_MODULES:
        try:
            load_macos_framework(name, platform_name=current_platform, importer=importer)
            result[name] = True
        except MacOSPlatformError:
            result[name] = False
    return result


class SystemRuntimeClock:
    """实现 RuntimeClock Protocol 的真实单调/墙钟系统时钟（支持 50~100ms 可中断切片睡眠）。"""

    def __init__(
        self,
        *,
        monotonic_fn: Callable[[], float] | None = None,
        wall_ms_fn: Callable[[], int] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._monotonic_fn = time.monotonic if monotonic_fn is None else monotonic_fn
        self._wall_ms_fn = (
            (lambda: int(time.time() * 1000)) if wall_ms_fn is None else wall_ms_fn
        )
        self._sleep_fn = time.sleep if sleep_fn is None else sleep_fn

    def monotonic(self) -> float:
        return float(self._monotonic_fn())

    def now_ms(self) -> int:
        return int(self._wall_ms_fn())

    def sleep_interruptible(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None = None,
        slice_s: float = 0.05,
    ) -> float:
        remaining = max(0.0, float(duration_s))
        step = max(0.005, float(slice_s))
        start = self.monotonic()

        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)

        while remaining > 1e-9:
            dt = min(step, remaining)
            self._sleep_fn(dt)
            remaining -= dt
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)

        return max(0.0, self.monotonic() - start)

    async def sleep_async_interruptible(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None = None,
        slice_s: float = 0.05,
    ) -> float:
        """非阻塞异步切片可中断等待：默认真实时钟使用 asyncio.sleep，自定义阻塞 sleep_fn 下沉至工作线程。"""
        if self._sleep_fn is not time.sleep:
            return await asyncio.to_thread(
                self.sleep_interruptible,
                duration_s,
                interrupt_check=interrupt_check,
                slice_s=slice_s,
            )

        remaining = max(0.0, float(duration_s))
        step = max(0.005, float(slice_s))
        start = self.monotonic()

        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)

        while remaining > 1e-9:
            dt = min(step, remaining)
            await asyncio.sleep(dt)
            remaining -= dt
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)

        return max(0.0, self.monotonic() - start)
