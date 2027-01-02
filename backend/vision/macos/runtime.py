"""macOS 平台延迟导入基础设施、TCC 权限自检中文引导与系统时钟实现（ADR-0007）。

模块加载期绝不导入任何 PyObjC / Quartz / ScreenCaptureKit / Vision / AppKit 框架。
仅在实际运行 macOS 适配能力时按需延迟加载，并在非 macOS 平台、缺少 PyObjC 依赖或
缺少屏幕录制 / 辅助功能权限时抛出结构化中文引导异常。
"""

from __future__ import annotations

import asyncio
import importlib
import math
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from backend.vision.ports import InterruptCheck, OperationInterruptedError, PlatformError
from backend.vision.primitives import sleep_interruptible_loop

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


class MacOSPlatformError(PlatformError):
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


class MacOSFrameworkLoader:
    """macOS 平台层共享 PyObjC 框架懒加载器与 Quartz 窗口服务器单次初始化守卫。

    收口 `input_driver` / `ocr` / `activity_monitor` / `overlay_bar` / `window_*` 共用的
    注入框架查找、按需懒导入缓存与首次 `Quartz.CGMainDisplayID()` 窗口服务器初始化逻辑。
    """

    def __init__(self, frameworks: Mapping[str, Any] | None = None) -> None:
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        self._quartz_initialized: bool = False

    @property
    def injected(self) -> Mapping[str, Any]:
        return self._injected

    @property
    def has_any_injected(self) -> bool:
        return bool(self._injected)

    def get_injected(self, name: str) -> Any | None:
        return self._injected.get(name)

    def get(self, name: str, *, init_quartz: bool = True) -> Any:
        if name in self._injected:
            mod = self._injected[name]
        elif name in self._loaded:
            mod = self._loaded[name]
        else:
            mod = load_macos_framework(name)
            self._loaded[name] = mod
        if init_quartz and name == "Quartz" and not self._quartz_initialized:
            if hasattr(mod, "CGMainDisplayID"):
                mod.CGMainDisplayID()
            self._quartz_initialized = True
        return mod

    def quartz(self) -> Any:
        return self.get("Quartz", init_quartz=True)


def post_signed_cg_event(quartz: Any, event: Any) -> None:
    """为合成 CGEvent 写入 `SCRIPT_EVENT_USER_DATA_TAG` 脚本签名并投递至 `kCGHIDEventTap`。"""
    if hasattr(quartz, "CGEventSetIntegerValueField") and hasattr(
        quartz, "kCGEventSourceUserData"
    ):
        quartz.CGEventSetIntegerValueField(
            event, quartz.kCGEventSourceUserData, SCRIPT_EVENT_USER_DATA_TAG
        )
    quartz.CGEventPost(quartz.kCGHIDEventTap, event)


def post_signed_mouse_event(
    quartz: Any,
    event_type: int,
    x_pt: float,
    y_pt: float,
) -> None:
    """统一构造并投递带 `SCRIPT_EVENT_USER_DATA_TAG` 签名的 Quartz 鼠标事件（左键坐标）。"""
    pt = quartz.CGPointMake(float(x_pt), float(y_pt))
    ev = quartz.CGEventCreateMouseEvent(None, event_type, pt, quartz.kCGMouseButtonLeft)
    post_signed_cg_event(quartz, ev)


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


_LSAPPINFO_QUOTED_NAME_RE = re.compile(r'^\s*"([^"]+)"\s+ASN:', re.MULTILINE)
_LSAPPINFO_UNQUOTED_NAME_RE = re.compile(r"^\s*([^\s\"][^\r\n]*?)\s+ASN:", re.MULTILINE)
_LSAPPINFO_DISPLAY_NAME_RE = re.compile(r'^\s*"?LSDisplayName"?\s*=\s*"([^"]+)"', re.MULTILINE)
_LSAPPINFO_PID_RE = re.compile(r"\bpid\s*=\s*(\d+)\b")

DEFAULT_FRONTMOST_CACHE_TTL_S: float = 0.25

_FRONTMOST_CACHE_LOCK = threading.Lock()
_FRONTMOST_CACHE_VALUE: tuple[str | None, int | None] | None = None
_FRONTMOST_CACHE_EXPIRES_AT: float = -math.inf
_FRONTMOST_CACHE_GENERATION: int = 0


def clear_frontmost_app_cache() -> None:
    """立即清空 `lsappinfo` 前台应用 TTL 缓存（供窗口主动前置后立即刷新与单测隔离）。"""
    global _FRONTMOST_CACHE_VALUE, _FRONTMOST_CACHE_EXPIRES_AT, _FRONTMOST_CACHE_GENERATION
    with _FRONTMOST_CACHE_LOCK:
        _FRONTMOST_CACHE_VALUE = None
        _FRONTMOST_CACHE_EXPIRES_AT = -math.inf
        _FRONTMOST_CACHE_GENERATION += 1


def parse_lsappinfo_frontmost_output(text: str) -> tuple[str | None, int | None]:
    """解析 `lsappinfo info -only pid -only name <asn>` 的文本输出，返回 `(app_name, pid)`。"""
    if not text or not isinstance(text, str):
        return (None, None)

    name: str | None = None
    quoted_match = _LSAPPINFO_QUOTED_NAME_RE.search(text)
    if quoted_match is not None:
        candidate = quoted_match.group(1).strip()
        if candidate and candidate != "[ NULL ]":
            name = candidate
    else:
        unquoted_match = _LSAPPINFO_UNQUOTED_NAME_RE.search(text)
        if unquoted_match is not None:
            candidate = unquoted_match.group(1).strip()
            if candidate and not candidate.startswith("ASN:") and candidate != "[ NULL ]":
                name = candidate
        if name is None:
            display_match = _LSAPPINFO_DISPLAY_NAME_RE.search(text)
            if display_match is not None:
                candidate = display_match.group(1).strip()
                if candidate and candidate != "[ NULL ]":
                    name = candidate

    pid: int | None = None
    pid_match = _LSAPPINFO_PID_RE.search(text)
    if pid_match is not None:
        parsed_pid = int(pid_match.group(1))
        if parsed_pid > 0:
            pid = parsed_pid

    return (name, pid)


def _run_lsappinfo_command(
    cmd: list[str],
    *,
    runner: Callable[[list[str], float], Any] | None,
    timeout_s: float,
) -> tuple[int, str] | None:
    try:
        if runner is None:
            proc = subprocess.run(
                cmd,
                check=False,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return (int(proc.returncode), str(proc.stdout or ""))
        result = runner(cmd, timeout_s)
    except Exception:
        return None

    if isinstance(result, tuple) and len(result) == 2:
        try:
            return (int(result[0]), str(result[1] or ""))
        except Exception:
            return None
    if hasattr(result, "returncode") and hasattr(result, "stdout"):
        try:
            return (int(result.returncode), str(result.stdout or ""))
        except Exception:
            return None
    return None


def query_lsappinfo_frontmost_app(
    *,
    runner: Callable[[list[str], float], Any] | None = None,
    timeout_s: float = 1.0,
    ttl_s: float = DEFAULT_FRONTMOST_CACHE_TTL_S,
    use_cache: bool | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> tuple[str | None, int | None]:
    """通过 `lsappinfo` 跨线程查询 macOS 当前系统前台应用的 `(name, pid)`，带 250ms 线程安全 TTL 缓存。

    - 真实运行态（`runner is None` 且未显式禁用缓存）默认启用 `ttl_s=0.25s` 短 TTL 缓存，
      大幅消除 50ms 轮询切片内重复 fork 子进程开销，同时保持 `<= 250ms` 切窗感知；
    - 显式传入自定义 `runner` 时默认关闭全局缓存（`use_cache is None` -> `False`）防测试串味，
      传 `use_cache=True` 可配合 `clock_fn` / `ttl_s` 精确验证缓存命中与失效。
    """
    global _FRONTMOST_CACHE_VALUE, _FRONTMOST_CACHE_EXPIRES_AT
    eff_ttl = max(0.0, float(ttl_s))
    eff_use_cache = (runner is None) if use_cache is None else bool(use_cache)
    now_fn = time.monotonic if clock_fn is None else clock_fn
    cache_gen = -1

    if eff_use_cache and eff_ttl > 0.0:
        now = float(now_fn())
        with _FRONTMOST_CACHE_LOCK:
            if _FRONTMOST_CACHE_VALUE is not None and now < _FRONTMOST_CACHE_EXPIRES_AT:
                return _FRONTMOST_CACHE_VALUE
            cache_gen = _FRONTMOST_CACHE_GENERATION

    timeout = max(0.05, float(timeout_s))
    front_res = _run_lsappinfo_command(
        ["lsappinfo", "front"],
        runner=runner,
        timeout_s=timeout,
    )
    if front_res is None:
        return (None, None)
    front_rc, front_stdout = front_res
    if front_rc != 0:
        return (None, None)

    asn = ""
    for raw_line in front_stdout.splitlines():
        stripped = raw_line.strip()
        if stripped:
            asn = stripped
            break
    if not asn:
        return (None, None)

    info_res = _run_lsappinfo_command(
        ["lsappinfo", "info", "-only", "pid", "-only", "name", asn],
        runner=runner,
        timeout_s=timeout,
    )
    if info_res is None:
        return (None, None)
    info_rc, info_stdout = info_res
    if info_rc != 0:
        return (None, None)
    parsed = parse_lsappinfo_frontmost_output(info_stdout)
    if (
        eff_use_cache
        and eff_ttl > 0.0
        and (parsed[0] is not None or parsed[1] is not None)
    ):
        expires_at = float(now_fn()) + eff_ttl
        with _FRONTMOST_CACHE_LOCK:
            if _FRONTMOST_CACHE_GENERATION == cache_gen:
                _FRONTMOST_CACHE_VALUE = parsed
                _FRONTMOST_CACHE_EXPIRES_AT = expires_at
    return parsed


def _read_frontmost_from_workspace(ws_mod: Any) -> tuple[str | None, int | None]:
    if ws_mod is None or not hasattr(ws_mod, "NSWorkspace"):
        return (None, None)
    try:
        workspace = ws_mod.NSWorkspace.sharedWorkspace()
        front_app = workspace.frontmostApplication() if workspace is not None else None
        if front_app is None:
            return (None, None)
        front_name = str(front_app.localizedName() or "") or None
        front_pid_raw = front_app.processIdentifier()
        front_pid = int(front_pid_raw) if front_pid_raw is not None else None
        return (front_name, front_pid)
    except Exception:
        return (None, None)


def resolve_frontmost_app(
    frameworks_injected: Mapping[str, Any],
    *,
    framework_loader: Callable[[str], Any],
    frontmost_probe: Callable[[], tuple[str | None, int | None]] | None = None,
    ttl_s: float | None = None,
    use_cache: bool | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> tuple[str | None, int | None]:
    """统一解析系统前台应用 `(name, pid)`：
    1. 显式注入 `frontmost_probe` 时优先调用（不走全局缓存）；
    2. 测试通过 `frameworks` 显式注入 `AppKit` 或 `Cocoa` 时直接读注入的 `NSWorkspace`（零子进程、不走全局缓存）；
    3. 真实 macOS 运行态优先走 `query_lsappinfo_frontmost_app()`（默认 250ms TTL 缓存）规避 AppKit 主 RunLoop 缓存，
       仅当返回 `(None, None)` 时回退 `NSWorkspace.sharedWorkspace().frontmostApplication()`。
    """
    if frontmost_probe is not None:
        try:
            raw_name, raw_pid = frontmost_probe()
            name = (str(raw_name) or None) if raw_name is not None else None
            pid = int(raw_pid) if raw_pid is not None else None
            return (name, pid)
        except Exception:
            return (None, None)

    if "AppKit" in frameworks_injected or "Cocoa" in frameworks_injected:
        ws_mod: Any | None = None
        if "AppKit" in frameworks_injected and hasattr(frameworks_injected["AppKit"], "NSWorkspace"):
            ws_mod = frameworks_injected["AppKit"]
        elif "Cocoa" in frameworks_injected and hasattr(frameworks_injected["Cocoa"], "NSWorkspace"):
            ws_mod = frameworks_injected["Cocoa"]
        return _read_frontmost_from_workspace(ws_mod)

    if ttl_s is None and use_cache is None and clock_fn is None:
        live_name, live_pid = query_lsappinfo_frontmost_app()
    else:
        query_kwargs: dict[str, Any] = {}
        if ttl_s is not None:
            query_kwargs["ttl_s"] = ttl_s
        if use_cache is not None:
            query_kwargs["use_cache"] = use_cache
        if clock_fn is not None:
            query_kwargs["clock_fn"] = clock_fn
        live_name, live_pid = query_lsappinfo_frontmost_app(**query_kwargs)
    if live_name is not None or live_pid is not None:
        return (live_name, live_pid)

    for fw_name in ("AppKit", "Cocoa"):
        try:
            ws_mod = framework_loader(fw_name)
        except Exception:
            continue
        if hasattr(ws_mod, "NSWorkspace"):
            return _read_frontmost_from_workspace(ws_mod)
    return (None, None)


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
        use_deadline = self._sleep_fn is time.sleep and self._monotonic_fn is time.monotonic
        return sleep_interruptible_loop(
            duration_s=duration_s,
            sleep_step_fn=self._sleep_fn,
            monotonic_fn=self.monotonic,
            interrupt_check=interrupt_check,
            slice_s=slice_s,
            use_deadline=use_deadline,
        )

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

        if self._monotonic_fn is time.monotonic:
            deadline = start + remaining
            while True:
                left = deadline - self.monotonic()
                if left <= 1e-9:
                    break
                await asyncio.sleep(min(step, left))
                if interrupt_check is not None:
                    reason = interrupt_check()
                    if reason is not None:
                        raise OperationInterruptedError(reason, signal_kind=reason)
            return max(0.0, self.monotonic() - start)

        while remaining > 1e-9:
            dt = min(step, remaining)
            await asyncio.sleep(dt)
            remaining -= dt
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)

        return max(0.0, self.monotonic() - start)
