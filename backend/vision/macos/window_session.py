"""macOS WeChat.app 窗口定位、同 PID AXRaise 置顶与 ScreenCaptureKit 捕获会话（ADR-0001 / ADR-0007）。

严格延迟导入 Quartz / ApplicationServices / Cocoa / ScreenCaptureKit / CoreMedia / objc，
支持依赖注入伪框架桩以便在 Linux/macOS CI 中零权限、零 WeChat.app 单元测试。
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.calibration import (
    REF_CANVAS_H,
    REF_CANVAS_W,
    REF_TITLEBAR_HEIGHT_PT,
    SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
    detect_fullscreen_canvas_roi,
    normalize_to_ref_frame,
)
from backend.vision.macos.runtime import (
    SCRIPT_EVENT_USER_DATA_TAG,
    clear_frontmost_app_cache,
    load_macos_framework,
    resolve_frontmost_app,
)
from backend.vision.ports import (
    CapturedFrame,
    ForegroundRaiseDiagnostics,
    ForegroundRaiseHitLayer,
    InterruptCheck,
    OperationInterruptedError,
    RuntimeClock,
    WindowGeometry,
    WindowGeometryInvalidError,
    validate_window_geometry,
)

TARGET_WECHAT_OWNERS: tuple[str, ...] = ("微信", "WeChat", "WeChatAppEx", "小程序")
DEFAULT_WINDOW_TITLE_KEYWORD: str = "疯狂水世界"
CV_PIXEL_FORMAT_32BGRA: int = 0x42475241  # FourCC 'BGRA'
TITLEBAR_HEIGHT_PT: float = REF_TITLEBAR_HEIGHT_PT
TITLEBAR_LEFT_SAFE_MARGIN_PT: float = 100.0
TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT: float = 80.0
TITLEBAR_RIGHT_SAFE_MARGIN_PT: float = 150.0
DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S: float = 0.25
TITLEBAR_CLICK_SETTLE_S: float = 0.015
TITLEBAR_CLICK_HOLD_S: float = 0.035
WECHAT_BUNDLE_ID: str = "com.tencent.xinWeChat"


def _default_command_runner(cmd: list[str]) -> int:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return int(proc.returncode)
    except Exception:
        return 1


def decode_bgra_buffer_with_stride(
    raw_bytes: bytes | bytearray | memoryview,
    *,
    width: int,
    height: int,
    bytes_per_row: int,
) -> np.ndarray:
    """将含 IOSurface / CGImage 行对齐填充字节的 32-bit BGRA 缓冲区安全解码为紧凑 BGR ndarray。"""
    iw = int(width)
    ih = int(height)
    bpr = int(bytes_per_row)
    if iw <= 0 or ih <= 0:
        raise ValueError(f"Invalid image dimensions: {iw}x{ih}")
    if bpr < iw * 4:
        raise ValueError(f"bytes_per_row ({bpr}) must be >= width * 4 ({iw * 4})")
    needed = ih * bpr
    buf = memoryview(raw_bytes)
    if len(buf) < needed:
        raise ValueError(f"Buffer too small: got {len(buf)} bytes, expected >= {needed}")

    arr = np.frombuffer(buf[:needed], dtype=np.uint8).reshape((ih, bpr))
    bgra = arr[:, : iw * 4].reshape((ih, iw, 4))
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def _is_same_frame_wechat_twin(
    *,
    prev_pid: int,
    prev_owner: str,
    prev_bounds: tuple[float, float, float, float],
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
) -> bool:
    """判断上层窗口是否为与目标窗口共框（<4pt）且归属同 PID 或微信家族的双生壳窗口。"""
    px, py, pw, ph = prev_bounds
    x_pt, y_pt, w_pt, h_pt = target_bounds
    same_frame = (
        abs(px - x_pt) < 4.0
        and abs(py - y_pt) < 4.0
        and abs(pw - w_pt) < 4.0
        and abs(ph - h_pt) < 4.0
    )
    if not same_frame:
        return False
    same_pid = target_pid > 0 and prev_pid == target_pid
    in_wechat_family = any(tok in prev_owner for tok in target_owners)
    return same_pid or in_wechat_family


def _is_wechat_fullscreen_chrome_overlay(
    *,
    prev_pid: int,
    prev_owner: str,
    prev_name: str,
    prev_bounds: tuple[float, float, float, float],
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
) -> bool:
    """判断上层窗口是否为微信全屏态自带的无标题顶栏/菜单栏壳窗口（如 44pt 浮动顶栏或 30pt 菜单栏占位）。"""
    if prev_name:
        return False
    px, py, pw, ph = prev_bounds
    x_pt, y_pt, w_pt, _h_pt = target_bounds
    same_pid = target_pid > 0 and prev_pid == target_pid
    in_wechat_family = any(tok in prev_owner for tok in target_owners)
    if not (same_pid or in_wechat_family):
        return False
    same_x_and_w = abs(px - x_pt) < 4.0 and abs(pw - w_pt) < 4.0
    if not same_x_and_w:
        return False
    return ph <= (TITLEBAR_HEIGHT_PT + 4.0) and py <= (y_pt + TITLEBAR_HEIGHT_PT)


def _matches_display_fullscreen(
    bounds: tuple[float, float, float, float],
    display_bounds: Sequence[tuple[float, float, float, float]] | None,
) -> bool:
    """判断窗口逻辑边界是否与任一显示器全屏边界匹配（允许 <= 2pt 舍入误差）。"""
    if not display_bounds:
        return False
    x_pt, y_pt, w_pt, h_pt = bounds
    for dx, dy, dw, dh in display_bounds:
        if dw <= 0.0 or dh <= 0.0:
            continue
        if (
            abs(x_pt - dx) <= 2.0
            and abs(y_pt - dy) <= 2.0
            and abs(w_pt - dw) <= 2.0
            and abs(h_pt - dh) <= 2.0
        ):
            return True
    return False


def _iter_upper_layer0_windows(
    upper_windows: Sequence[Mapping[str, Any]],
    *,
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
) -> Iterator[tuple[str, float, float, float, float]]:
    """迭代目标窗口上方的层-0 候选遮挡窗口，跳过 ignore_pids、零尺寸、微信同框双生壳与全屏顶栏壳。"""
    for prev in upper_windows:
        if int(prev.get("kCGWindowLayer", -1)) != 0:
            continue
        prev_pid = int(prev.get("kCGWindowOwnerPID", -1) or -1)
        if prev_pid in ignore_pids:
            continue
        pb = prev.get("kCGWindowBounds") or {}
        px = float(pb.get("X", 0.0) or 0.0)
        py = float(pb.get("Y", 0.0) or 0.0)
        pw = float(pb.get("Width", 0.0) or 0.0)
        ph = float(pb.get("Height", 0.0) or 0.0)
        if pw <= 0.0 or ph <= 0.0:
            continue
        p_owner = str(prev.get("kCGWindowOwnerName", "") or "")
        p_name = str(prev.get("kCGWindowName", "") or "")
        if _is_same_frame_wechat_twin(
            prev_pid=prev_pid,
            prev_owner=p_owner,
            prev_bounds=(px, py, pw, ph),
            target_pid=target_pid,
            target_bounds=target_bounds,
            target_owners=target_owners,
        ):
            continue
        if _is_wechat_fullscreen_chrome_overlay(
            prev_pid=prev_pid,
            prev_owner=p_owner,
            prev_name=p_name,
            prev_bounds=(px, py, pw, ph),
            target_pid=target_pid,
            target_bounds=target_bounds,
            target_owners=target_owners,
        ):
            continue
        yield (f"{p_owner}:{p_name}", px, py, pw, ph)


def select_game_window_from_cg_list(
    cg_windows: Sequence[Mapping[str, Any]],
    *,
    title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
    display_bounds: Sequence[tuple[float, float, float, float]] | None = None,
) -> WindowGeometry | None:
    """从 Quartz CGWindowListCopyWindowInfo 列表筛选《疯狂水世界》小游戏窗口并计算 Z 序遮挡。"""
    ordered_all = list(cg_windows or ())
    preferred: list[tuple[int, Mapping[str, Any]]] = []
    fallback: list[tuple[int, Mapping[str, Any]]] = []

    for idx, win in enumerate(ordered_all):
        if int(win.get("kCGWindowLayer", -1)) != 0:
            continue
        owner = str(win.get("kCGWindowOwnerName", "") or "")
        title = str(win.get("kCGWindowName", "") or "")
        bounds = win.get("kCGWindowBounds") or {}
        ww = float(bounds.get("Width", 0.0) or 0.0)
        wh = float(bounds.get("Height", 0.0) or 0.0)
        if ww < 240.0 or wh < 300.0:
            continue
        if title_keyword and title_keyword not in title:
            continue
        if any(tok in owner for tok in target_owners):
            preferred.append((idx, win))
        else:
            fallback.append((idx, win))

    chosen_list = preferred or fallback
    if not chosen_list:
        return None

    chosen_idx, chosen = chosen_list[0]
    chosen_pid = int(chosen["kCGWindowOwnerPID"])
    b = chosen.get("kCGWindowBounds") or {}
    x_pt = float(b.get("X", 0.0) or 0.0)
    y_pt = float(b.get("Y", 0.0) or 0.0)
    w_pt = float(b.get("Width", 0.0) or 0.0)
    h_pt = float(b.get("Height", 0.0) or 0.0)
    is_fullscreen = _matches_display_fullscreen((x_pt, y_pt, w_pt, h_pt), display_bounds)

    occluders: list[str] = []
    for label, px, py, pw, ph in _iter_upper_layer0_windows(
        ordered_all[:chosen_idx],
        target_pid=chosen_pid,
        target_bounds=(x_pt, y_pt, w_pt, h_pt),
        target_owners=target_owners,
        ignore_pids=ignore_pids,
    ):
        ix1, iy1 = max(x_pt, px), max(y_pt, py)
        ix2, iy2 = min(x_pt + w_pt, px + pw), min(y_pt + h_pt, py + ph)
        if ix2 > ix1 and iy2 > iy1:
            occluders.append(label)

    return WindowGeometry(
        window_id=int(chosen["kCGWindowNumber"]),
        pid=chosen_pid,
        owner=str(chosen.get("kCGWindowOwnerName", "") or ""),
        title=str(chosen.get("kCGWindowName", "") or ""),
        x_pt=x_pt,
        y_pt=y_pt,
        w_pt=w_pt,
        h_pt=h_pt,
        sidebar_expanded=(
            False
            if is_fullscreen
            else (w_pt / max(1.0, h_pt)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        ),
        z_occluded_by=occluders,
        is_fullscreen=is_fullscreen,
    )


def compute_safe_titlebar_click_point(geom: WindowGeometry) -> tuple[float, float] | None:
    """计算顶部 44pt 白色标题栏安全中段点击坐标 (x_pt, y_pt)，避开左右系统/微信控件；过窄或过矮返回 None。"""
    if geom.w_pt <= 0.0 or geom.h_pt < TITLEBAR_HEIGHT_PT:
        return None
    y_pt = float(geom.y_pt) + TITLEBAR_HEIGHT_PT * 0.5
    right_safe = float(geom.x_pt) + float(geom.w_pt) - TITLEBAR_RIGHT_SAFE_MARGIN_PT
    if geom.sidebar_expanded:
        canvas_w_pt = max(0.0, float(geom.h_pt) - TITLEBAR_HEIGHT_PT) * (
            REF_CANVAS_W / REF_CANVAS_H
        )
        canvas_left_pt = max(0.0, float(geom.w_pt) - canvas_w_pt)
        left_safe = max(
            float(geom.x_pt) + TITLEBAR_LEFT_SAFE_MARGIN_PT,
            float(geom.x_pt) + canvas_left_pt + TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT,
        )
    else:
        left_safe = float(geom.x_pt) + TITLEBAR_LEFT_SAFE_MARGIN_PT
    if right_safe <= left_safe:
        return None
    return ((left_safe + right_safe) * 0.5, y_pt)


def find_point_occluders_in_cg_list(
    cg_windows: Sequence[Mapping[str, Any]],
    target_geom: WindowGeometry,
    point_pt: tuple[float, float],
    *,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
) -> list[str]:
    """在最新 CG 窗口列表中检测位于 target_geom 之上、且覆盖指定屏幕坐标 point_pt 的全部层-0窗口。"""
    ordered_all = list(cg_windows or ())
    chosen_idx: int | None = None
    for idx, win in enumerate(ordered_all):
        if int(win.get("kCGWindowNumber", -1) or -1) == int(target_geom.window_id):
            chosen_idx = idx
            break
    if chosen_idx is None:
        for idx, win in enumerate(ordered_all):
            if int(win.get("kCGWindowLayer", -1)) != 0:
                continue
            if int(win.get("kCGWindowOwnerPID", -1) or -1) == int(target_geom.pid) and (
                target_geom.title and target_geom.title in str(win.get("kCGWindowName", "") or "")
            ):
                chosen_idx = idx
                break
    if chosen_idx is None:
        return ["<target_window_not_found>"]

    px_target, py_target = float(point_pt[0]), float(point_pt[1])
    x_pt = float(target_geom.x_pt)
    y_pt = float(target_geom.y_pt)
    w_pt = float(target_geom.w_pt)
    h_pt = float(target_geom.h_pt)

    occluders: list[str] = []
    for label, px, py, pw, ph in _iter_upper_layer0_windows(
        ordered_all[:chosen_idx],
        target_pid=int(target_geom.pid),
        target_bounds=(x_pt, y_pt, w_pt, h_pt),
        target_owners=TARGET_WECHAT_OWNERS,
        ignore_pids=ignore_pids,
    ):
        if px <= px_target <= px + pw and py <= py_target <= py + ph:
            occluders.append(label)
    return occluders


_STREAM_OUTPUT_CLS_LOCK = threading.Lock()
_STREAM_OUTPUT_CLS_BY_BASE: dict[tuple[int, int], type] = {}
_LOGGER = logging.getLogger(__name__)


def _read_pixel_buffer_bytes(base: Any, byte_count: int) -> bytes:
    """兼容 PyObjC `objc.varlist`（提供 `as_buffer`）与测试替身 `bytes`/`memoryview` 读取像素缓冲区。"""
    if byte_count <= 0:
        return b""
    as_buffer = getattr(base, "as_buffer", None)
    if callable(as_buffer):
        return bytes(as_buffer(int(byte_count)))
    return bytes(base[: int(byte_count)])


def _resolve_sc_stream_output_protocol(objc_mod: Any) -> Any | None:
    """在真实 PyObjC 环境中解析 `SCStreamOutput` 协议对象；伪框架环境平滑返回 `None`。"""
    if objc_mod is None:
        return None
    protocol_named = getattr(objc_mod, "protocolNamed", None)
    if not callable(protocol_named):
        return None
    try:
        return protocol_named("SCStreamOutput")
    except Exception:
        return None


def _get_or_create_stream_output_class(
    ns_object_cls: type,
    *,
    objc_mod: Any | None = None,
) -> type:
    """模块级惰性缓存 SCStreamOutput 的 NSObject 子类，避免二次启流触发 PyObjC 同名类重复注册错误。"""
    proto = _resolve_sc_stream_output_protocol(objc_mod)
    key = (id(ns_object_cls), id(proto) if proto is not None else 0)
    with _STREAM_OUTPUT_CLS_LOCK:
        cached = _STREAM_OUTPUT_CLS_BY_BASE.get(key)
        if cached is not None:
            return cached

        def _stream_did_output(
            self: Any, _stream: Any, sample_buffer: Any, output_type: int
        ) -> None:
            _ = output_type
            session_ref = getattr(self, "session_ref", None)
            core_media = getattr(self, "_core_media", None)
            quartz = getattr(self, "_quartz", None)
            if session_ref is None or core_media is None or quartz is None:
                return
            try:
                image_buf = core_media.CMSampleBufferGetImageBuffer(sample_buffer)
                if image_buf is None:
                    return
                quartz.CVPixelBufferLockBaseAddress(image_buf, 1)
                try:
                    w = int(quartz.CVPixelBufferGetWidth(image_buf))
                    h = int(quartz.CVPixelBufferGetHeight(image_buf))
                    bpr = int(quartz.CVPixelBufferGetBytesPerRow(image_buf))
                    base = quartz.CVPixelBufferGetBaseAddress(image_buf)
                    if base is None:
                        return
                    raw = _read_pixel_buffer_bytes(base, h * bpr)
                    bgr = decode_bgra_buffer_with_stride(
                        raw, width=w, height=h, bytes_per_row=bpr
                    )
                finally:
                    quartz.CVPixelBufferUnlockBaseAddress(image_buf, 1)
                session_ref.push_stream_frame_bgr(bgr)
            except Exception as exc:
                recorder = getattr(session_ref, "_record_stream_callback_error", None)
                if callable(recorder):
                    recorder(exc)
                return

        if proto is not None:

            class _FKSSJStreamOutput(ns_object_cls, protocols=[proto]):  # type: ignore[misc,valid-type,call-arg]
                stream_didOutputSampleBuffer_ofType_ = _stream_did_output

        else:

            class _FKSSJStreamOutput(ns_object_cls):  # type: ignore[misc,valid-type]
                stream_didOutputSampleBuffer_ofType_ = _stream_did_output

        _STREAM_OUTPUT_CLS_BY_BASE[key] = _FKSSJStreamOutput
        return _FKSSJStreamOutput


@dataclass(frozen=True)
class _ForegroundProbe:
    """单次前台状态探测或短轮询确认的结构化不可变结果。"""

    ready: bool
    geometry: WindowGeometry | None
    cg_windows: tuple[Mapping[str, Any], ...]
    frontmost_app: str | None
    frontmost_pid: int | None
    elapsed_s: float = 0.0
    aborted_by: str | None = None


class MacOSWindowSession:
    """实现 WindowSession Protocol 的 macOS ScreenCaptureKit + 三级前置升级链窗口会话。"""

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
        self._clock = clock
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        # 仅向后兼容保留：不再用于固定盲睡，前置确认已由短轮询取代
        self._raise_settle_s = max(0.0, float(raise_settle_s))
        self._raise_poll_timeout_s = max(0.0, float(raise_poll_timeout_s))
        self._raise_poll_interval_s = max(0.005, float(raise_poll_interval_s))
        self._capture_timeout_s = max(0.5, float(capture_timeout_s))
        self._system_activator = system_activator
        self._command_runner = command_runner
        self._script_input_window_marker = script_input_window_marker
        self._interrupt_check = interrupt_check
        self._frontmost_probe = frontmost_probe
        self._quartz_initialized = False

        self._last_geometry: WindowGeometry | None = None
        self._last_raise_diagnostics: ForegroundRaiseDiagnostics | None = None
        self._frame_seq: int = 0

        self._stream_lock = threading.Lock()
        self._stream_cond = threading.Condition(self._stream_lock)
        self._streaming: bool = False
        self._stream_fps: float = 6.0
        self._active_stream: Any = None
        self._active_delegate: Any = None
        self._latest_stream_frame: CapturedFrame | None = None
        self._stream_seq: int = 0
        self._stream_size_pt: tuple[float, float] | None = None
        self._stream_geometry: WindowGeometry | None = None
        self._stream_error: WindowGeometryInvalidError | None = None
        self._last_stream_callback_error: str | None = None

    def set_script_input_window_marker(
        self, marker: Callable[[float], None] | None
    ) -> None:
        """后绑定脚本输入窗口期标记回调（通常绑定 MacOSHumanActivityMonitor.mark_script_input_window）。"""
        self._script_input_window_marker = marker

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        """设置或更新前置轮询期间的中断检查回调。"""
        self._interrupt_check = interrupt_check

    @property
    def last_raise_diagnostics(self) -> ForegroundRaiseDiagnostics | None:
        return self._last_raise_diagnostics

    def _fw(self, name: str) -> Any:
        if name in self._injected:
            mod = self._injected[name]
        elif name in self._loaded:
            mod = self._loaded[name]
        else:
            mod = load_macos_framework(name)
            self._loaded[name] = mod
        if name == "Quartz" and not self._quartz_initialized:
            if hasattr(mod, "CGMainDisplayID"):
                mod.CGMainDisplayID()
            self._quartz_initialized = True
        return mod

    def _now_monotonic(self) -> float:
        return self._clock.monotonic() if self._clock is not None else time.monotonic()

    @property
    def last_geometry(self) -> WindowGeometry | None:
        return self._last_geometry

    def _list_on_screen_cg_windows(self) -> list[Mapping[str, Any]]:
        quartz = self._fw("Quartz")
        raw_windows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListOptionOnScreenOnly | quartz.kCGWindowListExcludeDesktopElements,
            quartz.kCGNullWindowID,
        )
        return list(raw_windows or ())

    def _list_all_cg_windows(self) -> list[Mapping[str, Any]]:
        quartz = self._fw("Quartz")
        opt = getattr(quartz, "kCGWindowListOptionAll", 0) | getattr(
            quartz, "kCGWindowListExcludeDesktopElements", 0
        )
        raw_windows = quartz.CGWindowListCopyWindowInfo(opt, quartz.kCGNullWindowID)
        return list(raw_windows or ())

    def _get_display_bounds_pt(self) -> tuple[tuple[float, float, float, float], ...]:
        """获取本机显示器逻辑边界（用于识别 macOS 全屏窗口）；伪框架缺失 API 时静默返回空元组。"""
        try:
            quartz = self._fw("Quartz")
        except Exception:
            return ()
        if not (hasattr(quartz, "CGMainDisplayID") and hasattr(quartz, "CGDisplayBounds")):
            return ()
        display_ids: list[Any] = []
        if hasattr(quartz, "CGGetActiveDisplayList"):
            try:
                res = quartz.CGGetActiveDisplayList(16, None, None)
                if isinstance(res, tuple) and len(res) >= 2 and res[1]:
                    display_ids.extend(list(res[1]))
            except Exception:
                pass
        if not display_ids:
            try:
                display_ids.append(quartz.CGMainDisplayID())
            except Exception:
                return ()
        bounds_list: list[tuple[float, float, float, float]] = []
        for did in display_ids:
            try:
                rect = quartz.CGDisplayBounds(did)
                bounds_list.append(
                    (
                        float(rect.origin.x),
                        float(rect.origin.y),
                        float(rect.size.width),
                        float(rect.size.height),
                    )
                )
            except Exception:
                continue
        return tuple(bounds_list)

    def _locate_other_space_fullscreen_window(
        self,
        keyword: str,
        *,
        display_bounds: Sequence[tuple[float, float, float, float]],
    ) -> WindowGeometry | None:
        """在当前 Space 找不到窗口时，探测是否位于其他 macOS 全屏 Space（排除已最小化窗口）。"""
        if not display_bounds:
            return None
        try:
            all_windows = self._list_all_cg_windows()
        except Exception:
            return None
        candidate = select_game_window_from_cg_list(
            all_windows,
            title_keyword=keyword,
            display_bounds=display_bounds,
        )
        if candidate is None or not candidate.is_fullscreen:
            return None
        candidate.z_occluded_by = ["<other_fullscreen_space>"]
        return candidate

    def _frontmost_app_info(self) -> tuple[str | None, int | None]:
        return resolve_frontmost_app(
            self._injected,
            framework_loader=self._fw,
            frontmost_probe=self._frontmost_probe,
        )

    def _merge_cached_pixel_size(self, geom: WindowGeometry) -> WindowGeometry:
        prev = self._last_geometry
        if (
            prev is not None
            and prev.window_id == geom.window_id
            and abs(prev.w_pt - geom.w_pt) < 1.0
            and abs(prev.h_pt - geom.h_pt) < 1.0
            and prev.w_px > 0
            and prev.h_px > 0
        ):
            geom.w_px = prev.w_px
            geom.h_px = prev.h_px
            if prev.is_fullscreen == geom.is_fullscreen and prev.content_roi_px is not None:
                geom.content_roi_px = prev.content_roi_px
        self._last_geometry = geom
        return geom

    def _probe_foreground(
        self,
        geometry: WindowGeometry | None = None,
        *,
        fresh_frontmost: bool = False,
    ) -> _ForegroundProbe:
        if fresh_frontmost:
            clear_frontmost_app_cache()
        keyword = self.title_keyword
        display_bounds = self._get_display_bounds_pt()
        cg_windows = tuple(self._list_on_screen_cg_windows())
        fresh_geom = select_game_window_from_cg_list(
            cg_windows,
            title_keyword=keyword,
            display_bounds=display_bounds,
        )
        if fresh_geom is None:
            fresh_geom = self._locate_other_space_fullscreen_window(
                keyword,
                display_bounds=display_bounds,
            )
        if fresh_geom is not None:
            fresh_geom = self._merge_cached_pixel_size(fresh_geom)
        front_name, front_pid = self._frontmost_app_info()
        if fresh_geom is None:
            return _ForegroundProbe(
                ready=False,
                geometry=None,
                cg_windows=cg_windows,
                frontmost_app=front_name,
                frontmost_pid=front_pid,
            )
        if fresh_geom.z_occluded_by:
            return _ForegroundProbe(
                ready=False,
                geometry=fresh_geom,
                cg_windows=cg_windows,
                frontmost_app=front_name,
                frontmost_pid=front_pid,
            )
        target_pid = fresh_geom.pid if geometry is None else geometry.pid
        is_target_front = (
            front_pid is not None
            and (front_pid == fresh_geom.pid or front_pid == target_pid)
        ) or (
            front_name is not None
            and any(tok in front_name for tok in TARGET_WECHAT_OWNERS)
        )
        return _ForegroundProbe(
            ready=bool(is_target_front),
            geometry=fresh_geom,
            cg_windows=cg_windows,
            frontmost_app=front_name,
            frontmost_pid=front_pid,
        )

    def is_game_window_frontmost(self, geometry: WindowGeometry | None = None) -> bool:
        """严格前台就绪探针：系统前台应用为微信家族或目标 PID 且最新窗口列表中无 Z 序遮挡。"""
        return self._probe_foreground(geometry).ready

    def _check_interrupt(self) -> str | None:
        if self._interrupt_check is None:
            return None
        return self._interrupt_check()

    def _poll_until_frontmost(
        self,
        geometry: WindowGeometry | None = None,
        *,
        timeout_s: float | None = None,
        interval_s: float | None = None,
    ) -> _ForegroundProbe:
        max_wait = self._raise_poll_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        step = self._raise_poll_interval_s if interval_s is None else max(0.005, float(interval_s))
        elapsed = 0.0

        aborted = self._check_interrupt()
        probe = self._probe_foreground(geometry, fresh_frontmost=True)
        if aborted is not None:
            return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
        if probe.ready:
            return replace(probe, elapsed_s=elapsed, aborted_by=None)

        while elapsed + 1e-9 < max_wait:
            dt = min(step, max_wait - elapsed)
            try:
                if self._clock is not None:
                    slept = float(
                        self._clock.sleep_interruptible(
                            dt,
                            interrupt_check=self._interrupt_check,
                            slice_s=dt,
                        )
                    )
                    elapsed += slept if slept > 0.0 else dt
                else:
                    aborted = self._check_interrupt()
                    if aborted is not None:
                        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
                    time.sleep(dt)
                    elapsed += dt
                    aborted = self._check_interrupt()
                    if aborted is not None:
                        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
            except OperationInterruptedError as exc:
                reason = exc.signal_kind or exc.reason
                probe = self._probe_foreground(geometry, fresh_frontmost=True)
                return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=reason)

            probe = self._probe_foreground(geometry, fresh_frontmost=True)
            if probe.ready:
                return replace(probe, elapsed_s=elapsed, aborted_by=None)

        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=None)

    def _raise_ax_game_window(self, geom: WindowGeometry) -> tuple[bool, int | None, int | None]:
        app_services = self._fw("ApplicationServices")
        ax_window = self._find_ax_window(geom)
        if ax_window is None:
            return (False, None, None)
        ax_raise_err = int(app_services.AXUIElementPerformAction(ax_window, "AXRaise"))
        ax_main_err = int(app_services.AXUIElementSetAttributeValue(ax_window, "AXMain", True))
        return (True, ax_raise_err, ax_main_err)

    def _activate_running_app(self, pid: int) -> bool | None:
        ns_mod: Any | None = None
        if "Cocoa" in self._injected and hasattr(self._injected["Cocoa"], "NSRunningApplication"):
            ns_mod = self._injected["Cocoa"]
        elif "AppKit" in self._injected and hasattr(self._injected["AppKit"], "NSRunningApplication"):
            ns_mod = self._injected["AppKit"]
        elif not self._injected:
            try:
                ns_mod = self._fw("Cocoa")
            except Exception:
                try:
                    ns_mod = self._fw("AppKit")
                except Exception:
                    ns_mod = None
        if ns_mod is None or not hasattr(ns_mod, "NSRunningApplication"):
            return None
        running_app = ns_mod.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if running_app is None:
            return False
        opts = getattr(ns_mod, "NSApplicationActivateIgnoringOtherApps", 1 << 1)
        return bool(running_app.activateWithOptions_(opts))

    def _run_system_activate(self, geom: WindowGeometry) -> tuple[bool, str]:
        if self._system_activator is not None:
            try:
                ok, detail = self._system_activator(geom)
                return (bool(ok), str(detail))
            except Exception as exc:
                return (False, f"system_activator_error:{exc}")

        if self._command_runner is None and self._injected:
            return (False, "skipped_in_injected_frameworks")

        runner = _default_command_runner if self._command_runner is None else self._command_runner
        open_cmd = ["open", "-b", WECHAT_BUNDLE_ID]
        open_fail_detail = ""
        try:
            open_rc = int(runner(open_cmd))
            if open_rc == 0:
                return (True, "open_bundle_id")
            open_fail_detail = f"open_rc_{open_rc}"
        except Exception as exc:
            open_fail_detail = f"open_error:{exc}"

        osascript_cmd = [
            "osascript",
            "-e",
            f'tell application id "{WECHAT_BUNDLE_ID}" to activate',
        ]
        try:
            osa_rc = int(runner(osascript_cmd))
        except Exception as exc:
            return (False, f"{open_fail_detail};osascript_error:{exc}")
        if osa_rc == 0:
            return (True, "osascript_bundle_id")
        return (False, f"{open_fail_detail};osascript_rc_{osa_rc}")

    def _sleep_click_phase(self, duration_s: float) -> str | None:
        if duration_s <= 0.0:
            return self._check_interrupt()
        try:
            if self._clock is not None:
                self._clock.sleep_interruptible(
                    duration_s,
                    interrupt_check=self._interrupt_check,
                    slice_s=min(0.05, max(0.005, duration_s)),
                )
                return None
            aborted = self._check_interrupt()
            if aborted is not None:
                return aborted
            time.sleep(duration_s)
            return self._check_interrupt()
        except OperationInterruptedError as exc:
            return exc.signal_kind or exc.reason

    def _post_signed_mouse_event(self, event_type: int, x_pt: float, y_pt: float) -> None:
        q = self._fw("Quartz")
        pt = q.CGPointMake(float(x_pt), float(y_pt))
        ev = q.CGEventCreateMouseEvent(None, event_type, pt, q.kCGMouseButtonLeft)
        if hasattr(q, "CGEventSetIntegerValueField") and hasattr(q, "kCGEventSourceUserData"):
            q.CGEventSetIntegerValueField(
                ev, q.kCGEventSourceUserData, SCRIPT_EVENT_USER_DATA_TAG
            )
        q.CGEventPost(q.kCGHIDEventTap, ev)

    def _post_signed_titlebar_click(self, x_pt: float, y_pt: float) -> str | None:
        """发送带脚本签名与脚本输入窗口期标记的标题栏点击，并在中断时由 finally 保证补发 LeftMouseUp。"""
        q = self._fw("Quartz")
        if self._script_input_window_marker is not None:
            self._script_input_window_marker(DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S)
        self._post_signed_mouse_event(q.kCGEventMouseMoved, x_pt, y_pt)
        aborted = self._sleep_click_phase(TITLEBAR_CLICK_SETTLE_S)
        if aborted is not None:
            return aborted
        self._post_signed_mouse_event(q.kCGEventLeftMouseDown, x_pt, y_pt)
        try:
            return self._sleep_click_phase(TITLEBAR_CLICK_HOLD_S)
        finally:
            self._post_signed_mouse_event(q.kCGEventLeftMouseUp, x_pt, y_pt)

    def _activate_window_via_ax_menubar(self, geom: WindowGeometry) -> tuple[bool, int | None]:
        """通过微信菜单栏（窗口 -> 疯狂水世界）执行 AXPress，可靠切换至其他 macOS 全屏 Space。"""
        try:
            app_services = self._fw("ApplicationServices")
            ax_app = app_services.AXUIElementCreateApplication(geom.pid)
            err, menubar = app_services.AXUIElementCopyAttributeValue(ax_app, "AXMenuBar", None)
            if err != 0 or menubar is None:
                return (False, None)
            err_items, top_items = app_services.AXUIElementCopyAttributeValue(
                menubar, "AXChildren", None
            )
            if err_items != 0 or not top_items:
                return (False, None)
            target_keyword = geom.title or self.title_keyword
            for top_item in top_items:
                err_sub, sub_menus = app_services.AXUIElementCopyAttributeValue(
                    top_item, "AXChildren", None
                )
                if err_sub != 0 or not sub_menus:
                    continue
                for sub_menu in sub_menus:
                    err_mi, menu_items = app_services.AXUIElementCopyAttributeValue(
                        sub_menu, "AXChildren", None
                    )
                    if err_mi != 0 or not menu_items:
                        continue
                    for menu_item in menu_items:
                        err_t, title = app_services.AXUIElementCopyAttributeValue(
                            menu_item, "AXTitle", None
                        )
                        if err_t == 0 and title and target_keyword in str(title):
                            press_err = int(
                                app_services.AXUIElementPerformAction(menu_item, "AXPress")
                            )
                            return (press_err == 0, press_err)
        except Exception:
            return (False, None)
        return (False, None)

    def locate_window(self, title_keyword: str | None = None) -> WindowGeometry | None:
        keyword = self.title_keyword if title_keyword is None else str(title_keyword)
        display_bounds = self._get_display_bounds_pt()
        cg_windows = self._list_on_screen_cg_windows()
        geom = select_game_window_from_cg_list(
            cg_windows,
            title_keyword=keyword,
            display_bounds=display_bounds,
        )
        if geom is None:
            geom = self._locate_other_space_fullscreen_window(
                keyword,
                display_bounds=display_bounds,
            )
        if geom is None:
            return None
        return self._merge_cached_pixel_size(geom)

    def _find_ax_window(self, geom: WindowGeometry) -> Any | None:
        app_services = self._fw("ApplicationServices")
        ax_app = app_services.AXUIElementCreateApplication(geom.pid)
        err, ax_windows = app_services.AXUIElementCopyAttributeValue(ax_app, "AXWindows", None)
        if err == 0:
            for ax_win in ax_windows or ():
                title_err, title = app_services.AXUIElementCopyAttributeValue(ax_win, "AXTitle", None)
                if title_err == 0 and title and geom.title in str(title):
                    return ax_win
        return None

    def is_window_minimized(self) -> bool:
        """当前屏幕上找不到窗口时，通过 AXMinimized 区分最小化与窗口退出。"""
        quartz = self._fw("Quartz")
        windows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListExcludeDesktopElements, quartz.kCGNullWindowID
        )
        geom = select_game_window_from_cg_list(windows or (), title_keyword=self.title_keyword)
        if geom is None:
            return False
        ax_window = self._find_ax_window(geom)
        if ax_window is None:
            return False
        err, minimized = self._fw("ApplicationServices").AXUIElementCopyAttributeValue(
            ax_window, "AXMinimized", None
        )
        return err == 0 and bool(minimized)

    def _finish_raise(
        self,
        *,
        succeeded: bool,
        hit_layer: ForegroundRaiseHitLayer,
        probe: _ForegroundProbe,
        geom: WindowGeometry | None,
        layers: Sequence[Mapping[str, Any]],
        occluders: Sequence[str] | None = None,
        titlebar_point_pt: tuple[float, float] | None = None,
        titlebar_occluders: Sequence[str] = (),
        aborted_by: str | None = None,
    ) -> bool:
        """统一构造并持久化最后一次窗口前置诊断快照，返回前置是否成功。"""
        resolved_occluders = (
            tuple(occluders)
            if occluders is not None
            else (tuple(geom.z_occluded_by) if geom is not None else ())
        )
        self._last_raise_diagnostics = ForegroundRaiseDiagnostics(
            succeeded=succeeded,
            hit_layer=hit_layer,
            frontmost_app=probe.frontmost_app,
            frontmost_pid=probe.frontmost_pid,
            target_pid=geom.pid if geom is not None else None,
            target_window_id=geom.window_id if geom is not None else None,
            occluders=resolved_occluders,
            titlebar_point_pt=titlebar_point_pt,
            titlebar_occluders=tuple(titlebar_occluders),
            layers=tuple(layers),
            aborted_by=aborted_by,
        )
        return succeeded

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool:
        """三级前置升级链：短路检查 → Layer 1 AX/AppKit+短轮询 → Layer 2 系统激活压回 → Layer 3 标题栏安全点击。"""
        layers: list[dict[str, Any]] = []

        # 0. 短路检查：已前台且无 Z 序遮挡，零系统激活调用直接返回
        probe = self._probe_foreground(geometry)
        geom = probe.geometry if probe.geometry is not None else geometry
        if geom is None:
            layers.append({"layer": "locate_window", "status": "window_not_found"})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=None,
                layers=layers,
            )

        if probe.ready:
            layers.append({"layer": "already_frontmost", "status": "succeeded"})
            return self._finish_raise(
                succeeded=True,
                hit_layer="already_frontmost",
                probe=probe,
                geom=geom,
                layers=layers,
                occluders=(),
            )

        aborted = self._check_interrupt()
        if aborted is not None:
            layers.append({"layer": "precheck", "status": "aborted", "abortedBy": aborted})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                aborted_by=aborted,
            )

        # Layer 1: 纯 AX/AppKit 组合激活 + 50ms 短轮询（上限 0.60s）
        app_services = self._fw("ApplicationServices")
        ax_app = app_services.AXUIElementCreateApplication(geom.pid)
        ax_front_err = int(app_services.AXUIElementSetAttributeValue(ax_app, "AXFrontmost", True))
        activate_ok = self._activate_running_app(geom.pid)
        ax_found, ax_raise_err, ax_main_err = self._raise_ax_game_window(geom)

        probe = self._poll_until_frontmost(geom)
        if probe.geometry is not None:
            geom = probe.geometry
        layer1_status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer1_ax_appkit",
                "status": layer1_status,
                "axFrontmostErr": ax_front_err,
                "activateOk": activate_ok,
                "axWindowFound": ax_found,
                "axRaiseErr": ax_raise_err,
                "axMainErr": ax_main_err,
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return self._finish_raise(
                succeeded=True,
                hit_layer="layer1_ax_appkit",
                probe=probe,
                geom=geom,
                layers=layers,
            )
        if probe.aborted_by is not None:
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                aborted_by=probe.aborted_by,
            )

        # Layer 2: 系统级激活微信 + 立即对《疯狂水世界》执行 AXRaise/AXMain 压回主聊天窗
        sys_ok, sys_method = self._run_system_activate(geom)
        post_sys_aborted = self._check_interrupt()
        if post_sys_aborted is not None:
            layers.append(
                {
                    "layer": "layer2_system_activate",
                    "status": "aborted",
                    "systemActivateOk": sys_ok,
                    "method": sys_method,
                    "axWindowFound": False,
                    "axRaiseErr": None,
                    "axMainErr": None,
                    "abortedBy": post_sys_aborted,
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                aborted_by=post_sys_aborted,
            )

        ax2_found, ax2_raise_err, ax2_main_err = self._raise_ax_game_window(geom)
        menubar_switched = False
        menubar_press_err: int | None = None
        if geom.is_fullscreen and (
            not ax2_found or "<other_fullscreen_space>" in geom.z_occluded_by
        ):
            menubar_switched, menubar_press_err = self._activate_window_via_ax_menubar(geom)
        poll_timeout_s = (
            max(self._raise_poll_timeout_s, 1.5)
            if menubar_switched
            else self._raise_poll_timeout_s
        )
        probe = self._poll_until_frontmost(geom, timeout_s=poll_timeout_s)
        if probe.geometry is not None:
            geom = probe.geometry
        layer2_status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer2_system_activate",
                "status": layer2_status,
                "systemActivateOk": sys_ok,
                "method": sys_method,
                "axWindowFound": ax2_found,
                "axRaiseErr": ax2_raise_err,
                "axMainErr": ax2_main_err,
                "menubarSwitched": menubar_switched,
                "menubarPressErr": menubar_press_err,
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return self._finish_raise(
                succeeded=True,
                hit_layer="layer2_system_activate",
                probe=probe,
                geom=geom,
                layers=layers,
            )
        if probe.aborted_by is not None:
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                aborted_by=probe.aborted_by,
            )

        # Layer 3: 点级无遮挡标题栏安全点击兜底（带脚本签名与脚本输入窗口期标记）
        fresh_geom = probe.geometry
        if fresh_geom is None:
            layers.append({"layer": "layer3_titlebar_click", "status": "window_not_found"})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
            )

        click_pt = compute_safe_titlebar_click_point(fresh_geom)
        if click_pt is None:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "invalid_titlebar_geometry",
                    "windowSizePt": [float(fresh_geom.w_pt), float(fresh_geom.h_pt)],
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=None,
            )

        titlebar_occluders = find_point_occluders_in_cg_list(
            probe.cg_windows, fresh_geom, click_pt
        )
        if titlebar_occluders:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "blocked_by_occluder",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "titlebarOccluders": list(titlebar_occluders),
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                titlebar_occluders=titlebar_occluders,
            )

        pre_click_aborted = self._check_interrupt()
        if pre_click_aborted is not None:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "aborted",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "abortedBy": pre_click_aborted,
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                aborted_by=pre_click_aborted,
            )

        click_aborted = self._post_signed_titlebar_click(click_pt[0], click_pt[1])
        if click_aborted is not None:
            probe = self._probe_foreground(fresh_geom)
            if probe.geometry is not None:
                geom = probe.geometry
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "aborted",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "titlebarOccluders": [],
                    "abortedBy": click_aborted,
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                aborted_by=click_aborted,
            )

        probe = self._poll_until_frontmost(fresh_geom)
        if probe.geometry is not None:
            geom = probe.geometry
        layer3_status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer3_titlebar_click",
                "status": layer3_status,
                "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                "titlebarOccluders": [],
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return self._finish_raise(
                succeeded=True,
                hit_layer="layer3_titlebar_click",
                probe=probe,
                geom=geom,
                layers=layers,
                titlebar_point_pt=click_pt,
            )
        return self._finish_raise(
            succeeded=False,
            hit_layer="failed",
            probe=probe,
            geom=geom,
            layers=layers,
            titlebar_point_pt=click_pt,
            aborted_by=probe.aborted_by,
        )

    def _resolve_sc_window(self, geom: WindowGeometry) -> tuple[Any, Any, int, int]:
        sck = self._fw("ScreenCaptureKit")
        content_box: dict[str, Any] = {}
        ready = threading.Event()

        def _on_content(content: Any, error: Any) -> None:
            content_box["content"] = content
            content_box["error"] = error
            ready.set()

        sck.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
            True, True, _on_content
        )
        if not ready.wait(timeout=self._capture_timeout_s):
            raise TimeoutError("ScreenCaptureKit SCShareableContent 获取超时")
        if content_box.get("error"):
            raise RuntimeError(f"ScreenCaptureKit 获取共享窗口列表失败：{content_box['error']}")

        target_scw = None
        windows = list(content_box["content"].windows() or ())
        for scw in windows:
            if int(scw.windowID()) == geom.window_id:
                target_scw = scw
                break
        if target_scw is None:
            for scw in windows:
                if scw.title() and geom.title in str(scw.title()):
                    target_scw = scw
                    break
        if target_scw is None:
            raise RuntimeError(
                f"未在 ScreenCaptureKit 中找到目标小游戏窗口（window_id={geom.window_id}, title={geom.title!r}）"
            )

        content_filter = sck.SCContentFilter.alloc().initWithDesktopIndependentWindow_(target_scw)
        info = sck.SCShareableContent.infoForFilter_(content_filter)
        scale = float(info.pointPixelScale())
        rect = info.contentRect()
        w_px = max(1, int(round(float(rect.size.width) * scale)))
        h_px = max(1, int(round(float(rect.size.height) * scale)))
        return sck, content_filter, w_px, h_px

    def _build_stream_config(self, sck: Any, w_px: int, h_px: int, *, fps: float | None = None) -> Any:
        cfg = sck.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(w_px)
        cfg.setHeight_(h_px)
        cfg.setShowsCursor_(False)
        if hasattr(cfg, "setIgnoreShadowsSingleWindow_"):
            cfg.setIgnoreShadowsSingleWindow_(True)
        if hasattr(sck, "SCCaptureResolutionBest") and hasattr(cfg, "setCaptureResolution_"):
            cfg.setCaptureResolution_(sck.SCCaptureResolutionBest)
        if fps is not None:
            core_media = self._fw("CoreMedia")
            fps_int = max(1, int(round(fps)))
            if hasattr(cfg, "setMinimumFrameInterval_"):
                cfg.setMinimumFrameInterval_(core_media.CMTimeMake(1, fps_int))
            if hasattr(cfg, "setQueueDepth_"):
                cfg.setQueueDepth_(2)
            if hasattr(cfg, "setPixelFormat_"):
                cfg.setPixelFormat_(CV_PIXEL_FORMAT_32BGRA)
        return cfg

    def _resolve_fullscreen_content_roi(
        self,
        geom: WindowGeometry,
        *,
        w_px: int,
        h_px: int,
        raw_bgr: np.ndarray | None,
    ) -> tuple[int, int, int, int] | None:
        """全屏模式下解析实测非黑 9:16 游戏画布 ROI；过场纯黑帧复用同尺寸缓存 ROI。"""
        if not geom.is_fullscreen:
            return None
        if raw_bgr is not None:
            detected = detect_fullscreen_canvas_roi(raw_bgr)
            if detected is not None:
                return detected
        cached = geom.content_roi_px
        if cached is None and self._last_geometry is not None:
            prev = self._last_geometry
            if prev.is_fullscreen and prev.w_px == w_px and prev.h_px == h_px:
                cached = prev.content_roi_px
        if cached is not None:
            rx1, ry1, rx2, ry2 = cached
            if 0 <= rx1 < rx2 <= w_px and 0 <= ry1 < ry2 <= h_px:
                return cached
        return None

    def _apply_measured_geometry(
        self,
        geom: WindowGeometry,
        *,
        w_px: int,
        h_px: int,
        raw_bgr: np.ndarray | None = None,
    ) -> WindowGeometry:
        """回写实测物理像素尺寸、侧栏态与全屏画布 ROI，同步更新 `_last_geometry` 并执行几何安全门禁校验。"""
        geom.w_px = int(w_px)
        geom.h_px = int(h_px)
        if geom.is_fullscreen:
            geom.sidebar_expanded = False
            geom.content_roi_px = self._resolve_fullscreen_content_roi(
                geom,
                w_px=geom.w_px,
                h_px=geom.h_px,
                raw_bgr=raw_bgr,
            )
        else:
            geom.content_roi_px = None
            geom.sidebar_expanded = (geom.w_px / max(1, geom.h_px)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        self._last_geometry = geom
        validation = validate_window_geometry(geom)
        if not validation.valid:
            raise WindowGeometryInvalidError(validation)
        return geom

    def capture_frame(self) -> CapturedFrame:
        """通过 SCScreenshotManager 按需捕获单帧并归一化至 894×1674 基准坐标系。"""
        geom = self.locate_window()
        if geom is None:
            raise RuntimeError(f"未找到标题包含 {self.title_keyword!r} 的微信小游戏窗口")

        quartz = self._fw("Quartz")
        sck, content_filter, w_px, h_px = self._resolve_sc_window(geom)
        cfg = self._build_stream_config(sck, w_px, h_px)

        shot_box: dict[str, Any] = {}
        done = threading.Event()

        def _on_shot(cg_image: Any, error: Any) -> None:
            shot_box["image"] = cg_image
            shot_box["error"] = error
            done.set()

        sck.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            content_filter, cfg, _on_shot
        )
        if not done.wait(timeout=self._capture_timeout_s):
            raise TimeoutError("SCScreenshotManager 单帧截图超时")
        if shot_box.get("error") or shot_box.get("image") is None:
            raise RuntimeError(f"SCScreenshotManager 截屏失败：{shot_box.get('error')}")

        cg_img = shot_box["image"]
        iw = int(quartz.CGImageGetWidth(cg_img))
        ih = int(quartz.CGImageGetHeight(cg_img))
        bpr = int(quartz.CGImageGetBytesPerRow(cg_img))
        data_ref = quartz.CGDataProviderCopyData(quartz.CGImageGetDataProvider(cg_img))
        raw_bgr = decode_bgra_buffer_with_stride(
            bytes(data_ref), width=iw, height=ih, bytes_per_row=bpr
        )

        geom = self._apply_measured_geometry(geom, w_px=iw, h_px=ih, raw_bgr=raw_bgr)

        norm_bgr, expanded = normalize_to_ref_frame(
            raw_bgr,
            title_px=geom.title_px,
            sidebar_expanded=geom.sidebar_expanded,
            content_roi_px=geom.content_roi_px,
        )
        self._frame_seq += 1
        return CapturedFrame(
            frame_bgr=norm_bgr,
            timestamp_s=self._now_monotonic(),
            frame_id=f"mac_{self._frame_seq}",
            geometry=geom,
            sidebar_expanded=bool(geom.sidebar_expanded or expanded),
        )

    def push_stream_frame_bgr(
        self,
        raw_bgr: np.ndarray,
        *,
        timestamp_s: float | None = None,
    ) -> CapturedFrame:
        """将原始 BGR 帧标准化后写入 6 FPS 流式最新帧槽位并唤醒等待者（供 SCStream 回调及单测使用）。"""
        ih, iw = raw_bgr.shape[:2]
        with self._stream_cond:
            base_geom = self._stream_geometry if self._stream_geometry is not None else self._last_geometry
        frame_geom: WindowGeometry | None = None
        if base_geom is not None:
            if base_geom.is_fullscreen:
                content_roi = self._resolve_fullscreen_content_roi(
                    base_geom,
                    w_px=iw,
                    h_px=ih,
                    raw_bgr=raw_bgr,
                )
                frame_geom = replace(
                    base_geom,
                    w_px=iw,
                    h_px=ih,
                    sidebar_expanded=False,
                    content_roi_px=content_roi,
                )
            else:
                frame_geom = replace(
                    base_geom,
                    w_px=iw,
                    h_px=ih,
                    sidebar_expanded=(iw / max(1, ih)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
                    content_roi_px=None,
                )
            validation = validate_window_geometry(frame_geom)
            if not validation.valid:
                err = WindowGeometryInvalidError(validation)
                with self._stream_cond:
                    self._stream_error = err
                    self._latest_stream_frame = None
                    self._stream_cond.notify_all()
                raise err
            self._last_geometry = frame_geom
        norm_bgr, expanded = normalize_to_ref_frame(
            raw_bgr,
            title_px=(frame_geom.title_px if frame_geom is not None else None),
            sidebar_expanded=(frame_geom.sidebar_expanded if frame_geom is not None else None),
            content_roi_px=(frame_geom.content_roi_px if frame_geom is not None else None),
        )
        ts = self._now_monotonic() if timestamp_s is None else float(timestamp_s)

        with self._stream_cond:
            self._frame_seq += 1
            self._stream_seq += 1
            captured = CapturedFrame(
                frame_bgr=norm_bgr,
                timestamp_s=ts,
                frame_id=f"mac_stream_{self._frame_seq}",
                geometry=frame_geom,
                sidebar_expanded=bool((frame_geom.sidebar_expanded if frame_geom else False) or expanded),
            )
            self._latest_stream_frame = captured
            self._stream_cond.notify_all()
            return captured

    @property
    def last_stream_callback_error(self) -> str | None:
        """返回最近一次 SCStream 输出回调解码异常摘要（供诊断与测试观测）。"""
        with self._stream_cond:
            return self._last_stream_callback_error

    def _record_stream_callback_error(self, exc: Exception) -> None:
        """记录 SCStream 输出回调中的非几何解码错误并输出 warning 日志，避免静默吞错导致 0 帧无从排查。"""
        summary = f"{type(exc).__name__}: {exc}"
        with self._stream_cond:
            self._last_stream_callback_error = summary
        _LOGGER.warning("SCStream 输出回调帧解码失败：%s", summary)

    def _create_stream_output_handler(self) -> Any:
        """延迟构造 SCStreamOutput 回调对象；复用模块级惰性缓存的 NSObject 子类并通过实例属性注入 session_ref。"""
        cocoa = self._fw("Cocoa")
        ns_object_cls = getattr(cocoa, "NSObject", None)
        if ns_object_cls is None:
            # 轻量注入伪框架环境（未提供 NSObject）直接返回轻量 Python 处理对象
            return self
        objc_mod = self._fw("objc")
        core_media = self._fw("CoreMedia")
        quartz = self._fw("Quartz")
        output_cls = _get_or_create_stream_output_class(ns_object_cls, objc_mod=objc_mod)
        handler = output_cls.alloc().init()
        handler.session_ref = self
        handler._core_media = core_media
        handler._quartz = quartz
        return handler

    def start_stream(self, fps: float = 6.0) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        with self._stream_cond:
            if self._streaming:
                return

        geom = self.locate_window()
        if geom is None:
            raise RuntimeError(f"启动 SCStream 失败：未找到 {self.title_keyword!r} 窗口")

        sck, content_filter, w_px, h_px = self._resolve_sc_window(geom)
        geom = self._apply_measured_geometry(geom, w_px=w_px, h_px=h_px)
        cfg = self._build_stream_config(sck, w_px, h_px, fps=fps)
        stream = sck.SCStream.alloc().initWithFilter_configuration_delegate_(
            content_filter, cfg, None
        )
        delegate = self._create_stream_output_handler()
        output_type = getattr(sck, "SCStreamOutputTypeScreen", 0)
        ok, err = stream.addStreamOutput_type_sampleHandlerQueue_error_(
            delegate, output_type, None, None
        )
        if not ok:
            raise RuntimeError(f"SCStream 挂载输出回调失败：{err}")

        start_box: dict[str, Any] = {}
        started_ev = threading.Event()

        def _on_start(error: Any) -> None:
            start_box["error"] = error
            started_ev.set()

        stream.startCaptureWithCompletionHandler_(_on_start)
        if not started_ev.wait(timeout=self._capture_timeout_s):
            raise TimeoutError("SCStream startCapture 超时")
        if start_box.get("error"):
            raise RuntimeError(f"SCStream startCapture 失败：{start_box['error']}")

        with self._stream_cond:
            self._active_stream = stream
            self._active_delegate = delegate
            self._stream_fps = float(fps)
            self._stream_size_pt = (float(geom.w_pt), float(geom.h_pt))
            self._stream_geometry = replace(geom)
            self._stream_error = None
            self._last_stream_callback_error = None
            self._streaming = True
            self._latest_stream_frame = None

    def stop_stream(self) -> None:
        with self._stream_cond:
            stream = self._active_stream
            self._streaming = False
            self._active_stream = None
            self._active_delegate = None
            self._latest_stream_frame = None
            self._stream_size_pt = None
            self._stream_geometry = None
            self._stream_error = None
            self._stream_cond.notify_all()

        if stream is not None:
            stopped_ev = threading.Event()
            try:
                stream.stopCaptureWithCompletionHandler_(lambda _err: stopped_ev.set())
                stopped_ev.wait(timeout=min(2.0, self._capture_timeout_s))
            except Exception:
                pass

    def is_streaming(self) -> bool:
        with self._stream_cond:
            return self._streaming

    def _sync_stream_geometry_if_resized(self) -> bool:
        """若 6 FPS 流运行期间收到异常帧或窗口尺寸变更，先停旧流再按新尺寸校验重建（ADR-0018）。"""
        with self._stream_cond:
            pending_err = self._stream_error
            if pending_err is not None:
                self._stream_error = None
            streaming = self._streaming
            expected_pt = self._stream_size_pt
            fps = self._stream_fps
        if pending_err is not None:
            self.stop_stream()
            raise pending_err
        if not streaming or expected_pt is None:
            return False
        # 只读探测当前窗口几何，避免停旧流前提前覆盖 _last_geometry 引发并发回调错配
        fresh = select_game_window_from_cg_list(
            self._list_on_screen_cg_windows(),
            title_keyword=self.title_keyword,
            display_bounds=self._get_display_bounds_pt(),
        )
        if fresh is None:
            return False
        if (
            abs(float(fresh.w_pt) - expected_pt[0]) < 1.0
            and abs(float(fresh.h_pt) - expected_pt[1]) < 1.0
        ):
            return False
        self.stop_stream()
        self.start_stream(fps=fps)
        return True

    def next_stream_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        self._sync_stream_geometry_if_resized()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        pending_err: WindowGeometryInvalidError | None = None
        frame: CapturedFrame | None = None
        with self._stream_cond:
            if not self._streaming:
                return None
            while self._streaming and self._latest_stream_frame is None and self._stream_error is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._stream_cond.wait(timeout=remaining)
            if self._stream_error is not None:
                pending_err = self._stream_error
                self._stream_error = None
            elif self._streaming:
                frame = self._latest_stream_frame
                self._latest_stream_frame = None
        if pending_err is not None:
            self.stop_stream()
            raise pending_err
        return frame
