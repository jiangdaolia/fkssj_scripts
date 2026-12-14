"""macOS WeChat.app 窗口定位、同 PID AXRaise 置顶与 ScreenCaptureKit 捕获会话（ADR-0001 / ADR-0007）。

严格延迟导入 Quartz / ApplicationServices / Cocoa / ScreenCaptureKit / CoreMedia / objc，
支持依赖注入伪框架桩以便在 Linux/macOS CI 中零权限、零 WeChat.app 单元测试。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.calibration import normalize_to_ref_frame
from backend.vision.macos.runtime import load_macos_framework
from backend.vision.ports import CapturedFrame, RuntimeClock, WindowGeometry

TARGET_WECHAT_OWNERS: tuple[str, ...] = ("微信", "WeChat", "WeChatAppEx", "小程序")
DEFAULT_WINDOW_TITLE_KEYWORD: str = "疯狂水世界"
SIDEBAR_EXPANDED_ASPECT_THRESHOLD: float = 0.78
CV_PIXEL_FORMAT_32BGRA: int = 0x42475241  # FourCC 'BGRA'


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


def select_game_window_from_cg_list(
    cg_windows: Sequence[Mapping[str, Any]],
    *,
    title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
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
    b = chosen.get("kCGWindowBounds") or {}
    x_pt = float(b.get("X", 0.0) or 0.0)
    y_pt = float(b.get("Y", 0.0) or 0.0)
    w_pt = float(b.get("Width", 0.0) or 0.0)
    h_pt = float(b.get("Height", 0.0) or 0.0)

    occluders: list[str] = []
    for prev in ordered_all[:chosen_idx]:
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
        # 忽略与本窗口同位置同尺寸的双生窗口（WeChat / WeChatAppEx 共用外框）
        if (
            abs(px - x_pt) < 4.0
            and abs(py - y_pt) < 4.0
            and abs(pw - w_pt) < 4.0
            and abs(ph - h_pt) < 4.0
        ):
            continue
        ix1, iy1 = max(x_pt, px), max(y_pt, py)
        ix2, iy2 = min(x_pt + w_pt, px + pw), min(y_pt + h_pt, py + ph)
        if ix2 > ix1 and iy2 > iy1:
            p_owner = str(prev.get("kCGWindowOwnerName", "") or "")
            p_name = str(prev.get("kCGWindowName", "") or "")
            occluders.append(f"{p_owner}:{p_name}")

    return WindowGeometry(
        window_id=int(chosen["kCGWindowNumber"]),
        pid=int(chosen["kCGWindowOwnerPID"]),
        owner=str(chosen.get("kCGWindowOwnerName", "") or ""),
        title=str(chosen.get("kCGWindowName", "") or ""),
        x_pt=x_pt,
        y_pt=y_pt,
        w_pt=w_pt,
        h_pt=h_pt,
        sidebar_expanded=(w_pt / max(1.0, h_pt)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
        z_occluded_by=occluders,
    )


_STREAM_OUTPUT_CLS_LOCK = threading.Lock()
_STREAM_OUTPUT_CLS_BY_BASE: dict[int, type] = {}


def _get_or_create_stream_output_class(ns_object_cls: type) -> type:
    """模块级惰性缓存 SCStreamOutput 的 NSObject 子类，避免二次启流触发 PyObjC 同名类重复注册错误。"""
    key = id(ns_object_cls)
    with _STREAM_OUTPUT_CLS_LOCK:
        cached = _STREAM_OUTPUT_CLS_BY_BASE.get(key)
        if cached is not None:
            return cached

        class _FKSSJStreamOutput(ns_object_cls):  # type: ignore[misc,valid-type]
            def stream_didOutputSampleBuffer_ofType_(
                self, _stream: Any, sample_buffer: Any, output_type: int
            ) -> None:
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
                        raw = bytes(base[: h * bpr])
                        bgr = decode_bgra_buffer_with_stride(
                            raw, width=w, height=h, bytes_per_row=bpr
                        )
                    finally:
                        quartz.CVPixelBufferUnlockBaseAddress(image_buf, 1)
                    session_ref.push_stream_frame_bgr(bgr)
                except Exception:
                    return

        _STREAM_OUTPUT_CLS_BY_BASE[key] = _FKSSJStreamOutput
        return _FKSSJStreamOutput


class MacOSWindowSession:
    """实现 WindowSession Protocol 的 macOS ScreenCaptureKit + AXRaise 窗口会话。"""

    def __init__(
        self,
        *,
        title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
        clock: RuntimeClock | None = None,
        frameworks: Mapping[str, Any] | None = None,
        raise_settle_s: float = 0.20,
        capture_timeout_s: float = 5.0,
    ) -> None:
        self.title_keyword = str(title_keyword or DEFAULT_WINDOW_TITLE_KEYWORD)
        self._clock = clock
        self._injected: dict[str, Any] = dict(frameworks) if frameworks is not None else {}
        self._loaded: dict[str, Any] = {}
        self._raise_settle_s = max(0.0, float(raise_settle_s))
        self._capture_timeout_s = max(0.5, float(capture_timeout_s))
        self._quartz_initialized = False

        self._last_geometry: WindowGeometry | None = None
        self._frame_seq: int = 0

        self._stream_lock = threading.Lock()
        self._stream_cond = threading.Condition(self._stream_lock)
        self._streaming: bool = False
        self._stream_fps: float = 6.0
        self._active_stream: Any = None
        self._active_delegate: Any = None
        self._latest_stream_frame: CapturedFrame | None = None
        self._stream_seq: int = 0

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

    def locate_window(self, title_keyword: str | None = None) -> WindowGeometry | None:
        keyword = self.title_keyword if title_keyword is None else str(title_keyword)
        quartz = self._fw("Quartz")
        raw_windows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListOptionOnScreenOnly | quartz.kCGWindowListExcludeDesktopElements,
            quartz.kCGNullWindowID,
        )
        geom = select_game_window_from_cg_list(raw_windows or (), title_keyword=keyword)
        if geom is None:
            return None

        # 复用同窗口已测得的 Retina 物理像素尺寸，避免在下次截屏前退回默认 2.0 猜测值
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
        self._last_geometry = geom
        return geom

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

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool:
        """同 PID 下精准置顶小游戏 AXWindow。"""
        geom = geometry if geometry is not None else self.locate_window()
        if geom is None:
            return False

        ax_window = self._find_ax_window(geom)
        if ax_window is None:
            return False
        app_services = self._fw("ApplicationServices")
        cocoa = self._fw("Cocoa")
        running_app = cocoa.NSRunningApplication.runningApplicationWithProcessIdentifier_(geom.pid)
        if running_app is not None:
            running_app.activateWithOptions_(cocoa.NSApplicationActivateIgnoringOtherApps)

        raised = app_services.AXUIElementPerformAction(ax_window, "AXRaise") == 0
        if raised:
            app_services.AXUIElementSetAttributeValue(ax_window, "AXMain", True)
        if self._raise_settle_s > 0.0:
            if self._clock is not None:
                self._clock.sleep_interruptible(self._raise_settle_s)
            else:
                time.sleep(self._raise_settle_s)
        return raised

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

        geom.w_px = iw
        geom.h_px = ih
        geom.sidebar_expanded = (iw / max(1, ih)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        self._last_geometry = geom

        norm_bgr, expanded = normalize_to_ref_frame(raw_bgr)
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
        geom = self._last_geometry
        if geom is not None:
            geom.w_px = iw
            geom.h_px = ih
            geom.sidebar_expanded = (iw / max(1, ih)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        norm_bgr, expanded = normalize_to_ref_frame(raw_bgr)
        ts = self._now_monotonic() if timestamp_s is None else float(timestamp_s)

        with self._stream_cond:
            self._frame_seq += 1
            self._stream_seq += 1
            captured = CapturedFrame(
                frame_bgr=norm_bgr,
                timestamp_s=ts,
                frame_id=f"mac_stream_{self._frame_seq}",
                geometry=geom,
                sidebar_expanded=bool((geom.sidebar_expanded if geom else False) or expanded),
            )
            self._latest_stream_frame = captured
            self._stream_cond.notify_all()
            return captured

    def _create_stream_output_handler(self) -> Any:
        """延迟构造 SCStreamOutput 回调对象；复用模块级惰性缓存的 NSObject 子类并通过实例属性注入 session_ref。"""
        cocoa = self._fw("Cocoa")
        ns_object_cls = getattr(cocoa, "NSObject", None)
        if ns_object_cls is None:
            # 轻量注入伪框架环境（未提供 NSObject）直接返回轻量 Python 处理对象
            return self
        _ = self._fw("objc")
        core_media = self._fw("CoreMedia")
        quartz = self._fw("Quartz")
        output_cls = _get_or_create_stream_output_class(ns_object_cls)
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
            self._streaming = True
            self._latest_stream_frame = None

    def stop_stream(self) -> None:
        with self._stream_cond:
            stream = self._active_stream
            self._streaming = False
            self._active_stream = None
            self._active_delegate = None
            self._latest_stream_frame = None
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

    def next_stream_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._stream_cond:
            if not self._streaming:
                return None
            if self._latest_stream_frame is not None:
                frame = self._latest_stream_frame
                self._latest_stream_frame = None
                return frame
            while self._streaming and self._latest_stream_frame is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._stream_cond.wait(timeout=remaining)
            if not self._streaming:
                return None
            frame = self._latest_stream_frame
            self._latest_stream_frame = None
            return frame
