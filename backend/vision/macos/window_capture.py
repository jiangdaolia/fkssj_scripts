"""macOS ScreenCaptureKit 单帧截屏与 6 FPS 实时采集流协作者（ADR-0001 / ADR-0007 / ADR-0018 / #363）。

纯职责边界：
- 32-bit BGRA 行对齐缓冲安全解码（`decode_bgra_buffer_with_stride`）；
- `SCStreamOutput` PyObjC 协议子类惰性注册缓存与像素回调解码；
- `SCScreenshotManager` 单帧截屏与 894×1674 基准画布归一化；
- `SCStream` 6 FPS 采集流启停、最新帧槽位唤醒与窗口缩放自动重建。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from backend.vision.calibration import (
    SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
    detect_fullscreen_canvas_roi,
    normalize_to_ref_frame,
)
from backend.vision.macos.runtime import MacOSFrameworkLoader
from backend.vision.macos.window_geometry import MacOSWindowEnumerator
from backend.vision.ports import (
    CapturedFrame,
    RuntimeClock,
    WindowGeometry,
    WindowGeometryInvalidError,
    validate_window_geometry,
)

CV_PIXEL_FORMAT_32BGRA: int = 0x42475241  # FourCC 'BGRA'

_STREAM_OUTPUT_CLS_LOCK = threading.Lock()
_STREAM_OUTPUT_CLS_BY_BASE: dict[tuple[int, int], type] = {}
_LOGGER = logging.getLogger(__name__)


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


class MacOSScreenCaptureStream:
    """macOS ScreenCaptureKit 单帧截屏与 6 FPS 流式采集协作者。"""

    def __init__(
        self,
        *,
        frameworks: MacOSFrameworkLoader,
        enumerator: MacOSWindowEnumerator,
        clock: RuntimeClock | None = None,
        capture_timeout_s: float = 5.0,
    ) -> None:
        self._frameworks = frameworks
        self._enumerator = enumerator
        self._clock = clock
        self._capture_timeout_s = max(0.5, float(capture_timeout_s))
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

    def _now_monotonic(self) -> float:
        return self._clock.monotonic() if self._clock is not None else time.monotonic()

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

    def _resolve_sc_window(self, geom: WindowGeometry) -> tuple[Any, Any, int, int]:
        sck = self._frameworks.get("ScreenCaptureKit")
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

    def _build_stream_config(
        self, sck: Any, w_px: int, h_px: int, *, fps: float | None = None
    ) -> Any:
        cfg = sck.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(w_px)
        cfg.setHeight_(h_px)
        cfg.setShowsCursor_(False)
        if hasattr(cfg, "setIgnoreShadowsSingleWindow_"):
            cfg.setIgnoreShadowsSingleWindow_(True)
        if hasattr(sck, "SCCaptureResolutionBest") and hasattr(cfg, "setCaptureResolution_"):
            cfg.setCaptureResolution_(sck.SCCaptureResolutionBest)
        if fps is not None:
            core_media = self._frameworks.get("CoreMedia")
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
        last_geom = self._enumerator.last_geometry
        if cached is None and last_geom is not None:
            if last_geom.is_fullscreen and last_geom.w_px == w_px and last_geom.h_px == h_px:
                cached = last_geom.content_roi_px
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
        """回写实测物理像素尺寸、侧栏态与全屏画布 ROI，同步更新 `last_geometry` 并执行几何安全门禁校验。"""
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
            geom.sidebar_expanded = (
                geom.w_px / max(1, geom.h_px)
            ) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        self._enumerator.last_geometry = geom
        validation = validate_window_geometry(geom)
        if not validation.valid:
            raise WindowGeometryInvalidError(validation)
        return geom

    def capture_frame(self) -> CapturedFrame:
        """通过 SCScreenshotManager 按需捕获单帧并归一化至 894×1674 基准坐标系。"""
        geom = self._enumerator.locate_window()
        if geom is None:
            raise RuntimeError(
                f"未找到标题包含 {self._enumerator.title_keyword!r} 的微信小游戏窗口"
            )

        quartz = self._frameworks.quartz()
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
            base_geom = (
                self._stream_geometry
                if self._stream_geometry is not None
                else self._enumerator.last_geometry
            )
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
            self._enumerator.last_geometry = frame_geom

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
                sidebar_expanded=bool(
                    (frame_geom.sidebar_expanded if frame_geom else False) or expanded
                ),
            )
            self._latest_stream_frame = captured
            self._stream_cond.notify_all()
            return captured

    def _create_stream_output_handler(self, session_ref: Any | None = None) -> Any:
        """延迟构造 SCStreamOutput 回调对象；复用模块级惰性缓存的 NSObject 子类并通过实例属性注入回调目标。"""
        target = self if session_ref is None else session_ref
        cocoa = self._frameworks.get("Cocoa")
        ns_object_cls = getattr(cocoa, "NSObject", None)
        if ns_object_cls is None:
            return target
        objc_mod = self._frameworks.get("objc")
        core_media = self._frameworks.get("CoreMedia")
        quartz = self._frameworks.quartz()
        output_cls = _get_or_create_stream_output_class(ns_object_cls, objc_mod=objc_mod)
        handler = output_cls.alloc().init()
        handler.session_ref = target
        handler._core_media = core_media
        handler._quartz = quartz
        return handler

    def start_stream(self, fps: float = 6.0, *, callback_target: Any | None = None) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        with self._stream_cond:
            if self._streaming:
                return

        geom = self._enumerator.locate_window()
        if geom is None:
            raise RuntimeError(
                f"启动 SCStream 失败：未找到 {self._enumerator.title_keyword!r} 窗口"
            )

        sck, content_filter, w_px, h_px = self._resolve_sc_window(geom)
        geom = self._apply_measured_geometry(geom, w_px=w_px, h_px=h_px)
        cfg = self._build_stream_config(sck, w_px, h_px, fps=fps)
        stream = sck.SCStream.alloc().initWithFilter_configuration_delegate_(
            content_filter, cfg, None
        )
        delegate = self._create_stream_output_handler(session_ref=callback_target)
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
        fresh = self._enumerator.peek_on_screen_window()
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
