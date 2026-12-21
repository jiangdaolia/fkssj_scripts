"""macOS 延迟导入适配层与权限/时钟/端口装配公开接缝测试（Ticket #37）。

零 PyObjC、零真机 WeChat 依赖：通过依赖注入与协议替身验证 macOS 适配层的
延迟导入、权限中文引导、坐标换算、侧栏双态裁剪、行对齐去填充、脚本事件去重、
急停热键、无焦点悬浮状态条、Apple Vision OCR 坐标转换与 RealExecutionEngine 延迟装配。
"""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from backend.vision.macos.runtime import (
    MacOSPermissionError,
    MacOSPermissions,
    MacOSPlatformError,
    MissingMacOSDependencyError,
    SystemRuntimeClock,
    check_macos_permissions,
    load_macos_framework,
    require_macos_permissions,
)
from backend.vision.ports import (
    HumanActivityMonitor,
    InputDriver,
    NotificationPayload,
    Notifier,
    OcrBackend,
    OperationInterruptedError,
    OverlayBar,
    OverlayState,
    RuntimeClock,
    WindowGeometry,
    WindowSession,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.macos.activity_monitor import MacOSHumanActivityMonitor
from backend.vision.macos.input_driver import MacOSInputDriver
from backend.vision.macos.notifier import MacOSNotifier, escape_applescript_string
from backend.vision.macos.ocr import AppleVisionOcrBackend, LOCKED_RECOGNITION_LANGUAGES
from backend.vision.macos.overlay_bar import (
    MacOSOverlayBar,
    compute_overlay_frame_quartz,
    quartz_rect_to_appkit_rect,
)
from backend.vision.macos.runtime import SCRIPT_EVENT_USER_DATA_TAG
from backend.vision.macos.window_session import (
    MacOSWindowSession,
    decode_bgra_buffer_with_stride,
    select_game_window_from_cg_list,
)
from backend.vision.testing import VirtualClock, default_test_window_geometry
import numpy as np


def test_importing_vision_and_macos_package_never_loads_pyobjc_eagerly() -> None:
    """导入 backend.vision 与 backend.vision.macos 在无 PyObjC 环境下零 ImportError 且零预加载。"""
    code = (
        "import sys\n"
        "import backend.vision\n"
        "import backend.vision.macos\n"
        "forbidden = {'Quartz', 'ApplicationServices', 'ScreenCaptureKit', 'Vision', 'AppKit', 'Cocoa', 'CoreMedia', 'objc'}\n"
        "loaded = sorted(forbidden.intersection(sys.modules))\n"
        "assert not loaded, f'Eagerly imported macOS frameworks: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_load_macos_framework_reports_clear_chinese_error_on_non_darwin_or_missing_dep() -> None:
    """非 macOS 平台或缺少 PyObjC 依赖时抛出清晰中文引导错误。"""
    with pytest.raises(MacOSPlatformError) as non_darwin_exc:
        load_macos_framework("Quartz", platform_name="linux")
    assert "macOS" in str(non_darwin_exc.value)
    assert "linux" in str(non_darwin_exc.value)

    def _always_missing(name: str) -> object:
        raise ImportError(f"No module named {name!r}")

    with pytest.raises(MissingMacOSDependencyError) as missing_exc:
        load_macos_framework(
            "ScreenCaptureKit",
            platform_name="darwin",
            importer=_always_missing,
        )
    msg = str(missing_exc.value)
    assert "ScreenCaptureKit" in msg
    assert "uv sync --extra macos" in msg


def test_check_and_require_macos_permissions_produce_chinese_guidance() -> None:
    """屏幕录制或辅助功能权限缺失时返回准确缺失项与可操作中文系统设置指引。"""
    fake_quartz_ok = SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: True)
    fake_quartz_denied = SimpleNamespace(CGPreflightScreenCaptureAccess=lambda: False)
    fake_as_ok = SimpleNamespace(AXIsProcessTrusted=lambda: True)
    fake_as_denied = SimpleNamespace(AXIsProcessTrusted=lambda: False)

    ok_perms = check_macos_permissions(quartz=fake_quartz_ok, app_services=fake_as_ok)
    assert ok_perms == MacOSPermissions(
        screen_recording=True,
        accessibility=True,
        missing=(),
        guidance="",
    )
    assert ok_perms.all_granted is True
    assert require_macos_permissions(quartz=fake_quartz_ok, app_services=fake_as_ok) == ok_perms

    partial = check_macos_permissions(quartz=fake_quartz_denied, app_services=fake_as_denied)
    assert partial.all_granted is False
    assert partial.missing == ("screen_recording", "accessibility")
    assert "屏幕录制" in partial.guidance
    assert "辅助功能" in partial.guidance
    assert "系统设置" in partial.guidance

    with pytest.raises(MacOSPermissionError) as perm_exc:
        require_macos_permissions(quartz=fake_quartz_ok, app_services=fake_as_denied)
    assert perm_exc.value.permissions.missing == ("accessibility",)
    assert "辅助功能" in str(perm_exc.value)


def test_system_runtime_clock_implements_protocol_and_interruptible_sleep() -> None:
    """SystemRuntimeClock 实现 RuntimeClock Protocol 并在切片检查命中中断时立即中止等待。"""
    now = {"t": 100.0, "wall_ms": 1_765_598_400_000}

    def _fake_sleep(dt: float) -> None:
        now["t"] += dt
        now["wall_ms"] += int(round(dt * 1000.0))

    clock = SystemRuntimeClock(
        monotonic_fn=lambda: now["t"],
        wall_ms_fn=lambda: now["wall_ms"],
        sleep_fn=_fake_sleep,
    )
    assert isinstance(clock, RuntimeClock)
    slept = clock.sleep_interruptible(0.12, slice_s=0.05)
    assert slept == pytest.approx(0.12, abs=1e-6)
    assert clock.monotonic() == pytest.approx(100.12, abs=1e-6)

    checks = {"count": 0}

    def _interrupt_after_two() -> str | None:
        checks["count"] += 1
        return "manual_pause" if checks["count"] >= 2 else None

    with pytest.raises(OperationInterruptedError) as exc_info:
        clock.sleep_interruptible(1.0, interrupt_check=_interrupt_after_two, slice_s=0.05)
    assert exc_info.value.signal_kind == "manual_pause"
    assert clock.monotonic() < 100.5


# ---------------------------------------------------------------------------
# Slice 2: WindowSession (ScreenCaptureKit / AXRaise / Dual-mode Sidebar / Stride) & Apple Vision OCR
# ---------------------------------------------------------------------------


def test_select_game_window_filters_wechat_family_and_computes_z_occlusion() -> None:
    """窗口定位支持 WeChat / WeChatAppEx、双生窗口忽略、Z序遮挡记录与侧栏展开态识别。"""
    cg_windows = [
        # 1. 上层遮挡窗口（Finder 压住小游戏左上角）
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 101,
            "kCGWindowOwnerPID": 999,
            "kCGWindowOwnerName": "Finder",
            "kCGWindowName": "桌面",
            "kCGWindowBounds": {"X": 80, "Y": 40, "Width": 300, "Height": 200},
        },
        # 2. 同位置双生窗口（WeChat 主框架壳与 WeChatAppEx 同框，不应计为遮挡）
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 201,
            "kCGWindowOwnerPID": 5000,
            "kCGWindowOwnerName": "WeChat",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 861, "Height": 837},
        },
        # 3. 紧随其后的 WeChatAppEx 同框小游戏窗口
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 202,
            "kCGWindowOwnerPID": 5001,
            "kCGWindowOwnerName": "WeChatAppEx",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowBounds": {"X": 101, "Y": 61, "Width": 861, "Height": 837},
        },
        # 4. 非 layer 0 或过小弹窗忽略
        {
            "kCGWindowLayer": 25,
            "kCGWindowNumber": 300,
            "kCGWindowOwnerPID": 5000,
            "kCGWindowOwnerName": "WeChat",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 447, "Height": 837},
        },
    ]

    geom = select_game_window_from_cg_list(cg_windows, title_keyword="疯狂水世界")
    assert geom is not None
    assert geom.window_id == 201
    assert geom.pid == 5000
    assert geom.sidebar_expanded is True  # 861 / 837 > 0.78
    assert geom.z_occluded_by == ["Finder:桌面"]

    # 验证 Retina 动态缩放与展开态侧栏右侧 9:16 坐标映射
    geom.w_px = 1722
    geom.h_px = 1674
    assert geom.scale_x == pytest.approx(2.0)
    assert geom.scale_y == pytest.approx(2.0)
    cx1, cy1, cx2, cy2 = geom.canvas_roi_px()
    assert (cx1, cy1, cx2, cy2) == (828, 88, 1722, 1674)
    # 基准画布中心 (447, 881) 映射到逻辑点：x_pt=100 + (828+447)/2 = 737.5, y_pt=60 + 881/2 = 500.5
    sx, sy = geom.ref_px_to_screen_pt(447.0, 881.0)
    assert sx == pytest.approx(737.5, abs=0.5)
    assert sy == pytest.approx(500.5, abs=0.5)


def test_decode_bgra_buffer_trims_iosurface_row_stride_padding() -> None:
    """IOSurface / CGImage 存在行对齐尾部填充字节时，严格截断为 iw*4 并转为 BGR。"""
    w, h = 10, 6
    stride = w * 4 + 24  # 64 bytes/row (模拟 64B 对齐填充)
    padded = np.zeros((h, stride), dtype=np.uint8)
    # 写入已知 BGRA 像素：(B=10, G=120, R=230, A=255)，填充区写入脏值 99
    for y in range(h):
        for x in range(w):
            padded[y, x * 4 : x * 4 + 4] = [10, 120, 230, 255]
        padded[y, w * 4 :] = 99

    bgr = decode_bgra_buffer_with_stride(padded.tobytes(), width=w, height=h, bytes_per_row=stride)
    assert bgr.shape == (h, w, 3)
    assert tuple(int(v) for v in bgr[0, 0]) == (10, 120, 230)
    assert tuple(int(v) for v in bgr[-1, -1]) == (10, 120, 230)


def test_macos_window_session_axraise_single_capture_and_stream_lifecycle() -> None:
    """WindowSession 仅置顶同 PID 小游戏窗口（不抬微信聊天窗）、支持单帧捕获与 6 FPS 帧流启停释放。"""
    ax_actions: list[tuple[str, str]] = []
    activated_pids: list[int] = []

    class FakeAXWin:
        def __init__(self, title: str) -> None:
            self.title = title

    chat_win = FakeAXWin("微信")
    game_win = FakeAXWin("疯狂水世界")

    def _elem_label(elem: object) -> str:
        if hasattr(elem, "title"):
            return str(getattr(elem, "title"))
        if isinstance(elem, tuple) and len(elem) >= 2:
            return f"{elem[0]}:{elem[1]}"
        return str(elem)

    front_state = {"pid": 9999, "name": "Google Chrome"}

    fake_as = SimpleNamespace(
        AXUIElementCreateApplication=lambda pid: ("ax_app", pid),
        AXUIElementCopyAttributeValue=lambda elem, attr, _unused: (
            (0, [chat_win, game_win])
            if attr == "AXWindows"
            else (0, elem.title) if attr == "AXTitle" else (0, True) if attr == "AXMinimized" else (-1, None)
        ),
        AXUIElementPerformAction=lambda elem, action: (
            ax_actions.append((_elem_label(elem), action)) or 0
        ),
        AXUIElementSetAttributeValue=lambda elem, attr, val: (
            ax_actions.append((_elem_label(elem), f"set:{attr}={val}")) or 0
        ),
    )

    class FakeRunningApp:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def activateWithOptions_(self, opts: int) -> bool:
            activated_pids.append(self.pid)
            front_state["pid"] = self.pid
            front_state["name"] = "WeChat"
            return True

    fake_cocoa = SimpleNamespace(
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: FakeRunningApp(pid)
        ),
        NSApplicationActivateIgnoringOtherApps=2,
    )
    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(
                frontmostApplication=lambda: SimpleNamespace(
                    processIdentifier=lambda: front_state["pid"],
                    localizedName=lambda: front_state["name"],
                )
            )
        )
    )

    # 构造带左侧福利边栏（展开态 1722x1674）且含行对齐填充的伪 BGRA 图像
    raw_w, raw_h = 1722, 1674
    raw_stride = raw_w * 4 + 16
    raw_padded = np.zeros((raw_h, raw_stride), dtype=np.uint8)
    # 左侧边栏涂蓝 (200,0,0,255)，右侧 894 像素游戏画布涂绿 (20,210,40,255)
    raw_padded[:, : 828 * 4].reshape(raw_h, 828, 4)[:, :, :] = [200, 0, 0, 255]
    raw_padded[:, 828 * 4 : raw_w * 4].reshape(raw_h, REF_WIN_W, 4)[:, :, :] = [20, 210, 40, 255]
    raw_bytes = raw_padded.tobytes()

    fake_cg_img = SimpleNamespace(w=raw_w, h=raw_h, bpr=raw_stride, data=raw_bytes)
    fake_quartz = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opt, _id: [
            {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 777,
                "kCGWindowOwnerPID": 4321,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "疯狂水世界",
                "kCGWindowBounds": {"X": 100, "Y": 50, "Width": 861, "Height": 837},
            }
        ],
        CGImageGetWidth=lambda img: img.w,
        CGImageGetHeight=lambda img: img.h,
        CGImageGetBytesPerRow=lambda img: img.bpr,
        CGImageGetDataProvider=lambda img: img.data,
        CGDataProviderCopyData=lambda data: data,
    )

    stream_events: list[str] = []

    class FakeSCStreamConfig:
        def __init__(self) -> None:
            self.props: dict[str, object] = {}

        def setWidth_(self, v: int) -> None:
            self.props["width"] = v

        def setHeight_(self, v: int) -> None:
            self.props["height"] = v

        def setShowsCursor_(self, v: bool) -> None:
            self.props["showsCursor"] = v

        def setIgnoreShadowsSingleWindow_(self, v: bool) -> None:
            self.props["ignoreShadowsSingleWindow"] = v

        def setCaptureResolution_(self, v: int) -> None:
            self.props["captureResolution"] = v

        def setMinimumFrameInterval_(self, v: object) -> None:
            self.props["minimumFrameInterval"] = v

        def setQueueDepth_(self, v: int) -> None:
            self.props["queueDepth"] = v

        def setPixelFormat_(self, v: int) -> None:
            self.props["pixelFormat"] = v

    class FakeSCWindow:
        def windowID(self) -> int:
            return 777

        def title(self) -> str:
            return "疯狂水世界"

    class FakeContent:
        def windows(self) -> list[FakeSCWindow]:
            return [FakeSCWindow()]

    class FakeFilterInfo:
        def pointPixelScale(self) -> float:
            return 2.0

        def contentRect(self) -> SimpleNamespace:
            return SimpleNamespace(size=SimpleNamespace(width=861.0, height=837.0))

    class FakeSCStream:
        def __init__(self) -> None:
            self.started = False
            self.stopped = False

        def addStreamOutput_type_sampleHandlerQueue_error_(self, _out, _typ, _q, _err):
            stream_events.append("add_output")
            return (True, None)

        def startCaptureWithCompletionHandler_(self, cb) -> None:
            self.started = True
            stream_events.append("start")
            cb(None)

        def stopCaptureWithCompletionHandler_(self, cb) -> None:
            self.stopped = True
            stream_events.append("stop")
            cb(None)

    fake_sck = SimpleNamespace(
        SCCaptureResolutionBest=2,
        SCStreamOutputTypeScreen=0,
        SCShareableContent=SimpleNamespace(
            getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_=lambda _e, _o, cb: cb(
                FakeContent(), None
            ),
            infoForFilter_=lambda _f: FakeFilterInfo(),
        ),
        SCContentFilter=SimpleNamespace(
            alloc=lambda: SimpleNamespace(initWithDesktopIndependentWindow_=lambda scw: ("filter", scw))
        ),
        SCStreamConfiguration=SimpleNamespace(alloc=lambda: SimpleNamespace(init=FakeSCStreamConfig)),
        SCScreenshotManager=SimpleNamespace(
            captureImageWithFilter_configuration_completionHandler_=lambda _f, _c, cb: cb(fake_cg_img, None)
        ),
        SCStream=SimpleNamespace(
            alloc=lambda: SimpleNamespace(initWithFilter_configuration_delegate_=lambda _f, _c, _d: FakeSCStream())
        ),
    )
    fake_core_media = SimpleNamespace(CMTimeMake=lambda val, scale: (val, scale))

    session = MacOSWindowSession(
        frameworks={
            "Quartz": fake_quartz,
            "ApplicationServices": fake_as,
            "Cocoa": fake_cocoa,
            "AppKit": fake_appkit,
            "ScreenCaptureKit": fake_sck,
            "CoreMedia": fake_core_media,
        },
        raise_settle_s=0.0,
    )
    assert isinstance(session, WindowSession)

    geom = session.locate_window()
    assert geom is not None and geom.window_id == 777

    window_list = fake_quartz.CGWindowListCopyWindowInfo
    fake_quartz.CGWindowListCopyWindowInfo = lambda options, wid: (
        [] if options & fake_quartz.kCGWindowListOptionOnScreenOnly else window_list(options, wid)
    )
    assert session.locate_window() is None
    assert session.is_window_minimized()
    fake_quartz.CGWindowListCopyWindowInfo = window_list

    assert session.raise_window(geom) is True
    assert activated_pids == [4321]
    assert ax_actions == [
        ("ax_app:4321", "set:AXFrontmost=True"),
        ("疯狂水世界", "AXRaise"),
        ("疯狂水世界", "set:AXMain=True"),
    ]
    assert session.last_raise_diagnostics is not None
    assert session.last_raise_diagnostics.hit_layer == "layer1_ax_appkit"

    frame = session.capture_frame()
    assert frame.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)
    assert frame.sidebar_expanded is True
    assert frame.geometry is not None
    assert (frame.geometry.w_px, frame.geometry.h_px) == (1722, 1674)
    # 裁掉左侧蓝边栏后，基准画布中心应为绿色 (20, 210, 40)
    assert tuple(int(v) for v in frame.frame_bgr[800, 447]) == (20, 210, 40)

    # 6 FPS SCStream 启停与帧投递/清空
    session.start_stream(fps=6.0)
    assert session.is_streaming() is True
    sample_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), 88, dtype=np.uint8)
    session.push_stream_frame_bgr(sample_bgr, timestamp_s=12.5)
    streamed = session.next_stream_frame(timeout_s=0.2)
    assert streamed is not None
    assert streamed.timestamp_s == 12.5
    assert int(streamed.frame_bgr[10, 10, 0]) == 88

    session.stop_stream()
    assert session.is_streaming() is False
    assert session.next_stream_frame(timeout_s=0.05) is None
    assert "start" in stream_events and "stop" in stream_events


def test_apple_vision_ocr_locks_languages_and_converts_bottom_left_bbox() -> None:
    """Apple Vision OCR 锁定 zh-Hans/en-US Accurate 模式、NFKC 归一化并转换左下原点 bbox。"""
    main_display_called = {"n": 0}
    request_settings: dict[str, object] = {}

    class FakeCandidate:
        def __init__(self, text: str, conf: float) -> None:
            self._text = text
            self._conf = conf

        def string(self) -> str:
            return self._text

        def confidence(self) -> float:
            return self._conf

    class FakeObservation:
        def __init__(self, text: str, conf: float, x: float, y: float, w: float, h: float) -> None:
            self._cand = FakeCandidate(text, conf)
            self._box = SimpleNamespace(
                origin=SimpleNamespace(x=x, y=y),
                size=SimpleNamespace(width=w, height=h),
            )

        def topCandidates_(self, _n: int) -> list[FakeCandidate]:
            return [self._cand]

        def boundingBox(self) -> SimpleNamespace:
            return self._box

    class FakeRequest:
        def __init__(self) -> None:
            self._results = [
                # 下方行（Vision y=0.10..0.30 -> 顶部 y=70..90）
                FakeObservation("库存：４５／２", 0.96, 0.20, 0.10, 0.60, 0.20),
                # 上方行（Vision y=0.70..0.90 -> 顶部 y=10..30）
                FakeObservation("所需产品不足", 0.99, 0.10, 0.70, 0.80, 0.20),
            ]

        def setRecognitionLevel_(self, level: int) -> None:
            request_settings["level"] = level

        def setRecognitionLanguages_(self, langs: list[str]) -> None:
            request_settings["languages"] = tuple(langs)

        def setUsesLanguageCorrection_(self, flag: bool) -> None:
            request_settings["language_correction"] = flag

        def results(self) -> list[FakeObservation]:
            return self._results

    class FakeHandler:
        def performRequests_error_(self, _reqs, _err):
            return (True, None)

    fake_quartz = SimpleNamespace(
        CGMainDisplayID=lambda: main_display_called.__setitem__("n", main_display_called["n"] + 1) or 1,
        CGDataProviderCreateWithCFData=lambda data: ("provider", len(data)),
        CGColorSpaceCreateDeviceRGB=lambda: "rgb",
        kCGImageAlphaPremultipliedLast=1,
        kCGBitmapByteOrder32Big=16384,
        kCGRenderingIntentDefault=0,
        CGImageCreate=lambda *args: ("cg_img", args[0], args[1]),
    )
    fake_vision = SimpleNamespace(
        VNRequestTextRecognitionLevelAccurate=0,
        VNRecognizeTextRequest=SimpleNamespace(alloc=lambda: SimpleNamespace(init=FakeRequest)),
        VNImageRequestHandler=SimpleNamespace(
            alloc=lambda: SimpleNamespace(initWithCGImage_options_=lambda _img, _opt: FakeHandler())
        ),
    )

    ocr = AppleVisionOcrBackend(frameworks={"Quartz": fake_quartz, "Vision": fake_vision})
    assert isinstance(ocr, OcrBackend)
    roi = np.zeros((100, 200, 3), dtype=np.uint8)
    lines = ocr.recognize(roi, frame_id="f1", roi_name="shortage_modal_title")

    assert main_display_called["n"] == 1
    assert request_settings["level"] == 0
    assert request_settings["languages"] == LOCKED_RECOGNITION_LANGUAGES == ("zh-Hans", "en-US")
    assert request_settings["language_correction"] is False
    # 结果应按左上角 y 升序排列，且全角字符已 NFKC 归一化
    assert [line.text for line in lines] == ["所需产品不足", "库存:45/2"]
    assert lines[0].bbox == (20, 10, 180, 30)
    assert lines[1].bbox == (40, 70, 160, 90)


def _build_fake_ocr_frameworks_by_size(
    results_by_size: dict[tuple[int, int], list[tuple[str, float, float, float, float, float]]],
) -> tuple[SimpleNamespace, SimpleNamespace, list[tuple[int, int]]]:
    """按传给 CGImageCreate 的 (w, h) 返回指定识别结果，并记录每次调用图像尺寸。"""
    seen_sizes: list[tuple[int, int]] = []

    class FakeCandidate:
        def __init__(self, text: str, conf: float) -> None:
            self._text = text
            self._conf = conf

        def string(self) -> str:
            return self._text

        def confidence(self) -> float:
            return self._conf

    class FakeObservation:
        def __init__(self, text: str, conf: float, x: float, y: float, w: float, h: float) -> None:
            self._cand = FakeCandidate(text, conf)
            self._box = SimpleNamespace(
                origin=SimpleNamespace(x=x, y=y),
                size=SimpleNamespace(width=w, height=h),
            )

        def topCandidates_(self, _n: int) -> list[FakeCandidate]:
            return [self._cand]

        def boundingBox(self) -> SimpleNamespace:
            return self._box

    class FakeRequest:
        def __init__(self) -> None:
            self._results: list[FakeObservation] = []

        def setRecognitionLevel_(self, _level: int) -> None:
            pass

        def setRecognitionLanguages_(self, _langs: list[str]) -> None:
            pass

        def setUsesLanguageCorrection_(self, _flag: bool) -> None:
            pass

        def results(self) -> list[FakeObservation]:
            return self._results

    class FakeHandler:
        def __init__(self, cg_img: tuple[str, int, int]) -> None:
            self._size = (cg_img[1], cg_img[2])

        def performRequests_error_(self, reqs: list[FakeRequest], _err: object) -> tuple[bool, None]:
            seen_sizes.append(self._size)
            raw_items = results_by_size.get(self._size, [])
            for req in reqs:
                req._results = [FakeObservation(*item) for item in raw_items]
            return (True, None)

    fake_quartz = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        CGDataProviderCreateWithCFData=lambda data: ("provider", len(data)),
        CGColorSpaceCreateDeviceRGB=lambda: "rgb",
        kCGImageAlphaPremultipliedLast=1,
        kCGBitmapByteOrder32Big=16384,
        kCGRenderingIntentDefault=0,
        CGImageCreate=lambda *args: ("cg_img", int(args[0]), int(args[1])),
    )
    fake_vision = SimpleNamespace(
        VNRequestTextRecognitionLevelAccurate=0,
        VNRecognizeTextRequest=SimpleNamespace(alloc=lambda: SimpleNamespace(init=FakeRequest)),
        VNImageRequestHandler=SimpleNamespace(
            alloc=lambda: SimpleNamespace(initWithCGImage_options_=lambda img, _opt: FakeHandler(img))
        ),
    )
    return fake_quartz, fake_vision, seen_sizes


def test_apple_vision_ocr_upscales_small_roi_on_empty_and_maps_bbox_to_original_coords() -> None:
    """小图 ROI 首次空结果时以 2x 放大重读一次，并将 bbox 映射回原始 ROI 坐标系。"""
    fake_quartz, fake_vision, seen_sizes = _build_fake_ocr_frameworks_by_size(
        {
            (110, 40): [],
            # Vision 左下角归一化坐标：x=0.30..0.50, y=0.25..0.75 -> 原图 110x40 上为 (33, 10, 55, 30)
            (220, 80): [("3", 0.95, 0.30, 0.25, 0.20, 0.50)],
        }
    )
    ocr = AppleVisionOcrBackend(frameworks={"Quartz": fake_quartz, "Vision": fake_vision})
    small_roi = np.zeros((40, 110, 3), dtype=np.uint8)

    lines = ocr.recognize(small_roi, frame_id="f17", roi_name="workshop_stamina")

    assert seen_sizes == [(110, 40), (220, 80)]
    assert len(lines) == 1
    assert lines[0].text == "3"
    assert lines[0].confidence == pytest.approx(0.95)
    assert lines[0].bbox == (33, 10, 55, 30)


def test_apple_vision_ocr_small_roi_first_hit_does_not_upscale() -> None:
    """小图 ROI 首次即识别命中时只调用 1 次，不触发放大重读。"""
    fake_quartz, fake_vision, seen_sizes = _build_fake_ocr_frameworks_by_size(
        {
            (110, 40): [("28", 0.98, 0.20, 0.25, 0.40, 0.50)],
            (220, 80): [("99", 0.99, 0.20, 0.25, 0.40, 0.50)],
        }
    )
    ocr = AppleVisionOcrBackend(frameworks={"Quartz": fake_quartz, "Vision": fake_vision})
    small_roi = np.zeros((40, 110, 3), dtype=np.uint8)

    lines = ocr.recognize(small_roi, frame_id="f18", roi_name="workshop_stamina")

    assert seen_sizes == [(110, 40)]
    assert len(lines) == 1
    assert lines[0].text == "28"
    assert lines[0].bbox == (22, 10, 66, 30)


def test_apple_vision_ocr_large_roi_empty_does_not_upscale() -> None:
    """大图 ROI（min(h, w) > 64）首次返回空时不触发放大重读，仅调用 1 次。"""
    fake_quartz, fake_vision, seen_sizes = _build_fake_ocr_frameworks_by_size(
        {
            (200, 120): [],
            (400, 240): [("不应触发", 0.99, 0.10, 0.10, 0.50, 0.50)],
        }
    )
    ocr = AppleVisionOcrBackend(frameworks={"Quartz": fake_quartz, "Vision": fake_vision})
    large_roi = np.zeros((120, 200, 3), dtype=np.uint8)

    lines = ocr.recognize(large_roi, frame_id="f19", roi_name="large_panel")

    assert seen_sizes == [(200, 120)]
    assert lines == []


# ---------------------------------------------------------------------------
# Slice 3: InputDriver, HumanActivityMonitor, OverlayBar, Notifier
# ---------------------------------------------------------------------------


def _build_fake_quartz_for_input() -> tuple[SimpleNamespace, list[dict[str, object]]]:
    posted: list[dict[str, object]] = []

    class FakeCGEvent:
        def __init__(self, kind: str, payload: dict[str, object]) -> None:
            self.kind = kind
            self.payload = dict(payload)
            self.fields: dict[int, int] = {}
            self.unicode_str: str = ""

    fake_q = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        kCGHIDEventTap=0,
        kCGMouseButtonLeft=0,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventLeftMouseDragged=6,
        kCGEventSourceUserData=42,
        CGPointMake=lambda x, y: (float(x), float(y)),
        CGEventCreateMouseEvent=lambda _src, ev_type, pt, _btn: FakeCGEvent(
            "mouse", {"type": ev_type, "pt": pt}
        ),
        CGEventCreateKeyboardEvent=lambda _src, keycode, keydown: FakeCGEvent(
            "key", {"keycode": int(keycode), "keydown": bool(keydown)}
        ),
        CGEventKeyboardSetUnicodeString=lambda ev, _length, text: setattr(ev, "unicode_str", text),
        CGEventSetIntegerValueField=lambda ev, field_id, val: ev.fields.__setitem__(
            int(field_id), int(val)
        ),
        CGEventPost=lambda tap, ev: posted.append(
            {
                "tap": tap,
                "kind": ev.kind,
                "payload": ev.payload,
                "fields": dict(ev.fields),
                "unicode": ev.unicode_str,
            }
        ),
    )
    return fake_q, posted


def test_macos_input_driver_tags_events_maps_coords_and_recovers_mouseup_on_interrupt() -> None:
    """MacOSInputDriver 换算基准坐标为逻辑点、为全部 CGEvent 写入脚本标记，且拖拽中断 100% 补发 mouseUp。"""
    fake_q, posted = _build_fake_quartz_for_input()
    clock = VirtualClock()
    geom = default_test_window_geometry(sidebar_expanded=False)
    driver = MacOSInputDriver(
        geometry_provider=lambda: geom,
        clock=clock,
        frameworks={"Quartz": fake_q},
    )
    assert isinstance(driver, InputDriver)

    # 点击基准画布中心 (447, 881) -> 逻辑坐标 (100 + 223.5, 60 + 440.5) = (323.5, 500.5)
    driver.click(447.0, 881.0, label="center")
    mouse_types = [p["payload"]["type"] for p in posted if p["kind"] == "mouse"]
    assert mouse_types == [
        fake_q.kCGEventMouseMoved,
        fake_q.kCGEventLeftMouseDown,
        fake_q.kCGEventLeftMouseUp,
    ]
    assert posted[-1]["payload"]["pt"] == pytest.approx((323.5, 500.5))
    # 所有事件均必须携带 SCRIPT_EVENT_USER_DATA_TAG，供 ActivityMonitor 精准过滤
    assert all(
        p["fields"].get(fake_q.kCGEventSourceUserData) == SCRIPT_EVENT_USER_DATA_TAG
        for p in posted
    )

    # 文本输入（兑换码）与按键
    posted.clear()
    driver.type_text("VIP88")
    driver.press_key("enter")
    assert [p["unicode"] for p in posted if p["unicode"]] == ["V", "V", "I", "I", "P", "P", "8", "8", "8", "8"]
    assert any(p["kind"] == "key" and p["payload"]["keycode"] == 36 for p in posted)
    assert all(
        p["fields"].get(fake_q.kCGEventSourceUserData) == SCRIPT_EVENT_USER_DATA_TAG
        for p in posted
    )

    # 拖拽中途被中断时，finally 必须补发 kCGEventLeftMouseUp 释放按压态
    posted.clear()
    step_count = {"n": 0}

    def _interrupt_mid_drag(_clk: VirtualClock) -> None:
        step_count["n"] += 1

    clock.set_slice_hook(_interrupt_mid_drag)
    driver.set_interrupt_check(lambda: "emergency_stop" if step_count["n"] >= 1 else None)
    with pytest.raises(OperationInterruptedError):
        driver.drag(200.0, 600.0, 500.0, 600.0, duration_s=0.2, steps=4)
    drag_mouse_types = [p["payload"]["type"] for p in posted if p["kind"] == "mouse"]
    assert drag_mouse_types[0] == fake_q.kCGEventMouseMoved
    assert fake_q.kCGEventLeftMouseDown in drag_mouse_types
    assert drag_mouse_types[-1] == fake_q.kCGEventLeftMouseUp


def test_macos_human_activity_monitor_dedups_script_input_and_handles_estop_lock_focus() -> None:
    """HumanActivityMonitor 区分脚本标记与真实人类输入、吞掉 Ctrl+Shift+Q 急停并感知切屏/锁屏/关窗。"""
    clock = VirtualClock(start_monotonic_s=10.0)
    state = {"front_pid": 4242, "screen_locked": False, "window_present": True}
    geom = default_test_window_geometry()

    fake_q = SimpleNamespace(
        kCGEventKeyDown=10,
        kCGEventLeftMouseDown=1,
        kCGEventRightMouseDown=3,
        kCGEventOtherMouseDown=25,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDragged=6,
        kCGEventScrollWheel=22,
        kCGEventTapDisabledByTimeout=0xFFFFFFFE,
        kCGEventTapDisabledByUserInput=0xFFFFFFFF,
        kCGEventSourceUserData=42,
        kCGKeyboardEventKeycode=9,
        kCGEventFlagMaskControl=1 << 18,
        kCGEventFlagMaskShift=1 << 17,
        CGEventGetIntegerValueField=lambda ev, field: ev.get(field, 0),
        CGEventGetFlags=lambda ev: ev.get("flags", 0),
        CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": state["screen_locked"]},
    )
    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(
                frontmostApplication=lambda: SimpleNamespace(
                    processIdentifier=lambda: state["front_pid"],
                    localizedName=lambda: "WeChat" if state["front_pid"] == 4242 else "Safari",
                )
            )
        )
    )

    monitor = MacOSHumanActivityMonitor(
        window_locator=lambda: geom if state["window_present"] else None,
        clock=clock,
        frameworks={"Quartz": fake_q, "AppKit": fake_appkit},
    )
    assert isinstance(monitor, HumanActivityMonitor)
    state["front_pid"] = 9999
    assert monitor.get_frontmost_app_name() == "Safari"
    assert monitor.poll_interrupt() is None
    state["front_pid"] = 4242
    geom.z_occluded_by = ["WeChat:微信"]
    assert not monitor.is_foreground_active()
    geom.z_occluded_by = []

    # 1. 带 SCRIPT_EVENT_USER_DATA_TAG 的事件严禁自触发人工退让
    script_mouse = {fake_q.kCGEventSourceUserData: SCRIPT_EVENT_USER_DATA_TAG}
    ret = monitor.process_cg_event(fake_q.kCGEventLeftMouseDown, script_mouse)
    assert ret is script_mouse
    assert monitor.poll_interrupt() is None
    assert monitor.seconds_since_last_human_input() == float("inf")

    # 2. 处于 mark_script_input_window 窗口期内的鼠标移动也不应误判为人类输入
    monitor.mark_script_input_window(0.10)
    untagged_move = {fake_q.kCGEventSourceUserData: 0}
    monitor.process_cg_event(fake_q.kCGEventMouseMoved, untagged_move)
    assert monitor.poll_interrupt() is None

    # 3. 窗口期过后，无标签的人类鼠标点击必须触发 human_input 并更新空闲计时
    clock.advance(0.20)
    human_click = {fake_q.kCGEventSourceUserData: 0}
    monitor.process_cg_event(fake_q.kCGEventLeftMouseDown, human_click)
    ev = monitor.poll_interrupt()
    assert ev is not None and ev.kind == "human_input"
    assert monitor.seconds_since_last_human_input() == pytest.approx(0.0)

    clock.advance(5.0)
    assert monitor.seconds_since_last_human_input() == pytest.approx(5.0)

    # 4. 切离前台、锁屏、窗口关闭检测
    state["front_pid"] = 9999
    assert monitor.is_foreground_active() is False
    state["front_pid"] = 4242
    assert monitor.is_foreground_active() is True

    state["screen_locked"] = True
    assert monitor.is_screen_locked() is True
    state["screen_locked"] = False

    state["window_present"] = False
    assert monitor.is_window_present() is False
    state["window_present"] = True

    # 5. 即使正处于脚本输入窗口期，Ctrl+Shift+Q 全局急停也必须立即生效并吞掉按键（返回 None）
    monitor.mark_script_input_window(0.50)
    estop_event = {
        fake_q.kCGEventSourceUserData: 0,
        fake_q.kCGKeyboardEventKeycode: 12,  # kVK_ANSI_Q
        "flags": fake_q.kCGEventFlagMaskControl | fake_q.kCGEventFlagMaskShift,
    }
    swallowed = monitor.process_cg_event(fake_q.kCGEventKeyDown, estop_event)
    assert swallowed is None
    assert monitor.is_emergency_stopped() is True
    ev_estop = monitor.poll_interrupt()
    assert ev_estop is not None and ev_estop.kind == "emergency_stop"


def test_macos_overlay_bar_outside_window_placement_nonactivating_and_bidirectional_toggle() -> None:
    """无焦点悬浮状态条严格位于游戏窗口顶边外侧（裁剪区外），不抢焦且支持双向暂停/继续回调。"""
    geom = default_test_window_geometry()
    frame_q = compute_overlay_frame_quartz(geom, bar_height_pt=28.0, gap_pt=4.0)
    # 顶边外侧：bottom = frame_q.y + frame_q.h <= geom.y_pt（严格不侵入窗口内）
    assert frame_q[1] + frame_q[3] <= geom.y_pt
    assert frame_q[0] == pytest.approx(geom.x_pt)
    assert frame_q[2] == pytest.approx(geom.w_pt)

    # AppKit 左下角 Y 翻转验证
    ak_x, ak_y, ak_w, ak_h = quartz_rect_to_appkit_rect(frame_q, screen_height_pt=1080.0)
    assert (ak_x, ak_w, ak_h) == (frame_q[0], frame_q[2], frame_q[3])
    assert ak_y == pytest.approx(1080.0 - (frame_q[1] + frame_q[3]))

    # 使用注入的虚拟面板驱动验证渲染同步与点击暂停/继续双向回调
    panel_log: list[tuple[str, object]] = []

    class FakePanelDriver:
        def show(self) -> None:
            panel_log.append(("show", True))

        def hide(self) -> None:
            panel_log.append(("hide", True))

        def set_frame(self, quartz_rect: tuple[float, float, float, float]) -> None:
            panel_log.append(("frame", quartz_rect))

        def render(self, *, text: str, button_title: str, color_hex: str) -> None:
            panel_log.append(("render", (text, button_title, color_hex)))

    bar = MacOSOverlayBar(panel_driver=FakePanelDriver())
    assert isinstance(bar, OverlayBar)

    toggles: list[bool] = []
    bar.set_pause_toggle_callback(lambda paused: toggles.append(paused))
    bar.attach_to_window(geom)
    bar.show()
    bar.update(OverlayState(status="running", label="巡检运行中", account_name="大号", paused=False))

    # 用户点击悬浮条暂停按钮 -> 回调 paused=True；再次点击 -> 回调 paused=False
    bar.trigger_pause_button()
    bar.update(OverlayState(status="paused", label="手动暂停中", account_name="大号", paused=True))
    bar.trigger_pause_button()
    bar.hide()

    assert toggles == [True, False]
    assert any(kind == "frame" and rect[1] + rect[3] <= geom.y_pt for kind, rect in panel_log)
    render_calls = [payload for kind, payload in panel_log if kind == "render"]
    assert render_calls[0][1] == "暂停"
    assert render_calls[1][1] == "继续"


def test_macos_notifier_escapes_applescript_and_dispatches_notification() -> None:
    """MacOSNotifier 安全转义引号/反斜杠并投递 macOS 本地系统通知。"""
    assert escape_applescript_string('警告 "测试" \\ 换行\n第二行') == '警告 \\"测试\\" \\\\ 换行 第二行'

    commands: list[list[str]] = []

    def _fake_runner(cmd: list[str]) -> int:
        commands.append(cmd)
        return 0

    notifier = MacOSNotifier(command_runner=_fake_runner, platform_name="darwin")
    assert isinstance(notifier, Notifier)
    notifier.notify(
        NotificationPayload(
            title='安全熔断 "主号"',
            message="检测到未知遮挡，已保护性停机",
            level="error",
            account_id=7,
        )
    )
    assert len(commands) == 1
    assert commands[0][:2] == ["osascript", "-e"]
    script = commands[0][2]
    assert "display notification" in script
    assert '安全熔断 \\"主号\\"' in script
    assert "检测到未知遮挡，已保护性停机" in script


# ---------------------------------------------------------------------------
# Slice 4: build_macos_platform_ports 统一工厂与 RealExecutionEngine 延迟装配/权限安全停机
# ---------------------------------------------------------------------------


def test_build_macos_platform_ports_assembles_all_six_protocols_and_guards_permissions() -> None:
    """build_macos_platform_ports 统一装配六端口 PlatformPorts，权限不足时直接拒绝并给出中文引导。"""
    from backend.vision.macos import build_macos_platform_ports
    from backend.vision.ports import PlatformPorts, VisionPipeline

    fake_q, _ = _build_fake_quartz_for_input()
    fake_q.CGPreflightScreenCaptureAccess = lambda: False
    fake_as = SimpleNamespace(AXIsProcessTrusted=lambda: False)

    with pytest.raises(MacOSPermissionError) as perm_exc:
        build_macos_platform_ports(
            frameworks={"Quartz": fake_q, "ApplicationServices": fake_as},
            check_permissions=True,
        )
    assert "屏幕录制" in str(perm_exc.value)
    assert "辅助功能" in str(perm_exc.value)

    # 授予权限后可完整装配全部六端口 Protocol
    fake_q.CGPreflightScreenCaptureAccess = lambda: True
    fake_as.AXIsProcessTrusted = lambda: True
    ports = build_macos_platform_ports(
        frameworks={
            "Quartz": fake_q,
            "ApplicationServices": fake_as,
            "Vision": SimpleNamespace(),
            "AppKit": SimpleNamespace(),
            "Cocoa": SimpleNamespace(),
            "ScreenCaptureKit": SimpleNamespace(),
            "CoreMedia": SimpleNamespace(),
        },
        use_native_overlay=False,
        check_permissions=True,
    )
    assert isinstance(ports, PlatformPorts)
    assert isinstance(ports.window, WindowSession)
    assert isinstance(ports.input_driver, InputDriver)
    assert isinstance(ports.activity_monitor, HumanActivityMonitor)
    assert isinstance(ports.overlay_bar, OverlayBar)
    assert isinstance(ports.vision, VisionPipeline)
    assert isinstance(ports.clock, RuntimeClock)
    assert isinstance(ports.notifier, Notifier)

    # 验证 build_macos_platform_ports 已自动将 window 的脚本输入窗口期标记绑定到 activity_monitor
    # 行为验证：构造仅允许 Layer 3 点击生效的窗口与框架，触发一次 raise_window 后，
    # 紧随的无标签 MouseMoved 落在脚本窗口期内不会被 activity_monitor 误判为人类输入。
    bind_clock = VirtualClock(start_monotonic_s=50.0)
    bind_frameworks, bind_state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        on_cg_post=lambda st, rec: (
            st.__setitem__("front_pid", 4321),
            st.__setitem__("front_name", "WeChat"),
        )
        if rec["type"] == 2  # kCGEventLeftMouseUp
        else None,
    )
    bind_q = bind_frameworks["Quartz"]
    bind_q.CGPreflightScreenCaptureAccess = lambda: True
    bind_q.kCGEventKeyDown = 10
    bind_q.kCGEventRightMouseDown = 3
    bind_q.kCGEventOtherMouseDown = 25
    bind_q.kCGEventLeftMouseDragged = 6
    bind_q.kCGEventScrollWheel = 22
    bind_q.kCGEventTapDisabledByTimeout = 0xFFFFFFFE
    bind_q.kCGEventTapDisabledByUserInput = 0xFFFFFFFF
    bind_q.kCGKeyboardEventKeycode = 9
    bind_q.kCGEventFlagMaskControl = 1 << 18
    bind_q.kCGEventFlagMaskShift = 1 << 17
    bind_q.CGEventGetIntegerValueField = lambda ev, field: ev.get(field, 0)
    bind_q.CGEventGetFlags = lambda ev: ev.get("flags", 0)
    bind_q.CGSessionCopyCurrentDictionary = lambda: {"CGSSessionScreenIsLocked": False}
    bind_frameworks["ApplicationServices"].AXIsProcessTrusted = lambda: True
    bind_frameworks["Vision"] = SimpleNamespace()
    bind_frameworks["ScreenCaptureKit"] = SimpleNamespace()
    bind_frameworks["CoreMedia"] = SimpleNamespace()

    bound_ports = build_macos_platform_ports(
        clock=bind_clock,
        frameworks=bind_frameworks,
        use_native_overlay=False,
        check_permissions=True,
    )
    assert bound_ports.window.raise_window() is True
    assert len(bind_state["posted_events"]) == 3
    # 模拟点击后 0.05s 内到达一条无标签鼠标移动，若未自动绑定脚本窗口期将误触发 human_input
    bound_ports.activity_monitor.process_cg_event(
        bind_q.kCGEventMouseMoved, {bind_q.kCGEventSourceUserData: 0}
    )
    assert bound_ports.activity_monitor.poll_interrupt() is None
    assert bound_ports.activity_monitor.seconds_since_last_human_input() == float("inf")


@pytest.mark.asyncio
async def test_real_execution_engine_supports_explicit_di_lazy_factory_and_permission_safe_stop(
    tmp_path,
) -> None:
    """RealExecutionEngine 支持显式 PlatformPorts DI、缺省延迟装配工厂及权限不足安全熔断停机。"""
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.testing import build_offline_platform_ports

    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "engine_lazy_ports.db")
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()

    from backend.engine.card_prefs import sanitize_card_preferences

    acc = store.create_account(
        nickname="实机测试号",
        channel="wx",
        server_name="S1",
        server_no="1",
        account_code="real-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=sanitize_card_preferences({}),
    )
    account_id = int(acc["id"])

    # 1. 显式 DI 注入离线 PlatformPorts，绝不触发 macOS 工厂
    bundle = build_offline_platform_ports(
        frames=[np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)]
    )
    factory_called = {"n": 0}

    def _should_not_be_called():
        factory_called["n"] += 1
        raise AssertionError("Explicit platform_ports must bypass lazy factory")

    engine_di = RealExecutionEngine(
        sink,
        platform_ports=bundle.ports,
        platform_ports_factory=_should_not_be_called,
        enable_background_loop=False,
    )
    assert engine_di.platform_ports is bundle.ports
    assert engine_di.resolve_platform_ports() is bundle.ports
    assert factory_called["n"] == 0

    store.begin_account_start(account_id)
    await engine_di.start(account_id, cfg, config_revision=1)
    assert len(bundle.overlay.states) >= 1
    assert bundle.overlay.states[-1].paused is False
    await engine_di.pause(account_id)
    assert bundle.overlay.states[-1].paused is True
    await engine_di.resume(account_id)
    assert bundle.overlay.states[-1].paused is False
    await engine_di.stop(account_id)
    assert bundle.overlay.visible is False

    # 2. 缺省构造不立即装配（零导入），仅在 resolve_platform_ports() 或 auto_bind start 时延迟装配
    lazy_calls = {"n": 0}

    def _lazy_factory():
        lazy_calls["n"] += 1
        return bundle.ports

    engine_lazy = RealExecutionEngine(sink, platform_ports_factory=_lazy_factory)
    assert engine_lazy.platform_ports is None
    assert lazy_calls["n"] == 0
    resolved = engine_lazy.resolve_platform_ports()
    assert resolved is bundle.ports
    assert lazy_calls["n"] == 1
    # 第二次调用复用缓存，不重复装配
    assert engine_lazy.resolve_platform_ports() is bundle.ports
    assert lazy_calls["n"] == 1

    # 3. auto_bind_platform_ports=True 且缺少 macOS 权限时：原子安全熔断停机并记录中文权限引导
    missing_perms = MacOSPermissions(
        screen_recording=False,
        accessibility=False,
        missing=("screen_recording", "accessibility"),
        guidance="缺少 macOS 必需系统权限：屏幕录制（Screen Recording）、辅助功能（Accessibility）。请打开「系统设置 -> 隐私与安全性」授权。",
    )

    def _failing_perm_factory():
        raise MacOSPermissionError(missing_perms)

    engine_perm_fail = RealExecutionEngine(
        sink,
        platform_ports_factory=_failing_perm_factory,
        auto_bind_platform_ports=True,
    )
    store.begin_account_start(account_id)
    await engine_perm_fail.start(account_id, cfg, config_revision=1)

    after = store.get_account(account_id)
    assert after is not None
    assert after["isStarted"] is False
    assert after["runStatus"] == "error"
    assert engine_perm_fail.get_run_status(account_id) is None

    events = store.query_evt_history(account_id, limit=5)["events"]
    assert any(
        ev["status"] == "error" and "屏幕录制" in ev.get("errorReason", "") and "辅助功能" in ev.get("errorReason", "")
        for ev in events
    )


def test_appkit_overlay_driver_never_executes_appkit_on_worker_thread() -> None:
    """工作线程调用 _AppKitOverlayPanelDriver 必须经主线程派发器转发或安全跳过，绝不可在后台线程触碰 AppKit 触发 SIGTRAP。"""
    import threading
    from backend.vision.macos.overlay_bar import _AppKitOverlayPanelDriver

    called_threads: list[int] = []
    main_tid = threading.main_thread().ident

    class _FakePanel:
        def setFloatingPanel_(self, _v: bool) -> None: ...
        def setBecomesKeyOnlyIfNeeded_(self, _v: bool) -> None: ...
        def setHidesOnDeactivate_(self, _v: bool) -> None: ...
        def setLevel_(self, _v: int) -> None: ...
        def setCollectionBehavior_(self, _v: int) -> None: ...
        def contentView(self):
            return None
        def orderFrontRegardless(self) -> None:
            called_threads.append(threading.get_ident())
        def orderOut_(self, _sender) -> None:
            called_threads.append(threading.get_ident())
        def setFrame_display_(self, _rect, _display: bool) -> None:
            called_threads.append(threading.get_ident())
        def setTitle_(self, _title: str) -> None:
            called_threads.append(threading.get_ident())

    class _FakePanelCls:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithContentRect_styleMask_backing_defer_(self, *_args):
            return _FakePanel()

    fake_appkit = SimpleNamespace(
        NSApp=object(),
        NSMakeRect=lambda x, y, w, h: (x, y, w, h),
        NSPanel=_FakePanelCls,
        NSScreen=SimpleNamespace(mainScreen=lambda: None),
    )

    # 1. 未注册主线程派发器时：后台线程调用绝不执行 AppKit 方法
    driver_no_dispatch = _AppKitOverlayPanelDriver(
        on_button_click=lambda: None,
        frameworks={"AppKit": fake_appkit},
        enforce_main_thread=True,
    )
    t1 = threading.Thread(
        target=lambda: (
            driver_no_dispatch.set_frame((0.0, 10.0, 300.0, 28.0)),
            driver_no_dispatch.show(),
            driver_no_dispatch.render(text="巡检中", button_title="暂停", color_hex="#10b981"),
            driver_no_dispatch.hide(),
        )
    )
    t1.start()
    t1.join(timeout=5.0)
    assert called_threads == []

    # 2. 注册主线程派发器时：后台线程调用被收集入派发队列，仅在主线程执行
    queued: list = []
    driver_with_dispatch = _AppKitOverlayPanelDriver(
        on_button_click=lambda: None,
        frameworks={"AppKit": fake_appkit},
        main_thread_dispatcher=queued.append,
        enforce_main_thread=True,
    )
    t2 = threading.Thread(
        target=lambda: (
            driver_with_dispatch.show(),
            driver_with_dispatch.render(text="退让中", button_title="暂停", color_hex="#f59e0b"),
            driver_with_dispatch.hide(),
        )
    )
    t2.start()
    t2.join(timeout=5.0)
    assert called_threads == []
    assert len(queued) == 3

    # 在主线程消费队列后，所有 AppKit 调用均严格落在主线程
    for fn in queued:
        fn()
    assert len(called_threads) == 3
    assert all(tid == main_tid for tid in called_threads)


# ---------------------------------------------------------------------------
# Issue #42 Slice 1: 前置诊断值对象、标题栏安全点/点级遮挡、三级前置升级链与自动绑定
# ---------------------------------------------------------------------------


def test_foreground_raise_diagnostics_is_immutable_json_safe_and_configurable_on_fake_session() -> None:
    """ForegroundRaiseDiagnostics 不可变、可 JSON 序列化，且 FrameSequenceWindowSession 支持读写 last_raise_diagnostics。"""
    import json
    from dataclasses import FrozenInstanceError
    from backend.vision import ForegroundRaiseDiagnostics, FrameSequenceWindowSession

    diag = ForegroundRaiseDiagnostics(
        succeeded=False,
        hit_layer="failed",
        frontmost_app="Google Chrome",
        frontmost_pid=8888,
        target_pid=4242,
        target_window_id=9001,
        occluders=("Google Chrome:托管控制台",),
        titlebar_point_pt=(298.5, 82.0),
        titlebar_occluders=("Finder:通知",),
        layers=(
            {"layer": "layer1_ax_appkit", "status": "timeout", "activateOk": True},
            {"layer": "layer3_titlebar_click", "status": "blocked_by_occluder", "occluders": ("Finder:通知",)},
        ),
        aborted_by=None,
    )

    with pytest.raises(FrozenInstanceError):
        diag.succeeded = True  # type: ignore[misc]

    exported = diag.to_dict()
    encoded = json.dumps(exported, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["succeeded"] is False
    assert decoded["hitLayer"] == "failed"
    assert decoded["frontmostApp"] == "Google Chrome"
    assert decoded["frontmostPid"] == 8888
    assert decoded["targetPid"] == 4242
    assert decoded["targetWindowId"] == 9001
    assert decoded["occluders"] == ["Google Chrome:托管控制台"]
    assert decoded["titlebarPointPt"] == [298.5, 82.0]
    assert decoded["titlebarOccluders"] == ["Finder:通知"]
    assert decoded["layers"][1]["occluders"] == ["Finder:通知"]
    assert decoded["abortedBy"] is None

    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    session = FrameSequenceWindowSession(frames=[frame])
    assert session.last_raise_diagnostics is None
    session.last_raise_diagnostics = diag
    assert session.last_raise_diagnostics == diag

    session_with_init = FrameSequenceWindowSession(frames=[frame], raise_diagnostics=diag)
    assert session_with_init.last_raise_diagnostics == diag


def test_compute_safe_titlebar_click_point_handles_collapsed_expanded_and_narrow_windows() -> None:
    """标题栏安全点击点严格落于顶部 44pt 中线，避开左右控件区，兼容侧栏展开并在过窄/过矮时拒点。"""
    from backend.vision.macos.window_session import compute_safe_titlebar_click_point

    # 1. 收起态（447x837，x=100, y=60）：避开左三键 (0..100) 与右胶囊 (w-150..w)
    collapsed = default_test_window_geometry(sidebar_expanded=False)
    pt_c = compute_safe_titlebar_click_point(collapsed)
    assert pt_c is not None
    cx, cy = pt_c
    assert cy == pytest.approx(collapsed.y_pt + 22.0)
    assert collapsed.x_pt + 100.0 < cx < collapsed.x_pt + collapsed.w_pt - 150.0
    assert cx == pytest.approx(collapsed.x_pt + 198.5)

    # 2. 侧栏展开态（861x837，x=100, y=60）：落在右侧 9:16 画布顶部标题栏安全中段
    expanded = default_test_window_geometry(sidebar_expanded=True)
    pt_e = compute_safe_titlebar_click_point(expanded)
    assert pt_e is not None
    ex, ey = pt_e
    assert ey == pytest.approx(expanded.y_pt + 22.0)
    # 展开态画布约在 [x+414, x+861]，安全中段应避开左侧福利边栏及右侧 150pt 胶囊区
    assert expanded.x_pt + 414.0 + 80.0 < ex < expanded.x_pt + expanded.w_pt - 150.0
    assert ex == pytest.approx(expanded.x_pt + 602.5, abs=1.0)

    # 3. 窗口过窄（左安全区 >= 右安全区）或过矮（h_pt < 44）严格返回 None
    too_narrow = WindowGeometry(
        window_id=1, pid=10, owner="WeChat", title="疯狂水世界",
        x_pt=0.0, y_pt=0.0, w_pt=240.0, h_pt=600.0, sidebar_expanded=False,
    )
    assert compute_safe_titlebar_click_point(too_narrow) is None

    too_short = WindowGeometry(
        window_id=2, pid=10, owner="WeChat", title="疯狂水世界",
        x_pt=0.0, y_pt=0.0, w_pt=447.0, h_pt=30.0, sidebar_expanded=False,
    )
    assert compute_safe_titlebar_click_point(too_short) is None


def test_find_point_occluders_checks_point_hit_ignores_lower_and_twin_windows() -> None:
    """点击点级遮挡检测仅判定点击点上方层-0窗口，放行下半区遮挡/同框双生窗/ignore_pids/非层-0窗口。"""
    from backend.vision.macos.window_session import (
        compute_safe_titlebar_click_point,
        find_point_occluders_in_cg_list,
    )

    game_geom = default_test_window_geometry(sidebar_expanded=False)  # x=100, y=60, w=447, h=837
    click_pt = compute_safe_titlebar_click_point(game_geom)
    assert click_pt is not None  # (298.5, 82.0)

    cg_windows = [
        # 上层非 layer-0 悬浮条（如本应用自身悬浮状态条），应忽略
        {
            "kCGWindowLayer": 3,
            "kCGWindowNumber": 10,
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "Python",
            "kCGWindowName": "Overlay",
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 447, "Height": 100},
        },
        # 上层在 ignore_pids 中的窗口，应忽略
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 11,
            "kCGWindowOwnerPID": 888,
            "kCGWindowOwnerName": "Helper",
            "kCGWindowName": "Ignored",
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 447, "Height": 100},
        },
        # 上层同框双生窗口（与目标窗口偏差 < 4pt），应忽略
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 12,
            "kCGWindowOwnerPID": 4243,
            "kCGWindowOwnerName": "WeChatAppEx",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowBounds": {"X": 101, "Y": 61, "Width": 447, "Height": 837},
        },
        # 上层仅遮挡游戏画布下半区（y=400..900），未覆盖标题栏点 (298.5, 82.0)
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 13,
            "kCGWindowOwnerPID": 900,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "半遮挡画布",
            "kCGWindowBounds": {"X": 100, "Y": 400, "Width": 500, "Height": 500},
        },
        # 目标游戏窗口
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": game_geom.window_id,
            "kCGWindowOwnerPID": game_geom.pid,
            "kCGWindowOwnerName": "WeChat",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 447, "Height": 837},
        },
        # 下层窗口（在目标窗口之后），即便覆盖坐标也不计为遮挡
        {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 14,
            "kCGWindowOwnerPID": 901,
            "kCGWindowOwnerName": "Finder",
            "kCGWindowName": "下层窗口",
            "kCGWindowBounds": {"X": 0, "Y": 0, "Width": 1200, "Height": 900},
        },
    ]

    # 画布下半区被遮挡，但标题栏安全点无遮挡 -> 返回空列表
    assert (
        find_point_occluders_in_cg_list(
            cg_windows, game_geom, click_pt, ignore_pids={888}
        )
        == []
    )

    # 在目标窗口之前插入一个直接压住标题栏安全点 (298.5, 82.0) 的层-0窗口 -> 必须检出
    occluding_top = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": 15,
        "kCGWindowOwnerPID": 902,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "托管控制台",
        "kCGWindowBounds": {"X": 200, "Y": 50, "Width": 300, "Height": 120},
    }
    assert find_point_occluders_in_cg_list(
        [occluding_top, *cg_windows], game_geom, click_pt, ignore_pids={888}
    ) == ["Google Chrome:托管控制台"]


def test_same_frame_foreign_window_is_detected_as_occluder_and_blocks_layer3_click() -> None:
    """异应用恰好同框（<4pt）覆盖《疯狂水世界》时，Z序/点级检测必须识别为遮挡且 Layer 3 严格拒点；微信同框双生壳仍跳过。"""
    from backend.vision.macos.window_session import (
        compute_safe_titlebar_click_point,
        find_point_occluders_in_cg_list,
    )

    game_geom = default_test_window_geometry(sidebar_expanded=False)  # x=100, y=60, w=447, h=837
    click_pt = compute_safe_titlebar_click_point(game_geom)
    assert click_pt is not None

    game_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": game_geom.window_id,
        "kCGWindowOwnerPID": game_geom.pid,
        "kCGWindowOwnerName": "WeChat",
        "kCGWindowName": "疯狂水世界",
        "kCGWindowBounds": {"X": 100.0, "Y": 60.0, "Width": 447.0, "Height": 837.0},
    }
    wechat_twin_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": 9101,
        "kCGWindowOwnerPID": game_geom.pid + 1,
        "kCGWindowOwnerName": "WeChatAppEx",
        "kCGWindowName": "疯狂水世界",
        "kCGWindowBounds": {"X": 101.0, "Y": 61.0, "Width": 447.0, "Height": 837.0},
    }
    foreign_same_frame_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": 9102,
        "kCGWindowOwnerPID": 9999,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "同框覆盖弹窗",
        "kCGWindowBounds": {"X": 100.5, "Y": 60.5, "Width": 447.0, "Height": 837.0},
    }

    # 1. 微信同框双生壳（WeChat + WeChatAppEx）仍正确跳过
    twin_geom = select_game_window_from_cg_list([wechat_twin_win, game_win], title_keyword="疯狂水世界")
    assert twin_geom is not None
    assert twin_geom.z_occluded_by == []
    assert find_point_occluders_in_cg_list([wechat_twin_win, game_win], game_geom, click_pt) == []

    # 2. 异应用同框窗口必须被 select_game_window_from_cg_list 与 find_point_occluders_in_cg_list 识别为遮挡
    occluded_geom = select_game_window_from_cg_list(
        [foreign_same_frame_win, wechat_twin_win, game_win],
        title_keyword="疯狂水世界",
    )
    assert occluded_geom is not None
    assert occluded_geom.z_occluded_by == ["Google Chrome:同框覆盖弹窗"]
    assert find_point_occluders_in_cg_list(
        [foreign_same_frame_win, wechat_twin_win, game_win],
        game_geom,
        click_pt,
    ) == ["Google Chrome:同框覆盖弹窗"]

    # 3. 端到端 Layer 3 接缝：异应用同框覆盖时严禁发送任何 CGEvent
    clock = VirtualClock(start_monotonic_s=620.0)
    marked_windows: list[float] = []

    def _cg_provider(_state, harness_game_win):
        same_bounds = dict(harness_game_win["kCGWindowBounds"])
        foreign_overlay = {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 9103,
            "kCGWindowOwnerPID": 9999,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "同框覆盖弹窗",
            "kCGWindowBounds": same_bounds,
        }
        return [foreign_overlay, harness_game_win]

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
    )
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda _g: (False, "osascript_denied"),
        script_input_window_marker=lambda dur: marked_windows.append(dur),
    )

    assert session.raise_window() is False
    assert state["posted_events"] == []
    assert marked_windows == []
    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.titlebar_occluders == ("Google Chrome:同框覆盖弹窗",)
    layer3 = next(layer for layer in diag.layers if layer.get("layer") == "layer3_titlebar_click")
    assert layer3["status"] == "blocked_by_occluder"


def _build_raise_escalation_harness(
    *,
    front_pid: int = 9999,
    front_name: str = "Google Chrome",
    game_pid: int = 4321,
    game_window_id: int = 777,
    sidebar_expanded: bool = False,
    cg_windows_provider=None,
    on_activate=None,
    on_ax_raise=None,
    on_cg_post=None,
    use_cocoa_workspace_only: bool = False,
):
    """构造可编程的 macOS 窗口前置三级升级链伪框架夹具（零 PyObjC、零真实 sleep）。"""
    state: dict[str, object] = {
        "front_pid": front_pid,
        "front_name": front_name,
        "ax_calls": [],
        "activate_calls": [],
        "posted_events": [],
        "cg_queries": 0,
    }
    w_pt = 861.0 if sidebar_expanded else 447.0
    default_game_win = {
        "kCGWindowLayer": 0,
        "kCGWindowNumber": game_window_id,
        "kCGWindowOwnerPID": game_pid,
        "kCGWindowOwnerName": "WeChat",
        "kCGWindowName": "疯狂水世界",
        "kCGWindowBounds": {"X": 100.0, "Y": 60.0, "Width": w_pt, "Height": 837.0},
    }

    class _FakeAXWin:
        def __init__(self, title: str) -> None:
            self.title = title

    game_ax_win = _FakeAXWin("疯狂水世界")
    chat_ax_win = _FakeAXWin("微信")

    def _elem_label(elem: object) -> str:
        if hasattr(elem, "title"):
            return str(getattr(elem, "title"))
        if isinstance(elem, tuple) and len(elem) >= 2:
            return f"{elem[0]}:{elem[1]}"
        return str(elem)

    def _ax_perform(elem: object, action: str) -> int:
        state["ax_calls"].append((_elem_label(elem), action))
        if on_ax_raise is not None and action == "AXRaise":
            on_ax_raise(state, elem)
        return 0

    def _ax_set(elem: object, attr: str, val: object) -> int:
        state["ax_calls"].append((_elem_label(elem), f"set:{attr}={val}"))
        return 0

    fake_as = SimpleNamespace(
        AXUIElementCreateApplication=lambda pid: ("ax_app", pid),
        AXUIElementCopyAttributeValue=lambda elem, attr, _u: (
            (0, [chat_ax_win, game_ax_win])
            if attr == "AXWindows"
            else (0, elem.title) if attr == "AXTitle" else (-1, None)
        ),
        AXUIElementPerformAction=_ax_perform,
        AXUIElementSetAttributeValue=_ax_set,
    )

    class _FakeRunningApp:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def activateWithOptions_(self, opts: int) -> bool:
            state["activate_calls"].append((self.pid, opts))
            if on_activate is not None:
                return bool(on_activate(state, self.pid, opts))
            return True

    fake_workspace = SimpleNamespace(
        sharedWorkspace=lambda: SimpleNamespace(
            frontmostApplication=lambda: SimpleNamespace(
                processIdentifier=lambda: state["front_pid"],
                localizedName=lambda: state["front_name"],
            )
        )
    )
    fake_cocoa = SimpleNamespace(
        NSRunningApplication=SimpleNamespace(
            runningApplicationWithProcessIdentifier_=lambda pid: _FakeRunningApp(pid)
        ),
        NSApplicationActivateIgnoringOtherApps=2,
    )
    if use_cocoa_workspace_only:
        fake_cocoa.NSWorkspace = fake_workspace

    fake_appkit = SimpleNamespace(NSWorkspace=fake_workspace)

    class _FakeCGEvent:
        def __init__(self, ev_type: int, pt: tuple[float, float]) -> None:
            self.ev_type = ev_type
            self.pt = pt
            self.fields: dict[int, int] = {}

    def _cg_window_list(_opt: int, _wid: int):
        state["cg_queries"] = int(state["cg_queries"]) + 1
        if cg_windows_provider is not None:
            return cg_windows_provider(state, default_game_win)
        return [default_game_win]

    def _cg_post(tap: int, ev: _FakeCGEvent) -> None:
        record = {
            "tap": tap,
            "type": ev.ev_type,
            "pt": ev.pt,
            "fields": dict(ev.fields),
            "raw_event": ev,
        }
        state["posted_events"].append(record)
        if on_cg_post is not None:
            on_cg_post(state, record)

    fake_quartz = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        kCGHIDEventTap=0,
        kCGMouseButtonLeft=0,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDown=1,
        kCGEventLeftMouseUp=2,
        kCGEventSourceUserData=42,
        CGWindowListCopyWindowInfo=_cg_window_list,
        CGPointMake=lambda x, y: (float(x), float(y)),
        CGEventCreateMouseEvent=lambda _src, ev_type, pt, _btn: _FakeCGEvent(ev_type, pt),
        CGEventSetIntegerValueField=lambda ev, field_id, val: ev.fields.__setitem__(
            int(field_id), int(val)
        ),
        CGEventPost=_cg_post,
    )

    frameworks: dict[str, object] = {
        "Quartz": fake_quartz,
        "ApplicationServices": fake_as,
        "Cocoa": fake_cocoa,
    }
    if not use_cocoa_workspace_only:
        frameworks["AppKit"] = fake_appkit

    return frameworks, state, default_game_win


def test_macos_window_session_short_circuits_when_already_frontmost_without_occlusion() -> None:
    """游戏已在前台且无 Z 序遮挡时，raise_window 零 AX/AppKit/命令/CGEvent 调用并记录 already_frontmost。"""
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=4321,
        front_name="WeChat",
        use_cocoa_workspace_only=True,  # 同时验证无 AppKit 时回退 Cocoa.NSWorkspace
    )
    clock = VirtualClock(start_monotonic_s=50.0)
    cmd_calls: list[list[str]] = []
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        command_runner=lambda cmd: cmd_calls.append(cmd) or 0,
    )

    assert session.is_game_window_frontmost() is True
    assert session.raise_window() is True
    assert state["ax_calls"] == []
    assert state["activate_calls"] == []
    assert state["posted_events"] == []
    assert cmd_calls == []
    assert clock.total_slept_s == 0.0

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is True
    assert diag.hit_layer == "already_frontmost"
    assert diag.frontmost_app == "WeChat"
    assert diag.frontmost_pid == 4321
    assert diag.target_pid == 4321
    assert diag.target_window_id == 777
    assert diag.occluders == ()


def test_macos_window_session_layer1_combines_ax_appkit_and_returns_early_on_50ms_poll() -> None:
    """Layer 1 依次执行 AXFrontmost + activateWithOptions_ + AXRaise + AXMain，并在 50ms 轮询就绪后立即提前返回。"""
    clock = VirtualClock(start_monotonic_s=100.0)
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
    )

    # 模拟系统在 100ms（2 次 50ms 轮询步进）后完成前台切换，而非立即生效
    def _switch_after_100ms(clk: VirtualClock) -> None:
        if clk.monotonic() >= 100.10 - 1e-9:
            state["front_pid"] = 4321
            state["front_name"] = "WeChat"

    clock.set_slice_hook(_switch_after_100ms)
    cmd_calls: list[list[str]] = []
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        command_runner=lambda cmd: cmd_calls.append(cmd) or 0,
    )

    assert session.raise_window() is True
    assert state["ax_calls"] == [
        ("ax_app:4321", "set:AXFrontmost=True"),
        ("疯狂水世界", "AXRaise"),
        ("疯狂水世界", "set:AXMain=True"),
    ]
    assert len(state["activate_calls"]) == 1
    assert cmd_calls == []
    assert state["posted_events"] == []
    # 在 0.10s 提前返回，绝不等待满 0.60s
    assert clock.total_slept_s == pytest.approx(0.10, abs=1e-6)

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is True
    assert diag.hit_layer == "layer1_ax_appkit"
    assert diag.frontmost_app == "WeChat"
    assert any(layer.get("layer") == "layer1_ax_appkit" and layer.get("activateOk") is True for layer in diag.layers)


def test_macos_window_session_poll_aborts_immediately_on_interrupt_check() -> None:
    """轮询等待期间命中 interrupt_check 时立即中止前置，绝不升级到 Layer 2/3，并记录 aborted_by。"""
    clock = VirtualClock(start_monotonic_s=200.0)
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
    )
    sys_activate_calls: list[int] = []
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda geom: sys_activate_calls.append(geom.pid) or (True, "mock"),
    )
    # 在第 1 次 50ms 切片后模拟人类键鼠介入
    session.set_interrupt_check(
        lambda: "human_input" if clock.monotonic() >= 200.05 - 1e-9 else None
    )

    assert session.raise_window() is False
    assert clock.total_slept_s == pytest.approx(0.05, abs=1e-6)
    assert sys_activate_calls == []
    assert state["posted_events"] == []

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.hit_layer == "failed"
    assert diag.aborted_by == "human_input"


def test_macos_window_session_layer2_activates_wechat_and_re_raises_game_above_chat_window() -> None:
    """Layer 1 超时后升级 Layer 2 优先执行 open -b 激活微信，记录 method=open_bundle_id，并立即 AXRaise/AXMain 压回主聊天窗。"""
    clock = VirtualClock(start_monotonic_s=300.0)
    chat_occluding = {"active": False}
    events_order: list[str] = []

    def _cg_provider(_state, game_win):
        if chat_occluding["active"]:
            chat_win = {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 778,
                "kCGWindowOwnerPID": 4321,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "微信",
                "kCGWindowBounds": {"X": 80.0, "Y": 40.0, "Width": 700.0, "Height": 700.0},
            }
            return [chat_win, game_win]
        return [game_win]

    def _on_ax_raise(_state, elem) -> None:
        events_order.append(f"ax_raise:{elem.title}")
        # 只有系统激活把微信切前台后，紧跟的 AXRaise 才将聊天窗压回下层
        if chat_occluding["active"] and elem.title == "疯狂水世界":
            chat_occluding["active"] = False

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
        on_ax_raise=_on_ax_raise,
    )

    cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str]) -> int:
        cmds.append(cmd)
        events_order.append("open_activate")
        # 模拟系统激活微信后，微信进入前台但主聊天窗一同抬起盖住小游戏
        state["front_pid"] = 4321
        state["front_name"] = "WeChat"
        chat_occluding["active"] = True
        return 0

    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        command_runner=_fake_runner,
    )

    assert session.raise_window() is True
    assert cmds == [["open", "-b", "com.tencent.xinWeChat"]]
    assert events_order == ["ax_raise:疯狂水世界", "open_activate", "ax_raise:疯狂水世界"]
    assert state["posted_events"] == []

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is True
    assert diag.hit_layer == "layer2_system_activate"
    assert diag.frontmost_app == "WeChat"
    assert diag.occluders == ()
    layer_names = [layer.get("layer") for layer in diag.layers]
    assert layer_names == ["layer1_ax_appkit", "layer2_system_activate"]
    layer2 = next(layer for layer in diag.layers if layer.get("layer") == "layer2_system_activate")
    assert layer2["systemActivateOk"] is True
    assert layer2["method"] == "open_bundle_id"


def test_macos_window_session_layer2_does_not_claim_success_when_chat_window_still_occludes_game() -> None:
    """Layer 2 激活微信后若主聊天窗仍遮挡《疯狂水世界》，绝不误判前置成功，且在诊断中保留遮挡者。"""
    clock = VirtualClock(start_monotonic_s=400.0)
    chat_occluding = {"active": False}

    def _cg_provider(_state, game_win):
        if chat_occluding["active"]:
            chat_win = {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 779,
                "kCGWindowOwnerPID": 4321,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "微信",
                "kCGWindowBounds": {"X": 80.0, "Y": 40.0, "Width": 700.0, "Height": 700.0},
            }
            return [chat_win, game_win]
        return [game_win]

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
    )

    def _activate_with_persistent_chat(_geom: WindowGeometry) -> tuple[bool, str]:
        state["front_pid"] = 4321
        state["front_name"] = "WeChat"
        chat_occluding["active"] = True
        return (True, "mock_system_activate")

    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=_activate_with_persistent_chat,
    )

    assert session.raise_window() is False
    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.hit_layer == "failed"
    assert diag.frontmost_app == "WeChat"
    assert diag.occluders == ("WeChat:微信",)
    layer2 = next(layer for layer in diag.layers if layer.get("layer") == "layer2_system_activate")
    assert layer2["status"] == "timeout"
    assert layer2["occluders"] == ["WeChat:微信"]


def test_macos_window_session_layer2_aborts_before_ax_raise_if_interrupted_during_system_activate() -> None:
    """Layer 2 系统激活耗时期间触发 interrupt_check 时，返回后必须立即中止，绝不调用 AXRaise/AXMain，并记录 aborted_by。"""
    clock = VirtualClock(start_monotonic_s=450.0)
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
    )
    interrupted = {"reason": None}
    ax_calls_before_sys_activate: list[int] = []

    def _blocking_system_activate(_geom: WindowGeometry) -> tuple[bool, str]:
        ax_calls_before_sys_activate.append(len(state["ax_calls"]))
        # 模拟 osascript 阻塞期间用户移动鼠标触发人工输入中断
        interrupted["reason"] = "human_input"
        return (True, "mock_slow_osascript")

    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=_blocking_system_activate,
        interrupt_check=lambda: interrupted["reason"],
    )

    assert session.raise_window() is False
    assert len(ax_calls_before_sys_activate) == 1
    # Layer 2 返回后绝不可再追加任何 AXRaise / AXMain 调用
    assert len(state["ax_calls"]) == ax_calls_before_sys_activate[0]
    assert state["posted_events"] == []

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.hit_layer == "failed"
    assert diag.aborted_by == "human_input"
    layer2 = next(layer for layer in diag.layers if layer.get("layer") == "layer2_system_activate")
    assert layer2["status"] == "aborted"
    assert layer2["abortedBy"] == "human_input"
    assert layer2["systemActivateOk"] is True
    assert layer2["method"] == "mock_slow_osascript"


def test_macos_window_session_layer3_clicks_unoccluded_titlebar_even_when_lower_canvas_is_occluded() -> None:
    """Layer 1-2 失败后，即使游戏画布下半区被部分遮挡，只要标题栏安全点无遮挡即放行带签名点击并前置成功。"""
    clock = VirtualClock(start_monotonic_s=500.0)
    lower_occluded = {"active": True}
    marked_windows: list[float] = []

    def _cg_provider(_state, game_win):
        if lower_occluded["active"]:
            # 仅遮挡游戏画布下半区 y=400..900，未遮挡顶部 44pt 标题栏点 (298.5, 82.0)
            bottom_win = {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 801,
                "kCGWindowOwnerPID": 9999,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "半遮挡画布",
                "kCGWindowBounds": {"X": 100.0, "Y": 400.0, "Width": 500.0, "Height": 500.0},
            }
            return [bottom_win, game_win]
        return [game_win]

    def _on_cg_post(st, rec) -> None:
        if rec["type"] == 2:  # kCGEventLeftMouseUp
            st["front_pid"] = 4321
            st["front_name"] = "WeChat"
            lower_occluded["active"] = False

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
        on_cg_post=_on_cg_post,
    )
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda _g: (False, "osascript_denied"),
        script_input_window_marker=lambda dur: marked_windows.append(dur),
    )

    assert session.raise_window() is True
    assert len(marked_windows) == 1
    assert marked_windows[0] >= 0.25

    posted = state["posted_events"]
    assert [ev["type"] for ev in posted] == [5, 1, 2]  # MouseMoved -> LeftMouseDown -> LeftMouseUp
    assert all(ev["pt"] == pytest.approx((298.5, 82.0)) for ev in posted)
    assert all(ev["fields"].get(42) == SCRIPT_EVENT_USER_DATA_TAG for ev in posted)

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is True
    assert diag.hit_layer == "layer3_titlebar_click"
    assert diag.titlebar_point_pt == pytest.approx((298.5, 82.0))
    assert diag.titlebar_occluders == ()
    assert diag.frontmost_app == "WeChat"
    assert diag.occluders == ()
    assert [layer.get("layer") for layer in diag.layers] == [
        "layer1_ax_appkit",
        "layer2_system_activate",
        "layer3_titlebar_click",
    ]


def test_macos_window_session_layer3_refuses_click_when_titlebar_point_is_occluded() -> None:
    """标题栏安全点击点上方存在层-0遮挡窗口时，Layer 3 严禁发送任何 CGEvent 并记录 titlebar_occluders。"""
    clock = VirtualClock(start_monotonic_s=600.0)
    marked_windows: list[float] = []

    def _cg_provider(_state, game_win):
        top_chrome = {
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 802,
            "kCGWindowOwnerPID": 9999,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "托管控制台",
            "kCGWindowBounds": {"X": 150.0, "Y": 40.0, "Width": 400.0, "Height": 200.0},
        }
        return [top_chrome, game_win]

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
    )
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda _g: (False, "osascript_denied"),
        script_input_window_marker=lambda dur: marked_windows.append(dur),
    )

    assert session.raise_window() is False
    assert state["posted_events"] == []
    assert marked_windows == []

    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.hit_layer == "failed"
    assert diag.titlebar_point_pt == pytest.approx((298.5, 82.0))
    assert diag.titlebar_occluders == ("Google Chrome:托管控制台",)
    layer3 = next(layer for layer in diag.layers if layer.get("layer") == "layer3_titlebar_click")
    assert layer3["status"] == "blocked_by_occluder"
    assert layer3["titlebarOccluders"] == ["Google Chrome:托管控制台"]


def test_macos_window_session_layer3_refuses_click_when_window_is_too_narrow() -> None:
    """窗口过窄导致标题栏无安全点击中段时，Layer 3 严格拒点且零 CGEvent。"""
    clock = VirtualClock(start_monotonic_s=650.0)

    def _cg_provider(_state, game_win):
        narrow_win = dict(game_win)
        narrow_win["kCGWindowBounds"] = {"X": 100.0, "Y": 60.0, "Width": 245.0, "Height": 600.0}
        return [narrow_win]

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        cg_windows_provider=_cg_provider,
    )
    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda _g: (False, "osascript_denied"),
    )

    assert session.raise_window() is False
    assert state["posted_events"] == []
    diag = session.last_raise_diagnostics
    assert diag is not None
    assert diag.succeeded is False
    assert diag.titlebar_point_pt is None
    layer3 = next(layer for layer in diag.layers if layer.get("layer") == "layer3_titlebar_click")
    assert layer3["status"] == "invalid_titlebar_geometry"


def test_macos_window_session_layer3_integrates_with_activity_monitor_and_recovers_mouseup_on_interrupt() -> None:
    """Layer 3 合成点击携带脚本签名并联动 MacOSHumanActivityMonitor 绝不误触发人类输入，且按压期中断必补发 LeftMouseUp。"""
    clock = VirtualClock(start_monotonic_s=700.0)
    monitor_holder: dict[str, MacOSHumanActivityMonitor] = {}

    def _on_cg_post(st, rec) -> None:
        mon = monitor_holder["monitor"]
        # 1. 将带脚本签名的合成事件实时送入 MacOSHumanActivityMonitor.process_cg_event
        mon.process_cg_event(rec["type"], rec["fields"])
        # 2. 同时模拟伴随的无标签 MouseMoved 跟随事件（由 script_input_window 保护）
        mon.process_cg_event(5, {42: 0})
        if rec["type"] == 2:
            st["front_pid"] = 4321
            st["front_name"] = "WeChat"

    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        on_cg_post=_on_cg_post,
    )
    q = frameworks["Quartz"]
    q.kCGEventKeyDown = 10
    q.kCGEventRightMouseDown = 3
    q.kCGEventOtherMouseDown = 25
    q.kCGEventLeftMouseDragged = 6
    q.kCGEventScrollWheel = 22
    q.kCGEventTapDisabledByTimeout = 0xFFFFFFFE
    q.kCGEventTapDisabledByUserInput = 0xFFFFFFFF
    q.kCGKeyboardEventKeycode = 9
    q.kCGEventFlagMaskControl = 1 << 18
    q.kCGEventFlagMaskShift = 1 << 17
    q.CGEventGetIntegerValueField = lambda ev, field: ev.get(field, 0)
    q.CGEventGetFlags = lambda ev: ev.get("flags", 0)
    q.CGSessionCopyCurrentDictionary = lambda: {"CGSSessionScreenIsLocked": False}

    session = MacOSWindowSession(
        clock=clock,
        frameworks=frameworks,
        system_activator=lambda _g: (False, "osascript_denied"),
    )
    monitor = MacOSHumanActivityMonitor(
        window_locator=session.locate_window,
        clock=clock,
        frameworks={"Quartz": q, "AppKit": frameworks["AppKit"]},
    )
    monitor_holder["monitor"] = monitor
    session.set_script_input_window_marker(monitor.mark_script_input_window)

    assert session.raise_window() is True
    assert monitor.poll_interrupt() is None
    assert monitor.seconds_since_last_human_input() == float("inf")

    # 进一步验证：若在 LeftMouseDown 之后的 hold 期间触发中断，try/finally 仍保证补发带签名的 LeftMouseUp
    state["front_pid"] = 9999
    state["front_name"] = "Google Chrome"
    state["posted_events"].clear()
    interrupt_flag = {"hit": False}

    def _on_cg_post_interrupt(st, rec) -> None:
        if rec["type"] == 1:  # LeftMouseDown 刚发出即模拟中断
            interrupt_flag["hit"] = True

    frameworks2, state2, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        on_cg_post=_on_cg_post_interrupt,
    )
    clock2 = VirtualClock(start_monotonic_s=800.0)
    session2 = MacOSWindowSession(
        clock=clock2,
        frameworks=frameworks2,
        system_activator=lambda _g: (False, "osascript_denied"),
        interrupt_check=lambda: "emergency_stop" if interrupt_flag["hit"] else None,
    )
    assert session2.raise_window() is False
    types2 = [ev["type"] for ev in state2["posted_events"]]
    assert types2 == [5, 1, 2]
    assert all(ev["fields"].get(42) == SCRIPT_EVENT_USER_DATA_TAG for ev in state2["posted_events"])
    assert session2.last_raise_diagnostics is not None
    assert session2.last_raise_diagnostics.aborted_by == "emergency_stop"


# ---------------------------------------------------------------------------
# Issue #42 真机修复：lsappinfo 实时前台应用探针与 Layer 2 open -b 优先激活
# ---------------------------------------------------------------------------


def test_parse_lsappinfo_frontmost_output_handles_chinese_spaces_unquoted_and_malformed() -> None:
    """parse_lsappinfo_frontmost_output 精准解析中文名、含空格英文名、无引号及缺字段/异常输出。"""
    from backend.vision.macos.runtime import parse_lsappinfo_frontmost_output

    wechat_raw = (
        '"微信" ASN:0x0-0x56056: (in front) \n'
        "    bundleID=[ NULL ] \n"
        "    bundle path=[ NULL ] \n"
        "    executable path=[ NULL ] \n"
        "    pid = 2779 !cgsConnection !signalled type=[ NULL ]\n"
    )
    assert parse_lsappinfo_frontmost_output(wechat_raw) == ("微信", 2779)

    chrome_raw = (
        '"Google Chrome" ASN:0x0-0x10010: (in front) \n'
        "    bundleID=[ NULL ] \n"
        "    pid = 499 !cgsConnection !signalled\n"
    )
    assert parse_lsappinfo_frontmost_output(chrome_raw) == ("Google Chrome", 499)

    # 无引号应用名
    unquoted_raw = "WeChat ASN:0x0-0x20020: (in front)\n    pid = 8801\n"
    assert parse_lsappinfo_frontmost_output(unquoted_raw) == ("WeChat", 8801)

    # 缺失 pid 或缺失名称
    no_pid_raw = '"微信" ASN:0x0-0x56056: (in front)\n    bundleID=[ NULL ]\n'
    assert parse_lsappinfo_frontmost_output(no_pid_raw) == ("微信", None)

    no_name_raw = "ASN:0x0-0x56056: (in front)\n    pid = 2779\n"
    assert parse_lsappinfo_frontmost_output(no_name_raw) == (None, 2779)

    # 空串与异常输出
    assert parse_lsappinfo_frontmost_output("") == (None, None)
    assert parse_lsappinfo_frontmost_output("lsappinfo: cannot find application") == (None, None)
    assert parse_lsappinfo_frontmost_output("pid = [ NULL ]\n") == (None, None)


def test_query_lsappinfo_frontmost_app_runs_two_step_query_and_handles_errors() -> None:
    """query_lsappinfo_frontmost_app 执行两步 lsappinfo 查询，空 ASN/非零退出/超时均安全返回 (None, None)。"""
    from backend.vision.macos.runtime import query_lsappinfo_frontmost_app

    calls: list[tuple[list[str], float]] = []

    def _ok_runner(cmd: list[str], timeout_s: float) -> SimpleNamespace:
        calls.append((list(cmd), timeout_s))
        if cmd == ["lsappinfo", "front"]:
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x56056:\n")
        if cmd == ["lsappinfo", "info", "-only", "pid", "-only", "name", "ASN:0x0-0x56056:"]:
            return SimpleNamespace(
                returncode=0,
                stdout='"微信" ASN:0x0-0x56056: (in front)\n    pid = 2779 !cgsConnection\n',
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    assert query_lsappinfo_frontmost_app(runner=_ok_runner, timeout_s=0.75) == ("微信", 2779)
    assert calls == [
        (["lsappinfo", "front"], 0.75),
        (["lsappinfo", "info", "-only", "pid", "-only", "name", "ASN:0x0-0x56056:"], 0.75),
    ]

    # 空 ASN
    assert (
        query_lsappinfo_frontmost_app(
            runner=lambda _cmd, _t: SimpleNamespace(returncode=0, stdout="   \n")
        )
        == (None, None)
    )

    # 第一步非零退出
    assert (
        query_lsappinfo_frontmost_app(
            runner=lambda _cmd, _t: SimpleNamespace(returncode=1, stdout="ASN:0x0-0x1:\n")
        )
        == (None, None)
    )

    # 第二步非零退出
    def _second_fail_runner(cmd: list[str], _t: float) -> SimpleNamespace:
        if cmd == ["lsappinfo", "front"]:
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x1:\n")
        return SimpleNamespace(returncode=2, stdout='"微信" ASN:0x0-0x1:\n    pid = 1\n')

    assert query_lsappinfo_frontmost_app(runner=_second_fail_runner) == (None, None)

    # 超时异常
    def _timeout_runner(cmd: list[str], timeout_s: float) -> SimpleNamespace:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_s)

    assert query_lsappinfo_frontmost_app(runner=_timeout_runner, timeout_s=0.5) == (None, None)


def test_resolve_frontmost_app_priority_and_zero_subprocess_with_injected_appkit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_frontmost_app 遵循 frontmost_probe > 注入 AppKit/Cocoa（零子进程）> lsappinfo > NSWorkspace 回退。"""
    import backend.vision.macos.runtime as macos_runtime
    from backend.vision.macos.runtime import resolve_frontmost_app

    lsapp_calls: list[int] = []
    loader_calls: list[str] = []

    def _fake_lsappinfo() -> tuple[str | None, int | None]:
        lsapp_calls.append(1)
        return ("微信", 2779)

    monkeypatch.setattr(macos_runtime, "query_lsappinfo_frontmost_app", _fake_lsappinfo)

    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(
                frontmostApplication=lambda: SimpleNamespace(
                    localizedName=lambda: "Google Chrome",
                    processIdentifier=lambda: 499,
                )
            )
        )
    )

    def _loader(name: str) -> object:
        loader_calls.append(name)
        if name == "AppKit":
            return fake_appkit
        raise AssertionError(f"Unexpected framework load: {name}")

    # 1. 显式注入 frontmost_probe 时最高优先，且不触发 lsappinfo 或 framework_loader
    assert (
        resolve_frontmost_app(
            {"AppKit": fake_appkit},
            framework_loader=_loader,
            frontmost_probe=lambda: ("微信", 4321),
        )
        == ("微信", 4321)
    )
    assert lsapp_calls == []
    assert loader_calls == []

    # 2. 注入 AppKit/Cocoa 时直接读取注入 NSWorkspace，零子进程
    assert (
        resolve_frontmost_app(
            {"AppKit": fake_appkit},
            framework_loader=_loader,
        )
        == ("Google Chrome", 499)
    )
    assert lsapp_calls == []
    assert loader_calls == []

    # 3. 真实运行态（未注入 AppKit/Cocoa 且无 frontmost_probe）：优先走 lsappinfo
    assert resolve_frontmost_app({}, framework_loader=_loader) == ("微信", 2779)
    assert len(lsapp_calls) == 1
    assert loader_calls == []

    # 4. 仅当 lsappinfo 返回 (None, None) 时才回退 NSWorkspace
    monkeypatch.setattr(macos_runtime, "query_lsappinfo_frontmost_app", lambda: (None, None))
    assert resolve_frontmost_app({}, framework_loader=_loader) == ("Google Chrome", 499)
    assert loader_calls == ["AppKit"]


def test_window_session_and_activity_monitor_use_live_frontmost_probe_and_keep_injected_appkit_zero_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MacOSWindowSession 与 MacOSHumanActivityMonitor 均支持 frontmost_probe 实时读前台，注入 AppKit 时零子进程。"""
    import backend.vision.macos.runtime as macos_runtime

    def _forbid_lsappinfo(*_args, **_kwargs):
        raise AssertionError("注入 frontmost_probe 或 AppKit 时严禁调用 lsappinfo 子进程")

    monkeypatch.setattr(macos_runtime, "query_lsappinfo_frontmost_app", _forbid_lsappinfo)

    # 模拟陈旧的 AppKit 缓存始终返回 Google Chrome，但实时 frontmost_probe 随切屏变化
    live_front: dict[str, object] = {"name": "Google Chrome", "pid": 9999}
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        game_pid=4321,
    )
    q = frameworks["Quartz"]
    q.CGSessionCopyCurrentDictionary = lambda: {"CGSSessionScreenIsLocked": False}

    session = MacOSWindowSession(
        frameworks=frameworks,
        frontmost_probe=lambda: (live_front["name"], live_front["pid"]),
    )
    monitor = MacOSHumanActivityMonitor(
        window_locator=session.locate_window,
        frameworks={"Quartz": q, "AppKit": frameworks["AppKit"]},
        frontmost_probe=lambda: (live_front["name"], live_front["pid"]),
    )

    assert session.is_game_window_frontmost() is False
    assert monitor.get_frontmost_app_name() == "Google Chrome"
    assert monitor.is_foreground_active() is False

    # 前台切至微信后，即便 AppKit 仍卡在陈旧 Chrome，frontmost_probe 必须实时反映为前台就绪
    live_front["name"] = "微信"
    live_front["pid"] = 4321
    assert session.is_game_window_frontmost() is True
    assert monitor.get_frontmost_app_name() == "微信"
    assert monitor.is_foreground_active() is True

    # 切回仅注入 AppKit（无 frontmost_probe）时，零子进程并直接读取注入的 NSWorkspace
    session_appkit = MacOSWindowSession(frameworks=frameworks)
    monitor_appkit = MacOSHumanActivityMonitor(
        window_locator=session_appkit.locate_window,
        frameworks={"Quartz": q, "AppKit": frameworks["AppKit"]},
    )
    assert session_appkit.is_game_window_frontmost() is False
    assert monitor_appkit.get_frontmost_app_name() == "Google Chrome"
    assert monitor_appkit.is_foreground_active() is False

    state["front_pid"] = 4321
    state["front_name"] = "WeChat"
    assert session_appkit.is_game_window_frontmost() is True
    assert monitor_appkit.get_frontmost_app_name() == "WeChat"
    assert monitor_appkit.is_foreground_active() is True


def test_macos_window_session_layer2_falls_back_to_osascript_when_open_fails_or_raises() -> None:
    """Layer 2 在 open -b 返回非零或抛异常时自动回退 osascript，并在诊断层记录 method=osascript_bundle_id。"""
    # 场景 1：open -b 返回非零 -> 回退 osascript 成功
    clock1 = VirtualClock(start_monotonic_s=900.0)
    frameworks1, state1, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
    )
    cmds1: list[list[str]] = []

    def _runner_open_nonzero(cmd: list[str]) -> int:
        cmds1.append(list(cmd))
        if cmd[:2] == ["open", "-b"]:
            return 1
        state1["front_pid"] = 4321
        state1["front_name"] = "WeChat"
        return 0

    session1 = MacOSWindowSession(
        clock=clock1,
        frameworks=frameworks1,
        command_runner=_runner_open_nonzero,
    )
    assert session1.raise_window() is True
    assert cmds1 == [
        ["open", "-b", "com.tencent.xinWeChat"],
        ["osascript", "-e", 'tell application id "com.tencent.xinWeChat" to activate'],
    ]
    diag1 = session1.last_raise_diagnostics
    assert diag1 is not None
    assert diag1.succeeded is True
    assert diag1.hit_layer == "layer2_system_activate"
    layer2_1 = next(layer for layer in diag1.layers if layer.get("layer") == "layer2_system_activate")
    assert layer2_1["systemActivateOk"] is True
    assert layer2_1["method"] == "osascript_bundle_id"

    # 场景 2：open -b 抛出异常 -> 回退 osascript 成功
    clock2 = VirtualClock(start_monotonic_s=950.0)
    frameworks2, state2, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
    )
    cmds2: list[list[str]] = []

    def _runner_open_raises(cmd: list[str]) -> int:
        cmds2.append(list(cmd))
        if cmd[:2] == ["open", "-b"]:
            raise OSError("open unavailable")
        state2["front_pid"] = 4321
        state2["front_name"] = "WeChat"
        return 0

    session2 = MacOSWindowSession(
        clock=clock2,
        frameworks=frameworks2,
        command_runner=_runner_open_raises,
    )
    assert session2.raise_window() is True
    assert cmds2 == [
        ["open", "-b", "com.tencent.xinWeChat"],
        ["osascript", "-e", 'tell application id "com.tencent.xinWeChat" to activate'],
    ]
    diag2 = session2.last_raise_diagnostics
    assert diag2 is not None
    assert diag2.hit_layer == "layer2_system_activate"
    layer2_2 = next(layer for layer in diag2.layers if layer.get("layer") == "layer2_system_activate")
    assert layer2_2["systemActivateOk"] is True
    assert layer2_2["method"] == "osascript_bundle_id"


def test_query_lsappinfo_frontmost_app_ttl_cache_hit_expire_clear_and_isolation() -> None:
    """250ms TTL 内多次查询仅调 1 次 lsappinfo，超 TTL 自动刷新，clear 立即失效，自定义 runner 默认不串味。"""
    from backend.vision.macos.runtime import (
        DEFAULT_FRONTMOST_CACHE_TTL_S,
        clear_frontmost_app_cache,
        query_lsappinfo_frontmost_app,
    )

    assert DEFAULT_FRONTMOST_CACHE_TTL_S == pytest.approx(0.25)
    clear_frontmost_app_cache()

    now_box = {"t": 100.0}
    app_state = {"name": "微信", "pid": 2779, "fail": False}
    front_calls = {"n": 0}

    def _runner(cmd: list[str], _timeout_s: float) -> SimpleNamespace:
        if app_state["fail"]:
            return SimpleNamespace(returncode=1, stdout="")
        if cmd == ["lsappinfo", "front"]:
            front_calls["n"] += 1
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x56056:\n")
        if cmd[:3] == ["lsappinfo", "info", "-only"]:
            return SimpleNamespace(
                returncode=0,
                stdout=f'"{app_state["name"]}" ASN:0x0-0x56056: (in front)\n    pid = {app_state["pid"]} !cgsConnection\n',
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    try:
        # 1. t=100.0 首次探测 -> 调 1 次 lsappinfo front+info
        res1 = query_lsappinfo_frontmost_app(
            runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
        )
        assert res1 == ("微信", 2779)
        assert front_calls["n"] == 1

        # 2. 250ms TTL 内（t=100.10 / t=100.24）多次查询直接命中缓存，不新增子进程
        app_state["name"] = "Google Chrome"
        app_state["pid"] = 888
        now_box["t"] = 100.10
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == ("微信", 2779)
        )
        now_box["t"] = 100.24
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == ("微信", 2779)
        )
        assert front_calls["n"] == 1

        # 3. 到达/超过 250ms TTL（t=100.25）自动刷新
        now_box["t"] = 100.25
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == ("Google Chrome", 888)
        )
        assert front_calls["n"] == 2

        # 4. clear_frontmost_app_cache() 立即失效，TTL 内也强制重查
        app_state["name"] = "WeChat"
        app_state["pid"] = 4321
        now_box["t"] = 100.30
        clear_frontmost_app_cache()
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == ("WeChat", 4321)
        )
        assert front_calls["n"] == 3

        # 5. 自定义 runner 未显式传 use_cache=True 时默认不跨用例串味（直接绕过缓存）
        app_state["name"] = "Safari"
        app_state["pid"] = 5555
        assert query_lsappinfo_frontmost_app(runner=_runner) == ("Safari", 5555)
        assert front_calls["n"] == 4

        # 6. 失败结果 (None, None) 不被写入缓存，下次立刻可重试恢复
        clear_frontmost_app_cache()
        app_state["fail"] = True
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == (None, None)
        )
        app_state["fail"] = False
        app_state["name"] = "微信"
        app_state["pid"] = 7777
        assert (
            query_lsappinfo_frontmost_app(
                runner=_runner, use_cache=True, clock_fn=lambda: now_box["t"]
            )
            == ("微信", 7777)
        )
        assert front_calls["n"] == 5
    finally:
        clear_frontmost_app_cache()


def test_window_session_raise_clears_frontmost_cache_and_cgevent_stays_zero_ms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """窗口主动前置时刷新前台缓存防陈旧误判；CGEventTap 急停与键鼠活动维持 0ms 实时触发。"""
    import backend.vision.macos.runtime as macos_runtime
    import backend.vision.macos.window_session as ws_mod
    from backend.vision.macos.activity_monitor import KEYCODE_F12, MacOSHumanActivityMonitor

    clear_calls = {"n": 0}
    orig_clear = macos_runtime.clear_frontmost_app_cache

    def _spy_clear() -> None:
        clear_calls["n"] += 1
        orig_clear()

    monkeypatch.setattr(ws_mod, "clear_frontmost_app_cache", _spy_clear)

    clock = VirtualClock(start_monotonic_s=500.0)
    frameworks, state, _ = _build_raise_escalation_harness(
        front_pid=9999,
        front_name="Google Chrome",
        game_pid=4321,
    )
    # 模拟 Layer 1 AX 激活后立即切换至 WeChat 前台
    orig_activate = frameworks["Cocoa"].NSRunningApplication.runningApplicationWithProcessIdentifier_

    def _activate_and_switch(pid: int) -> object:
        app = orig_activate(pid)
        orig_act_opts = app.activateWithOptions_

        def _opts(flags: int) -> bool:
            state["front_pid"] = 4321
            state["front_name"] = "WeChat"
            return bool(orig_act_opts(flags))

        app.activateWithOptions_ = _opts
        return app

    frameworks["Cocoa"].NSRunningApplication.runningApplicationWithProcessIdentifier_ = _activate_and_switch
    session = MacOSWindowSession(clock=clock, frameworks=frameworks)
    assert session.raise_window() is True
    assert clear_calls["n"] >= 1

    # 验证 CGEventTap 急停与人类输入保持 0ms 实时返回（不依赖 resolve_frontmost_app）
    q = SimpleNamespace(
        kCGEventKeyDown=10,
        kCGEventLeftMouseDown=1,
        kCGEventRightMouseDown=3,
        kCGEventOtherMouseDown=25,
        kCGEventMouseMoved=5,
        kCGEventLeftMouseDragged=6,
        kCGEventScrollWheel=22,
        kCGEventTapDisabledByTimeout=0xFFFFFFFE,
        kCGEventTapDisabledByUserInput=0xFFFFFFFF,
        kCGEventSourceUserData=42,
        kCGKeyboardEventKeycode=9,
        kCGEventFlagMaskControl=1 << 18,
        kCGEventFlagMaskShift=1 << 17,
        CGEventGetIntegerValueField=lambda ev, field: ev.get(field, 0),
        CGEventGetFlags=lambda ev: ev.get("flags", 0),
        CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": False},
    )
    probe_calls = {"n": 0}

    def _count_probe() -> tuple[str | None, int | None]:
        probe_calls["n"] += 1
        return ("WeChat", 4321)

    monitor = MacOSHumanActivityMonitor(
        window_locator=lambda: WindowGeometry(
            window_id=1, pid=4321, owner="WeChat", title="疯狂水世界",
            x_pt=0, y_pt=0, w_pt=500, h_pt=900,
        ),
        clock=clock,
        frameworks={"Quartz": q},
        frontmost_probe=_count_probe,
    )
    mouse_ev = {q.kCGEventSourceUserData: 0, "flags": 0}
    monitor.process_cg_event(q.kCGEventLeftMouseDown, mouse_ev)
    ev, _locked, _present, _fg, _geom = monitor.poll_interrupt_snapshot()
    assert ev is not None and ev.kind == "human_input"
    assert probe_calls["n"] == 0

    monitor.clear_interrupts()
    f12_ev = {q.kCGKeyboardEventKeycode: KEYCODE_F12, q.kCGEventSourceUserData: 0, "flags": 0}
    assert monitor.process_cg_event(q.kCGEventKeyDown, f12_ev) is None
    ev2, _locked2, _present2, _fg2, _geom2 = monitor.poll_interrupt_snapshot()
    assert ev2 is not None and ev2.kind == "emergency_stop"
    assert probe_calls["n"] == 0









