"""窗口等比缩放自适应与几何安全熔断门禁（ADR-0018）接缝测试。"""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import (
    REF_CANVAS_W,
    REF_TITLE_H,
    REF_WIN_H,
    REF_WIN_W,
    normalize_to_ref_frame,
)
from backend.vision.ports import WindowGeometry


def _make_canvas_with_top_marker(
    *,
    total_w: int,
    total_h: int,
    title_px: int,
    canvas_x1: int = 0,
    marker_h: int = 24,
    marker_w: int = 24,
) -> np.ndarray:
    """构造顶部纯白固定标题栏 + 游戏画布左上角带绿色标记块的合成原始帧。"""
    img = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    img[:title_px, :, :] = 255
    img[title_px:, canvas_x1:, :] = (80, 40, 20)
    img[
        title_px : title_px + marker_h,
        canvas_x1 : canvas_x1 + marker_w,
        :,
    ] = (10, 220, 30)
    return img


@pytest.mark.parametrize(
    ("label", "w_pt", "h_pt", "w_px", "h_px", "title_px", "sidebar_expanded"),
    [
        # 2x Retina 缩小到 ~0.75x：画布 670×1190，顶栏仍固定 88px（整窗 670×1278）
        ("retina_downscaled_075x", 335.0, 639.0, 670, 1278, 88, False),
        # 2x Retina 实机放大 1.04x：画布 930×1652，顶栏仍固定 88px（整窗 930×1740）
        ("retina_live_104x", 465.0, 870.0, 930, 1740, 88, False),
        # 2x Retina 放大 1.35x：画布 1207×2141，顶栏仍固定 88px（整窗 1207×2229）
        ("retina_upscaled_135x", 603.5, 1114.5, 1207, 2229, 88, False),
        # 1x 非 Retina 屏：画布 720×1278，顶栏固定 44px（整窗 720×1322）
        ("non_retina_1x", 720.0, 1322.0, 720, 1322, 44, False),
        # 2x Retina 缩小 ~0.75x 且展开左侧福利栏：画布 671×1190，左侧栏 620px，顶栏 88px
        ("retina_downscaled_expanded_sidebar", 645.5, 639.0, 1291, 1278, 88, True),
    ],
)
def test_normalize_to_ref_frame_separates_fixed_titlebar_and_aligns_with_click_mapping(
    label: str,
    w_pt: float,
    h_pt: float,
    w_px: int,
    h_px: int,
    title_px: int,
    sidebar_expanded: bool,
) -> None:
    """无论等比缩小、放大、1x 屏还是展开侧栏，画布顶部边界必须零漂移对齐 y=REF_TITLE_H 并与点击坐标一致。"""
    geom = WindowGeometry(
        window_id=901,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=120.0,
        y_pt=60.0,
        w_pt=w_pt,
        h_pt=h_pt,
        w_px=w_px,
        h_px=h_px,
        sidebar_expanded=sidebar_expanded,
    )
    cx1, cy1, cx2, cy2 = geom.canvas_roi_px()
    assert cy1 == title_px, f"{label}: title_px mismatch"
    assert cy2 == h_px

    raw = _make_canvas_with_top_marker(
        total_w=w_px,
        total_h=h_px,
        title_px=title_px,
        canvas_x1=cx1,
        marker_h=max(16, int(round((cy2 - cy1) * 0.04))),
        marker_w=max(16, int(round((cx2 - cx1) * 0.08))),
    )
    norm, was_expanded = normalize_to_ref_frame(raw, title_px=title_px)

    assert was_expanded is sidebar_expanded, f"{label}: expanded flag mismatch"
    assert norm.shape == (REF_WIN_H, REF_WIN_W, 3)

    # 顶栏最后一行 (y=87) 仍为纯白，画布第一行 (y=88) 立即进入绿色标记，杜绝 +27px/-17px 顶栏漂移
    assert int(norm[REF_TITLE_H - 2, 10, 0]) > 240, f"{label}: titlebar corrupted"
    assert tuple(int(v) for v in norm[REF_TITLE_H + 2, 6]) == (10, 220, 30), (
        f"{label}: canvas top shifted; pixel at (6, {REF_TITLE_H + 2}) = {norm[REF_TITLE_H + 2, 6]}"
    )

    # 点击换算将画布顶部中心 (447, 88) 精确映回 y_pt + 44.0pt（固定标题栏底边）
    click_x, click_y = geom.ref_px_to_screen_pt(REF_CANVAS_W / 2.0, float(REF_TITLE_H))
    assert click_y == pytest.approx(60.0 + 44.0, abs=0.5)
    expected_canvas_center_x_pt = 120.0 + ((cx1 + cx2) / 2.0) / geom.scale_x
    assert click_x == pytest.approx(expected_canvas_center_x_pt, abs=0.5)


def test_normalize_to_ref_frame_without_title_px_defaults_to_ref_title_height() -> None:
    """离线无 WindowGeometry 调用时，normalize_to_ref_frame(bgr) 默认按 88px 固定顶栏分离归一化。"""
    raw = _make_canvas_with_top_marker(
        total_w=670,
        total_h=1278,
        title_px=REF_TITLE_H,
        canvas_x1=0,
        marker_h=30,
        marker_w=30,
    )
    norm, was_expanded = normalize_to_ref_frame(raw)
    assert was_expanded is False
    assert norm.shape == (REF_WIN_H, REF_WIN_W, 3)
    assert int(norm[REF_TITLE_H - 2, 10, 0]) > 240
    assert tuple(int(v) for v in norm[REF_TITLE_H + 2, 6]) == (10, 220, 30)


@pytest.mark.parametrize(
    ("w_pt", "h_pt", "w_px", "h_px", "sidebar_expanded"),
    [
        (447.0, 837.0, 894, 1674, False),  # 标准 2x Retina
        (465.0, 870.0, 930, 1740, False),  # 实机放大 1.04x
        (486.0, 907.0, 486, 907, False),  # 1x 1080p 实机标准窗（画布 486×863）
        (447.0, 837.0, 447, 837, False),  # 1x 默认尺寸（画布 447×793）
        (388.0, 734.0, 388, 734, False),  # 1x 最小安全下限（画布 388×690，实机 486×863 的 80%）
        (194.0, 389.0, 388, 778, False),  # 2x 最小安全下限（画布 388×690）
        (650.0, 1200.0, 1300, 2400, False),  # 大尺寸无上限
        (640.0, 1180.0, 640, 1180, False),  # 1x 高分屏大窗
        (861.0, 837.0, 1722, 1674, True),  # 展开侧边栏标准尺寸
        (645.5, 639.0, 1291, 1278, True),  # 展开侧边栏等比缩小安全尺寸
        (465.0, 870.0, 0, 0, False),  # 首帧前 w_px/h_px=0 按 2x 逻辑尺寸兜底
    ],
)
def test_validate_window_geometry_accepts_valid_proportional_sizes(
    w_pt: float,
    h_pt: float,
    w_px: int,
    h_px: int,
    sidebar_expanded: bool,
) -> None:
    """合法等比缩放尺寸（含大屏、1x 达标屏与展开侧栏态）均应通过几何门禁。"""
    from backend.vision.ports import validate_window_geometry

    geom = WindowGeometry(
        window_id=1,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=w_pt,
        h_pt=h_pt,
        w_px=w_px,
        h_px=h_px,
        sidebar_expanded=sidebar_expanded,
    )
    res = validate_window_geometry(geom)
    assert res.valid is True, f"Expected valid for {geom}, got {res}"
    assert res.reason_code is None
    assert res.canvas_w_px >= 388
    assert res.canvas_h_px >= 690


@pytest.mark.parametrize(
    ("w_pt", "h_pt", "w_px", "h_px", "sidebar_expanded", "expected_code"),
    [
        # 2x Retina 过小（画布 360×640 < 388×690）
        (180.0, 364.0, 360, 728, False, "too_small"),
        # 1x 非 Retina 过小（画布 360×640 < 388×690）
        (360.0, 684.0, 360, 684, False, "too_small"),
        # 过窄（画布宽高比 720/1586 = 0.454 < 0.53）
        (360.0, 837.0, 720, 1674, False, "aspect_ratio_out_of_range"),
        # 过宽但未到展开侧栏阈值（1080/1674 = 0.645 <= 0.78，画布比 1080/1586 = 0.681 > 0.60）
        (540.0, 837.0, 1080, 1674, False, "aspect_ratio_out_of_range"),
        # 展开侧栏但画布高度过小（760 - 88 = 672 < 690）
        (400.0, 380.0, 800, 760, True, "too_small"),
        # 显式标记展开侧栏但整窗宽度不足以容纳 9:16 画布
        (400.0, 837.0, 800, 1674, True, "sidebar_width_insufficient"),
        # 窗口高度不大于顶栏高度
        (447.0, 44.0, 894, 88, False, "invalid_dimensions"),
    ],
)
def test_validate_window_geometry_rejects_too_small_or_distorted_windows(
    w_pt: float,
    h_pt: float,
    w_px: int,
    h_px: int,
    sidebar_expanded: bool,
    expected_code: str,
) -> None:
    """过小或比例畸变的窗口必须被几何门禁拒绝，并输出明确中文原因与诊断元数据。"""
    from backend.vision.ports import validate_window_geometry

    geom = WindowGeometry(
        window_id=2,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=w_pt,
        h_pt=h_pt,
        w_px=w_px,
        h_px=h_px,
        sidebar_expanded=sidebar_expanded,
    )
    res = validate_window_geometry(geom)
    assert res.valid is False
    assert res.reason_code == expected_code
    assert res.message
    meta = res.to_meta()
    assert meta["reasonCode"] == expected_code
    assert meta["minCanvasWidthPx"] == 388
    assert meta["minCanvasHeightPx"] == 690


def _build_fake_macos_session(
    *,
    win_state: dict[str, object],
    stream_starts: list[tuple[int, int]] | None = None,
    stream_stops: list[str] | None = None,
):
    """构造可动态变更窗口几何与截图尺寸的伪 macOS 框架桩与 MacOSWindowSession。"""
    from types import SimpleNamespace
    from backend.vision.macos.window_session import MacOSWindowSession

    starts = stream_starts if stream_starts is not None else []
    stops = stream_stops if stream_stops is not None else []

    def _current_cg_img() -> SimpleNamespace:
        bgr: np.ndarray = win_state["raw_bgr"]  # type: ignore[assignment]
        ih, iw = bgr.shape[:2]
        bgra = np.empty((ih, iw, 4), dtype=np.uint8)
        bgra[:, :, :3] = bgr
        bgra[:, :, 3] = 255
        return SimpleNamespace(w=iw, h=ih, bpr=iw * 4, data=bgra.tobytes())

    fake_quartz = SimpleNamespace(
        CGMainDisplayID=lambda: 1,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opt, _id: [
            {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 888,
                "kCGWindowOwnerPID": 476,
                "kCGWindowOwnerName": "微信",
                "kCGWindowName": "疯狂水世界",
                "kCGWindowBounds": {
                    "X": 100.0,
                    "Y": 50.0,
                    "Width": float(win_state["w_pt"]),  # type: ignore[arg-type]
                    "Height": float(win_state["h_pt"]),  # type: ignore[arg-type]
                },
            }
        ],
        CGImageGetWidth=lambda img: img.w,
        CGImageGetHeight=lambda img: img.h,
        CGImageGetBytesPerRow=lambda img: img.bpr,
        CGImageGetDataProvider=lambda img: img.data,
        CGDataProviderCopyData=lambda data: data,
    )

    class FakeSCStreamConfig:
        def __init__(self) -> None:
            self.props: dict[str, object] = {}

        def setWidth_(self, v: int) -> None:
            self.props["width"] = int(v)

        def setHeight_(self, v: int) -> None:
            self.props["height"] = int(v)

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
            return 888

        def title(self) -> str:
            return "疯狂水世界"

    class FakeContent:
        def windows(self) -> list[FakeSCWindow]:
            return [FakeSCWindow()]

    class FakeFilterInfo:
        def pointPixelScale(self) -> float:
            return float(win_state["scale"])  # type: ignore[arg-type]

        def contentRect(self) -> SimpleNamespace:
            return SimpleNamespace(
                size=SimpleNamespace(
                    width=float(win_state["w_pt"]),  # type: ignore[arg-type]
                    height=float(win_state["h_pt"]),  # type: ignore[arg-type]
                )
            )

    class FakeSCStream:
        def __init__(self, cfg: FakeSCStreamConfig) -> None:
            self.cfg = cfg

        def addStreamOutput_type_sampleHandlerQueue_error_(self, _out, _typ, _q, _err):
            return (True, None)

        def startCaptureWithCompletionHandler_(self, cb) -> None:
            starts.append((int(self.cfg.props["width"]), int(self.cfg.props["height"])))
            cb(None)

        def stopCaptureWithCompletionHandler_(self, cb) -> None:
            stops.append("stop")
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
            captureImageWithFilter_configuration_completionHandler_=lambda _f, _c, cb: cb(
                _current_cg_img(), None
            )
        ),
        SCStream=SimpleNamespace(
            alloc=lambda: SimpleNamespace(
                initWithFilter_configuration_delegate_=lambda _f, cfg, _d: FakeSCStream(cfg)
            )
        ),
    )
    fake_core_media = SimpleNamespace(CMTimeMake=lambda v, s: (v, s))
    fake_cocoa = SimpleNamespace()
    return MacOSWindowSession(
        frameworks={
            "Quartz": fake_quartz,
            "ScreenCaptureKit": fake_sck,
            "CoreMedia": fake_core_media,
            "Cocoa": fake_cocoa,
        }
    )


def test_macos_window_session_capture_passes_dynamic_title_px_and_rejects_invalid_geometry() -> None:
    """MacOSWindowSession 单帧捕获按实测 scale_y 传入 title_px（含 1x 屏），并在尺寸越界时抛出 WindowGeometryInvalidError。"""
    from backend.vision.ports import WindowGeometryInvalidError

    # 1x 非 Retina 屏：720×1322 pt / px，顶栏 44px，画布 720×1278
    raw_1x = _make_canvas_with_top_marker(total_w=720, total_h=1322, title_px=44, marker_h=30, marker_w=30)
    win_state: dict[str, object] = {
        "w_pt": 720.0,
        "h_pt": 1322.0,
        "scale": 1.0,
        "raw_bgr": raw_1x,
    }
    session = _build_fake_macos_session(win_state=win_state)
    frame = session.capture_frame()
    assert frame.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)
    assert int(frame.frame_bgr[REF_TITLE_H - 2, 10, 0]) > 240
    assert tuple(int(v) for v in frame.frame_bgr[REF_TITLE_H + 2, 6]) == (10, 220, 30)

    # 窗口被缩到过小（1x 360×684 pt / 360×684 px，画布 360×640 < 388×690）必须拒绝并抛异常
    win_state["w_pt"] = 360.0
    win_state["h_pt"] = 684.0
    win_state["scale"] = 1.0
    win_state["raw_bgr"] = _make_canvas_with_top_marker(total_w=360, total_h=684, title_px=44)
    with pytest.raises(WindowGeometryInvalidError) as exc_info:
        session.capture_frame()
    assert exc_info.value.validation.reason_code == "too_small"


def test_macos_window_session_stream_rebuilds_on_resize_and_raises_on_invalid_resize() -> None:
    """6 FPS 流式运行中窗口被等比缩放时自动同步几何并重建流；若缩到非法尺寸则停流并抛出 WindowGeometryInvalidError。"""
    from backend.vision.ports import WindowGeometryInvalidError

    raw_init = _make_canvas_with_top_marker(total_w=894, total_h=1674, title_px=88, marker_h=32, marker_w=32)
    win_state: dict[str, object] = {
        "w_pt": 447.0,
        "h_pt": 837.0,
        "scale": 2.0,
        "raw_bgr": raw_init,
    }
    starts: list[tuple[int, int]] = []
    stops: list[str] = []
    session = _build_fake_macos_session(win_state=win_state, stream_starts=starts, stream_stops=stops)

    session.start_stream(fps=6.0)
    assert starts == [(894, 1674)]

    # 先推入一帧旧分辨率帧，随后用户把窗口拖大至 520×968 pt（1040×1936 px）
    session.push_stream_frame_bgr(raw_init, timestamp_s=1.0)
    raw_resized = _make_canvas_with_top_marker(total_w=1040, total_h=1936, title_px=88, marker_h=32, marker_w=32)
    win_state["w_pt"] = 520.0
    win_state["h_pt"] = 968.0
    win_state["raw_bgr"] = raw_resized

    # next_stream_frame 检测到尺寸变更：丢弃旧分辨率残帧、停旧流并按新尺寸 1040×1936 重建流
    stale = session.next_stream_frame(timeout_s=0.05)
    assert stale is None
    assert starts == [(894, 1674), (1040, 1936)]
    assert len(stops) == 1
    assert session.last_geometry is not None
    assert (session.last_geometry.w_pt, session.last_geometry.h_pt) == (520.0, 968.0)

    # 新流推送 1040×1936 帧，顶栏与画布零漂移对齐
    session.push_stream_frame_bgr(raw_resized, timestamp_s=2.0)
    fresh = session.next_stream_frame(timeout_s=0.2)
    assert fresh is not None
    assert tuple(int(v) for v in fresh.frame_bgr[REF_TITLE_H + 2, 6]) == (10, 220, 30)

    # 流运行中窗口被缩到过小尺寸（1x 360×684 pt / 360×684 px，画布 360×640 < 388×690）→ 停流并抛 WindowGeometryInvalidError
    win_state["w_pt"] = 360.0
    win_state["h_pt"] = 684.0
    win_state["scale"] = 1.0
    with pytest.raises(WindowGeometryInvalidError) as exc_info:
        session.next_stream_frame(timeout_s=0.05)
    assert exc_info.value.validation.reason_code == "too_small"
    assert session.is_streaming() is False


async def _build_safety_runtime_fixture(tmp_path, *, geom: WindowGeometry):
    """构造最小离线 SafetyRuntime 测试环境（干净主界面帧 + 可配置窗口几何）。"""
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.store.database import StateStore
    from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store_tpl = VisionTemplateStore()
    clean_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for anchor_name in store_tpl.clean_hud_anchor_names:
        anchor = store_tpl.get_ui_anchor(anchor_name)
        h_a, w_a = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean_frame[cy - h_a // 2 : cy - h_a // 2 + h_a, cx - w_a // 2 : cx - w_a // 2 + w_a] = (
            anchor.image_bgr
        )

    bundle = build_offline_platform_ports(
        frames=[("clean_1", clean_frame), ("clean_2", clean_frame), ("clean_3", clean_frame)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.window.geometry = geom
    db = StateStore(tmp_path / "console.db", clock=bundle.clock.now_ms)
    acc = db.create_account(
        nickname="缩放门禁测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no=1,
        account_code="acc-geom-1",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
    )
    aid = acc["id"]
    sink = EngineSink(db)
    await sink.activate_epoch(aid, "ep-geom-1")
    artifacts_dir = tmp_path / "artifacts"
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=aid,
        epoch="ep-geom-1",
        account_name="缩放门禁测试号",
        sink=sink,
        snapshot_store=SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=bundle.clock),
        trajectory_logger=RollingJsonlTrajectoryLogger(artifacts_root=artifacts_dir, clock=bundle.clock),
    )
    return runtime, bundle, db, aid


async def test_safety_runtime_triggers_window_geometry_invalid_circuit_breaker_on_too_small_window(
    tmp_path,
) -> None:
    """接管前窗口尺寸过小时，零点击触发 WINDOW_GEOMETRY_INVALID 安全熔断并输出中文引导与诊断 meta。"""
    from backend.vision.hud_gate import FaultCode

    small_geom = WindowGeometry(
        window_id=10,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=180.0,
        h_pt=364.0,
        w_px=360,
        h_px=728,
        sidebar_expanded=False,
    )
    runtime, bundle, db, aid = await _build_safety_runtime_fixture(tmp_path, geom=small_geom)

    executed: list[int] = []
    outcome = await runtime.run_guarded_cycle(lambda r: executed.append(r))

    assert outcome.status == "circuit_breaker"
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.WINDOW_GEOMETRY_INVALID
    assert outcome.rounds_started == 0
    assert executed == []
    assert bundle.raw_input.actions == []
    assert bundle.overlay.states[-1].label == "安全熔断：窗口尺寸异常"
    assert "WINDOW_GEOMETRY_INVALID" not in bundle.overlay.states[-1].label
    assert bundle.notifier.notifications
    assert "WINDOW_GEOMETRY_INVALID" not in bundle.notifier.notifications[-1].message

    events = db.query_evt_history(aid)["events"]
    err_ev = next(ev for ev in events if ev.get("meta", {}).get("faultCode") == "WINDOW_GEOMETRY_INVALID")
    assert err_ev["meta"]["faultCode"] == "WINDOW_GEOMETRY_INVALID"
    assert err_ev["meta"]["reasonCode"] == "too_small"
    assert err_ev["meta"]["canvasWidthPx"] == 360
    assert err_ev["meta"]["minCanvasWidthPx"] == 388


async def test_safety_runtime_catches_window_geometry_invalid_error_during_capture(
    tmp_path,
) -> None:
    """首帧前仅知逻辑 pt 而在截帧时实测出 1x 低清像素抛 WindowGeometryInvalidError，必须兜底触发安全熔断。"""
    from backend.vision.hud_gate import FaultCode
    from backend.vision.ports import WindowGeometryInvalidError, validate_window_geometry

    # 逻辑 pt 看起来是 360×684（未测像素前按 2x 估算 720×1280 合法），截帧时才发现 1x 像素 360×684（画布 360×640）过小
    unmeasured_geom = WindowGeometry(
        window_id=11,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=360.0,
        h_pt=684.0,
        w_px=0,
        h_px=0,
        sidebar_expanded=False,
    )
    runtime, bundle, _db, _aid = await _build_safety_runtime_fixture(tmp_path, geom=unmeasured_geom)

    measured_1x = WindowGeometry(
        window_id=11,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=360.0,
        h_pt=684.0,
        w_px=360,
        h_px=684,
        sidebar_expanded=False,
    )
    invalid_val = validate_window_geometry(measured_1x)
    assert invalid_val.valid is False

    def _raise_invalid_capture():
        raise WindowGeometryInvalidError(invalid_val)

    bundle.window.capture_frame = _raise_invalid_capture  # type: ignore[method-assign]

    outcome = await runtime.run_guarded_cycle(lambda _r: "should_not_run")
    assert outcome.status == "circuit_breaker"
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.WINDOW_GEOMETRY_INVALID
    assert outcome.rounds_started == 0
    assert bundle.raw_input.actions == []


async def test_safety_runtime_catches_window_geometry_invalid_error_during_round_execution(
    tmp_path,
) -> None:
    """轮次执行中途流式/单帧采集发现窗口被缩至非法尺寸并抛 WindowGeometryInvalidError，必须触发安全熔断。"""
    from backend.vision.hud_gate import FaultCode
    from backend.vision.ports import WindowGeometryInvalidError, validate_window_geometry

    valid_geom = WindowGeometry(
        window_id=13,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=465.0,
        h_pt=870.0,
        w_px=930,
        h_px=1740,
        sidebar_expanded=False,
    )
    runtime, bundle, db, aid = await _build_safety_runtime_fixture(tmp_path, geom=valid_geom)
    distorted = validate_window_geometry(
        WindowGeometry(
            window_id=13,
            pid=476,
            owner="微信",
            title="疯狂水世界",
            x_pt=100.0,
            y_pt=50.0,
            w_pt=540.0,
            h_pt=837.0,
            w_px=1080,
            h_px=1674,
            sidebar_expanded=False,
        )
    )
    assert distorted.valid is False

    def _round_hits_invalid_resize(_round_idx: int):
        raise WindowGeometryInvalidError(distorted)

    outcome = await runtime.run_guarded_cycle(_round_hits_invalid_resize)
    assert outcome.status == "circuit_breaker"
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.WINDOW_GEOMETRY_INVALID
    assert outcome.rounds_started == 1
    assert bundle.overlay.states[-1].label == "安全熔断：窗口尺寸异常"
    events = db.query_evt_history(aid)["events"]
    err_ev = next(ev for ev in events if ev.get("meta", {}).get("faultCode") == "WINDOW_GEOMETRY_INVALID")
    assert err_ev["meta"]["faultCode"] == "WINDOW_GEOMETRY_INVALID"
    assert err_ev["meta"]["reasonCode"] == "aspect_ratio_out_of_range"


async def test_safety_runtime_allows_valid_proportional_resized_window_across_cycles(
    tmp_path,
) -> None:
    """合法等比缩放窗口（如实机 465×870 pt）及运行间隙调整至另一合法尺寸（360×684 pt）均正常放行执行。"""
    live_geom = WindowGeometry(
        window_id=12,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=465.0,
        h_pt=870.0,
        w_px=930,
        h_px=1740,
        sidebar_expanded=False,
    )
    runtime, bundle, _db, _aid = await _build_safety_runtime_fixture(tmp_path, geom=live_geom)

    outcome_1 = await runtime.run_guarded_cycle(lambda r: f"round-{r}")
    assert outcome_1.status == "completed"
    assert outcome_1.rounds_started == 1

    # 运行间隙用户将窗口调小至另一合法等比尺寸（360×684 pt / 720×1368 px，画布 720×1280）
    bundle.window.geometry = WindowGeometry(
        window_id=12,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=360.0,
        h_pt=684.0,
        w_px=720,
        h_px=1368,
        sidebar_expanded=False,
    )
    outcome_2 = await runtime.run_guarded_cycle(lambda r: f"round-{r}")
    assert outcome_2.status == "completed"
    assert outcome_2.rounds_started == 1


def test_window_geometry_invalid_error_is_fatal_passthrough_for_scheduler_and_executor() -> None:
    """Spec Review #1: WindowGeometryInvalidError 必须属于 FATAL_PASSTHROUGH_EXCEPTIONS，禁止被调度器/执行器吞并或继续 withdraw 点击。"""
    from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
    from backend.vision.ports import WindowGeometryInvalidError

    assert WindowGeometryInvalidError in FATAL_PASSTHROUGH_EXCEPTIONS


def test_macos_window_session_stream_callback_rejects_cross_dpi_invalid_frame_and_avoids_resize_race() -> None:
    """Spec Review #2: 流回调遇到跨 DPI 跌破 388×690 的非法帧必须报错并停流，且改尺寸重建前绝不提前污染流几何。"""
    from backend.vision.ports import WindowGeometryInvalidError

    raw_init = _make_canvas_with_top_marker(total_w=720, total_h=1368, title_px=88, marker_h=32, marker_w=32)
    win_state: dict[str, object] = {
        "w_pt": 360.0,
        "h_pt": 684.0,
        "scale": 2.0,
        "raw_bgr": raw_init,
    }
    session = _build_fake_macos_session(win_state=win_state)
    session.start_stream(fps=6.0)

    # 模拟窗口拖到 1x 外接屏：逻辑 pt 仍是 360×684，但流帧像素突然跌成 360×684（画布 360×640 < 388×690）
    raw_1x_small = _make_canvas_with_top_marker(total_w=360, total_h=684, title_px=44)
    with pytest.raises(WindowGeometryInvalidError) as exc_info:
        session.push_stream_frame_bgr(raw_1x_small, timestamp_s=3.0)
    assert exc_info.value.validation.reason_code == "too_small"

    # 后续消费者调 next_stream_frame 也必须感知流几何异常、停流并抛出 WindowGeometryInvalidError
    with pytest.raises(WindowGeometryInvalidError) as next_exc:
        session.next_stream_frame(timeout_s=0.05)
    assert next_exc.value.validation.reason_code == "too_small"
    assert session.is_streaming() is False


async def test_safety_runtime_revalidates_geometry_on_takeover_retry_before_second_raise(
    tmp_path,
) -> None:
    """Spec Review #3: 前置首试失败、退避复试期间窗口被缩至非法尺寸时，复试前必须拦截并熔断，绝不再调 raise_window。"""
    from backend.engine.safety_runtime import SafetyRuntimeConfig
    from backend.vision.hud_gate import FaultCode
    from backend.vision.ports import ForegroundRaiseDiagnostics

    valid_geom = WindowGeometry(
        window_id=14,
        pid=476,
        owner="微信",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=50.0,
        w_pt=465.0,
        h_pt=870.0,
        w_px=930,
        h_px=1740,
        sidebar_expanded=False,
        z_occluded_by=["OtherApp:遮挡"],
    )
    runtime, bundle, _db, _aid = await _build_safety_runtime_fixture(tmp_path, geom=valid_geom)
    runtime.config = SafetyRuntimeConfig(
        startup_hands_off_idle_s=0.0,
        background_idle_resume_s=0.0,
        foreground_retry_backoff_s=0.01,
        max_foreground_attempts=2,
    )
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.frontmost_app_name = "OtherApp"
    bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
        succeeded=False,
        hit_layer="failed",
        frontmost_app="OtherApp",
    )

    raise_calls = 0

    def _fail_first_then_shrink(geometry=None) -> bool:
        nonlocal raise_calls
        raise_calls += 1
        # 首试前置失败后，模拟窗口在复试前被缩成非法小尺寸
        bundle.window.geometry = WindowGeometry(
            window_id=14,
            pid=476,
            owner="微信",
            title="疯狂水世界",
            x_pt=100.0,
            y_pt=50.0,
            w_pt=180.0,
            h_pt=364.0,
            w_px=360,
            h_px=728,
            sidebar_expanded=False,
            z_occluded_by=["OtherApp:遮挡"],
        )
        return False

    bundle.window.raise_window = _fail_first_then_shrink  # type: ignore[method-assign]

    outcome = await runtime.run_guarded_cycle(lambda _r: "never")
    assert outcome.status == "circuit_breaker"
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.WINDOW_GEOMETRY_INVALID
    assert raise_calls == 1
