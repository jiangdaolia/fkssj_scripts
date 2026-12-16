"""PR #40 双轴代码审查闭环回归测试（按 TDD 逐项先红后绿）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.macos.window_session import MacOSWindowSession
from backend.vision.templates import _resolve_dual_file


# ---------------------------------------------------------------------------
# Item 3: PyObjC 同名类二次注册崩溃（_FKSSJStreamOutput 模块级惰性缓存）
# ---------------------------------------------------------------------------


def test_window_session_stream_output_nsobject_class_registered_only_once() -> None:
    """SCStream 冷却停流后再启流时，_FKSSJStreamOutput(NSObject) 绝不重复注册，且各自绑定正确 session_ref。"""
    registered_names: list[str] = []

    class FakeObjCMeta(type):
        def __new__(mcls, name, bases, namespace):
            if bases:
                if name in registered_names:
                    raise RuntimeError(f"objc.error: Class {name} is already defined")
                registered_names.append(name)
            return super().__new__(mcls, name, bases, namespace)

    class FakeNSObject(metaclass=FakeObjCMeta):
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    class FakeSCStreamConfig:
        def setWidth_(self, _v: int) -> None:
            pass

        def setHeight_(self, _v: int) -> None:
            pass

        def setPixelFormat_(self, _v: int) -> None:
            pass

        def setShowsCursor_(self, _v: bool) -> None:
            pass

        def setCaptureResolution_(self, _v: int) -> None:
            pass

        def setMinimumFrameInterval_(self, _v: object) -> None:
            pass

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
            return 2.0

        def contentRect(self) -> SimpleNamespace:
            return SimpleNamespace(size=SimpleNamespace(width=447.0, height=837.0))

    attached_delegates: list[object] = []

    class FakeSCStream:
        def addStreamOutput_type_sampleHandlerQueue_error_(self, delegate, _typ, _q, _err):
            attached_delegates.append(delegate)
            return (True, None)

        def startCaptureWithCompletionHandler_(self, cb) -> None:
            cb(None)

        def stopCaptureWithCompletionHandler_(self, cb) -> None:
            cb(None)

    raw_bgra = np.zeros((4, 4, 4), dtype=np.uint8)
    raw_bgra[:, :] = [15, 180, 220, 255]
    raw_bytes = raw_bgra.tobytes()

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _opt, _wid: [
            {
                "kCGWindowLayer": 0,
                "kCGWindowNumber": 888,
                "kCGWindowOwnerPID": 5000,
                "kCGWindowOwnerName": "WeChat",
                "kCGWindowName": "疯狂水世界",
                "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 447, "Height": 837},
            }
        ],
        CVPixelBufferLockBaseAddress=lambda _buf, _flags: None,
        CVPixelBufferUnlockBaseAddress=lambda _buf, _flags: None,
        CVPixelBufferGetWidth=lambda _buf: 4,
        CVPixelBufferGetHeight=lambda _buf: 4,
        CVPixelBufferGetBytesPerRow=lambda _buf: 16,
        CVPixelBufferGetBaseAddress=lambda _buf: raw_bytes,
    )
    fake_cocoa = SimpleNamespace(NSObject=FakeNSObject)
    fake_core_media = SimpleNamespace(
        CMTimeMake=lambda val, scale: (val, scale),
        CMSampleBufferGetImageBuffer=lambda sample: sample,
    )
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
        SCStream=SimpleNamespace(
            alloc=lambda: SimpleNamespace(initWithFilter_configuration_delegate_=lambda _f, _c, _d: FakeSCStream())
        ),
    )

    frameworks = {
        "objc": SimpleNamespace(),
        "Quartz": fake_quartz,
        "Cocoa": fake_cocoa,
        "ScreenCaptureKit": fake_sck,
        "CoreMedia": fake_core_media,
    }
    session_1 = MacOSWindowSession(frameworks=frameworks, raise_settle_s=0.0)
    session_2 = MacOSWindowSession(frameworks=frameworks, raise_settle_s=0.0)

    # 同一 session 启停两轮 + 第二个 session 启动一轮 -> 均只定义一次 _FKSSJStreamOutput
    session_1.start_stream(fps=6.0)
    session_1.stop_stream()
    session_1.start_stream(fps=6.0)
    session_2.start_stream(fps=6.0)

    assert registered_names == ["_FKSSJStreamOutput"]
    assert len(attached_delegates) == 3
    assert type(attached_delegates[0]) is type(attached_delegates[1]) is type(attached_delegates[2])
    assert isinstance(attached_delegates[0], FakeNSObject)

    # 验证两个不同 session 的 delegate 分别把帧投递到各自的 session_ref
    attached_delegates[1].stream_didOutputSampleBuffer_ofType_(None, object(), 0)
    f1 = session_1.next_stream_frame(timeout_s=0.2)
    assert f1 is not None
    assert f1.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)

    attached_delegates[2].stream_didOutputSampleBuffer_ofType_(None, object(), 0)
    f2 = session_2.next_stream_frame(timeout_s=0.2)
    assert f2 is not None
    assert f2.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)

    session_1.stop_stream()
    session_2.stop_stream()


# ---------------------------------------------------------------------------
# Item 11: templates.py 路径穿越防线加固
# ---------------------------------------------------------------------------


def test_resolve_dual_file_rejects_path_traversal(tmp_path: Path) -> None:
    """模板路径解析必须使用 is_relative_to 拦截相对穿越（../）与绝对路径越界。"""
    seed_dir = tmp_path / "seed" / "ui"
    override_dir = tmp_path / "override" / "ui"
    seed_dir.mkdir(parents=True)
    override_dir.mkdir(parents=True)
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"not-a-template")
    valid = seed_dir / "ok.png"
    valid.write_bytes(b"valid")

    resolved, src = _resolve_dual_file(seed_dir, override_dir, "ok.png")
    assert resolved == valid.resolve()
    assert src == "seed"

    with pytest.raises(ValueError, match="escapes|outside|越界|非法"):
        _resolve_dual_file(seed_dir, override_dir, "../../secret.png")

    with pytest.raises(ValueError, match="escapes|outside|越界|非法"):
        _resolve_dual_file(seed_dir, None, str(secret))


# ---------------------------------------------------------------------------
# Item 2: 失焦边沿触发（无后台退让死循环） & 急停后重启自动 reset_emergency_stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_macos_activity_monitor_foreground_lost_is_edge_triggered_and_no_yield_loop() -> None:
    """失焦事件仅在前台->后台切换瞬间上报一次，后台空闲 60s 恢复后绝不反复重入退让死循环。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
    from backend.vision.macos.activity_monitor import MacOSHumanActivityMonitor
    from backend.vision.ports import PlatformPorts
    from backend.vision.testing import (
        VirtualClock,
        build_offline_platform_ports,
        default_test_window_geometry,
    )

    clock = VirtualClock(start_monotonic_s=100.0, start_wall_ms=1_760_000_000_000)
    geom = default_test_window_geometry()
    state = {"front_pid": geom.pid}

    fake_q = SimpleNamespace(
        CGSessionCopyCurrentDictionary=lambda: {"CGSSessionScreenIsLocked": False},
    )
    fake_appkit = SimpleNamespace(
        NSWorkspace=SimpleNamespace(
            sharedWorkspace=lambda: SimpleNamespace(
                frontmostApplication=lambda: SimpleNamespace(
                    processIdentifier=lambda: state["front_pid"],
                    localizedName=lambda: "WeChat" if state["front_pid"] == geom.pid else "Safari",
                )
            )
        )
    )
    monitor = MacOSHumanActivityMonitor(
        window_locator=lambda: geom,
        clock=clock,
        frameworks={"Quartz": fake_q, "AppKit": fake_appkit},
    )

    # 1. 前台 -> 后台切换瞬间仅上报一次 foreground_lost
    assert monitor.poll_interrupt() is None
    state["front_pid"] = 99999
    ev1 = monitor.poll_interrupt()
    assert ev1 is not None and ev1.kind == "foreground_lost"
    clock.advance(5.0)
    # 持续处于后台时，不再反复构造新的 foreground_lost
    ev2 = monitor.poll_interrupt()
    assert ev2 is None

    # 切回前台再切离后台 -> 再次边沿触发一次
    state["front_pid"] = geom.pid
    assert monitor.poll_interrupt() is None
    state["front_pid"] = 99999
    ev3 = monitor.poll_interrupt()
    assert ev3 is not None and ev3.kind == "foreground_lost"

    # 2. 联动 SafetyRuntime：进入退让 -> 后台空闲 60s 恢复后，check_interrupt() 必须为 None（无死循环）
    bundle = build_offline_platform_ports(frames=[])
    ports = PlatformPorts(
        window=bundle.window,
        input_driver=bundle.humanized_input,
        activity_monitor=monitor,
        overlay_bar=bundle.overlay,
        vision=bundle.vision,
        clock=clock,
        notifier=bundle.notifier,
    )
    safety = SafetyRuntime(
        ports=ports,
        account_id=1,
        epoch="e1",
        config=SafetyRuntimeConfig(
            background_idle_resume_s=60.0,
            foreground_idle_resume_s=15.0,
            wait_poll_step_s=10.0,
            poll_slice_s=1.0,
        ),
    )
    outcome = await safety.wait_while_yielding()
    assert outcome == "resumed"
    # 依然处于后台，但已满 60s 空闲并确认恢复 -> 绝不能再次触发 foreground_lost 死循环
    clock.advance(1.0)
    assert safety.check_interrupt() is None


@pytest.mark.asyncio
async def test_real_engine_start_resets_emergency_stop_for_next_session(tmp_path: Path) -> None:
    """急停熔断停机后，玩家重新启动真实角色时 start() 必须复位急停状态，绝不立刻二次熔断。"""
    from backend.engine.card_prefs import sanitize_card_preferences
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.testing import VirtualClock, build_offline_platform_ports

    assets = load_static_asset_bundle()
    bundle = build_offline_platform_ports(
        frames=[np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)],
        start_wall_ms=1_780_279_200_000,
    )
    clock = bundle.clock
    store = StateStore(tmp_path / "estop_restart.db", clock=clock.now_ms)
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()
    acc = store.create_account(
        nickname="急停重启号",
        channel="wx",
        server_name="S1",
        server_no="1",
        account_code="estop-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=sanitize_card_preferences({}),
    )
    account_id = int(acc["id"])
    engine = RealExecutionEngine(
        sink,
        clock=clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )

    # 1. 首轮启动并触发全局急停
    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, config_revision=1)
    bundle.activity_monitor.trigger_emergency_stop("Ctrl+Shift+Q")
    res = await engine.step_duty_cycle(account_id)
    assert res == "circuit_breaker"
    assert bundle.activity_monitor.is_emergency_stopped() is True

    # 2. 重新启动新会话 -> start() 必须先 reset_emergency_stop()，不再秒熔断
    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, config_revision=1)
    assert bundle.activity_monitor.is_emergency_stopped() is False
    assert engine.get_run_status(account_id) == "running"
    await engine.stop(account_id)


# ---------------------------------------------------------------------------
# Item 4: stop() 对非活跃角色/未持锁会话绝不误释放他会话共享平台资源
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_inactive_account_does_not_release_active_sessions_platform_resources(
    tmp_path: Path,
) -> None:
    """角色 A 正在运行时，对未启动的角色 B 调用 stop(B) 绝不可停流、关监听或隐藏悬浮条。"""
    from backend.engine.card_prefs import sanitize_card_preferences
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.testing import VirtualClock, build_offline_platform_ports

    assets = load_static_asset_bundle()
    bundle = build_offline_platform_ports(
        frames=[np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)],
        start_wall_ms=1_780_279_200_000,
    )
    clock = bundle.clock
    store = StateStore(tmp_path / "stop_isolation.db", clock=clock.now_ms)
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()

    acc_a = store.create_account(
        nickname="活跃主号",
        channel="wx",
        server_name="S1",
        server_no="1",
        account_code="active-a",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=sanitize_card_preferences({}),
    )
    acc_b = store.create_account(
        nickname="空闲副号",
        channel="wx",
        server_name="S1",
        server_no="2",
        account_code="idle-b",
        sort_order=2,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=sanitize_card_preferences({}),
    )
    id_a, id_b = int(acc_a["id"]), int(acc_b["id"])
    engine = RealExecutionEngine(
        sink,
        clock=clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )

    store.begin_account_start(id_a)
    await engine.start(id_a, cfg, config_revision=1)
    bundle.window.start_stream(fps=6.0)
    assert bundle.window.is_streaming() is True
    assert bundle.activity_monitor.started is True
    assert bundle.overlay.visible is True

    # 对未启动的角色 B 调用 stop() -> 角色 A 的流、监听、悬浮条必须完好无损
    await engine.stop(id_b)
    assert bundle.window.is_streaming() is True
    assert bundle.activity_monitor.started is True
    assert bundle.overlay.visible is True
    assert engine.get_run_status(id_a) == "running"

    # 停止真正持有资源的角色 A -> 才释放全部平台资源
    await engine.stop(id_a)
    assert bundle.window.is_streaming() is False
    assert bundle.activity_monitor.started is False
    assert bundle.overlay.visible is False


# ---------------------------------------------------------------------------
# Item 5 + Item 11: 悬浮条跨线程安全同步（含 resting 抖动落库） & AppKit 色点/文案/NSButton 接线
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_overlay_pause_resume_from_worker_thread_syncs_loop_and_persists_resting_window(
    tmp_path: Path,
) -> None:
    """从非 asyncio 线程（模拟 AppKit 主线程）点击悬浮条暂停/继续，必须通过 call_soon_threadsafe 同步并持久化 resting 唤醒窗。"""
    import asyncio
    import threading

    from backend.engine.card_prefs import sanitize_card_preferences
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.testing import VirtualClock, build_offline_platform_ports

    assets = load_static_asset_bundle()
    # 上海时间 2026-06-01 03:00:00（位于 08:00-23:00 托管窗口之外）
    bundle = build_offline_platform_ports(
        frames=[np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)],
        start_wall_ms=1_780_254_000_000,
    )
    clock = bundle.clock
    store = StateStore(tmp_path / "overlay_thread.db", clock=clock.now_ms)
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "08:00-23:00"

    acc = store.create_account(
        nickname="悬浮条线程号",
        channel="wx",
        server_name="S1",
        server_no="1",
        account_code="ov-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=sanitize_card_preferences({}),
    )
    account_id = int(acc["id"])
    engine = RealExecutionEngine(
        sink,
        clock=clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )

    store.begin_account_start(account_id)
    await engine.start(account_id, cfg, config_revision=1)
    assert engine.get_run_status(account_id) == "resting"

    # 在独立线程中模拟 AppKit 悬浮条点击「暂停」
    def _click_in_ui_thread(paused_target: bool) -> None:
        assert bundle.overlay._pause_callback is not None
        bundle.overlay._pause_callback(paused_target)

    t1 = threading.Thread(target=_click_in_ui_thread, args=(True,))
    t1.start()
    t1.join(timeout=2.0)

    # 给事件循环一点机会消费 call_soon_threadsafe 与异步快照推送
    for _ in range(20):
        await asyncio.sleep(0.01)
        snap = store.get_runtime_snapshot(account_id)
        if snap and snap["runStatus"] == "paused":
            break

    snap_paused = store.get_runtime_snapshot(account_id)
    assert snap_paused is not None and snap_paused["runStatus"] == "paused"

    # 清空运行态中的 resting 窗口，验证从非 loop 线程点「继续」在窗外恢复时重新计算并持久化 resting 唤醒窗
    store.update_real_engine_runtime_state(
        account_id,
        now_ms=clock.now_ms(),
        last_cooldown_tier="",
        next_wake_min_at=None,
        next_wake_max_at=None,
        next_wake_at=None,
    )
    t2 = threading.Thread(target=_click_in_ui_thread, args=(False,))
    t2.start()
    t2.join(timeout=2.0)

    for _ in range(20):
        await asyncio.sleep(0.01)
        snap = store.get_runtime_snapshot(account_id)
        if snap and snap["runStatus"] == "resting":
            break

    snap_resumed = store.get_runtime_snapshot(account_id)
    assert snap_resumed is not None and snap_resumed["runStatus"] == "resting"
    rt = store.get_real_engine_runtime_state(account_id)
    assert rt["lastCooldownTier"] == "resting"
    assert rt["nextWakeAt"] is not None
    assert rt["nextWakeMinAt"] is not None
    assert rt["nextWakeMaxAt"] is not None
    assert rt["nextWakeMinAt"] <= rt["nextWakeAt"] <= rt["nextWakeMaxAt"]

    events = store.query_evt_history(account_id, limit=10)["events"]
    assert any("悬浮状态条" in ev["title"] and ev.get("meta", {}).get("source") == "overlay" for ev in events)
    await engine.stop(account_id)


def test_appkit_overlay_panel_driver_renders_dot_label_and_wires_nsbutton() -> None:
    """_AppKitOverlayPanelDriver 必须完整创建并更新色点、文案与 NSButton，且按钮点击真实触发回调。"""
    from backend.vision.macos.overlay_bar import MacOSOverlayBar
    from backend.vision.ports import OverlayState

    created_widgets: dict[str, object] = {}
    registered_classes: list[str] = []

    class FakeObjCMeta(type):
        def __new__(mcls, name, bases, namespace):
            if bases:
                if name in registered_classes:
                    raise RuntimeError(f"objc.error: Class {name} is already defined")
                registered_classes.append(name)
            return super().__new__(mcls, name, bases, namespace)

    class FakeNSObject(metaclass=FakeObjCMeta):
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    class FakeLayer:
        def __init__(self) -> None:
            self.background_color = None
            self.corner_radius = 0.0

        def setBackgroundColor_(self, color) -> None:
            self.background_color = color

        def setCornerRadius_(self, radius: float) -> None:
            self.corner_radius = float(radius)

    class FakeView:
        def __init__(self, rect=None) -> None:
            self.frame = rect
            self.subviews: list[object] = []
            self.wants_layer = False
            self._layer = FakeLayer()

        def setWantsLayer_(self, flag: bool) -> None:
            self.wants_layer = bool(flag)

        def layer(self) -> FakeLayer:
            return self._layer

        def addSubview_(self, view: object) -> None:
            self.subviews.append(view)

        def setFrame_(self, rect) -> None:
            self.frame = rect

    class FakeTextField(FakeView):
        def __init__(self, rect=None) -> None:
            super().__init__(rect)
            self.string_value = ""
            self.editable = True
            self.bezeled = True
            self.draws_background = True

        def setStringValue_(self, value: str) -> None:
            self.string_value = value

        def setEditable_(self, flag: bool) -> None:
            self.editable = bool(flag)

        def setBezeled_(self, flag: bool) -> None:
            self.bezeled = bool(flag)

        def setDrawsBackground_(self, flag: bool) -> None:
            self.draws_background = bool(flag)

        def setSelectable_(self, _flag: bool) -> None:
            pass

    class FakeButton(FakeView):
        def __init__(self, rect=None) -> None:
            super().__init__(rect)
            self.title = ""
            self.target = None
            self.action = None

        def setTitle_(self, title: str) -> None:
            self.title = title

        def setTarget_(self, target: object) -> None:
            self.target = target

        def setAction_(self, action: str) -> None:
            self.action = action

        def setBezelStyle_(self, _style: int) -> None:
            pass

        def click_simulated(self) -> None:
            assert self.target is not None and self.action is not None
            method_name = self.action.replace(":", "_")
            getattr(self.target, method_name)(self)

    class FakeColor:
        def __init__(self, r: float, g: float, b: float, a: float) -> None:
            self.rgba = (round(r, 3), round(g, 3), round(b, 3), round(a, 3))

        def CGColor(self):
            return ("CGColor", self.rgba)

    class FakePanel:
        def __init__(self, rect) -> None:
            self.frame = rect
            self.title = ""
            self._content_view = FakeView(rect)
            self.visible = False

        def setFloatingPanel_(self, _v: bool) -> None:
            pass

        def setBecomesKeyOnlyIfNeeded_(self, _v: bool) -> None:
            pass

        def setHidesOnDeactivate_(self, _v: bool) -> None:
            pass

        def setLevel_(self, _v: int) -> None:
            pass

        def setCollectionBehavior_(self, _v: int) -> None:
            pass

        def contentView(self) -> FakeView:
            return self._content_view

        def orderFrontRegardless(self) -> None:
            self.visible = True

        def orderOut_(self, _sender) -> None:
            self.visible = False

        def setTitle_(self, title: str) -> None:
            self.title = title

        def setFrame_display_(self, rect, _disp: bool) -> None:
            self.frame = rect

    def _make_view_alloc(cls, key: str):
        def _init_with_frame(rect):
            obj = cls(rect)
            created_widgets[key] = obj
            return obj

        return SimpleNamespace(initWithFrame_=_init_with_frame)

    fake_appkit = SimpleNamespace(
        NSApp=object(),
        NSWindowStyleMaskBorderless=0,
        NSWindowStyleMaskNonactivatingPanel=1 << 7,
        NSBackingStoreBuffered=2,
        NSFloatingWindowLevel=3,
        NSWindowCollectionBehaviorCanJoinAllSpaces=1,
        NSWindowCollectionBehaviorFullScreenAuxiliary=1 << 8,
        NSMakeRect=lambda x, y, w, h: (float(x), float(y), float(w), float(h)),
        NSPanel=SimpleNamespace(
            alloc=lambda: SimpleNamespace(
                initWithContentRect_styleMask_backing_defer_=lambda r, _m, _b, _d: created_widgets.setdefault(
                    "panel", FakePanel(r)
                )
            )
        ),
        NSView=SimpleNamespace(alloc=lambda: _make_view_alloc(FakeView, "dot")),
        NSTextField=SimpleNamespace(alloc=lambda: _make_view_alloc(FakeTextField, "label")),
        NSButton=SimpleNamespace(alloc=lambda: _make_view_alloc(FakeButton, "button")),
        NSColor=SimpleNamespace(
            colorWithCalibratedRed_green_blue_alpha_=lambda r, g, b, a: FakeColor(r, g, b, a)
        ),
        NSScreen=SimpleNamespace(mainScreen=lambda: None),
    )
    fake_cocoa = SimpleNamespace(NSObject=FakeNSObject)

    toggles: list[bool] = []
    bar = MacOSOverlayBar(
        use_native_appkit=True,
        frameworks={"AppKit": fake_appkit, "Cocoa": fake_cocoa},
    )
    bar.set_pause_toggle_callback(lambda paused: toggles.append(paused))
    bar.show()
    bar.update(OverlayState(status="running", label="巡检中", account_name="主号", paused=False))

    dot = created_widgets["dot"]
    label = created_widgets["label"]
    button = created_widgets["button"]
    assert isinstance(dot, FakeView)
    assert isinstance(label, FakeTextField)
    assert isinstance(button, FakeButton)
    assert label.string_value == "[主号] 巡检中"
    assert button.title == "暂停"
    # running (#10b981) -> (16/255, 185/255, 129/255)
    assert dot.layer().background_color == ("CGColor", (0.063, 0.725, 0.506, 1.0))

    # 真实触发 NSButton target/action -> 必须触发 pause 回调
    button.click_simulated()
    assert toggles == [True]

    bar.update(OverlayState(status="paused", label="手动暂停", account_name="主号", paused=True))
    assert button.title == "继续"
    assert dot.layer().background_color == ("CGColor", (0.392, 0.455, 0.545, 1.0))
    button.click_simulated()
    assert toggles == [True, False]

    # 创建第二个实例也不重复注册 ObjC target 类
    bar2 = MacOSOverlayBar(
        use_native_appkit=True,
        frameworks={"AppKit": fake_appkit, "Cocoa": fake_cocoa},
    )
    bar2.show()
    assert len(registered_classes) == 1


# ---------------------------------------------------------------------------
# Item 1: 消除 FastAPI 事件循环同步阻塞（巡检/长等待期间并发响应 /api/health、/pause、/stop）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_real_engine_duty_loop_never_blocks_fastapi_event_loop_during_long_wait(
    tmp_path: Path,
) -> None:
    """真实引擎处于顶号长冷却等待或阻塞巡检期间，FastAPI 主事件循环必须持续零阻塞响应 /api/health、/pause 与 /stop。"""
    import asyncio
    import time

    import httpx

    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.engine.safety_runtime import SafetyRuntimeConfig
    from backend.vision.macos.runtime import SystemRuntimeClock
    from backend.vision.ports import OcrLine, PlatformPorts
    from backend.vision.testing import build_offline_platform_ports

    # 构造带真实 SystemRuntimeClock（time.sleep）的离线端口：持续回报断线弹窗触发 3s 退避冷却等待
    real_clock = SystemRuntimeClock()
    disconnect_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[disconnect_frame],
        repeat_last=True,
    )
    bundle.ocr.register(
        None,
        "network_status",
        [OcrLine(text="网络已断开，请重新连接", bbox=(10, 10, 200, 40), confidence=0.99)],
    )
    ports = PlatformPorts(
        window=bundle.window,
        input_driver=bundle.humanized_input,
        activity_monitor=bundle.activity_monitor,
        overlay_bar=bundle.overlay,
        vision=bundle.vision,
        clock=real_clock,
        notifier=bundle.notifier,
    )

    db_path = tmp_path / "nonblocking.db"
    app = create_app(db_path=db_path, enable_mock_background_loop=False)
    real_engine = RealExecutionEngine(
        app.state.sink,
        platform_ports=ports,
        enable_background_loop=True,
        scheduler_config=RealSchedulerConfig(
            safety_config=SafetyRuntimeConfig(
                wait_poll_step_s=0.1,
                poll_slice_s=0.05,
                disconnect_base_backoff_s=3.0,
            ),
            idle_poll_s=0.05,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "零阻塞测试号",
                        "channel": "微信小游戏",
                        "serverName": "1服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]

            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await app.state.lifecycle.drain()
            # 等待后台巡检进入 3s 退避冷却等待（若同步阻塞主循环，下方 /api/health 会被卡住 >= 2.5s）
            await asyncio.sleep(0.05)

            # 1. /api/health 必须立即响应（绝不卡死）
            t0 = time.monotonic()
            health_resp = await asyncio.wait_for(client.get("/api/health"), timeout=1.0)
            elapsed_health = time.monotonic() - t0
            assert health_resp.status_code == 200
            assert elapsed_health < 0.8

            # 2. /pause 必须立即中断顶号冷却并切入 paused
            t1 = time.monotonic()
            pause_resp = await asyncio.wait_for(
                client.post(f"/api/game-accounts/{aid}/pause"), timeout=1.0
            )
            elapsed_pause = time.monotonic() - t1
            assert pause_resp.status_code == 200
            assert elapsed_pause < 0.8
            assert real_engine.get_run_status(aid) == "paused"

            # 3. /stop 必须立即退出值守循环并停机
            t2 = time.monotonic()
            stop_resp = await asyncio.wait_for(
                client.post(f"/api/game-accounts/{aid}/stop"), timeout=1.5
            )
            await asyncio.wait_for(app.state.lifecycle.drain(), timeout=1.5)
            elapsed_stop = time.monotonic() - t2
            assert stop_resp.status_code == 200
            assert elapsed_stop < 1.5
            assert real_engine.get_run_status(aid) is None


# ---------------------------------------------------------------------------
# Item 7: 生产入口默认装配真实引擎端口与值守循环（auto_bind=True, enable_background_loop=True）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_production_create_app_defaults_to_auto_bind_and_background_loop(
    tmp_path: Path,
) -> None:
    """create_app() 与 RealExecutionEngine 默认开启 auto_bind_platform_ports 与 enable_background_loop，缺权限时原子熔断。"""
    import httpx

    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.macos.runtime import MacOSPermissionError, MacOSPermissions

    app = create_app(db_path=tmp_path / "prod_default.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    assert real_eng._auto_bind_platform_ports is True
    assert real_eng._enable_background_loop is True

    # 注入一个会抛出缺权限异常的延迟装配工厂，验证生产默认配置会在 start 时自动触发延迟装配并原子熔断
    missing = MacOSPermissions(
        screen_recording=False,
        accessibility=True,
        missing=("screen_recording",),
        guidance="缺少屏幕录制权限，请在系统设置中授权。",
    )
    called = {"n": 0}

    def _perm_fail_factory():
        called["n"] += 1
        raise MacOSPermissionError(missing)

    real_eng._platform_ports_factory = _perm_fail_factory

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "生产默认装配号",
                        "channel": "微信小游戏",
                        "serverName": "1服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await app.state.lifecycle.drain()

            assert called["n"] == 1
            acc_after = app.state.store.get_account(aid)
            assert acc_after is not None
            assert acc_after["isStarted"] is False
            assert acc_after["runStatus"] == "error"


# ---------------------------------------------------------------------------
# Item 9: 严守 9 类付费硬黑名单零豁免（8 类直接付费绝对不可豁免）+ 不可伪造 VerifiedAnchorProof
# ---------------------------------------------------------------------------


def test_eight_direct_paid_zones_have_absolute_zero_exemption_and_proof_cannot_be_forged() -> None:
    """8 类直接付费/钻石/VIP/扫荡禁区 100% 绝对零豁免；VerifiedAnchorProof 不可手工伪造且在 clean_hud 上拒签。"""
    from backend.vision.calibration import (
        DEFAULT_CALIBRATION,
        DIRECT_PAID_FORBIDDEN_ZONES,
        VerifiedAnchorProof,
    )
    from backend.vision.ports import ForbiddenClickError
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    # 1. 确认直接付费禁区集合完整（含资源储量一键补满）
    assert len(DIRECT_PAID_FORBIDDEN_ZONES) == 9
    assert "right_shop_and_packs_col" not in DIRECT_PAID_FORBIDDEN_ZONES
    assert "factory_auto_produce_vip" in DIRECT_PAID_FORBIDDEN_ZONES
    assert "resident_active_refresh" in DIRECT_PAID_FORBIDDEN_ZONES
    assert "resource_storage_fill_all" in DIRECT_PAID_FORBIDDEN_ZONES

    # 2. 即使强行传入 exempt_zones（含 right_shop_and_packs_col + 该禁区自身），8 类直接付费禁区依然 100% 不可豁免
    for zone in DEFAULT_CALIBRATION.forbidden_zones:
        if zone.name in DIRECT_PAID_FORBIDDEN_ZONES:
            cx, cy = (zone.x1 + zone.x2) / 2.0, (zone.y1 + zone.y2) / 2.0
            hit = DEFAULT_CALIBRATION.check_forbidden_click(
                cx, cy, exempt_zones=frozenset({"right_shop_and_packs_col", zone.name})
            )
            assert hit == zone.name

    # 3. 严禁手工直接构造 VerifiedAnchorProof（无内部签发令牌必抛 PermissionError）
    with pytest.raises(PermissionError):
        VerifiedAnchorProof(
            anchor_name="shortage_modal_close_x",
            frame_id="fake_frame",
            x=787.0,
            y=427.0,
            evidence="template_match",
        )

    # 4. 在干净基地 HUD 帧上，即使画面贴了关闭图标也绝不签发覆盖 right_shop_and_packs_col 的证明
    store = VisionTemplateStore()
    clean_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anc = store.get_ui_anchor(name)
        th, tw = anc.image_bgr.shape[:2]
        cx, cy = anc.roi.center
        clean_frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anc.image_bgr

    bundle = build_offline_platform_ports(frames=[("clean", clean_frame)], template_store=store)
    proof_on_clean = bundle.vision.issue_modal_control_proof(
        clean_frame,
        frame_id="clean",
        anchor_name="factory_next_arrow",
        expected_pt=(852.0, 395.0),
        panel_verified=True,
    )
    assert proof_on_clean is None

    # 5. 非 clean_hud 模态帧上正向匹配 shortage_modal_close_x -> 签发合法证明并允许点击
    modal_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 40, 50), dtype=np.uint8)
    close_anc = store.get_ui_anchor("shortage_modal_close_x")
    th, tw = close_anc.image_bgr.shape[:2]
    cx, cy = close_anc.roi.center
    modal_frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = close_anc.image_bgr

    proof_valid = bundle.vision.issue_modal_control_proof(
        modal_frame,
        frame_id="modal_1",
        anchor_name="shortage_modal_close_x",
    )
    assert proof_valid is not None
    assert proof_valid.evidence == "template_match"
    bundle.humanized_input.click_verified_anchor(proof_valid, label="p0:close")
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)

    # 6. 伪造字符串 label 直接写 raw_input 落入 right_shop_and_packs_col -> 仍被 assert_no_forbidden_clicks 拦截！
    bundle.raw_input.click(830.0, 255.0, label="verified_anchor:trade_close_x|spoofed")
    with pytest.raises(AssertionError, match="right_shop_and_packs_col"):
        bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


# ---------------------------------------------------------------------------
# Item 6: 阶段 4 排产前详情卡 OCR 双重准入（库存 X/Y 上限 + 原料 <拥有>/<需求>）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage4_checks_recipe_detail_ocr_stock_cap_and_materials_before_clicking_produce(
    tmp_path: Path,
) -> None:
    """选中配方后、点击生产按钮前，必须先读详情卡 OCR：库存满上限或任一原料不足时安全跳过，绝不盲点生产按钮。"""
    from backend.engine.core import CycleContext
    from backend.engine.modules.island.factory import IslandFactoryModule
    from backend.engine.pipeline_types import FactoryBuildingSnapshot
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "stage4_detail_ocr.db")
    acc = store.create_account(
        nickname="详情卡准入号",
        channel="wx",
        server_name="1服",
        server_no="1",
        account_code="s4-ocr-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config={},
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    sink = EngineSink(store)

    tpl_store = VisionTemplateStore()
    f_fac = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 65, 60), dtype=np.uint8)
    anc = tpl_store.get_ui_anchor("red_back_btn")
    th, tw = anc.image_bgr.shape[:2]
    cx, cy = anc.roi.center
    f_fac[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anc.image_bgr

    bundle = build_offline_platform_ports(
        frames=[("fac", f_fac)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )

    selected_item = {"name": ""}
    orig_click = bundle.raw_input.click

    def _track_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "stage4:select_recipe:" in label:
            selected_item["name"] = label.rsplit(":", 1)[-1]

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    # 详情卡 OCR：
    # - 粗布 / 布匹 -> 原料不足 (碎布 1/5) -> 绝不能点击生产！
    # - 长绳 -> 库存已达上限 (库存: 100/100) -> 绝不能点击生产！
    # - 粗纸 -> 库存未满且原料充足 (库存: 2/100, 木材 50/2) -> 允许点击生产！
    def _ocr_resolver(_roi_bgr, _frame_id, roi_name, _roi_bbox):
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_recipe_detail":
            item = selected_item["name"]
            if item == "布匹":
                return [OcrLine("库存: 100/100", 0.99), OcrLine("碎布 50/20", 0.99)]
            if item == "长绳":
                return [OcrLine("库存: 1/100", 0.99), OcrLine("海藻 1/25", 0.99)]
            if item == "粗纸":
                return [OcrLine("库存: 2/100", 0.99), OcrLine("木材 50/30", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:30:00", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "keepStock": 5,
            },
            "farm": {"enabled": False},
        }
    }
    from backend.engine.core import FactScope, FactStore, ModuleRegistry, SharedResourceLedger
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT
    from tests.helpers.autonomous_stubs import DemandSeedModule, run_module_task_unit

    seed_mod = DemandSeedModule()
    fac_mod = IslandFactoryModule()
    reg = ModuleRegistry([fac_mod, seed_mod])
    projection = project_scheduling_config(cfg, module_registry=reg)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-ocr", sink=sink)
    ledger = SharedResourceLedger(
        registry=reg, projection=projection, desired_config=cfg, degradation=safety.degradation
    )
    ledger.set_inventory_snapshot(
        stock={
            "碎布": 500,
            "海藻": 500,
            "木材": 500,
            "塑料": 500,
            "淡水": 500,
            "布匹": 1,
            "长绳": 1,
            "粗纸": 2,
        },
        free_slots_by_building={"材料厂": 4},
    )
    seed_mod.seed(ledger, {"布匹": 2, "长绳": 2, "粗纸": 3})
    fstore = FactStore()
    fstore.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {
                "材料厂": FactoryBuildingSnapshot(
                    official_name="材料厂",
                    short_name="材料厂",
                    free_slots=4,
                    stock={"布匹": 1, "长绳": 100, "粗纸": 2},
                )
            },
            "visited_buildings": ("材料厂",),
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=bundle.clock.now_ms(),
        day_key="2025-12-13",
    )
    ctx = CycleContext(
        account_id=account_id,
        epoch="ep-s4-ocr",
        day_key="2025-12-13",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        ledger=ledger,
        fact_store=fstore,
    )

    await run_module_task_unit(fac_mod, "island.factory:produce", ctx)

    produce_labels = [c.label for c in bundle.raw_input.clicks if "stage4:produce:" in c.label]
    # 布匹（原料不足）与长绳（库存满上限）绝不能发出任何点击生产按钮的动作，仅粗纸允许点击生产
    assert all("布匹" not in lb for lb in produce_labels)
    assert all("长绳" not in lb for lb in produce_labels)
    assert any("粗纸" in lb for lb in produce_labels)
    produce_out = ctx.get_output("island.factory:produce") or {}
    long_queued = produce_out.get("long_queued") or {}
    assert long_queued.get("粗纸", 0) >= 1
    assert "布匹" not in long_queued
    assert "长绳" not in long_queued


# ---------------------------------------------------------------------------
# Item 10a: 阶段 3 返基地门禁熔断立即中止，绝不继续执行阶段 4-6
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage3_return_hud_gate_breaker_aborts_immediately_and_never_runs_stages_4_to_6(
    tmp_path: Path,
) -> None:
    """阶段 3 返基地后干净 HUD 门禁触发安全熔断时，必须立即中止并上抛熔断结果，绝不继续执行阶段 4-6。"""
    from backend.engine.core import (
        BaseGameplayModule,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
    )
    from backend.engine.modules.island.gather import (
        GATHER_AUTO_GEAR_ROI,
        IslandFishingModule,
        IslandSalvageModule,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = StateStore(tmp_path / "stage3_breaker.db")
    acc = store.create_account(
        nickname="阶段3熔断号",
        channel="wx",
        server_name="1服",
        server_no="1",
        account_code="s3-brk-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config={},
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    sink = EngineSink(store)
    epoch = "ep-s3-brk"
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, epoch)

    tpl_store = VisionTemplateStore()
    f_clean = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anc = tpl_store.get_ui_anchor(name)
        th, tw = anc.image_bgr.shape[:2]
        cx, cy = anc.roi.center
        f_clean[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anc.image_bgr
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 58), dtype=np.uint8)
    f_salvage_a = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 95, 120), dtype=np.uint8)
    f_salvage_b = f_salvage_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_salvage_a[gy1:gy2, gx1:gx2] = (50, 50, 50)
    f_salvage_b[gy1:gy2, gx1:gx2] = (210, 210, 210)
    f_unknown_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (30, 30, 35), dtype=np.uint8)

    state = {"phase": "hud", "sub_tick": 0}
    bundle = build_offline_platform_ports(
        frames=[("clean", f_clean)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        phase = state["phase"]
        if phase == "storage":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="storage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "go_get":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="go_get_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "salvage":
            state["sub_tick"] += 1
            img = f_salvage_a if (state["sub_tick"] % 2 == 1) else f_salvage_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"salvage_{state['sub_tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if phase == "unknown_after_salvage":
            return type(base)(
                frame_bgr=f_unknown_modal,
                timestamp_s=base.timestamp_s,
                frame_id="unknown_after_salvage",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_resource_storage" in label:
            state["phase"] = "storage"
        elif "click_storage_get" in label:
            state["phase"] = "go_get"
        elif "click_go_get" in label:
            state["phase"] = "hud"
        elif "enter_subscene_right_btn" in label:
            state["phase"] = "salvage"
        elif "exit_red_back" in label:
            state["phase"] = "unknown_after_salvage"

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr(_roi_bgr, _fid, roi_name, _bbox):
        if roi_name == "basic_materials_bar":
            return [
                OcrLine("碎布: 100/500", 0.99),
                OcrLine("鱼: 100/500", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_center":
            return [OcrLine("返航", 0.99)]
        return []

    bundle.ocr._resolver = _ocr

    desired_cfg = {
        "basic": {
            "taskPriorities": {
                "P1": ["island.gather.salvage:collect"],
            }
        },
        "gather": {"salvage": True, "fishing": True, "diving": False, "floater": False},
        "island": {
            "farm": {"enabled": False},
            "factory": {"enabled": False},
            "building": {"enabled": False},
            "cargo": False,
            "resident": {"enabled": False},
        },
        "guild": {"enabled": False},
        "battle": {"stage": {"afk": {"enabled": False}}, "trial": {"enabled": False}},
        "welfare": {"dailyTask": False, "redeemCode": False},
    }
    stage4_called = {"n": 0}

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    async def _stage4_probe_exec(_ctx: Any) -> TaskExecutionOutcome:
        stage4_called["n"] += 1
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _DownstreamProbeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="工厂",
            priority=20,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=200,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_stage4_probe_exec,
            ),
        )

    registry = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            _DownstreamProbeModule(),
        ]
    )
    projection = project_scheduling_config(desired_cfg, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch=epoch, sink=sink)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=desired_cfg,
        degradation=safety.degradation,
    )
    scheduler = TaskScheduler(registry=registry, ledger=ledger)
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch=epoch,
        desired_config=desired_cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        degradation=safety.degradation,
        registered_module_ids=registry.module_ids,
    )
    ctx.ledger = ledger
    ctx.verify_hud_on_gather_return = True

    async def _run_breaker_body(_attempt: int) -> CycleContext:
        await scheduler.hydrate(ctx)
        await scheduler.drain_until_quiescent(ctx)
        return ctx

    outcome = await safety.run_guarded_cycle(
        _run_breaker_body, desired_config=desired_cfg
    )
    assert outcome.status == "circuit_breaker"
    assert stage4_called["n"] == 0
    # 拾荒返基地已熔断 -> 绝不会继续进入钓鱼子场景
    assert not any("fishing" in c.label for c in bundle.raw_input.clicks)


# ---------------------------------------------------------------------------
# Item 10b: 阶段 0 窗口置顶必须严格先于干净 HUD 门禁截帧与点击
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_guarded_cycle_raises_background_window_before_hud_gate_capture_and_clicks() -> None:
    """获准接管后台窗口时，必须先前置窗口，再截帧和处理 HUD 门禁。"""
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    f_red = np.full((REF_WIN_H, REF_WIN_W, 3), (80, 75, 70), dtype=np.uint8)
    red_anc = tpl_store.get_ui_anchor("red_back_btn")
    th, tw = red_anc.image_bgr.shape[:2]
    cx, cy = red_anc.roi.center
    f_red[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = red_anc.image_bgr

    f_clean = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anc = tpl_store.get_ui_anchor(name)
        ath, atw = anc.image_bgr.shape[:2]
        acx, acy = anc.roi.center
        f_clean[acy - ath // 2 : acy - ath // 2 + ath, acx - atw // 2 : acx - atw // 2 + atw] = anc.image_bgr

    bundle = build_offline_platform_ports(
        frames=[("red_panel", f_red), ("clean_hud", f_clean)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )

    timeline: list[str] = []
    orig_raise = bundle.window.raise_window
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _spy_raise(geometry=None):
        timeline.append("raise_window")
        return orig_raise(geometry)

    def _spy_capture():
        timeline.append("capture_frame")
        return orig_capture()

    def _spy_click(x, y, *, safe_radius_px=None, label=""):
        timeline.append(f"click:{label}")
        return orig_click(x, y, safe_radius_px=safe_radius_px, label=label)

    bundle.window.raise_window = _spy_raise  # type: ignore[method-assign]
    bundle.window.capture_frame = _spy_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _spy_click  # type: ignore[method-assign]

    bundle.activity_monitor.set_foreground_active(False)
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch="ep-order")
    outcome = await safety.run_guarded_cycle(lambda _idx: "done")
    assert outcome.status == "completed"
    assert timeline[0] == "raise_window"
    assert timeline.index("raise_window") < timeline.index("capture_frame")
    first_click_idx = next(i for i, ev in enumerate(timeline) if ev.startswith("click:"))
    assert timeline.index("raise_window") < first_click_idx


# ---------------------------------------------------------------------------
# Item 8: 工厂卡片与农田卡片原生 tables 投影（净需求缺口表、当日实测秒产清单表、播种地块台账表）
# ---------------------------------------------------------------------------


def test_factory_and_farm_cards_project_native_tables_matching_log_module_card_schema(
    tmp_path: Path,
) -> None:
    """工厂卡片必须包含「净需求缺口表」与「当日实测秒产清单表」，农田卡片必须包含「播种地块台账表」。"""
    from backend.engine.pipeline_types import (
        CollectorSnapshot,
        FactoryBuildingSnapshot,
        FarmHarvestSnapshot,
        FarmPlantingRecord,
        FarmReplantResult,
        FixedReductionCalibration,
        GuildFulfillmentResult,
        ResidentFulfillmentResult,
        Stage0Result,
        Stage0To2Result,
        Stage1Result,
        Stage2Result,
        Stage3Result,
        Stage4Result,
        Stage5BacktrackResult,
        TopBarObservation,
        TradeFulfillmentResult,
    )
    from backend.engine.core import (
        CardAssembler,
        CycleContext,
        FactScope,
        FactStore,
        ModuleRegistry,
        SharedResourceLedger,
    )
    from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT, IslandFactoryModule
    from backend.engine.modules.island.farm import FACT_FARM_PLOTS, IslandFarmModule
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.store.database import StateStore
    from tests.helpers.autonomous_stubs import DemandSeedModule

    FACT_FIXED_REDUCTION = "island.basic:fixed_reduction"

    cfg = {
        "island": {
            "factory": {"enabled": True, "gain": True, "produce": True, "demandProduce": True},
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True, "plantMode": "custom"},
        }
    }
    seed_mod = DemandSeedModule()
    registry = ModuleRegistry([IslandFactoryModule(), IslandFarmModule(), seed_mod])
    assembler = CardAssembler(registry)
    proj = project_scheduling_config(cfg, module_registry=registry)
    now_ms = 1_765_598_400_000  # 2025-12-13 12:00:00 +08:00

    store = StateStore(tmp_path / "card_tables.db")
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="卡片表结构号",
        channel="wx",
        server_name="1服",
        server_no="1",
        account_code="tbl-01",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_id = int(acc["id"])

    cal = FixedReductionCalibration(
        day_key="2025-12-13",
        calibrated=True,
        from_cache=False,
        command_center_secs=600,
        collection_secs=600,
        total_fixed_reduction_secs=1200,
        predicted_instant_items=frozenset({"布匹", "粗纸"}),
        observed_instant_items=frozenset({"布匹"}),
    )
    ledger = SharedResourceLedger(
        registry=registry, projection=proj, desired_config=cfg
    )
    ledger.set_inventory_snapshot(
        stock={"布匹": 0, "粗铁": 1},
        free_slots_by_building={"材料厂": 4},
        effective_instant_items={"布匹"},
    )
    seed_mod.seed(ledger, {"布匹": 3, "粗铁": 3})
    fstore = FactStore()
    fstore.set_fact(
        FACT_HUD_TOP_BAR,
        TopBarObservation(level=24),
        scope=FactScope.WAVE,
        producer_task_id="test.seed",
        observed_at_ms=now_ms,
        day_key="2025-12-13",
    )
    fstore.set_fact(
        FACT_FIXED_REDUCTION,
        cal,
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=now_ms,
        day_key="2025-12-13",
    )
    fstore.set_fact(
        FACT_FARM_PLOTS,
        FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=2,
            empty_plots=2,
            crop_stock={"小麦": 5},
            seed_stock={"小麦种子": 4},
        ),
        scope=FactScope.WAVE,
        producer_task_id="island.farm:harvest",
        observed_at_ms=now_ms,
        day_key="2025-12-13",
    )
    fstore.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {
                "材料厂": FactoryBuildingSnapshot(
                    official_name="材料厂", short_name="材料厂", free_slots=4, stock={"布匹": 0}
                )
            },
            "visited_buildings": ("材料厂",),
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=now_ms,
        day_key="2025-12-13",
    )
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="ep-tables",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        daily_ledger={"observedInstantItems": ["布匹", "木板"]},
        runtime_state={
            "farmPlots": {
                "1": {"crop": "小麦", "plantedAt": now_ms - 10_000},
                "2": {"crop": "玉米", "plantedAt": now_ms - 600_000},
            }
        },
        registered_module_ids=registry.module_ids,
        ledger=ledger,
        fact_store=fstore,
    )
    ctx.set_output("island.building:collector", CollectorSnapshot(attempted=True, claimed=True))
    ctx.set_output(
        "island.farm:replant",
        FarmReplantResult(
            enabled=True,
            plant_mode="custom",
            available_empty_plots=2,
            planted_records=(
                FarmPlantingRecord(
                    plot_index=1,
                    crop="小麦",
                    seed_item="小麦种子",
                    planted_at_ms=now_ms - 10_000,
                ),
            ),
            planted_by_crop={"小麦": 1},
            persisted_farm_plots={
                "1": {"crop": "小麦", "plantedAt": now_ms - 10_000},
                "2": {"crop": "玉米", "plantedAt": now_ms - 600_000},
            },
        ),
    )
    ctx.set_output(
        "island.factory:produce",
        {
            "instant_crafted": {"布匹": 3},
            "long_queued": {"粗铁": 1},
            "buildings": {},
            "short_circuited": False,
        },
    )

    cards = assembler.assemble_cards(ctx)

    # 1. 工厂卡片原生 tables：净需求缺口表 + 当日实测秒产清单表
    fac_card = cards["工厂"]
    fac_tables = fac_card["layout"].get("tables")
    assert isinstance(fac_tables, list) and len(fac_tables) >= 2
    by_label = {t["label"]: t for t in fac_tables}
    assert "净需求缺口表" in by_label
    assert "当日实测秒产清单表" in by_label

    gap_tbl = by_label["净需求缺口表"]
    assert gap_tbl["title"] == "净需求缺口表"
    assert len(gap_tbl["columns"]) >= 3
    gap_items = {r["item"]: r for r in gap_tbl["rows"]}
    assert "布匹" in gap_items and "粗铁" in gap_items

    inst_tbl = by_label["当日实测秒产清单表"]
    assert inst_tbl["title"] == "当日实测秒产清单表"
    assert len(inst_tbl["columns"]) >= 2
    inst_items = {r["item"]: r for r in inst_tbl["rows"]}
    assert "布匹" in inst_items and "木板" in inst_items

    # 2. 农田卡片原生 tables：播种地块台账表
    farm_card = cards["农田"]
    farm_tables = farm_card["layout"].get("tables")
    assert isinstance(farm_tables, list) and len(farm_tables) >= 1
    farm_by_label = {t["label"]: t for t in farm_tables}
    assert "播种地块台账表" in farm_by_label
    plot_tbl = farm_by_label["播种地块台账表"]
    assert plot_tbl["title"] == "播种地块台账表"
    assert len(plot_tbl["columns"]) >= 3
    assert len(plot_tbl["rows"]) == 2
    crops_in_tbl = {r["crop"] for r in plot_tbl["rows"]}
    assert crops_in_tbl == {"小麦", "玉米"}
