"""公共接缝测试（Slice 5）：离线确定性回放测试基座与六端口端到端联合回归。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest


def _make_clean_base_frame(store) -> np.ndarray:
    frame = np.full((1674, 894, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1 = cx - tw // 2
        y1 = cy - th // 2
        frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
    return frame


def _make_sea_floater_frame(cx: int, cy: int) -> np.ndarray:
    hsv = np.zeros((1674, 894, 3), dtype=np.uint8)
    hsv[:, :, 0] = 106
    hsv[:, :, 1] = 150
    hsv[:, :, 2] = 198
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    cv2.ellipse(frame, (cx, cy + 16), (28, 10), 0, 0, 360, (245, 245, 245), 3)
    cv2.circle(frame, (cx, cy), 18, (35, 130, 240), -1)
    cv2.circle(frame, (cx, cy), 18, (18, 18, 22), 3)
    return frame


def test_offline_harness_fakes_satisfy_all_six_platform_port_protocols() -> None:
    """离线测试基座全部替身必须在运行时完整满足六大平台端口 Protocol 与 OcrBackend 协议。"""
    from backend.vision.ports import (
        HumanActivityMonitor,
        InputDriver,
        Notifier,
        OcrBackend,
        OverlayBar,
        PlatformPorts,
        RuntimeClock,
        VisionPipeline,
        WindowSession,
    )
    from backend.vision.testing import build_offline_platform_ports

    bundle = build_offline_platform_ports(frames=[])
    ports = bundle.ports

    assert isinstance(ports, PlatformPorts)
    assert isinstance(ports.window, WindowSession)
    assert hasattr(WindowSession, "last_raise_diagnostics")
    assert hasattr(WindowSession, "set_interrupt_check")
    cb = lambda: None  # noqa: E731
    ports.window.set_interrupt_check(cb)
    assert bundle.window.interrupt_check is cb
    ports.window.set_interrupt_check(None)
    assert bundle.window.interrupt_check is None
    assert isinstance(ports.input_driver, InputDriver)
    assert isinstance(bundle.raw_input, InputDriver)
    assert isinstance(ports.activity_monitor, HumanActivityMonitor)
    assert isinstance(ports.overlay_bar, OverlayBar)
    assert isinstance(ports.vision, VisionPipeline)
    assert isinstance(bundle.ocr, OcrBackend)
    assert isinstance(ports.clock, RuntimeClock)
    assert isinstance(ports.notifier, Notifier)


def test_offline_frame_sequence_replay_stream_ocr_and_zero_forbidden_clicks() -> None:
    """端到端离线回放：干净 HUD 门禁 -> 6 FPS 外海漂浮物检测点击 -> OCR 缺货熔断 -> 全程零黑名单命中。"""
    from backend.vision.ports import NotificationPayload, OcrLine, OverlayState
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    store = VisionTemplateStore()
    f_hud = _make_clean_base_frame(store)
    f_sea_1 = _make_sea_floater_frame(480, 1000)
    f_sea_2 = _make_sea_floater_frame(490, 1000)  # 漂移 10px，冷却内应被去重
    f_shortage = np.full((1674, 894, 3), (40, 40, 40), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[
            ("frame_hud", f_hud),
            ("frame_sea_1", f_sea_1),
            ("frame_sea_2", f_sea_2),
            ("frame_shortage", f_shortage),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "frame_shortage",
        "shortage_modal_title",
        [OcrLine(text="所需产品不足", confidence=0.99, bbox=(0, 0, 180, 40))],
    )

    ports = bundle.ports
    geom = ports.window.locate_window()
    assert geom is not None
    assert ports.window.raise_window(geom) is True

    # 1. 单帧捕获 -> 干净 HUD 门禁通过
    cap0 = ports.window.capture_frame()
    assert cap0.frame_id == "frame_hud"
    hud = ports.vision.check_clean_hud(cap0.frame_bgr)
    assert hud.is_clean_hud is True

    # 2. 6 FPS 帧流捕获外海漂浮物 -> 首帧点击并记冷却，次帧 (1/6s 后漂移 10px) 被去重
    ports.window.start_stream(fps=6.0)
    assert ports.window.is_streaming() is True
    t_before = ports.clock.monotonic()
    s1 = ports.window.next_stream_frame()
    assert s1 is not None and s1.frame_id == "frame_sea_1"
    assert ports.clock.monotonic() == pytest.approx(t_before + 1.0 / 6.0)

    dets1 = ports.vision.detect_floaters(s1.frame_bgr, anchor="open_sea")
    assert len(dets1) == 1
    ports.input_driver.click(dets1[0].cx, dets1[0].cy, label="click_floater")
    ports.vision.record_floater_clicked(dets1[0].cx, dets1[0].cy, vx=60.0, vy=0.0)

    s2 = ports.window.next_stream_frame()
    assert s2 is not None and s2.frame_id == "frame_sea_2"
    dets2 = ports.vision.detect_floaters(s2.frame_bgr, anchor="open_sea")
    assert dets2 == []
    ports.window.stop_stream()
    assert ports.window.is_streaming() is False

    # 3. 缺货弹窗 OCR 熔断检测 + 悬浮条/通知联动
    cap3 = ports.window.capture_frame()
    assert cap3.frame_id == "frame_shortage"
    triggered, text = ports.vision.detect_shortage_modal(cap3.frame_bgr, frame_id=cap3.frame_id)
    assert triggered is True and "所需产品不足" in text

    toggled_states: list[bool] = []
    ports.overlay_bar.set_pause_toggle_callback(toggled_states.append)
    ports.overlay_bar.update(OverlayState(status="running", label="巡检中", account_name="主号"))
    bundle.overlay.simulate_user_toggle_pause(True)
    assert toggled_states == [True]

    ports.notifier.notify(NotificationPayload(title="安全熔断", message="检测到缺货弹窗"))
    assert len(bundle.notifier.notifications) == 1

    # 4. 全程断言 RecordingInputDriver 零命中 9 类硬黑名单
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    assert len(bundle.raw_input.clicks) == 1


def test_virtual_clock_sliced_wait_and_activity_monitor_interrupt_without_real_sleep() -> None:
    """VirtualClock 可切片等待在收到 FakeHumanActivityMonitor 中断信号时立即中止，零真实等待。"""
    from backend.vision.ports import OperationInterruptedError
    from backend.vision.testing import FakeHumanActivityMonitor, VirtualClock

    clock = VirtualClock(start_monotonic_s=10.0)
    monitor = FakeHumanActivityMonitor(clock=clock)

    # 在第 3 个切片（0.15s）触发人类键鼠输入中断
    slice_counter = 0

    def on_slice(_clk: VirtualClock) -> None:
        nonlocal slice_counter
        slice_counter += 1
        if slice_counter == 3:
            monitor.trigger_human_input("mouse_moved")

    clock.set_slice_hook(on_slice)

    with pytest.raises(OperationInterruptedError) as exc_info:
        clock.sleep_interruptible(
            5.0,
            interrupt_check=lambda: (ev.kind if (ev := monitor.poll_interrupt()) else None),
            slice_s=0.05,
        )

    assert exc_info.value.signal_kind == "human_input"
    # 立即在 0.15s 左右中断，绝不跑完 5.0s
    assert clock.monotonic() == pytest.approx(10.15)
    assert monitor.seconds_since_last_human_input() == pytest.approx(0.0)

    # 推进虚拟时钟 60 秒后，空闲计时精确反映 60.0 秒
    clock.set_slice_hook(None)
    clock.advance(60.0)
    assert monitor.seconds_since_last_human_input() == pytest.approx(60.0)
