"""黑屏立即自动重载、别处登录无限 10 分钟冷却重连与居中开屏活动横幅弹窗关闭单测。"""

from __future__ import annotations

import numpy as np
import pytest

from backend.engine.minigame_recovery import (
    WECHAT_CAPSULE_MORE_RIGHT_OFFSET_PT,
    WECHAT_CAPSULE_MORE_TOP_OFFSET_PT,
    WECHAT_RELOAD_ITEM_RIGHT_OFFSET_PT,
    WECHAT_RELOAD_ITEM_TOP_OFFSET_PT,
    compute_wechat_reload_ref_points,
    detect_black_screen,
)
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode, HudGate
from backend.vision.ports import OcrLine, WindowGeometry
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_black_screen_frame() -> np.ndarray:
    """构造顶部白色标题栏完好、下方游戏画布纯黑的渲染崩溃帧。"""
    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    frame[:REF_TITLE_H, :, :] = 246
    return frame


def _make_mid_activity_banner_frame() -> np.ndarray:
    """构造带右上角白色圆形 X 的居中开屏活动横幅弹窗帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (55, 65, 80), dtype=np.uint8)
    frame[:REF_TITLE_H, :, :] = 246
    # 在 MID_BANNER_CLOSE_X_ROI (810, 610, 888, 705) 内绘制与实机一致的白色圆形 X 按钮
    frame[628:699, 828:880, :] = 255
    return frame


def test_detect_black_screen_distinguishes_black_canvas_from_normal_hud() -> None:
    store = VisionTemplateStore()
    black = _make_black_screen_frame()
    clean = _make_clean_hud_frame(store)
    banner = _make_mid_activity_banner_frame()

    res_black = detect_black_screen(black)
    assert res_black.is_black_screen is True
    assert res_black.canvas_mean_luma <= 1.0
    assert res_black.canvas_dark_ratio >= 0.99
    assert res_black.title_mean_luma >= 240.0

    assert detect_black_screen(clean).is_black_screen is False
    assert detect_black_screen(banner).is_black_screen is False


def test_compute_wechat_reload_ref_points_roundtrips_to_exact_screen_offsets() -> None:
    geom = WindowGeometry(
        window_id=8766,
        pid=100,
        owner="微信",
        title="疯狂水世界",
        x_pt=1234.0,
        y_pt=30.0,
        w_pt=514.0,
        h_pt=956.0,
        w_px=1028,
        h_px=1912,
    )
    more_ref, reload_ref = compute_wechat_reload_ref_points(geom)
    more_screen = geom.ref_px_to_screen_pt(*more_ref)
    reload_screen = geom.ref_px_to_screen_pt(*reload_ref)

    assert more_screen == pytest.approx(
        (
            geom.x_pt + geom.w_pt - WECHAT_CAPSULE_MORE_RIGHT_OFFSET_PT,
            geom.y_pt + WECHAT_CAPSULE_MORE_TOP_OFFSET_PT,
        ),
        abs=0.2,
    )
    assert reload_screen == pytest.approx(
        (
            geom.x_pt + geom.w_pt - WECHAT_RELOAD_ITEM_RIGHT_OFFSET_PT,
            geom.y_pt + WECHAT_RELOAD_ITEM_TOP_OFFSET_PT,
        ),
        abs=0.2,
    )


def test_hud_gate_dismisses_mid_activity_banner_without_forbidden_clicks() -> None:
    store = VisionTemplateStore()
    f_banner = _make_mid_activity_banner_frame()
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_banner", f_banner), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("f_banner", "mid_banner_checkbox", [OcrLine("• 今日内不再弹出", 0.92)])

    gate = HudGate(bundle.ports)
    res = gate.ensure_clean_hud()

    assert res.passed is True
    assert res.steps_taken == 1
    assert res.actions[0].priority == "P2"
    assert res.actions[0].action == "dismiss_mid_activity_banner"
    cx, cy = res.actions[0].coords[0]
    assert cx >= 864.0
    assert 628.0 <= cy <= 699.0
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_black_screen_immediately_reloads_and_clears_opening_banner() -> None:
    store = VisionTemplateStore()
    f_black_1 = _make_black_screen_frame()
    f_black_2 = _make_black_screen_frame()
    f_banner = _make_mid_activity_banner_frame()
    f_clean = _make_clean_hud_frame(store)

    # 帧序：初检黑屏 -> 防抖复检仍黑屏 -> 重载轮询发现非黑(横幅弹窗) -> 主循环复抓横幅弹窗 -> 关闭后干净主界面
    bundle = build_offline_platform_ports(
        frames=[
            ("b1", f_black_1),
            ("b2", f_black_2),
            ("banner_probe", f_banner),
            ("banner_gate", f_banner),
            ("clean", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("banner_gate", "mid_banner_checkbox", [OcrLine("• 今日内不再弹出", 0.95)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-black-1",
        config=SafetyRuntimeConfig(
            black_screen_debounce_s=0.05,
            black_screen_menu_settle_s=0.05,
            black_screen_reload_poll_s=0.05,
            black_screen_reload_wait_s=1.0,
            max_black_screen_reloads=3,
            reconnect_jitter_ratio=0.0,
        ),
    )

    start_ms = bundle.clock.now_ms()
    ok, breaker = await runtime.resolve_connectivity_and_hud(desired_config={"basic": {"reconnectInterval": 600_000}})
    assert ok is True
    assert breaker is None
    assert runtime.black_screen_reload_attempts == 0

    labels = [ev.label for ev in bundle.raw_input.clicks]
    assert "recovery:wechat_capsule_more" in labels
    assert "recovery:wechat_reload_miniprogram" in labels
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    # 黑屏重载必须立刻执行，绝不等待 10 分钟重连冷却
    assert (bundle.clock.now_ms() - start_ms) < 10_000


@pytest.mark.asyncio
async def test_black_screen_transient_frame_does_not_reload() -> None:
    store = VisionTemplateStore()
    f_black = _make_black_screen_frame()
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("b1", f_black), ("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-black-transient",
        config=SafetyRuntimeConfig(black_screen_debounce_s=0.05),
    )

    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is True
    assert breaker is None
    assert len(bundle.raw_input.clicks) == 0


@pytest.mark.asyncio
async def test_black_screen_reload_exhausted_trips_circuit_breaker() -> None:
    store = VisionTemplateStore()
    f_black = _make_black_screen_frame()

    bundle = build_offline_platform_ports(
        frames=[("b_forever", f_black)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-black-exhausted",
        config=SafetyRuntimeConfig(
            black_screen_debounce_s=0.01,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.02,
            max_black_screen_reloads=2,
        ),
    )

    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is False
    assert breaker is not None
    assert breaker.fault_code == FaultCode.RECONNECT_EXHAUSTED
    assert runtime.black_screen_reload_attempts == 2


@pytest.mark.asyncio
async def test_kickoff_retries_indefinitely_every_10_minutes_by_default() -> None:
    store = VisionTemplateStore()
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 45, 55), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    frames = [(f"k{i}", f_kick) for i in range(5)] + [("clean", f_clean)]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
    )
    for i in range(5):
        bundle.ocr.register(f"k{i}", "network_status", [OcrLine("账号已在别处登录，请重新连接", 0.98)])

    cfg = SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05)
    assert cfg.default_reconnect_interval_ms == 600_000
    assert cfg.max_kickoff_retries is None

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-kick-infinite",
        config=cfg,
    )

    start_ms = bundle.clock.now_ms()
    ok, breaker = await runtime.resolve_connectivity_and_hud(desired_config={})
    assert ok is True
    assert breaker is None
    # 成功后计数器归零
    assert runtime.kickoff_attempts == 0

    kick_clicks = [ev for ev in bundle.raw_input.clicks if ev.label == "connectivity:kickoff_reconnect"]
    assert len(kick_clicks) == 5
    # 5 次 10 分钟等待合计约 3000 秒
    assert (bundle.clock.now_ms() - start_ms) >= 5 * 600_000
