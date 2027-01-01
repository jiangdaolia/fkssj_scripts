"""黑屏立即自动重载、别处登录无限 10 分钟冷却重连与居中开屏活动横幅弹窗关闭单测。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
from backend.engine.safety_runtime import (
    NETWORK_STATUS_ROI,
    SafetyRuntime,
    SafetyRuntimeConfig,
)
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


@pytest.mark.asyncio
async def test_manual_pause_then_kickoff_then_resume_reconnects_immediately_without_waiting_10_minutes() -> None:
    """主动暂停 -> 期间顶号 -> 手动继续：首轮顶号跳过 10 分钟冷却立即点「重启游戏」；若再次被顶号则恢复正常冷却。"""
    store = VisionTemplateStore()
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 45, 55), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    # 场景 1：主动暂停 -> 顶号 -> 手动继续 -> 立即重连进入游戏
    bundle = build_offline_platform_ports(
        frames=[("kick_after_pause", f_kick), ("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "kick_after_pause",
        "network_status",
        [OcrLine("重要消息", 0.99), OcrLine("您的账号在其他设备登录", 0.99), OcrLine("重启游戏", 0.99)],
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-manual-resume-kickoff",
        config=SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05),
    )

    runtime.request_pause(source="web")
    assert runtime.is_paused is True
    runtime.request_resume(source="web")
    assert runtime.is_paused is False

    t0 = bundle.clock.monotonic()
    outcome = await runtime.run_guarded_cycle(
        lambda _round: "ok",
        desired_config={"basic": {"reconnectInterval": 600_000}},
    )
    elapsed = bundle.clock.monotonic() - t0
    assert outcome.status == "completed"
    assert outcome.breaker is None
    assert runtime.kickoff_attempts == 0
    assert elapsed < 5.0
    kick_clicks = [ev for ev in bundle.raw_input.clicks if ev.label == "connectivity:kickoff_reconnect"]
    assert len(kick_clicks) == 1

    # 场景 2：主动恢复首轮立即点击后，若手机端仍未退出再次弹出顶号，第 2 次必须恢复 10 分钟冷却，避免死循环互顶
    bundle2 = build_offline_platform_ports(
        frames=[("kick_1", f_kick), ("kick_2", f_kick), ("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    for fid in ("kick_1", "kick_2"):
        bundle2.ocr.register(
            fid,
            "network_status",
            [OcrLine("您的账号在其他设备登录", 0.99), OcrLine("重启游戏", 0.99)],
        )
    runtime2 = SafetyRuntime(
        ports=bundle2.ports,
        account_id=2,
        epoch="ep-manual-resume-double-kickoff",
        config=SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05),
    )
    runtime2.request_pause(source="overlay")
    runtime2.request_resume(source="overlay")

    t1 = bundle2.clock.monotonic()
    outcome2 = await runtime2.run_guarded_cycle(
        lambda _round: "ok",
        desired_config={"basic": {"reconnectInterval": 600_000}},
    )
    elapsed2 = bundle2.clock.monotonic() - t1
    assert outcome2.status == "completed"
    assert outcome2.breaker is None
    # 第 1 次立即重连（0s）+ 第 2 次正常冷却（600s）≈ 600s，而非 1200s 也不是 0s
    assert 595.0 <= elapsed2 <= 610.0
    kick_clicks2 = [ev for ev in bundle2.raw_input.clicks if ev.label == "connectivity:kickoff_reconnect"]
    assert len(kick_clicks2) == 2


@pytest.mark.asyncio
async def test_manual_resume_without_kickoff_clears_bypass_so_later_kickoff_still_waits() -> None:
    """手动恢复时若未遇到顶号并顺利过门禁，后续正常挂机被顶号仍必须等待 reconnectInterval。"""
    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 45, 55), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[("clean_1", f_clean), ("later_kick", f_kick), ("clean_2", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "later_kick",
        "network_status",
        [OcrLine("您的账号在其他设备登录", 0.99), OcrLine("重启游戏", 0.99)],
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-clear-bypass",
        config=SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05),
    )

    runtime.request_pause(source="web")
    runtime.request_resume(source="web")

    outcome1 = await runtime.run_guarded_cycle(
        lambda _round: "ok",
        desired_config={"basic": {"reconnectInterval": 600_000}},
    )
    assert outcome1.status == "completed" and outcome1.breaker is None

    # 后续巡检再遇顶号，必须走正常 600s 冷却
    t0 = bundle.clock.monotonic()
    outcome2 = await runtime.run_guarded_cycle(
        lambda _round: "ok",
        desired_config={"basic": {"reconnectInterval": 600_000}},
    )
    elapsed = bundle.clock.monotonic() - t0
    assert outcome2.status == "completed" and outcome2.breaker is None
    assert 595.0 <= elapsed <= 610.0


@pytest.mark.asyncio
async def test_kickoff_cooldown_resumes_remaining_time_after_human_yield_and_respects_shortened_interval() -> None:
    """顶号冷却期间被人工退让打断后，恢复时仅续等剩余时长且不重复递增重试计数；若配置调短冷却则按新值钳位。"""
    store = VisionTemplateStore()
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 45, 55), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("kick_1", f_kick), ("kick_2", f_kick), ("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    for fid in ("kick_1", "kick_2"):
        bundle.ocr.register(
            fid,
            "network_status",
            [OcrLine("您的账号在其他设备登录", 0.99), OcrLine("重启游戏", 0.99)],
        )

    # 关键：max_kickoff_retries=1；若中断恢复重复递增 kickoff_attempts 会错误触发熔断！
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-yield-resume-cooldown",
        config=SafetyRuntimeConfig(
            max_kickoff_retries=1,
            reconnect_jitter_ratio=0.0,
            post_reconnect_settle_s=0.05,
            foreground_idle_resume_s=15.0,
            poll_slice_s=10.0,
        ),
    )

    # 在第 1 次冷却睡满 ~200s 时触发一次人工键鼠活动中断
    orig_sleep = bundle.clock.sleep_interruptible
    triggered = {"done": False}
    t0 = bundle.clock.monotonic()

    def _sleep_with_mid_yield(
        duration_s: float,
        *,
        interrupt_check: Any = None,
        slice_s: float = 0.05,
    ) -> float:
        def _wrapped_check() -> str | None:
            if not triggered["done"] and (bundle.clock.monotonic() - t0) >= 200.0:
                triggered["done"] = True
                bundle.activity_monitor.trigger_human_input("user_moved_mouse")
            return interrupt_check() if interrupt_check is not None else None

        return orig_sleep(duration_s, interrupt_check=_wrapped_check, slice_s=slice_s)

    bundle.clock.sleep_interruptible = _sleep_with_mid_yield  # type: ignore[method-assign]

    # 走完整 run_guarded_cycle：冷却 200s -> 人工退让 15s -> 自动恢复 -> 仅续等剩余 ~385s -> 点击重启进游戏
    outcome = await runtime.run_guarded_cycle(
        lambda _round: "ok",
        desired_config={"basic": {"reconnectInterval": 600_000}},
    )
    total_elapsed = bundle.clock.monotonic() - t0
    assert triggered["done"] is True
    assert outcome.status == "completed"
    assert outcome.yield_count == 1
    assert outcome.breaker is None
    assert runtime.kickoff_attempts == 0
    # 总时长应约等于 600s（而不是 200s + 15s + 600s = 815s）
    assert 595.0 <= total_elapsed <= 630.0
    kick_clicks = [ev for ev in bundle.raw_input.clicks if ev.label == "connectivity:kickoff_reconnect"]
    assert len(kick_clicks) == 1

    # 额外验证：若中断期间把 reconnectInterval 调短（600s -> 60s），恢复后按新值钳位缩减
    bundle_short = build_offline_platform_ports(
        frames=[("k1", f_kick), ("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_short.ocr.register(
        "k1", "network_status", [OcrLine("您的账号在其他设备登录", 0.99)]
    )
    runtime_short = SafetyRuntime(
        ports=bundle_short.ports,
        account_id=2,
        epoch="ep-shorten-interval",
        config=SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05),
    )
    # 模拟此前已建立一个 600s 的冷却截止时间
    now_mono = bundle_short.clock.monotonic()
    runtime_short._kickoff_cooldown_deadline_s = now_mono + 550.0
    runtime_short._kickoff_cooldown_attempt = 1
    runtime_short.kickoff_attempts = 1

    t_short = bundle_short.clock.monotonic()
    ok_s, brk_s = await runtime_short.resolve_connectivity_and_hud(
        desired_config={"basic": {"reconnectInterval": 60_000}}
    )
    elapsed_s = bundle_short.clock.monotonic() - t_short
    assert ok_s is True and brk_s is None
    assert 55.0 <= elapsed_s <= 65.0


@pytest.mark.asyncio
async def test_kickoff_cooldown_surfaces_events_overlay_and_login_card_state(
    tmp_path: Path,
) -> None:
    """顶号冷却期间同步向事件流、桌面悬浮条与「登录与连接」卡片透出倒计时状态；结束后自动还原。"""
    import httpx

    from backend.app import create_app
    from backend.engine.core.context import CycleContext
    from backend.engine.modules.island.basic import IslandBasicModule
    from backend.engine.real_engine import RealExecutionEngine
    from backend.engine.scheduling_projector import project_scheduling_config

    store = VisionTemplateStore()
    f_kick = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 45, 55), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    wall_ms = 1_798_430_400_000  # 2026-12-28 12:00:00+08:00
    bundle = build_offline_platform_ports(
        frames=[("kick_ui", f_kick), ("clean_ui", f_clean)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=wall_ms,
    )
    bundle.ocr.register(
        "kick_ui",
        "network_status",
        [OcrLine("您的账号在其他设备登录", 0.99), OcrLine("重启游戏", 0.99)],
    )

    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    app = create_app(db_path=db_path, runtime_artifacts_dir=artifacts_dir, clock=lambda: wall_ms)
    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: wall_ms,
        runtime_artifacts_dir=artifacts_dir,
        platform_ports=bundle.ports,
        enable_background_loop=False,
    )

    observed_cards: list[dict[str, Any]] = []
    basic_module = IslandBasicModule()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "冷却展示号",
                        "channel": "微信小游戏",
                        "serverName": "110服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            acc_id = created["id"]
            assert (await client.post(f"/api/game-accounts/{acc_id}/start")).status_code == 200
            await app.state.lifecycle.drain()
            epoch = app.state.store.get_runtime_snapshot(acc_id)["epoch"]

            runtime: SafetyRuntime

            def _on_cooldown(info: dict[str, Any] | None) -> None:
                ctx = CycleContext.for_snapshot(
                    account_id=acc_id,
                    epoch=epoch,
                    desired_config={"basic": {"reconnectInterval": 600_000}},
                    projection=project_scheduling_config({"basic": {"reconnectInterval": 600_000}}),
                    sink=app.state.sink,
                    now_ms=bundle.clock.now_ms(),
                    run_status="running",
                    window_title="WeChat.app · 疯狂水世界",
                    ports=bundle.ports,
                    safety=runtime,
                )
                card = basic_module.build_card(ctx)
                observed_cards.append(
                    {
                        "info": info,
                        "statusChip": card.header_stats[0],
                        "latest": card.latest,
                        "wakeKv": next(
                            kv["value"] for kv in card.kv_list if kv["label"] == "预计下轮唤醒窗口"
                        ),
                    }
                )

            runtime = SafetyRuntime(
                ports=bundle.ports,
                account_id=acc_id,
                epoch=epoch,
                account_name="冷却展示号",
                sink=app.state.sink,
                config=SafetyRuntimeConfig(reconnect_jitter_ratio=0.0, post_reconnect_settle_s=0.05),
                on_kickoff_cooldown_change=_on_cooldown,
            )

            ok, brk = await runtime.resolve_connectivity_and_hud(
                desired_config={"basic": {"reconnectInterval": 600_000}}
            )
            assert ok is True and brk is None

            # 进入冷却与退出冷却各触发一次回调
            assert len(observed_cards) == 2
            entering, exiting = observed_cards[0], observed_cards[1]
            assert entering["info"] is not None
            assert entering["statusChip"]["value"] == "顶号冷却中"
            assert entering["statusChip"]["color"] == "amber"
            assert entering["latest"]["status"] == "waiting"
            assert "其他设备登录" in entering["latest"]["title"]
            assert "预计" in entering["wakeKv"] and "自动重启游戏" in entering["wakeKv"]

            assert exiting["info"] is None
            assert exiting["statusChip"]["value"] == "巡检运行中"
            assert exiting["wakeKv"] == "活跃执勤中"

            # 事件流记录了明确的顶号等待事件
            hist = app.state.store.query_evt_history(acc_id, limit=20)
            assert hist is not None
            evts = hist["events"]
            kickoff_evts = [
                e for e in evts if e["module"] == "登录与连接" and "其他设备登录" in e["title"]
            ]
            assert len(kickoff_evts) == 1
            assert kickoff_evts[0]["status"] == "waiting"
            assert "自动点击「重启游戏」重连" in kickoff_evts[0]["desc"]

            # 进一步验证真实引擎 HTTP /pause -> /resume 完整透传免冷却标志
            assert (await client.post(f"/api/game-accounts/{acc_id}/pause")).status_code == 200
            await app.state.lifecycle.drain()
            real_engine = app.state.engines["wechat_vision"]
            sess = real_engine._sessions[acc_id]
            assert sess.safety is not None
            assert sess.safety._skip_next_kickoff_cooldown is False

            assert (await client.post(f"/api/game-accounts/{acc_id}/resume")).status_code == 200
            await app.state.lifecycle.drain()
            assert sess.safety._skip_next_kickoff_cooldown is True


def test_network_status_roi_and_splash_loading_detection() -> None:
    """实机回归（19:23 & 12:26 现场）：NETWORK_STATUS_ROI 覆盖开屏读条下方文案且避开底栏，识别各类开屏加载变体。"""
    x1, y1, x2, y2 = NETWORK_STATUS_ROI
    # 含 88px 标题栏的 894×1674 坐标下，开屏状态行 y≈1228..1255、固定提示行 y≈1260..1292，底栏任务条 y>1320
    assert x1 <= 219 and x2 >= 675
    assert y1 <= 560 and 1295 <= y2 <= 1320

    store = VisionTemplateStore()
    f_splash = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 85, 110), dtype=np.uint8)
    samples = [
        ("s_sdk_lower", [OcrLine("初始化sdk", 0.30)]),
        ("s_sdk_upper_space", [OcrLine("初始化 SDK", 0.90)]),
        ("s_cfg_clean", [OcrLine("加载游戏配置", 0.50)]),
        ("s_cfg_garbled", [OcrLine("加载游戏配疍", 0.30)]),
        ("s_hint_clean", [OcrLine("着加载失败,请尝试删除小程序重新搜索进入", 1.00)]),
        ("s_hint_garbled", [OcrLine("這加數失败,请尝试删除小程序重新投索进", 0.30)]),
        ("s_trad", [OcrLine("資源加載中", 0.90)]),
    ]
    bundle = build_offline_platform_ports(
        frames=[(fid, f_splash) for fid, _ in samples]
        + [("kick_and_load", f_splash), ("disc_and_load", f_splash)],
        template_store=store,
        jitter_scale=0.0,
    )
    for fid, lines in samples:
        bundle.ocr.register(fid, "network_status", lines)
    bundle.ocr.register(
        "kick_and_load",
        "network_status",
        [OcrLine("您的账号在其他设备登录", 0.99), OcrLine("初始化sdk", 0.50)],
    )
    bundle.ocr.register(
        "disc_and_load",
        "network_status",
        [OcrLine("网络异常，连接已断开", 0.99), OcrLine("删除小程序", 0.50)],
    )

    runtime = SafetyRuntime(ports=bundle.ports, account_id=2, epoch="ep-splash-ocr")
    for _fid, _ in samples:
        frame = bundle.ports.window.capture_frame()
        res = runtime.detect_connectivity_issue(frame)
        assert res is not None and res[0] == "loading", f"expected loading for {_fid}, got {res}"

    # 优先级约束：顶号 > 断线 > 加载等待
    kick_res = runtime.detect_connectivity_issue(bundle.ports.window.capture_frame())
    assert kick_res is not None and kick_res[0] == "kickoff"
    disc_res = runtime.detect_connectivity_issue(bundle.ports.window.capture_frame())
    assert disc_res is not None and disc_res[0] == "disconnect"


@pytest.mark.asyncio
async def test_unknown_modal_reload_waits_through_sdk_and_config_splash_screens_without_breaker() -> None:
    """复现 19:23 现场：未知遮挡自动重载（1/1）后经由「初始化sdk」→「加载游戏配置」开屏读条平稳进入主界面，不误熔断。"""
    store = VisionTemplateStore()
    f_unknown = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 102), dtype=np.uint8)
    f_splash = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 85, 110), dtype=np.uint8)
    f_banner = _make_mid_activity_banner_frame()
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("u1", f_unknown),  # resolve 首帧 -> UNKNOWN_BLOCKING_MODAL
            ("u2", f_unknown),  # HudGate 防抖复检 -> 触发 1/1 重载
            ("reload_probe", f_splash),  # 重载后新窗口非黑屏且画面变化
            ("splash_sdk", f_splash),  # 回到 resolve 主循环：初始化sdk
            ("splash_cfg", f_splash),  # 下一轮轮询：加载游戏配置 + 固定提示
            ("opening_banner", f_banner),  # 加载完成弹出开屏横幅
            ("clean_hud", f_clean),  # 关闭横幅后干净 HUD
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "splash_sdk",
        "network_status",
        [OcrLine("初始化sdk", 0.30), OcrLine("着加载失败,请尝试删除小程序重新搜索进入", 1.00)],
    )
    bundle.ocr.register(
        "splash_cfg",
        "network_status",
        [OcrLine("加载游戏配置", 0.50), OcrLine("這加數失败,请尝试删除小程序重新投索进", 0.30)],
    )
    bundle.ocr.register("opening_banner", "mid_banner_checkbox", [OcrLine("• 今日内不再弹出", 0.95)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-reload-splash-ok",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )

    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is True
    assert breaker is None
    assert runtime.unknown_modal_reload_attempts == 0
    labels = [c.label for c in bundle.raw_input.clicks]
    assert labels.count("recovery:wechat_capsule_more") == 1
    assert labels.count("recovery:wechat_reload_miniprogram") == 1
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_try_recover_hud_gate_failure_waits_through_splash_loading() -> None:
    """entry_gate/exit_gate 复用 try_recover_hud_gate_failure 重载后遇到「初始化sdk」开屏同样静默等待并自愈。"""
    store = VisionTemplateStore()
    f_unknown = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 102), dtype=np.uint8)
    f_splash = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 85, 110), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("u1", f_unknown),
            ("u2", f_unknown),
            ("reload_probe", f_splash),
            ("splash_sdk", f_splash),
            ("clean_hud", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("splash_sdk", "network_status", [OcrLine("初始化sdk", 0.30)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-try-recover-splash",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )

    failed_gate = runtime.hud_gate.ensure_clean_hud(account_id=2, epoch="ep-try-recover-splash", stage="entry_gate")
    assert failed_gate.passed is False
    assert failed_gate.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL

    recovered = await runtime.try_recover_hud_gate_failure(failed_gate, stage="entry_gate")
    assert recovered.passed is True
    assert recovered.recovery_kind == "unknown_modal_reload"
    assert runtime.unknown_modal_reload_attempts == 0


@pytest.mark.asyncio
async def test_try_recover_hud_gate_failure_survives_blank_transition_then_sdk_loading_race() -> None:
    """复现 2027-01-01 00:40:43 实机事故：重载后首帧尚无「初始化sdk」文案，ensure_clean_hud 防抖复检帧才刷出开屏读条时绝不误熔断。"""
    store = VisionTemplateStore()
    f_unknown = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 102), dtype=np.uint8)
    f_transition = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 145, 175), dtype=np.uint8)
    f_splash = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 85, 110), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("u1", f_unknown),
            ("u2", f_unknown),
            ("reload_probe", f_transition),  # 重载后新窗口刚出现（非黑屏）
            ("post_reload_transition", f_transition),  # try_recover 首帧：尚无「初始化sdk」OCR 文案
            ("recheck_sdk", f_splash),  # ensure_clean_hud 防抖复检帧：此时已渲染出「初始化sdk」
            ("splash_wait", f_splash),  # 回环后继续等待加载
            ("clean_hud", f_clean),  # 加载完成恢复干净主界面
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "recheck_sdk",
        "network_status",
        [OcrLine("初始化sdk", 0.90), OcrLine("若加载失败，请尝试删除小程序重新搜索进入", 0.95)],
    )
    bundle.ocr.register("splash_wait", "network_status", [OcrLine("加载游戏配置", 0.90)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-try-recover-race",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )

    failed_gate = runtime.hud_gate.ensure_clean_hud(
        account_id=2, epoch="ep-try-recover-race", stage="exit_gate:island.floater:scan"
    )
    assert failed_gate.passed is False
    assert failed_gate.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL

    recovered = await runtime.try_recover_hud_gate_failure(
        failed_gate, stage="exit_gate:island.floater:scan"
    )
    assert recovered.passed is True
    assert runtime.unknown_modal_reload_attempts == 0


@pytest.mark.asyncio
async def test_resolve_connectivity_waits_when_hud_gate_recheck_lands_on_sdk_loading() -> None:
    """resolve_connectivity_and_hud 遇到防抖复检帧恰好落入「初始化sdk」加载屏时，直接等待加载而非消耗重载次数或熔断。"""
    store = VisionTemplateStore()
    f_transition = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 145, 175), dtype=np.uint8)
    f_splash = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 85, 110), dtype=np.uint8)
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("first_transition", f_transition),  # resolve 首帧尚无 loading 文案
            ("recheck_sdk", f_splash),  # HudGate 防抖复检帧渲染出「初始化sdk」
            ("clean_hud", f_clean),  # 等待一轮后加载完成进入干净主界面
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("recheck_sdk", "network_status", [OcrLine("初始化sdk", 0.92)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-resolve-race",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )

    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is True
    assert breaker is None
    assert runtime.unknown_modal_reload_attempts == 0
    assert bundle.raw_input.clicks == ()



