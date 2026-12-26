"""公共接缝测试（Ticket #35 Slice 6）：锁屏/最小化挂起、窗口消失 30 秒熔断、断线指数退避、手机顶号 basic.reconnectInterval 冷却重连与零 PyObjC 校验。"""

from __future__ import annotations

import builtins
import importlib
import random
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest

from backend.app import create_app
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

MACOS_PRIVATE_MODULES = (
    "objc",
    "Quartz",
    "Vision",
    "ScreenCaptureKit",
    "AppKit",
    "ApplicationServices",
    "Cocoa",
    "CoreMedia",
)


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anchor.image_bgr
    return frame


def _make_modal_frame(color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    frame[100:210, 30:270] = (20, 230, 245)  # 模拟顶栏隐私头像/昵称
    return frame


@pytest.mark.asyncio
async def test_screen_lock_and_window_minimized_suspend_without_tripping_breaker() -> None:
    """系统锁屏或窗口最小化超过 120 秒期间仅挂起等待、不报错不熔断，解锁恢复后正常通过干净 HUD 门禁。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=10,
        epoch="ep-10-lock",
        account_name="锁屏测试号",
    )

    # 模拟锁屏（即使持续 90 秒 > 30 秒窗口消失阈值，也绝不熔断）
    bundle.activity_monitor.set_screen_locked(True)
    bundle.window.window_present = False
    t0 = bundle.clock.monotonic()

    def unlock_after_90s(clk) -> None:
        if (clk.monotonic() - t0) >= 90.0:
            bundle.activity_monitor.set_screen_locked(False)
            bundle.window.window_present = True
            bundle.activity_monitor.set_window_present(True)
            clk.set_slice_hook(None)

    bundle.clock.set_slice_hook(unlock_after_90s)
    outcome = await runtime.run_guarded_cycle(lambda _idx: "ok_after_unlock")

    assert outcome.status == "completed"
    assert outcome.result == "ok_after_unlock"
    assert outcome.breaker is None
    assert bundle.clock.monotonic() - t0 >= 90.0
    assert bundle.notifier.notifications == []

    # 模拟窗口最小化（w_pt=0, h_pt=0）持续 45 秒后恢复 -> 同样仅挂起不熔断
    orig_w, orig_h = bundle.window._geometry.w_pt, bundle.window._geometry.h_pt
    bundle.window._geometry.w_pt = 0.0
    bundle.window._geometry.h_pt = 0.0
    t1 = bundle.clock.monotonic()

    def restore_after_45s(clk) -> None:
        if (clk.monotonic() - t1) >= 45.0:
            bundle.window._geometry.w_pt = orig_w
            bundle.window._geometry.h_pt = orig_h
            clk.set_slice_hook(None)

    bundle.clock.set_slice_hook(restore_after_45s)
    outcome_min = await runtime.run_guarded_cycle(lambda _idx: "ok_after_unminimize")
    assert outcome_min.status == "completed"
    assert outcome_min.result == "ok_after_unminimize"
    assert bundle.clock.monotonic() - t1 >= 45.0
    assert bundle.notifier.notifications == []


@pytest.mark.asyncio
async def test_window_disappeared_recovers_within_30s_but_trips_breaker_after_30s(
    tmp_path: Path,
) -> None:
    """窗口短时消失（< 30s）后重现应正常恢复；彻底消失超过 30s 必须原子触发安全熔断与本地通知。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)

    # 1. 消失 12 秒后重现 -> 不熔断
    bundle_ok = build_offline_platform_ports(
        frames=[("clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime_ok = SafetyRuntime(
        ports=bundle_ok.ports,
        account_id=11,
        epoch="ep-11-win",
        account_name="窗口短暂消失号",
    )
    bundle_ok.activity_monitor.set_window_present(False)
    bundle_ok.window.window_present = False
    t0 = bundle_ok.clock.monotonic()

    def reappear_at_12s(clk) -> None:
        if (clk.monotonic() - t0) >= 12.0:
            bundle_ok.window.window_present = True
            bundle_ok.activity_monitor.set_window_present(True)
            clk.set_slice_hook(None)

    bundle_ok.clock.set_slice_hook(reappear_at_12s)
    out_ok = await runtime_ok.run_guarded_cycle(lambda _idx: "window_back")
    assert out_ok.status == "completed"
    assert out_ok.result == "window_back"
    assert bundle_ok.notifier.notifications == []

    # 2. 窗口彻底消失超 30 秒 -> 触发 WINDOW_LOST_TIMEOUT 安全熔断 + 本地通知
    db_path = tmp_path / "data" / "console.db"
    wall_ms = _ts_ms(2026, 12, 13, 17, 0, 0)
    from backend.engine.real_engine import RealExecutionEngine

    app = create_app(db_path=db_path, clock=lambda: wall_ms)
    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: wall_ms,
        platform_ports=build_offline_platform_ports(frames=[], start_wall_ms=wall_ms).ports,
        enable_background_loop=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "窗口关闭熔断号",
                        "channel": "微信小游戏",
                        "serverName": "401服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            acc_id = created["id"]
            assert (await client.post(f"/api/game-accounts/{acc_id}/start")).status_code == 200
            await app.state.lifecycle.drain()
            epoch = app.state.store.get_runtime_snapshot(acc_id)["epoch"]

            bundle_lost = build_offline_platform_ports(
                frames=[("clean", f_clean)],
                template_store=store,
                jitter_scale=0.0,
                start_wall_ms=wall_ms + 1_000,
            )
            bundle_lost.activity_monitor.set_window_present(False)
            bundle_lost.window.window_present = False

            runtime_lost = SafetyRuntime(
                ports=bundle_lost.ports,
                account_id=acc_id,
                epoch=epoch,
                account_name="窗口关闭熔断号",
                sink=app.state.sink,
            )
            out_lost = await runtime_lost.run_guarded_cycle(lambda _idx: "never")
            assert out_lost.status == "circuit_breaker"
            assert out_lost.breaker is not None
            assert out_lost.breaker.fault_code == FaultCode.WINDOW_LOST_TIMEOUT
            assert bundle_lost.clock.monotonic() >= 30.0
            assert len(bundle_lost.notifier.notifications) == 1
            assert app.state.store.get_account(acc_id)["isStarted"] is False
            assert app.state.store.get_account(acc_id)["runStatus"] == "error"


@pytest.mark.asyncio
async def test_phone_kickoff_consumes_reconnect_interval_resets_counter_on_success_and_trips_on_exhaustion(
    tmp_path: Path,
) -> None:
    """手机顶号严格消费 basic.reconnectInterval（叠随机抖动）冷却重连，成功后重置重试计数，连续耗尽后原子熔断+截图+通知。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
    from backend.vision.artifacts import SanitizedSnapshotStore

    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    f_kick_1 = _make_modal_frame((55, 65, 95))
    f_kick_2 = _make_modal_frame((58, 68, 98))
    f_kick_3 = _make_modal_frame((60, 70, 100))
    f_kick_4 = _make_modal_frame((62, 72, 102))

    # 配置 basic.reconnectInterval = 180_000 ms (3 分钟)
    desired_cfg = {"basic": {"reconnectInterval": 180_000}}

    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    wall_ms = _ts_ms(2026, 12, 13, 18, 0, 0)
    from backend.engine.real_engine import RealExecutionEngine

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=lambda: wall_ms,
    )
    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: wall_ms,
        runtime_artifacts_dir=artifacts_dir,
        platform_ports=build_offline_platform_ports(frames=[], start_wall_ms=wall_ms).ports,
        enable_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            created = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "顶号重连号",
                        "channel": "微信小游戏",
                        "serverName": "402服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            acc_id = created["id"]
            assert (await client.post(f"/api/game-accounts/{acc_id}/start")).status_code == 200
            await app.state.lifecycle.drain()
            epoch = app.state.store.get_runtime_snapshot(acc_id)["epoch"]

            # 场景 A：顶号 1 次 -> 按 ~180s(±8%) 冷却重连成功 -> 计数重置为 0
            # 紧接着场景 B：再次连续顶号 3 次仍不恢复（max_kickoff_retries=2）-> 严格重新计满 2 次重试才熔断
            bundle = build_offline_platform_ports(
                frames=[
                    ("kick_1", f_kick_1),
                    ("clean_ok", f_clean),
                    ("kick_2", f_kick_2),
                    ("kick_3", f_kick_3),
                    ("kick_4", f_kick_4),
                ],
                template_store=store,
                jitter_scale=0.0,
                start_wall_ms=wall_ms + 2_000,
            )
            for fid in ("kick_1", "kick_2", "kick_3", "kick_4"):
                bundle.ocr.register(
                    fid,
                    "network_status",
                    [OcrLine("您的账号已在其他设备登录，请重新连接", 0.99)],
                )

            snap_store = SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=bundle.clock)
            runtime = SafetyRuntime(
                ports=bundle.ports,
                account_id=acc_id,
                epoch=epoch,
                account_name="顶号重连号",
                sink=app.state.sink,
                snapshot_store=snap_store,
                config=SafetyRuntimeConfig(max_kickoff_retries=2, reconnect_jitter_ratio=0.08),
                rng=random.Random(123),
            )

            # 场景 A：第 1 次顶号冷却重连成功
            t_a0 = bundle.clock.monotonic()
            ok_a, brk_a = await runtime.resolve_connectivity_and_hud(desired_config=desired_cfg)
            waited_a = bundle.clock.monotonic() - t_a0
            assert ok_a is True and brk_a is None
            # 严格消费 180s ± 8% (165.6s .. 194.4s)，且带随机抖动（不死卡整数 180.0s）
            assert 165.0 <= waited_a <= 196.0
            assert abs(waited_a - 180.0) > 0.05
            # 重连成功后必须重置重试计数
            assert runtime.kickoff_attempts == 0
            assert runtime.disconnect_attempts == 0

            # 场景 B：再次连续顶号耗尽全部 2 次重试 -> 原子触发安全熔断、保存脱敏截图并发送本地通知
            t_b0 = bundle.clock.monotonic()
            ok_b, brk_b = await runtime.resolve_connectivity_and_hud(desired_config=desired_cfg)
            waited_b = bundle.clock.monotonic() - t_b0
            assert ok_b is False
            assert brk_b is not None
            assert brk_b.fault_code == FaultCode.RECONNECT_EXHAUSTED
            assert brk_b.snapshot_path is not None
            # 因为场景 A 成功后清零了计数，场景 B 必须完整执行 2 次 ~180s 冷却（合计 ~360s）
            assert 330.0 <= waited_b <= 395.0

            # 验证落库原子熔断 + 本地通知 + 零黑名单点击 + 实机「重启游戏」按钮坐标精准落点
            from backend.engine.safety_runtime import RECONNECT_CONFIRM_SAFE_PT

            acc_after = app.state.store.get_account(acc_id)
            assert acc_after["isStarted"] is False
            assert acc_after["runStatus"] == "error"
            assert len(bundle.notifier.notifications) == 1
            bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
            assert RECONNECT_CONFIRM_SAFE_PT == (447.0, 1136.0)
            reconnect_clicks = [
                ev
                for ev in bundle.raw_input.clicks
                if ev.label == "connectivity:kickoff_reconnect"
            ]
            assert len(reconnect_clicks) == 3
            for ev in reconnect_clicks:
                assert 322.0 <= ev.x <= 571.0
                assert 1090.0 <= ev.y <= 1182.0


@pytest.mark.asyncio
async def test_loading_wait_and_disconnect_exponential_backoff_with_reset_on_recovery() -> None:
    """加载态静默等待不盲点；断线按指数退避（叠加抖动）重连，恢复后重置计数。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store = VisionTemplateStore()
    f_load = _make_modal_frame((45, 50, 60))
    f_disc_1 = _make_modal_frame((70, 50, 50))
    f_disc_2 = _make_modal_frame((75, 55, 55))
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("load_1", f_load),
            ("disc_1", f_disc_1),
            ("disc_2", f_disc_2),
            ("clean_ok", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("load_1", "network_status", [OcrLine("资源加载中，请稍候...", 0.98)])
    bundle.ocr.register("disc_1", "network_status", [OcrLine("网络异常，连接已断开", 0.99)])
    bundle.ocr.register("disc_2", "network_status", [OcrLine("网络异常，连接已断开", 0.99)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=12,
        epoch="ep-12-disc",
        account_name="断线退避号",
        config=SafetyRuntimeConfig(
            loading_poll_s=2.0,
            disconnect_base_backoff_s=5.0,
            max_disconnect_retries=4,
            reconnect_jitter_ratio=0.08,
        ),
        rng=random.Random(77),
    )

    t0 = bundle.clock.monotonic()
    ok, brk = await runtime.resolve_connectivity_and_hud()
    elapsed = bundle.clock.monotonic() - t0

    assert ok is True and brk is None
    # 等待时长 = ~2s(加载) + ~5s(第1次退避) + ~10s(第2次指数退避) ≈ 17s（含结算与抖动）
    assert 15.0 <= elapsed <= 22.0
    # 加载帧零点击，仅两次断线帧各点击一次重连确认按钮
    assert len(bundle.raw_input.clicks) == 2
    assert runtime.disconnect_attempts == 0
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_ticket35_modules_import_cleanly_without_pyobjc_or_macos_frameworks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ticket #35 全部新增核心模块在纯 Linux / 零 PyObjC 环境中必须零依赖导入。"""
    real_import = builtins.__import__

    def guarded_import(name: str, *args, **kwargs):
        root = name.split(".", 1)[0]
        if root in MACOS_PRIVATE_MODULES:
            raise ImportError(f"Blocked macOS framework import in pure core test: {name}")
        return real_import(name, *args, **kwargs)

    targets = (
        "backend.vision.artifacts",
        "backend.vision.hud_gate",
        "backend.engine.safety_runtime",
    )
    for mod_name in targets:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    for mod_name in targets:
        mod = importlib.import_module(mod_name)
        assert mod is not None
