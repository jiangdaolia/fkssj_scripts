"""微信小游戏 6 小时预防性定期重载（避开每小时前半小时、城战独占期与 P0/手动直启波次）测试。"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from backend.engine.minigame_recovery import (
    DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES,
    DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
    evaluate_periodic_reload,
)
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import (
    NETWORK_STATUS_ROI,
    SafetyRuntime,
    SafetyRuntimeConfig,
)
from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine, WindowGeometry
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

_SHANGHAI_TZ = timezone(timedelta(hours=8))


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=_SHANGHAI_TZ).timestamp()
        * 1000
    )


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


def _make_splash_frame() -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 80, 120), dtype=np.uint8)
    frame[:REF_TITLE_H, :, :] = 246
    return frame


def _make_black_screen_frame() -> np.ndarray:
    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    frame[:REF_TITLE_H, :, :] = 246
    return frame


def _make_mid_activity_banner_frame() -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (55, 65, 80), dtype=np.uint8)
    frame[:REF_TITLE_H, :, :] = 246
    frame[628:699, 828:880, :] = 255
    return frame


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def activate_epoch(self, account_id: int, epoch: str) -> None:
        return None

    async def push_snapshot(self, account_id: int, snapshot: Any) -> bool:
        return True

    async def append_event(
        self,
        account_id: int,
        *,
        epoch: str,
        ts: int,
        module: str,
        status: str,
        title: str,
        desc: str = "",
        **kwargs: Any,
    ) -> bool:
        self.events.append(
            {
                "account_id": account_id,
                "epoch": epoch,
                "ts": ts,
                "module": module,
                "status": status,
                "title": title,
                "desc": desc,
                **kwargs,
            }
        )
        return True

    async def mark_circuit_breaker(self, account_id: int, *, epoch: str, reason: str) -> bool:
        return True

    async def next_daily_wave_no(self, account_id: int, *, started_at_ms: int) -> int:
        return 1

    async def upsert_wave_log(self, account_id: int, wave_log: Any) -> bool:
        return True


def test_evaluate_periodic_reload_respects_6h_interval_and_first_half_hour_avoidance() -> None:
    assert DEFAULT_PERIODIC_RELOAD_INTERVAL_S == pytest.approx(6.0 * 3600.0)
    assert DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES == 30

    start_ms = _ts_ms(2026, 12, 30, 8, 30, 0)

    # 1. 不足 6 小时 -> 不触发
    d_early = evaluate_periodic_reload(
        now_ms=_ts_ms(2026, 12, 30, 14, 29, 59),
        last_reload_at_ms=start_ms,
        interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
        avoid_first_minutes=30,
    )
    assert d_early.should_reload is False
    assert d_early.reason == "interval_not_elapsed"

    # 2. 满 6 小时但在整点前半小时（14:00:00 / 14:29:59）-> 避让推迟
    early_start_ms = _ts_ms(2026, 12, 30, 7, 45, 0)
    for minute, sec in ((0, 0), (15, 0), (29, 59)):
        d_avoid = evaluate_periodic_reload(
            now_ms=_ts_ms(2026, 12, 30, 14, minute, sec),
            last_reload_at_ms=early_start_ms,
            interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            avoid_first_minutes=30,
        )
        assert d_avoid.should_reload is False
        assert d_avoid.reason == "avoid_first_half_hour"
        assert d_avoid.shanghai_minute == minute

    # 3. 满 6 小时且落入后半小时（14:30:00 / 14:59:59）-> 触发
    for minute, sec in ((30, 0), (45, 12), (59, 59)):
        d_due = evaluate_periodic_reload(
            now_ms=_ts_ms(2026, 12, 30, 14, minute, sec),
            last_reload_at_ms=early_start_ms,
            interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            avoid_first_minutes=30,
        )
        assert d_due.should_reload is True
        assert d_due.reason == "due"
        assert d_due.shanghai_minute == minute

    # 4. 显式禁用或波次抑制 -> 不触发
    assert (
        evaluate_periodic_reload(
            now_ms=_ts_ms(2026, 12, 30, 15, 40, 0),
            last_reload_at_ms=early_start_ms,
            interval_s=0.0,
        ).reason
        == "disabled"
    )
    assert (
        evaluate_periodic_reload(
            now_ms=_ts_ms(2026, 12, 30, 15, 40, 0),
            last_reload_at_ms=early_start_ms,
            interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            allow_periodic_reload=False,
        ).reason
        == "suppressed_by_wave"
    )


@pytest.mark.asyncio
async def test_periodic_reload_triggers_after_6h_in_second_half_hour_and_recovers_clean_hud() -> None:
    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    f_splash = _make_splash_frame()
    f_banner = _make_mid_activity_banner_frame()
    sink = _RecordingSink()

    # 帧序：14:15 初次过门禁不重载(clean) -> 14:35 到点重载(clean_due -> splash_probe -> splash_loading -> banner -> clean_after)
    bundle = build_offline_platform_ports(
        frames=[
            ("clean_1415", f_clean),
            ("clean_1435", f_clean),
            ("splash_probe", f_splash),
            ("splash_loading", f_splash),
            ("banner_gate", f_banner),
            ("clean_after", f_clean),
        ],
        template_store=store,
        start_wall_ms=_ts_ms(2026, 12, 30, 8, 0, 0),
        jitter_scale=0.0,
    )
    bundle.ocr.register("splash_loading", NETWORK_STATUS_ROI, [OcrLine("加载游戏配置...", 0.96)])
    bundle.ocr.register("banner_gate", "mid_banner_checkbox", [OcrLine("• 今日内不再弹出", 0.95)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-periodic-1",
        sink=sink,
        config=SafetyRuntimeConfig(
            periodic_reload_interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            periodic_reload_avoid_first_minutes=30,
            black_screen_menu_settle_s=0.02,
            black_screen_reload_poll_s=0.02,
            black_screen_reload_wait_s=0.5,
            loading_poll_s=0.02,
            max_loading_wait_s=1.0,
            reconnect_jitter_ratio=0.0,
        ),
    )

    # 推进 6h15m -> 14:15（处于每小时前半小时，必须避让不触发重载）
    bundle.clock.advance(6 * 3600 + 15 * 60)
    ok1, brk1 = await runtime.resolve_connectivity_and_hud()
    assert ok1 is True and brk1 is None
    assert runtime.periodic_reload_count == 0
    assert [ev.label for ev in bundle.raw_input.clicks] == []

    # 再推进 20 分钟 -> 14:35（满 6 小时且在后半小时，触发定期重载 + 读条等待 + 开屏清场）
    bundle.clock.advance(20 * 60)
    ok2, brk2 = await runtime.resolve_connectivity_and_hud()
    assert ok2 is True and brk2 is None
    assert runtime.periodic_reload_count == 1
    assert runtime.last_miniprogram_reload_at_ms >= _ts_ms(2026, 12, 30, 14, 35, 0)

    labels = [ev.label for ev in bundle.raw_input.clicks]
    assert "recovery:wechat_capsule_more" in labels
    assert "recovery:wechat_reload_miniprogram" in labels
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    assert any(
        ev["module"] == "登录与连接" and "定期重载" in ev["title"]
        for ev in sink.events
    )


@pytest.mark.asyncio
async def test_black_screen_reload_and_external_window_change_reset_periodic_timer() -> None:
    store = VisionTemplateStore()
    f_black = _make_black_screen_frame()
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("b1", f_black),
            ("b2", f_black),
            ("probe_clean", f_clean),
            ("gate_clean", f_clean),
            ("later_clean", f_clean),
        ],
        template_store=store,
        start_wall_ms=_ts_ms(2026, 12, 30, 8, 0, 0),
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-periodic-reset",
        config=SafetyRuntimeConfig(
            periodic_reload_interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            periodic_reload_avoid_first_minutes=30,
            black_screen_debounce_s=0.01,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.5,
            reconnect_jitter_ratio=0.0,
        ),
    )

    # 13:30 发生一次黑屏被动重载 -> 自动刷新 last_miniprogram_reload_at_ms
    bundle.clock.advance(5 * 3600 + 30 * 60)
    ok1, _ = await runtime.resolve_connectivity_and_hud()
    assert ok1 is True
    assert runtime.periodic_reload_count == 0
    assert runtime.last_miniprogram_reload_at_ms >= _ts_ms(2026, 12, 30, 13, 30, 0)
    clicks_after_black = len(bundle.raw_input.clicks)

    # 14:40（距启动 6h40m，但距黑屏重载仅 1h10m）-> 不应触发定期重载
    bundle.clock.advance(70 * 60)
    ok2, _ = await runtime.resolve_connectivity_and_hud()
    assert ok2 is True
    assert runtime.periodic_reload_count == 0
    assert len(bundle.raw_input.clicks) == clicks_after_black

    # 再推进 5h -> 19:40（已满 6h10m），但模拟用户手工重开了小游戏导致 window_id 变更 -> 重置计时不触发重载
    bundle.clock.advance(5 * 3600)
    old_geom = bundle.window.geometry
    bundle.window.geometry = WindowGeometry(
        window_id=old_geom.window_id + 101,
        pid=old_geom.pid,
        owner=old_geom.owner,
        title=old_geom.title,
        x_pt=old_geom.x_pt,
        y_pt=old_geom.y_pt,
        w_pt=old_geom.w_pt,
        h_pt=old_geom.h_pt,
        w_px=old_geom.w_px,
        h_px=old_geom.h_px,
    )
    bundle.window.push_frame(("after_manual_reopen", f_clean))
    ok3, _ = await runtime.resolve_connectivity_and_hud()
    assert ok3 is True
    assert runtime.periodic_reload_count == 0
    assert len(bundle.raw_input.clicks) == clicks_after_black


@pytest.mark.asyncio
async def test_periodic_reload_timeout_falls_back_to_normal_hud_without_breaker() -> None:
    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)

    # 所有帧完全相同且 window_id 不变，模拟定期重载点击未生效 -> 等待超时后降级走正常门禁而不熔断
    bundle = build_offline_platform_ports(
        frames=[("same_clean", f_clean)],
        template_store=store,
        start_wall_ms=_ts_ms(2026, 12, 30, 8, 0, 0),
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-periodic-timeout",
        config=SafetyRuntimeConfig(
            periodic_reload_interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            periodic_reload_avoid_first_minutes=30,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.02,
            black_screen_reload_wait_s=0.05,
            reconnect_jitter_ratio=0.0,
        ),
    )

    bundle.clock.advance(6 * 3600 + 35 * 60)
    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is True
    assert breaker is None
    assert runtime.periodic_reload_count == 0
    labels = [ev.label for ev in bundle.raw_input.clicks]
    assert labels.count("recovery:wechat_reload_miniprogram") == 1


def test_default_periodic_reload_interval_enabled_for_live_window_and_disabled_for_offline_frames() -> None:
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("clean", _make_clean_hud_frame(store))],
        template_store=store,
        jitter_scale=0.0,
    )
    rt_offline = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-default-offline",
    )
    assert rt_offline._effective_periodic_reload_interval_s() == 0.0

    # 模拟真实窗口对象（无 `_frames` 属性）
    class _LiveWindowProxy:
        def __getattr__(self, name: str) -> Any:
            if name == "_frames":
                raise AttributeError(name)
            return getattr(bundle.window, name)

    live_ports = replace(bundle.ports, window=_LiveWindowProxy())
    rt_live = SafetyRuntime(
        ports=live_ports,
        account_id=1,
        epoch="ep-default-live",
    )
    assert rt_live._effective_periodic_reload_interval_s() == pytest.approx(
        DEFAULT_PERIODIC_RELOAD_INTERVAL_S
    )


def test_real_engine_periodic_reload_wave_eligibility_guard() -> None:
    """校验 RealExecutionEngine 仅在常规 full 波次且非联盟城战独占期放行定期重载。"""
    cfg_with_cw = {"world": {"cityWar": {"enabled": True, "online": True}}}
    cfg_without_cw = {"world": {"cityWar": {"enabled": False}}}

    t_2035 = _ts_ms(2026, 12, 30, 20, 35, 0)
    t_1435 = _ts_ms(2026, 12, 30, 14, 35, 0)

    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg_without_cw,
            now_ms=t_1435,
        )
        is True
    )
    # 联盟城战独占期（19:58–21:00）开启城战时禁止重载
    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg_with_cw,
            now_ms=t_2035,
        )
        is False
    )
    # 未开城战时 20:35 常规波次允许
    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg_without_cw,
            now_ms=t_2035,
        )
        is True
    )
    # P0 轻量抢占 / p0_schedule 唤醒 / 手动单任务直启波次一律禁止定期重载
    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="p0_lightweight",
            wake_kind="p0_schedule",
            desired_config=cfg_without_cw,
            now_ms=t_1435,
        )
        is False
    )
    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="p0_schedule",
            desired_config=cfg_without_cw,
            now_ms=t_1435,
        )
        is False
    )
    assert (
        RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="manual_single",
            wake_kind="manual_single",
            desired_config=cfg_without_cw,
            now_ms=t_1435,
        )
        is False
    )
    assert isinstance(RealSchedulerConfig(), RealSchedulerConfig)


@pytest.mark.asyncio
async def test_periodic_reload_evaluates_callable_guard_dynamically_at_check_time() -> None:
    """确认动态波次守卫回调在进入门禁时按最新时刻实时求值（防退让恢复后跨入城战窗误重载）。"""
    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("clean", f_clean)],
        template_store=store,
        start_wall_ms=_ts_ms(2026, 12, 30, 14, 0, 0),
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-periodic-callable",
        config=SafetyRuntimeConfig(
            periodic_reload_interval_s=DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
            periodic_reload_avoid_first_minutes=30,
            reconnect_jitter_ratio=0.0,
        ),
    )
    cfg_with_cw = {"world": {"cityWar": {"enabled": True, "online": True}}}
    bundle.clock.advance(6 * 3600 + 35 * 60)  # 20:35（满 6h 且在后半小时，但处于城战独占期）

    ok, brk = await runtime.resolve_connectivity_and_hud(
        allow_periodic_reload=lambda: RealExecutionEngine._should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg_with_cw,
            now_ms=bundle.clock.now_ms(),
        )
    )
    assert ok is True and brk is None
    assert runtime.periodic_reload_count == 0
    assert len(bundle.raw_input.clicks) == 0
