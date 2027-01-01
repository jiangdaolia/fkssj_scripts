"""TakeoverYieldGuard 独立协作者单元测试（Spec #330 / #349）。

测试接缝：`TakeoverYieldGuard` 公开接口
- 捕获：启动缓冲等待与前台撤手顺延、后台唤醒静默校验与窗口前置升级链、窗口几何越界拦截、
  手动暂停免疫键鼠活动、人工退让前后/后台空闲自动恢复、锁屏/最小化免计窗口消失超时与熔断委托。
- 不测：SafetyRuntime 门面与连通性/HUD 门禁状态机。
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.safety.models import CircuitBreakerReport, SafetyRuntimeConfig
from backend.engine.safety.takeover_yield import TakeoverYieldGuard
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _dummy_frame() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), (60, 80, 100), dtype=np.uint8)


@pytest.mark.asyncio
async def test_takeover_guard_waits_startup_grace_and_short_circuits_when_hands_off() -> None:
    """启动缓冲到期且游戏已在前台无遮挡但近 3s 有键鼠活动时，原地顺延等待撤手满阈值后零 raise_window 短路接管。"""
    wall_ms = _ts_ms(2026, 12, 21, 9, 0, 0)
    bundle = build_offline_platform_ports(
        frames=[("f1", _dummy_frame())],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input()
    bundle.clock.advance(1.0)  # 仅静默 1s < 3s

    grace_states: list[bool] = []
    guard = TakeoverYieldGuard(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-grace",
        account_name="顺延号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=5.0,
            poll_slice_s=0.1,
        ),
        on_startup_grace_change=lambda waiting: grace_states.append(waiting),
    )
    guard.request_user_takeover()

    t0 = bundle.clock.monotonic()
    signal = await guard.prepare_takeover()
    elapsed = bundle.clock.monotonic() - t0

    assert signal is None
    assert guard.last_window_raised is True
    assert guard.startup_grace_waiting is False
    assert bundle.window.raise_count == 0
    assert grace_states == [True, False]
    assert 1.9 <= elapsed <= 2.3


@pytest.mark.asyncio
async def test_takeover_guard_enforces_background_idle_and_geometry_validation() -> None:
    """后台唤醒空闲不足返回 wake_background_not_idle；窗口几何异常返回 window_geometry_invalid 且留存诊断。"""
    wall_ms = _ts_ms(2026, 12, 21, 9, 10, 0)
    bundle = build_offline_platform_ports(
        frames=[("f1", _dummy_frame())],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input()
    bundle.clock.advance(10.0)  # 10s < 60s

    guard = TakeoverYieldGuard(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-bg",
        config=SafetyRuntimeConfig(background_idle_resume_s=60.0),
    )

    assert await guard.prepare_takeover() == "wake_background_not_idle"
    assert bundle.window.raise_count == 0

    # 窗口缩得过小：触发几何校验失败
    bundle.window.geometry = replace(
        bundle.window.geometry,
        w_pt=120.0,
        h_pt=120.0,
        w_px=240,
        h_px=240,
    )
    assert await guard.prepare_takeover() == "window_geometry_invalid"
    assert guard.last_geometry_failure is not None
    assert guard.last_geometry_failure.valid is False


@pytest.mark.asyncio
async def test_takeover_guard_pause_immune_to_human_input_and_yield_resumes_after_idle() -> None:
    """手动暂停免疫键鼠活动并回调暂停/恢复钩子；人工退让在后台静默满阈值后自动恢复。"""
    wall_ms = _ts_ms(2026, 12, 21, 10, 0, 0)
    bundle = build_offline_platform_ports(
        frames=[("f1", _dummy_frame())],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    pause_events: list[str] = []
    resume_flags: list[bool] = []
    substates: list[str] = []

    guard = TakeoverYieldGuard(
        ports=bundle.ports,
        account_id=3,
        epoch="ep-pause-yield",
        config=SafetyRuntimeConfig(
            background_idle_resume_s=5.0,
            foreground_idle_resume_s=2.0,
            wait_poll_step_s=0.2,
            poll_slice_s=0.05,
        ),
        on_substate_change=lambda st: substates.append(st),
        on_pause_requested=lambda: pause_events.append("paused"),
        on_resume_requested=lambda skip_kickoff: resume_flags.append(skip_kickoff),
    )

    guard.request_pause(source="overlay")
    assert guard.is_paused is True
    assert guard.run_status == "paused"
    assert pause_events == ["paused"]

    pause_task = asyncio.create_task(guard.wait_while_paused())
    await asyncio.sleep(0)
    bundle.activity_monitor.trigger_human_input()
    await asyncio.sleep(0)
    assert pause_task.done() is False
    assert guard.run_status == "paused"

    guard.request_resume(source="overlay", skip_next_kickoff_cooldown=True)
    assert await pause_task is True
    assert resume_flags == [True]
    assert guard.requires_clean_hud_restart is True
    assert guard.user_takeover_pending is True

    # 取消用户接管标记后进入人工退让：后台静默满 5s 自动恢复
    guard.cancel_user_takeover()
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input()
    t0 = bundle.clock.monotonic()
    outcome = await guard.wait_while_yielding(source="human_input", stage="round_execution")
    elapsed = bundle.clock.monotonic() - t0
    assert outcome == "resumed"
    assert elapsed >= 5.0
    assert "yielding" in substates


@pytest.mark.asyncio
async def test_takeover_guard_window_recovery_pauses_timer_during_lock_and_trips_breaker_on_timeout() -> None:
    """锁屏期间不计入窗口消失超时；持续彻底消失超过阈值后经由注入的熔断回调触发安全熔断。"""
    wall_ms = _ts_ms(2026, 12, 21, 11, 0, 0)
    bundle = build_offline_platform_ports(
        frames=[("f1", _dummy_frame())],
        start_wall_ms=wall_ms,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_window_present(False)
    bundle.window.window_present = False
    bundle.activity_monitor.set_screen_locked(True)

    # 锁屏 10s 后解锁（但窗口仍彻底消失，再过 3s 触发超时熔断）
    t_start = bundle.clock.monotonic()

    def _unlock_after_10s(clk: Any) -> None:
        if clk.monotonic() - t_start >= 10.0:
            bundle.activity_monitor.set_screen_locked(False)
            clk.set_slice_hook(None)

    bundle.clock.set_slice_hook(_unlock_after_10s)

    breaker_calls: list[dict[str, Any]] = []

    async def _fake_breaker(**kwargs: Any) -> CircuitBreakerReport:
        breaker_calls.append(dict(kwargs))
        return CircuitBreakerReport(
            fault_code=kwargs["fault_code"],
            reason=kwargs["reason"],
            stage=kwargs["stage"],
            snapshot_path=None,
            tripped_at_ms=bundle.clock.now_ms(),
        )

    guard = TakeoverYieldGuard(
        ports=bundle.ports,
        account_id=4,
        epoch="ep-win-lost",
        config=SafetyRuntimeConfig(
            window_lost_timeout_s=3.0,
            wait_poll_step_s=0.25,
            poll_slice_s=0.05,
        ),
        trigger_breaker=_fake_breaker,
    )

    status, report = await guard.wait_for_window_recovery()
    elapsed = bundle.clock.monotonic() - t_start

    assert status == "circuit_breaker"
    assert report is not None
    assert report.fault_code == FaultCode.WINDOW_LOST_TIMEOUT
    assert len(breaker_calls) == 1
    # 锁屏 10s 未计入 3s 消失超时，总经过时长应 >= 13s
    assert elapsed >= 12.9
