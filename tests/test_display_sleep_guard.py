"""全托管态防熄屏守护回归测试：只要处于托管中，无论是否正在执行波次均持续保活并支持自愈。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.core import ModuleRegistry
from backend.engine.display_sleep_guard import NoopDisplaySleepGuard
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


class _FlakyDisplaySleepGuard(NoopDisplaySleepGuard):
    """可模拟守护进程意外掉线的测试替身。"""

    def __init__(self) -> None:
        super().__init__()
        self.acquire_count = 0
        self.release_count = 0

    def acquire(self) -> bool:
        self.acquire_count += 1
        return super().acquire()

    def release(self) -> None:
        self.release_count += 1
        super().release()

    def simulate_crash(self) -> None:
        self._active = False


def _build_bundle(start_wall_ms: int) -> Any:
    blank_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    return build_offline_platform_ports(
        frames=[("blank", blank_frame)],
        start_wall_ms=start_wall_ms,
        repeat_last=True,
    )


def _setup_store(tmp_path: Path, clock_fn: Any) -> tuple[StateStore, EngineSink, int, dict[str, Any]]:
    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "sleep_guard.db", clock=clock_fn)
    acc = store.create_account(
        nickname="防熄屏回归号",
        channel="微信小游戏",
        server_name="1服",
        server_no=1,
        account_code="sleep_guard_1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "WeChat.app · 疯狂水世界"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    cfg = store.get_account_config(acc["id"])
    assert cfg is not None
    return store, EngineSink(store), int(acc["id"]), cfg["desiredConfig"]


@pytest.mark.asyncio
async def test_display_sleep_guard_stays_active_and_self_heals_across_all_non_running_hosted_states(
    tmp_path: Path,
) -> None:
    """只要托管中（启动缓冲、手动暂停、托管休息、轮间冷却），防熄屏守护始终生效且掉线自动自愈；停机才释放。"""
    # 2026-06-15 10:00:00 Asia/Shanghai
    base_ms = int(datetime(2026, 6, 15, 10, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = _build_bundle(base_ms)
    _store, sink, aid, desired = _setup_store(tmp_path, bundle.clock.now_ms)
    # 设为 10:00-11:00 托管时间窗，便于在同一用例内覆盖窗内与窗外 resting
    desired.setdefault("basic", {})["hostingTime"] = "10:00-11:00"

    guard = _FlakyDisplaySleepGuard()
    engine = RealExecutionEngine(
        sink,
        module_registry=ModuleRegistry(),
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=10.0,
            resume_delay_s=0.0,
            prevent_display_sleep=True,
        ),
        display_sleep_guard=guard,
    )

    assert guard.is_active is False

    # 1. 启动进入启动缓冲期（还没开始跑波次）-> 守护立即激活
    await engine.start(aid, desired, config_revision=1)
    assert guard.is_active is True
    assert guard.acquire_count == 1
    assert await engine.step_duty_cycle(aid) == "startup_wait"
    assert guard.is_active is True
    assert guard.acquire_count == 1  # 健康时不重复 acquire

    # 启动缓冲期守护意外掉线 -> 下一个 duty tick 自动自愈
    guard.simulate_crash()
    assert guard.is_active is False
    assert await engine.step_duty_cycle(aid) == "startup_wait"
    assert guard.is_active is True
    assert guard.acquire_count == 2

    # 2. 手动暂停（完全不跑任何波次）-> 守护保持激活且掉线后 pause/step/resume 均能自愈
    await engine.pause(aid)
    assert guard.is_active is True
    guard.simulate_crash()
    assert await engine.step_duty_cycle(aid) == "paused_wait"
    assert guard.is_active is True
    assert guard.acquire_count == 3

    guard.simulate_crash()
    await engine.resume(aid)
    assert guard.is_active is True
    assert guard.acquire_count == 4

    # 3. 跨出托管时间窗进入托管休息（resting，不跑波次）-> 守护保持激活并支持掉线自愈
    bundle.clock.advance(3600.0)  # 11:00:00，位于 10:00-11:00 托管窗之外
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert guard.is_active is True

    guard.simulate_crash()
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert guard.is_active is True
    assert guard.acquire_count == 5

    # 4. 停止托管 -> 立即释放，且之后 step_duty_cycle 绝不重拉
    await engine.stop(aid)
    assert guard.is_active is False
    assert guard.release_count >= 1
    prev_acquires = guard.acquire_count
    assert await engine.step_duty_cycle(aid) == "stopped"
    assert guard.is_active is False
    assert guard.acquire_count == prev_acquires


@pytest.mark.asyncio
async def test_display_sleep_guard_active_when_started_directly_in_resting_window_and_during_cooling(
    tmp_path: Path,
) -> None:
    """在托管时间窗外直接点击开始托管（初始即 resting）以及轮间冷却期间，均保持防熄屏守护激活并可自愈。"""
    # 2026-06-15 23:00:00 Asia/Shanghai，托管窗设为 08:00-22:00 -> 启动即处于 resting
    base_ms = int(datetime(2026, 6, 15, 23, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = _build_bundle(base_ms)
    _store, sink, aid, desired = _setup_store(tmp_path, bundle.clock.now_ms)
    desired.setdefault("basic", {})["hostingTime"] = "08:00-22:00"

    guard = _FlakyDisplaySleepGuard()
    engine = RealExecutionEngine(
        sink,
        module_registry=ModuleRegistry(),
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            prevent_display_sleep=True,
        ),
        display_sleep_guard=guard,
    )

    await engine.start(aid, desired, config_revision=1)
    assert guard.is_active is True
    assert await engine.step_duty_cycle(aid) == "resting_wait"
    assert guard.is_active is True

    # 模拟进入 cooling 态（如全部任务排空休眠中）且守护意外退出 -> 下一步冷却等待自动自愈
    session = engine._sessions[aid]
    session.run_status = "cooling"
    session.next_wake_at = bundle.clock.now_ms() + 600_000
    desired["basic"]["hostingTime"] = ""
    await engine.on_config_updated(aid, desired, config_revision=2)

    guard.simulate_crash()
    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert guard.is_active is True
    assert guard.acquire_count == 2

    # 悬浮条暂停/继续切换期间守护掉线也立即自愈
    guard.simulate_crash()
    engine._apply_overlay_pause_toggle_on_loop(aid, session.epoch, paused=True)
    assert guard.is_active is True
    assert guard.acquire_count == 3

    await engine.shutdown()
    assert guard.is_active is False
