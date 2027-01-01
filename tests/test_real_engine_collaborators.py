"""RealExecutionEngine 三个正交协作者独立单元测试（Spec #330 / #348）。

测试接缝（仅通过三个协作者的公开接口验证行为，不触碰 RealExecutionEngine 内部细节）：
1. `PlatformOverlayBridge`：
   - 捕获：平台端口延迟装配、时钟优先级、启动缓冲延迟解析、窗口互斥锁幂等获取/释放、
     防熄屏守护虚拟时钟豁免与自愈、悬浮条签名去重/隐藏重置、以及跨线程悬浮条暂停/恢复回调投递。
   - 不测：底层 PyObjC 实现或 RealExecutionEngine 完整会话启动。
2. `SnapshotWaveStreamer`：
   - 捕获：调度快照状态映射（idle/quiescent/draining 与 p0_schedule 推断）、
     双边界推流（进入 running 轻量推流不动业务卡片 / 退出增量刷新受影响卡片）、
     聚合事件允许卡面归一化、以及波次追踪器封账后的并发写保护。
   - 不测：具体业务模块视觉执行或数据库 SQL 细节。
3. `DutyCycleDriver`：
   - 捕获：定期重载放行策略、托管休息窗首抖动与 P0 到期豁免、
     零硬编码模块注册表唤醒 `min(...)` 汇聚（含暂停/降级/白名单门禁与独立循环组回退）、
     轮间冷却 0-ready 静默护栏（零截屏/零拉窗）与急停熔断路由，以及 AST 无硬编码/无环守护。
   - 不测：单个具体玩法模块内部视觉识别细节。
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    CycleLoopPolicy,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    TaskScheduler,
    TaskState,
    TaskStepRecord,
)
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    WakeupCandidate,
    WakeupQueryView,
)
from backend.engine.protocol import EngineSink
from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import (
    DEFAULT_STARTUP_DELAY_S,
    RealAccountSession,
    RealSchedulerConfig,
)
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.wave_log_tracker import WaveLogTracker
from backend.store.database import StateStore
from backend.vision.testing import build_offline_platform_ports


@dataclass
class _FakeWindowLockHandle:
    owner: str
    metadata: dict[str, Any] = field(default_factory=dict)
    released: bool = False

    def release(self) -> None:
        self.released = True


class _FakeWindowLockProbe:
    def __init__(self) -> None:
        self.acquires: list[tuple[str, dict[str, Any], int | None]] = []
        self.handles: list[_FakeWindowLockHandle] = []

    def acquire(
        self,
        *,
        owner: str,
        metadata: dict[str, Any] | None = None,
        ignore_account_id: int | None = None,
    ) -> _FakeWindowLockHandle:
        self.acquires.append((owner, dict(metadata or {}), ignore_account_id))
        handle = _FakeWindowLockHandle(owner=owner, metadata=dict(metadata or {}))
        self.handles.append(handle)
        return handle


class _FakeDisplaySleepGuard:
    def __init__(self) -> None:
        self.is_active: bool = False
        self.acquire_calls: int = 0
        self.release_calls: int = 0

    def acquire(self) -> None:
        self.acquire_calls += 1
        self.is_active = True

    def release(self) -> None:
        self.release_calls += 1
        self.is_active = False


def _make_minimal_session(
    *,
    account_id: int = 1,
    epoch: str = "ep-1",
    run_status: str = "running",
    paused: bool = False,
    now_ms: int = 1_765_000_000_000,
) -> RealAccountSession:
    cfg: dict[str, Any] = {"basic": {"hostingTime": "00:00-23:59"}}
    return RealAccountSession(
        account_id=account_id,
        epoch=epoch,
        config_revision=1,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        projection_version=1,
        run_status=run_status,
        started_at_ms=now_ms,
        account_name="测试角色",
        paused=paused,
    )


def _offline_ports(start_wall_ms: int) -> Any:
    return build_offline_platform_ports(
        frames=[("idle", np.zeros((16, 16, 3), dtype=np.uint8))],
        start_wall_ms=start_wall_ms,
        jitter_scale=0.0,
    )


def test_platform_overlay_bridge_lazy_ports_mutex_sleep_guard_and_overlay_dedup() -> None:
    """PlatformOverlayBridge 延迟装配端口、幂等窗口互斥锁、防熄屏自愈及悬浮条签名去重。"""
    bundle = _offline_ports(1_765_000_000_000)
    factory_calls = 0

    def _factory() -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return bundle.ports

    lock_probe = _FakeWindowLockProbe()
    sleep_guard = _FakeDisplaySleepGuard()
    bridge = PlatformOverlayBridge(
        engine_type="wechat_vision",
        platform_ports_factory=_factory,
        get_scheduler_config=lambda: RealSchedulerConfig(prevent_display_sleep=True),
        window_lock_probe=lock_probe,
        display_sleep_guard=sleep_guard,
    )

    # 延迟装配前不触发 factory
    assert bridge.platform_ports is None
    assert factory_calls == 0

    ports = bridge.resolve_platform_ports()
    assert ports is bundle.ports
    assert bridge.resolve_platform_ports() is bundle.ports
    assert factory_calls == 1
    assert bridge.now_ms() == 1_765_000_000_000
    # 离线虚拟时钟默认缓冲为 0s，显式配置值优先
    assert bridge.buffer_delay(None, DEFAULT_STARTUP_DELAY_S) == 0.0
    assert bridge.buffer_delay(4.5, DEFAULT_STARTUP_DELAY_S) == 4.5

    # 窗口互斥锁同账号幂等，切账号先释放旧句柄再获取新句柄
    bridge.acquire_window_mutex(10, account_name="主号")
    bridge.acquire_window_mutex(10, account_name="主号")
    assert len(lock_probe.acquires) == 1
    assert lock_probe.handles[0].released is False

    bridge.acquire_window_mutex(20, account_name="小号")
    assert len(lock_probe.acquires) == 2
    assert lock_probe.handles[0].released is True
    assert lock_probe.handles[1].released is False

    # 防熄屏守护存活检测与意外退出自愈
    bridge.acquire_display_sleep_guard()
    assert sleep_guard.acquire_calls == 1
    bridge.ensure_display_sleep_guard(has_active_sessions=True)
    assert sleep_guard.acquire_calls == 1
    sleep_guard.is_active = False
    bridge.ensure_display_sleep_guard(has_active_sessions=True)
    assert sleep_guard.acquire_calls == 2

    # 悬浮条状态去重与隐藏重置
    session = _make_minimal_session(account_id=20, run_status="cooling")
    session.next_wake_at = 1_765_000_300_000
    session.next_wake_kind = "regular"

    bridge.sync_overlay_for_scheduler(session, now_ms=1_765_000_000_000)
    updates_after_first = len(bundle.overlay.states)
    assert updates_after_first == 1
    assert bundle.overlay.visible is True

    # 相同签名重复同步不再重绘
    bridge.sync_overlay_for_scheduler(session, now_ms=1_765_000_000_000)
    assert len(bundle.overlay.states) == updates_after_first

    # 隐藏重置签名后，再次同步应重绘
    bridge.sync_overlay_state(status="stopped", show=False, session=session)
    assert bundle.overlay.visible is False
    assert session.last_overlay_signature is None
    bridge.sync_overlay_for_scheduler(session, now_ms=1_765_000_000_000)
    assert len(bundle.overlay.states) == updates_after_first + 1

    # 释放全部平台资源：停流、停监听、解绑回调、隐藏悬浮条、释放锁与防休眠
    bundle.window.start_stream()
    bundle.activity_monitor.start()
    bridge.release_platform_resources(hide_overlay=True)
    assert bundle.window.is_streaming() is False
    assert bundle.activity_monitor.started is False
    assert bundle.overlay.visible is False
    assert lock_probe.handles[1].released is True
    assert sleep_guard.release_calls == 1

    # 会话冷启动绑定：附着窗口、启动键鼠监听并装配 safety 运行态
    class _StubSafety:
        def __init__(self) -> None:
            self.run_status = ""
            self.takeover_requested = False

        def request_user_takeover(self) -> None:
            self.takeover_requested = True

    stub_safety = _StubSafety()
    bridge.bind_session_platform_ports(
        session,
        in_window=True,
        build_safety_runtime=lambda **_kw: stub_safety,
    )
    assert session.safety is stub_safety
    assert stub_safety.takeover_requested is True
    assert bundle.activity_monitor.started is True
    assert bundle.overlay.attached_geometry is not None


@pytest.mark.asyncio
async def test_platform_overlay_bridge_handles_bidirectional_pause_and_resume_toggle() -> None:
    """悬浮条暂停/继续切换回调触发会话状态迁移、事件唤醒与异步持久化同步。"""
    now = [1_765_000_000_000]
    bundle = _offline_ports(now[0])
    session = _make_minimal_session(account_id=3, epoch="ep-3", run_status="running", now_ms=now[0])
    sessions: dict[int, RealAccountSession] = {3: session}

    paused_syncs: list[tuple[int, str]] = []
    resumed_syncs: list[tuple[int, str, str]] = []

    async def _on_overlay_paused(sess: RealAccountSession, now_ms: int) -> None:
        paused_syncs.append((sess.account_id, f"{sess.epoch}@{now_ms}"))

    def _prepare_resume(
        sess: RealAccountSession, *, source: str, now_ms: int
    ) -> tuple[str, tuple[int, int, int] | None]:
        sess.paused = False
        sess.run_status = "running"
        return "running", None

    async def _persist_resume(
        sess: RealAccountSession,
        *,
        source: str,
        now_ms: int,
        next_status: str,
        resting_window: tuple[int, int, int] | None,
    ) -> None:
        resumed_syncs.append((sess.account_id, source, next_status))

    bridge = PlatformOverlayBridge(
        engine_type="wechat_vision",
        clock=lambda: now[0],
        platform_ports=bundle.ports,
        get_scheduler_config=lambda: RealSchedulerConfig(prevent_display_sleep=False),
        get_session=sessions.get,
        has_active_sessions=lambda: bool(sessions),
        prepare_resume_transition=_prepare_resume,
        on_overlay_paused=_on_overlay_paused,
        persist_resume_effects=_persist_resume,
    )
    bridge.set_event_loop(asyncio.get_running_loop())

    # 1. 触发暂停
    bridge.handle_overlay_pause_toggle(3, "ep-3", True)
    await bridge.drain_aux_tasks()
    assert session.paused is True
    assert session.run_status == "paused"
    assert session.pending_guard_recovery == "human"
    assert session.requires_clean_hud_restart is True
    assert session.wake_event.is_set() is True
    assert paused_syncs == [(3, f"ep-3@{now[0]}")]

    # 2. 旧 epoch 回调被忽略
    bridge.handle_overlay_pause_toggle(3, "ep-stale", False)
    await bridge.drain_aux_tasks()
    assert session.paused is True

    # 3. 触发恢复
    session.wake_event.clear()
    bridge.handle_overlay_pause_toggle(3, "ep-3", False)
    await bridge.drain_aux_tasks()
    assert session.paused is False
    assert session.run_status == "running"
    assert session.wake_event.is_set() is True
    assert resumed_syncs == [(3, "overlay", "running")]


# ---------------------------------------------------------------------------
# 2. SnapshotWaveStreamer 独立单测
# ---------------------------------------------------------------------------


def _create_store_account(store: StateStore, *, nickname: str = "测试号") -> int:
    acc = store.create_account(
        nickname=nickname,
        channel="wx",
        server_name="海风1服",
        server_no="1",
        account_code="collab-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config={"basic": {"hostingTime": "00:00-23:59"}},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
    )
    return int(acc["id"])


@pytest.mark.asyncio
async def test_snapshot_wave_streamer_dual_boundary_push_event_normalization_and_wave_guard(
    tmp_path: Path,
) -> None:
    """SnapshotWaveStreamer 验证双边界快照推流、聚合事件模块名归一化与波次封账防并发覆写。"""
    now_ms = 1_765_000_000_000
    store = StateStore(tmp_path / "streamer.db", clock=lambda: now_ms)
    aid = _create_store_account(store, nickname="推流测试号")
    sink = EngineSink(store)
    await sink.activate_epoch(aid, "ep-stream")

    registry = ModuleRegistry()
    card_assembler = CardAssembler(registry, engine_type="wechat_vision")
    session = _make_minimal_session(account_id=aid, epoch="ep-stream", run_status="running", now_ms=now_ms)
    session.startup_ready_at_ms = now_ms + 3000
    session.startup_grace_waiting = True

    overlay_sync_calls: list[tuple[int, str | None]] = []
    status_signals: list[bool] = []
    exec_cfg_applied: list[int] = []

    streamer = SnapshotWaveStreamer(
        sink=sink,
        engine_type="wechat_vision",
        module_registry=registry,
        card_assembler=card_assembler,
        now_ms=lambda: now_ms,
        get_platform_ports=lambda: None,
        is_session_active=lambda account_id: account_id == aid and not session.stopped,
        sync_overlay_for_scheduler=lambda account_id, running_task_name=None, now_ms=None: overlay_sync_calls.append(
            (account_id, running_task_name)
        ),
        signal_status_event=lambda ev: (ev.set(), status_signals.append(True)),
        apply_execution_config_to_ctx=lambda sess, ctx: exec_cfg_applied.append(sess.account_id),
    )

    # 1. 全量会话快照推流
    await streamer.push_session_snapshot(session, now_ms=now_ms)
    snap1 = store.get_runtime_snapshot(aid)
    assert snap1 is not None
    assert snap1["runStatus"] == "running"
    assert snap1["startupReadyAtMs"] == now_ms + 3000
    assert snap1["startupGraceWaiting"] is True
    assert exec_cfg_applied == [aid]
    assert len(status_signals) == 1
    rev1 = int(snap1["revision"])
    cached_before_running = dict(session.cached_module_cards)

    # 2. 双边界 ①：进入 running 仅推轻量调度元数据，递增 revision 且不改动业务卡片
    tdesc = TaskDescriptor(
        task_id="island.farm:replant",
        display_name="农场收种",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        group_display_name="农场",
    )
    await streamer.push_task_running_metadata(session, tdesc, now_ms=now_ms + 500)
    snap2 = store.get_runtime_snapshot(aid)
    assert snap2 is not None
    assert int(snap2["revision"]) > rev1
    assert session.cached_module_cards == cached_before_running
    assert overlay_sync_calls == [(aid, "农场")]

    # 3. 双边界 ②：任务退出增量刷新并归一化未知模块事件名
    step_record = TaskStepRecord(
        task_id="island.farm:replant",
        role=TaskRole.STANDALONE,
        outcome=TaskExecutionOutcome(status=TaskOutcomeStatus.COMPLETED, made_progress=True),
        state_after=TaskState.FINISHED,
        reason_after="cycle",
        baseline_observed=True,
        emitted_events=(
            {
                "ts": now_ms + 1500,
                "module": "不存在的旧卡片名",
                "status": "success",
                "title": "收种完成",
                "desc": "已归一化模块卡面",
            },
        ),
    )
    await streamer.push_task_exit_incremental_snapshot(session, step_record, now_ms=now_ms + 1500)
    events_resp = store.query_evt_history(aid, limit=10)
    assert events_resp is not None
    assert any(
        ev["title"] == "收种完成" and ev["module"] == "登录与连接"
        for ev in events_resp["events"]
    )

    # 4. 波次追踪器持久化与封账后并发保护
    tracker = WaveLogTracker(
        account_id=aid,
        epoch="ep-stream",
        wave_no=1,
        wake_kind="cold_start",
        started_at_ms=now_ms,
        wave_id="ep-stream:w1",
    )
    session.active_wave_tracker = tracker
    await streamer.persist_wave_tracker(session, tracker, now_ms=now_ms + 100)
    waves_mid = (store.query_wave_logs(aid, limit=5) or {})["waves"]
    assert len(waves_mid) == 1
    assert waves_mid[0]["status"] == "running"

    await streamer.finalize_and_persist_wave(
        session,
        tracker,
        ended_at_ms=now_ms + 2000,
        outcome_status="completed",
        next_state="cooling",
        next_wake_at=now_ms + 300_000,
        next_wake_kind="regular",
    )
    assert session.active_wave_tracker is None
    assert tracker.is_finalized is True

    # 封账后再次以默认 allow_finalized=False 持久化应被静默忽略，不覆写终态
    await streamer.persist_wave_tracker(session, tracker, now_ms=now_ms + 2500)
    waves_after = (store.query_wave_logs(aid, limit=5) or {})["waves"]
    assert waves_after[0]["status"] == "completed"
    assert waves_after[0]["nextWakeAt"] == now_ms + 300_000


# ---------------------------------------------------------------------------
# 3. DutyCycleDriver 独立单测与 runtime 包单向/零硬编码 AST 守护
# ---------------------------------------------------------------------------


_SH_TZ = ZoneInfo("Asia/Shanghai")


def _sh_ms(year: int, month: int, day: int, hour: int, minute: int) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=_SH_TZ).timestamp() * 1000)


class _DummyWakeupTask(AutonomousTaskUnit):
    def __init__(
        self,
        task_id: str,
        display_name: str,
        *,
        tier: PriorityTier = PriorityTier.P2,
        eligible: bool = False,
    ) -> None:
        self._desc = TaskDescriptor(
            task_id=task_id,
            display_name=display_name,
            role=TaskRole.STANDALONE,
            default_tier=tier,
        )
        self._eligible = eligible

    @property
    def descriptor(self) -> TaskDescriptor:
        return self._desc

    def evaluate_eligibility(self, ctx: Any) -> TaskEligibility:
        if self._eligible:
            return TaskEligibility.runnable()
        return TaskEligibility.disabled("测试占位未就绪")

    async def execute(self, ctx: CycleContext) -> TaskExecutionOutcome:
        return TaskExecutionOutcome(status=TaskOutcomeStatus.COMPLETED, made_progress=False)


class _DummyWakeupModule(BaseGameplayModule):
    def __init__(
        self,
        module_id: str,
        task_id: str,
        *,
        wake_at_ms: int | None,
        source: str,
        tier: PriorityTier = PriorityTier.P2,
        eligible: bool = False,
    ) -> None:
        self._desc = ModuleDescriptor(
            module_id=module_id,
            target_card="登录与连接",
            implemented_config_paths=(),
        )
        self._task = _DummyWakeupTask(task_id, module_id, tier=tier, eligible=eligible)
        self._wake_at_ms = wake_at_ms
        self._source = source

    @property
    def descriptor(self) -> ModuleDescriptor:
        return self._desc

    def task_units(self) -> Sequence[AutonomousTaskUnit]:
        return (self._task,)

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if self._wake_at_ms is None:
            return None
        return WakeupCandidate(
            wake_at_ms=self._wake_at_ms,
            source=self._source,
            module_id=self._desc.module_id,
            task_id=self._task.descriptor.task_id,
            participates_in_default_quiescent=True,
        )


def test_duty_cycle_driver_wakeup_min_aggregation_resting_jitter_and_reload_policy(
    tmp_path: Path,
) -> None:
    """DutyCycleDriver 零硬编码汇聚模块唤醒 min(...)、托管休息 P0 豁免与定期重载门控。"""
    now_ms = _sh_ms(2026, 12, 20, 10, 0)
    store = StateStore(tmp_path / "duty_wake.db", clock=lambda: now_ms)
    aid = _create_store_account(store, nickname="唤醒汇聚号")
    sink = EngineSink(store)

    reg = ModuleRegistry()
    mod_a = _DummyWakeupModule(
        "custom.alpha",
        "custom.alpha:run",
        wake_at_ms=now_ms + 90_000,
        source="alpha_due",
    )
    mod_b = _DummyWakeupModule(
        "custom.beta",
        "custom.beta:run",
        wake_at_ms=now_ms + 45_000,
        source="beta_due",
    )
    reg.register(mod_a)
    reg.register(mod_b)

    cfg = RealSchedulerConfig(
        window_open_jitter_min_s=60.0,
        window_open_jitter_max_s=300.0,
        cycle_loop_policy=CycleLoopPolicy(
            independent_module_loops=True,
            fallback_cooldown_s=300.0,
        ),
    )
    session = _make_minimal_session(account_id=aid, epoch="ep-w", run_status="cooling", now_ms=now_ms)
    session.scheduler = TaskScheduler(
        registry=reg,
        ledger=SharedResourceLedger(),
        clock_fn=lambda: now_ms,
    )
    session.modular_ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-w",
        desired_config=session.desired_config,
        projection=session.projection,
        sink=sink,
        now_ms=now_ms,
        runtime_state={},
    )

    bridge = PlatformOverlayBridge(
        engine_type="wechat_vision",
        clock=lambda: now_ms,
        get_scheduler_config=lambda: cfg,
    )
    streamer = SnapshotWaveStreamer(
        sink=sink,
        engine_type="wechat_vision",
        module_registry=reg,
        card_assembler=CardAssembler(reg, engine_type="wechat_vision"),
        now_ms=lambda: now_ms,
        get_platform_ports=lambda: None,
        is_session_active=lambda _aid: True,
        sync_overlay_for_scheduler=lambda *_a, **_kw: None,
        signal_status_event=lambda ev: ev.set(),
    )
    driver = DutyCycleDriver(
        sink=sink,
        module_registry=reg,
        platform_bridge=bridge,
        snapshot_streamer=streamer,
        get_scheduler_config=lambda: cfg,
        rng=random.Random(7),
        get_session=lambda account_id: session if account_id == aid else None,
        get_sessions_map=lambda: {aid: session},
        build_safety_runtime=lambda **_kw: None,  # type: ignore[arg-type,return-value]
        startup_buffer_pending=lambda _s: asyncio.sleep(0, result=False),  # type: ignore[arg-type]
        apply_execution_config_to_ctx=lambda _s, _c: None,
        bind_demand_table_to_degradation=lambda _s: None,
        bind_factory_progress_ledger=lambda _s, _c: None,
        cleanup_after_circuit_breaker=lambda _aid: asyncio.sleep(0),  # type: ignore[arg-type]
    )

    # 1. 多模块唤醒取 min(...)：custom.beta (45s) 胜出 custom.alpha (90s)
    tier, _wmin, _wmax, t_reg, next_wake, wake_kind = driver.compute_quiescent_cooldown_window(
        session, now_ms=now_ms
    )
    assert tier == "quiescent"
    assert t_reg == now_ms + 45_000
    assert next_wake == now_ms + 45_000
    assert wake_kind == "regular"

    # 2. 暂停更早的 custom.beta 后，自动回退取次早 custom.alpha (90s)
    session.modular_ctx.runtime_state["pausedTasks"] = ["custom.beta:run"]
    _, _, _, t_reg_2, next_wake_2, _ = driver.compute_quiescent_cooldown_window(
        session, now_ms=now_ms
    )
    assert t_reg_2 == now_ms + 90_000
    assert next_wake_2 == now_ms + 90_000

    # 3. 独立组唤醒查询：匹配组返回模块候选，无匹配组回退 fallback_5m
    gid_wake, gid_src = driver.resolve_independent_group_wake_ms(
        session, "custom.alpha", session.modular_ctx, now_ms
    )
    assert gid_wake == now_ms + 90_000
    assert gid_src == "alpha_due"

    fb_wake, fb_src = driver.resolve_independent_group_wake_ms(
        session, "custom.unknown", session.modular_ctx, now_ms
    )
    assert fb_wake == now_ms + 300_000
    assert fb_src == "fallback_5m"

    # 4. 托管休息窗首随机抖动（07:00 处于 08:00-23:00 窗外 → [08:01, 08:05]）
    before_open = _sh_ms(2026, 12, 20, 7, 0)
    open_ms = _sh_ms(2026, 12, 20, 8, 0)
    r_min, r_max, r_at = driver.compute_resting_wake_window(
        "08:00-23:00", before_open, session=session
    )
    assert r_min == open_ms + 60_000
    assert r_max == open_ms + 300_000
    assert r_at is not None and r_min <= r_at <= r_max

    # 5. 定期重载放行策略：仅 full + 非 p0_schedule + 非城战独占期放行
    assert DutyCycleDriver.should_allow_periodic_reload_for_wave(
        initial_drain_mode="full", wake_kind="regular", desired_config={}, now_ms=now_ms
    ) is True
    assert DutyCycleDriver.should_allow_periodic_reload_for_wave(
        initial_drain_mode="p0_lightweight", wake_kind="regular", desired_config={}, now_ms=now_ms
    ) is False
    assert DutyCycleDriver.should_allow_periodic_reload_for_wave(
        initial_drain_mode="full", wake_kind="p0_schedule", desired_config={}, now_ms=now_ms
    ) is False


@pytest.mark.asyncio
async def test_duty_cycle_driver_step_silent_zero_ready_cooling_and_resting_gates(
    tmp_path: Path,
) -> None:
    """DutyCycleDriver 步进验证：窗外进休息零截屏、冷却到期 0-ready 纯内存静默重算零截屏。"""
    now = [_sh_ms(2026, 12, 20, 10, 0)]
    store = StateStore(tmp_path / "duty_step.db", clock=lambda: now[0])
    aid = _create_store_account(store, nickname="静默值守号")
    sink = EngineSink(store)
    await sink.activate_epoch(aid, "ep-step")

    bundle = _offline_ports(now[0])
    reg = ModuleRegistry()
    reg.register(
        _DummyWakeupModule(
            "custom.idle",
            "custom.idle:run",
            wake_at_ms=now[0] + 120_000,
            source="idle_due",
            eligible=False,
        )
    )
    cfg = RealSchedulerConfig(
        prevent_display_sleep=False,
        cycle_loop_policy=CycleLoopPolicy(
            independent_module_loops=True,
            fallback_cooldown_s=300.0,
        ),
    )

    session = _make_minimal_session(account_id=aid, epoch="ep-step", run_status="cooling", now_ms=now[0])
    session.next_wake_at = now[0]  # 已到期
    session.regular_wake_at_ms = now[0]
    session.scheduler = TaskScheduler(
        registry=reg,
        ledger=SharedResourceLedger(),
        clock_fn=lambda: now[0],
    )

    from backend.engine.safety_runtime import SafetyRuntime

    session.safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=aid,
        epoch="ep-step",
        account_name="静默值守号",
        sink=sink,
    )

    sessions = {aid: session}
    bridge = PlatformOverlayBridge(
        engine_type="wechat_vision",
        clock=lambda: now[0],
        platform_ports=bundle.ports,
        get_scheduler_config=lambda: cfg,
        get_session=sessions.get,
        has_active_sessions=lambda: bool(sessions),
    )
    streamer = SnapshotWaveStreamer(
        sink=sink,
        engine_type="wechat_vision",
        module_registry=reg,
        card_assembler=CardAssembler(reg, engine_type="wechat_vision"),
        now_ms=lambda: now[0],
        get_platform_ports=lambda: bundle.ports,
        is_session_active=lambda account_id: account_id in sessions,
        sync_overlay_for_scheduler=lambda account_id, running_task_name=None, now_ms=None: bridge.sync_overlay_for_scheduler(
            sessions.get(account_id), running_task_name=running_task_name, now_ms=now_ms
        ),
        signal_status_event=bridge.signal_event_threadsafe,
    )
    driver = DutyCycleDriver(
        sink=sink,
        module_registry=reg,
        platform_bridge=bridge,
        snapshot_streamer=streamer,
        get_scheduler_config=lambda: cfg,
        rng=random.Random(11),
        get_session=sessions.get,
        get_sessions_map=lambda: sessions,
        build_safety_runtime=lambda **_kw: session.safety,  # type: ignore[arg-type,return-value]
        startup_buffer_pending=lambda _s: asyncio.sleep(0, result=False),  # type: ignore[arg-type]
        apply_execution_config_to_ctx=lambda _s, _c: None,
        bind_demand_table_to_degradation=lambda _s: None,
        bind_factory_progress_ledger=lambda _s, _c: None,
        cleanup_after_circuit_breaker=lambda _aid: asyncio.sleep(0),  # type: ignore[arg-type]
    )

    # 1. 冷却到期但 0 ready：纯内存静默重算下次冷却，零拉窗、零截屏
    res = await driver.step_duty_cycle(aid)
    assert res == "cooling_wait"
    assert session.run_status == "cooling"
    assert session.next_wake_at == now[0] + 120_000
    assert bundle.window.capture_count == 0
    assert bundle.window.raise_count == 0

    # 2. 切入托管时间窗外：进入 resting 零截屏
    session.desired_config["basic"]["hostingTime"] = "14:00-23:00"
    res_rest = await driver.step_duty_cycle(aid)
    assert res_rest == "resting_wait"
    assert session.run_status == "resting"
    assert bundle.window.capture_count == 0

    # 3. 手动暂停态：零截屏直接返回 paused_wait
    session.paused = True
    res_pause = await driver.step_duty_cycle(aid)
    assert res_pause == "paused_wait"
    assert session.run_status == "paused"
    assert bundle.window.capture_count == 0

    # 4. 幂等初始化会话调度器与配套账本
    fresh_session = _make_minimal_session(
        account_id=aid, epoch="ep-fresh", run_status="running", now_ms=now[0]
    )
    fresh_ctx, _ = streamer.refresh_context_for_snapshot(fresh_session, now_ms=now[0])
    sched_first = await driver.ensure_session_scheduler_ready(
        fresh_session, fresh_ctx, now_ms=now[0]
    )
    sched_second = await driver.ensure_session_scheduler_ready(
        fresh_session, fresh_ctx, now_ms=now[0]
    )
    assert sched_first is sched_second
    assert fresh_session.demand_table is not None
    assert fresh_session.ledger is not None
    assert fresh_session.fact_store is not None
    assert fresh_session.rewarded_ad_ledger is not None


def test_wakeup_aggregator_direct_unit_filtering_dedup_and_modes(
    tmp_path: Path,
) -> None:
    """`WakeupAggregator` 聚焦单测：去重模块过滤（暂停/降级/无任务单元/任务级裁决）、独立组与默认模式汇聚。"""
    from backend.engine.runtime.wakeup_aggregator import WakeupAggregator

    now_ms = _sh_ms(2026, 12, 20, 10, 0)
    store = StateStore(tmp_path / "wakeup_agg.db", clock=lambda: now_ms)
    aid = _create_store_account(store, nickname="独立唤醒汇聚测试号")
    sink = EngineSink(store)

    class _UnitlessWakeupModule(BaseGameplayModule):
        def __init__(self, module_id: str, wake_at_ms: int, source: str) -> None:
            self.descriptor = ModuleDescriptor(
                module_id=module_id,
                target_card="建筑",
                domain="island",
                priority=52,
            )
            self._wake_at_ms = wake_at_ms
            self._source = source

        def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
            return ()

        def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
            return WakeupCandidate(
                wake_at_ms=self._wake_at_ms,
                source=self._source,
                module_id=self.descriptor.module_id,
                participates_in_default_quiescent=False,
            )

    reg = ModuleRegistry()
    reg.register(
        _DummyWakeupModule(
            "custom.alpha",
            "custom.alpha:run",
            wake_at_ms=now_ms + 90_000,
            source="alpha_due",
        )
    )
    reg.register(
        _DummyWakeupModule(
            "custom.beta",
            "custom.beta:run",
            wake_at_ms=now_ms + 30_000,
            source="beta_due",
        )
    )
    reg.register(_UnitlessWakeupModule("custom.unitless", now_ms + 60_000, "unitless_due"))

    cfg = RealSchedulerConfig(
        factory_wakeup_min_cooldown_s=10.0,
        quiescent_cooldown_min_s=120.0,
        quiescent_cooldown_max_s=180.0,
        cycle_loop_policy=CycleLoopPolicy(
            independent_module_loops=True,
            fallback_cooldown_s=300.0,
        ),
    )
    session = _make_minimal_session(
        account_id=aid, epoch="ep-agg", run_status="cooling", now_ms=now_ms
    )
    session.scheduler = TaskScheduler(
        registry=reg,
        ledger=SharedResourceLedger(),
        clock_fn=lambda: now_ms,
    )
    session.modular_ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-agg",
        desired_config=session.desired_config,
        projection=session.projection,
        sink=sink,
        now_ms=now_ms,
        runtime_state={},
    )

    aggregator = WakeupAggregator(
        module_registry=reg,
        get_scheduler_config=lambda: cfg,
        rng=random.Random(13),
    )

    # 1. 全量模块汇聚：3 个模块均有效，按模块注册顺序返回
    cands = aggregator.collect_registered_module_wakeups(
        session, now_ms=now_ms, independent_module_loops=True
    )
    assert [c.module_id for c in cands] == [
        "custom.alpha",
        "custom.beta",
        "custom.unitless",
    ]

    # 2. 暂停 custom.beta:run 与无任务单元模块 custom.unitless：同时在全量与独立组查询中被过滤
    session.modular_ctx.runtime_state["pausedTasks"] = [
        "custom.beta:run",
        "custom.unitless",
    ]
    filtered = aggregator.collect_registered_module_wakeups(
        session, now_ms=now_ms, independent_module_loops=True
    )
    assert [c.module_id for c in filtered] == ["custom.alpha"]

    unitless_wake, unitless_src = aggregator.resolve_independent_group_wake_ms(
        session, "custom.unitless", session.modular_ctx, now_ms
    )
    assert unitless_wake == now_ms + 300_000
    assert unitless_src == "fallback_5m"

    # 3. 独立组查询命中活跃模块返回最早候选
    alpha_wake, alpha_src = aggregator.resolve_independent_group_wake_ms(
        session, "custom.alpha", session.modular_ctx, now_ms
    )
    assert alpha_wake == now_ms + 90_000
    assert alpha_src == "alpha_due"

    # 4. 默认静态冷却模式（非 independent_module_loops）：仅纳入 participates_in_default_quiescent 候选
    cfg_default = RealSchedulerConfig(
        factory_wakeup_min_cooldown_s=10.0,
        quiescent_cooldown_min_s=120.0,
        quiescent_cooldown_max_s=180.0,
        cycle_loop_policy=None,
    )
    agg_default = WakeupAggregator(
        module_registry=reg,
        get_scheduler_config=lambda: cfg_default,
        rng=random.Random(13),
    )
    tier, w_min, w_max, t_reg, next_wake, wake_kind = (
        agg_default.compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert tier == "quiescent"
    assert (w_min, w_max, t_reg, next_wake, wake_kind) == (
        now_ms + 90_000,
        now_ms + 90_000,
        now_ms + 90_000,
        now_ms + 90_000,
        "regular",
    )


def test_runtime_collaborators_package_acyclic_zero_reverse_import_and_zero_hardcoded_wakeups() -> None:
    """`backend/engine/runtime/` 严格单向无环、零反向导入 `real_engine`、单文件 < 1500 行且零硬编码玩法唤醒分支。"""
    from tests.test_engine_layered_architecture_guard import (
        find_prefix_import_violations,
        find_real_engine_hardcoded_wakeup_violations,
        find_shared_import_cycles,
    )

    runtime_root = Path(__file__).resolve().parent.parent / "backend" / "engine" / "runtime"
    py_files = sorted(runtime_root.glob("*.py"))
    assert len(py_files) >= 6
    assert (runtime_root / "wakeup_aggregator.py").is_file()

    reverse_violations: list[str] = []
    wakeup_violations: list[str] = []
    oversized_files: list[str] = []
    sources: dict[str, tuple[str, bool]] = {}

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        line_count = len(src.splitlines())
        if line_count >= 1500:
            oversized_files.append(f"backend/engine/runtime/{py_path.name}: {line_count} 行 (>= 1500)")
        is_init = py_path.name == "__init__.py"
        mod_name = (
            "backend.engine.runtime"
            if is_init
            else f"backend.engine.runtime.{py_path.stem}"
        )
        rel = f"backend/engine/runtime/{py_path.name}"
        sources[mod_name] = (src, is_init)
        reverse_violations.extend(
            find_prefix_import_violations(
                src,
                module_name=mod_name,
                forbidden_prefixes=("backend.engine.real_engine",),
                is_package_init=is_init,
                filename=rel,
            )
        )
        wakeup_violations.extend(
            find_real_engine_hardcoded_wakeup_violations(src, filename=rel)
        )

    assert oversized_files == [], f"runtime 子包存在超长单文件：{oversized_files}"
    assert reverse_violations == [], f"runtime 子包禁止反向导入 real_engine：{reverse_violations}"
    assert wakeup_violations == [], f"runtime 子包禁止硬编码玩法唤醒分支：{wakeup_violations}"
    cycles = find_shared_import_cycles(sources)
    assert cycles == [], f"runtime 子包存在循环导入：{cycles}"


