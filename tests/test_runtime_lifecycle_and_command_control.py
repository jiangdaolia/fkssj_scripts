"""真实执行引擎生命周期与命令控制面运行时协作者聚焦单测（Spec #356 / #364）。"""

from __future__ import annotations

import asyncio
import copy
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import CardAssembler, TaskControlConflictError
from backend.engine.runtime.command_control import EngineCommandController
from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import RealAccountSession, RealSchedulerConfig
from backend.engine.runtime.session_lifecycle import (
    SessionLifecycleDeps,
    SessionLifecycleManager,
)
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.runtime.window_mutex import FakeWindowLockProbe
from backend.engine.scheduling_projector import project_scheduling_config


class _StubStore:
    def __init__(self, tmp_path: Path) -> None:
        self.db_path = tmp_path / "test_runtime.db"
        self.accounts: dict[int, dict[str, Any]] = {
            1: {"id": 1, "nickname": "角色甲", "isStarted": True, "runStatus": "running"},
            2: {"id": 2, "nickname": "角色乙", "isStarted": True, "runStatus": "running"},
        }
        self.snapshots: dict[int, dict[str, Any]] = {}

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.get(account_id)

    def get_runtime_snapshot(self, account_id: int) -> dict[str, Any] | None:
        return self.snapshots.get(account_id)


class _StubSink:
    def __init__(self, tmp_path: Path) -> None:
        self.store = _StubStore(tmp_path)
        self.events: list[dict[str, Any]] = []
        self.runtime_updates: list[dict[str, Any]] = []
        self.paused_tasks: dict[int, list[str]] = {}
        self.rev: int = 0
        self.cleared_projections: list[int] = []
        self.frozen: list[int] = []

    async def activate_epoch(self, account_id: int, epoch: str) -> None:
        _ = (account_id, epoch)

    async def update_runtime_state(self, account_id: int, **kwargs: Any) -> None:
        self.runtime_updates.append({"account_id": account_id, **kwargs})

    async def append_event(self, account_id: int, **kwargs: Any) -> None:
        self.events.append({"account_id": account_id, **kwargs})

    async def get_paused_tasks(self, account_id: int) -> list[str]:
        return list(self.paused_tasks.get(account_id, []))

    async def set_paused_tasks(
        self, account_id: int, paused: list[str], *, now_ms: int
    ) -> list[str]:
        _ = now_ms
        self.paused_tasks[account_id] = list(paused)
        return list(paused)

    async def update_snapshot_scheduler(
        self, account_id: int, scheduler_snap: dict[str, Any], *, updated_at: int
    ) -> int:
        _ = updated_at
        self.rev += 1
        self.store.snapshots[account_id] = {
            "scheduler": scheduler_snap,
            "revision": self.rev,
        }
        return self.rev

    async def clear_scheduling_projection(self, account_id: int) -> None:
        self.cleared_projections.append(account_id)

    async def freeze_snapshot(
        self, account_id: int, *, scheduler: dict[str, Any] | None = None
    ) -> None:
        _ = scheduler
        self.frozen.append(account_id)

    async def trip_circuit_breaker(self, account_id: int, **kwargs: Any) -> None:
        self.events.append({"account_id": account_id, "breaker": True, **kwargs})

    async def upsert_wave_log(self, account_id: int, **kwargs: Any) -> None:
        _ = (account_id, kwargs)


def _build_runtime_pair(tmp_path: Path, *, now_ms: int = 1_765_000_000_000):
    sink = _StubSink(tmp_path)
    registry = build_default_module_registry()
    capabilities = registry.derive_capabilities()
    sessions: dict[int, RealAccountSession] = {}
    window_lock = asyncio.Lock()
    sched_cfg = RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0)
    rng = random.Random(42)
    pushed: list[tuple[int, int]] = []

    def _project(cfg: dict[str, Any]) -> Any:
        return project_scheduling_config(
            cfg, capabilities=capabilities, module_registry=registry
        )

    bridge = PlatformOverlayBridge(
        engine_type="wechat_vision",
        clock=lambda: now_ms,
        platform_ports=None,
        platform_ports_factory=None,
        get_scheduler_config=lambda: sched_cfg,
        window_lock_probe=FakeWindowLockProbe(),
        display_sleep_guard=None,
        get_session=lambda aid: sessions.get(aid),
        has_active_sessions=lambda: bool(sessions),
        prepare_resume_transition=lambda sess, *, source, now_ms: ("running", None),
        on_overlay_paused=lambda sess, ts: asyncio.sleep(0),
        persist_resume_effects=lambda sess, **kw: asyncio.sleep(0),
    )

    streamer = SnapshotWaveStreamer(
        sink=sink,  # type: ignore[arg-type]
        engine_type="wechat_vision",
        module_registry=registry,
        card_assembler=CardAssembler(registry, engine_type="wechat_vision"),
        now_ms=lambda: now_ms,
        get_platform_ports=lambda: bridge.platform_ports,
        is_session_active=lambda aid: aid in sessions,
        sync_overlay_for_scheduler=lambda aid, **kw: None,
        signal_status_event=bridge.signal_event_threadsafe,
        apply_execution_config_to_ctx=lambda sess, ctx: None,
        refresh_context_override=lambda sess, *, now_ms: (SimpleNamespace(), None),  # type: ignore[return-value]
    )

    driver = DutyCycleDriver(
        sink=sink,  # type: ignore[arg-type]
        module_registry=registry,
        platform_bridge=bridge,
        snapshot_streamer=streamer,
        get_scheduler_config=lambda: sched_cfg,
        rng=rng,
        get_session=lambda aid: sessions.get(aid),
        get_sessions_map=lambda: sessions,
        build_safety_runtime=lambda **kw: None,  # type: ignore[return-value]
        startup_buffer_pending=lambda sess: asyncio.sleep(0, result=False),
        apply_execution_config_to_ctx=lambda sess, ctx: None,
        bind_demand_table_to_degradation=lambda sess: None,
        bind_factory_progress_ledger=lambda sess, ctx: None,
        cleanup_after_circuit_breaker=lambda aid: asyncio.sleep(0),
        refresh_context_for_snapshot=lambda sess, *, now_ms: (SimpleNamespace(), None),  # type: ignore[return-value]
        push_session_snapshot=lambda sess, *, now_ms: asyncio.sleep(0),
    )

    async def _push_snap(sess: RealAccountSession, *, now_ms: int) -> None:
        pushed.append((sess.account_id, now_ms))
        sink.store.snapshots[sess.account_id] = {
            "scheduler": {"queueState": "draining", "tasks": []},
            "revision": sink.rev + 1,
        }

    lifecycle = SessionLifecycleManager(
        SessionLifecycleDeps(
            sink=sink,  # type: ignore[arg-type]
            module_registry=registry,
            platform_bridge=bridge,
            snapshot_streamer=streamer,
            duty_driver=driver,
            window_lock=window_lock,
            get_scheduler_config=lambda: sched_cfg,
            rng=rng,
            runtime_artifacts_dir=tmp_path / "artifacts",
            factory_progress_state_dir=None,
            auto_bind_platform_ports=False,
            enable_background_loop=False,
            project_for_config=_project,
            now_ms=lambda: now_ms,
            refresh_context_for_snapshot=lambda sess, *, now_ms: (SimpleNamespace(), None),  # type: ignore[return-value]
            push_session_snapshot=_push_snap,
            start_duty_loop=lambda aid, ep: asyncio.sleep(0),
            get_sessions=lambda: sessions,
        )
    )

    controller = EngineCommandController(
        sink=sink,  # type: ignore[arg-type]
        module_registry=registry,
        platform_bridge=bridge,
        snapshot_streamer=streamer,
        duty_driver=driver,
        lifecycle=lifecycle,
        sessions=sessions,
        get_scheduler_config=lambda: sched_cfg,
        project_for_config=_project,
        now_ms=lambda: now_ms,
        push_session_snapshot=_push_snap,
    )
    return sink, registry, sessions, lifecycle, controller, pushed, _project


@pytest.mark.asyncio
async def test_session_lifecycle_pause_and_resume_transitions(tmp_path: Path) -> None:
    sink, _reg, sessions, lifecycle, _ctrl, pushed, project = _build_runtime_pair(tmp_path)
    cfg = {"island": {"basic": {"hostingTime": "00:00-23:59"}}}
    sess = RealAccountSession(
        account_id=1,
        epoch="ep-1",
        config_revision=1,
        desired_config=copy.deepcopy(cfg),
        projection=project(cfg),
        projection_version=1,
        run_status="running",
        started_at_ms=1_765_000_000_000,
        account_name="角色甲",
    )
    sessions[1] = sess

    await lifecycle.pause(1)
    assert sess.paused is True
    assert sess.run_status == "paused"
    assert sess.pending_guard_recovery == "human"
    assert pushed[-1][0] == 1
    assert any("手动暂停" in e["title"] for e in sink.events)

    await lifecycle.resume(1)
    assert sess.paused is False
    assert sess.run_status == "running"
    assert any("已恢复运行" in e["title"] for e in sink.events)


@pytest.mark.asyncio
async def test_command_controller_config_hot_reload_and_trigger_guards(tmp_path: Path) -> None:
    sink, _reg, sessions, _lifecycle, controller, pushed, project = _build_runtime_pair(
        tmp_path
    )
    cfg = {"island": {"basic": {"hostingTime": "00:00-23:59"}}}
    sess = RealAccountSession(
        account_id=1,
        epoch="ep-1",
        config_revision=1,
        desired_config=copy.deepcopy(cfg),
        projection=project(cfg),
        projection_version=1,
        run_status="cooling",
        started_at_ms=1_765_000_000_000,
        account_name="角色甲",
    )
    sessions[1] = sess

    # 1. cooling 状态下热更新（仍在托管窗内）不得提前唤醒休眠循环
    sess.wake_event.clear()
    await controller.on_config_updated(1, cfg, 2)
    assert sess.config_revision == 2
    assert sess.projection_version == 2
    assert sess.wake_event.is_set() is False
    assert pushed[-1][0] == 1
    assert any("配置热更新已重算排产投影" in e["title"] for e in sink.events)

    # 2. 手动暂停状态下禁止直接触发单任务
    sess.paused = True
    with pytest.raises(TaskControlConflictError, match="手动暂停"):
        await controller.trigger_task_now(1, "welfare.daily:idle_chest")

    # 3. 非活跃会话解除降级返回结构化未解除响应
    res_inactive = await controller.clear_task_degradation(99, "welfare.daily:idle_chest")
    assert res_inactive["cleared"] is False
    assert res_inactive["accountId"] == 99
