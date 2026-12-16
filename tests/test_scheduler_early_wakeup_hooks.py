"""调度内核零硬编码提前唤醒钩子测试（Issue #105 / ADR-0014）。

验证两类模块无关的通用唤醒机制：
1. `refresh_eligibility` / `apply_config_update`：当 `tdesc.task_id in reactivate_set`（由 `watched_config_paths`
   自动 diff 得出）且 `elig.status is RUNNABLE` 时，同步清除活跃 `WAITING_SCHEDULE` 的 `wake_at_ms`；
2. `AutonomousTaskUnit.should_wake_from_clean_hud(ctx, hud_frame) -> bool`：默认返回 `False`，调度器在活跃波次
   持有干净 HUD 帧时通用探测处于 `WAITING_SCHEDULE` 的任务并提前唤醒，且非 P0 定时等待不打破常规休眠。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core import (
    ActionEvidence,
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleContext,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionContext,
    TaskExecutionDraft,
    TaskRole,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.ports import CapturedFrame


def _make_ctx(tmp_path: Path, desired_config: dict[str, Any], now_ms: int) -> CycleContext:
    store = StateStore(tmp_path / "wakeup.db")
    sink = EngineSink(store)
    proj = project_scheduling_config(desired_config)
    return CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-wakeup",
        desired_config=desired_config,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        clock_fn=lambda: now_ms,
    )


class _WatchableScheduledTask(BaseAutonomousTask):
    def __init__(
        self,
        task_id: str,
        watched_paths: tuple[tuple[str, ...], ...],
        *,
        wake_offset_ms: int = 3_600_000,
        persistent: bool = True,
        clean_hud_probe_fn: Any = None,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=task_id,
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=30,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=False,
            watched_config_paths=watched_paths,
        )
        self._wake_offset_ms = wake_offset_ms
        self._persistent = persistent
        self._probe_fn = clean_hud_probe_fn
        self.run_count = 0

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        sec = view.get_config_slice(*self.descriptor.watched_config_paths[0][:2]) or {}
        if not bool(sec.get("enabled", True)):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    def should_wake_from_clean_hud(self, ctx: TaskExecutionContext, hud_frame: Any) -> bool:
        if self._probe_fn is None:
            return super().should_wake_from_clean_hud(ctx, hud_frame)
        return bool(self._probe_fn(ctx, hud_frame))

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self.run_count += 1
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=ctx.now_ms() + self._wake_offset_ms,
            persistent=self._persistent,
            wait_summary="等待下轮定时刷新",
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(kind="scheduled_run", summary=f"run#{self.run_count}", before=0, after=1, delta=1),
            ),
        )


class _DummyMod(BaseGameplayModule):
    def __init__(self, mod_id: str, unit: BaseAutonomousTask) -> None:
        self.descriptor = ModuleDescriptor(module_id=mod_id, target_card="世界")
        self.units = (unit,)


@pytest.mark.asyncio
async def test_config_hot_reload_clears_active_waiting_schedule_for_watched_task_only(tmp_path: Path) -> None:
    now_ms = 1_765_872_000_000
    t_watch = _WatchableScheduledTask(
        "demo.alpha",
        watched_paths=(("demo", "alpha", "sub"), ("demo", "shared", "margin")),
        persistent=True,
    )
    t_other = _WatchableScheduledTask(
        "demo.beta",
        watched_paths=(("demo", "beta", "sub"),),
        persistent=True,
    )
    reg = ModuleRegistry([_DummyMod("demo.alpha", t_watch), _DummyMod("demo.beta", t_other)])
    cfg = {
        "demo": {
            "alpha": {"enabled": True, "sub": False},
            "beta": {"enabled": True, "sub": False},
            "shared": {"margin": 115},
        }
    }
    ctx = _make_ctx(tmp_path, cfg, now_ms)
    sched = TaskScheduler(registry=reg, clock_fn=lambda: now_ms)
    await sched.refresh_eligibility(ctx)

    # 首次排空：两个任务均进入 WAITING_SCHEDULE（不打破 P0 休眠）
    records = await sched.drain_until_quiescent(ctx)
    assert len(records) == 2
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).state is TaskState.WAITING
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).reason == WaitingReason.WAITING_SCHEDULE.value
    assert sched.get_task_view("demo.beta", now_ms=now_ms).state is TaskState.WAITING
    assert sched.earliest_p0_schedule_wake_ms(now_ms=now_ms) is None

    # 热更 demo.alpha 关注的 watched_config_paths -> 仅 demo.alpha 立即清除 wake_at_ms 转回 READY
    cfg_updated = {
        "demo": {
            "alpha": {"enabled": True, "sub": True},
            "beta": {"enabled": True, "sub": False},
            "shared": {"margin": 115},
        }
    }
    await sched.apply_config_update(ctx, desired_config=cfg_updated)
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).state is TaskState.READY
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).wake_at_ms is None
    assert sched.get_task_view("demo.beta", now_ms=now_ms).state is TaskState.WAITING

    # 再次进入 WAITING_SCHEDULE 后，修改共享键 demo.shared.margin 同样唤醒 demo.alpha
    await sched.step_once(ctx)
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).state is TaskState.WAITING
    cfg_margin = {
        "demo": {
            "alpha": {"enabled": True, "sub": True},
            "beta": {"enabled": True, "sub": False},
            "shared": {"margin": 120},
        }
    }
    await sched.apply_config_update(ctx, desired_config=cfg_margin)
    assert sched.get_task_view("demo.alpha", now_ms=now_ms).state is TaskState.READY


@pytest.mark.asyncio
async def test_should_wake_from_clean_hud_hook_wakes_waiting_schedule_without_hardcoding(tmp_path: Path) -> None:
    now_ms = 1_765_872_000_000
    badge_lit = {"value": False}
    t_probe = _WatchableScheduledTask(
        "demo.badge",
        watched_paths=(("demo", "badge", "enabled"),),
        persistent=True,
        clean_hud_probe_fn=lambda _ctx, frame: badge_lit["value"] and frame is not None,
    )
    t_plain = _WatchableScheduledTask(
        "demo.plain",
        watched_paths=(("demo", "plain", "enabled"),),
        persistent=True,
    )
    reg = ModuleRegistry([_DummyMod("demo.badge", t_probe), _DummyMod("demo.plain", t_plain)])
    cfg = {"demo": {"badge": {"enabled": True}, "plain": {"enabled": True}}}
    ctx = _make_ctx(tmp_path, cfg, now_ms)
    sched = TaskScheduler(registry=reg, clock_fn=lambda: now_ms)
    await sched.refresh_eligibility(ctx)
    await sched.drain_until_quiescent(ctx)

    hud_frame = CapturedFrame(
        frame_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
        timestamp_s=now_ms / 1000.0,
        frame_id="clean_hud_1",
    )

    # 探针为 False 时不唤醒任何任务
    assert sched.wake_scheduled_tasks_from_clean_hud(ctx, hud_frame, now_ms=now_ms) == []
    assert sched.get_task_view("demo.badge", now_ms=now_ms).state is TaskState.WAITING

    # 探针命中时仅唤醒 demo.badge，demo.plain（默认返回 False）保持 WAITING_SCHEDULE
    badge_lit["value"] = True
    woken = sched.wake_scheduled_tasks_from_clean_hud(ctx, hud_frame, now_ms=now_ms)
    assert woken == ["demo.badge"]
    assert sched.get_task_view("demo.badge", now_ms=now_ms).state is TaskState.READY
    assert sched.get_task_view("demo.plain", now_ms=now_ms).state is TaskState.WAITING

    # 手动暂停时不因干净 HUD 探针被强行唤醒
    await sched.step_once(ctx)
    assert t_probe.run_count == 2
    assert sched.get_task_view("demo.badge", now_ms=now_ms).state is TaskState.WAITING
    sched.set_task_paused("demo.badge", True, now_ms=now_ms)
    assert sched.wake_scheduled_tasks_from_clean_hud(ctx, hud_frame, now_ms=now_ms) == []
