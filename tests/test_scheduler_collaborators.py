"""调度器事件归一化、投影与单步派发协作者聚焦单测（Spec #356 / #364）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.contracts import (
    BaseAutonomousTask,
    BaseGameplayModule,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
    TaskState,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_policy import TaskSlot
from backend.engine.core.scheduler_projection import (
    PREEMPT_WITHDRAWAL_TIMEOUT_MS,
    build_scheduler_snapshot_payload,
    build_task_runtime_view,
    normalize_task_event,
)


class _DummyTask(BaseAutonomousTask):
    def __init__(
        self,
        task_id: str,
        *,
        role: TaskRole = TaskRole.STANDALONE,
        tier: PriorityTier | None = PriorityTier.P2,
        preempt_timeout_ms: int | None = None,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=f"任务({task_id})",
            role=role,
            default_tier=None if role is TaskRole.BOOTSTRAP else tier,
            leaves_clean_hud=False,
            preempt_withdrawal_timeout_ms=preempt_timeout_ms,
        )

    async def execute(self, ctx: Any, *, entry: Any, session: Any = None) -> Any:
        _ = (ctx, entry, session)
        return None


class _DummyModule(BaseGameplayModule):
    def __init__(self, module_id: str, target_card: str, units: tuple[Any, ...]) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
        )
        self.units = units


def test_normalize_task_event_handles_timeout_degraded_and_noop_filtering() -> None:
    task = _DummyTask("demo.mod:work", preempt_timeout_ms=10_000)
    mod = _DummyModule("demo.mod", "演示卡", (task,))
    registry = ModuleRegistry([mod])
    slot = TaskSlot(descriptor=task.descriptor, reg_order=0)
    timeouts: list[dict[str, Any]] = []

    # 1. 无实质动作的普通 info/success 事件被静默过滤，避免空扫噪音
    noop_outcome = TaskExecutionOutcome.completed(
        made_progress=False,
        event=TaskEventContribution(
            module="演示卡",
            title="空扫",
            status="info",
        ),
    )
    assert (
        normalize_task_event(
            slot=slot,
            outcome=noop_outcome,
            registry=registry,
            now_ms=1_000,
            preempt_timed_out=False,
            withdrawal_ms=None,
            default_preempt_timeout_ms=PREEMPT_WITHDRAWAL_TIMEOUT_MS,
            preemption_timeouts_sink=timeouts,
        )
        is None
    )

    # 2. 抢占撤回超时合并事件与超时记录落袋
    prog_outcome = TaskExecutionOutcome.completed(
        made_progress=True,
        event=TaskEventContribution(
            module="",
            title="已收割",
            desc="收割 3 块",
            status="success",
        ),
    )
    ev = normalize_task_event(
        slot=slot,
        outcome=prog_outcome,
        registry=registry,
        now_ms=2_000,
        preempt_timed_out=True,
        withdrawal_ms=12_500,
        default_preempt_timeout_ms=PREEMPT_WITHDRAWAL_TIMEOUT_MS,
        preemption_timeouts_sink=timeouts,
    )
    assert ev is not None
    assert ev["status"] == "warning"
    assert ev["errorReason"] == "PREEMPT_WITHDRAWAL_TIMEOUT"
    assert "收割 3 块" in ev["desc"]
    assert ev["meta"]["withdrawalMs"] == 12_500
    assert len(timeouts) == 1
    assert timeouts[0]["meta"]["timeoutMs"] == 10_000

    # 3. 降级无自定义 event 时自动合成局部降级告警并携带 snapshotPath
    deg_outcome = TaskExecutionOutcome.degraded(
        "页面元素失踪",
        snapshot_path="/tmp/snap.png",
    )
    deg_ev = normalize_task_event(
        slot=slot,
        outcome=deg_outcome,
        registry=registry,
        now_ms=3_000,
        preempt_timed_out=False,
        withdrawal_ms=None,
        default_preempt_timeout_ms=PREEMPT_WITHDRAWAL_TIMEOUT_MS,
        preemption_timeouts_sink=timeouts,
    )
    assert deg_ev is not None
    assert deg_ev["module"] == "演示卡"
    assert deg_ev["meta"]["faultCode"] == "TASK_RECOVERABLE_DEGRADED"
    assert deg_ev["meta"]["snapshotPath"] == "/tmp/snap.png"


def test_build_scheduler_snapshot_payload_separates_schedulable_and_bootstrap() -> None:
    boot = _DummyTask("demo.mod:init", role=TaskRole.BOOTSTRAP, tier=None)
    work = _DummyTask("demo.mod:work", role=TaskRole.STANDALONE, tier=PriorityTier.P1)
    mod = _DummyModule("demo.mod", "演示卡", (boot, work))
    registry = ModuleRegistry([mod])
    slots = {
        boot.descriptor.task_id: TaskSlot(descriptor=boot.descriptor, reg_order=0),
        work.descriptor.task_id: TaskSlot(
            descriptor=work.descriptor, reg_order=1, is_running=True
        ),
    }

    view = build_task_runtime_view(
        slots[work.descriptor.task_id],
        now_ms=5_000,
        derive_state_fn=lambda s, _ts: (
            (TaskState.RUNNING, "") if s.is_running else (TaskState.READY, "")
        ),
        configured_tier_fn=lambda s: s.descriptor.default_tier,
    )
    assert view.state is TaskState.RUNNING
    assert view.can_pause is True

    snap = build_scheduler_snapshot_payload(
        slots=slots,
        now_ms=5_000,
        running_slot=slots[work.descriptor.task_id],
        dispatch_sort_key=lambda s: (s.reg_order, s.descriptor.task_id),
        derive_state_fn=lambda s, _ts: (
            (TaskState.RUNNING, "") if s.is_running else (TaskState.READY, "")
        ),
        configured_tier_fn=lambda s: s.descriptor.default_tier,
        has_ready_schedulable=False,
        queue_state=None,
        next_wake_at_ms=None,
        next_wake_kind=None,
        demand_table=None,
        projection=None,
        paused_targets=set(),
        degradation=None,
        registry=registry,
    )
    assert snap["queueState"] == "draining"
    assert snap["runningTaskId"] == "demo.mod:work"
    assert [t["taskId"] for t in snap["tasks"]] == ["demo.mod:work"]
    assert [t["taskId"] for t in snap["bootstrapTasks"]] == ["demo.mod:init"]
