"""扁平任务调度器投影、视图与事件归一化协作者（ADR-0014 / Spec #364）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from backend.engine.core.contracts import (
    PriorityTier,
    SuspendedReason,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskPipelineReport,
    TaskRole,
    TaskState,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_policy import TaskSlot
from backend.engine.scheduling_projector import SchedulingProjection

PREEMPT_WITHDRAWAL_TIMEOUT_MS = 15_000

_MISSING = object()


def _get_nested_strict(cfg: Mapping[str, Any] | None, path: tuple[str, ...]) -> Any:
    cur: Any = cfg
    for part in path:
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return _MISSING
    return cur


def detect_changed_task_targets(
    prev_config: Mapping[str, Any] | None,
    next_config: Mapping[str, Any] | None,
    *,
    registry: ModuleRegistry | None = None,
) -> set[str]:
    """比较新旧期望配置，严格按已注册任务自声明的 `watched_config_paths` 自动 diff 返回受影响的 task_id 集合。"""
    if not isinstance(prev_config, Mapping) or not isinstance(next_config, Mapping):
        return set()
    if registry is None:
        raise ValueError(
            "detect_changed_task_targets 必须显式传入 ModuleRegistry（可通过 backend.engine.assembly.build_default_module_registry() 装配）"
        )
    eff_reg = registry
    changed: set[str] = set()
    for tdesc in eff_reg.all_tasks():
        if not tdesc.watched_config_paths:
            continue
        for path in tdesc.watched_config_paths:
            if _get_nested_strict(prev_config, path) != _get_nested_strict(
                next_config, path
            ):
                changed.add(tdesc.task_id)
                break
    return changed


@dataclass(frozen=True)
class TaskRuntimeView:
    """单个活跃调度任务的外部可观测五态与静态配置优先级只读视图。"""

    task_id: str
    group_id: str
    display_name: str
    role: TaskRole
    state: TaskState
    reason: str
    configured_tier: PriorityTier | None
    effective_tier: PriorityTier | None
    wait_summary: str
    wake_at_ms: int | None
    can_pause: bool
    can_clear_degraded: bool
    can_trigger: bool = False
    manual_triggered: bool = False
    preempted: bool = False
    fact_block_reasons: dict[str, str] = field(default_factory=dict)

    def to_snapshot_dict(self) -> dict[str, Any]:
        if self.role is TaskRole.BOOTSTRAP:
            return {
                "taskId": self.task_id,
                "displayName": self.display_name,
                "state": self.state.value,
                "reason": self.reason,
                "waitSummary": self.wait_summary,
                "canPause": False,
                "canClearDegraded": self.can_clear_degraded,
                "canTrigger": False,
                "manualTriggered": False,
            }
        return {
            "taskId": self.task_id,
            "groupId": self.group_id,
            "displayName": self.display_name,
            "state": self.state.value,
            "reason": self.reason,
            "configuredTier": (
                self.configured_tier.value if self.configured_tier else None
            ),
            "effectiveTier": (
                self.effective_tier.value if self.effective_tier else None
            ),
            "waitSummary": self.wait_summary,
            "wakeAtMs": self.wake_at_ms,
            "canPause": self.can_pause,
            "canClearDegraded": self.can_clear_degraded,
            "canTrigger": self.can_trigger,
            "manualTriggered": self.manual_triggered,
        }


@dataclass(frozen=True)
class TaskStepRecord:
    """`TaskScheduler.step_once(ctx)` 单步任务派发与退场记录。"""

    task_id: str
    role: TaskRole
    outcome: TaskExecutionOutcome
    state_after: TaskState
    reason_after: str
    preempt_timed_out: bool = False
    preempt_withdrawal_ms: int | None = None
    emitted_event: dict[str, Any] | None = None
    emitted_events: tuple[dict[str, Any], ...] = ()
    baseline_observed: bool = False
    pipeline_report: TaskPipelineReport | None = None
    display_name: str = ""
    module_card: str = ""
    started_at_ms: int = 0
    ended_at_ms: int = 0
    duration_ms: int = 0


def build_task_runtime_view(
    slot: TaskSlot,
    *,
    now_ms: int,
    derive_state_fn: Callable[[TaskSlot, int], tuple[TaskState, str]],
    configured_tier_fn: Callable[[TaskSlot], PriorityTier | None],
) -> TaskRuntimeView:
    """构造单个任务槽位的只读运行时五态视图。"""
    tdesc = slot.descriptor
    st, reason = derive_state_fn(slot, now_ms)
    cfg_tier = configured_tier_fn(slot)
    wake_val = (
        slot.wake_at_ms
        if (slot.wake_at_ms is not None and slot.wake_at_ms > now_ms)
        else None
    )
    wait_text = slot.wait_summary or slot.fact_wait_summary
    if (
        st is TaskState.SUSPENDED
        and reason == SuspendedReason.DEGRADED.value
        and not wait_text
    ):
        wait_text = slot.degraded_reason
    return TaskRuntimeView(
        task_id=tdesc.task_id,
        group_id=tdesc.priority_group or tdesc.task_id,
        display_name=tdesc.display_name,
        role=tdesc.role,
        state=st,
        reason=reason,
        configured_tier=cfg_tier,
        effective_tier=cfg_tier,
        wait_summary=wait_text,
        wake_at_ms=wake_val,
        can_pause=(tdesc.role is not TaskRole.BOOTSTRAP),
        can_clear_degraded=slot.degraded,
        can_trigger=(tdesc.role is not TaskRole.BOOTSTRAP),
        manual_triggered=slot.manual_trigger_pending,
        preempted=slot.preempted,
        fact_block_reasons=dict(slot.fact_block_reasons),
    )


def build_scheduler_snapshot_payload(
    *,
    slots: Mapping[str, TaskSlot],
    now_ms: int,
    running_slot: TaskSlot | None,
    dispatch_sort_key: Callable[[TaskSlot], tuple[Any, ...]],
    derive_state_fn: Callable[[TaskSlot, int], tuple[TaskState, str]],
    configured_tier_fn: Callable[[TaskSlot], PriorityTier | None],
    has_ready_schedulable: bool,
    queue_state: str | None,
    next_wake_at_ms: int | None,
    next_wake_kind: str | None,
    demand_table: ModuleDemandTable | None,
    projection: SchedulingProjection | None,
    paused_targets: set[str],
    degradation: Any,
    registry: ModuleRegistry,
) -> dict[str, Any]:
    """构建供 `runtime_snapshots` 与 `evt-state.scheduler` 输出的结构化载荷。"""
    schedulable = [
        slot
        for slot in slots.values()
        if slot.descriptor.role is not TaskRole.BOOTSTRAP
    ]
    schedulable.sort(key=dispatch_sort_key)

    bootstraps = [
        slot for slot in slots.values() if slot.descriptor.role is TaskRole.BOOTSTRAP
    ]
    bootstraps.sort(
        key=lambda s: (s.descriptor.default_order, s.reg_order, s.descriptor.task_id)
    )

    resolved_queue_state = queue_state or (
        "quiescent"
        if (running_slot is None and not has_ready_schedulable)
        else "draining"
    )
    demand_table_snapshot = (
        demand_table.to_snapshot(
            projection=projection,
            paused_task_ids=paused_targets,
            degradation=degradation,
            registry=registry,
        )
        if demand_table is not None
        else []
    )
    return {
        "queueState": resolved_queue_state,
        "runningTaskId": (
            running_slot.descriptor.task_id if running_slot is not None else None
        ),
        "runningDisplayName": (
            running_slot.descriptor.display_name if running_slot is not None else None
        ),
        "nextWakeAtMs": next_wake_at_ms,
        "nextWakeKind": next_wake_kind,
        "moduleDemandTable": demand_table_snapshot,
        "tasks": [
            build_task_runtime_view(
                s,
                now_ms=now_ms,
                derive_state_fn=derive_state_fn,
                configured_tier_fn=configured_tier_fn,
            ).to_snapshot_dict()
            for s in schedulable
        ],
        "bootstrapTasks": [
            build_task_runtime_view(
                s,
                now_ms=now_ms,
                derive_state_fn=derive_state_fn,
                configured_tier_fn=configured_tier_fn,
            ).to_snapshot_dict()
            for s in bootstraps
        ],
    }


def normalize_task_event(
    *,
    slot: TaskSlot,
    outcome: TaskExecutionOutcome,
    registry: ModuleRegistry,
    now_ms: int,
    preempt_timed_out: bool,
    withdrawal_ms: int | None,
    default_preempt_timeout_ms: int,
    preemption_timeouts_sink: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """将单次任务执行回执归一化为结构化业务卡片事件（含抢占超时告警、降级合成与空扫降噪）。"""
    mod = registry.module_for_task(slot.descriptor.task_id)
    card_name = (mod.descriptor.target_card if mod is not None else "") or "登录与连接"

    timeout_rec: dict[str, Any] | None = None
    if preempt_timed_out and withdrawal_ms is not None:
        effective_budget_ms = (
            slot.descriptor.preempt_withdrawal_timeout_ms
            if slot.descriptor.preempt_withdrawal_timeout_ms is not None
            else default_preempt_timeout_ms
        )
        budget_label = (
            f"{effective_budget_ms // 1000}s"
            if effective_budget_ms % 1000 == 0
            else f"{effective_budget_ms / 1000.0:.1f}s"
        )
        timeout_rec = {
            "ts": now_ms,
            "module": card_name,
            "status": "warning",
            "title": f"任务「{slot.descriptor.display_name}」软抢占撤回超时告警",
            "desc": (
                f"收到高大档位软抢占信号后耗时 {withdrawal_ms / 1000.0:.1f}s "
                f"才退回干净主界面（超出 {budget_label} 预算）"
            ),
            "waitReason": "",
            "errorReason": "PREEMPT_WITHDRAWAL_TIMEOUT",
            "meta": {
                "taskId": slot.descriptor.task_id,
                "withdrawalMs": withdrawal_ms,
                "timeoutMs": effective_budget_ms,
            },
        }
        preemption_timeouts_sink.append(timeout_rec)

    raw_ev = outcome.event
    if raw_ev is None:
        if timeout_rec is not None:
            return timeout_rec
        if outcome.status is TaskOutcomeStatus.DEGRADED:
            deg_reason = (
                outcome.error_reason or slot.degraded_reason or "子任务可恢复异常"
            )
            deg_meta: dict[str, Any] = {
                "faultCode": "TASK_RECOVERABLE_DEGRADED",
                "taskId": slot.descriptor.task_id,
            }
            if outcome.snapshot_path:
                deg_meta["snapshotPath"] = outcome.snapshot_path
            return {
                "ts": now_ms,
                "module": card_name,
                "status": "warning",
                "title": f"任务「{slot.descriptor.display_name}」发生可恢复异常，已在当前会话局部降级",
                "desc": deg_reason,
                "waitReason": "",
                "errorReason": deg_reason,
                "meta": deg_meta,
            }
        return None
    if (
        timeout_rec is None
        and not outcome.made_progress
        and outcome.status not in (TaskOutcomeStatus.DEGRADED,)
    ):
        # 纯空扫/无实质动作不发噪音事件（异常告警除外）
        st_val = (
            raw_ev.status
            if isinstance(raw_ev, TaskEventContribution)
            else str(raw_ev.get("status") or "info")
        )
        if st_val not in ("warning", "error"):
            return None

    normalized: dict[str, Any] | None = None
    if isinstance(raw_ev, TaskEventContribution):
        normalized = {
            "ts": now_ms,
            "module": raw_ev.module or card_name,
            "status": raw_ev.status or "success",
            "title": raw_ev.title,
            "desc": raw_ev.desc,
            "waitReason": raw_ev.wait_reason,
            "errorReason": raw_ev.error_reason,
            "meta": {"taskId": slot.descriptor.task_id, **dict(raw_ev.meta)},
        }
    elif isinstance(raw_ev, Mapping):
        normalized = {
            "ts": now_ms,
            "module": str(raw_ev.get("module") or card_name),
            "status": str(raw_ev.get("status") or "success"),
            "title": str(raw_ev.get("title") or ""),
            "desc": str(raw_ev.get("desc") or ""),
            "waitReason": str(
                raw_ev.get("waitReason") or raw_ev.get("wait_reason") or ""
            ),
            "errorReason": str(
                raw_ev.get("errorReason") or raw_ev.get("error_reason") or ""
            ),
            "meta": {
                "taskId": slot.descriptor.task_id,
                **dict(raw_ev.get("meta") or {}),
            },
        }

    if normalized is not None and timeout_rec is not None:
        base_desc = str(normalized.get("desc") or "").strip()
        merged_desc = (
            f"{timeout_rec['desc']} · {base_desc}" if base_desc else timeout_rec["desc"]
        )
        normalized["status"] = "warning"
        normalized["title"] = timeout_rec["title"]
        normalized["desc"] = merged_desc
        normalized["errorReason"] = "PREEMPT_WITHDRAWAL_TIMEOUT"
        normalized["meta"] = {
            **dict(normalized.get("meta") or {}),
            "withdrawalMs": withdrawal_ms,
        }
    if normalized is not None and outcome.snapshot_path:
        existing_meta = dict(normalized.get("meta") or {})
        existing_meta.setdefault("snapshotPath", outcome.snapshot_path)
        normalized["meta"] = existing_meta
    return normalized


__all__ = [
    "PREEMPT_WITHDRAWAL_TIMEOUT_MS",
    "TaskRuntimeView",
    "TaskStepRecord",
    "build_scheduler_snapshot_payload",
    "build_task_runtime_view",
    "detect_changed_task_targets",
    "normalize_task_event",
]
