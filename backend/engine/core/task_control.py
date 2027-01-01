"""单任务暂停/解除降级目标解析与纯只读静态调度快照构建（ADR-0014 / ADR-0027）。

彻底清零按具体玩法模块名/任务名硬编码的开关表、资格表与静态目录副本：
所有停机态静态调度快照、模拟引擎与接口兜底均直接复用 `ModuleRegistry` 中各自治任务单元的
纯只读 `evaluate_eligibility(EligibilityView)` 方法，与运行期调度器共享唯一真值源。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from backend.engine.core.contracts import (
    EligibilityView,
    FinishScope,
    PriorityTier,
    SuspendedReason,
    TaskDescriptor,
    TaskRole,
    TaskState,
    WaitingReason,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.core.scheduler import resolve_configured_task_priorities
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.scheduling_projector import (
    SchedulingProjection,
    project_scheduling_config,
)

_DEFAULT_TASK_REGISTRY: ModuleRegistry | None = None


def _safe_dict(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def _get_default_task_registry() -> ModuleRegistry:
    global _DEFAULT_TASK_REGISTRY
    if _DEFAULT_TASK_REGISTRY is None:
        _DEFAULT_TASK_REGISTRY = build_default_module_registry()
    return _DEFAULT_TASK_REGISTRY


def resolve_effective_task_registry(registry: ModuleRegistry | None) -> ModuleRegistry:
    """返回调用方显式注册表；未传入时直接复用默认已注册自治模块注册表（零静态副本）。"""
    if registry is not None:
        return registry
    return _get_default_task_registry()


def resolve_pause_target(
    registry: ModuleRegistry | None, target_id: str
) -> tuple[str, tuple[TaskDescriptor, ...]]:
    """解析单任务暂停/恢复目标（同优先级折叠分组联动；严禁暂停 bootstrap 任务）。"""
    clean_target = str(target_id or "").strip()
    if not clean_target:
        raise ValueError("target_id 不能为空")

    eff_reg = resolve_effective_task_registry(registry)
    direct_task = eff_reg.get_task(clean_target)
    if direct_task is not None and direct_task.role is TaskRole.BOOTSTRAP:
        raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

    group_tasks = eff_reg.tasks_for_priority_group(clean_target)
    canonical_key = clean_target
    if not group_tasks and direct_task is not None and direct_task.priority_group:
        sibling_group = eff_reg.tasks_for_priority_group(direct_task.priority_group)
        if len(sibling_group) > 1:
            group_tasks = sibling_group
            canonical_key = direct_task.priority_group

    if group_tasks:
        matched = group_tasks
        canonical_key = matched[0].priority_group or canonical_key
    elif direct_task is not None:
        matched = (direct_task,)
        canonical_key = direct_task.priority_group or direct_task.task_id
    else:
        raise ValueError(f"未知的调度任务或优先级分组: {clean_target!r}")

    if any(t.role is TaskRole.BOOTSTRAP for t in matched):
        raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

    return canonical_key, matched


class TaskControlConflictError(RuntimeError):
    """任务控制操作与当前运行状态冲突（如角色未启动/手动暂停、目标任务已暂停或正在运行），供路由映射 HTTP 409。"""


def resolve_trigger_task_target(
    registry: ModuleRegistry | None, task_id: str
) -> TaskDescriptor:
    """解析单任务一键直接启动目标（仅接受精确常态任务 task_id，禁止直接启动 bootstrap 任务）。"""
    clean_target = str(task_id or "").strip()
    if not clean_target:
        raise ValueError("task_id 不能为空")

    eff_reg = resolve_effective_task_registry(registry)
    direct_task = eff_reg.get_task(clean_target)
    if direct_task is None:
        raise ValueError(f"未知的调度任务: {clean_target!r}")
    if direct_task.role is TaskRole.BOOTSTRAP:
        raise ValueError(f"前置建账任务（bootstrap）不支持单独直接启动: {clean_target!r}")
    return direct_task


def resolve_clear_degradation_target(
    registry: ModuleRegistry | None, task_id: str
) -> tuple[str, tuple[TaskDescriptor, ...]]:
    """解析解除任务降级目标（支持精确子任务、分组一键解除及 bootstrap 任务）。"""
    clean_target = str(task_id or "").strip()
    if not clean_target:
        raise ValueError("task_id 不能为空")

    eff_reg = resolve_effective_task_registry(registry)
    direct_task = eff_reg.get_task(clean_target)
    if direct_task is not None:
        return clean_target, (direct_task,)

    group_tasks = eff_reg.tasks_for_priority_group(clean_target)
    if group_tasks:
        return clean_target, group_tasks

    raise ValueError(f"未知的调度任务或分组: {clean_target!r}")


def apply_paused_target_mutation(
    current_paused: Iterable[str],
    registry: ModuleRegistry | None,
    target_id: str,
    paused: bool,
) -> tuple[str, tuple[str, ...], list[str]]:
    """计算持久化 `paused_tasks_json` 集合变更，返回 `(canonical_key, affected_task_ids, next_paused_list)`。"""
    canonical_key, matched = resolve_pause_target(registry, target_id)
    affected_ids = tuple(t.task_id for t in matched)
    affected_set = set(affected_ids)

    next_set = {str(x).strip() for x in current_paused if str(x).strip()}
    if paused:
        for tid in affected_set:
            if tid != canonical_key:
                next_set.discard(tid)
        next_set.add(canonical_key)
    else:
        next_set.discard(canonical_key)
        for tid in affected_set:
            next_set.discard(tid)

    return canonical_key, affected_ids, sorted(next_set)


def build_static_scheduler_snapshot(
    *,
    desired_config: Mapping[str, Any] | None,
    daily_ledger: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
    now_ms: int,
    queue_state: str = "idle",
    registry: ModuleRegistry | None = None,
    projection: SchedulingProjection | None = None,
    pending_redeem_codes: Iterable[Mapping[str, Any]] = (),
    next_wake_at_ms: int | None = None,
    next_wake_kind: str | None = None,
    running_task_id: str | None = None,
    degraded_reasons: Mapping[str, str] | None = None,
    demand_table: ModuleDemandTable | None = None,
    manual_triggered_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """纯只读同步构造 `evt-state.scheduler` 载荷（直接复用已注册自治任务的 `evaluate_eligibility`）。"""
    eff_reg = resolve_effective_task_registry(registry)
    cfg_dict = dict(_safe_dict(desired_config))
    resolved_projection = (
        projection
        if projection is not None
        else project_scheduling_config(cfg_dict, module_registry=eff_reg)
    )
    cfg_priorities = resolve_configured_task_priorities(
        eff_reg,
        cfg_dict,
        resolved_projection,
    )
    daily = dict(_safe_dict(daily_ledger))
    rt = dict(_safe_dict(runtime_state))
    ts = int(now_ms)
    day_key = format_shanghai_day(ts)

    mod_states_raw = daily.get("moduleStates")
    mod_states = (
        {
            str(k): dict(v)
            for k, v in mod_states_raw.items()
            if isinstance(v, Mapping)
        }
        if isinstance(mod_states_raw, Mapping)
        else {}
    )
    mod_cds_raw = rt.get("moduleCooldowns")
    mod_cds = (
        {
            str(k): {str(ck): int(cv) for ck, cv in v.items() if cv is not None}
            for k, v in mod_cds_raw.items()
            if isinstance(v, Mapping)
        }
        if isinstance(mod_cds_raw, Mapping)
        else {}
    )
    elig_view = EligibilityView(
        account_id=0,
        day_key=day_key,
        now_ms=ts,
        desired_config=cfg_dict,
        projection=resolved_projection,
        daily_ledger=daily,
        runtime_state=rt,
        pending_redeem_codes=tuple(
            dict(c) for c in (pending_redeem_codes or ()) if isinstance(c, Mapping)
        ),
        module_daily_states=mod_states,
        module_cooldowns=mod_cds,
    )

    paused_set = {
        str(x).strip()
        for x in (rt.get("pausedTasks") or [])
        if str(x).strip()
    }
    deg_map = dict(degraded_reasons or {})
    manual_trigger_set = {
        str(x).strip() for x in (manual_triggered_ids or ()) if str(x).strip()
    }

    schedulable_entries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    bootstrap_entries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    running_display_name: str | None = None

    for reg_idx, unit in enumerate(eff_reg.all_task_units()):
        tdesc = unit.descriptor
        elig = unit.evaluate_eligibility(elig_view)
        if elig.status.value == "disabled":
            continue

        is_boot = tdesc.role is TaskRole.BOOTSTRAP
        is_paused = (not is_boot) and (
            tdesc.task_id in paused_set
            or (bool(tdesc.priority_group) and tdesc.priority_group in paused_set)
        )
        is_degraded = tdesc.task_id in deg_map
        is_running = (running_task_id is not None and running_task_id == tdesc.task_id)

        wake_at_ms = (
            elig.wake_at_ms
            if (elig.wake_at_ms is not None and elig.wake_at_ms > ts)
            else None
        )
        wait_summary = ""
        if is_running:
            state = TaskState.RUNNING.value
            reason = ""
            running_display_name = tdesc.display_name
        elif is_paused:
            state = TaskState.SUSPENDED.value
            reason = SuspendedReason.MANUAL_PAUSED.value
        elif is_degraded:
            state = TaskState.SUSPENDED.value
            reason = SuspendedReason.DEGRADED.value
            wait_summary = str(deg_map[tdesc.task_id] or "子任务局部降级")
        elif elig.status.value == "finished_daily":
            state = TaskState.FINISHED.value
            reason = FinishScope.DAILY.value
            wait_summary = elig.reason
        elif wake_at_ms is not None:
            state = TaskState.WAITING.value
            reason = WaitingReason.WAITING_SCHEDULE.value
            wait_summary = elig.reason
        elif elig.status.value == "finished_cycle":
            state = TaskState.FINISHED.value
            reason = FinishScope.CYCLE.value
            wait_summary = elig.reason
        else:
            state = TaskState.READY.value
            reason = ""

        if is_boot:
            item = {
                "taskId": tdesc.task_id,
                "displayName": tdesc.display_name,
                "state": state,
                "reason": reason,
                "waitSummary": wait_summary,
                "canPause": False,
                "canClearDegraded": is_degraded,
                "canTrigger": False,
                "manualTriggered": False,
            }
            bootstrap_entries.append(((tdesc.default_order, reg_idx, tdesc.task_id), item))
        else:
            cfg_p = cfg_priorities.get(tdesc.task_id)
            cfg_tier = (
                cfg_p.configured_tier
                if cfg_p is not None
                else (tdesc.default_tier or PriorityTier.P3)
            )
            intra_order = cfg_p.intra_tier_order if cfg_p is not None else (1, tdesc.default_order, 0)
            item = {
                "taskId": tdesc.task_id,
                "groupId": tdesc.priority_group or tdesc.task_id,
                "displayName": tdesc.display_name,
                "state": state,
                "reason": reason,
                "configuredTier": cfg_tier.value,
                "effectiveTier": cfg_tier.value,
                "waitSummary": wait_summary,
                "wakeAtMs": wake_at_ms,
                "canPause": True,
                "canClearDegraded": is_degraded,
                "canTrigger": True,
                "manualTriggered": tdesc.task_id in manual_trigger_set,
            }
            schedulable_entries.append(((cfg_tier.rank, 0, 1, intra_order, reg_idx, tdesc.task_id), item))

    schedulable_entries.sort(key=lambda pair: pair[0])
    bootstrap_entries.sort(key=lambda pair: pair[0])

    demand_table_snapshot = (
        demand_table.to_snapshot(
            projection=resolved_projection,
            paused_task_ids=paused_set,
            degraded_task_ids=deg_map.keys(),
            registry=eff_reg,
        )
        if demand_table is not None
        else []
    )
    return {
        "queueState": queue_state,
        "runningTaskId": running_task_id if running_display_name is not None else None,
        "runningDisplayName": running_display_name,
        "nextWakeAtMs": next_wake_at_ms,
        "nextWakeKind": next_wake_kind,
        "moduleDemandTable": demand_table_snapshot,
        "tasks": [item for _, item in schedulable_entries],
        "bootstrapTasks": [item for _, item in bootstrap_entries],
    }


__all__ = [
    "TaskControlConflictError",
    "apply_paused_target_mutation",
    "build_static_scheduler_snapshot",
    "resolve_clear_degradation_target",
    "resolve_effective_task_registry",
    "resolve_pause_target",
    "resolve_trigger_task_target",
]
