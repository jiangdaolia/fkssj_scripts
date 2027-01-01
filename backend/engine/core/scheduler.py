"""单核扁平化五态任务调度器 `TaskScheduler`、静态优先级解算与安全检查点协作软抢占（ADR-0014 / ADR-0025 / ADR-0027）。"""

from __future__ import annotations

import copy
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import (
    SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY,
    CycleContext,
)
from backend.engine.core.time_window import (
    current_city_war_window_end_ms,
    is_city_war_exclusive_active,
)
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    CycleLoopPolicy,
    EligibilityView,
    FactScope,
    FinishScope,
    GameplayModule,
    PriorityTier,
    SuspendedReason,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskPipelineReport,
    TaskRole,
    TaskState,
    WaitingReason,
)
from backend.engine.core.demand_table import (
    SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
    ModuleDemandTable,
)
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.core.fact_store import (
    FACT_HUD_BASIC_MATERIALS,
    FACT_HUD_TOP_BAR,
    FactStore,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.rewarded_ad_ledger import extract_external_jump_fault
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import OperationInterruptedError

logger = logging.getLogger(__name__)

PREEMPT_WITHDRAWAL_TIMEOUT_MS = 15_000

_TIER_KEYS: tuple[str, ...] = ("P0", "P1", "P2", "P3")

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
        from backend.engine.core.registry import build_default_module_registry

        eff_reg = build_default_module_registry()
    else:
        eff_reg = registry
    changed: set[str] = set()
    for tdesc in eff_reg.all_tasks():
        if not tdesc.watched_config_paths:
            continue
        for path in tdesc.watched_config_paths:
            if _get_nested_strict(prev_config, path) != _get_nested_strict(next_config, path):
                changed.add(tdesc.task_id)
                break
    return changed


@dataclass(frozen=True)
class ConfiguredTaskPriority:
    """单个可排档任务在当前期望配置下的基础优先档位与档内比较键。"""

    configured_tier: PriorityTier
    intra_tier_order: tuple[int, int, int]
    removed_from_demand_priority: bool = False


def resolve_configured_task_priorities(
    registry: ModuleRegistry,
    desired_config: Mapping[str, Any] | None,
    projection: SchedulingProjection | None = None,
) -> dict[str, ConfiguredTaskPriority]:
    """按 `basic.taskPriorities`（稀疏默认 `{}`）+ `demandPriority` 解算各常态任务基础档位与档内顺位。"""
    cfg = desired_config if isinstance(desired_config, Mapping) else {}
    basic = cfg.get("basic")
    raw_tp = basic.get("taskPriorities") if isinstance(basic, Mapping) else None
    tp_map: Mapping[str, Any] = raw_tp if isinstance(raw_tp, Mapping) else {}

    explicit_slots: dict[str, tuple[PriorityTier, int]] = {}
    for tier_name in _TIER_KEYS:
        entries = tp_map.get(tier_name)
        if not isinstance(entries, (list, tuple)):
            continue
        tier_enum = PriorityTier(tier_name)
        for idx, raw_entry in enumerate(entries):
            key = str(raw_entry or "").strip()
            if key and key not in explicit_slots:
                explicit_slots[key] = (tier_enum, idx)

    island = cfg.get("island")
    factory_cfg = island.get("factory") if isinstance(island, Mapping) else None
    raw_dp = factory_cfg.get("demandPriority") if isinstance(factory_cfg, Mapping) else None
    has_explicit_dp = isinstance(raw_dp, (list, tuple))
    explicit_dp_list: list[str] = (
        [str(x).strip() for x in raw_dp if str(x).strip()] if has_explicit_dp else []
    )
    active_dp: tuple[str, ...] = (
        projection.factory.active_demand_priority
        if projection is not None
        else tuple(explicit_dp_list)
    )

    resolved: dict[str, ConfiguredTaskPriority] = {}
    for tdesc in registry.schedulable_tasks():
        assert tdesc.default_tier is not None
        slot = explicit_slots.get(tdesc.priority_group) or explicit_slots.get(tdesc.task_id)
        if slot is not None:
            tier_val, slot_idx = slot
            resolved[tdesc.task_id] = ConfiguredTaskPriority(
                configured_tier=tier_val,
                intra_tier_order=(0, slot_idx, tdesc.default_order),
            )
            continue

        if tdesc.role is TaskRole.CONSUMER and tdesc.demand_source:
            ds = tdesc.demand_source
            if has_explicit_dp and ds not in explicit_dp_list:
                resolved[tdesc.task_id] = ConfiguredTaskPriority(
                    configured_tier=PriorityTier.P2,
                    intra_tier_order=(2, 10_000 + tdesc.default_order, 0),
                    removed_from_demand_priority=True,
                )
                continue
            if ds in active_dp:
                dp_idx = active_dp.index(ds)
                resolved[tdesc.task_id] = ConfiguredTaskPriority(
                    configured_tier=tdesc.default_tier,
                    intra_tier_order=(1, dp_idx, tdesc.default_order),
                )
                continue
            if has_explicit_dp and ds in explicit_dp_list:
                dp_idx = explicit_dp_list.index(ds)
                resolved[tdesc.task_id] = ConfiguredTaskPriority(
                    configured_tier=tdesc.default_tier,
                    intra_tier_order=(1, dp_idx, tdesc.default_order),
                )
                continue

        bucket = (
            2
            if (
                tdesc.idle_fill_before_quiescence
                or tdesc.role is TaskRole.GATHERER
                or tdesc.tail_in_tier
            )
            else 1
        )
        resolved[tdesc.task_id] = ConfiguredTaskPriority(
            configured_tier=tdesc.default_tier,
            intra_tier_order=(bucket, tdesc.default_order, 0),
        )
    return resolved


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
            "configuredTier": self.configured_tier.value if self.configured_tier else None,
            "effectiveTier": self.effective_tier.value if self.effective_tier else None,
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


@dataclass
class _TaskSlot:
    descriptor: TaskDescriptor
    reg_order: int
    manual_paused: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    degraded_day_key: str = ""
    finish_scope: FinishScope | None = None
    finished_day_key: str = ""
    wake_at_ms: int | None = None
    persistent_schedule: bool = True
    wait_summary: str = ""
    waiting_fact_blocked: bool = False
    fact_wait_summary: str = ""
    fact_block_reasons: dict[str, str] = field(default_factory=dict)
    preempted: bool = False
    resume_context: dict[str, Any] = field(default_factory=dict)
    ready_since_ms: int = 0
    ready_seq: int = 0
    is_running: bool = False
    running_started_at_ms: int | None = None
    dwell_started_at_ms: int | None = None
    preempt_requested_at_ms: int | None = None
    force_exit_running: bool = False
    remove_after_running: bool = False
    manual_trigger_pending: bool = False


class TaskScheduler:
    """单核扁平化五态任务调度器（正交事实存储 + 静态配置优先级 + 被动模块需求表 + 六阶段执行器）。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        ledger: Any = None,
        demand_table: ModuleDemandTable | None = None,
        fact_store: FactStore | None = None,
        executor: TaskPipelineExecutor | None = None,
        clock_fn: Callable[[], int] | None = None,
        preempt_timeout_ms: int = PREEMPT_WITHDRAWAL_TIMEOUT_MS,
        observe_hud_on_ledger_fresh: bool = False,
        cycle_loop_policy: CycleLoopPolicy | None = None,
        rewarded_ad_ledger: Any = None,
        group_wakeup_resolver: Callable[[str, CycleContext, int], tuple[int, str] | None] | None = None,
    ) -> None:
        self._registry = registry
        self._ledger: Any = None
        self._demand_table: ModuleDemandTable | None = demand_table
        self._rewarded_ad_ledger: Any = rewarded_ad_ledger
        self._group_wakeup_resolver = group_wakeup_resolver
        self._fact_store: FactStore = (
            fact_store
            if fact_store is not None
            else FactStore(
                clock_fn=clock_fn,
                providers=registry.fact_providers(),
            )
        )
        self._executor: TaskPipelineExecutor = (
            executor
            if executor is not None
            else TaskPipelineExecutor(
                config=TaskPipelineConfig(record_degradation_on_safety=False)
            )
        )
        self._clock_fn = clock_fn
        self._preempt_timeout_ms = max(1, int(preempt_timeout_ms))
        self._observe_hud_on_ledger_fresh = bool(observe_hud_on_ledger_fresh)
        self._cycle_loop_policy = cycle_loop_policy

        self._slots: dict[str, _TaskSlot] = {}
        self._paused_targets: set[str] = set()
        self._configured_priorities: dict[str, ConfiguredTaskPriority] = {}
        self._last_desired_config: Mapping[str, Any] | None = None
        self._last_projection: SchedulingProjection | None = None
        self._last_degradation: Any = None
        self._ready_counter: int = 0
        self._current_day_key: str = ""
        self._baseline_observed: bool = False
        self._preemption_timeouts: list[dict[str, Any]] = []
        self._armed_post_triggers: set[str] = set()
        self._completed_groups_this_wave: set[str] = set()
        self._group_had_completed_this_wave: set[str] = set()
        self._group_had_degraded_this_wave: set[str] = set()
        self._manual_trigger_queue: list[str] = []
        if ledger is not None:
            self.bind_ledger(ledger)

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    @property
    def ledger(self) -> Any:
        return self._ledger

    @property
    def demand_table(self) -> ModuleDemandTable | None:
        return self._demand_table

    def bind_demand_table(self, demand_table: ModuleDemandTable | None) -> None:
        self._demand_table = demand_table

    def _resolve_demand_table(
        self, ctx: CycleContext | None = None
    ) -> ModuleDemandTable | None:
        if self._demand_table is not None:
            return self._demand_table
        if ctx is not None and ctx.demand_table is not None:
            return ctx.demand_table
        return None

    def _sync_demand_table_to_context(self, ctx: CycleContext) -> ModuleDemandTable:
        dt = self._resolve_demand_table(ctx)
        if dt is None:
            dt = ModuleDemandTable(
                registry=self._registry,
                epoch=ctx.epoch,
                day_key=ctx.day_key,
            )
        if self._demand_table is None:
            self._demand_table = dt
        if ctx.demand_table is None:
            ctx.demand_table = dt
        ctx.set_output(
            SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
            tuple(sorted(self._paused_targets)),
        )
        return dt

    @property
    def fact_store(self) -> FactStore:
        return self._fact_store

    @property
    def executor(self) -> TaskPipelineExecutor:
        return self._executor

    @property
    def cycle_loop_policy(self) -> CycleLoopPolicy | None:
        return self._cycle_loop_policy

    @property
    def rewarded_ad_ledger(self) -> Any:
        return self._rewarded_ad_ledger

    def bind_rewarded_ad_ledger(self, rewarded_ad_ledger: Any) -> None:
        self._rewarded_ad_ledger = rewarded_ad_ledger

    def bind_group_wakeup_resolver(
        self,
        resolver: Callable[[str, CycleContext, int], tuple[int, str] | None] | None,
    ) -> None:
        self._group_wakeup_resolver = resolver

    def begin_wave(self) -> None:
        """新波次排空开始前重置本波次独立循环组完成记录。"""
        self._completed_groups_this_wave.clear()
        self._group_had_completed_this_wave.clear()
        self._group_had_degraded_this_wave.clear()

    def _is_independent_loop_mode(self) -> bool:
        return bool(
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.independent_module_loops
        )

    def _is_unarmed_post_trigger(self, task_id: str) -> bool:
        return bool(
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(task_id)
            and task_id not in self._armed_post_triggers
        )

    def _is_group_completed_this_wave(self, task_id: str) -> bool:
        if not self._is_independent_loop_mode() or not self._completed_groups_this_wave:
            return False
        assert self._cycle_loop_policy is not None
        gid = self._cycle_loop_policy.group_for_task(task_id)
        return gid is not None and gid in self._completed_groups_this_wave

    def _sync_policy_to_context(self, ctx: CycleContext) -> None:
        policy = self._cycle_loop_policy
        if policy is not None and hasattr(ctx, "gather_trigger_ratio_threshold"):
            ctx.gather_trigger_ratio_threshold = policy.gather_trigger_ratio_threshold

    def bind_fact_store(self, fact_store: FactStore) -> None:
        self._fact_store = fact_store

    def bind_ledger(self, ledger: Any) -> None:
        self._ledger = ledger

    @property
    def preemption_timeouts(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._preemption_timeouts)

    def _now_ms(self, ctx: CycleContext | None = None) -> int:
        if self._clock_fn is not None:
            return int(self._clock_fn())
        if ctx is not None:
            return ctx.now_ms()
        return int(time.time() * 1000)

    def _next_ready_seq(self) -> int:
        self._ready_counter += 1
        return self._ready_counter

    def _derive_slot_state(self, slot: _TaskSlot, now_ms: int) -> tuple[TaskState, str]:
        if slot.is_running:
            return TaskState.RUNNING, ""
        if slot.manual_paused:
            return TaskState.SUSPENDED, SuspendedReason.MANUAL_PAUSED.value
        if slot.degraded:
            return TaskState.SUSPENDED, SuspendedReason.DEGRADED.value
        if slot.finish_scope is FinishScope.DAILY:
            return TaskState.FINISHED, FinishScope.DAILY.value
        if slot.wake_at_ms is not None and (
            slot.wake_at_ms > now_ms
            or self._is_group_completed_this_wave(slot.descriptor.task_id)
        ):
            return TaskState.WAITING, WaitingReason.WAITING_SCHEDULE.value
        if slot.waiting_fact_blocked:
            return TaskState.WAITING, WaitingReason.WAITING_FACT.value
        if slot.finish_scope is FinishScope.CYCLE:
            return TaskState.FINISHED, FinishScope.CYCLE.value
        return TaskState.READY, ("preempted" if slot.preempted else "")

    def _activate_due_schedules(self, now_ms: int) -> None:
        for slot in self._slots.values():
            if self._is_group_completed_this_wave(slot.descriptor.task_id):
                continue
            if slot.wake_at_ms is not None and slot.wake_at_ms <= now_ms:
                slot.wake_at_ms = None
                slot.persistent_schedule = True
                slot.wait_summary = ""
                if slot.finish_scope is FinishScope.CYCLE:
                    slot.finish_scope = None
                for prov in slot.descriptor.provides_facts:
                    if prov.scope is FactScope.WAVE:
                        self._fact_store.invalidate_fact(prov.fact_key)
                st, _ = self._derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = self._next_ready_seq()

    def _is_target_paused(self, tdesc: TaskDescriptor) -> bool:
        if tdesc.role is TaskRole.BOOTSTRAP:
            return False
        return (
            tdesc.task_id in self._paused_targets
            or (bool(tdesc.priority_group) and tdesc.priority_group in self._paused_targets)
        )

    def _configured_tier_for_slot(self, slot: _TaskSlot) -> PriorityTier | None:
        """返回槽位的静态配置优先档位（废除跨模块动态优先级继承，ADR-0027）。"""
        tdesc = slot.descriptor
        if tdesc.role is TaskRole.BOOTSTRAP:
            return None
        cfg_prio = self._configured_priorities.get(tdesc.task_id)
        if cfg_prio is not None:
            return cfg_prio.configured_tier
        return tdesc.default_tier or PriorityTier.P3

    def get_configured_tier(self, task_id: str) -> PriorityTier:
        """返回任意已注册任务在当前期望配置下的基础优先档位。"""
        slot = self._slots.get(task_id)
        if slot is None or slot.manual_paused or slot.degraded:
            return PriorityTier.P3
        cfg_prio = self._configured_priorities.get(task_id)
        if cfg_prio is not None:
            return cfg_prio.configured_tier
        return slot.descriptor.default_tier or PriorityTier.P3

    def _has_custom_task_priorities(self) -> bool:
        """判定 `basic.taskPriorities` 是否存在用户显式配置的非空档位列表。"""
        cfg = self._last_desired_config
        if not isinstance(cfg, Mapping):
            return False
        basic = cfg.get("basic")
        raw_tp = basic.get("taskPriorities") if isinstance(basic, Mapping) else None
        if not isinstance(raw_tp, Mapping):
            return False
        for tier_name in _TIER_KEYS:
            entries = raw_tp.get(tier_name)
            if isinstance(entries, (list, tuple)) and any(str(x or "").strip() for x in entries):
                return True
        return False

    def _should_use_stage_order(self) -> bool:
        """仅当策略声明了阶段顺序且用户未定制 `basic.taskPriorities` 时沿用默认阶段序；定制后撞车严格按优先级插队。"""
        policy = self._cycle_loop_policy
        return (
            policy is not None
            and policy.has_stage_order()
            and not self._has_custom_task_priorities()
        )

    def _module_highest_priority_rank(self, module_id: str) -> int | None:
        """返回指定模块下所有非 BOOTSTRAP 活跃任务的最高静态配置优先级 rank（数值越小优先级越高）。"""
        best_rank: int | None = None
        for slot in self._slots.values():
            tdesc = slot.descriptor
            if tdesc.role is TaskRole.BOOTSTRAP:
                continue
            mod = self._registry.module_for_task(tdesc.task_id)
            if mod is None or mod.descriptor.module_id != module_id:
                continue
            cfg_tier = self._configured_tier_for_slot(slot)
            if cfg_tier is None:
                continue
            if best_rank is None or cfg_tier.rank < best_rank:
                best_rank = cfg_tier.rank
        return best_rank

    def _dispatch_sort_key(self, slot: _TaskSlot) -> tuple[Any, ...]:
        tdesc = slot.descriptor
        preempt_flag = 0 if slot.preempted else 1
        cfg_prio = self._configured_priorities.get(tdesc.task_id)
        intra_cfg = (
            cfg_prio.intra_tier_order
            if cfg_prio is not None
            else (1, tdesc.default_order, 0)
        )
        cfg_tier = self._configured_tier_for_slot(slot)
        assert cfg_tier is not None

        if self._should_use_stage_order():
            policy = self._cycle_loop_policy
            assert policy is not None
            pos = policy.task_stage_position(tdesc.task_id)
            if pos is not None:
                stage_idx, intra_idx = pos
                return (
                    1,
                    stage_idx,
                    (0, intra_idx, 0),
                    preempt_flag,
                    slot.ready_since_ms,
                    tdesc.task_id,
                )

            # 非三模块默认阶段任务：若配置优先级为 P0/P1 则直接插队至三模块前；否则在阶段后按优先级（含激励广告波次轮转）排序
            if cfg_tier.rank <= PriorityTier.P1.rank:
                return (
                    0,
                    cfg_tier.rank,
                    intra_cfg,
                    preempt_flag,
                    slot.ready_since_ms,
                    tdesc.task_id,
                )

            stage_idx = len(policy.ordered_task_stages)
            ad_ledger = self._rewarded_ad_ledger
            if (
                ad_ledger is not None
                and hasattr(ad_ledger, "task_order")
                and tdesc.task_id in ad_ledger.task_order
                and (
                    getattr(ad_ledger, "rotation_offset", 0) > 0
                    or getattr(ad_ledger, "has_rotation_yield", False)
                )
                and (
                    not hasattr(ad_ledger, "effective_max_per_wake")
                    or ad_ledger.effective_max_per_wake(self._last_desired_config) > 0
                )
            ):
                stage_tie: tuple[Any, ...] = (
                    cfg_tier.rank,
                    intra_cfg[0],
                    int(ad_ledger.rotation_rank(tdesc.task_id)),
                    slot.reg_order,
                )
            else:
                stage_tie = (
                    cfg_tier.rank,
                    intra_cfg[0],
                    intra_cfg[1],
                    intra_cfg[2],
                    slot.reg_order,
                )
            return (
                1,
                stage_idx,
                stage_tie,
                preempt_flag,
                slot.ready_since_ms,
                tdesc.task_id,
            )

        ad_ledger = self._rewarded_ad_ledger
        if (
            ad_ledger is not None
            and hasattr(ad_ledger, "task_order")
            and tdesc.task_id in ad_ledger.task_order
            and (
                getattr(ad_ledger, "rotation_offset", 0) > 0
                or getattr(ad_ledger, "has_rotation_yield", False)
            )
            and (
                not hasattr(ad_ledger, "effective_max_per_wake")
                or ad_ledger.effective_max_per_wake(self._last_desired_config) > 0
            )
        ):
            # 同档内跨波次公平轮转（兼容稀疏与非稀疏 basic.taskPriorities，绝不破坏用户跨档调优）
            same_tier_peers: list[tuple[str, tuple[int, int, int]]] = []
            for peer_slot in self._slots.values():
                peer_tid = peer_slot.descriptor.task_id
                if peer_tid not in ad_ledger.task_order:
                    continue
                peer_prio = self._configured_priorities.get(peer_tid)
                peer_tier = (
                    peer_prio.configured_tier
                    if peer_prio is not None
                    else (peer_slot.descriptor.default_tier or PriorityTier.P3)
                )
                if peer_tier is not cfg_tier:
                    continue
                peer_intra = (
                    peer_prio.intra_tier_order
                    if peer_prio is not None
                    else (1, peer_slot.descriptor.default_order, 0)
                )
                same_tier_peers.append((peer_tid, peer_intra))
            if len(same_tier_peers) > 1:
                ordered_slot_keys = sorted(p_intra for _, p_intra in same_tier_peers)
                rotated_ids = sorted(
                    (p_tid for p_tid, _ in same_tier_peers),
                    key=lambda tid: int(ad_ledger.rotation_rank(tid)),
                )
                intra_cfg = ordered_slot_keys[rotated_ids.index(tdesc.task_id)]

        return (
            cfg_tier.rank,
            0,
            preempt_flag,
            intra_cfg,
            slot.ready_since_ms,
            tdesc.task_id,
        )

    def _task_providers_for_fact(self, fact_key: str) -> list[TaskDescriptor]:
        clean_key = str(fact_key or "").strip()
        providers = [
            t
            for t in self._registry.all_tasks()
            if any(p.fact_key == clean_key for p in t.provides_facts)
        ]
        providers.sort(
            key=lambda t: (
                0 if t.role is TaskRole.BOOTSTRAP else 1,
                t.default_order,
                t.task_id,
            )
        )
        return providers

    def _task_provider_status_for_fact(
        self,
        fact_key: str,
        now_ms: int,
    ) -> tuple[bool, str]:
        providers = self._task_providers_for_fact(fact_key)
        if not providers:
            return False, "fact_provider_unavailable"
        last_reason = "fact_provider_disabled"
        for p_desc in providers:
            p_slot = self._slots.get(p_desc.task_id)
            if p_slot is None:
                last_reason = "fact_provider_disabled"
                continue
            if p_slot.degraded:
                last_reason = "fact_provider_degraded"
                continue
            if p_slot.manual_paused:
                last_reason = "fact_provider_paused"
                continue
            st, _rsn = self._derive_slot_state(p_slot, now_ms)
            if st is TaskState.READY or p_slot.is_running:
                return True, ""
            if st is TaskState.FINISHED:
                last_reason = "fact_not_produced"
            elif st is TaskState.WAITING:
                last_reason = "fact_provider_waiting"
        return False, last_reason

    def _sync_fact_dependencies(self, now_ms: int) -> None:
        """同步各任务对声明式前置事实硬依赖的阻塞/解锁状态（软依赖绝不阻塞）。"""
        day_key = format_shanghai_day(now_ms)
        reason_labels = {
            "fact_provider_disabled": "提供者未开启",
            "fact_provider_degraded": "提供者已降级",
            "fact_provider_paused": "提供者已暂停",
            "fact_provider_waiting": "提供者等待中",
            "fact_not_produced": "提供者未产出该事实",
            "fact_provider_unavailable": "无可用提供者",
            "fact_dependency_cycle": "前置事实循环依赖",
        }
        for slot in self._slots.values():
            tdesc = slot.descriptor
            if not tdesc.requires_facts:
                if slot.waiting_fact_blocked:
                    slot.waiting_fact_blocked = False
                    slot.fact_block_reasons.clear()
                    slot.fact_wait_summary = ""
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if slot.finish_scope is not None:
                slot.waiting_fact_blocked = False
                slot.fact_block_reasons.clear()
                slot.fact_wait_summary = ""
                continue
            check = self._fact_store.check_requirements(
                tdesc.requires_facts,
                now_ms=now_ms,
                day_key=day_key,
                task_provider_status_fn=lambda fk: self._task_provider_status_for_fact(fk, now_ms),
            )
            if check.is_hard_blocked:
                slot.waiting_fact_blocked = True
                slot.fact_block_reasons = dict(check.missing_hard_blocked)
                parts = [
                    f"{fk}（{reason_labels.get(rc, rc)}）"
                    for fk, rc in check.missing_hard_blocked.items()
                ]
                slot.fact_wait_summary = "等待前置事实：" + "、".join(parts)
            else:
                was_blocked = slot.waiting_fact_blocked
                slot.waiting_fact_blocked = False
                slot.fact_block_reasons.clear()
                slot.fact_wait_summary = ""
                if was_blocked:
                    st, _ = self._derive_slot_state(slot, now_ms)
                    if st is TaskState.READY:
                        slot.ready_since_ms = now_ms
                        slot.ready_seq = self._next_ready_seq()

    def _resolve_fact_prerequisite_slot(
        self,
        slot: _TaskSlot,
        now_ms: int,
        visited: set[str] | None = None,
    ) -> _TaskSlot | None:
        """若任务存在缺失的前置事实且由当前 READY 任务提供，按拓扑闭包返回最先需执行的前置提供者槽位。"""
        tdesc = slot.descriptor
        if not tdesc.requires_facts:
            return None
        day_key = format_shanghai_day(now_ms)
        seen = set(visited or ())
        seen.add(tdesc.task_id)

        for req in tdesc.requires_facts:
            if self._fact_store.is_fresh(req.fact_key, now_ms=now_ms, day_key=day_key):
                continue
            # 若存在可用的内置 FactProvider，优先由内置零点击提供者直接补齐，无需调度独立任务
            provs = self._fact_store.providers_for_fact(req.fact_key)
            if any(not self._fact_store.is_provider_unavailable(p.provider_id) for p in provs):
                continue
            for p_desc in self._task_providers_for_fact(req.fact_key):
                # 软依赖仅在提供者是 READY 的 bootstrap 任务时顺带前置执行；否则直接放行下游按默认继续
                if not req.hard and p_desc.role is not TaskRole.BOOTSTRAP:
                    continue
                if (
                    not req.hard
                    and self._cycle_loop_policy is not None
                    and self._cycle_loop_policy.has_stage_order()
                    and self._cycle_loop_policy.strict_stage_soft_facts
                ):
                    slot_pos = self._cycle_loop_policy.task_stage_position(tdesc.task_id)
                    prov_pos = self._cycle_loop_policy.task_stage_position(p_desc.task_id)
                    if slot_pos is not None and prov_pos is not None:
                        if self._should_use_stage_order():
                            if prov_pos[0] > slot_pos[0]:
                                continue
                        else:
                            slot_mod = self._registry.module_for_task(tdesc.task_id)
                            prov_mod = self._registry.module_for_task(p_desc.task_id)
                            if (
                                slot_mod is not None
                                and prov_mod is not None
                                and slot_mod.descriptor.module_id != prov_mod.descriptor.module_id
                            ):
                                slot_tier = self._configured_tier_for_slot(slot)
                                prov_rank = self._module_highest_priority_rank(
                                    prov_mod.descriptor.module_id
                                )
                                if (
                                    slot_tier is not None
                                    and prov_rank is not None
                                    and prov_rank > slot_tier.rank
                                ):
                                    continue
                if p_desc.task_id in seen:
                    continue
                p_slot = self._slots.get(p_desc.task_id)
                if p_slot is None or p_slot.manual_paused or p_slot.degraded or p_slot.is_running:
                    continue
                st, _ = self._derive_slot_state(p_slot, now_ms)
                if st is TaskState.READY:
                    deeper = self._resolve_fact_prerequisite_slot(p_slot, now_ms, seen)
                    return deeper if deeper is not None else p_slot
        return None

    async def _evaluate_eligibility(
        self,
        module: GameplayModule,
        tdesc: TaskDescriptor,
        ctx: CycleContext,
    ) -> TaskEligibility:
        _ = module
        unit = self._registry.get_task_unit(tdesc.task_id)
        if unit is None:
            return TaskEligibility.disabled("unregistered_task_unit")
        raw_u = unit.evaluate_eligibility(EligibilityView.from_context(ctx))
        res_u = await raw_u if inspect.isawaitable(raw_u) else raw_u
        if isinstance(res_u, TaskEligibility):
            return res_u
        return TaskEligibility.runnable()

    async def hydrate(
        self,
        ctx: CycleContext,
        *,
        paused_targets: Iterable[str] | None = None,
    ) -> None:
        """会话冷启动或首次建队水合：仅将期望配置已启用的玩法纳入活跃队列。"""
        now_ms = self._now_ms(ctx)
        self._current_day_key = format_shanghai_day(now_ms)
        if paused_targets is not None:
            self._paused_targets = {
                str(t).strip() for t in paused_targets if str(t).strip()
            }
        if self._ledger is not None:
            ctx.ledger = self._ledger
        elif ctx.ledger is not None:
            self.bind_ledger(ctx.ledger)
        if ctx.fact_store is None:
            ctx.fact_store = self._fact_store
        elif self._fact_store is not ctx.fact_store and isinstance(ctx.fact_store, FactStore):
            self._fact_store = ctx.fact_store
        if self._rewarded_ad_ledger is not None:
            ctx.rewarded_ad_ledger = self._rewarded_ad_ledger
        elif ctx.rewarded_ad_ledger is not None:
            self._rewarded_ad_ledger = ctx.rewarded_ad_ledger
        self._sync_demand_table_to_context(ctx)

        self._last_desired_config = ctx.desired_config
        self._last_projection = ctx.projection
        self._last_degradation = ctx.degradation
        self._sync_policy_to_context(ctx)
        self._configured_priorities = resolve_configured_task_priorities(
            self._registry,
            ctx.desired_config,
            ctx.projection,
        )
        self._slots.clear()
        self._manual_trigger_queue.clear()
        await self.refresh_eligibility(ctx)

    async def refresh_eligibility(
        self,
        ctx: CycleContext,
        *,
        reactivate_cycle_ids: Iterable[str] = (),
    ) -> None:
        """同步期望配置与资格评估（支持热更新增删任务、当日配额扩容重激活与降级状态对齐）。"""
        now_ms = self._now_ms(ctx)
        day_key = format_shanghai_day(now_ms)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=now_ms, ctx=ctx)
        self._current_day_key = day_key

        self._last_desired_config = ctx.desired_config
        self._last_projection = ctx.projection
        self._last_degradation = ctx.degradation
        self._sync_policy_to_context(ctx)
        self._configured_priorities = resolve_configured_task_priorities(
            self._registry,
            ctx.desired_config,
            ctx.projection,
        )

        reactivate_set = {str(x).strip() for x in reactivate_cycle_ids if str(x).strip()}
        demand_table = self._resolve_demand_table(ctx)
        module_has_enabled: dict[str, bool] = {}

        for reg_idx, tdesc in enumerate(self._registry.all_tasks()):
            mod = self._registry.module_for_task(tdesc.task_id)
            if mod is None:
                continue
            mod_id = mod.descriptor.module_id
            if (
                self._cycle_loop_policy is not None
                and not self._cycle_loop_policy.is_task_allowed(
                    mod_id, tdesc.task_id
                )
            ):
                elig = TaskEligibility.disabled("cycle_loop_policy_excluded")
            else:
                elig = await self._evaluate_eligibility(mod, tdesc, ctx)
            existing = self._slots.get(tdesc.task_id)

            if elig.status is TaskEligibilityStatus.DISABLED:
                module_has_enabled.setdefault(mod_id, False)
                if demand_table is not None:
                    demand_table.clear_source(tdesc.task_id)
                self._discard_manual_trigger(tdesc.task_id)
                if existing is not None:
                    if existing.is_running:
                        existing.force_exit_running = True
                        existing.remove_after_running = True
                    else:
                        self._slots.pop(tdesc.task_id, None)
                continue

            module_has_enabled[mod_id] = True

            if existing is None:
                slot = _TaskSlot(
                    descriptor=tdesc,
                    reg_order=reg_idx,
                    manual_paused=self._is_target_paused(tdesc),
                    degraded=ctx.degradation.is_task_degraded(tdesc.task_id),
                    ready_since_ms=now_ms,
                    ready_seq=self._next_ready_seq(),
                )
                if slot.degraded:
                    drec = ctx.degradation.get_degraded_task(tdesc.task_id)
                    slot.degraded_reason = drec.reason if drec is not None else "任务局部降级"
                    slot.degraded_day_key = (
                        drec.day_key if (drec is not None and drec.day_key) else day_key
                    )
                if elig.status is TaskEligibilityStatus.FINISHED_DAILY:
                    slot.finish_scope = FinishScope.DAILY
                    slot.finished_day_key = day_key
                elif elig.status is TaskEligibilityStatus.FINISHED_CYCLE:
                    slot.finish_scope = FinishScope.CYCLE
                elif self._is_unarmed_post_trigger(tdesc.task_id):
                    slot.finish_scope = FinishScope.CYCLE
                elif (
                    elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
                    and elig.wake_at_ms is not None
                    and elig.wake_at_ms > now_ms
                ):
                    slot.wake_at_ms = elig.wake_at_ms
                    slot.persistent_schedule = elig.persistent_schedule
                    if elig.reason and not slot.wait_summary:
                        slot.wait_summary = elig.reason
                self._slots[tdesc.task_id] = slot
            else:
                existing.manual_paused = self._is_target_paused(tdesc)
                existing.degraded = ctx.degradation.is_task_degraded(tdesc.task_id)
                if self._is_unarmed_post_trigger(tdesc.task_id):
                    if existing.finish_scope is not FinishScope.DAILY:
                        existing.finish_scope = FinishScope.CYCLE
                        existing.wake_at_ms = None
                elif elig.status is TaskEligibilityStatus.RUNNABLE:
                    # 调大当日上限、新增兑换码或 watched_config_paths 变更使原本 finished/waiting_schedule 任务重新就绪
                    if existing.finish_scope is FinishScope.DAILY:
                        existing.finish_scope = None
                        existing.finished_day_key = ""
                        existing.ready_since_ms = now_ms
                        existing.ready_seq = self._next_ready_seq()
                    elif tdesc.task_id in reactivate_set:
                        reactivated_slot = False
                        if existing.finish_scope is FinishScope.CYCLE:
                            existing.finish_scope = None
                            reactivated_slot = True
                        if existing.wake_at_ms is not None:
                            existing.wake_at_ms = None
                            existing.persistent_schedule = True
                            existing.wait_summary = ""
                            reactivated_slot = True
                        if reactivated_slot:
                            existing.ready_since_ms = now_ms
                            existing.ready_seq = self._next_ready_seq()
                elif elig.status is TaskEligibilityStatus.FINISHED_DAILY:
                    existing.finish_scope = FinishScope.DAILY
                    existing.finished_day_key = day_key
                elif (
                    elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
                    and elig.wake_at_ms is not None
                    and elig.wake_at_ms > now_ms
                    and not existing.manual_trigger_pending
                ):
                    if tdesc.task_id in reactivate_set and existing.finish_scope is FinishScope.CYCLE:
                        existing.finish_scope = None
                    existing.wake_at_ms = elig.wake_at_ms
                    existing.persistent_schedule = elig.persistent_schedule
                    if elig.reason and not existing.wait_summary:
                        existing.wait_summary = elig.reason

        if demand_table is not None:
            for mod_id, has_enabled in module_has_enabled.items():
                if not has_enabled:
                    demand_table.clear_module(mod_id)
            for slot in self._slots.values():
                if slot.manual_paused or slot.degraded:
                    demand_table.clear_source(slot.descriptor.task_id)
            demand_table.prune_for_projection(ctx.projection)

        self._sync_fact_dependencies(now_ms)

    async def apply_config_update(
        self,
        ctx: CycleContext,
        *,
        desired_config: Mapping[str, Any] | None = None,
        projection: SchedulingProjection | None = None,
        changed_task_ids: Iterable[str] = (),
    ) -> None:
        """活跃排空期期望配置热更新：即时同步开关启停、当日配额扩容、finished(cycle) 参数变更重激活与优先级/预留重算。"""
        prev_cfg = ctx.desired_config if isinstance(ctx.desired_config, Mapping) else None
        auto_changed: set[str] = set()
        if desired_config is not None:
            auto_changed = detect_changed_task_targets(
                prev_cfg, desired_config, registry=self._registry
            )
            ctx.desired_config = copy.deepcopy(dict(desired_config))
        if projection is not None:
            ctx.projection = projection

        expanded_ids: set[str] = set()
        for raw_key in (*changed_task_ids, *auto_changed):
            key = str(raw_key or "").strip()
            if not key:
                continue
            expanded_ids.add(key)
            for t in self._registry.tasks_for_priority_group(key):
                expanded_ids.add(t.task_id)
            for t in self._registry.tasks_for_module(key):
                expanded_ids.add(t.task_id)

        for tid in sorted(expanded_ids):
            unit = self._registry.get_task_unit(tid)
            hook = getattr(unit, "on_config_changed", None) if unit is not None else None
            if callable(hook):
                res = hook(ctx)
                if inspect.isawaitable(res):
                    await res

        await self.refresh_eligibility(ctx, reactivate_cycle_ids=expanded_ids)

    def _apply_cross_day_reset(
        self,
        new_day_key: str,
        *,
        now_ms: int,
        ctx: CycleContext | None = None,
    ) -> None:
        self._fact_store.invalidate_for_day(new_day_key)
        ad_ledger = self._rewarded_ad_ledger or (
            ctx.rewarded_ad_ledger if ctx is not None else None
        )
        if ad_ledger is not None and callable(getattr(ad_ledger, "reset_for_day", None)):
            ad_ledger.reset_for_day(new_day_key)
        if ctx is not None:
            ctx.degradation.reset_for_day(new_day_key)
        demand_table = self._resolve_demand_table(ctx)
        if demand_table is not None:
            demand_table.clear_all()
            demand_table.ensure_day_key(new_day_key)
        for slot in self._slots.values():
            changed_to_ready = False
            if slot.finish_scope is FinishScope.DAILY and slot.finished_day_key != new_day_key:
                slot.finish_scope = None
                slot.finished_day_key = ""
                changed_to_ready = True
            if slot.degraded and slot.degraded_day_key != new_day_key:
                slot.degraded = False
                slot.degraded_reason = ""
                slot.degraded_day_key = ""
                changed_to_ready = True
            if changed_to_ready:
                st, _ = self._derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = self._next_ready_seq()

    def on_wake_tick(
        self,
        *,
        now_ms: int,
        is_regular_wake: bool,
        ctx: CycleContext | None = None,
    ) -> None:
        """休眠唤醒纯内存预处理：跨日 00:00 复位 ->（常规唤醒时）复位可唤醒槽位并标脏账本 -> 激活到期定时任务。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=ts, ctx=ctx)
        self._current_day_key = day_key
        self.begin_wave()
        self._armed_post_triggers.clear()

        if is_regular_wake:
            self._baseline_observed = False
            self._fact_store.invalidate_scope(FactScope.WAVE)
            ad_ledger = self._rewarded_ad_ledger or (
                ctx.rewarded_ad_ledger if ctx is not None else None
            )
            if ad_ledger is not None and callable(getattr(ad_ledger, "reset_wave_budget", None)):
                ad_ledger.reset_wave_budget()
            independent = self._is_independent_loop_mode()
            for slot in self._slots.values():
                tid = slot.descriptor.task_id
                if independent and self._cycle_loop_policy is not None:
                    if self._cycle_loop_policy.is_post_triggered_task(tid):
                        if slot.finish_scope is not FinishScope.DAILY:
                            slot.finish_scope = FinishScope.CYCLE
                        slot.wake_at_ms = None
                        slot.waiting_fact_blocked = False
                        continue
                    if slot.wake_at_ms is not None and slot.wake_at_ms > ts:
                        # 单模块独立循环：未到期的单模块保持 WAITING_SCHEDULE，绝不越权复位
                        continue
                was_reset = False
                if slot.finish_scope is FinishScope.CYCLE:
                    slot.finish_scope = None
                    was_reset = True
                if slot.waiting_fact_blocked:
                    slot.waiting_fact_blocked = False
                    slot.fact_wait_summary = ""
                    slot.fact_block_reasons.clear()
                    was_reset = True
                if was_reset:
                    st, _ = self._derive_slot_state(slot, ts)
                    if st is TaskState.READY:
                        slot.ready_since_ms = ts
                        slot.ready_seq = self._next_ready_seq()

        self._activate_due_schedules(ts)
        self._sync_fact_dependencies(ts)

    def upgrade_lightweight_wake_to_regular(
        self,
        *,
        now_ms: int,
        executed_task_ids: Iterable[str] = (),
        ctx: CycleContext | None = None,
    ) -> None:
        """P0 提前唤醒执行耗时越过原定 T_regular 时自动升级为常规排空：复位非独立定时任务并激活到期单模块。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=ts, ctx=ctx)
        self._current_day_key = day_key

        excluded = {str(tid).strip() for tid in executed_task_ids if str(tid).strip()}
        self._baseline_observed = False
        self._fact_store.invalidate_scope(FactScope.WAVE)
        ad_ledger = self._rewarded_ad_ledger or (
            ctx.rewarded_ad_ledger if ctx is not None else None
        )
        if ad_ledger is not None and callable(getattr(ad_ledger, "reset_wave_budget", None)):
            ad_ledger.reset_wave_budget()
        independent = self._is_independent_loop_mode()
        for task_id, slot in self._slots.items():
            if task_id in excluded:
                continue
            if independent and self._cycle_loop_policy is not None:
                if (
                    self._cycle_loop_policy.is_post_triggered_task(task_id)
                    and task_id not in self._armed_post_triggers
                ):
                    if slot.finish_scope is not FinishScope.DAILY:
                        slot.finish_scope = FinishScope.CYCLE
                    continue
                if slot.wake_at_ms is not None and slot.wake_at_ms > ts:
                    continue
            was_reset = False
            if slot.finish_scope is FinishScope.CYCLE:
                slot.finish_scope = None
                was_reset = True
            if slot.waiting_fact_blocked:
                slot.waiting_fact_blocked = False
                slot.fact_wait_summary = ""
                slot.fact_block_reasons.clear()
                was_reset = True
            if was_reset:
                st, _ = self._derive_slot_state(slot, ts)
                if st is TaskState.READY:
                    slot.ready_since_ms = ts
                    slot.ready_seq = self._next_ready_seq()

        self._activate_due_schedules(ts)
        self._sync_fact_dependencies(ts)
        if ctx is not None:
            for mod in self._registry.modules:
                hook = getattr(mod, "on_guard_recovered", None)
                if callable(hook):
                    hook(ctx, clear_ephemeral_schedules=False)

    def on_guard_recovered(
        self,
        *,
        now_ms: int,
        clear_ephemeral_schedules: bool = False,
        ctx: CycleContext | None = None,
    ) -> None:
        """外层角色护栏（人工退让/手动暂停/托管休息/锁屏恢复）重过干净 HUD 门禁后的统一清场重算。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=ts, ctx=ctx)
        self._current_day_key = day_key
        self.begin_wave()
        self._armed_post_triggers.clear()

        self._baseline_observed = False
        if clear_ephemeral_schedules:
            demand_table = self._resolve_demand_table(ctx)
            if demand_table is not None:
                demand_table.clear_all()
        self._fact_store.invalidate_scope(FactScope.WAVE)
        independent = self._is_independent_loop_mode()
        for slot in self._slots.values():
            tid = slot.descriptor.task_id
            slot.is_running = False
            slot.running_started_at_ms = None
            slot.dwell_started_at_ms = None
            slot.preempt_requested_at_ms = None
            slot.force_exit_running = False
            slot.preempted = False
            slot.resume_context.clear()
            slot.waiting_fact_blocked = False
            slot.fact_wait_summary = ""
            slot.fact_block_reasons.clear()
            clear_this_ephemeral = bool(
                (clear_ephemeral_schedules or independent) and not slot.persistent_schedule
            )
            if not (slot.wake_at_ms is not None and not clear_this_ephemeral):
                slot.wait_summary = ""
            if (
                independent
                and self._cycle_loop_policy is not None
                and self._cycle_loop_policy.is_post_triggered_task(tid)
            ):
                if slot.finish_scope is not FinishScope.DAILY:
                    slot.finish_scope = FinishScope.CYCLE
                slot.wake_at_ms = None
                slot.persistent_schedule = True
                slot.wait_summary = ""
                continue
            if slot.finish_scope is FinishScope.CYCLE:
                slot.finish_scope = None
            if clear_this_ephemeral:
                slot.wake_at_ms = None
                slot.persistent_schedule = True
                slot.wait_summary = ""
            st, _ = self._derive_slot_state(slot, ts)
            if st is TaskState.READY:
                slot.ready_since_ms = ts
                slot.ready_seq = self._next_ready_seq()

        self._activate_due_schedules(ts)
        self._sync_fact_dependencies(ts)
        if ctx is not None:
            for mod in self._registry.modules:
                hook = getattr(mod, "on_guard_recovered", None)
                if callable(hook):
                    hook(ctx, clear_ephemeral_schedules=clear_ephemeral_schedules)

    def reactivate_cycle_task(self, task_id: str, *, now_ms: int | None = None) -> bool:
        ts = self._now_ms() if now_ms is None else int(now_ms)
        slot = self._slots.get(str(task_id or "").strip())
        if slot is None or slot.finish_scope is not FinishScope.CYCLE:
            return False
        slot.finish_scope = None
        st, _ = self._derive_slot_state(slot, ts)
        if st is TaskState.READY:
            slot.ready_since_ms = ts
            slot.ready_seq = self._next_ready_seq()
        return True

    def clear_daily_finished(self, task_id: str, *, now_ms: int | None = None) -> bool:
        ts = self._now_ms() if now_ms is None else int(now_ms)
        slot = self._slots.get(str(task_id or "").strip())
        if slot is None or slot.finish_scope is not FinishScope.DAILY:
            return False
        slot.finish_scope = None
        slot.finished_day_key = ""
        st, _ = self._derive_slot_state(slot, ts)
        if st is TaskState.READY:
            slot.ready_since_ms = ts
            slot.ready_seq = self._next_ready_seq()
        return True

    def set_task_paused(
        self,
        target_id: str,
        paused: bool,
        *,
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """单任务/折叠分组暂停与恢复（禁止暂停 bootstrap；进入暂停立即清空对应模块需求表行）。"""
        clean_target = str(target_id or "").strip()
        if not clean_target:
            raise ValueError("target_id 不能为空")

        direct_task = self._registry.get_task(clean_target)
        if direct_task is not None and direct_task.role is TaskRole.BOOTSTRAP:
            raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

        group_tasks = self._registry.tasks_for_priority_group(clean_target)
        if not group_tasks and direct_task is not None and direct_task.priority_group:
            sibling_group = self._registry.tasks_for_priority_group(direct_task.priority_group)
            if len(sibling_group) > 1:
                group_tasks = sibling_group
                clean_target = direct_task.priority_group

        matched_descriptors: tuple[TaskDescriptor, ...]
        if group_tasks:
            matched_descriptors = group_tasks
        elif direct_task is not None:
            matched_descriptors = (direct_task,)
        else:
            raise ValueError(f"未知的调度任务或优先级分组: {clean_target!r}")

        if any(t.role is TaskRole.BOOTSTRAP for t in matched_descriptors):
            raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

        ts = self._now_ms() if now_ms is None else int(now_ms)
        pause_flag = bool(paused)
        group_key = matched_descriptors[0].priority_group or clean_target
        if pause_flag:
            self._paused_targets.add(group_key)
            for t in matched_descriptors:
                self._paused_targets.add(t.task_id)
        else:
            self._paused_targets.discard(group_key)
            for t in matched_descriptors:
                self._paused_targets.discard(t.task_id)

        demand_table = self._resolve_demand_table()
        if pause_flag and demand_table is not None:
            demand_table.clear_source(group_key)
        affected_ids: list[str] = []
        for t in matched_descriptors:
            affected_ids.append(t.task_id)
            if pause_flag and demand_table is not None:
                demand_table.clear_source(t.task_id)
            slot = self._slots.get(t.task_id)
            if slot is None:
                continue
            slot.manual_paused = pause_flag
            if pause_flag:
                self._discard_manual_trigger(t.task_id)
                slot.preempted = False
                slot.resume_context.clear()
                if slot.is_running:
                    slot.force_exit_running = True
            else:
                st, _ = self._derive_slot_state(slot, ts)
                if st is TaskState.READY:
                    slot.ready_since_ms = ts
                    slot.ready_seq = self._next_ready_seq()

        self._sync_fact_dependencies(ts)
        return tuple(affected_ids)

    def paused_target_ids(self) -> tuple[str, ...]:
        """导出供 `paused_tasks_json` 持久化的规范折叠分组/任务 ID 有序元组。"""
        canonical: set[str] = set()
        for item in self._paused_targets:
            grp_tasks = self._registry.tasks_for_priority_group(item)
            if grp_tasks:
                canonical.add(item)
                continue
            tdesc = self._registry.get_task(item)
            if tdesc is not None and tdesc.role is not TaskRole.BOOTSTRAP:
                canonical.add(tdesc.priority_group or tdesc.task_id)
            elif item:
                canonical.add(item)
        return tuple(sorted(canonical))

    def mark_task_degraded(
        self,
        task_id: str,
        *,
        reason: str,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
        stage: str = "task_execution",
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> None:
        """将单个子任务（按 task_id 隔离）标记为任务降级并立即清空对应模块需求表行。"""
        clean_id = str(task_id or "").strip()
        tdesc = self._registry.get_task(clean_id)
        if tdesc is None:
            raise ValueError(f"未知的调度任务 task_id: {clean_id!r}")
        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        day_key = format_shanghai_day(ts)
        mod = self._registry.module_for_task(clean_id)
        mod_id = mod.descriptor.module_id if mod is not None else clean_id.split(":", 1)[0]
        card_name = (
            (mod.descriptor.target_card if mod is not None else "") or "登录与连接"
        )

        if ctx is not None:
            ctx.degradation.mark_task_degraded(
                clean_id,
                module_id=mod_id,
                module_card=card_name,
                display_name=tdesc.display_name,
                reason=reason,
                stage=stage,
                recorded_at_ms=ts,
                day_key=day_key,
                exception_type=exception_type,
                snapshot_path=snapshot_path,
            )

        slot = self._slots.get(clean_id)
        if slot is not None:
            slot.degraded = True
            slot.degraded_reason = str(reason or "子任务可恢复异常")
            slot.degraded_day_key = day_key
            slot.preempted = False
            slot.resume_context.clear()
            if slot.is_running:
                slot.force_exit_running = True

        demand_table = self._resolve_demand_table(ctx)
        if demand_table is not None:
            demand_table.clear_source(clean_id)
        self._sync_fact_dependencies(ts)

    def clear_task_degradation(
        self,
        target_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """解除单个子任务（含单贸易泊位或 bootstrap）或整组的当前会话任务降级，按正交优先序恢复目标态。"""
        clean_target = str(target_id or "").strip()
        if not clean_target:
            raise ValueError("target_id 不能为空")

        direct = self._registry.get_task(clean_target)
        if direct is not None:
            targets = (direct,)
        else:
            grp = self._registry.tasks_for_priority_group(clean_target)
            if not grp:
                raise ValueError(f"未知的调度任务或分组: {clean_target!r}")
            targets = grp

        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        cleared: list[str] = []
        for tdesc in targets:
            was_deg = False
            mod = self._registry.module_for_task(tdesc.task_id)
            target_card = mod.descriptor.target_card if mod is not None else ""
            if ctx is not None:
                if ctx.degradation.clear_task_degraded(tdesc.task_id) is not None:
                    was_deg = True
                if target_card and ctx.degradation.clear_buildings_for_card(target_card):
                    was_deg = True
            slot = self._slots.get(tdesc.task_id)
            if slot is not None and slot.degraded:
                slot.degraded = False
                slot.degraded_reason = ""
                slot.degraded_day_key = ""
                was_deg = True
                st, _ = self._derive_slot_state(slot, ts)
                if st is TaskState.READY:
                    slot.ready_since_ms = ts
                    slot.ready_seq = self._next_ready_seq()
            if was_deg:
                cleared.append(tdesc.task_id)
        self._sync_fact_dependencies(ts)
        return tuple(cleared)

    def _discard_manual_trigger(self, task_id: str) -> None:
        clean_id = str(task_id or "").strip()
        if not clean_id:
            return
        self._manual_trigger_queue = [tid for tid in self._manual_trigger_queue if tid != clean_id]
        slot = self._slots.get(clean_id)
        if slot is not None:
            slot.manual_trigger_pending = False

    def pending_manual_trigger_ids(self) -> tuple[str, ...]:
        """返回当前排队等待一键直接启动的任务 ID 有序元组。"""
        active: list[str] = []
        for tid in self._manual_trigger_queue:
            slot = self._slots.get(tid)
            if slot is None or slot.manual_paused or slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            active.append(tid)
        if len(active) != len(self._manual_trigger_queue):
            self._manual_trigger_queue = active
        return tuple(active)

    def has_pending_manual_triggers(self) -> bool:
        return bool(self.pending_manual_trigger_ids())

    def peek_manual_trigger(self) -> str | None:
        ids = self.pending_manual_trigger_ids()
        return ids[0] if ids else None

    def consume_manual_trigger(self, task_id: str) -> None:
        self._discard_manual_trigger(task_id)

    def request_manual_trigger(
        self,
        task_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[TaskDescriptor, bool, bool]:
        """登记单任务一键直接启动（绕过等待定时与今日完结限制、顺带解除局部降级；绝不唤醒其他任务）。

        Returns:
            `(descriptor, cleared_degraded, already_queued)`
        """
        from backend.engine.core.task_control import (
            TaskControlConflictError,
            resolve_trigger_task_target,
        )

        tdesc = resolve_trigger_task_target(self._registry, task_id)
        slot = self._slots.get(tdesc.task_id)
        if slot is None:
            raise ValueError(f"任务 {tdesc.task_id!r} 当前未启用或不在活跃调度队列中")
        if slot.manual_paused:
            raise TaskControlConflictError(
                f"任务「{tdesc.display_name}」当前处于任务暂停状态，请先恢复后再直接启动"
            )
        if slot.is_running:
            raise TaskControlConflictError(
                f"任务「{tdesc.display_name}」当前正在运行中，无需重复启动"
            )
        if slot.manual_trigger_pending and tdesc.task_id in self._manual_trigger_queue:
            return tdesc, False, True

        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        cleared_degraded = False
        if slot.degraded or (ctx is not None and ctx.degradation.is_task_degraded(tdesc.task_id)):
            if ctx is not None:
                ctx.degradation.clear_task_degraded(tdesc.task_id)
            slot.degraded = False
            slot.degraded_reason = ""
            slot.degraded_day_key = ""
            cleared_degraded = True

        # 仅解除该目标任务自身的冷却/当日完结/波次完结/等待阻塞，绝不动其他任何槽位
        slot.wake_at_ms = None
        slot.persistent_schedule = True
        slot.wait_summary = ""
        slot.finish_scope = None
        slot.finished_day_key = ""
        slot.waiting_fact_blocked = False
        slot.fact_wait_summary = ""
        slot.fact_block_reasons.clear()
        slot.preempted = False
        slot.resume_context.clear()
        if (
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(tdesc.task_id)
        ):
            self._armed_post_triggers.add(tdesc.task_id)
        if self._is_independent_loop_mode() and self._cycle_loop_policy is not None:
            gid = self._cycle_loop_policy.group_for_task(tdesc.task_id)
            if gid:
                self._completed_groups_this_wave.discard(gid)

        slot.manual_trigger_pending = True
        if tdesc.task_id not in self._manual_trigger_queue:
            self._manual_trigger_queue.append(tdesc.task_id)
        slot.ready_since_ms = ts
        slot.ready_seq = self._next_ready_seq()
        self._sync_fact_dependencies(ts)
        return tdesc, cleared_degraded, False

    def prepare_for_manual_trigger_wave(
        self,
        *,
        task_id: str,
        now_ms: int,
        ctx: CycleContext | None = None,
    ) -> bool:
        """从休眠/休息态唤醒执行单个手动触发任务前的最小纯内存预处理。

        仅刷新本波 WAVE 前置事实与必要 bootstrap 建账槽位，绝不唤醒或复位队列中其他未到期常态任务。
        """
        clean_id = str(task_id or "").strip()
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=ts, ctx=ctx)
        self._current_day_key = day_key
        self.begin_wave()

        slot = self._slots.get(clean_id)
        if slot is None or slot.manual_paused or slot.descriptor.role is TaskRole.BOOTSTRAP:
            self._discard_manual_trigger(clean_id)
            return False

        self._baseline_observed = False
        self._fact_store.invalidate_scope(FactScope.WAVE)
        ad_ledger = self._rewarded_ad_ledger or (
            ctx.rewarded_ad_ledger if ctx is not None else None
        )
        if ad_ledger is not None and callable(getattr(ad_ledger, "reset_wave_budget", None)):
            ad_ledger.reset_wave_budget()

        # 仅允许 bootstrap 任务复位本波状态（供目标任务按需拉起前置建账），绝不触碰其余常态任务
        for b_slot in self._slots.values():
            if b_slot.descriptor.role is not TaskRole.BOOTSTRAP:
                continue
            if b_slot.finish_scope is FinishScope.CYCLE:
                b_slot.finish_scope = None
            if b_slot.waiting_fact_blocked:
                b_slot.waiting_fact_blocked = False
                b_slot.fact_wait_summary = ""
                b_slot.fact_block_reasons.clear()
            st, _ = self._derive_slot_state(b_slot, ts)
            if st is TaskState.READY:
                b_slot.ready_since_ms = ts
                b_slot.ready_seq = self._next_ready_seq()

        if slot.degraded:
            if ctx is not None:
                ctx.degradation.clear_task_degraded(clean_id)
            slot.degraded = False
            slot.degraded_reason = ""
            slot.degraded_day_key = ""
        slot.wake_at_ms = None
        slot.persistent_schedule = True
        slot.wait_summary = ""
        slot.finish_scope = None
        slot.finished_day_key = ""
        slot.waiting_fact_blocked = False
        slot.fact_wait_summary = ""
        slot.fact_block_reasons.clear()
        if (
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(clean_id)
        ):
            self._armed_post_triggers.add(clean_id)
        slot.ready_since_ms = ts
        slot.ready_seq = self._next_ready_seq()
        self._sync_fact_dependencies(ts)
        return True

    def _running_slot(self) -> _TaskSlot | None:
        for slot in self._slots.values():
            if slot.is_running:
                return slot
        return None

    def _is_suppressed_by_city_war(self, task_id: str, now_ms: int) -> bool:
        """城战独占时间窗（19:58–21:05）且已开启城战时，暂停所有非城战任务。"""
        if str(task_id or "").startswith("cityWar."):
            return False
        return is_city_war_exclusive_active(self._last_desired_config, now_ms)

    def _ready_schedulable_slots(self, now_ms: int) -> list[_TaskSlot]:
        self._activate_due_schedules(now_ms)
        self._sync_fact_dependencies(now_ms)
        ready = [
            slot
            for slot in self._slots.values()
            if slot.descriptor.role is not TaskRole.BOOTSTRAP
            and not self._is_suppressed_by_city_war(slot.descriptor.task_id, now_ms)
            and self._derive_slot_state(slot, now_ms)[0] is TaskState.READY
        ]
        ready.sort(key=self._dispatch_sort_key)
        return ready

    def _ready_bootstrap_slots(self, now_ms: int) -> list[_TaskSlot]:
        if is_city_war_exclusive_active(self._last_desired_config, now_ms):
            return []
        self._activate_due_schedules(now_ms)
        ready = [
            slot
            for slot in self._slots.values()
            if slot.descriptor.role is TaskRole.BOOTSTRAP
            and self._derive_slot_state(slot, now_ms)[0] is TaskState.READY
        ]
        ready.sort(
            key=lambda s: (
                s.descriptor.default_order,
                s.reg_order,
                s.descriptor.task_id,
            )
        )
        return ready

    @property
    def is_quiescent(self) -> bool:
        """核心硬不变量：无 running 且无 ready 常态调度任务严格等价于队列静止。"""
        now_ms = self._now_ms()
        if self._running_slot() is not None:
            return False
        return len(self._ready_schedulable_slots(now_ms)) == 0

    def has_ready_schedulable_tasks(self, *, now_ms: int | None = None) -> bool:
        """纯内存判定是否存在可立即派发的 ready 常态任务（绝不触碰窗口或截屏端口）。"""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        return len(self._ready_schedulable_slots(ts)) > 0

    def would_have_ready_after_guard_recovery(
        self,
        *,
        now_ms: int,
        clear_ephemeral_schedules: bool = False,
    ) -> bool:
        """纯内存只读预测：若在此刻执行护栏恢复清场，是否会产生至少 1 个 ready 常态任务。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        cross_day = bool(self._current_day_key and day_key != self._current_day_key)
        independent = self._is_independent_loop_mode()
        for slot in self._slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if (
                independent
                and self._cycle_loop_policy is not None
                and self._cycle_loop_policy.is_post_triggered_task(slot.descriptor.task_id)
            ):
                continue
            if slot.manual_paused:
                continue
            if slot.degraded and not (cross_day and slot.degraded_day_key != day_key):
                continue
            if slot.finish_scope is FinishScope.DAILY and not (
                cross_day and slot.finished_day_key != day_key
            ):
                continue
            if (
                slot.wake_at_ms is not None
                and slot.wake_at_ms > ts
                and not ((clear_ephemeral_schedules or independent) and not slot.persistent_schedule)
            ):
                continue
            return True
        return False

    def has_due_or_ready_p0(
        self,
        *,
        now_ms: int | None = None,
        ctx: CycleContext | None = None,
    ) -> bool:
        """纯内存判定在 now_ms 时刻（含跨日检查）是否已存在到期或就绪的 P0 任务（供托管窗首抖动豁免使用）。"""
        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        day_key = format_shanghai_day(ts)
        cross_day = bool(self._current_day_key and day_key != self._current_day_key)
        for slot in self._slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if self._is_unarmed_post_trigger(slot.descriptor.task_id):
                continue
            if slot.manual_paused:
                continue
            if slot.degraded and not (cross_day and slot.degraded_day_key != day_key):
                continue
            if slot.finish_scope is FinishScope.DAILY and not (
                cross_day and slot.finished_day_key != day_key
            ):
                continue
            if slot.wake_at_ms is not None and slot.wake_at_ms > ts:
                continue
            cfg_tier = self._configured_tier_for_slot(slot)
            if cfg_tier is PriorityTier.P0:
                return True
        return False

    async def recheck_idle_fill_before_quiescence(
        self,
        ctx: CycleContext,
        *,
        rechecked_task_ids: set[str],
        now_ms: int | None = None,
    ) -> list[str]:
        """临近队列静止前的主动补采空闲补满兜底复检：
        若仍有未满仓基础原料且本波未因耗氧 / 300s 驻留上限 / no_progress / stock_cap 完结，重激活至多一轮兜底补满。"""
        if (
            self._cycle_loop_policy is not None
            and not self._cycle_loop_policy.allow_idle_fill_recheck
        ):
            return []
        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        candidates: list[_TaskSlot] = []
        for slot in self._slots.values():
            tdesc = slot.descriptor
            if not tdesc.idle_fill_before_quiescence:
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if tdesc.task_id in rechecked_task_ids:
                continue
            st, rsn = self._derive_slot_state(slot, ts)
            if st is TaskState.FINISHED and rsn == FinishScope.CYCLE.value:
                candidates.append(slot)

        if not candidates:
            return []

        candidates.sort(key=self._dispatch_sort_key)
        if ctx.fact_store is None:
            ctx.fact_store = self._fact_store

        if not self._fact_store.is_fresh(FACT_HUD_BASIC_MATERIALS, now_ms=ts, day_key=ctx.day_key):
            needs_hud_materials = self._observe_hud_on_ledger_fresh or any(
                any(r.fact_key == FACT_HUD_BASIC_MATERIALS for r in s.descriptor.requires_facts)
                for s in candidates
            )
            if needs_hud_materials and ctx.ports is not None:
                await self._fact_store.ensure_fact(FACT_HUD_BASIC_MATERIALS, ctx)

        reactivated: list[str] = []
        for slot in candidates:
            tdesc = slot.descriptor
            unit = self._registry.get_task_unit(tdesc.task_id)
            if unit is None:
                continue
            task_ctx = ctx.to_task_context(module_id=tdesc.task_id.split(":", 1)[0])
            if not bool(unit.has_idle_work(task_ctx)):
                continue
            if self.reactivate_cycle_task(tdesc.task_id, now_ms=ts):
                rechecked_task_ids.add(tdesc.task_id)
                reactivated.append(tdesc.task_id)

        return reactivated

    def wake_scheduled_tasks_from_clean_hud(
        self,
        ctx: CycleContext,
        hud_frame: Any,
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        """活跃波次持有干净主界面帧时，通用调用 `should_wake_from_clean_hud` 提前唤醒等待定时任务（零模块硬编码）。"""
        if hud_frame is None:
            return []
        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        woken: list[str] = []
        for slot in self._slots.values():
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, reason = self._derive_slot_state(slot, ts)
            if st is not TaskState.WAITING or reason != WaitingReason.WAITING_SCHEDULE.value:
                continue
            tdesc = slot.descriptor
            unit = self._registry.get_task_unit(tdesc.task_id)
            if unit is None:
                continue
            probe = getattr(unit, "should_wake_from_clean_hud", None)
            if not callable(probe):
                continue
            task_ctx = ctx.to_task_context(module_id=tdesc.task_id.split(":", 1)[0])
            if not bool(probe(task_ctx, hud_frame)):
                continue
            slot.wake_at_ms = None
            slot.persistent_schedule = True
            slot.wait_summary = ""
            slot.ready_since_ms = ts
            slot.ready_seq = self._next_ready_seq()
            woken.append(tdesc.task_id)
        return woken

    def _probe_clean_hud_wakeups_if_needed(self, ctx: CycleContext, now_ms: int) -> list[str]:
        """仅当存在覆写了 `should_wake_from_clean_hud` 的 `WAITING_SCHEDULE` 槽位时探测干净主界面帧。"""
        from backend.engine.core.contracts import BaseAutonomousTask

        has_probe_waiter = False
        for slot in self._slots.values():
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, reason = self._derive_slot_state(slot, now_ms)
            if st is not TaskState.WAITING or reason != WaitingReason.WAITING_SCHEDULE.value:
                continue
            unit = self._registry.get_task_unit(slot.descriptor.task_id)
            if unit is None:
                continue
            if (
                getattr(type(unit), "should_wake_from_clean_hud", BaseAutonomousTask.should_wake_from_clean_hud)
                is not BaseAutonomousTask.should_wake_from_clean_hud
            ):
                has_probe_waiter = True
                break
        if not has_probe_waiter:
            return []
        hud_frame = getattr(ctx.safety, "last_clean_hud_frame", None) if ctx.safety is not None else None
        if hud_frame is None and ctx.ports is not None:
            try:
                captured = ctx.ports.window.capture_frame()
                if ctx.ports.vision.check_clean_hud(captured.frame_bgr).is_clean_hud:
                    hud_frame = captured
            except RuntimeError:
                hud_frame = None
        if hud_frame is None:
            return []
        return self.wake_scheduled_tasks_from_clean_hud(ctx, hud_frame, now_ms=now_ms)

    def _earliest_matching_schedule_wake_ms(
        self,
        predicate: Callable[[_TaskSlot, PriorityTier], bool],
        *,
        now_ms: int | None = None,
    ) -> int | None:
        """遍历活跃非 BOOTSTRAP `waiting_schedule` 槽位，返回满足谓词的严格未来最早唤醒时间戳。"""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        cw_exclusive = is_city_war_exclusive_active(self._last_desired_config, ts)
        earliest: int | None = None
        for slot in self._slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if cw_exclusive and not slot.descriptor.task_id.startswith("cityWar."):
                continue
            st, reason = self._derive_slot_state(slot, ts)
            if st is not TaskState.WAITING or reason != WaitingReason.WAITING_SCHEDULE.value:
                continue
            if slot.wake_at_ms is None or slot.wake_at_ms <= ts:
                continue
            cfg_tier = self._configured_tier_for_slot(slot)
            if cfg_tier is None:
                continue
            if predicate(slot, cfg_tier):
                if earliest is None or slot.wake_at_ms < earliest:
                    earliest = slot.wake_at_ms
        return earliest

    def earliest_p0_schedule_wake_ms(self, *, now_ms: int | None = None) -> int | None:
        """返回仅 P0 档活跃 waiting_schedule 任务的最早唤醒时间戳（P1~P3 定时等待不截断休眠）。"""
        return self._earliest_matching_schedule_wake_ms(
            lambda _slot, eff_tier: eff_tier is PriorityTier.P0,
            now_ms=now_ms,
        )

    def earliest_any_schedule_wake_ms(
        self,
        *,
        now_ms: int | None = None,
        include_due: bool = False,
    ) -> int | None:
        """返回全部活跃非 BOOTSTRAP `waiting_schedule` 槽位（含单模块独立循环与定时冷却）的最早唤醒时刻。"""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        cw_exclusive = is_city_war_exclusive_active(self._last_desired_config, ts)
        earliest: int | None = None
        for slot in self._slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if cw_exclusive and not slot.descriptor.task_id.startswith("cityWar."):
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if slot.finish_scope is FinishScope.DAILY:
                continue
            if slot.wake_at_ms is None:
                continue
            if not include_due and slot.wake_at_ms <= ts:
                continue
            cand = max(ts, int(slot.wake_at_ms)) if include_due else int(slot.wake_at_ms)
            if earliest is None or cand < earliest:
                earliest = cand
        if cw_exclusive:
            end_ms = current_city_war_window_end_ms(ts)
            if earliest is None or end_ms < earliest:
                earliest = end_ms
        return earliest

    def schedule_independent_loop_group(
        self,
        group_id: str,
        *,
        wake_at_ms: int,
        wait_summary: str = "",
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """将指定单模块独立循环组内活跃槽位统一挂起至独立下次唤醒时刻（非持久化，护栏恢复可重建账）。"""
        _ = now_ms
        policy = self._cycle_loop_policy
        if policy is None:
            return ()
        members = policy.group_task_ids(group_id)
        if not members:
            return ()
        scheduled: list[str] = []
        target_wake = int(wake_at_ms)
        for tid in members:
            slot = self._slots.get(tid)
            if slot is None or slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if slot.finish_scope is FinishScope.DAILY:
                continue
            slot.wake_at_ms = target_wake
            slot.persistent_schedule = False
            slot.finish_scope = None
            slot.waiting_fact_blocked = False
            slot.wait_summary = wait_summary
            scheduled.append(tid)
        return tuple(scheduled)

    def arm_post_completion_triggers(
        self,
        group_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """在触发源循环组正常收尾后，失效声明前置事实并武装对应的后置条件任务。"""
        policy = self._cycle_loop_policy
        if policy is None:
            return ()
        targets = policy.post_triggers_for_group(group_id)
        if not targets:
            return ()
        ts = self._now_ms(ctx) if now_ms is None else int(now_ms)
        for fact_key in policy.post_completion_invalidate_facts:
            self._fact_store.invalidate_fact(fact_key)

        armed: list[str] = []
        for tid in targets:
            slot = self._slots.get(tid)
            if slot is None or slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if slot.finish_scope is FinishScope.DAILY:
                continue
            self._armed_post_triggers.add(tid)
            slot.finish_scope = None
            slot.wake_at_ms = None
            slot.waiting_fact_blocked = False
            slot.wait_summary = ""
            slot.ready_since_ms = ts
            slot.ready_seq = self._next_ready_seq()
            armed.append(tid)
        self._sync_fact_dependencies(ts)
        return tuple(armed)

    def _finalize_independent_group_if_complete(
        self,
        task_id: str,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        """单模块独立循环组内所有活跃常态任务执行完毕后，写入独立唤醒时刻并按条件武装后置任务。"""
        if not self._is_independent_loop_mode() or self._cycle_loop_policy is None:
            return
        policy = self._cycle_loop_policy
        group_id = policy.group_for_task(task_id)
        if not group_id:
            return
        if outcome.status is TaskOutcomeStatus.COMPLETED:
            self._group_had_completed_this_wave.add(group_id)
        elif outcome.status is TaskOutcomeStatus.DEGRADED:
            self._group_had_degraded_this_wave.add(group_id)

        if group_id in self._completed_groups_this_wave:
            return

        members = policy.group_task_ids(group_id)
        has_pending_member = False
        has_any_degraded_or_paused = group_id in self._group_had_degraded_this_wave
        for mid in members:
            mslot = self._slots.get(mid)
            if mslot is None:
                continue
            if mslot.degraded or mslot.manual_paused:
                has_any_degraded_or_paused = True
                continue
            if mslot.is_running or mslot.preempted:
                has_pending_member = True
                break
            st, _ = self._derive_slot_state(mslot, now_ms)
            if st is TaskState.READY:
                has_pending_member = True
                break
        if has_pending_member:
            return

        self._completed_groups_this_wave.add(group_id)

        wake_at_ms: int | None = None
        wait_summary = ""
        if self._group_wakeup_resolver is not None:
            resolved = self._group_wakeup_resolver(group_id, ctx, now_ms)
            if resolved is not None:
                wake_at_ms, wait_summary = int(resolved[0]), str(resolved[1] or "")
        if wake_at_ms is None:
            wake_at_ms = int(now_ms) + int(
                round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
            )
            wait_summary = "fallback_5m"

        self.schedule_independent_loop_group(
            group_id,
            wake_at_ms=wake_at_ms,
            wait_summary=wait_summary,
            now_ms=now_ms,
        )

        if (
            policy.post_triggers_for_group(group_id)
            and group_id in self._group_had_completed_this_wave
            and not has_any_degraded_or_paused
        ):
            self.arm_post_completion_triggers(group_id, ctx=ctx, now_ms=now_ms)

    def _finalize_manual_triggered_slot(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        """单任务一键直接启动执行完毕后的独立倒计时重算（仅作用于本次目标槽位，绝不覆写同组其他任务或唤醒下游）。"""
        if not self._is_independent_loop_mode() or self._cycle_loop_policy is None:
            return
        if outcome.status is not TaskOutcomeStatus.COMPLETED:
            return
        if slot.finish_scope is not FinishScope.CYCLE:
            return
        if slot.manual_paused or slot.degraded or slot.is_running:
            return
        policy = self._cycle_loop_policy
        group_id = policy.group_for_task(slot.descriptor.task_id)
        if not group_id:
            return
        wake_at_ms: int | None = None
        wait_summary = ""
        if self._group_wakeup_resolver is not None:
            resolved = self._group_wakeup_resolver(group_id, ctx, now_ms)
            if resolved is not None:
                wake_at_ms, wait_summary = int(resolved[0]), str(resolved[1] or "")
        if wake_at_ms is None:
            wake_at_ms = int(now_ms) + int(
                round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
            )
            wait_summary = "fallback_5m"
        slot.wake_at_ms = int(wake_at_ms)
        slot.persistent_schedule = False
        slot.finish_scope = None
        slot.waiting_fact_blocked = False
        slot.wait_summary = wait_summary

    def earliest_higher_priority_schedule_wake_ms(
        self,
        *,
        reference_task_id: str,
        now_ms: int | None = None,
        include_p0: bool = False,
        fallback_tier: PriorityTier | None = None,
    ) -> int | None:
        """返回严格高于参考任务基础配置大档（`configured_tier`，槽位缺失时回退 `fallback_tier`）的活跃 `waiting_schedule` 最早未来唤醒时刻。"""
        ref_id = str(reference_task_id or "").strip()
        ref_slot = self._slots.get(ref_id)
        if ref_slot is not None:
            ref_tier = self._configured_tier_for_slot(ref_slot)
        else:
            ref_tier = fallback_tier
        if ref_tier is None:
            return None

        return self._earliest_matching_schedule_wake_ms(
            lambda _slot, eff_tier: (include_p0 or eff_tier is not PriorityTier.P0)
            and eff_tier.rank < ref_tier.rank,
            now_ms=now_ms,
        )

    def should_preempt_running(self, *, now_ms: int | None = None) -> bool:
        """内层协作软抢占判定：仅严格跨大档位（B.effective_tier < A.effective_tier）触发；15s 最小驻留防抖窗对 P0 永久豁免。"""
        running = self._running_slot()
        if running is None:
            return False
        ts = self._now_ms() if now_ms is None else int(now_ms)
        if running.force_exit_running or running.manual_paused or running.degraded:
            if running.preempt_requested_at_ms is None:
                running.preempt_requested_at_ms = ts
            return True

        tdesc = running.descriptor
        if not tdesc.preemptible:
            return False

        # 城战独占期（19:58–21:00）开启瞬间强制让权：即使当前正在运行同为 P0 的非城战任务（如货轮抢船）也须立即退出
        if self._is_suppressed_by_city_war(tdesc.task_id, ts):
            if running.preempt_requested_at_ms is None:
                running.preempt_requested_at_ms = ts
            return True

        candidates = self._ready_schedulable_slots(ts)
        if not candidates:
            return False

        day_key = format_shanghai_day(ts)
        provided_unfresh_facts: set[str] = set()
        for prov in tdesc.provides_facts:
            if not self._fact_store.is_fresh(prov.fact_key, now_ms=ts, day_key=day_key):
                provided_unfresh_facts.add(prov.fact_key)

        def _needs_running_unfresh_hard_fact(slot: _TaskSlot) -> bool:
            if not provided_unfresh_facts or not slot.descriptor.requires_facts:
                return False
            for req in slot.descriptor.requires_facts:
                if req.hard and req.fact_key in provided_unfresh_facts:
                    provs = self._fact_store.providers_for_fact(req.fact_key)
                    if any(
                        not self._fact_store.is_provider_unavailable(p.provider_id)
                        for p in provs
                    ):
                        continue
                    return True
            return False

        # 若当前运行任务正在产出某就绪任务硬依赖的前置事实，该依赖方绝不可反过来抢占提供者；
        # 同时提供者在产出该前置事实期间继承依赖方最高优先级档位，防止同档兄弟任务中途打断建账。
        effective_running_rank_override: int | None = None
        eligible_candidates: list[_TaskSlot] = []
        for cand in candidates:
            if cand.descriptor.task_id == tdesc.task_id:
                continue
            if _needs_running_unfresh_hard_fact(cand):
                dep_tier = self._configured_tier_for_slot(cand)
                if dep_tier is not None and (
                    effective_running_rank_override is None
                    or dep_tier.rank < effective_running_rank_override
                ):
                    effective_running_rank_override = dep_tier.rank
                continue
            eligible_candidates.append(cand)

        if not eligible_candidates:
            return False
        best = eligible_candidates[0]

        if self._should_use_stage_order():
            policy = self._cycle_loop_policy
            assert policy is not None
            run_pos = policy.task_stage_position(tdesc.task_id)
            best_pos = policy.task_stage_position(best.descriptor.task_id)
            run_stage = run_pos[0] if run_pos is not None else len(policy.ordered_task_stages)
            best_stage = best_pos[0] if best_pos is not None else len(policy.ordered_task_stages)
            if best_stage >= run_stage:
                return False
            if running.preempt_requested_at_ms is None:
                running.preempt_requested_at_ms = ts
            return True

        best_tier = self._configured_tier_for_slot(best)
        assert best_tier is not None

        if tdesc.role is TaskRole.BOOTSTRAP:
            if best_tier is PriorityTier.P0 and self._resolve_fact_prerequisite_slot(best, ts) is None:
                if running.preempt_requested_at_ms is None:
                    running.preempt_requested_at_ms = ts
                return True
            return False

        running_tier = self._configured_tier_for_slot(running)
        assert running_tier is not None
        running_eff_rank = (
            min(running_tier.rank, effective_running_rank_override)
            if effective_running_rank_override is not None
            else running_tier.rank
        )

        # 手动优先直启放行软抢占（豁免最小驻留防抖窗）：可打断所有非 P0 任务，仅防打断正在运行的 P0 强时效任务
        if best.manual_trigger_pending:
            if (
                running_eff_rank > PriorityTier.P0.rank
                or best_tier.rank <= running_eff_rank
            ):
                if running.preempt_requested_at_ms is None:
                    running.preempt_requested_at_ms = ts
                return True
            return False

        # 同大档位绝不互相抢占，仅严格跨大档位触发
        if best_tier.rank >= running_eff_rank:
            return False

        # 最小驻留防抖窗（如主动补采 15s）：仅屏蔽非 P0 抢占，P0 强时效事件永远豁免
        if tdesc.min_dwell_s > 0.0 and best_tier is not PriorityTier.P0:
            anchor_ms = (
                running.dwell_started_at_ms
                if running.dwell_started_at_ms is not None
                else (running.running_started_at_ms if running.running_started_at_ms is not None else ts)
            )
            if (ts - anchor_ms) < int(tdesc.min_dwell_s * 1000):
                return False

        if running.preempt_requested_at_ms is None:
            running.preempt_requested_at_ms = ts
        return True

    def get_task_view(self, task_id: str, *, now_ms: int | None = None) -> TaskRuntimeView:
        clean_id = str(task_id or "").strip()
        slot = self._slots.get(clean_id)
        if slot is None:
            raise KeyError(f"任务 {clean_id!r} 当前不在活跃调度队列中")
        ts = self._now_ms() if now_ms is None else int(now_ms)
        self._sync_fact_dependencies(ts)
        return self._build_view(slot, ts)

    def _build_view(self, slot: _TaskSlot, now_ms: int) -> TaskRuntimeView:
        tdesc = slot.descriptor
        st, reason = self._derive_slot_state(slot, now_ms)
        cfg_tier = self._configured_tier_for_slot(slot)
        wake_val = (
            slot.wake_at_ms
            if (slot.wake_at_ms is not None and slot.wake_at_ms > now_ms)
            else None
        )
        wait_text = slot.wait_summary or slot.fact_wait_summary
        if st is TaskState.SUSPENDED and reason == SuspendedReason.DEGRADED.value and not wait_text:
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

    def build_scheduler_snapshot(
        self,
        *,
        now_ms: int | None = None,
        queue_state: str | None = None,
        next_wake_at_ms: int | None = None,
        next_wake_kind: str | None = None,
        projection: SchedulingProjection | None = None,
        degradation: Any = None,
        demand_table: ModuleDemandTable | None = None,
    ) -> dict[str, Any]:
        """构建供 `runtime_snapshots` 与 `evt-state.scheduler` 输出的结构化载荷（含 `moduleDemandTable` 只读快照，严格不含已关闭任务与旧联动字段）。"""
        ts = self._now_ms() if now_ms is None else int(now_ms)
        self._activate_due_schedules(ts)

        running = self._running_slot()
        schedulable = [
            slot
            for slot in self._slots.values()
            if slot.descriptor.role is not TaskRole.BOOTSTRAP
        ]
        schedulable.sort(key=self._dispatch_sort_key)

        bootstraps = [
            slot
            for slot in self._slots.values()
            if slot.descriptor.role is TaskRole.BOOTSTRAP
        ]
        bootstraps.sort(
            key=lambda s: (s.descriptor.default_order, s.reg_order, s.descriptor.task_id)
        )

        resolved_queue_state = queue_state or (
            "quiescent" if (running is None and not self._ready_schedulable_slots(ts)) else "draining"
        )
        eff_table = demand_table if demand_table is not None else self._demand_table
        eff_proj = projection if projection is not None else self._last_projection
        eff_deg = degradation if degradation is not None else self._last_degradation
        demand_table_snapshot = (
            eff_table.to_snapshot(
                projection=eff_proj,
                paused_task_ids=self._paused_targets,
                degradation=eff_deg,
                registry=self._registry,
            )
            if eff_table is not None
            else []
        )
        return {
            "queueState": resolved_queue_state,
            "runningTaskId": running.descriptor.task_id if running is not None else None,
            "runningDisplayName": running.descriptor.display_name if running is not None else None,
            "nextWakeAtMs": next_wake_at_ms,
            "nextWakeKind": next_wake_kind,
            "moduleDemandTable": demand_table_snapshot,
            "tasks": [self._build_view(s, ts).to_snapshot_dict() for s in schedulable],
            "bootstrapTasks": [self._build_view(s, ts).to_snapshot_dict() for s in bootstraps],
        }

    def _apply_outcome_to_slot(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        tdesc = slot.descriptor
        day_key = format_shanghai_day(now_ms)

        if outcome.status is TaskOutcomeStatus.DEGRADED:
            self.mark_task_degraded(
                tdesc.task_id,
                reason=outcome.error_reason or "子任务执行异常",
                ctx=ctx,
                now_ms=now_ms,
                snapshot_path=outcome.snapshot_path,
            )
            return

        if slot.manual_paused or slot.degraded:
            slot.preempted = False
            slot.resume_context.clear()
            demand_table = self._resolve_demand_table(ctx)
            if demand_table is not None:
                demand_table.clear_source(tdesc.task_id)
            return

        if outcome.status is TaskOutcomeStatus.PREEMPTED:
            slot.preempted = True
            slot.resume_context = copy.deepcopy(dict(outcome.resume_context))
            slot.finish_scope = None
            return

        slot.preempted = False
        slot.resume_context.clear()

        if outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE:
            slot.wake_at_ms = outcome.wake_at_ms
            slot.persistent_schedule = outcome.persistent_schedule
            slot.wait_summary = outcome.wait_summary
            slot.finish_scope = None
            return

        if outcome.status is TaskOutcomeStatus.WAITING_FACT:
            slot.waiting_fact_blocked = True
            if outcome.wait_summary:
                slot.fact_wait_summary = outcome.wait_summary
            slot.finish_scope = None
            return

        # COMPLETED
        resolved_scope = outcome.finish_scope or tdesc.finish_scope
        slot.finish_scope = resolved_scope
        slot.finished_day_key = day_key if resolved_scope is FinishScope.DAILY else ""
        slot.wait_summary = ""

    def _normalize_task_event(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
        preempt_timed_out: bool,
        withdrawal_ms: int | None,
    ) -> dict[str, Any] | None:
        mod = self._registry.module_for_task(slot.descriptor.task_id)
        card_name = (mod.descriptor.target_card if mod is not None else "") or "登录与连接"

        timeout_rec: dict[str, Any] | None = None
        if preempt_timed_out and withdrawal_ms is not None:
            effective_budget_ms = (
                slot.descriptor.preempt_withdrawal_timeout_ms
                if slot.descriptor.preempt_withdrawal_timeout_ms is not None
                else self._preempt_timeout_ms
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
            self._preemption_timeouts.append(timeout_rec)

        raw_ev = outcome.event
        if raw_ev is None:
            if timeout_rec is not None:
                return timeout_rec
            if outcome.status is TaskOutcomeStatus.DEGRADED:
                deg_reason = outcome.error_reason or slot.degraded_reason or "子任务可恢复异常"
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
                "waitReason": str(raw_ev.get("waitReason") or raw_ev.get("wait_reason") or ""),
                "errorReason": str(raw_ev.get("errorReason") or raw_ev.get("error_reason") or ""),
                "meta": {"taskId": slot.descriptor.task_id, **dict(raw_ev.get("meta") or {})},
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

    async def _finalize_bootstrap_if_ready(self, ctx: CycleContext, now_ms: int) -> bool:
        if self._baseline_observed:
            return False
        if self._ready_bootstrap_slots(now_ms):
            return False
        if self._observe_hud_on_ledger_fresh:
            await self._fact_store.ensure_facts(
                (FACT_HUD_TOP_BAR, FACT_HUD_BASIC_MATERIALS),
                ctx,
            )
        self._baseline_observed = True
        return True

    def _collect_ready_panel_group_peers(
        self,
        primary_slot: _TaskSlot,
        now_ms: int,
    ) -> tuple[AutonomousTaskUnit, ...]:
        pg = primary_slot.descriptor.panel_group
        if not pg:
            return ()
        peer_slots: list[_TaskSlot] = []
        for slot in self._slots.values():
            td = slot.descriptor
            if td.task_id == primary_slot.descriptor.task_id or td.panel_group != pg:
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, _ = self._derive_slot_state(slot, now_ms)
            if st is not TaskState.READY:
                continue
            if td.requires_facts and self._resolve_fact_prerequisite_slot(slot, now_ms) is not None:
                continue
            unit = self._registry.get_task_unit(td.task_id)
            if unit is None:
                continue
            peer_slots.append(slot)
        peer_slots.sort(key=self._dispatch_sort_key)
        resolved: list[AutonomousTaskUnit] = []
        for s in peer_slots:
            u = self._registry.get_task_unit(s.descriptor.task_id)
            if u is not None:
                resolved.append(u)
        return tuple(resolved)

    async def step_once(
        self,
        ctx: CycleContext,
        *,
        on_task_running: Callable[[TaskDescriptor, CycleContext], Any] | None = None,
        only_task_id: str | None = None,
        manual_trigger: bool = False,
    ) -> TaskStepRecord | None:
        """单步选单并执行 1 个调度任务（含前置事实门控、按需 bootstrap、同 panel_group 共享会话与六阶段执行器）。

        当指定 `only_task_id` 时，严格仅针对该目标任务（及其必要的前置建账/事实提供者）执行一步，
        绝不派发队列中其他常态任务；若 `manual_trigger=True`，则透传手动直接启动上下文并禁用同面板批处理，
        且仅依据本次执行结果重算目标任务自身倒计时。
        """
        if ctx.safety is not None:
            sig = ctx.safety.check_interrupt()
            if sig is not None:
                raise OperationInterruptedError(
                    f"TaskScheduler interrupted before dispatch ({sig})",
                    signal_kind=sig,
                )

        if self._ledger is not None and ctx.ledger is None:
            ctx.ledger = self._ledger
        if ctx.fact_store is None:
            ctx.fact_store = self._fact_store
        if self._rewarded_ad_ledger is not None and ctx.rewarded_ad_ledger is None:
            ctx.rewarded_ad_ledger = self._rewarded_ad_ledger
        self._sync_demand_table_to_context(ctx)
        self._sync_policy_to_context(ctx)

        now_ms = self._now_ms(ctx)
        clean_only_id = str(only_task_id or "").strip() if only_task_id else ""
        baseline_observed = False
        if clean_only_id:
            self._sync_fact_dependencies(now_ms)
            top_sched_opt = self._slots.get(clean_only_id)
            if (
                top_sched_opt is None
                or top_sched_opt.descriptor.role is TaskRole.BOOTSTRAP
                or top_sched_opt.manual_paused
                or top_sched_opt.degraded
                or top_sched_opt.is_running
            ):
                self._discard_manual_trigger(clean_only_id)
                return None
            st_only, _ = self._derive_slot_state(top_sched_opt, now_ms)
            if st_only is not TaskState.READY:
                self._discard_manual_trigger(clean_only_id)
                return None
            top_sched = top_sched_opt
        else:
            self._probe_clean_hud_wakeups_if_needed(ctx, now_ms)
            ready_sched = self._ready_schedulable_slots(now_ms)
            if not ready_sched:
                return None
            top_sched = ready_sched[0]

        target_slot: _TaskSlot
        fact_prereq = self._resolve_fact_prerequisite_slot(top_sched, now_ms)
        if fact_prereq is not None:
            target_slot = fact_prereq
        else:
            if (
                top_sched.descriptor.requires_facts
                and not self._baseline_observed
                and not self._ready_bootstrap_slots(now_ms)
            ):
                baseline_observed = await self._finalize_bootstrap_if_ready(ctx, now_ms)
            target_slot = top_sched

        is_executing_manual_target = bool(
            manual_trigger
            and clean_only_id
            and target_slot.descriptor.task_id == clean_only_id
        )
        if is_executing_manual_target:
            self._discard_manual_trigger(clean_only_id)

        tdesc = target_slot.descriptor
        module = self._registry.module_for_task(tdesc.task_id)
        if module is None:
            return None

        unit = self._registry.get_task_unit(tdesc.task_id)
        if unit is None:
            return None

        # 无视觉端口时对声明了内置前置事实的任务提前通过 FactStore 内置提供者补齐
        if tdesc.requires_facts and ctx.ports is None:
            for req in tdesc.requires_facts:
                if (
                    not self._fact_store.is_fresh(req.fact_key, now_ms=now_ms, day_key=ctx.day_key)
                    and self._fact_store.get_provider_for_fact(req.fact_key) is not None
                ):
                    await self._fact_store.ensure_fact(req.fact_key, ctx)

        peer_units: tuple[AutonomousTaskUnit, ...] = (
            ()
            if is_executing_manual_target
            else self._collect_ready_panel_group_peers(target_slot, now_ms)
        )
        saved_resume = copy.deepcopy(target_slot.resume_context)
        target_slot.is_running = True
        target_slot.running_started_at_ms = now_ms
        target_slot.dwell_started_at_ms = None
        target_slot.preempt_requested_at_ms = None
        target_slot.force_exit_running = False

        def _mark_dwell(ts_override: int | None = None) -> None:
            target_slot.dwell_started_at_ms = (
                self._now_ms(ctx) if ts_override is None else int(ts_override)
            )

        def _get_resume(req_tid: str | None = None) -> dict[str, Any]:
            if req_tid is None or req_tid == tdesc.task_id:
                return copy.deepcopy(saved_resume)
            other = self._slots.get(str(req_tid))
            return copy.deepcopy(other.resume_context) if other is not None else {}

        ctx.set_output(
            SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
            tuple(sorted(self._paused_targets)),
        )
        prev_manual_flag = bool(ctx.get_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, False))
        if manual_trigger:
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, True)
        ctx.bind_task_execution_hooks(
            task_id=tdesc.task_id,
            preempt_check_fn=(
                (lambda: bool(target_slot.force_exit_running or target_slot.manual_paused or target_slot.degraded))
                if manual_trigger
                else (lambda: self.should_preempt_running(now_ms=self._now_ms(ctx)))
            ),
            dwell_start_fn=_mark_dwell,
            resume_ctx_fn=_get_resume,
        )

        if on_task_running is not None:
            maybe_cb = on_task_running(tdesc, ctx)
            if inspect.isawaitable(maybe_cb):
                await maybe_cb

        outcome: TaskExecutionOutcome
        pipeline_report: TaskPipelineReport | None = None
        try:
            card_name = module.descriptor.target_card or "登录与连接"
            pipeline_report = await self._executor.run_task_unit(
                unit,
                ctx,
                allow_panel_batch=not is_executing_manual_target,
                peer_units=peer_units,
                skip_preflight=True,
                module_card=card_name,
            )
            outcome = pipeline_report.outcome
            ctx.executed_tasks.append(tdesc.task_id)
            for peer_tid in outcome.peer_outcomes:
                ctx.executed_tasks.append(str(peer_tid).strip())
            ctx.executed_modules.append(module.descriptor.module_id)
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            target_slot.is_running = False
            target_slot.running_started_at_ms = None
            target_slot.dwell_started_at_ms = None
            target_slot.preempt_requested_at_ms = None
            ctx.bind_task_execution_hooks(task_id=None)
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)
            raise
        except Exception as exc:
            jump_fault = extract_external_jump_fault(
                exc,
                default_reason=f"任务 {tdesc.task_id} 检测到非人工激励广告外跳",
            )
            if jump_fault is not None:
                target_slot.is_running = False
                target_slot.running_started_at_ms = None
                target_slot.dwell_started_at_ms = None
                target_slot.preempt_requested_at_ms = None
                ctx.bind_task_execution_hooks(task_id=None)
                ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)
                if ctx.safety is not None:
                    breaker = await ctx.safety.trigger_circuit_breaker(
                        fault_code=jump_fault.fault_code,
                        reason=jump_fault.reason,
                        stage=f"task_execution:{tdesc.task_id}",
                        frame_bgr=jump_fault.frame_bgr,
                        module=module.descriptor.target_card or "福利",
                        title=jump_fault.title,
                    )
                else:
                    breaker = CircuitBreakerReport(
                        fault_code=jump_fault.fault_code,
                        reason=jump_fault.reason,
                        stage=f"task_execution:{tdesc.task_id}",
                        snapshot_path=None,
                        tripped_at_ms=self._now_ms(ctx),
                        notified=False,
                    )
                raise CircuitBreakerTrippedError(breaker, jump_fault.reason) from exc
            logger.warning(
                "Task execution degraded (task_id=%s account_id=%s): %s",
                tdesc.task_id,
                ctx.account_id,
                exc,
                exc_info=True,
            )
            end_ms = self._now_ms(ctx)
            target_slot.is_running = False
            if ctx.safety is not None and hasattr(ctx.safety, "report_task_degraded"):
                card_name = module.descriptor.target_card or "登录与连接"
                await ctx.safety.report_task_degraded(
                    tdesc.task_id,
                    module_id=module.descriptor.module_id,
                    module_card=card_name,
                    display_name=tdesc.display_name,
                    reason=str(exc) or type(exc).__name__,
                    stage="task_execution",
                    exception_type=type(exc).__name__,
                )
            self.mark_task_degraded(
                tdesc.task_id,
                reason=str(exc) or type(exc).__name__,
                ctx=ctx,
                now_ms=end_ms,
                exception_type=type(exc).__name__,
            )
            ctx.bind_task_execution_hooks(task_id=None)
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)
            outcome = TaskExecutionOutcome.degraded(str(exc) or type(exc).__name__)
            st_after, rsn_after = self._derive_slot_state(target_slot, end_ms)
            return TaskStepRecord(
                task_id=tdesc.task_id,
                role=tdesc.role,
                outcome=outcome,
                state_after=st_after,
                reason_after=rsn_after,
                baseline_observed=baseline_observed,
                display_name=tdesc.display_name,
                module_card=module.descriptor.target_card or "登录与连接",
                started_at_ms=now_ms,
                ended_at_ms=end_ms,
                duration_ms=max(0, end_ms - now_ms),
            )
        finally:
            ctx.set_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, prev_manual_flag)

        end_ms = self._now_ms(ctx)
        preempt_req_ms = target_slot.preempt_requested_at_ms
        withdrawal_ms = (end_ms - preempt_req_ms) if preempt_req_ms is not None else None
        effective_preempt_timeout_ms = (
            tdesc.preempt_withdrawal_timeout_ms
            if tdesc.preempt_withdrawal_timeout_ms is not None
            else self._preempt_timeout_ms
        )
        preempt_timed_out = (
            withdrawal_ms is not None and withdrawal_ms > effective_preempt_timeout_ms
        )

        target_slot.is_running = False
        target_slot.running_started_at_ms = None
        target_slot.dwell_started_at_ms = None
        target_slot.preempt_requested_at_ms = None
        target_slot.force_exit_running = False
        ctx.bind_task_execution_hooks(task_id=None)

        if target_slot.remove_after_running:
            demand_table = self._resolve_demand_table(ctx)
            if demand_table is not None:
                demand_table.clear_source(tdesc.task_id)
            self._slots.pop(tdesc.task_id, None)
            self._sync_fact_dependencies(end_ms)
            return TaskStepRecord(
                task_id=tdesc.task_id,
                role=tdesc.role,
                outcome=outcome,
                state_after=TaskState.FINISHED,
                reason_after="removed",
                preempt_timed_out=preempt_timed_out,
                preempt_withdrawal_ms=withdrawal_ms,
                pipeline_report=pipeline_report,
                display_name=tdesc.display_name,
                module_card=module.descriptor.target_card or "登录与连接",
                started_at_ms=now_ms,
                ended_at_ms=end_ms,
                duration_ms=max(0, end_ms - now_ms),
            )

        self._apply_outcome_to_slot(
            target_slot,
            outcome,
            ctx=ctx,
            now_ms=end_ms,
        )
        for peer_tid, peer_outcome in outcome.peer_outcomes.items():
            clean_ptid = str(peer_tid).strip()
            peer_slot = self._slots.get(clean_ptid)
            if peer_slot is not None and not peer_slot.is_running:
                self._apply_outcome_to_slot(
                    peer_slot,
                    peer_outcome,
                    ctx=ctx,
                    now_ms=end_ms,
                )

        if tdesc.role is TaskRole.BOOTSTRAP:
            if await self._finalize_bootstrap_if_ready(ctx, end_ms):
                baseline_observed = True

        if (
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(tdesc.task_id)
            and outcome.status is not TaskOutcomeStatus.PREEMPTED
        ):
            self._armed_post_triggers.discard(tdesc.task_id)

        if is_executing_manual_target:
            self._finalize_manual_triggered_slot(
                target_slot,
                outcome,
                ctx=ctx,
                now_ms=end_ms,
            )
        else:
            self._finalize_independent_group_if_complete(
                tdesc.task_id,
                outcome,
                ctx=ctx,
                now_ms=end_ms,
            )

        self._sync_fact_dependencies(end_ms)

        primary_ev = self._normalize_task_event(
            target_slot,
            outcome,
            ctx=ctx,
            now_ms=end_ms,
            preempt_timed_out=preempt_timed_out,
            withdrawal_ms=withdrawal_ms,
        )
        all_emitted: list[dict[str, Any]] = []
        if primary_ev is not None:
            all_emitted.append(primary_ev)
        for peer_tid, peer_outcome in outcome.peer_outcomes.items():
            clean_ptid = str(peer_tid).strip()
            peer_slot = self._slots.get(clean_ptid)
            if peer_slot is None:
                continue
            peer_ev = self._normalize_task_event(
                peer_slot,
                peer_outcome,
                ctx=ctx,
                now_ms=end_ms,
                preempt_timed_out=False,
                withdrawal_ms=None,
            )
            if peer_ev is not None:
                all_emitted.append(peer_ev)
        emitted_ev = all_emitted[0] if all_emitted else None
        st_after, rsn_after = self._derive_slot_state(target_slot, end_ms)
        return TaskStepRecord(
            task_id=tdesc.task_id,
            role=tdesc.role,
            outcome=outcome,
            state_after=st_after,
            reason_after=rsn_after,
            preempt_timed_out=preempt_timed_out,
            preempt_withdrawal_ms=withdrawal_ms,
            emitted_event=emitted_ev,
            emitted_events=tuple(all_emitted),
            baseline_observed=baseline_observed,
            pipeline_report=pipeline_report,
            display_name=tdesc.display_name,
            module_card=module.descriptor.target_card or "登录与连接",
            started_at_ms=now_ms,
            ended_at_ms=end_ms,
            duration_ms=max(0, end_ms - now_ms),
        )

    async def drain_until_quiescent(
        self,
        ctx: CycleContext,
        *,
        max_steps: int = 256,
    ) -> list[TaskStepRecord]:
        """连续排空所有可执行任务直至达成队列静止（无 running 且无 ready）。"""
        self.begin_wave()
        records: list[TaskStepRecord] = []
        for _ in range(max(1, int(max_steps))):
            rec = await self.step_once(ctx)
            if rec is None:
                break
            records.append(rec)
        return records


__all__ = [
    "ConfiguredTaskPriority",
    "PREEMPT_WITHDRAWAL_TIMEOUT_MS",
    "TaskRuntimeView",
    "TaskScheduler",
    "TaskStepRecord",
    "detect_changed_task_targets",
    "resolve_configured_task_priorities",
]
