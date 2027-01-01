"""单核扁平化五态任务调度器 `TaskScheduler`、静态优先级解算与安全检查点协作软抢占（ADR-0014 / ADR-0025 / ADR-0027 / Spec #364）。

由四组正交内核协作者组合而成：
- `scheduler_policy.py`：静态配置优先级解算与跨大档位协作软抢占策略；
- `scheduler_coordination.py`：前置事实依赖同步、独立循环组收口与早唤醒汇聚；
- `scheduler_lifecycle.py`：槽位资格刷新、跨日/唤醒/护栏恢复复位与回执落槽；
- `scheduler_projection.py` & `scheduler_dispatch.py`：视图快照投影、事件归一化与单步派发编排。
"""

from __future__ import annotations

import copy
import inspect
import logging
import time
from typing import Any, Callable, Iterable, Mapping

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    CycleLoopPolicy,
    FinishScope,
    GameplayModule,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionOutcome,
    TaskRole,
    TaskState,
)
from backend.engine.core.demand_table import (
    SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY,
    ModuleDemandTable,
)
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_coordination import FactWakeupCoordinator
from backend.engine.core.scheduler_dispatch import TaskStepDispatcher
from backend.engine.core.scheduler_lifecycle import SlotLifecycleCollaborator
from backend.engine.core.scheduler_policy import (
    ConfiguredTaskPriority,
    PriorityPreemptionPolicy,
    TaskSlot,
    resolve_configured_task_priorities,
)
from backend.engine.core.scheduler_projection import (
    PREEMPT_WITHDRAWAL_TIMEOUT_MS,
    TaskRuntimeView,
    TaskStepRecord,
    build_scheduler_snapshot_payload,
    build_task_runtime_view,
    detect_changed_task_targets,
    normalize_task_event,
)
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.rewarded_ad_ledger import (
    get_rewarded_ad_ledger,
    set_rewarded_ad_ledger,
)
from backend.engine.scheduling_projector import SchedulingProjection

logger = logging.getLogger(__name__)

_TaskSlot = TaskSlot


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
        group_wakeup_resolver: Callable[
            [str, CycleContext, int], tuple[int, str] | None
        ]
        | None = None,
    ) -> None:
        self._registry = registry
        self._ledger: Any = None
        self._demand_table: ModuleDemandTable | None = demand_table
        self._rewarded_ad_ledger: Any = rewarded_ad_ledger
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
        self._cycle_loop_policy = cycle_loop_policy

        self._policy = PriorityPreemptionPolicy(
            registry=registry,
            cycle_loop_policy=cycle_loop_policy,
            rewarded_ad_ledger=rewarded_ad_ledger,
        )
        self._coordinator = FactWakeupCoordinator(
            registry=registry,
            fact_store=self._fact_store,
            policy=self._policy,
            cycle_loop_policy=cycle_loop_policy,
            observe_hud_on_ledger_fresh=observe_hud_on_ledger_fresh,
            group_wakeup_resolver=group_wakeup_resolver,
        )
        self._lifecycle = SlotLifecycleCollaborator(
            registry=registry,
            coordinator=self._coordinator,
            cycle_loop_policy=cycle_loop_policy,
        )
        self._dispatcher = TaskStepDispatcher(self)

        self._slots: dict[str, TaskSlot] = {}
        self._paused_targets: set[str] = set()
        self._last_desired_config: Mapping[str, Any] | None = None
        self._last_projection: SchedulingProjection | None = None
        self._last_degradation: Any = None
        self._ready_counter: int = 0
        self._current_day_key: str = ""
        self._preemption_timeouts: list[dict[str, Any]] = []
        self._manual_trigger_queue: list[str] = []
        if ledger is not None:
            self.bind_ledger(ledger)

    # ------------------------------------------------------------------
    # Properties & Bindings
    # ------------------------------------------------------------------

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
    def policy(self) -> PriorityPreemptionPolicy:
        return self._policy

    @property
    def coordinator(self) -> FactWakeupCoordinator:
        return self._coordinator

    @property
    def rewarded_ad_ledger(self) -> Any:
        return self._rewarded_ad_ledger

    @property
    def slots(self) -> dict[str, TaskSlot]:
        return self._slots

    @property
    def paused_targets(self) -> set[str]:
        return self._paused_targets

    @property
    def default_preempt_timeout_ms(self) -> int:
        return self._preempt_timeout_ms

    @property
    def preemption_timeouts(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._preemption_timeouts)

    def bind_rewarded_ad_ledger(self, rewarded_ad_ledger: Any) -> None:
        self._rewarded_ad_ledger = rewarded_ad_ledger
        self._policy.bind_rewarded_ad_ledger(rewarded_ad_ledger)

    def bind_group_wakeup_resolver(
        self,
        resolver: Callable[[str, CycleContext, int], tuple[int, str] | None] | None,
    ) -> None:
        self._coordinator.bind_group_wakeup_resolver(resolver)

    def bind_fact_store(self, fact_store: FactStore) -> None:
        self._fact_store = fact_store
        self._coordinator.bind_fact_store(fact_store)

    def bind_ledger(self, ledger: Any) -> None:
        self._ledger = ledger

    def begin_wave(self) -> None:
        """新波次排空开始前重置本波次独立循环组完成记录。"""
        self._coordinator.begin_wave()

    # ------------------------------------------------------------------
    # Internal Helpers & Dispatch Host Hooks
    # ------------------------------------------------------------------

    def now_ms(self, ctx: CycleContext | None = None) -> int:
        if self._clock_fn is not None:
            return int(self._clock_fn())
        if ctx is not None:
            return ctx.now_ms()
        return int(time.time() * 1000)

    def _now_ms(self, ctx: CycleContext | None = None) -> int:
        return self.now_ms(ctx)

    def _next_ready_seq(self) -> int:
        self._ready_counter += 1
        return self._ready_counter

    def resolve_demand_table(
        self, ctx: CycleContext | None = None
    ) -> ModuleDemandTable | None:
        if self._demand_table is not None:
            return self._demand_table
        if ctx is not None and ctx.demand_table is not None:
            return ctx.demand_table
        return None

    def _resolve_demand_table(
        self, ctx: CycleContext | None = None
    ) -> ModuleDemandTable | None:
        return self.resolve_demand_table(ctx)

    def sync_demand_table_to_context(self, ctx: CycleContext) -> ModuleDemandTable:
        dt = self.resolve_demand_table(ctx)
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

    def sync_policy_to_context(self, ctx: CycleContext) -> None:
        policy = self._cycle_loop_policy
        if policy is not None and getattr(policy, "module_params", None):
            ctx.update_module_params(policy.module_params)

    def derive_slot_state(
        self, slot: _TaskSlot, now_ms: int
    ) -> tuple[TaskState, str]:
        return self._coordinator.derive_slot_state(slot, now_ms)

    def _derive_slot_state(
        self, slot: _TaskSlot, now_ms: int
    ) -> tuple[TaskState, str]:
        return self.derive_slot_state(slot, now_ms)

    def _activate_due_schedules(self, now_ms: int) -> None:
        self._lifecycle.activate_due_schedules(
            slots=self._slots,
            fact_store=self._fact_store,
            now_ms=now_ms,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def _is_target_paused(self, tdesc: TaskDescriptor) -> bool:
        if tdesc.role is TaskRole.BOOTSTRAP:
            return False
        return tdesc.task_id in self._paused_targets or (
            bool(tdesc.priority_group)
            and tdesc.priority_group in self._paused_targets
        )

    def _configured_tier_for_slot(self, slot: _TaskSlot) -> PriorityTier | None:
        return self._policy.configured_tier_for_slot(slot)

    def get_configured_tier(self, task_id: str) -> PriorityTier:
        """返回任意已注册任务在当前期望配置下的基础优先档位。"""
        return self._policy.get_configured_tier(task_id, self._slots)

    def _dispatch_sort_key(self, slot: _TaskSlot) -> tuple[Any, ...]:
        return self._policy.dispatch_sort_key(slot, self._slots)

    def sync_fact_dependencies(self, now_ms: int) -> None:
        self._coordinator.sync_fact_dependencies(
            self._slots,
            now_ms,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def _sync_fact_dependencies(self, now_ms: int) -> None:
        self.sync_fact_dependencies(now_ms)

    def resolve_fact_prerequisite_slot(
        self,
        slot: _TaskSlot,
        now_ms: int,
        visited: set[str] | None = None,
    ) -> _TaskSlot | None:
        return self._coordinator.resolve_fact_prerequisite_slot(
            slot,
            self._slots,
            now_ms,
            visited,
        )

    async def _evaluate_eligibility(
        self,
        module: GameplayModule,
        tdesc: TaskDescriptor,
        ctx: CycleContext,
    ) -> TaskEligibility:
        return await self._lifecycle.evaluate_eligibility(module, tdesc, ctx)

    # ------------------------------------------------------------------
    # Hydration, Eligibility Refresh, Config Hot-Reload & Wake Transitions
    # ------------------------------------------------------------------

    async def hydrate(
        self,
        ctx: CycleContext,
        *,
        paused_targets: Iterable[str] | None = None,
    ) -> None:
        """会话冷启动或首次建队水合：仅将期望配置已启用的玩法纳入活跃队列。"""
        now_ms = self.now_ms(ctx)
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
        elif self._fact_store is not ctx.fact_store and isinstance(
            ctx.fact_store, FactStore
        ):
            self.bind_fact_store(ctx.fact_store)
        if self._rewarded_ad_ledger is not None:
            set_rewarded_ad_ledger(ctx, self._rewarded_ad_ledger)
        else:
            ctx_ad_ledger = get_rewarded_ad_ledger(ctx)
            if ctx_ad_ledger is not None:
                self.bind_rewarded_ad_ledger(ctx_ad_ledger)
        self.sync_demand_table_to_context(ctx)

        self._last_desired_config = ctx.desired_config
        self._last_projection = ctx.projection
        self._last_degradation = ctx.degradation
        self.sync_policy_to_context(ctx)
        self._policy.refresh_priorities(ctx.desired_config, ctx.projection)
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
        now_ms = self.now_ms(ctx)
        day_key = format_shanghai_day(now_ms)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=now_ms, ctx=ctx)
        self._current_day_key = day_key

        self._last_desired_config = ctx.desired_config
        self._last_projection = ctx.projection
        self._last_degradation = ctx.degradation
        self.sync_policy_to_context(ctx)
        self._policy.refresh_priorities(ctx.desired_config, ctx.projection)

        await self._lifecycle.refresh_eligibility(
            slots=self._slots,
            ctx=ctx,
            now_ms=now_ms,
            day_key=day_key,
            reactivate_cycle_ids=reactivate_cycle_ids,
            demand_table=self.resolve_demand_table(ctx),
            is_target_paused_fn=self._is_target_paused,
            discard_manual_trigger_fn=self.discard_manual_trigger,
            next_ready_seq_fn=self._next_ready_seq,
        )
        self.sync_fact_dependencies(now_ms)

    async def apply_config_update(
        self,
        ctx: CycleContext,
        *,
        desired_config: Mapping[str, Any] | None = None,
        projection: SchedulingProjection | None = None,
        changed_task_ids: Iterable[str] = (),
    ) -> None:
        """活跃排空期期望配置热更新：即时同步开关启停、当日配额扩容、finished(cycle) 参数变更重激活与优先级/预留重算。"""
        prev_cfg = (
            ctx.desired_config if isinstance(ctx.desired_config, Mapping) else None
        )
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
        self._lifecycle.apply_cross_day_reset(
            slots=self._slots,
            fact_store=self._fact_store,
            rewarded_ad_ledger=self._rewarded_ad_ledger,
            demand_table=self.resolve_demand_table(ctx),
            new_day_key=new_day_key,
            now_ms=now_ms,
            ctx=ctx,
            next_ready_seq_fn=self._next_ready_seq,
        )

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
        self._coordinator.clear_armed_post_triggers()

        if is_regular_wake:
            self._lifecycle.reset_wave_slots(
                slots=self._slots,
                fact_store=self._fact_store,
                rewarded_ad_ledger=self._rewarded_ad_ledger,
                now_ms=ts,
                ctx=ctx,
                next_ready_seq_fn=self._next_ready_seq,
            )

        self._activate_due_schedules(ts)
        self.sync_fact_dependencies(ts)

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

        excluded = {
            str(tid).strip() for tid in executed_task_ids if str(tid).strip()
        }
        self._lifecycle.reset_wave_slots(
            slots=self._slots,
            fact_store=self._fact_store,
            rewarded_ad_ledger=self._rewarded_ad_ledger,
            now_ms=ts,
            ctx=ctx,
            next_ready_seq_fn=self._next_ready_seq,
            excluded_task_ids=excluded,
            respect_armed_post_triggers=True,
        )
        self._activate_due_schedules(ts)
        self.sync_fact_dependencies(ts)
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
        self._coordinator.clear_armed_post_triggers()

        self._lifecycle.reset_slots_on_guard_recovered(
            slots=self._slots,
            fact_store=self._fact_store,
            demand_table=self.resolve_demand_table(ctx),
            now_ms=ts,
            clear_ephemeral_schedules=clear_ephemeral_schedules,
            next_ready_seq_fn=self._next_ready_seq,
        )
        self._activate_due_schedules(ts)
        self.sync_fact_dependencies(ts)
        if ctx is not None:
            for mod in self._registry.modules:
                hook = getattr(mod, "on_guard_recovered", None)
                if callable(hook):
                    hook(ctx, clear_ephemeral_schedules=clear_ephemeral_schedules)

    # ------------------------------------------------------------------
    # Manual Task Controls: Reactivate / Pause / Degrade / Direct Trigger
    # ------------------------------------------------------------------

    def reactivate_cycle_task(
        self, task_id: str, *, now_ms: int | None = None
    ) -> bool:
        ts = self.now_ms() if now_ms is None else int(now_ms)
        slot = self._slots.get(str(task_id or "").strip())
        if slot is None or slot.finish_scope is not FinishScope.CYCLE:
            return False
        slot.finish_scope = None
        st, _ = self.derive_slot_state(slot, ts)
        if st is TaskState.READY:
            slot.ready_since_ms = ts
            slot.ready_seq = self._next_ready_seq()
        return True

    def clear_daily_finished(
        self, task_id: str, *, now_ms: int | None = None
    ) -> bool:
        ts = self.now_ms() if now_ms is None else int(now_ms)
        slot = self._slots.get(str(task_id or "").strip())
        if slot is None or slot.finish_scope is not FinishScope.DAILY:
            return False
        slot.finish_scope = None
        slot.finished_day_key = ""
        st, _ = self.derive_slot_state(slot, ts)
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
        ts = self.now_ms() if now_ms is None else int(now_ms)
        affected = self._lifecycle.set_task_paused(
            target_id=target_id,
            paused=paused,
            slots=self._slots,
            paused_targets=self._paused_targets,
            demand_table=self.resolve_demand_table(),
            now_ms=ts,
            discard_manual_trigger_fn=self.discard_manual_trigger,
            next_ready_seq_fn=self._next_ready_seq,
        )
        self.sync_fact_dependencies(ts)
        return affected

    def paused_target_ids(self) -> tuple[str, ...]:
        """导出供 `paused_tasks_json` 持久化的规范折叠分组/任务 ID 有序元组。"""
        return self._lifecycle.paused_target_ids(self._paused_targets)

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
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        self._lifecycle.mark_task_degraded(
            task_id=task_id,
            reason=reason,
            slots=self._slots,
            demand_table=self.resolve_demand_table(ctx),
            ctx=ctx,
            now_ms=ts,
            stage=stage,
            exception_type=exception_type,
            snapshot_path=snapshot_path,
        )
        self.sync_fact_dependencies(ts)

    def clear_task_degradation(
        self,
        target_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """解除单个子任务（含单贸易泊位或 bootstrap）或整组的当前会话任务降级，按正交优先序恢复目标态。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        cleared = self._lifecycle.clear_task_degradation(
            target_id=target_id,
            slots=self._slots,
            ctx=ctx,
            now_ms=ts,
            next_ready_seq_fn=self._next_ready_seq,
        )
        self.sync_fact_dependencies(ts)
        return cleared

    def discard_manual_trigger(self, task_id: str) -> None:
        clean_id = str(task_id or "").strip()
        if not clean_id:
            return
        self._manual_trigger_queue = [
            tid for tid in self._manual_trigger_queue if tid != clean_id
        ]
        slot = self._slots.get(clean_id)
        if slot is not None:
            slot.manual_trigger_pending = False

    def pending_manual_trigger_ids(self) -> tuple[str, ...]:
        """返回当前排队等待一键直接启动的任务 ID 有序元组。"""
        active: list[str] = []
        for tid in self._manual_trigger_queue:
            slot = self._slots.get(tid)
            if (
                slot is None
                or slot.manual_paused
                or slot.descriptor.role is TaskRole.BOOTSTRAP
            ):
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
        self.discard_manual_trigger(task_id)

    def request_manual_trigger(
        self,
        task_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[TaskDescriptor, bool, bool]:
        """登记单任务一键直接启动（绕过等待定时与今日完结限制、顺带解除局部降级；绝不唤醒其他任务）。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        result = self._lifecycle.request_manual_trigger(
            task_id=task_id,
            slots=self._slots,
            manual_trigger_queue=self._manual_trigger_queue,
            ctx=ctx,
            now_ms=ts,
            next_ready_seq_fn=self._next_ready_seq,
        )
        if not result[2]:
            self.sync_fact_dependencies(ts)
        return result

    def prepare_for_manual_trigger_wave(
        self,
        *,
        task_id: str,
        now_ms: int,
        ctx: CycleContext | None = None,
    ) -> bool:
        """从休眠/休息态唤醒执行单个手动触发任务前的最小纯内存预处理。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        if self._current_day_key and day_key != self._current_day_key:
            self._apply_cross_day_reset(day_key, now_ms=ts, ctx=ctx)
        self._current_day_key = day_key
        self.begin_wave()

        ok = self._lifecycle.prepare_for_manual_trigger_wave(
            task_id=task_id,
            slots=self._slots,
            fact_store=self._fact_store,
            rewarded_ad_ledger=self._rewarded_ad_ledger,
            now_ms=ts,
            ctx=ctx,
            discard_manual_trigger_fn=self.discard_manual_trigger,
            next_ready_seq_fn=self._next_ready_seq,
        )
        if ok:
            self.sync_fact_dependencies(ts)
        return ok

    # ------------------------------------------------------------------
    # Queue State, Wakeup Queries, Preemption & Snapshot Projection
    # ------------------------------------------------------------------

    def _running_slot(self) -> _TaskSlot | None:
        for slot in self._slots.values():
            if slot.is_running:
                return slot
        return None

    def ready_schedulable_slots(self, now_ms: int) -> list[_TaskSlot]:
        self._activate_due_schedules(now_ms)
        self.sync_fact_dependencies(now_ms)
        return self._policy.select_ready_schedulable_slots(
            self._slots,
            now_ms,
            derive_state_fn=self.derive_slot_state,
        )

    def _ready_schedulable_slots(self, now_ms: int) -> list[_TaskSlot]:
        return self.ready_schedulable_slots(now_ms)

    def ready_bootstrap_slots(self, now_ms: int) -> list[_TaskSlot]:
        return self._coordinator.ready_bootstrap_slots(
            self._slots,
            now_ms,
            activate_due_fn=self._activate_due_schedules,
        )

    @property
    def is_quiescent(self) -> bool:
        """核心硬不变量：无 running 且无 ready 常态调度任务严格等价于队列静止。"""
        now_ms = self.now_ms()
        if self._running_slot() is not None:
            return False
        return len(self.ready_schedulable_slots(now_ms)) == 0

    def has_ready_schedulable_tasks(self, *, now_ms: int | None = None) -> bool:
        """纯内存判定是否存在可立即派发的 ready 常态任务（绝不触碰窗口或截屏端口）。"""
        ts = self.now_ms() if now_ms is None else int(now_ms)
        return len(self.ready_schedulable_slots(ts)) > 0

    def would_have_ready_after_guard_recovery(
        self,
        *,
        now_ms: int,
        clear_ephemeral_schedules: bool = False,
    ) -> bool:
        """纯内存只读预测：若在此刻执行护栏恢复清场，是否会产生至少 1 个 ready 常态任务。"""
        return self._coordinator.would_have_ready_after_guard_recovery(
            self._slots,
            now_ms=now_ms,
            current_day_key=self._current_day_key,
            clear_ephemeral_schedules=clear_ephemeral_schedules,
        )

    def has_due_or_ready_p0(
        self,
        *,
        now_ms: int | None = None,
        ctx: CycleContext | None = None,
    ) -> bool:
        """纯内存判定在 now_ms 时刻（含跨日检查）是否已存在到期或就绪的 P0 任务（供托管窗首抖动豁免使用）。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        return self._coordinator.has_due_or_ready_p0(
            self._slots,
            now_ms=ts,
            current_day_key=self._current_day_key,
        )

    async def recheck_idle_fill_before_quiescence(
        self,
        ctx: CycleContext,
        *,
        rechecked_task_ids: set[str],
        now_ms: int | None = None,
    ) -> list[str]:
        """临近队列静止前的主动补采空闲补满兜底复检。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        return await self._coordinator.recheck_idle_fill_before_quiescence(
            self._slots,
            ctx,
            rechecked_task_ids=rechecked_task_ids,
            now_ms=ts,
            reactivate_cycle_fn=lambda tid, t: self.reactivate_cycle_task(
                tid, now_ms=t
            ),
        )

    def wake_scheduled_tasks_from_clean_hud(
        self,
        ctx: CycleContext,
        hud_frame: Any,
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        """活跃波次持有干净主界面帧时，通用调用 `should_wake_from_clean_hud` 提前唤醒等待定时任务（零模块硬编码）。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        return self._coordinator.wake_scheduled_tasks_from_clean_hud(
            self._slots,
            ctx,
            hud_frame,
            now_ms=ts,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def probe_clean_hud_wakeups_if_needed(
        self, ctx: CycleContext, now_ms: int
    ) -> list[str]:
        return self._coordinator.probe_clean_hud_wakeups_if_needed(
            self._slots,
            ctx,
            now_ms,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def earliest_p0_schedule_wake_ms(
        self, *, now_ms: int | None = None
    ) -> int | None:
        """返回仅 P0 档活跃 waiting_schedule 任务的最早唤醒时间戳（P1~P3 定时等待不截断休眠）。"""
        ts = self.now_ms() if now_ms is None else int(now_ms)
        return self._coordinator.earliest_p0_schedule_wake_ms(self._slots, now_ms=ts)

    def earliest_any_schedule_wake_ms(
        self,
        *,
        now_ms: int | None = None,
        include_due: bool = False,
    ) -> int | None:
        """返回全部活跃非 BOOTSTRAP `waiting_schedule` 槽位（含单模块独立循环与定时冷却）的最早唤醒时刻。"""
        ts = self.now_ms() if now_ms is None else int(now_ms)
        return self._coordinator.earliest_any_schedule_wake_ms(
            self._slots,
            now_ms=ts,
            include_due=include_due,
        )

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
        return self._coordinator.schedule_independent_loop_group(
            self._slots,
            group_id,
            wake_at_ms=wake_at_ms,
            wait_summary=wait_summary,
        )

    def arm_post_completion_triggers(
        self,
        group_id: str,
        *,
        ctx: CycleContext | None = None,
        now_ms: int | None = None,
    ) -> tuple[str, ...]:
        """在触发源循环组正常收尾后，失效声明前置事实并武装对应的后置条件任务。"""
        ts = self.now_ms(ctx) if now_ms is None else int(now_ms)
        return self._coordinator.arm_post_completion_triggers(
            self._slots,
            group_id,
            now_ms=ts,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def finalize_independent_group_if_complete(
        self,
        task_id: str,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        self._coordinator.finalize_independent_group_if_complete(
            self._slots,
            task_id,
            outcome,
            ctx=ctx,
            now_ms=now_ms,
            next_ready_seq_fn=self._next_ready_seq,
        )

    def finalize_manual_triggered_slot(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        self._coordinator.finalize_manual_triggered_slot(
            slot,
            outcome,
            ctx=ctx,
            now_ms=now_ms,
        )

    def earliest_higher_priority_schedule_wake_ms(
        self,
        *,
        reference_task_id: str,
        now_ms: int | None = None,
        include_p0: bool = False,
        fallback_tier: PriorityTier | None = None,
    ) -> int | None:
        """返回严格高于参考任务基础配置大档（`configured_tier`）的活跃 `waiting_schedule` 最早未来唤醒时刻。"""
        ts = self.now_ms() if now_ms is None else int(now_ms)
        return self._policy.earliest_higher_priority_schedule_wake_ms(
            self._slots,
            reference_task_id=reference_task_id,
            now_ms=ts,
            include_p0=include_p0,
            fallback_tier=fallback_tier,
            derive_state_fn=self.derive_slot_state,
        )

    def should_preempt_running(self, *, now_ms: int | None = None) -> bool:
        """内层协作软抢占判定：仅严格跨大档位触发；15s 最小驻留防抖窗对 P0 永久豁免。"""
        running = self._running_slot()
        if running is None:
            return False
        ts = self.now_ms() if now_ms is None else int(now_ms)
        decision = self._policy.should_preempt_running(
            running,
            self.ready_schedulable_slots,
            now_ms=ts,
            fact_store=self._fact_store,
            has_fact_prerequisite_fn=lambda slot, t: (
                self.resolve_fact_prerequisite_slot(slot, t) is not None
            ),
        )
        if decision and running.preempt_requested_at_ms is None:
            running.preempt_requested_at_ms = ts
        return decision

    def get_task_view(
        self, task_id: str, *, now_ms: int | None = None
    ) -> TaskRuntimeView:
        clean_id = str(task_id or "").strip()
        slot = self._slots.get(clean_id)
        if slot is None:
            raise KeyError(f"任务 {clean_id!r} 当前不在活跃调度队列中")
        ts = self.now_ms() if now_ms is None else int(now_ms)
        self.sync_fact_dependencies(ts)
        return build_task_runtime_view(
            slot,
            now_ms=ts,
            derive_state_fn=self.derive_slot_state,
            configured_tier_fn=self._configured_tier_for_slot,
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
        """构建供 `runtime_snapshots` 与 `evt-state.scheduler` 输出的结构化载荷。"""
        ts = self.now_ms() if now_ms is None else int(now_ms)
        self._activate_due_schedules(ts)
        running = self._running_slot()
        has_ready = (
            False
            if (queue_state is not None or running is not None)
            else bool(self.ready_schedulable_slots(ts))
        )
        return build_scheduler_snapshot_payload(
            slots=self._slots,
            now_ms=ts,
            running_slot=running,
            dispatch_sort_key=self._dispatch_sort_key,
            derive_state_fn=self.derive_slot_state,
            configured_tier_fn=self._configured_tier_for_slot,
            has_ready_schedulable=has_ready,
            queue_state=queue_state,
            next_wake_at_ms=next_wake_at_ms,
            next_wake_kind=next_wake_kind,
            demand_table=demand_table if demand_table is not None else self._demand_table,
            projection=projection if projection is not None else self._last_projection,
            paused_targets=self._paused_targets,
            degradation=degradation if degradation is not None else self._last_degradation,
            registry=self._registry,
        )

    # ------------------------------------------------------------------
    # Step Dispatch & Quiescent Drain
    # ------------------------------------------------------------------

    def apply_outcome_to_slot(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        self._lifecycle.apply_outcome_to_slot(
            slot=slot,
            outcome=outcome,
            ctx=ctx,
            now_ms=now_ms,
            demand_table=self.resolve_demand_table(ctx),
            mark_task_degraded_fn=self.mark_task_degraded,
        )

    def _apply_outcome_to_slot(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        self.apply_outcome_to_slot(slot, outcome, ctx=ctx, now_ms=now_ms)

    def normalize_task_event(
        self,
        slot: _TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
        preempt_timed_out: bool,
        withdrawal_ms: int | None,
    ) -> dict[str, Any] | None:
        _ = ctx
        return normalize_task_event(
            slot=slot,
            outcome=outcome,
            registry=self._registry,
            now_ms=now_ms,
            preempt_timed_out=preempt_timed_out,
            withdrawal_ms=withdrawal_ms,
            default_preempt_timeout_ms=self._preempt_timeout_ms,
            preemption_timeouts_sink=self._preemption_timeouts,
        )

    async def finalize_bootstrap_if_ready(
        self, ctx: CycleContext, now_ms: int
    ) -> bool:
        return await self._coordinator.finalize_bootstrap_if_ready(
            self._slots,
            ctx,
            now_ms,
            activate_due_fn=self._activate_due_schedules,
        )

    def collect_ready_panel_group_peers(
        self,
        primary_slot: _TaskSlot,
        now_ms: int,
    ) -> tuple[AutonomousTaskUnit, ...]:
        return self._policy.collect_ready_panel_group_peers(
            primary_slot,
            self._slots,
            now_ms,
            derive_state_fn=self.derive_slot_state,
            has_fact_prerequisite_fn=lambda slot, ts: (
                self.resolve_fact_prerequisite_slot(slot, ts) is not None
            ),
        )

    async def step_once(
        self,
        ctx: CycleContext,
        *,
        on_task_running: Callable[[TaskDescriptor, CycleContext], Any] | None = None,
        only_task_id: str | None = None,
        manual_trigger: bool = False,
    ) -> TaskStepRecord | None:
        """单步选单并执行 1 个调度任务（含前置事实门控、按需 bootstrap、同 panel_group 共享会话与六阶段执行器）。"""
        return await self._dispatcher.step_once(
            ctx,
            on_task_running=on_task_running,
            only_task_id=only_task_id,
            manual_trigger=manual_trigger,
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
    "FactWakeupCoordinator",
    "PREEMPT_WITHDRAWAL_TIMEOUT_MS",
    "PriorityPreemptionPolicy",
    "SlotLifecycleCollaborator",
    "TaskRuntimeView",
    "TaskScheduler",
    "TaskSlot",
    "TaskStepDispatcher",
    "TaskStepRecord",
    "detect_changed_task_targets",
    "resolve_configured_task_priorities",
]
