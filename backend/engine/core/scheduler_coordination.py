"""扁平任务调度器前置事实依赖协调、干净 HUD 早醒探针与独立循环组唤醒协调器（Spec #330 / #350）。

职责边界：
- 纯调度内核协作者，严禁反向导入 `backend.engine.modules.*`；
- 统一收口 `FactStore` 依赖同步与前置提供者槽位解析、离线内置事实按需补齐、bootstrap 建账收尾、
  干净主界面帧早醒探针、P0/全量定时唤醒时刻查询、单模块独立循环组完成收口与后置条件任务武装。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    CycleLoopPolicy,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    TaskState,
    WaitingReason,
)
from backend.engine.core.fact_store import (
    FACT_HUD_BASIC_MATERIALS,
    FACT_HUD_TOP_BAR,
    FactStore,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_policy import (
    PriorityPreemptionPolicy,
    TaskSlot,
    derive_slot_state,
)
from backend.engine.core.time_window import format_shanghai_day

_FACT_BLOCK_REASON_LABELS: dict[str, str] = {
    "fact_provider_disabled": "提供者未开启",
    "fact_provider_degraded": "提供者已降级",
    "fact_provider_paused": "提供者已暂停",
    "fact_provider_waiting": "提供者等待中",
    "fact_not_produced": "提供者未产出该事实",
    "fact_provider_unavailable": "无可用提供者",
    "fact_dependency_cycle": "前置事实循环依赖",
}


class FactWakeupCoordinator:
    """前置事实依赖、独立循环组冷却收口、后置任务武装与干净 HUD 早醒协调器。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        fact_store: FactStore,
        policy: PriorityPreemptionPolicy,
        cycle_loop_policy: CycleLoopPolicy | None = None,
        observe_hud_on_ledger_fresh: bool = False,
        group_wakeup_resolver: Callable[[str, CycleContext, int], tuple[int, str] | None] | None = None,
    ) -> None:
        self._registry = registry
        self._fact_store = fact_store
        self._policy = policy
        self._cycle_loop_policy = cycle_loop_policy
        self._observe_hud_on_ledger_fresh = bool(observe_hud_on_ledger_fresh)
        self._group_wakeup_resolver = group_wakeup_resolver

        self._baseline_observed: bool = False
        self._armed_post_triggers: set[str] = set()
        self._completed_groups_this_wave: set[str] = set()
        self._group_had_completed_this_wave: set[str] = set()
        self._group_had_degraded_this_wave: set[str] = set()

    @property
    def fact_store(self) -> FactStore:
        return self._fact_store

    def bind_fact_store(self, fact_store: FactStore) -> None:
        self._fact_store = fact_store

    @property
    def group_wakeup_resolver(
        self,
    ) -> Callable[[str, CycleContext, int], tuple[int, str] | None] | None:
        return self._group_wakeup_resolver

    def bind_group_wakeup_resolver(
        self,
        resolver: Callable[[str, CycleContext, int], tuple[int, str] | None] | None,
    ) -> None:
        self._group_wakeup_resolver = resolver

    @property
    def baseline_observed(self) -> bool:
        return self._baseline_observed

    def reset_baseline_observed(self) -> None:
        self._baseline_observed = False

    def begin_wave(self) -> None:
        """新波次排空开始前重置本波次独立循环组完成记录。"""
        self._completed_groups_this_wave.clear()
        self._group_had_completed_this_wave.clear()
        self._group_had_degraded_this_wave.clear()

    def clear_armed_post_triggers(self) -> None:
        self._armed_post_triggers.clear()

    def arm_post_trigger_task(self, task_id: str) -> None:
        if (
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(task_id)
        ):
            self._armed_post_triggers.add(task_id)

    def disarm_post_trigger_task(self, task_id: str) -> None:
        self._armed_post_triggers.discard(task_id)

    def is_post_trigger_armed(self, task_id: str) -> bool:
        return task_id in self._armed_post_triggers

    def discard_completed_group_for_task(self, task_id: str) -> None:
        if self.is_independent_loop_mode() and self._cycle_loop_policy is not None:
            gid = self._cycle_loop_policy.group_for_task(task_id)
            if gid:
                self._completed_groups_this_wave.discard(gid)

    def is_independent_loop_mode(self) -> bool:
        return bool(
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.independent_module_loops
        )

    def is_unarmed_post_trigger(self, task_id: str) -> bool:
        return bool(
            self._cycle_loop_policy is not None
            and self._cycle_loop_policy.is_post_triggered_task(task_id)
            and task_id not in self._armed_post_triggers
        )

    def is_group_completed_this_wave(self, task_id: str) -> bool:
        if not self.is_independent_loop_mode() or not self._completed_groups_this_wave:
            return False
        assert self._cycle_loop_policy is not None
        gid = self._cycle_loop_policy.group_for_task(task_id)
        return gid is not None and gid in self._completed_groups_this_wave

    def derive_slot_state(self, slot: TaskSlot, now_ms: int) -> tuple[TaskState, str]:
        return derive_slot_state(
            slot,
            now_ms,
            group_completed_this_wave=self.is_group_completed_this_wave(
                slot.descriptor.task_id
            ),
        )

    def task_providers_for_fact(self, fact_key: str) -> list[TaskDescriptor]:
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

    def task_provider_status_for_fact(
        self,
        fact_key: str,
        slots: Mapping[str, TaskSlot],
        now_ms: int,
    ) -> tuple[bool, str]:
        providers = self.task_providers_for_fact(fact_key)
        if not providers:
            return False, "fact_provider_unavailable"
        last_reason = "fact_provider_disabled"
        for p_desc in providers:
            p_slot = slots.get(p_desc.task_id)
            if p_slot is None:
                last_reason = "fact_provider_disabled"
                continue
            if p_slot.degraded:
                last_reason = "fact_provider_degraded"
                continue
            if p_slot.manual_paused:
                last_reason = "fact_provider_paused"
                continue
            st, _rsn = self.derive_slot_state(p_slot, now_ms)
            if st is TaskState.READY or p_slot.is_running:
                return True, ""
            if st is TaskState.FINISHED:
                last_reason = "fact_not_produced"
            elif st is TaskState.WAITING:
                last_reason = "fact_provider_waiting"
        return False, last_reason

    def sync_fact_dependencies(
        self,
        slots: Mapping[str, TaskSlot],
        now_ms: int,
        *,
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        """同步各任务对声明式前置事实硬依赖的阻塞/解锁状态（软依赖绝不阻塞）。"""
        day_key = format_shanghai_day(now_ms)
        for slot in slots.values():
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
                task_provider_status_fn=lambda fk: self.task_provider_status_for_fact(
                    fk, slots, now_ms
                ),
            )
            if check.is_hard_blocked:
                slot.waiting_fact_blocked = True
                slot.fact_block_reasons = dict(check.missing_hard_blocked)
                parts = [
                    f"{fk}（{_FACT_BLOCK_REASON_LABELS.get(rc, rc)}）"
                    for fk, rc in check.missing_hard_blocked.items()
                ]
                slot.fact_wait_summary = "等待前置事实：" + "、".join(parts)
            else:
                was_blocked = slot.waiting_fact_blocked
                slot.waiting_fact_blocked = False
                slot.fact_block_reasons.clear()
                slot.fact_wait_summary = ""
                if was_blocked:
                    st, _ = self.derive_slot_state(slot, now_ms)
                    if st is TaskState.READY:
                        slot.ready_since_ms = now_ms
                        slot.ready_seq = next_ready_seq_fn()

    def resolve_fact_prerequisite_slot(
        self,
        slot: TaskSlot,
        slots: Mapping[str, TaskSlot],
        now_ms: int,
        visited: set[str] | None = None,
    ) -> TaskSlot | None:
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
            for p_desc in self.task_providers_for_fact(req.fact_key):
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
                        if self._policy.should_use_stage_order():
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
                                slot_tier = self._policy.configured_tier_for_slot(slot)
                                prov_rank = self._policy.module_highest_priority_rank(
                                    prov_mod.descriptor.module_id,
                                    slots,
                                )
                                if (
                                    slot_tier is not None
                                    and prov_rank is not None
                                    and prov_rank > slot_tier.rank
                                ):
                                    continue
                if p_desc.task_id in seen:
                    continue
                p_slot = slots.get(p_desc.task_id)
                if p_slot is None or p_slot.manual_paused or p_slot.degraded or p_slot.is_running:
                    continue
                st, _ = self.derive_slot_state(p_slot, now_ms)
                if st is TaskState.READY:
                    deeper = self.resolve_fact_prerequisite_slot(p_slot, slots, now_ms, seen)
                    return deeper if deeper is not None else p_slot
        return None

    def ready_bootstrap_slots(
        self,
        slots: Mapping[str, TaskSlot],
        now_ms: int,
        *,
        activate_due_fn: Callable[[int], None] | None = None,
    ) -> list[TaskSlot]:
        """返回当前就绪的 BOOTSTRAP 槽位（活跃独占时间窗内禁止启动被压制的建账任务）。"""
        if activate_due_fn is not None:
            activate_due_fn(now_ms)
        ready = [
            slot
            for slot in slots.values()
            if slot.descriptor.role is TaskRole.BOOTSTRAP
            and not self._policy.is_suppressed_by_exclusive_window(
                slot.descriptor.task_id, now_ms
            )
            and self.derive_slot_state(slot, now_ms)[0] is TaskState.READY
        ]
        ready.sort(
            key=lambda s: (
                s.descriptor.default_order,
                s.reg_order,
                s.descriptor.task_id,
            )
        )
        return ready

    async def finalize_bootstrap_if_ready(
        self,
        slots: Mapping[str, TaskSlot],
        ctx: CycleContext,
        now_ms: int,
        *,
        activate_due_fn: Callable[[int], None] | None = None,
    ) -> bool:
        """当所有就绪 BOOTSTRAP 槽位完成后，按需观测顶栏与基础原料基线事实并标记本波基线已建立。"""
        if self._baseline_observed:
            return False
        if self.ready_bootstrap_slots(slots, now_ms, activate_due_fn=activate_due_fn):
            return False
        if self._observe_hud_on_ledger_fresh:
            await self._fact_store.ensure_facts(
                (FACT_HUD_TOP_BAR, FACT_HUD_BASIC_MATERIALS),
                ctx,
            )
        self._baseline_observed = True
        return True

    async def ensure_builtin_facts_for_offline_task(
        self,
        tdesc: TaskDescriptor,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        """无视觉端口时对声明了内置前置事实的任务提前通过 FactStore 内置提供者补齐。"""
        if not tdesc.requires_facts or ctx.ports is not None:
            return
        for req in tdesc.requires_facts:
            if (
                not self._fact_store.is_fresh(req.fact_key, now_ms=now_ms, day_key=ctx.day_key)
                and self._fact_store.get_provider_for_fact(req.fact_key) is not None
            ):
                await self._fact_store.ensure_fact(req.fact_key, ctx)

    def wake_scheduled_tasks_from_clean_hud(
        self,
        slots: Mapping[str, TaskSlot],
        ctx: CycleContext,
        hud_frame: Any,
        *,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> list[str]:
        """活跃波次持有干净主界面帧时，通用调用 `should_wake_from_clean_hud` 提前唤醒等待定时任务（零模块硬编码）。"""
        if hud_frame is None:
            return []
        ts = int(now_ms)
        woken: list[str] = []
        for slot in slots.values():
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, reason = self.derive_slot_state(slot, ts)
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
            slot.ready_seq = next_ready_seq_fn()
            woken.append(tdesc.task_id)
        return woken

    def probe_clean_hud_wakeups_if_needed(
        self,
        slots: Mapping[str, TaskSlot],
        ctx: CycleContext,
        now_ms: int,
        *,
        next_ready_seq_fn: Callable[[], int],
    ) -> list[str]:
        """仅当存在覆写了 `should_wake_from_clean_hud` 的 `WAITING_SCHEDULE` 槽位时探测干净主界面帧。"""
        has_probe_waiter = False
        for slot in slots.values():
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, reason = self.derive_slot_state(slot, now_ms)
            if st is not TaskState.WAITING or reason != WaitingReason.WAITING_SCHEDULE.value:
                continue
            unit = self._registry.get_task_unit(slot.descriptor.task_id)
            if unit is None:
                continue
            if (
                getattr(
                    type(unit),
                    "should_wake_from_clean_hud",
                    BaseAutonomousTask.should_wake_from_clean_hud,
                )
                is not BaseAutonomousTask.should_wake_from_clean_hud
            ):
                has_probe_waiter = True
                break
        if not has_probe_waiter:
            return []
        hud_frame = (
            getattr(ctx.safety, "last_clean_hud_frame", None) if ctx.safety is not None else None
        )
        if hud_frame is None and ctx.ports is not None:
            try:
                captured = ctx.ports.window.capture_frame()
                if ctx.ports.vision.check_clean_hud(captured.frame_bgr).is_clean_hud:
                    hud_frame = captured
            except RuntimeError:
                hud_frame = None
        if hud_frame is None:
            return []
        return self.wake_scheduled_tasks_from_clean_hud(
            slots,
            ctx,
            hud_frame,
            now_ms=now_ms,
            next_ready_seq_fn=next_ready_seq_fn,
        )

    def earliest_p0_schedule_wake_ms(
        self,
        slots: Mapping[str, TaskSlot],
        *,
        now_ms: int,
    ) -> int | None:
        """返回仅 P0 档活跃 waiting_schedule 任务的最早唤醒时间戳（P1~P3 定时等待不截断休眠）。"""
        return self._policy.earliest_matching_schedule_wake_ms(
            slots,
            lambda _slot, eff_tier: eff_tier is PriorityTier.P0,
            now_ms=now_ms,
            derive_state_fn=self.derive_slot_state,
        )

    def earliest_any_schedule_wake_ms(
        self,
        slots: Mapping[str, TaskSlot],
        *,
        now_ms: int,
        include_due: bool = False,
    ) -> int | None:
        """返回全部活跃非 BOOTSTRAP `waiting_schedule` 槽位（含单模块独立循环与定时冷却）的最早唤醒时刻。"""
        ts = int(now_ms)
        earliest: int | None = None
        for slot in slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if self._policy.is_suppressed_by_exclusive_window(
                slot.descriptor.task_id, ts
            ):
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
        exclusive_end_ms = self._policy.earliest_exclusive_window_end_ms(ts)
        if exclusive_end_ms is not None:
            if earliest is None or exclusive_end_ms < earliest:
                earliest = exclusive_end_ms
        return earliest

    def would_have_ready_after_guard_recovery(
        self,
        slots: Mapping[str, TaskSlot],
        *,
        now_ms: int,
        current_day_key: str,
        clear_ephemeral_schedules: bool = False,
    ) -> bool:
        """纯内存只读预测：若在此刻执行护栏恢复清场，是否会产生至少 1 个 ready 常态任务。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        cross_day = bool(current_day_key and day_key != current_day_key)
        independent = self.is_independent_loop_mode()
        for slot in slots.values():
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
        slots: Mapping[str, TaskSlot],
        *,
        now_ms: int,
        current_day_key: str,
    ) -> bool:
        """纯内存判定在 now_ms 时刻（含跨日检查）是否已存在到期或就绪的 P0 任务（供托管窗首抖动豁免使用）。"""
        ts = int(now_ms)
        day_key = format_shanghai_day(ts)
        cross_day = bool(current_day_key and day_key != current_day_key)
        for slot in slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if self.is_unarmed_post_trigger(slot.descriptor.task_id):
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
            cfg_tier = self._policy.configured_tier_for_slot(slot)
            if cfg_tier is PriorityTier.P0:
                return True
        return False

    async def recheck_idle_fill_before_quiescence(
        self,
        slots: Mapping[str, TaskSlot],
        ctx: CycleContext,
        *,
        rechecked_task_ids: set[str],
        now_ms: int,
        reactivate_cycle_fn: Callable[[str, int], bool],
    ) -> list[str]:
        """临近队列静止前的主动补采空闲补满兜底复检：
        若仍有未满仓基础原料且本波未因耗氧 / 300s 驻留上限 / no_progress / stock_cap 完结，重激活至多一轮兜底补满。"""
        if (
            self._cycle_loop_policy is not None
            and not self._cycle_loop_policy.allow_idle_fill_recheck
        ):
            return []
        ts = int(now_ms)
        candidates: list[TaskSlot] = []
        for slot in slots.values():
            tdesc = slot.descriptor
            if not tdesc.idle_fill_before_quiescence:
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            if tdesc.task_id in rechecked_task_ids:
                continue
            st, rsn = self.derive_slot_state(slot, ts)
            if st is TaskState.FINISHED and rsn == FinishScope.CYCLE.value:
                candidates.append(slot)

        if not candidates:
            return []

        candidates = self._policy.sort_schedulable_slots(candidates, slots)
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
            if reactivate_cycle_fn(tdesc.task_id, ts):
                rechecked_task_ids.add(tdesc.task_id)
                reactivated.append(tdesc.task_id)

        return reactivated

    def schedule_independent_loop_group(
        self,
        slots: Mapping[str, TaskSlot],
        group_id: str,
        *,
        wake_at_ms: int,
        wait_summary: str = "",
    ) -> tuple[str, ...]:
        """将指定单模块独立循环组内活跃槽位统一挂起至独立下次唤醒时刻（非持久化，护栏恢复可重建账）。"""
        policy = self._cycle_loop_policy
        if policy is None:
            return ()
        members = policy.group_task_ids(group_id)
        if not members:
            return ()
        scheduled: list[str] = []
        target_wake = int(wake_at_ms)
        for tid in members:
            slot = slots.get(tid)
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
        slots: Mapping[str, TaskSlot],
        group_id: str,
        *,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> tuple[str, ...]:
        """在触发源循环组正常收尾后，失效声明前置事实并武装对应的后置条件任务。"""
        policy = self._cycle_loop_policy
        if policy is None:
            return ()
        targets = policy.post_triggers_for_group(group_id)
        if not targets:
            return ()
        ts = int(now_ms)
        for fact_key in policy.post_completion_invalidate_facts:
            self._fact_store.invalidate_fact(fact_key)

        armed: list[str] = []
        for tid in targets:
            slot = slots.get(tid)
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
            slot.ready_seq = next_ready_seq_fn()
            armed.append(tid)
        self.sync_fact_dependencies(slots, ts, next_ready_seq_fn=next_ready_seq_fn)
        return tuple(armed)

    def _resolve_group_wakeup(
        self,
        group_id: str,
        ctx: CycleContext,
        now_ms: int,
        policy: CycleLoopPolicy,
    ) -> tuple[int, str]:
        if self._group_wakeup_resolver is not None:
            resolved = self._group_wakeup_resolver(group_id, ctx, now_ms)
            if resolved is not None:
                return int(resolved[0]), str(resolved[1] or "")
        fallback_ms = int(now_ms) + int(
            round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
        )
        return fallback_ms, "fallback_5m"

    def finalize_independent_group_if_complete(
        self,
        slots: Mapping[str, TaskSlot],
        task_id: str,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        """单模块独立循环组内所有活跃常态任务执行完毕后，写入独立唤醒时刻并按条件武装后置任务。"""
        if not self.is_independent_loop_mode() or self._cycle_loop_policy is None:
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
            mslot = slots.get(mid)
            if mslot is None:
                continue
            if mslot.degraded or mslot.manual_paused:
                has_any_degraded_or_paused = True
                continue
            if mslot.is_running or mslot.preempted:
                has_pending_member = True
                break
            st, _ = self.derive_slot_state(mslot, now_ms)
            if st is TaskState.READY:
                has_pending_member = True
                break
        if has_pending_member:
            return

        self._completed_groups_this_wave.add(group_id)
        wake_at_ms, wait_summary = self._resolve_group_wakeup(group_id, ctx, now_ms, policy)
        self.schedule_independent_loop_group(
            slots,
            group_id,
            wake_at_ms=wake_at_ms,
            wait_summary=wait_summary,
        )

        if (
            policy.post_triggers_for_group(group_id)
            and group_id in self._group_had_completed_this_wave
            and not has_any_degraded_or_paused
        ):
            self.arm_post_completion_triggers(
                slots,
                group_id,
                now_ms=now_ms,
                next_ready_seq_fn=next_ready_seq_fn,
            )

    def finalize_manual_triggered_slot(
        self,
        slot: TaskSlot,
        outcome: TaskExecutionOutcome,
        *,
        ctx: CycleContext,
        now_ms: int,
    ) -> None:
        """单任务一键直接启动执行完毕后的独立倒计时重算（仅作用于本次目标槽位，绝不覆写同组其他任务或唤醒下游）。"""
        if not self.is_independent_loop_mode() or self._cycle_loop_policy is None:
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
        wake_at_ms, wait_summary = self._resolve_group_wakeup(group_id, ctx, now_ms, policy)
        slot.wake_at_ms = int(wake_at_ms)
        slot.persistent_schedule = False
        slot.finish_scope = None
        slot.waiting_fact_blocked = False
        slot.wait_summary = wait_summary


__all__ = [
    "FactWakeupCoordinator",
]
