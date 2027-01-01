"""扁平任务调度器槽位生命周期协作者：资格刷新、跨日/唤醒/护栏恢复复位与执行回执回写（Spec #364）。"""

from __future__ import annotations

import copy
import inspect
from typing import Any, Callable, Iterable

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    CycleLoopPolicy,
    EligibilityView,
    FactScope,
    FinishScope,
    GameplayModule,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskExecutionOutcome,
    TaskOutcomeStatus,
    TaskRole,
    TaskState,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_coordination import FactWakeupCoordinator
from backend.engine.core.scheduler_policy import TaskSlot
from backend.engine.core.task_control import (
    TaskControlConflictError,
    resolve_trigger_task_target,
)
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger


class SlotLifecycleCollaborator:
    """封装槽位资格同步、跨日清零、休眠/护栏复位与回执落槽的聚焦协作者。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        coordinator: FactWakeupCoordinator,
        cycle_loop_policy: CycleLoopPolicy | None,
    ) -> None:
        self._registry = registry
        self._coordinator = coordinator
        self._cycle_loop_policy = cycle_loop_policy

    async def evaluate_eligibility(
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

    def activate_due_schedules(
        self,
        *,
        slots: dict[str, TaskSlot],
        fact_store: FactStore,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        for slot in slots.values():
            if self._coordinator.is_group_completed_this_wave(slot.descriptor.task_id):
                continue
            if slot.wake_at_ms is not None and slot.wake_at_ms <= now_ms:
                slot.wake_at_ms = None
                slot.persistent_schedule = True
                slot.wait_summary = ""
                if slot.finish_scope is FinishScope.CYCLE:
                    slot.finish_scope = None
                for prov in slot.descriptor.provides_facts:
                    if prov.scope is FactScope.WAVE:
                        fact_store.invalidate_fact(prov.fact_key)
                st, _ = self._coordinator.derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = next_ready_seq_fn()

    def _create_new_slot(
        self,
        *,
        tdesc: TaskDescriptor,
        reg_idx: int,
        elig: TaskEligibility,
        ctx: CycleContext,
        now_ms: int,
        day_key: str,
        is_target_paused_fn: Callable[[TaskDescriptor], bool],
        next_ready_seq_fn: Callable[[], int],
    ) -> TaskSlot:
        slot = TaskSlot(
            descriptor=tdesc,
            reg_order=reg_idx,
            manual_paused=is_target_paused_fn(tdesc),
            degraded=ctx.degradation.is_task_degraded(tdesc.task_id),
            ready_since_ms=now_ms,
            ready_seq=next_ready_seq_fn(),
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
        elif self._coordinator.is_unarmed_post_trigger(tdesc.task_id):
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
        return slot

    def _update_existing_slot(
        self,
        *,
        existing: TaskSlot,
        tdesc: TaskDescriptor,
        elig: TaskEligibility,
        ctx: CycleContext,
        now_ms: int,
        day_key: str,
        reactivate_set: set[str],
        is_target_paused_fn: Callable[[TaskDescriptor], bool],
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        existing.manual_paused = is_target_paused_fn(tdesc)
        existing.degraded = ctx.degradation.is_task_degraded(tdesc.task_id)
        if self._coordinator.is_unarmed_post_trigger(tdesc.task_id):
            if existing.finish_scope is not FinishScope.DAILY:
                existing.finish_scope = FinishScope.CYCLE
                existing.wake_at_ms = None
            return
        if elig.status is TaskEligibilityStatus.RUNNABLE:
            # 调大当日上限、新增兑换码或 watched_config_paths 变更使原本 finished/waiting_schedule 任务重新就绪
            if existing.finish_scope is FinishScope.DAILY:
                existing.finish_scope = None
                existing.finished_day_key = ""
                existing.ready_since_ms = now_ms
                existing.ready_seq = next_ready_seq_fn()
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
                    existing.ready_seq = next_ready_seq_fn()
            return
        if elig.status is TaskEligibilityStatus.FINISHED_DAILY:
            existing.finish_scope = FinishScope.DAILY
            existing.finished_day_key = day_key
            return
        if (
            elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
            and elig.wake_at_ms is not None
            and elig.wake_at_ms > now_ms
            and not existing.manual_trigger_pending
        ):
            if (
                tdesc.task_id in reactivate_set
                and existing.finish_scope is FinishScope.CYCLE
            ):
                existing.finish_scope = None
            existing.wake_at_ms = elig.wake_at_ms
            existing.persistent_schedule = elig.persistent_schedule
            if elig.reason and not existing.wait_summary:
                existing.wait_summary = elig.reason

    async def refresh_eligibility(
        self,
        *,
        slots: dict[str, TaskSlot],
        ctx: CycleContext,
        now_ms: int,
        day_key: str,
        reactivate_cycle_ids: Iterable[str],
        demand_table: ModuleDemandTable | None,
        is_target_paused_fn: Callable[[TaskDescriptor], bool],
        discard_manual_trigger_fn: Callable[[str], None],
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        reactivate_set = {
            str(x).strip() for x in reactivate_cycle_ids if str(x).strip()
        }
        module_has_enabled: dict[str, bool] = {}

        for reg_idx, tdesc in enumerate(self._registry.all_tasks()):
            mod = self._registry.module_for_task(tdesc.task_id)
            if mod is None:
                continue
            mod_id = mod.descriptor.module_id
            if (
                self._cycle_loop_policy is not None
                and not self._cycle_loop_policy.is_task_allowed(mod_id, tdesc.task_id)
            ):
                elig = TaskEligibility.disabled("cycle_loop_policy_excluded")
            else:
                elig = await self.evaluate_eligibility(mod, tdesc, ctx)
            existing = slots.get(tdesc.task_id)

            if elig.status is TaskEligibilityStatus.DISABLED:
                module_has_enabled.setdefault(mod_id, False)
                if demand_table is not None:
                    demand_table.clear_source(tdesc.task_id)
                discard_manual_trigger_fn(tdesc.task_id)
                if existing is not None:
                    if existing.is_running:
                        existing.force_exit_running = True
                        existing.remove_after_running = True
                    else:
                        slots.pop(tdesc.task_id, None)
                continue

            module_has_enabled[mod_id] = True
            if existing is None:
                slots[tdesc.task_id] = self._create_new_slot(
                    tdesc=tdesc,
                    reg_idx=reg_idx,
                    elig=elig,
                    ctx=ctx,
                    now_ms=now_ms,
                    day_key=day_key,
                    is_target_paused_fn=is_target_paused_fn,
                    next_ready_seq_fn=next_ready_seq_fn,
                )
            else:
                self._update_existing_slot(
                    existing=existing,
                    tdesc=tdesc,
                    elig=elig,
                    ctx=ctx,
                    now_ms=now_ms,
                    day_key=day_key,
                    reactivate_set=reactivate_set,
                    is_target_paused_fn=is_target_paused_fn,
                    next_ready_seq_fn=next_ready_seq_fn,
                )

        if demand_table is not None:
            for mod_id, has_enabled in module_has_enabled.items():
                if not has_enabled:
                    demand_table.clear_module(mod_id)
            for slot in slots.values():
                if slot.manual_paused or slot.degraded:
                    demand_table.clear_source(slot.descriptor.task_id)
            demand_table.prune_for_projection(ctx.projection)

    def apply_cross_day_reset(
        self,
        *,
        slots: dict[str, TaskSlot],
        fact_store: FactStore,
        rewarded_ad_ledger: Any,
        demand_table: ModuleDemandTable | None,
        new_day_key: str,
        now_ms: int,
        ctx: CycleContext | None,
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        fact_store.invalidate_for_day(new_day_key)
        ad_ledger = rewarded_ad_ledger or get_rewarded_ad_ledger(ctx)
        if ad_ledger is not None and callable(
            getattr(ad_ledger, "reset_for_day", None)
        ):
            ad_ledger.reset_for_day(new_day_key)
        if ctx is not None:
            ctx.degradation.reset_for_day(new_day_key)
        if demand_table is not None:
            demand_table.clear_all()
            demand_table.ensure_day_key(new_day_key)
        cleared_degraded_ids: list[str] = []
        for slot in slots.values():
            changed_to_ready = False
            if (
                slot.finish_scope is FinishScope.DAILY
                and slot.finished_day_key != new_day_key
            ):
                slot.finish_scope = None
                slot.finished_day_key = ""
                changed_to_ready = True
            if slot.degraded and slot.degraded_day_key != new_day_key:
                slot.degraded = False
                slot.degraded_reason = ""
                slot.degraded_day_key = ""
                cleared_degraded_ids.append(slot.descriptor.task_id)
                changed_to_ready = True
            if changed_to_ready:
                st, _ = self._coordinator.derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = next_ready_seq_fn()
        if ctx is not None and cleared_degraded_ids:
            self._registry.notify_task_degradation_cleared(ctx, cleared_degraded_ids)

    def reset_wave_slots(
        self,
        *,
        slots: dict[str, TaskSlot],
        fact_store: FactStore,
        rewarded_ad_ledger: Any,
        now_ms: int,
        ctx: CycleContext | None,
        next_ready_seq_fn: Callable[[], int],
        excluded_task_ids: set[str] | None = None,
        respect_armed_post_triggers: bool = False,
    ) -> None:
        """常规唤醒与轻唤醒升级共用的本波槽位复位逻辑。"""
        self._coordinator.reset_baseline_observed()
        fact_store.invalidate_scope(FactScope.WAVE)
        ad_ledger = rewarded_ad_ledger or get_rewarded_ad_ledger(ctx)
        if ad_ledger is not None and callable(
            getattr(ad_ledger, "reset_wave_budget", None)
        ):
            ad_ledger.reset_wave_budget()
        independent = self._coordinator.is_independent_loop_mode()
        excluded = excluded_task_ids or set()
        for task_id, slot in slots.items():
            if task_id in excluded:
                continue
            if independent and self._cycle_loop_policy is not None:
                if self._cycle_loop_policy.is_post_triggered_task(task_id):
                    if (
                        not respect_armed_post_triggers
                        or not self._coordinator.is_post_trigger_armed(task_id)
                    ):
                        if slot.finish_scope is not FinishScope.DAILY:
                            slot.finish_scope = FinishScope.CYCLE
                        if not respect_armed_post_triggers:
                            slot.wake_at_ms = None
                            slot.waiting_fact_blocked = False
                        continue
                if slot.wake_at_ms is not None and slot.wake_at_ms > now_ms:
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
                st, _ = self._coordinator.derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = next_ready_seq_fn()

    def reset_slots_on_guard_recovered(
        self,
        *,
        slots: dict[str, TaskSlot],
        fact_store: FactStore,
        demand_table: ModuleDemandTable | None,
        now_ms: int,
        clear_ephemeral_schedules: bool,
        next_ready_seq_fn: Callable[[], int],
    ) -> None:
        self._coordinator.reset_baseline_observed()
        if clear_ephemeral_schedules and demand_table is not None:
            demand_table.clear_all()
        fact_store.invalidate_scope(FactScope.WAVE)
        independent = self._coordinator.is_independent_loop_mode()
        for slot in slots.values():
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
                (clear_ephemeral_schedules or independent)
                and not slot.persistent_schedule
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
            st, _ = self._coordinator.derive_slot_state(slot, now_ms)
            if st is TaskState.READY:
                slot.ready_since_ms = now_ms
                slot.ready_seq = next_ready_seq_fn()

    def apply_outcome_to_slot(
        self,
        *,
        slot: TaskSlot,
        outcome: TaskExecutionOutcome,
        ctx: CycleContext,
        now_ms: int,
        demand_table: ModuleDemandTable | None,
        mark_task_degraded_fn: Callable[..., None],
    ) -> None:
        tdesc = slot.descriptor
        day_key = format_shanghai_day(now_ms)

        if outcome.status is TaskOutcomeStatus.DEGRADED:
            mark_task_degraded_fn(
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

    def set_task_paused(
        self,
        *,
        target_id: str,
        paused: bool,
        slots: dict[str, TaskSlot],
        paused_targets: set[str],
        demand_table: ModuleDemandTable | None,
        now_ms: int,
        discard_manual_trigger_fn: Callable[[str], None],
        next_ready_seq_fn: Callable[[], int],
    ) -> tuple[str, ...]:
        clean_target = str(target_id or "").strip()
        if not clean_target:
            raise ValueError("target_id 不能为空")

        direct_task = self._registry.get_task(clean_target)
        if direct_task is not None and direct_task.role is TaskRole.BOOTSTRAP:
            raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

        group_tasks = self._registry.tasks_for_priority_group(clean_target)
        if not group_tasks and direct_task is not None and direct_task.priority_group:
            sibling_group = self._registry.tasks_for_priority_group(
                direct_task.priority_group
            )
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

        pause_flag = bool(paused)
        group_key = matched_descriptors[0].priority_group or clean_target
        if pause_flag:
            paused_targets.add(group_key)
            for t in matched_descriptors:
                paused_targets.add(t.task_id)
        else:
            paused_targets.discard(group_key)
            for t in matched_descriptors:
                paused_targets.discard(t.task_id)

        if pause_flag and demand_table is not None:
            demand_table.clear_source(group_key)
        affected_ids: list[str] = []
        for t in matched_descriptors:
            affected_ids.append(t.task_id)
            if pause_flag and demand_table is not None:
                demand_table.clear_source(t.task_id)
            slot = slots.get(t.task_id)
            if slot is None:
                continue
            slot.manual_paused = pause_flag
            if pause_flag:
                discard_manual_trigger_fn(t.task_id)
                slot.preempted = False
                slot.resume_context.clear()
                if slot.is_running:
                    slot.force_exit_running = True
            else:
                st, _ = self._coordinator.derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = next_ready_seq_fn()

        return tuple(affected_ids)

    def paused_target_ids(self, paused_targets: set[str]) -> tuple[str, ...]:
        canonical: set[str] = set()
        for item in paused_targets:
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
        *,
        task_id: str,
        reason: str,
        slots: dict[str, TaskSlot],
        demand_table: ModuleDemandTable | None,
        ctx: CycleContext | None,
        now_ms: int,
        stage: str,
        exception_type: str,
        snapshot_path: str | None,
    ) -> None:
        clean_id = str(task_id or "").strip()
        tdesc = self._registry.get_task(clean_id)
        if tdesc is None:
            raise ValueError(f"未知的调度任务 task_id: {clean_id!r}")
        day_key = format_shanghai_day(now_ms)
        mod = self._registry.module_for_task(clean_id)
        mod_id = (
            mod.descriptor.module_id if mod is not None else clean_id.split(":", 1)[0]
        )
        card_name = (mod.descriptor.target_card if mod is not None else "") or "登录与连接"

        if ctx is not None:
            ctx.degradation.mark_task_degraded(
                clean_id,
                module_id=mod_id,
                module_card=card_name,
                display_name=tdesc.display_name,
                reason=reason,
                stage=stage,
                recorded_at_ms=now_ms,
                day_key=day_key,
                exception_type=exception_type,
                snapshot_path=snapshot_path,
            )

        slot = slots.get(clean_id)
        if slot is not None:
            slot.degraded = True
            slot.degraded_reason = str(reason or "子任务可恢复异常")
            slot.degraded_day_key = day_key
            slot.preempted = False
            slot.resume_context.clear()
            if slot.is_running:
                slot.force_exit_running = True

        if demand_table is not None:
            demand_table.clear_source(clean_id)

    def clear_task_degradation(
        self,
        *,
        target_id: str,
        slots: dict[str, TaskSlot],
        ctx: CycleContext | None,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> tuple[str, ...]:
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
            slot = slots.get(tdesc.task_id)
            if slot is not None and slot.degraded:
                slot.degraded = False
                slot.degraded_reason = ""
                slot.degraded_day_key = ""
                was_deg = True
                st, _ = self._coordinator.derive_slot_state(slot, now_ms)
                if st is TaskState.READY:
                    slot.ready_since_ms = now_ms
                    slot.ready_seq = next_ready_seq_fn()
            if was_deg:
                cleared.append(tdesc.task_id)
        if ctx is not None and cleared:
            self._registry.notify_task_degradation_cleared(ctx, cleared)
        return tuple(cleared)

    def request_manual_trigger(
        self,
        *,
        task_id: str,
        slots: dict[str, TaskSlot],
        manual_trigger_queue: list[str],
        ctx: CycleContext | None,
        now_ms: int,
        next_ready_seq_fn: Callable[[], int],
    ) -> tuple[TaskDescriptor, bool, bool]:
        tdesc = resolve_trigger_task_target(self._registry, task_id)
        slot = slots.get(tdesc.task_id)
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
        if slot.manual_trigger_pending and tdesc.task_id in manual_trigger_queue:
            return tdesc, False, True

        cleared_degraded = False
        if slot.degraded or (
            ctx is not None and ctx.degradation.is_task_degraded(tdesc.task_id)
        ):
            if ctx is not None:
                ctx.degradation.clear_task_degraded(tdesc.task_id)
                self._registry.notify_task_degradation_cleared(ctx, (tdesc.task_id,))
            slot.degraded = False
            slot.degraded_reason = ""
            slot.degraded_day_key = ""
            cleared_degraded = True

        self._reset_slot_for_manual_trigger(slot)
        self._coordinator.arm_post_trigger_task(tdesc.task_id)
        self._coordinator.discard_completed_group_for_task(tdesc.task_id)

        slot.manual_trigger_pending = True
        if tdesc.task_id not in manual_trigger_queue:
            manual_trigger_queue.append(tdesc.task_id)
        slot.ready_since_ms = now_ms
        slot.ready_seq = next_ready_seq_fn()
        return tdesc, cleared_degraded, False

    def prepare_for_manual_trigger_wave(
        self,
        *,
        task_id: str,
        slots: dict[str, TaskSlot],
        fact_store: FactStore,
        rewarded_ad_ledger: Any,
        now_ms: int,
        ctx: CycleContext | None,
        discard_manual_trigger_fn: Callable[[str], None],
        next_ready_seq_fn: Callable[[], int],
    ) -> bool:
        clean_id = str(task_id or "").strip()
        slot = slots.get(clean_id)
        if (
            slot is None
            or slot.manual_paused
            or slot.descriptor.role is TaskRole.BOOTSTRAP
        ):
            discard_manual_trigger_fn(clean_id)
            return False

        self._coordinator.reset_baseline_observed()
        fact_store.invalidate_scope(FactScope.WAVE)
        ad_ledger = rewarded_ad_ledger or get_rewarded_ad_ledger(ctx)
        if ad_ledger is not None and callable(
            getattr(ad_ledger, "reset_wave_budget", None)
        ):
            ad_ledger.reset_wave_budget()

        for b_slot in slots.values():
            if b_slot.descriptor.role is not TaskRole.BOOTSTRAP:
                continue
            if b_slot.finish_scope is FinishScope.CYCLE:
                b_slot.finish_scope = None
            if b_slot.waiting_fact_blocked:
                b_slot.waiting_fact_blocked = False
                b_slot.fact_wait_summary = ""
                b_slot.fact_block_reasons.clear()
            st, _ = self._coordinator.derive_slot_state(b_slot, now_ms)
            if st is TaskState.READY:
                b_slot.ready_since_ms = now_ms
                b_slot.ready_seq = next_ready_seq_fn()

        if slot.degraded:
            if ctx is not None:
                ctx.degradation.clear_task_degraded(clean_id)
                self._registry.notify_task_degradation_cleared(ctx, (clean_id,))
            slot.degraded = False
            slot.degraded_reason = ""
            slot.degraded_day_key = ""
        self._reset_slot_for_manual_trigger(slot)
        self._coordinator.arm_post_trigger_task(clean_id)
        slot.ready_since_ms = now_ms
        slot.ready_seq = next_ready_seq_fn()
        return True

    @staticmethod
    def _reset_slot_for_manual_trigger(slot: TaskSlot) -> None:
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


__all__ = ["SlotLifecycleCollaborator"]
