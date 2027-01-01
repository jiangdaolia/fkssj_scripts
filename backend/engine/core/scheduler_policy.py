"""扁平任务调度器优先级排序、城战独占压制、同面板组汇聚与软抢占裁决策略（Spec #330 / #350）。

职责边界：
- 纯决策协作者，严禁反向导入 `backend.engine.modules.*`；
- 持有静态配置优先级解析结果、阶段序开关、城战独占时间窗压制判定、候选任务派发排序键、
  同面板组就绪兄弟任务汇聚与运行中协作软抢占纯判定（零槽位副作用）。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    CycleLoopPolicy,
    FinishScope,
    PriorityTier,
    SuspendedReason,
    TaskDescriptor,
    TaskRole,
    TaskState,
    WaitingReason,
)
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.scheduling_projector import SchedulingProjection

_TIER_KEYS: tuple[str, ...] = ("P0", "P1", "P2", "P3")

SlotStateDeriver = Callable[["TaskSlot", int], tuple[TaskState, str]]


@dataclass(frozen=True)
class ConfiguredTaskPriority:
    """单个可排档任务在当前期望配置下的基础优先档位与档内比较键。"""

    configured_tier: PriorityTier
    intra_tier_order: tuple[int, int, int]
    removed_from_demand_priority: bool = False


@dataclass
class TaskSlot:
    """扁平任务调度器内部槽位运行时状态。"""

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


def derive_slot_state(
    slot: TaskSlot,
    now_ms: int,
    *,
    group_completed_this_wave: bool = False,
) -> tuple[TaskState, str]:
    """根据槽位正交标志位推导五态与状态原因（纯函数）。"""
    if slot.is_running:
        return TaskState.RUNNING, ""
    if slot.manual_paused:
        return TaskState.SUSPENDED, SuspendedReason.MANUAL_PAUSED.value
    if slot.degraded:
        return TaskState.SUSPENDED, SuspendedReason.DEGRADED.value
    if slot.finish_scope is FinishScope.DAILY:
        return TaskState.FINISHED, FinishScope.DAILY.value
    if slot.wake_at_ms is not None and (
        slot.wake_at_ms > now_ms or group_completed_this_wave
    ):
        return TaskState.WAITING, WaitingReason.WAITING_SCHEDULE.value
    if slot.waiting_fact_blocked:
        return TaskState.WAITING, WaitingReason.WAITING_FACT.value
    if slot.finish_scope is FinishScope.CYCLE:
        return TaskState.FINISHED, FinishScope.CYCLE.value
    return TaskState.READY, ("preempted" if slot.preempted else "")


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


class PriorityPreemptionPolicy:
    """优先级排序、联盟城战独占压制、同面板组汇聚与运行中协作软抢占纯决策策略。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        cycle_loop_policy: CycleLoopPolicy | None = None,
        rewarded_ad_ledger: Any = None,
    ) -> None:
        self._registry = registry
        self._cycle_loop_policy = cycle_loop_policy
        self._rewarded_ad_ledger: Any = rewarded_ad_ledger
        self._desired_config: Mapping[str, Any] | None = None
        self._configured_priorities: dict[str, ConfiguredTaskPriority] = {}

    @property
    def configured_priorities(self) -> dict[str, ConfiguredTaskPriority]:
        return self._configured_priorities

    @property
    def desired_config(self) -> Mapping[str, Any] | None:
        return self._desired_config

    def bind_rewarded_ad_ledger(self, rewarded_ad_ledger: Any) -> None:
        self._rewarded_ad_ledger = rewarded_ad_ledger

    def refresh_priorities(
        self,
        desired_config: Mapping[str, Any] | None,
        projection: SchedulingProjection | None = None,
    ) -> dict[str, ConfiguredTaskPriority]:
        """依据最新期望配置与投影重算全部常态任务静态优先级映射。"""
        self._desired_config = desired_config
        self._configured_priorities = resolve_configured_task_priorities(
            self._registry,
            desired_config,
            projection,
        )
        return self._configured_priorities

    def configured_tier_for_slot(self, slot: TaskSlot) -> PriorityTier | None:
        """返回槽位的静态配置优先档位（废除跨模块动态优先级继承，ADR-0027）。"""
        tdesc = slot.descriptor
        if tdesc.role is TaskRole.BOOTSTRAP:
            return None
        cfg_prio = self._configured_priorities.get(tdesc.task_id)
        if cfg_prio is not None:
            return cfg_prio.configured_tier
        return tdesc.default_tier or PriorityTier.P3

    def get_configured_tier(
        self,
        task_id: str,
        slots: Mapping[str, TaskSlot],
    ) -> PriorityTier:
        """返回任意已注册任务在当前期望配置下的基础优先档位。"""
        slot = slots.get(task_id)
        if slot is None or slot.manual_paused or slot.degraded:
            return PriorityTier.P3
        cfg_prio = self._configured_priorities.get(task_id)
        if cfg_prio is not None:
            return cfg_prio.configured_tier
        return slot.descriptor.default_tier or PriorityTier.P3

    def has_custom_task_priorities(self) -> bool:
        """判定 `basic.taskPriorities` 是否存在用户显式配置的非空档位列表。"""
        cfg = self._desired_config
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

    def should_use_stage_order(self) -> bool:
        """仅当策略声明了阶段顺序且用户未定制 `basic.taskPriorities` 时沿用默认阶段序；定制后撞车严格按优先级插队。"""
        policy = self._cycle_loop_policy
        return (
            policy is not None
            and policy.has_stage_order()
            and not self.has_custom_task_priorities()
        )

    def module_highest_priority_rank(
        self,
        module_id: str,
        slots: Mapping[str, TaskSlot],
    ) -> int | None:
        """返回指定模块下所有非 BOOTSTRAP 活跃任务的最高静态配置优先级 rank（数值越小优先级越高）。"""
        best_rank: int | None = None
        for slot in slots.values():
            tdesc = slot.descriptor
            if tdesc.role is TaskRole.BOOTSTRAP:
                continue
            mod = self._registry.module_for_task(tdesc.task_id)
            if mod is None or mod.descriptor.module_id != module_id:
                continue
            cfg_tier = self.configured_tier_for_slot(slot)
            if cfg_tier is None:
                continue
            if best_rank is None or cfg_tier.rank < best_rank:
                best_rank = cfg_tier.rank
        return best_rank

    def is_exclusive_window_active(self, now_ms: int) -> bool:
        """判定当前是否存在任意已注册玩法模块声明的活跃独占时间窗。"""
        return self._registry.is_exclusive_window_active(self._desired_config, now_ms)

    def is_suppressed_by_exclusive_window(self, task_id: str, now_ms: int) -> bool:
        """存在活跃独占时间窗时，压制所有未被该独占窗允许的任务。"""
        return self._registry.is_task_suppressed_by_exclusive_window(
            task_id, self._desired_config, now_ms
        )

    def earliest_exclusive_window_end_ms(self, now_ms: int) -> int | None:
        """返回当前活跃独占时间窗的最早结束恢复时刻（毫秒）。"""
        return self._registry.earliest_exclusive_window_end_ms(
            self._desired_config, now_ms
        )

    def _is_rewarded_ad_rotation_active(self, task_id: str) -> bool:
        ad_ledger = self._rewarded_ad_ledger
        return bool(
            ad_ledger is not None
            and hasattr(ad_ledger, "task_order")
            and task_id in ad_ledger.task_order
            and (
                getattr(ad_ledger, "rotation_offset", 0) > 0
                or getattr(ad_ledger, "has_rotation_yield", False)
            )
            and (
                not hasattr(ad_ledger, "effective_max_per_wake")
                or ad_ledger.effective_max_per_wake(self._desired_config) > 0
            )
        )

    def dispatch_sort_key(
        self,
        slot: TaskSlot,
        slots: Mapping[str, TaskSlot],
    ) -> tuple[Any, ...]:
        """计算单个常态任务槽位的派发排序比较键。"""
        tdesc = slot.descriptor
        preempt_flag = 0 if slot.preempted else 1
        cfg_prio = self._configured_priorities.get(tdesc.task_id)
        intra_cfg = (
            cfg_prio.intra_tier_order
            if cfg_prio is not None
            else (1, tdesc.default_order, 0)
        )
        cfg_tier = self.configured_tier_for_slot(slot)
        assert cfg_tier is not None

        if self.should_use_stage_order():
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

            # 非默认阶段任务：若配置优先级为 P0/P1 则直接插队至阶段前；否则在阶段后按优先级（含激励广告波次轮转）排序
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
            if self._is_rewarded_ad_rotation_active(tdesc.task_id):
                stage_tie: tuple[Any, ...] = (
                    cfg_tier.rank,
                    intra_cfg[0],
                    int(self._rewarded_ad_ledger.rotation_rank(tdesc.task_id)),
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

        if self._is_rewarded_ad_rotation_active(tdesc.task_id):
            ad_ledger = self._rewarded_ad_ledger
            # 同档内跨波次公平轮转（兼容稀疏与非稀疏 basic.taskPriorities，绝不破坏用户跨档调优）
            same_tier_peers: list[tuple[str, tuple[int, int, int]]] = []
            for peer_slot in slots.values():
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

    def sort_schedulable_slots(
        self,
        candidate_slots: Iterable[TaskSlot],
        all_slots: Mapping[str, TaskSlot],
    ) -> list[TaskSlot]:
        """按当前派发优先级排序键返回有序候选槽位列表。"""
        ordered = list(candidate_slots)
        ordered.sort(key=lambda s: self.dispatch_sort_key(s, all_slots))
        return ordered

    def select_ready_schedulable_slots(
        self,
        all_slots: Mapping[str, TaskSlot],
        now_ms: int,
        *,
        derive_state_fn: SlotStateDeriver | None = None,
    ) -> list[TaskSlot]:
        """筛选所有非 BOOTSTRAP、未被城战独占窗压制且处于 READY 的常态任务槽位并按派发序返回。"""
        state_fn = derive_state_fn or derive_slot_state
        ready = [
            slot
            for slot in all_slots.values()
            if slot.descriptor.role is not TaskRole.BOOTSTRAP
            and not self.is_suppressed_by_exclusive_window(
                slot.descriptor.task_id, now_ms
            )
            and state_fn(slot, now_ms)[0] is TaskState.READY
        ]
        ready.sort(key=lambda s: self.dispatch_sort_key(s, all_slots))
        return ready

    def earliest_matching_schedule_wake_ms(
        self,
        slots: Mapping[str, TaskSlot],
        predicate: Callable[[TaskSlot, PriorityTier], bool],
        *,
        now_ms: int,
        derive_state_fn: SlotStateDeriver | None = None,
    ) -> int | None:
        """遍历活跃非 BOOTSTRAP `waiting_schedule` 槽位，返回满足谓词的严格未来最早唤醒时间戳。"""
        state_fn = derive_state_fn or derive_slot_state
        earliest: int | None = None
        for slot in slots.values():
            if slot.descriptor.role is TaskRole.BOOTSTRAP:
                continue
            if self.is_suppressed_by_exclusive_window(slot.descriptor.task_id, now_ms):
                continue
            st, reason = state_fn(slot, now_ms)
            if st is not TaskState.WAITING or reason != WaitingReason.WAITING_SCHEDULE.value:
                continue
            if slot.wake_at_ms is None or slot.wake_at_ms <= now_ms:
                continue
            cfg_tier = self.configured_tier_for_slot(slot)
            if cfg_tier is None:
                continue
            if predicate(slot, cfg_tier):
                if earliest is None or slot.wake_at_ms < earliest:
                    earliest = slot.wake_at_ms
        return earliest

    def earliest_higher_priority_schedule_wake_ms(
        self,
        slots: Mapping[str, TaskSlot],
        *,
        reference_task_id: str,
        now_ms: int,
        include_p0: bool = False,
        fallback_tier: PriorityTier | None = None,
        derive_state_fn: SlotStateDeriver | None = None,
    ) -> int | None:
        """返回严格高于参考任务基础配置大档（`configured_tier`，槽位缺失时回退 `fallback_tier`）的活跃 `waiting_schedule` 最早未来唤醒时刻。"""
        ref_id = str(reference_task_id or "").strip()
        ref_slot = slots.get(ref_id)
        if ref_slot is not None:
            ref_tier = self.configured_tier_for_slot(ref_slot)
        else:
            ref_tier = fallback_tier
        if ref_tier is None:
            return None

        return self.earliest_matching_schedule_wake_ms(
            slots,
            lambda _slot, eff_tier: (include_p0 or eff_tier is not PriorityTier.P0)
            and eff_tier.rank < ref_tier.rank,
            now_ms=now_ms,
            derive_state_fn=derive_state_fn,
        )

    def should_preempt_running(
        self,
        running: TaskSlot | None,
        ready_candidates: Sequence[TaskSlot] | Callable[[int], Sequence[TaskSlot]],
        *,
        now_ms: int,
        fact_store: FactStore | None = None,
        has_fact_prerequisite_fn: Callable[[TaskSlot, int], bool] | None = None,
    ) -> bool:
        """内层协作软抢占纯判定（零副作用）：仅严格跨大档位触发；15s 最小驻留防抖窗对 P0 永久豁免。"""
        if running is None:
            return False
        ts = int(now_ms)
        if running.force_exit_running or running.manual_paused or running.degraded:
            return True

        tdesc = running.descriptor
        if not tdesc.preemptible:
            return False

        # 活跃独占时间窗开启瞬间强制让权：即使当前正在运行同为 P0 的非归属任务也须立即退出
        if self.is_suppressed_by_exclusive_window(tdesc.task_id, ts):
            return True

        candidates = ready_candidates(ts) if callable(ready_candidates) else ready_candidates
        if not candidates:
            return False

        day_key = format_shanghai_day(ts)
        provided_unfresh_facts: set[str] = set()
        if fact_store is not None:
            for prov in tdesc.provides_facts:
                if not fact_store.is_fresh(prov.fact_key, now_ms=ts, day_key=day_key):
                    provided_unfresh_facts.add(prov.fact_key)

        def _needs_running_unfresh_hard_fact(slot: TaskSlot) -> bool:
            if fact_store is None or not provided_unfresh_facts or not slot.descriptor.requires_facts:
                return False
            for req in slot.descriptor.requires_facts:
                if req.hard and req.fact_key in provided_unfresh_facts:
                    provs = fact_store.providers_for_fact(req.fact_key)
                    if any(
                        not fact_store.is_provider_unavailable(p.provider_id)
                        for p in provs
                    ):
                        continue
                    return True
            return False

        # 若当前运行任务正在产出某就绪任务硬依赖的前置事实，该依赖方绝不可反过来抢占提供者；
        # 同时提供者在产出该前置事实期间继承依赖方最高优先级档位，防止同档兄弟任务中途打断建账。
        effective_running_rank_override: int | None = None
        eligible_candidates: list[TaskSlot] = []
        for cand in candidates:
            if cand.descriptor.task_id == tdesc.task_id:
                continue
            if _needs_running_unfresh_hard_fact(cand):
                dep_tier = self.configured_tier_for_slot(cand)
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

        if self.should_use_stage_order():
            policy = self._cycle_loop_policy
            assert policy is not None
            run_pos = policy.task_stage_position(tdesc.task_id)
            best_pos = policy.task_stage_position(best.descriptor.task_id)
            run_stage = run_pos[0] if run_pos is not None else len(policy.ordered_task_stages)
            best_stage = best_pos[0] if best_pos is not None else len(policy.ordered_task_stages)
            return best_stage < run_stage

        best_tier = self.configured_tier_for_slot(best)
        assert best_tier is not None

        if tdesc.role is TaskRole.BOOTSTRAP:
            if best_tier is PriorityTier.P0 and not (
                has_fact_prerequisite_fn is not None and has_fact_prerequisite_fn(best, ts)
            ):
                return True
            return False

        running_tier = self.configured_tier_for_slot(running)
        assert running_tier is not None
        running_eff_rank = (
            min(running_tier.rank, effective_running_rank_override)
            if effective_running_rank_override is not None
            else running_tier.rank
        )

        # 手动优先直启放行软抢占（豁免最小驻留防抖窗）：可打断所有非 P0 任务，仅防打断正在运行的 P0 强时效任务
        if best.manual_trigger_pending:
            return (
                running_eff_rank > PriorityTier.P0.rank
                or best_tier.rank <= running_eff_rank
            )

        # 同大档位绝不互相抢占，仅严格跨大档位触发
        if best_tier.rank >= running_eff_rank:
            return False

        # 最小驻留防抖窗（如主动补采 15s）：仅屏蔽非 P0 抢占，P0 强时效事件永远豁免
        if tdesc.min_dwell_s > 0.0 and best_tier is not PriorityTier.P0:
            anchor_ms = (
                running.dwell_started_at_ms
                if running.dwell_started_at_ms is not None
                else (
                    running.running_started_at_ms
                    if running.running_started_at_ms is not None
                    else ts
                )
            )
            if (ts - anchor_ms) < int(tdesc.min_dwell_s * 1000):
                return False

        return True

    def collect_ready_panel_group_peers(
        self,
        primary_slot: TaskSlot,
        slots: Mapping[str, TaskSlot],
        now_ms: int,
        *,
        derive_state_fn: SlotStateDeriver | None = None,
        has_fact_prerequisite_fn: Callable[[TaskSlot, int], bool] | None = None,
    ) -> tuple[AutonomousTaskUnit, ...]:
        """收集与主槽位共享同一 `panel_group` 且当前就绪、无缺失前置事实阻塞的兄弟任务单元。"""
        pg = primary_slot.descriptor.panel_group
        if not pg:
            return ()
        state_fn = derive_state_fn or derive_slot_state
        peer_slots: list[TaskSlot] = []
        for slot in slots.values():
            td = slot.descriptor
            if td.task_id == primary_slot.descriptor.task_id or td.panel_group != pg:
                continue
            if slot.manual_paused or slot.degraded or slot.is_running:
                continue
            st, _ = state_fn(slot, now_ms)
            if st is not TaskState.READY:
                continue
            if (
                td.requires_facts
                and has_fact_prerequisite_fn is not None
                and has_fact_prerequisite_fn(slot, now_ms)
            ):
                continue
            unit = self._registry.get_task_unit(td.task_id)
            if unit is None:
                continue
            peer_slots.append(slot)
        peer_slots.sort(key=lambda s: self.dispatch_sort_key(s, slots))
        resolved: list[AutonomousTaskUnit] = []
        for s in peer_slots:
            u = self._registry.get_task_unit(s.descriptor.task_id)
            if u is not None:
                resolved.append(u)
        return tuple(resolved)


__all__ = [
    "ConfiguredTaskPriority",
    "PriorityPreemptionPolicy",
    "SlotStateDeriver",
    "TaskSlot",
    "derive_slot_state",
    "resolve_configured_task_priorities",
]
