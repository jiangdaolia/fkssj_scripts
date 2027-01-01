"""运行期模块唤醒汇聚协作者（Spec #330 / ADR-0039）。

职责：
1. 基于当前会话构建零副作用只读 `WakeupQueryView`（含任务暂停态、局部降级态与循环策略投影）；
2. 遍历已注册 `ModuleRegistry.modules` 的标准只读 `resolve_next_wakeup(view)` 接口，
   经单一内部过滤/规范化辅助逻辑统一汇聚唤醒候选（严格零硬编码玩法分支）；
3. 计算队列静止轮间冷却窗口（`compute_quiescent_cooldown_window`）与单模块独立循环组下次唤醒时刻
   （`resolve_independent_group_wake_ms`），多等待源严格取 `min(...)`。
"""

from __future__ import annotations

import random
from typing import Any, Callable, Mapping

from backend.engine.core import CycleContext, ModuleRegistry
from backend.engine.core.contracts import (
    PriorityTier,
    TaskState,
    WakeupCandidate,
    WakeupQueryView,
    normalize_wakeup_candidate,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import DEFAULT_LOOP_FALLBACK_COOLDOWN_S
from backend.engine.runtime.session import RealAccountSession, RealSchedulerConfig

_FACTORY_PRODUCE_TASK_ID = "island.factory:produce"


class WakeupAggregator:
    """运行期无环唤醒汇聚协作者（零硬编码玩法名，统一调用模块标准 `resolve_next_wakeup` 契约）。"""

    def __init__(
        self,
        *,
        module_registry: ModuleRegistry,
        get_scheduler_config: Callable[[], RealSchedulerConfig],
        rng: random.Random,
    ) -> None:
        self._module_registry = module_registry
        self._get_scheduler_config = get_scheduler_config
        self._rng = rng

    def build_wakeup_query_view(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
        ctx_override: CycleContext | None = None,
    ) -> WakeupQueryView:
        """基于当前会话构建零副作用只读 `WakeupQueryView`（兼容轻量测试假会话对象）。"""
        ctx = (
            ctx_override
            if ctx_override is not None
            else getattr(session, "modular_ctx", None)
        )
        session_cfg = getattr(session, "desired_config", None)
        desired_cfg: Mapping[str, Any] = (
            session_cfg
            if isinstance(session_cfg, Mapping) and session_cfg
            else (
                ctx.desired_config
                if ctx is not None
                and isinstance(getattr(ctx, "desired_config", None), Mapping)
                else {}
            )
        )
        rt_state: Mapping[str, Any] = (
            ctx.runtime_state
            if ctx is not None
            and isinstance(getattr(ctx, "runtime_state", None), Mapping)
            else {}
        )
        daily_ledger: Mapping[str, Any] = (
            ctx.daily_ledger
            if ctx is not None
            and isinstance(getattr(ctx, "daily_ledger", None), Mapping)
            else {}
        )
        projection = getattr(session, "projection", None)
        if projection is None and ctx is not None:
            projection = getattr(ctx, "projection", None)

        paused_ids: set[str] = set()
        raw_rt_paused = rt_state.get("pausedTasks")
        if isinstance(raw_rt_paused, (list, tuple, set, frozenset)):
            for item in raw_rt_paused:
                clean = str(item or "").strip()
                if clean:
                    paused_ids.add(clean)

        scheduler = getattr(session, "scheduler", None)
        if scheduler is not None:
            paused_targets_fn = getattr(scheduler, "paused_target_ids", None)
            if callable(paused_targets_fn):
                for item in paused_targets_fn():
                    clean = str(item or "").strip()
                    if clean:
                        paused_ids.add(clean)
            get_view_fn = getattr(scheduler, "get_task_view", None)
            if callable(get_view_fn):
                for mod in self._module_registry.modules:
                    for unit in mod.task_units():
                        tid = unit.descriptor.task_id
                        try:
                            tview = get_view_fn(tid, now_ms=now_ms)
                        except KeyError:
                            tview = None
                        if (
                            tview is not None
                            and getattr(tview, "state", None) is TaskState.SUSPENDED
                        ):
                            paused_ids.add(tid)

        degraded_tasks: set[str] = set()
        degraded_buildings: set[str] = set()
        for holder in (getattr(session, "safety", None), ctx):
            degradation = (
                getattr(holder, "degradation", None) if holder is not None else None
            )
            if degradation is None:
                continue
            list_tasks_fn = getattr(degradation, "list_degraded_tasks", None)
            if callable(list_tasks_fn):
                for rec in list_tasks_fn():
                    tid = getattr(rec, "task_id", None)
                    if tid:
                        degraded_tasks.add(str(tid).strip())
            else:
                is_degraded_fn = getattr(degradation, "is_task_degraded", None)
                if callable(is_degraded_fn):
                    for mod in self._module_registry.modules:
                        for unit in mod.task_units():
                            tid = unit.descriptor.task_id
                            if is_degraded_fn(tid):
                                degraded_tasks.add(tid)
            list_bldgs_fn = getattr(degradation, "list_degraded_buildings", None)
            if callable(list_bldgs_fn):
                for rec in list_bldgs_fn():
                    bname = getattr(rec, "building_name", None)
                    if bname:
                        degraded_buildings.add(str(bname).strip())

        policy = self._get_scheduler_config().cycle_loop_policy
        fallback_s = (
            policy.fallback_cooldown_s
            if policy is not None
            else DEFAULT_LOOP_FALLBACK_COOLDOWN_S
        )
        return WakeupQueryView(
            now_ms=int(now_ms),
            desired_config=desired_cfg,
            runtime_state=rt_state,
            daily_ledger=daily_ledger,
            projection=projection,
            ctx=ctx,
            cycle_loop_policy=policy,
            paused_task_ids=frozenset(paused_ids),
            degraded_task_ids=frozenset(degraded_tasks),
            degraded_buildings=frozenset(degraded_buildings),
            independent_module_loops=independent_module_loops,
            anchor_stage_completed_at_ms=getattr(
                session, "anchor_stage_completed_at_ms", None
            ),
            farm_stage_completed_at_ms=getattr(
                session, "farm_stage_completed_at_ms", None
            ),
            fallback_cooldown_s=fallback_s,
        )

    @staticmethod
    def _resolve_module_wakeup_candidate(
        module: Any,
        view: WakeupQueryView,
        *,
        now_ms: int,
        units: tuple[Any, ...] | None = None,
    ) -> WakeupCandidate | None:
        """单一内部过滤与规范化辅助：校验模块/任务准入并规范化 `resolve_next_wakeup(view)` 候选。"""
        resolver = getattr(module, "resolve_next_wakeup", None)
        if not callable(resolver):
            return None
        mod_id = module.descriptor.module_id
        eff_units = tuple(module.task_units()) if units is None else units
        if eff_units:
            if not any(
                view.is_task_allowed(mod_id, unit.descriptor.task_id)
                for unit in eff_units
            ):
                return None
        elif (
            not view.is_module_allowed(mod_id)
            or mod_id in view.paused_task_ids
            or mod_id in view.degraded_task_ids
        ):
            return None
        cand = normalize_wakeup_candidate(
            resolver(view),
            now_ms=now_ms,
            default_module_id=mod_id,
        )
        if cand is None:
            return None
        if cand.task_id and not view.is_task_allowed(mod_id, cand.task_id):
            return None
        return cand

    def collect_registered_module_wakeups(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
    ) -> list[WakeupCandidate]:
        """遍历 `ModuleRegistry` 中全部已注册玩法模块，调用标准只读 `resolve_next_wakeup` 接口汇聚有效唤醒候选。"""
        view = self.build_wakeup_query_view(
            session,
            now_ms=now_ms,
            independent_module_loops=independent_module_loops,
        )
        collected: list[WakeupCandidate] = []
        for module in self._module_registry.modules:
            cand = self._resolve_module_wakeup_candidate(module, view, now_ms=now_ms)
            if cand is not None:
                collected.append(cand)
        return collected

    def resolve_independent_group_wake_ms(
        self,
        session: RealAccountSession,
        group_id: str,
        ctx: CycleContext,
        now_ms: int,
    ) -> tuple[int, str]:
        """基于已注册模块标准只读 `resolve_next_wakeup(view)` 解析单模块独立循环组下次唤醒时刻（零硬编码玩法名）。"""
        policy = self._get_scheduler_config().cycle_loop_policy
        fallback_s = (
            policy.fallback_cooldown_s
            if policy is not None
            else DEFAULT_LOOP_FALLBACK_COOLDOWN_S
        )
        clean_gid = str(group_id or "").strip()
        group_task_ids = (
            set(policy.group_task_ids(clean_gid))
            if policy is not None and clean_gid
            else set()
        )
        view = self.build_wakeup_query_view(
            session,
            now_ms=now_ms,
            independent_module_loops=True,
            ctx_override=ctx,
        )
        candidates: list[WakeupCandidate] = []
        for module in self._module_registry.modules:
            mod_id = module.descriptor.module_id
            units = tuple(module.task_units())
            matched = (clean_gid and mod_id == clean_gid) or (
                bool(group_task_ids)
                and any(u.descriptor.task_id in group_task_ids for u in units)
            )
            if not matched:
                continue
            cand = self._resolve_module_wakeup_candidate(
                module,
                view,
                now_ms=now_ms,
                units=units,
            )
            if cand is not None:
                candidates.append(cand)
        winner = select_earliest_wakeup(candidates)
        if winner is not None:
            return int(winner.wake_at_ms), winner.source or "module_wakeup"
        fallback_ms = int(now_ms) + int(round(max(1.0, float(fallback_s)) * 1000.0))
        return fallback_ms, "fallback_5m"

    def compute_quiescent_cooldown_window(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[str, int, int, int, int, str]:
        """计算队列静止轮间冷却窗口：统一遍历已注册模块的标准唤醒接口取 `min(...)`，零硬编码玩法分支。"""
        cfg = self._get_scheduler_config()
        policy = cfg.cycle_loop_policy
        if (
            policy is not None
            and policy.independent_module_loops
            and session.scheduler is not None
        ):
            candidates: list[int] = []
            sched_wake = session.scheduler.earliest_any_schedule_wake_ms(
                now_ms=now_ms,
                include_due=True,
            )
            if sched_wake is not None:
                candidates.append(int(sched_wake))
            for cand in self.collect_registered_module_wakeups(
                session,
                now_ms=now_ms,
                independent_module_loops=True,
            ):
                candidates.append(int(cand.wake_at_ms))
            if candidates:
                t_regular = min(candidates)
            else:
                t_regular = now_ms + int(
                    round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
                )
            next_wake_at = t_regular
            wake_kind = "regular"
            p0_due = session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
            if p0_due is not None and p0_due < t_regular:
                next_wake_at = max(now_ms, int(p0_due))
                wake_kind = "p0_schedule"
            return (
                "quiescent",
                t_regular,
                t_regular,
                t_regular,
                next_wake_at,
                wake_kind,
            )

        if policy is not None and policy.use_shortest_production_wakeup:
            earliest_registered = select_earliest_wakeup(
                self.collect_registered_module_wakeups(
                    session,
                    now_ms=now_ms,
                    independent_module_loops=False,
                )
            )
            if earliest_registered is not None:
                next_wake_at = int(earliest_registered.wake_at_ms)
            else:
                next_wake_at = now_ms + int(
                    round(max(1.0, float(policy.fallback_cooldown_s)) * 1000.0)
                )
            t_regular = next_wake_at
            wake_kind = "regular"
            p0_due = (
                session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
                if session.scheduler is not None
                else None
            )
            if p0_due is not None and p0_due < t_regular:
                next_wake_at = max(now_ms, int(p0_due))
                wake_kind = "p0_schedule"
            return (
                "quiescent",
                t_regular,
                t_regular,
                t_regular,
                next_wake_at,
                wake_kind,
            )

        production_candidates = [
            int(cand.wake_at_ms)
            for cand in self.collect_registered_module_wakeups(
                session,
                now_ms=now_ms,
                independent_module_loops=False,
            )
            if cand.participates_in_default_quiescent
        ]
        earliest_production_due = (
            min(production_candidates) if production_candidates else None
        )
        if earliest_production_due is not None:
            floor_ms = now_ms + int(
                round(max(1.0, float(cfg.factory_wakeup_min_cooldown_s)) * 1000.0)
            )
            target_regular = max(floor_ms, earliest_production_due)
            higher_due = (
                session.scheduler.earliest_higher_priority_schedule_wake_ms(
                    reference_task_id=_FACTORY_PRODUCE_TASK_ID,
                    now_ms=now_ms,
                    include_p0=False,
                    fallback_tier=PriorityTier.P2,
                )
                if session.scheduler is not None
                else None
            )
            if higher_due is not None and higher_due < target_regular:
                target_regular = max(floor_ms, int(higher_due))
            t_regular = target_regular
            wake_min = t_regular
            wake_max = t_regular
        else:
            min_s = max(1.0, float(cfg.quiescent_cooldown_min_s))
            max_s = max(min_s, float(cfg.quiescent_cooldown_max_s))
            chosen_s = self._rng.uniform(min_s, max_s)
            wake_min = now_ms + int(round(min_s * 1000.0))
            wake_max = now_ms + int(round(max_s * 1000.0))
            t_regular = now_ms + int(round(chosen_s * 1000.0))

        p0_due = (
            session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
            if session.scheduler is not None
            else None
        )
        if p0_due is not None and p0_due < t_regular:
            next_wake_at = max(now_ms, int(p0_due))
            wake_kind = "p0_schedule"
        else:
            next_wake_at = t_regular
            wake_kind = "regular"
        return "quiescent", wake_min, wake_max, t_regular, next_wake_at, wake_kind


__all__ = ["WakeupAggregator"]
