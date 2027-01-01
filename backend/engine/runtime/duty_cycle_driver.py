"""值守巡检循环驱动协作者（Spec #330 / #348）。

职责：
1. 编排后台值守主循环（`run_duty_loop`）与单步确定性值守推进（`step_duty_cycle`）；
2. 计算托管休息窗口与窗首 1~5 分钟随机复工抖动（含到期 P0 豁免），以及托管窗外进入 `resting` 状态切换；
3. 遍历已注册 `ModuleRegistry.modules` 的标准只读 `resolve_next_wakeup(view)` 接口，
   统一取 `min(...)` 汇聚轮间冷却唤醒时刻与单模块独立循环组唤醒时刻（严格零硬编码玩法分支）；
4. 负责护栏恢复清场重算、进入轮间冷却 `cooling`、以及在 `SafetyRuntime` 护栏内通过扁平 `TaskScheduler`
   排空常规全量 / `p0_lightweight` / `manual_single` 波次。
"""

from __future__ import annotations

import asyncio
import random
from typing import Any, Awaitable, Callable, Literal, Mapping

from backend.engine.assembly import build_default_fact_store
from backend.engine.core import (
    CycleContext,
    ModuleDemandTable,
    ModuleRegistry,
    SharedResourceLedger,
    TaskDescriptor,
    TaskScheduler,
    resolve_effective_task_registry,
)
from backend.engine.core.contracts import (
    PriorityTier,
    TaskState,
    WakeupCandidate,
    WakeupQueryView,
    normalize_wakeup_candidate,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import DEFAULT_LOOP_FALLBACK_COOLDOWN_S
from backend.engine.core.time_window import is_city_war_exclusive_active
from backend.engine.factory_progress_bridge import (
    invalidate_factory_progress_on_human_yield,
)
from backend.engine.mock_engine import format_shanghai_day, is_within_hosting_window
from backend.engine.modules.island.basic import next_hosting_window_open_ms
from backend.engine.modules.island.farm import (
    invalidate_farm_progress_on_human_yield,
)
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import (
    RealAccountSession,
    RealSchedulerConfig,
    extract_hosting_time,
    set_session_startup_buffer,
)
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.safety_runtime import GuardedCycleOutcome, SafetyRuntime
from backend.engine.wave_log_tracker import WaveLogTracker, build_incident_wave_kwargs
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import ForbiddenClickError, PlatformPorts

_FACTORY_PRODUCE_TASK_ID = "island.factory:produce"
_FARM_REPLANT_TASK_ID = "island.farm:replant"


async def drive_duty_loop(
    account_id: int,
    epoch: str,
    *,
    get_session: Callable[[int], RealAccountSession | None],
    get_idle_poll_s: Callable[[], float],
    step_duty_cycle: Callable[[int], Awaitable[str]],
    cleanup_after_circuit_breaker: Callable[[int], Awaitable[None]],
) -> None:
    """后台周期值守循环驱动函数（支持门面与轻量测试实例共用）。"""
    poll_s = max(0.005, float(get_idle_poll_s()))
    try:
        while True:
            session = get_session(account_id)
            if session is None or session.epoch != epoch:
                return
            step_result = await step_duty_cycle(account_id)
            if step_result in ("circuit_breaker", "stopped", "no_ports"):
                return
            if step_result in ("cooling_wait", "resting_wait", "paused_wait", "startup_wait"):
                session = get_session(account_id)
                if session is None or session.epoch != epoch:
                    return
                session.wake_event.clear()
                try:
                    await asyncio.wait_for(session.wake_event.wait(), timeout=poll_s)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(0)
    except asyncio.CancelledError:
        raise
    except ForbiddenClickError as exc:
        session = get_session(account_id)
        if session is not None and session.epoch == epoch:
            if session.safety is not None:
                await session.safety.trigger_circuit_breaker(
                    fault_code=FaultCode.FORBIDDEN_CLICK_BLOCKED,
                    reason=(
                        f"点击命中防误触硬黑名单禁区（{exc.zone_name}，stage={exc.stage}，"
                        f"({exc.x:.0f},{exc.y:.0f})），已触发安全熔断停止托管"
                    ),
                    stage="round_execution",
                    module="登录与连接",
                    title="防误触禁区拦截熔断",
                )
            await cleanup_after_circuit_breaker(account_id)


class DutyCycleDriver:
    """值守巡检循环步进、模块唤醒汇聚、托管休息与扁平波次排空协作者。"""

    def __init__(
        self,
        *,
        sink: EngineSink,
        module_registry: ModuleRegistry,
        platform_bridge: PlatformOverlayBridge,
        snapshot_streamer: SnapshotWaveStreamer,
        get_scheduler_config: Callable[[], RealSchedulerConfig],
        rng: random.Random,
        get_session: Callable[[int], RealAccountSession | None],
        get_sessions_map: Callable[[], Mapping[int, RealAccountSession]],
        build_safety_runtime: Callable[..., SafetyRuntime],
        startup_buffer_pending: Callable[[RealAccountSession], Awaitable[bool]],
        apply_execution_config_to_ctx: Callable[[RealAccountSession, CycleContext], None],
        bind_demand_table_to_degradation: Callable[[RealAccountSession], None],
        bind_factory_progress_ledger: Callable[[RealAccountSession, CycleContext], None],
        cleanup_after_circuit_breaker: Callable[[int], Awaitable[None]],
        refresh_context_for_snapshot: (
            Callable[..., tuple[CycleContext, dict[str, Any] | None]] | None
        ) = None,
        push_session_snapshot: (
            Callable[..., Awaitable[None]] | None
        ) = None,
    ) -> None:
        self._sink = sink
        self._module_registry = module_registry
        self._platform_bridge = platform_bridge
        self._snapshot_streamer = snapshot_streamer
        self._get_scheduler_config = get_scheduler_config
        self._rng = rng
        self._get_session = get_session
        self._get_sessions_map = get_sessions_map
        self._build_safety_runtime = build_safety_runtime
        self._startup_buffer_pending = startup_buffer_pending
        self._apply_execution_config_to_ctx = apply_execution_config_to_ctx
        self._bind_demand_table_to_degradation = bind_demand_table_to_degradation
        self._bind_factory_progress_ledger = bind_factory_progress_ledger
        self._cleanup_after_circuit_breaker = cleanup_after_circuit_breaker
        self._refresh_context_override = refresh_context_for_snapshot
        self._push_snapshot_override = push_session_snapshot

    def _now_ms(self) -> int:
        return self._platform_bridge.now_ms()

    def _effective_task_registry(self) -> ModuleRegistry:
        return resolve_effective_task_registry(self._module_registry)

    def _refresh_context(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        if self._refresh_context_override is not None:
            return self._refresh_context_override(session, now_ms=now_ms)
        return self._snapshot_streamer.refresh_context_for_snapshot(session, now_ms=now_ms)

    async def _push_snapshot(self, session: RealAccountSession, *, now_ms: int) -> None:
        if self._push_snapshot_override is not None:
            await self._push_snapshot_override(session, now_ms=now_ms)
            return
        await self._snapshot_streamer.push_session_snapshot(session, now_ms=now_ms)

    # ------------------------------------------------------------------
    # Wakeup Aggregation & Resting Window Calculation (Zero Hardcoding)
    # ------------------------------------------------------------------

    @staticmethod
    def should_allow_periodic_reload_for_wave(
        *,
        initial_drain_mode: Literal["full", "p0_lightweight", "manual_single"],
        wake_kind: str,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> bool:
        """仅在常规全量巡检波次且非联盟城战独占期时放行预防性定期重载。"""
        if initial_drain_mode != "full":
            return False
        if wake_kind == "p0_schedule":
            return False
        if is_city_war_exclusive_active(desired_config, now_ms):
            return False
        return True

    def compute_resting_wake_window(
        self,
        hosting_time: str,
        now_ms: int,
        *,
        session: RealAccountSession | None = None,
    ) -> tuple[int | None, int | None, int | None]:
        open_ms = next_hosting_window_open_ms(hosting_time, now_ms)
        if open_ms is None:
            return None, None, None
        cfg = self._get_scheduler_config()
        min_s = max(0.0, float(cfg.window_open_jitter_min_s))
        max_s = max(min_s, float(cfg.window_open_jitter_max_s))
        jitter_s = self._rng.uniform(min_s, max_s)
        wake_min = open_ms + int(round(min_s * 1000.0))
        wake_max = open_ms + int(round(max_s * 1000.0))
        wake_at = open_ms + int(round(jitter_s * 1000.0))
        if session is not None and session.scheduler is not None:
            if session.scheduler.has_due_or_ready_p0(
                now_ms=open_ms, ctx=session.modular_ctx
            ):
                # 窗首已有到期 P0：豁免 1~5 分钟随机复工抖动，但绝不早于窗首 open_ms
                return open_ms, wake_max, open_ms
            p0_due = session.scheduler.earliest_p0_schedule_wake_ms(now_ms=open_ms)
            if p0_due is not None and open_ms <= p0_due < wake_at:
                return open_ms, wake_max, int(p0_due)
        return wake_min, wake_max, wake_at

    def build_wakeup_query_view(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        independent_module_loops: bool,
        ctx_override: CycleContext | None = None,
    ) -> WakeupQueryView:
        """基于当前会话构建零副作用只读 `WakeupQueryView`（兼容轻量测试假会话对象）。"""
        ctx = ctx_override if ctx_override is not None else getattr(session, "modular_ctx", None)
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
                        if tview is not None and getattr(tview, "state", None) is TaskState.SUSPENDED:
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
            resolver = getattr(module, "resolve_next_wakeup", None)
            if not callable(resolver):
                continue
            mod_id = module.descriptor.module_id
            units = tuple(module.task_units())
            if units:
                if not any(
                    view.is_task_allowed(mod_id, unit.descriptor.task_id)
                    for unit in units
                ):
                    continue
            else:
                if (
                    not view.is_module_allowed(mod_id)
                    or mod_id in view.paused_task_ids
                    or mod_id in view.degraded_task_ids
                ):
                    continue
            raw = resolver(view)
            cand = normalize_wakeup_candidate(
                raw,
                now_ms=now_ms,
                default_module_id=mod_id,
            )
            if cand is None:
                continue
            if cand.task_id and not view.is_task_allowed(mod_id, cand.task_id):
                continue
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
            resolver = getattr(module, "resolve_next_wakeup", None)
            if not callable(resolver):
                continue
            if units:
                if not any(
                    view.is_task_allowed(mod_id, unit.descriptor.task_id)
                    for unit in units
                ):
                    continue
            elif (
                not view.is_module_allowed(mod_id)
                or mod_id in view.paused_task_ids
                or mod_id in view.degraded_task_ids
            ):
                continue
            cand = normalize_wakeup_candidate(
                resolver(view),
                now_ms=now_ms,
                default_module_id=mod_id,
            )
            if cand is None:
                continue
            if cand.task_id and not view.is_task_allowed(mod_id, cand.task_id):
                continue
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

    # ------------------------------------------------------------------
    # State Transitions: Resting, Cooling, Guard Recovery, Emergency Stop
    # ------------------------------------------------------------------

    async def enter_resting_if_needed(
        self,
        session: RealAccountSession,
        *,
        hosting_time: str,
        now_ms: int,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._platform_bridge.stop_stream_if_streaming()
        self._platform_bridge.ensure_display_sleep_guard()

        need_transition = (
            session.run_status != "resting"
            or session.last_cooldown_tier != "resting"
            or session.next_wake_at is None
        )
        if not need_transition:
            return

        session.pending_manual_single_wave = False
        set_session_startup_buffer(session, now_ms=now_ms)
        was_resting = session.run_status == "resting"
        if session.pending_guard_recovery != "human":
            session.pending_guard_recovery = "non_human"
        wake_min, wake_max, wake_at = self.compute_resting_wake_window(
            hosting_time, now_ms, session=session
        )
        session.pending_window_open_jitter_until_ms = wake_at
        resting_wake_kind = (
            "p0_schedule"
            if (
                wake_at is not None
                and session.scheduler is not None
                and session.scheduler.has_due_or_ready_p0(
                    now_ms=wake_at, ctx=session.modular_ctx
                )
            )
            else "regular"
        )
        session.set_wake_window(
            cooldown_tier="resting",
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
            next_wake_kind=resting_wake_kind,
        )
        await self._sink.update_runtime_state(
            session.account_id,
            now_ms=now_ms,
            last_cooldown_tier="resting",
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        session.run_status = "resting"
        if session.safety is not None:
            session.safety.run_status = "resting"
            session.safety.cancel_user_takeover()
        self._platform_bridge.sync_overlay_state(
            status="resting",
            account_name=session.account_name,
            show=True,
            next_wake_at_ms=wake_at,
            next_wake_kind=resting_wake_kind,
            now_ms=now_ms,
            session=session,
        )
        if before_push_snapshot is not None:
            await before_push_snapshot()
        if not was_resting:
            await self._push_snapshot(session, now_ms=now_ms)
            await self._sink.append_event(
                session.account_id,
                epoch=session.epoch,
                ts=now_ms,
                module="登录与连接",
                status="waiting",
                title="进入托管休息时间窗（零截屏 · 零抢焦）",
                desc="当前时刻位于托管时间窗外，已停止截帧流并静默等待下次窗首复工。",
                wait_reason="位于托管时间窗之外",
                meta={"stage": "resting", "nextWakeAt": wake_at},
            )

    async def apply_guard_recovery_cleanup(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        human_interrupted: bool,
    ) -> None:
        """外层角色护栏重过干净主界面门禁后的统一清场重算（保留 manual_paused / 未跨日 degraded / 未跨日 daily / 持久化定时）。"""
        assert session.scheduler is not None
        ctx, _ = self._refresh_context(session, now_ms=now_ms)
        if human_interrupted:
            if (
                ctx.factory_progress_store is None
                and session.factory_progress_store is not None
            ):
                ctx.factory_progress_store = session.factory_progress_store
            invalidate_factory_progress_on_human_yield(ctx, reason="human_yield")
            invalidate_farm_progress_on_human_yield(ctx, reason="human_yield")
            if session.demand_table is not None:
                session.demand_table.clear_all()
        session.scheduler.on_guard_recovered(
            now_ms=now_ms,
            clear_ephemeral_schedules=human_interrupted,
            ctx=ctx,
        )
        await ctx.hydrate_persisted_state()
        await session.scheduler.refresh_eligibility(ctx)

    async def enter_quiescent_cooling(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        increment_cycle: bool,
        before_push_snapshot: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._platform_bridge.stop_stream_if_streaming()
        self._platform_bridge.ensure_display_sleep_guard()

        tier, wake_min, wake_max, t_reg, wake_at, wake_kind = (
            self.compute_quiescent_cooldown_window(session, now_ms=now_ms)
        )
        session.anchor_stage_completed_at_ms = None
        session.farm_stage_completed_at_ms = None
        session.pending_window_open_jitter_until_ms = None
        if increment_cycle:
            session.completed_cycles += 1
        session.last_checkpoint = "quiescent_cooldown"
        session.set_wake_window(
            cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
            next_wake_kind=wake_kind,
            regular_wake_at_ms=t_reg,
        )
        await self._sink.update_runtime_state(
            session.account_id,
            now_ms=now_ms,
            last_cooldown_tier=tier,
            next_wake_min_at=wake_min,
            next_wake_max_at=wake_max,
            next_wake_at=wake_at,
        )
        session.pending_manual_single_wave = False
        session.run_status = "cooling"
        if session.safety is not None:
            session.safety.run_status = "cooling"
        self._platform_bridge.sync_overlay_state(
            status="cooling",
            account_name=session.account_name,
            show=True,
            next_wake_at_ms=wake_at,
            next_wake_kind=wake_kind,
            now_ms=now_ms,
            session=session,
        )
        if before_push_snapshot is not None:
            await before_push_snapshot()
        await self._push_snapshot(session, now_ms=now_ms)
        if increment_cycle:
            self._platform_bridge.signal_event_threadsafe(session.cycle_event)

    async def handle_emergency_stop_incident(
        self, session: RealAccountSession, account_id: int
    ) -> None:
        assert session.safety is not None
        breaker = await session.safety.trigger_circuit_breaker(
            fault_code=FaultCode.EMERGENCY_STOP,
            reason="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
            stage="scheduler",
            title="已触发全局急停，保护性停机",
        )
        await self._sink.upsert_wave_log(
            account_id,
            **build_incident_wave_kwargs(
                epoch=session.epoch,
                ts_ms=self._now_ms(),
                module="登录与连接",
                title="已触发全局急停，保护性停机",
                detail="检测到全局急停热键（Ctrl+Shift+Q），已保护性停机",
                fault_code=FaultCode.EMERGENCY_STOP.value,
                snapshot_path=breaker.snapshot_path,
            ),
        )
        await self._cleanup_after_circuit_breaker(account_id)

    async def ensure_session_scheduler_ready(
        self,
        session: RealAccountSession,
        ctx: CycleContext,
        *,
        now_ms: int,
    ) -> TaskScheduler:
        """幂等初始化会话的扁平 `TaskScheduler`、需求表、共享账本、事实库与激励广告账本并完成水合。"""
        if session.scheduler is not None:
            return session.scheduler
        eff_task_reg = self._effective_task_registry()
        day_key = format_shanghai_day(now_ms)
        if session.demand_table is None:
            session.demand_table = ModuleDemandTable(
                registry=eff_task_reg,
                epoch=session.epoch,
                day_key=day_key,
            )
        else:
            session.demand_table.ensure_epoch(session.epoch)
            session.demand_table.ensure_day_key(day_key)
        self._bind_demand_table_to_degradation(session)
        session.ledger = SharedResourceLedger()
        session.fact_store = build_default_fact_store(
            day_key=day_key,
            epoch=session.epoch,
            clock_fn=self._now_ms,
            registry=eff_task_reg,
        )
        if session.rewarded_ad_ledger is None:
            session.rewarded_ad_ledger = RewardedAdSessionLedger(epoch=session.epoch)
        else:
            session.rewarded_ad_ledger.ensure_epoch(session.epoch)
        session.scheduler = TaskScheduler(
            registry=eff_task_reg,
            ledger=session.ledger,
            demand_table=session.demand_table,
            fact_store=session.fact_store,
            clock_fn=self._now_ms,
            observe_hud_on_ledger_fresh=True,
            cycle_loop_policy=self._get_scheduler_config().cycle_loop_policy,
            rewarded_ad_ledger=session.rewarded_ad_ledger,
            group_wakeup_resolver=(
                lambda gid, c, ts, _s=session: self.resolve_independent_group_wake_ms(
                    _s, gid, c, ts
                )
            ),
        )
        ctx.ledger = session.ledger
        ctx.fact_store = session.fact_store
        ctx.demand_table = session.demand_table
        ctx.rewarded_ad_ledger = session.rewarded_ad_ledger
        self._apply_execution_config_to_ctx(session, ctx)
        self._bind_factory_progress_ledger(session, ctx)
        await session.scheduler.hydrate(
            ctx,
            paused_targets=ctx.runtime_state.get("pausedTasks", ()),
        )
        return session.scheduler

    # ------------------------------------------------------------------
    # Duty Step & Flat Scheduler Wave Draining
    # ------------------------------------------------------------------

    async def step_duty_cycle(self, account_id: int) -> str:
        """执行单步周期值守状态机推进（供后台协程与离线确定性回归测试共用）。"""
        session = self._get_session(account_id)
        if session is None or session.stopped:
            return "stopped"
        self._platform_bridge.ensure_display_sleep_guard()
        ports = self._platform_bridge.platform_ports
        if ports is None:
            return "no_ports"
        if session.safety is None:
            session.safety = self._build_safety_runtime(
                ports=ports,
                account_id=account_id,
                epoch=session.epoch,
                account_name=session.account_name,
            )
            session.safety.run_status = session.run_status

        # 1. 全局急停最高优先级（即使在冷却或休息期立即响应）
        ev_poll = ports.activity_monitor.poll_interrupt()
        if ports.activity_monitor.is_emergency_stopped() or (
            ev_poll is not None and ev_poll.kind == "emergency_stop"
        ):
            await self.handle_emergency_stop_incident(session, account_id)
            return "circuit_breaker"

        # 2. 手动暂停：零截屏、零抢焦，不随冷却或空闲自动恢复
        if session.paused or session.safety.is_paused:
            if ports.window.is_streaming():
                ports.window.stop_stream()
            if session.run_status != "paused":
                session.paused = True
                session.run_status = "paused"
                session.safety.run_status = "paused"
                self._platform_bridge.sync_overlay_state(
                    status="paused", account_name=session.account_name, show=True
                )
                await self._push_snapshot(session, now_ms=self._now_ms())
            return "paused_wait"

        # 3. 托管时间窗与窗首 1~5 分钟随机复工抖动门控
        now_ms = self._now_ms()
        hosting_time = extract_hosting_time(session.desired_config)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        pending_manual_tid = (
            session.scheduler.peek_manual_trigger()
            if session.scheduler is not None
            else None
        )
        if not in_window and pending_manual_tid is None:
            await self.enter_resting_if_needed(
                session, hosting_time=hosting_time, now_ms=now_ms
            )
            self._platform_bridge.sync_overlay_for_scheduler(session, now_ms=now_ms)
            return "resting_wait"

        if await self._startup_buffer_pending(session):
            return "startup_wait"

        # 确保扁平 TaskScheduler、共享资源账本与上下文已完整绑定
        ctx, _ = self._refresh_context(session, now_ms=now_ms)
        await self.ensure_session_scheduler_ready(session, ctx, now_ms=now_ms)
        assert session.scheduler is not None

        # 3.5 活跃调度队列一键直接启动（冷却/休息态单任务唤醒）
        pending_manual_tid = session.scheduler.peek_manual_trigger()
        if pending_manual_tid is not None and (
            session.run_status in ("cooling", "resting")
            or session.pending_manual_single_wave
        ):
            was_pending_single = session.pending_manual_single_wave
            session.pending_manual_single_wave = False
            if session.scheduler.prepare_for_manual_trigger_wave(
                task_id=pending_manual_tid,
                now_ms=now_ms,
                ctx=ctx,
            ):
                await ctx.hydrate_persisted_state()
                session.set_wake_window(
                    cooldown_tier="",
                    next_wake_min_at=None,
                    next_wake_max_at=None,
                    next_wake_at=None,
                )
                session.run_status = "running"
                session.safety.run_status = "running"
                self._platform_bridge.sync_overlay_state(
                    status="running",
                    account_name=session.account_name,
                    show=True,
                    session=session,
                )
                return await self.run_flat_scheduler_duty_step(
                    session=session,
                    ports=ports,
                    account_id=account_id,
                    initial_drain_mode="manual_single",
                    original_t_regular=None,
                    wake_kind="manual_trigger",
                    manual_target_task_id=pending_manual_tid,
                )
            if was_pending_single:
                if session.safety is not None:
                    session.safety.cancel_user_takeover()
                if not in_window:
                    await self.enter_resting_if_needed(
                        session, hosting_time=hosting_time, now_ms=now_ms
                    )
                    self._platform_bridge.sync_overlay_for_scheduler(session, now_ms=now_ms)
                    return "resting_wait"
                await self.enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=False,
                )
                return "cooling_wait"
        elif session.pending_manual_single_wave:
            session.pending_manual_single_wave = False
            if session.safety is not None:
                session.safety.cancel_user_takeover()
            if not in_window:
                await self.enter_resting_if_needed(
                    session, hosting_time=hosting_time, now_ms=now_ms
                )
                self._platform_bridge.sync_overlay_for_scheduler(session, now_ms=now_ms)
                return "resting_wait"
            await self.enter_quiescent_cooling(
                session,
                now_ms=now_ms,
                increment_cycle=False,
            )
            return "cooling_wait"

        # 4. 托管休息窗首恢复门控：保留 1~5 分钟随机复工抖动，仅到期 P0 豁免
        if session.run_status == "resting":
            jitter_until = session.pending_window_open_jitter_until_ms
            if jitter_until is not None and now_ms < jitter_until:
                if not session.scheduler.has_due_or_ready_p0(now_ms=now_ms, ctx=ctx):
                    if ports.window.is_streaming():
                        ports.window.stop_stream()
                    self._platform_bridge.sync_overlay_for_scheduler(session, now_ms=now_ms)
                    return "resting_wait"
            session.pending_window_open_jitter_until_ms = None
            if session.pending_guard_recovery is None:
                session.pending_guard_recovery = "non_human"

        # 5. 轮间冷却休眠等待与唤醒纯内存预处理（冷却期零窗口探测、零截屏、零抢焦）
        initial_drain_mode: Literal["full", "p0_lightweight"] = "full"
        original_t_regular: int | None = None
        wake_kind = "cold_start" if session.completed_cycles == 0 else "guard_recovery"
        if session.run_status == "cooling":
            wake_at = session.next_wake_at
            if wake_at is not None and now_ms < wake_at:
                if ports.window.is_streaming():
                    ports.window.stop_stream()
                self._platform_bridge.sync_overlay_for_scheduler(session, now_ms=now_ms)
                return "cooling_wait"

            is_regular_wake = (
                session.regular_wake_at_ms is None
                or now_ms >= session.regular_wake_at_ms
            )
            session.scheduler.on_wake_tick(
                now_ms=now_ms,
                is_regular_wake=is_regular_wake,
                ctx=ctx,
            )
            await ctx.hydrate_persisted_state()
            await session.scheduler.refresh_eligibility(ctx)

            # 极端 0 ready 静默护栏：绝不拉起游戏窗口、绝不截屏、绝不走干净主界面门禁，静默重算下次唤醒继续休眠
            if not session.scheduler.has_ready_schedulable_tasks(now_ms=now_ms):
                await self.enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=False,
                )
                return "cooling_wait"

            initial_drain_mode = "full" if is_regular_wake else "p0_lightweight"
            wake_kind = "regular" if is_regular_wake else "p0_schedule"
            original_t_regular = None if is_regular_wake else session.regular_wake_at_ms
            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            session.run_status = "running"
            session.safety.run_status = "running"
            self._platform_bridge.sync_overlay_state(
                status="running",
                account_name=session.account_name,
                show=True,
                session=session,
            )
        else:
            # 冷启动或从 paused / resting 恢复：先纯内存校验是否存在可派发 ready 常态任务
            await ctx.hydrate_persisted_state()
            await session.scheduler.refresh_eligibility(ctx)
            has_work = (
                session.scheduler.would_have_ready_after_guard_recovery(
                    now_ms=now_ms,
                    clear_ephemeral_schedules=(session.pending_guard_recovery == "human"),
                )
                if session.pending_guard_recovery is not None
                else session.scheduler.has_ready_schedulable_tasks(now_ms=now_ms)
            )
            if not has_work:
                if session.pending_guard_recovery is not None:
                    await self.apply_guard_recovery_cleanup(
                        session,
                        now_ms=now_ms,
                        human_interrupted=(session.pending_guard_recovery == "human"),
                    )
                    session.pending_guard_recovery = None
                session.safety.cancel_user_takeover()
                await self.enter_quiescent_cooling(
                    session,
                    now_ms=now_ms,
                    increment_cycle=True,
                )
                return "cycled"

            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            if session.run_status != "running":
                session.run_status = "running"
                session.safety.run_status = "running"
                self._platform_bridge.sync_overlay_state(
                    status="running",
                    account_name=session.account_name,
                    show=True,
                    session=session,
                )

        # 6. 通过扁平 TaskScheduler 排空至队列静止
        return await self.run_flat_scheduler_duty_step(
            session=session,
            ports=ports,
            account_id=account_id,
            initial_drain_mode=initial_drain_mode,
            original_t_regular=original_t_regular,
            wake_kind=wake_kind,
        )

    async def run_flat_scheduler_duty_step(
        self,
        *,
        session: RealAccountSession,
        ports: PlatformPorts,
        account_id: int,
        initial_drain_mode: Literal["full", "p0_lightweight", "manual_single"] = "full",
        original_t_regular: int | None = None,
        wake_kind: str = "regular",
        manual_target_task_id: str | None = None,
    ) -> str:
        """通过扁平 `TaskScheduler` 在 `SafetyRuntime` 安全护栏内排空任务至队列静止（支持单任务手动直启波次）。"""
        assert session.safety is not None
        assert session.scheduler is not None
        scheduler = session.scheduler
        is_manual_single_wave = initial_drain_mode == "manual_single"

        wave_start_ms = self._now_ms()
        session.wave_seq += 1
        daily_wave_no = await self._sink.next_daily_wave_no(
            account_id, started_at_ms=wave_start_ms
        )
        tracker = WaveLogTracker(
            account_id=account_id,
            epoch=session.epoch,
            wave_no=daily_wave_no,
            wake_kind=wake_kind,
            started_at_ms=wave_start_ms,
            wave_id=f"{session.epoch}:w{session.wave_seq}",
        )
        session.active_wave_tracker = tracker
        session.safety.set_wave_observer(tracker)
        await self._snapshot_streamer.persist_wave_tracker(
            session, tracker, now_ms=wave_start_ms
        )

        state_box: dict[str, Any] = {
            "drain_mode": initial_drain_mode,
            "t_regular": original_t_regular,
            "executed_lightweight": set(),
            "idle_fill_rechecked": set(),
            "manual_target_task_id": manual_target_task_id,
            "manual_target_executed": False,
        }

        async def _on_clean_hud_ready(
            _rounds_started: int,
            guard_recovered: bool,
            human_interrupted: bool,
        ) -> None:
            ext_guard = session.pending_guard_recovery
            session.pending_guard_recovery = None
            if guard_recovered or ext_guard is not None:
                is_human = bool(human_interrupted or ext_guard == "human")
                if state_box["drain_mode"] == "manual_single":
                    cur_tid = (
                        state_box.get("manual_target_task_id")
                        or scheduler.peek_manual_trigger()
                    )
                    if cur_tid:
                        scheduler.prepare_for_manual_trigger_wave(
                            task_id=cur_tid,
                            now_ms=self._now_ms(),
                            ctx=session.modular_ctx,
                        )
                else:
                    await self.apply_guard_recovery_cleanup(
                        session,
                        now_ms=self._now_ms(),
                        human_interrupted=is_human,
                    )
                    state_box["drain_mode"] = "full"
                    state_box["t_regular"] = None
                    state_box["executed_lightweight"].clear()
                state_box["idle_fill_rechecked"].clear()
            else:
                state_box["idle_fill_rechecked"].clear()

        async def _on_task_running(tdesc: TaskDescriptor, _ctx: CycleContext) -> None:
            tracker.set_running_task(tdesc.display_name)
            await self._snapshot_streamer.push_task_running_metadata(
                session,
                tdesc,
                now_ms=self._now_ms(),
            )

        async def _drain_wave_on_clean_hud(_round_idx: int) -> CycleContext:
            ctx, _ = self._refresh_context(session, now_ms=self._now_ms())
            scheduler.begin_wave()
            session.anchor_stage_completed_at_ms = None
            session.farm_stage_completed_at_ms = None
            policy = self._get_scheduler_config().cycle_loop_policy
            anchor_task_ids = (
                frozenset(policy.stage_task_ids(policy.wakeup_anchor_stage_index))
                if (policy is not None and policy.wakeup_anchor_stage_index is not None)
                else frozenset()
            )
            max_steps = 256
            for _ in range(max_steps):
                cur_ms = self._now_ms()
                if state_box["drain_mode"] == "manual_single":
                    active_manual_tid = (
                        state_box.get("manual_target_task_id")
                        if not state_box.get("manual_target_executed")
                        else None
                    )
                    if active_manual_tid is None:
                        next_manual_tid = scheduler.peek_manual_trigger()
                        if next_manual_tid is None:
                            break
                        scheduler.prepare_for_manual_trigger_wave(
                            task_id=next_manual_tid,
                            now_ms=cur_ms,
                            ctx=ctx,
                        )
                        state_box["manual_target_task_id"] = next_manual_tid
                        state_box["manual_target_executed"] = False
                        active_manual_tid = next_manual_tid

                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                        only_task_id=active_manual_tid,
                        manual_trigger=True,
                    )
                    if rec is None:
                        state_box["manual_target_executed"] = True
                        continue
                    step_end_ms = self._now_ms()
                    if anchor_task_ids and rec.task_id in anchor_task_ids:
                        session.anchor_stage_completed_at_ms = step_end_ms
                    if rec.task_id == _FARM_REPLANT_TASK_ID:
                        session.farm_stage_completed_at_ms = step_end_ms
                    if rec.task_id == active_manual_tid:
                        state_box["manual_target_executed"] = True
                    session.last_checkpoint = f"task:{rec.task_id}"
                    tracker.record_task_step(
                        rec,
                        registry=self._effective_task_registry(),
                        now_ms=step_end_ms,
                    )
                    await self._snapshot_streamer.persist_wave_tracker(
                        session, tracker, now_ms=step_end_ms
                    )
                    await self._snapshot_streamer.push_task_exit_incremental_snapshot(
                        session,
                        rec,
                        now_ms=step_end_ms,
                    )
                    continue

                if (
                    state_box["drain_mode"] == "p0_lightweight"
                    and state_box["t_regular"] is not None
                    and cur_ms >= int(state_box["t_regular"])
                ):
                    state_box["drain_mode"] = "full"
                    state_box["t_regular"] = None
                    scheduler.upgrade_lightweight_wake_to_regular(
                        now_ms=cur_ms,
                        executed_task_ids=state_box["executed_lightweight"],
                        ctx=ctx,
                    )
                    await ctx.hydrate_persisted_state()
                    await scheduler.refresh_eligibility(ctx)

                queued_manual_tid = scheduler.peek_manual_trigger()
                if queued_manual_tid is not None:
                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                        only_task_id=queued_manual_tid,
                        manual_trigger=True,
                    )
                else:
                    rec = await scheduler.step_once(
                        ctx,
                        on_task_running=_on_task_running,
                    )
                if rec is not None:
                    step_end_ms = self._now_ms()
                    if anchor_task_ids and rec.task_id in anchor_task_ids:
                        session.anchor_stage_completed_at_ms = step_end_ms
                    if rec.task_id == _FARM_REPLANT_TASK_ID:
                        session.farm_stage_completed_at_ms = step_end_ms
                    if state_box["drain_mode"] == "p0_lightweight":
                        state_box["executed_lightweight"].add(rec.task_id)
                        for peer_tid in rec.outcome.peer_outcomes:
                            state_box["executed_lightweight"].add(str(peer_tid).strip())
                    session.last_checkpoint = f"task:{rec.task_id}"
                    tracker.record_task_step(
                        rec,
                        registry=self._effective_task_registry(),
                        now_ms=step_end_ms,
                    )
                    await self._snapshot_streamer.persist_wave_tracker(
                        session, tracker, now_ms=step_end_ms
                    )
                    await self._snapshot_streamer.push_task_exit_incremental_snapshot(
                        session,
                        rec,
                        now_ms=step_end_ms,
                    )
                    continue

                if (
                    state_box["drain_mode"] == "p0_lightweight"
                    and state_box["t_regular"] is not None
                    and self._now_ms() >= int(state_box["t_regular"])
                ):
                    continue

                if state_box["drain_mode"] == "full":
                    reactivated = await scheduler.recheck_idle_fill_before_quiescence(
                        ctx,
                        rechecked_task_ids=state_box["idle_fill_rechecked"],
                        now_ms=self._now_ms(),
                    )
                    if reactivated:
                        continue

                break
            return ctx

        async def _execute_guarded() -> Any:
            assert session.safety is not None
            return await session.safety.run_guarded_cycle(
                _drain_wave_on_clean_hud,
                desired_config=session.desired_config,
                max_restarts=self._get_scheduler_config().max_restarts_per_cycle,
                on_clean_hud_ready=_on_clean_hud_ready,
                allow_periodic_reload=lambda: self.should_allow_periodic_reload_for_wave(
                    initial_drain_mode=initial_drain_mode,
                    wake_kind=wake_kind,
                    desired_config=session.desired_config,
                    now_ms=self._now_ms(),
                ),
            )

        if is_manual_single_wave:
            session.manual_single_bypass_hosting_window = True
        try:
            if getattr(ports.clock, "is_virtual", False):
                outcome = await _execute_guarded()
            else:
                outcome = await asyncio.to_thread(lambda: asyncio.run(_execute_guarded()))
        except ForbiddenClickError as exc:
            breaker = None
            if session.safety is not None:
                breaker = await session.safety.trigger_circuit_breaker(
                    fault_code=FaultCode.FORBIDDEN_CLICK_BLOCKED,
                    reason=(
                        f"点击命中防误触硬黑名单禁区（{exc.zone_name}，stage={exc.stage}，"
                        f"({exc.x:.0f},{exc.y:.0f})），已触发安全熔断停止托管"
                    ),
                    stage="round_execution",
                    module="登录与连接",
                    title="防误触禁区拦截熔断",
                )
            outcome = GuardedCycleOutcome(
                status="circuit_breaker",
                rounds_started=1,
                hud_gate_runs=0,
                yield_count=0,
                pause_count=0,
                reconnect_count=0,
                breaker=breaker,
            )
        finally:
            if is_manual_single_wave:
                session.manual_single_bypass_hosting_window = False
            if session.safety is not None:
                session.safety.set_wave_observer(None)
        session.hud_gate_runs_total += outcome.hud_gate_runs

        if outcome.status == "circuit_breaker":
            await self._snapshot_streamer.finalize_and_persist_wave(
                session,
                tracker,
                ended_at_ms=self._now_ms(),
                outcome_status="circuit_breaker",
                outcome=outcome,
                next_state="error",
            )
            await self._cleanup_after_circuit_breaker(account_id)
            return "circuit_breaker"

        sessions_map = self._get_sessions_map()
        if (
            outcome.status == "stopped"
            or account_id not in sessions_map
            or sessions_map[account_id].epoch != session.epoch
        ):
            end_ms = self._now_ms()
            next_st = "stopped"
            if account_id in sessions_map and sessions_map[account_id].epoch == session.epoch:
                ht = extract_hosting_time(session.desired_config)
                if not is_within_hosting_window(ht, end_ms):
                    next_st = "resting"

                    async def _finalize_stopped_resting_wave() -> None:
                        await self._snapshot_streamer.finalize_and_persist_wave(
                            session,
                            tracker,
                            ended_at_ms=end_ms,
                            outcome_status="stopped",
                            outcome=outcome,
                            next_state="resting",
                            next_wake_at=session.next_wake_at,
                            next_wake_kind=session.next_wake_kind,
                        )

                    await self.enter_resting_if_needed(
                        session,
                        hosting_time=ht,
                        now_ms=end_ms,
                        before_push_snapshot=_finalize_stopped_resting_wave,
                    )
            if not tracker.is_finalized:
                await self._snapshot_streamer.finalize_and_persist_wave(
                    session,
                    tracker,
                    ended_at_ms=end_ms,
                    outcome_status="stopped",
                    outcome=outcome,
                    next_state=next_st,
                    next_wake_at=session.next_wake_at if next_st == "resting" else None,
                    next_wake_kind=session.next_wake_kind if next_st == "resting" else None,
                )
            return "resting_wait" if next_st == "resting" else "stopped"

        if ports.window.is_streaming():
            ports.window.stop_stream()

        end_ms = self._now_ms()
        ht_after = extract_hosting_time(session.desired_config)
        if not is_within_hosting_window(ht_after, end_ms):
            session.completed_cycles += 1

            async def _finalize_resting_wave() -> None:
                await self._snapshot_streamer.finalize_and_persist_wave(
                    session,
                    tracker,
                    ended_at_ms=end_ms,
                    outcome_status=outcome.status,
                    outcome=outcome,
                    next_state="resting",
                    next_wake_at=session.next_wake_at,
                    next_wake_kind=session.next_wake_kind,
                )

            await self.enter_resting_if_needed(
                session,
                hosting_time=ht_after,
                now_ms=end_ms,
                before_push_snapshot=_finalize_resting_wave,
            )
            if not tracker.is_finalized:
                await _finalize_resting_wave()
            self._platform_bridge.signal_event_threadsafe(session.cycle_event)
            return "cycled"

        async def _finalize_cooling_wave() -> None:
            await self._snapshot_streamer.finalize_and_persist_wave(
                session,
                tracker,
                ended_at_ms=end_ms,
                outcome_status=outcome.status,
                outcome=outcome,
                next_state="cooling",
                next_wake_at=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
            )

        await self.enter_quiescent_cooling(
            session,
            now_ms=end_ms,
            increment_cycle=True,
            before_push_snapshot=_finalize_cooling_wave,
        )
        return "cycled"

    async def run_duty_loop(
        self,
        account_id: int,
        epoch: str,
        *,
        step_duty_cycle_override: Callable[[int], Awaitable[str]] | None = None,
    ) -> None:
        """后台周期值守协程：在活跃窗持续巡检，冷却/休息/暂停期通过 asyncio.Event 零阻塞挂起。"""
        await drive_duty_loop(
            account_id,
            epoch,
            get_session=self._get_session,
            get_idle_poll_s=lambda: self._get_scheduler_config().idle_poll_s,
            step_duty_cycle=(
                step_duty_cycle_override
                if step_duty_cycle_override is not None
                else self.step_duty_cycle
            ),
            cleanup_after_circuit_breaker=self._cleanup_after_circuit_breaker,
        )


__all__ = ["DutyCycleDriver", "drive_duty_loop"]
