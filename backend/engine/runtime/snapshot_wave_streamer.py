"""运行快照、调度投影与波次日志推流协作者（Spec #330 / #348）。

职责：
1. 构建会话调度态快照（运行/冷却/休息/暂停/停机态与 `p0_schedule` 推断）及停机态静态调度快照；
2. 刷新 `CycleContext` 视图并执行双边界推流：
   - 双边界 ①：任务进入 `running` 仅推送轻量调度元数据并递增 `revision`（不动 25 张业务卡片）；
   - 双边界 ②：任务退出回干净主界面后按受影响卡片增量刷新，并归一化发射聚合事件；
3. 负责 `WaveLogTracker` 运行期落盘与终态封账持久化，阻断停机后在途线程以旧 `running` 状态覆写。
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any, Callable, Mapping

from backend.engine.core import (
    CardAssembler,
    CycleContext,
    ModuleRegistry,
    TaskDescriptor,
    TaskStepRecord,
    build_static_scheduler_snapshot,
    resolve_effective_task_registry,
)
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import set_rewarded_ad_ledger
from backend.engine.runtime.session import RealAccountSession
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.wave_log_tracker import WaveLogTracker
from backend.vision.ports import PlatformPorts


class SnapshotWaveStreamer:
    """运行快照装配持久化、事件归一化发射与波次日志卡片投射推流协作者。"""

    def __init__(
        self,
        *,
        sink: EngineSink,
        engine_type: str,
        module_registry: ModuleRegistry,
        card_assembler: CardAssembler,
        now_ms: Callable[[], int],
        get_platform_ports: Callable[[], PlatformPorts | None],
        is_session_active: Callable[[int], bool],
        sync_overlay_for_scheduler: Callable[..., None],
        signal_status_event: Callable[[asyncio.Event], None],
        apply_execution_config_to_ctx: Callable[[RealAccountSession, CycleContext], None] | None = None,
        refresh_context_override: Callable[..., tuple[CycleContext, dict[str, Any] | None]] | None = None,
    ) -> None:
        self._sink = sink
        self._engine_type = str(engine_type or "wechat_vision")
        self._module_registry = module_registry
        self._card_assembler = card_assembler
        self._now_ms = now_ms
        self._get_platform_ports = get_platform_ports
        self._is_session_active = is_session_active
        self._sync_overlay_for_scheduler = sync_overlay_for_scheduler
        self._signal_status_event = signal_status_event
        self._apply_execution_config_to_ctx = apply_execution_config_to_ctx
        self._refresh_context_override = refresh_context_override

    def _effective_task_registry(self) -> ModuleRegistry:
        return resolve_effective_task_registry(self._module_registry)

    @staticmethod
    def _build_runtime_metadata(session: RealAccountSession) -> dict[str, Any]:
        return {
            "startupReadyAtMs": session.startup_ready_at_ms,
            "startupGraceWaiting": (
                bool(session.startup_grace_waiting) and session.run_status == "running"
            ),
            **(
                {"kickoffCooldown": dict(session.safety.kickoff_cooldown_info)}
                if session.safety
                and session.safety.kickoff_cooldown_info
                and session.run_status == "running"
                else {}
            ),
            **(
                session.safety.yield_metadata
                if session.safety and session.run_status == "yielding"
                else {}
            ),
        }

    # ------------------------------------------------------------------
    # Scheduler Snapshot & Context Refresh
    # ------------------------------------------------------------------

    def build_session_scheduler_snapshot(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        queue_state_override: str | None = None,
    ) -> dict[str, Any]:
        if queue_state_override is not None:
            resolved_q = queue_state_override
        elif session.run_status in ("stopped", "error"):
            resolved_q = "idle"
        elif session.run_status in ("cooling", "resting", "paused", "yielding"):
            resolved_q = "quiescent"
        else:
            resolved_q = None

        if resolved_q == "idle":
            wake_at = None
            wake_kind = None
        elif session.run_status in ("cooling", "resting"):
            wake_at = session.next_wake_at
            wake_kind = session.next_wake_kind
            if wake_at is not None and wake_kind is None:
                p0_due = (
                    session.scheduler.earliest_p0_schedule_wake_ms(now_ms=now_ms)
                    if session.scheduler is not None
                    else None
                )
                wake_kind = (
                    "p0_schedule"
                    if (p0_due is not None and p0_due <= wake_at)
                    else "regular"
                )
        else:
            wake_at = None
            wake_kind = None

        if session.scheduler is not None:
            snap = session.scheduler.build_scheduler_snapshot(
                now_ms=now_ms,
                queue_state=resolved_q,
                next_wake_at_ms=wake_at,
                next_wake_kind=wake_kind,
                projection=session.projection,
                degradation=(
                    session.safety.degradation if session.safety is not None else None
                ),
                demand_table=session.demand_table,
            )
            if resolved_q == "idle":
                snap["runningTaskId"] = None
                snap["runningDisplayName"] = None
            return snap

        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            session.account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(session.account_id)
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id, include_failed=True
        )
        return build_static_scheduler_snapshot(
            desired_config=session.desired_config,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            now_ms=now_ms,
            queue_state=resolved_q or "draining",
            registry=self._module_registry,
            projection=session.projection,
            pending_redeem_codes=pending_codes,
            next_wake_at_ms=wake_at,
            next_wake_kind=wake_kind,
            demand_table=session.demand_table,
        )

    def build_idle_static_scheduler_snapshot(
        self,
        account_id: int,
        *,
        now_ms: int,
        project_config_fn: Callable[[Mapping[str, Any]], SchedulingProjection],
    ) -> dict[str, Any]:
        """构建停机/无活跃会话角色对应的静态调度快照（供离线单任务暂停刷新视图）。"""
        cfg_rec = self._sink.store.get_account_config(account_id)
        desired_cfg = cfg_rec["desiredConfig"] if cfg_rec is not None else {}
        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(account_id)
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            account_id, include_failed=True
        )
        proj = project_config_fn(desired_cfg) if desired_cfg else None
        return build_static_scheduler_snapshot(
            desired_config=desired_cfg,
            daily_ledger=daily_ledger,
            runtime_state=runtime_state,
            now_ms=now_ms,
            queue_state="idle",
            registry=self._module_registry,
            projection=proj,
            pending_redeem_codes=pending_codes,
        )

    def refresh_context_for_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        acc = self._sink.store.get_account(session.account_id)
        window_title = str((acc or {}).get("engineBinding", {}).get("windowTitle", "") or "")
        pending_codes = self._sink.store.list_pending_active_redeem_codes_for_account(
            session.account_id,
            include_failed=True,
        )
        daily_ledger = self._sink.store.get_real_engine_daily_ledger(
            session.account_id, now_ms=now_ms
        )
        runtime_state = self._sink.store.get_real_engine_runtime_state(session.account_id)

        ctx = session.modular_ctx
        if ctx is None:
            ctx = CycleContext.for_snapshot(
                account_id=session.account_id,
                epoch=session.epoch,
                desired_config=session.desired_config,
                projection=session.projection,
                sink=self._sink,
                now_ms=now_ms,
                config_revision=session.config_revision,
                projection_version=session.projection_version,
                run_status=session.run_status,
                window_title=window_title,
                ports=self._get_platform_ports(),
                safety=session.safety,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                pending_redeem_codes=pending_codes,
                completed_cycles=session.completed_cycles,
                last_cooldown_tier=session.last_cooldown_tier,
                next_wake_min_at=session.next_wake_min_at,
                next_wake_max_at=session.next_wake_max_at,
                next_wake_at=session.next_wake_at,
                registered_module_ids=self._module_registry.module_ids,
                clock_fn=self._now_ms,
                ledger=session.ledger,
                demand_table=session.demand_table,
                fact_store=session.fact_store,
            )
            if session.rewarded_ad_ledger is not None:
                set_rewarded_ad_ledger(ctx, session.rewarded_ad_ledger)
            session.modular_ctx = ctx
        else:
            ctx.epoch = session.epoch
            if ctx.fact_store is None and session.fact_store is not None:
                ctx.fact_store = session.fact_store
            if ctx.ledger is None and session.ledger is not None:
                ctx.ledger = session.ledger
            if session.demand_table is not None:
                session.demand_table.ensure_epoch(session.epoch)
                session.demand_table.ensure_day_key(format_shanghai_day(now_ms))
                ctx.demand_table = session.demand_table
            if session.rewarded_ad_ledger is not None:
                session.rewarded_ad_ledger.ensure_epoch(session.epoch)
                set_rewarded_ad_ledger(ctx, session.rewarded_ad_ledger)
            ctx.refresh_snapshot_view(
                now_ms=now_ms,
                run_status=session.run_status,
                config_revision=session.config_revision,
                projection_version=session.projection_version,
                desired_config=session.desired_config,
                projection=session.projection,
                window_title=window_title,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                pending_redeem_codes=pending_codes,
                completed_cycles=session.completed_cycles,
                last_cooldown_tier=session.last_cooldown_tier,
                next_wake_min_at=session.next_wake_min_at,
                next_wake_max_at=session.next_wake_max_at,
                next_wake_at=session.next_wake_at,
                registered_module_ids=self._module_registry.module_ids,
            )
        if self._apply_execution_config_to_ctx is not None:
            self._apply_execution_config_to_ctx(session, ctx)
        return ctx, acc

    def _resolve_context_for_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> tuple[CycleContext, dict[str, Any] | None]:
        if self._refresh_context_override is not None:
            return self._refresh_context_override(session, now_ms=now_ms)
        return self.refresh_context_for_snapshot(session, now_ms=now_ms)

    # ------------------------------------------------------------------
    # Dual-Boundary Snapshot Streaming & Aggregated Event Emission
    # ------------------------------------------------------------------

    async def push_session_snapshot(
        self, session: RealAccountSession, *, now_ms: int
    ) -> None:
        ctx, acc = self._resolve_context_for_snapshot(session, now_ms=now_ms)
        modules = self._card_assembler.assemble_cards(ctx)
        session.cached_module_cards = copy.deepcopy(modules)
        role_card = self._card_assembler.build_role_card(ctx, account_row=acc)
        scheduler_snap = self.build_session_scheduler_snapshot(session, now_ms=now_ms)
        await self._sink.push_scheduling_projection(
            session.account_id,
            engine_type=self._engine_type,
            epoch=session.epoch,
            config_revision=session.config_revision,
            projection_version=session.projection_version,
            projection=session.projection.to_summary_dict(),
            updated_at=now_ms,
        )
        await self._sink.push_snapshot(
            session.account_id,
            epoch=session.epoch,
            online=True,
            limited=False,
            stale=False,
            run_status=session.run_status,
            runtime_metadata=self._build_runtime_metadata(session),
            role_card=role_card,
            role_entities=None,
            modules=modules,
            chat_state={},
            updated_at=now_ms,
            scheduler=scheduler_snap,
        )
        self._signal_status_event(session.status_event)

    async def push_task_running_metadata(
        self,
        session: RealAccountSession,
        tdesc: TaskDescriptor,
        *,
        now_ms: int,
    ) -> None:
        """双边界 ①：任务进入 running 仅推送轻量调度元数据并递增 revision（绝不重算或改动 25 张业务卡片）。"""
        if session.stopped or not self._is_session_active(session.account_id):
            return
        self._sync_overlay_for_scheduler(
            session.account_id,
            running_task_name=tdesc.group_display_name or tdesc.display_name,
            now_ms=now_ms,
        )
        scheduler_snap = self.build_session_scheduler_snapshot(
            session,
            now_ms=now_ms,
            queue_state_override="draining",
        )
        await self._sink.update_snapshot_scheduler(
            session.account_id,
            scheduler_snap,
            updated_at=now_ms,
            run_status="running",
        )
        self._signal_status_event(session.status_event)

    async def push_task_exit_incremental_snapshot(
        self,
        session: RealAccountSession,
        record: TaskStepRecord,
        *,
        now_ms: int,
    ) -> None:
        """双边界 ②：任务退出回干净主界面后增量刷新受影响业务卡片与调度态，并按需发射至多 1 条实效任务事件。"""
        if session.stopped or not self._is_session_active(session.account_id):
            return
        ctx, acc = self._resolve_context_for_snapshot(session, now_ms=now_ms)

        affected_cards: set[str] = set()
        eff_reg = self._effective_task_registry()
        primary_mod = eff_reg.module_for_task(
            record.task_id
        ) or self._module_registry.module_for_task(record.task_id)
        if primary_mod is not None and primary_mod.descriptor.target_card:
            affected_cards.add(primary_mod.descriptor.target_card)
        for peer_tid in record.outcome.peer_outcomes:
            peer_mod = eff_reg.module_for_task(
                peer_tid
            ) or self._module_registry.module_for_task(peer_tid)
            if peer_mod is not None and peer_mod.descriptor.target_card:
                affected_cards.add(peer_mod.descriptor.target_card)
        if record.baseline_observed:
            affected_cards.update({"登录与连接", "资源"})
        if ctx.degradation.list_degraded_buildings():
            affected_cards.add("建筑")

        if not session.cached_module_cards:
            session.cached_module_cards = self._card_assembler.assemble_cards(ctx)
        elif affected_cards:
            delta_cards = self._card_assembler.assemble_cards_for_targets(
                ctx, affected_cards
            )
            session.cached_module_cards.update(delta_cards)

        role_card = self._card_assembler.build_role_card(ctx, account_row=acc)
        scheduler_snap = self.build_session_scheduler_snapshot(
            session,
            now_ms=now_ms,
            queue_state_override="draining",
        )
        await self._sink.push_snapshot(
            session.account_id,
            epoch=session.epoch,
            online=True,
            limited=False,
            stale=False,
            run_status=session.run_status,
            runtime_metadata=self._build_runtime_metadata(session),
            role_card=role_card,
            role_entities=None,
            modules=copy.deepcopy(session.cached_module_cards),
            chat_state={},
            updated_at=now_ms,
            scheduler=scheduler_snap,
        )
        events_to_emit = (
            record.emitted_events
            if record.emitted_events
            else ((record.emitted_event,) if record.emitted_event is not None else ())
        )
        for ev_item in events_to_emit:
            await self.emit_aggregated_event(session, ev_item)
        self._signal_status_event(session.status_event)

    async def emit_aggregated_event(
        self, session: RealAccountSession, event: Mapping[str, Any] | None
    ) -> None:
        if event is None:
            return
        module_name = str(event.get("module") or "登录与连接")
        allowed_cards = set(self._card_assembler.active_card_capabilities().keys())
        if module_name not in allowed_cards:
            module_name = (
                "登录与连接"
                if "登录与连接" in allowed_cards
                else (next(iter(allowed_cards)) if allowed_cards else "登录与连接")
            )
        await self._sink.append_event(
            session.account_id,
            epoch=session.epoch,
            ts=int(event.get("ts") or self._now_ms()),
            module=module_name,
            status=str(event.get("status") or "info"),
            title=str(event.get("title") or ""),
            desc=str(event.get("desc") or ""),
            error_reason=str(event.get("errorReason") or ""),
            wait_reason=str(event.get("waitReason") or ""),
            meta=dict(event.get("meta") or {}),
        )

    # ------------------------------------------------------------------
    # Wave Log Persistence & Finalization
    # ------------------------------------------------------------------

    async def persist_wave_tracker(
        self,
        session: RealAccountSession,
        tracker: WaveLogTracker,
        *,
        now_ms: int,
        allow_finalized: bool = False,
    ) -> None:
        # 并发保护：stop() 已封账后，在途后台线程不得以旧 running 状态覆写已终态波次
        if not allow_finalized and (session.stopped or tracker.is_finalized):
            return
        await self._sink.upsert_wave_log(
            session.account_id,
            **tracker.to_store_kwargs(now_ms=now_ms),
        )

    async def finalize_and_persist_wave(
        self,
        session: RealAccountSession,
        tracker: WaveLogTracker,
        *,
        ended_at_ms: int,
        outcome_status: str,
        outcome: Any = None,
        next_state: str = "",
        next_wake_at: int | None = None,
        next_wake_kind: str | None = None,
    ) -> None:
        changed = tracker.finalize(
            ended_at_ms=ended_at_ms,
            outcome_status=outcome_status,
            rounds_started=(outcome.rounds_started if outcome is not None else None),
            hud_gate_runs=(outcome.hud_gate_runs if outcome is not None else None),
            yield_count=(outcome.yield_count if outcome is not None else None),
            pause_count=(outcome.pause_count if outcome is not None else None),
            reconnect_count=(outcome.reconnect_count if outcome is not None else None),
            breaker=(outcome.breaker if outcome is not None else None),
            next_state=next_state,
            next_wake_at=next_wake_at,
            next_wake_kind=next_wake_kind,
        )
        if changed:
            await self.persist_wave_tracker(
                session, tracker, now_ms=ended_at_ms, allow_finalized=True
            )
        if session.active_wave_tracker is tracker:
            session.active_wave_tracker = None


__all__ = ["SnapshotWaveStreamer"]
