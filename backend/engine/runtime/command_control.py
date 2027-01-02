"""真实执行引擎运行期外部命令控制面协作者（ADR-0039 / ADR-0040 / Spec #364）。

收敛自 `RealExecutionEngine` 的外部控制命令编排：
- `bind_active_scheduler`：活跃会话与调度器/需求表绑定；
- `on_config_updated`：期望配置热更新、托管窗切换与调度投影重算；
- `on_redeem_codes_updated`：全局兑换码池刷新广播；
- `set_task_paused`：单任务/折叠分组持久化暂停与恢复；
- `clear_task_degradation`：当前会话局部降级解除与快照刷新；
- `trigger_task_now`：单任务一键直接启动（含冲突校验、启动缓冲与快照同步）。
"""

from __future__ import annotations

import copy
import math
from typing import Any, Awaitable, Callable, Iterable, Mapping

from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
    REAL_STATUS_LABELS,
    TaskControlConflictError,
    TaskScheduler,
    apply_paused_target_mutation,
    detect_changed_task_targets,
    resolve_clear_degradation_target,
    resolve_trigger_task_target,
)
from backend.engine.core.time_window import is_within_hosting_window
from backend.engine.protocol import EngineSink
from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver
from backend.engine.runtime.platform_overlay_bridge import PlatformOverlayBridge
from backend.engine.runtime.session import (
    DEFAULT_MANUAL_TRIGGER_DELAY_S,
    RealAccountSession,
    RealSchedulerConfig,
    extract_hosting_time,
    set_session_startup_buffer,
)
from backend.engine.runtime.session_lifecycle import SessionLifecycleManager
from backend.engine.runtime.snapshot_wave_streamer import SnapshotWaveStreamer
from backend.engine.safety_runtime import STARTUP_GRACE_OVERLAY_LABEL
from backend.engine.scheduling_projector import SchedulingProjection


class EngineCommandController:
    """真实执行引擎外部控制命令面协作者（热重载、任务暂停、解除降级与一键直启）。"""

    def __init__(
        self,
        *,
        sink: EngineSink,
        module_registry: ModuleRegistry,
        platform_bridge: PlatformOverlayBridge,
        snapshot_streamer: SnapshotWaveStreamer,
        duty_driver: DutyCycleDriver,
        lifecycle: SessionLifecycleManager,
        get_scheduler_config: Callable[[], RealSchedulerConfig],
        project_for_config: Callable[[Mapping[str, Any]], SchedulingProjection],
        now_ms: Callable[[], int],
        push_session_snapshot: Callable[..., Awaitable[None]],
        sessions: dict[int, RealAccountSession] | None = None,
        get_sessions: Callable[[], dict[int, RealAccountSession]] | None = None,
    ) -> None:
        self._sink = sink
        self._module_registry = module_registry
        self._platform_bridge = platform_bridge
        self._snapshot_streamer = snapshot_streamer
        self._duty_driver = duty_driver
        self._lifecycle = lifecycle
        self._get_scheduler_config = get_scheduler_config
        self._project_for_config = project_for_config
        self._now_ms = now_ms
        self._push_session_snapshot = push_session_snapshot
        self._sessions_fallback: dict[int, RealAccountSession] = (
            sessions if sessions is not None else {}
        )
        self._get_sessions = get_sessions
        self._redeem_refresh_count: int = 0

    @property
    def _sessions(self) -> dict[int, RealAccountSession]:
        if self._get_sessions is not None:
            return self._get_sessions()
        return self._sessions_fallback

    @property
    def redeem_refresh_count(self) -> int:
        return self._redeem_refresh_count

    def bind_active_scheduler(
        self,
        account_id: int,
        scheduler: TaskScheduler | None,
        ctx: CycleContext | None = None,
    ) -> None:
        """为活跃角色会话绑定当前扁平调度器与上下文，使活跃排空期热更新、单任务暂停与解除降级共用同一实例。"""
        session = self._sessions.get(account_id)
        if session is None:
            return
        session.scheduler = scheduler
        session.ledger = scheduler.ledger if scheduler is not None else None
        if scheduler is not None and scheduler.demand_table is not None:
            session.demand_table = scheduler.demand_table
        elif ctx is not None and ctx.demand_table is not None:
            session.demand_table = ctx.demand_table
            if scheduler is not None:
                scheduler.bind_demand_table(session.demand_table)
        elif scheduler is not None and session.demand_table is not None:
            scheduler.bind_demand_table(session.demand_table)
        if ctx is not None:
            session.modular_ctx = ctx
        if session.modular_ctx is not None and session.ledger is not None:
            session.modular_ctx.ledger = session.ledger
        if session.modular_ctx is not None and session.demand_table is not None:
            session.modular_ctx.demand_table = session.demand_table
        self._lifecycle.bind_demand_table_to_degradation(session)

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None:
        session = self._sessions.get(account_id)
        if session is None:
            return None

        now_ms = self._now_ms()
        prev_cfg = session.desired_config
        cfg_copy = copy.deepcopy(desired_config)
        session.desired_config = cfg_copy
        session.config_revision = int(config_revision)
        session.projection = self._project_for_config(cfg_copy)
        session.projection_version += 1

        hosting_time = extract_hosting_time(cfg_copy)
        in_window = is_within_hosting_window(hosting_time, now_ms)
        should_wake_loop = await self._apply_config_window_transition(
            session,
            account_id=account_id,
            hosting_time=hosting_time,
            in_window=in_window,
            now_ms=now_ms,
        )

        if session.scheduler is not None and session.modular_ctx is not None:
            changed_targets = detect_changed_task_targets(
                prev_cfg, cfg_copy, registry=session.scheduler.registry
            )
            await session.scheduler.apply_config_update(
                session.modular_ctx,
                desired_config=cfg_copy,
                projection=session.projection,
                changed_task_ids=changed_targets,
            )
        elif session.demand_table is not None:
            session.demand_table.prune_for_projection(session.projection)

        if not session.paused and session.run_status != "paused":
            self._platform_bridge.sync_overlay_state(
                status=session.run_status,
                account_name=session.account_name,
                show=True,
                label_override=(
                    STARTUP_GRACE_OVERLAY_LABEL
                    if session.run_status == "running" and session.startup_grace_waiting
                    else None
                ),
                next_wake_at_ms=session.next_wake_at,
                next_wake_kind=session.next_wake_kind,
                now_ms=now_ms,
                session=session,
            )

        if should_wake_loop:
            session.wake_event.set()
        await self._push_session_snapshot(session, now_ms=now_ms)
        active_sources = list(session.projection.factory.active_demand_priority)
        status_label = REAL_STATUS_LABELS.get(session.run_status, "运行中")
        await self._sink.append_event(
            account_id,
            epoch=session.epoch,
            ts=now_ms,
            module="登录与连接",
            status="info",
            title=f"配置热更新已重算排产投影 (#v{config_revision})",
            desc=(
                f"生效需求源：{', '.join(active_sources) if active_sources else '无'} · "
                f"当前状态：{status_label}"
            ),
            meta={
                "configRevision": int(config_revision),
                "projectionVersion": session.projection_version,
                "activeDemandPriority": active_sources,
            },
        )

    async def _apply_config_window_transition(
        self,
        session: RealAccountSession,
        *,
        account_id: int,
        hosting_time: str,
        in_window: bool,
        now_ms: int,
    ) -> bool:
        # 严格守则：配置热更新绝不自动解除手动暂停 paused；休眠期（cooling）热更新绝不提前打破休眠（切出托管窗除外）
        if session.paused or session.run_status == "paused":
            return False
        if not in_window:
            session.pending_manual_single_wave = False
            set_session_startup_buffer(session, now_ms=now_ms)
            self._platform_bridge.stop_stream_if_streaming()
            session.run_status = "resting"
            if session.safety is not None:
                session.safety.run_status = "resting"
                session.safety.cancel_user_takeover()
            if session.pending_guard_recovery != "human":
                session.pending_guard_recovery = "non_human"
            wake_min, wake_max, wake_at = (
                self._duty_driver.compute_resting_wake_window(
                    hosting_time, now_ms, session=session
                )
            )
            session.pending_window_open_jitter_until_ms = wake_at
            session.set_wake_window(
                cooldown_tier="resting",
                next_wake_min_at=wake_min,
                next_wake_max_at=wake_max,
                next_wake_at=wake_at,
            )
            await self._sink.update_runtime_state(
                account_id,
                now_ms=now_ms,
                last_cooldown_tier="resting",
                next_wake_min_at=wake_min,
                next_wake_max_at=wake_max,
                next_wake_at=wake_at,
            )
            return True
        if session.run_status == "cooling":
            return False
        if session.run_status == "resting":
            session.run_status = "running"
            session.pending_window_open_jitter_until_ms = None
            session.set_wake_window(
                cooldown_tier="",
                next_wake_min_at=None,
                next_wake_max_at=None,
                next_wake_at=None,
            )
            if session.safety is not None:
                session.safety.run_status = "running"
        return True

    async def on_redeem_codes_updated(self) -> None:
        self._redeem_refresh_count += 1
        now_ms = self._now_ms()
        for session in list(self._sessions.values()):
            await self._push_session_snapshot(session, now_ms=now_ms)

    async def set_task_paused(
        self, account_id: int, target_id: str, paused: bool
    ) -> dict[str, Any]:
        """单任务/折叠分组持久化暂停与恢复：不修改期望配置、不递增配置修订号、停机/休眠/休息期可预设且绝不打破休眠。"""
        now_ms = self._now_ms()
        current_paused = await self._sink.get_paused_tasks(account_id)
        canonical_key, affected_ids, next_paused = apply_paused_target_mutation(
            current_paused,
            self._module_registry,
            target_id,
            bool(paused),
        )
        persisted_paused = await self._sink.set_paused_tasks(
            account_id,
            next_paused,
            now_ms=now_ms,
        )

        session = self._sessions.get(account_id)
        if session is not None:
            if session.modular_ctx is not None:
                session.modular_ctx.runtime_state["pausedTasks"] = list(
                    persisted_paused
                )
            if paused and session.demand_table is not None:
                session.demand_table.clear_source(canonical_key)
                session.demand_table.clear_sources(affected_ids)
            if session.scheduler is not None:
                session.scheduler.set_task_paused(
                    canonical_key,
                    bool(paused),
                    now_ms=now_ms,
                )
            scheduler_snap = self._snapshot_streamer.build_session_scheduler_snapshot(
                session, now_ms=now_ms
            )
        else:
            scheduler_snap = (
                self._snapshot_streamer.build_idle_static_scheduler_snapshot(
                    account_id,
                    now_ms=now_ms,
                    project_config_fn=self._project_for_config,
                )
            )

        new_rev = await self._sink.update_snapshot_scheduler(
            account_id,
            scheduler_snap,
            updated_at=now_ms,
        )

        return {
            "accountId": int(account_id),
            "targetId": canonical_key,
            "paused": bool(paused),
            "affectedTaskIds": list(affected_ids),
            "pausedTasks": list(persisted_paused),
            "scheduler": scheduler_snap,
            "revision": int(new_rev or 0),
        }

    def _notify_task_degradation_cleared(
        self, session: RealAccountSession, task_ids: Iterable[str]
    ) -> None:
        if session.modular_ctx is None:
            return
        self._module_registry.notify_task_degradation_cleared(
            session.modular_ctx, task_ids
        )

    async def clear_task_degradation(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        """解除当前会话内指定子任务（含单贸易泊位、整组或 bootstrap）的局部降级并立即刷新快照。"""
        now_ms = self._now_ms()
        clean_target, matched_descs = resolve_clear_degradation_target(
            self._module_registry, task_id
        )
        session = self._sessions.get(account_id)
        if session is None:
            snap = self._sink.store.get_runtime_snapshot(account_id)
            return {
                "accountId": int(account_id),
                "targetId": clean_target,
                "cleared": False,
                "clearedTaskIds": [],
                "message": "当前角色未处于活跃会话，无会话内降级状态可解除",
                "scheduler": snap["scheduler"] if snap is not None else None,
                "revision": int(snap["revision"]) if snap is not None else 0,
            }

        cleared_list: list[str] = []
        if session.scheduler is not None:
            cleared_list.extend(
                session.scheduler.clear_task_degradation(
                    clean_target,
                    ctx=session.modular_ctx,
                    now_ms=now_ms,
                )
            )
        for tdesc in matched_descs:
            mod = self._module_registry.module_for_task(tdesc.task_id)
            target_card = mod.descriptor.target_card if mod is not None else ""
            removed = False
            if session.safety is not None:
                if (
                    session.safety.degradation.clear_task_degraded(tdesc.task_id)
                    is not None
                ):
                    removed = True
                if target_card and session.safety.degradation.clear_buildings_for_card(
                    target_card
                ):
                    removed = True
            if session.modular_ctx is not None:
                if (
                    session.modular_ctx.degradation.clear_task_degraded(tdesc.task_id)
                    is not None
                ):
                    removed = True
                if (
                    target_card
                    and session.modular_ctx.degradation.clear_buildings_for_card(
                        target_card
                    )
                ):
                    removed = True
            if removed and tdesc.task_id not in cleared_list:
                cleared_list.append(tdesc.task_id)

        if not cleared_list:
            snap = self._sink.store.get_runtime_snapshot(account_id)
            return {
                "accountId": int(account_id),
                "targetId": clean_target,
                "cleared": False,
                "clearedTaskIds": [],
                "message": "指定任务当前未处于降级状态",
                "scheduler": self._snapshot_streamer.build_session_scheduler_snapshot(
                    session, now_ms=now_ms
                ),
                "revision": int(snap["revision"]) if snap is not None else 0,
            }

        self._notify_task_degradation_cleared(session, cleared_list)
        await self._push_session_snapshot(session, now_ms=now_ms)
        snap_after = self._sink.store.get_runtime_snapshot(account_id)
        return {
            "accountId": int(account_id),
            "targetId": clean_target,
            "cleared": True,
            "clearedTaskIds": cleared_list,
            "message": f"已解除 {len(cleared_list)} 项任务的当前会话降级状态",
            "scheduler": snap_after["scheduler"] if snap_after is not None else None,
            "revision": int(snap_after["revision"]) if snap_after is not None else 0,
        }

    async def trigger_task_now(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]:
        """活跃调度队列单任务一键直接启动（仅执行该单任务及必要前置建账，倒计时按本次执行结果重算）。"""
        now_ms = self._now_ms()
        tdesc = resolve_trigger_task_target(self._module_registry, task_id)
        session = self._sessions.get(account_id)
        if session is None or session.stopped:
            raise TaskControlConflictError(
                "当前角色未处于活跃托管会话，请先启动托管后再直接启动单任务"
            )
        if session.paused or (session.safety is not None and session.safety.is_paused):
            raise TaskControlConflictError(
                "当前角色处于手动暂停状态，请先继续运行后再直接启动单任务"
            )
        if session.run_status in ("starting", "stopping", "error", "stopped"):
            raise TaskControlConflictError(
                "当前角色状态暂不支持单任务直接启动，请等待托管就绪后再试"
            )
        if session.scheduler is None:
            raise TaskControlConflictError("调度器正在初始化，请稍后再试")

        tdesc, cleared_degraded, already_queued = (
            session.scheduler.request_manual_trigger(
                tdesc.task_id,
                ctx=session.modular_ctx,
                now_ms=now_ms,
            )
        )
        if cleared_degraded:
            if session.safety is not None:
                session.safety.degradation.clear_task_degraded(tdesc.task_id)
            if session.modular_ctx is not None:
                session.modular_ctx.degradation.clear_task_degraded(tdesc.task_id)
            self._notify_task_degradation_cleared(session, (tdesc.task_id,))

        was_quiescent = session.run_status in ("cooling", "resting")
        was_yielding = session.run_status == "yielding"
        in_startup_buffer = (
            session.startup_ready_at_ms is not None
            and now_ms < session.startup_ready_at_ms
        )
        is_in_active_wave = (
            session.run_status == "running"
            and not session.pending_manual_single_wave
            and not in_startup_buffer
        )

        buffer_delay_s = self._apply_manual_trigger_buffer_if_needed(
            session,
            now_ms=now_ms,
            was_quiescent=was_quiescent,
            was_yielding=was_yielding,
            in_startup_buffer=in_startup_buffer,
        )

        if (cleared_degraded and not is_in_active_wave) or buffer_delay_s > 0:
            await self._push_session_snapshot(session, now_ms=now_ms)
            snap_after = self._sink.store.get_runtime_snapshot(account_id)
            scheduler_snap = (
                snap_after["scheduler"]
                if snap_after is not None
                else self._snapshot_streamer.build_session_scheduler_snapshot(
                    session, now_ms=now_ms
                )
            )
            new_rev = int(snap_after["revision"]) if snap_after is not None else 0
        else:
            scheduler_snap = self._snapshot_streamer.build_session_scheduler_snapshot(
                session, now_ms=now_ms
            )
            new_rev = int(
                (
                    await self._sink.update_snapshot_scheduler(
                        account_id,
                        scheduler_snap,
                        updated_at=now_ms,
                    )
                )
                or 0
            )

        self._platform_bridge.signal_event_threadsafe(session.wake_event)
        msg = self._format_manual_trigger_message(
            display_name=tdesc.display_name,
            already_queued=already_queued,
            is_in_active_wave=is_in_active_wave,
            buffer_delay_s=buffer_delay_s,
            cleared_degraded=cleared_degraded,
        )
        return {
            "accountId": int(account_id),
            "taskId": tdesc.task_id,
            "displayName": tdesc.display_name,
            "triggered": True,
            "clearedDegraded": bool(cleared_degraded),
            "queued": bool(is_in_active_wave or already_queued),
            "message": msg,
            "runStatus": session.run_status,
            "startupReadyAtMs": session.startup_ready_at_ms,
            "serverNowMs": now_ms,
            "scheduler": scheduler_snap,
            "revision": new_rev,
        }

    def _apply_manual_trigger_buffer_if_needed(
        self,
        session: RealAccountSession,
        *,
        now_ms: int,
        was_quiescent: bool,
        was_yielding: bool,
        in_startup_buffer: bool,
    ) -> float:
        if not (
            was_quiescent
            or was_yielding
            or session.pending_manual_single_wave
            or in_startup_buffer
        ):
            return 0.0
        buffer_delay_s = self._platform_bridge.buffer_delay(
            self._get_scheduler_config().manual_trigger_delay_s,
            DEFAULT_MANUAL_TRIGGER_DELAY_S,
        )
        if session.safety is not None:
            session.safety.request_user_takeover()
        if buffer_delay_s > 0:
            if was_quiescent:
                session.pending_manual_single_wave = True
                session.run_status = "running"
                if session.safety is not None:
                    session.safety.run_status = "running"
            set_session_startup_buffer(session, now_ms=now_ms, delay_s=buffer_delay_s)
            self._platform_bridge.sync_overlay_state(
                status=(
                    "running"
                    if (was_quiescent or session.pending_manual_single_wave)
                    else session.run_status
                ),
                account_name=session.account_name,
                show=True,
                label_override=f"启动缓冲 {session.last_startup_countdown_s}s 后托管",
            )
        return buffer_delay_s

    @staticmethod
    def _format_manual_trigger_message(
        *,
        display_name: str,
        already_queued: bool,
        is_in_active_wave: bool,
        buffer_delay_s: float,
        cleared_degraded: bool,
    ) -> str:
        if already_queued:
            return f"「{display_name}」已在直启队列中，等待立即执行"
        if is_in_active_wave:
            return f"已将「{display_name}」加入优先直启，当前步骤完成后立即执行"
        if buffer_delay_s > 0:
            delay_sec = math.ceil(buffer_delay_s)
            if cleared_degraded:
                return f"已解除降级并触发「{display_name}」，{delay_sec}s 后将拉起游戏前台执行，请松开键鼠"
            return f"已触发「{display_name}」，{delay_sec}s 后将拉起游戏前台执行，请松开键鼠"
        if cleared_degraded:
            return f"已解除降级并触发「{display_name}」立即执行"
        return f"已触发「{display_name}」立即执行"


__all__ = ["EngineCommandController"]
