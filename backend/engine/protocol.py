"""ExecutionEngine 控制协议与 EngineSink 状态推送写入端口。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Protocol

from backend.store.session import (
    CIRCUIT_BREAKER_RESERVED_META_KEYS as CIRCUIT_BREAKER_RESERVED_META_KEYS,
    _UNSET,
    filter_circuit_breaker_extra_meta as filter_circuit_breaker_extra_meta,
    merge_circuit_breaker_meta as merge_circuit_breaker_meta,
)

if TYPE_CHECKING:
    from backend.store.database import StateStore

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]


class ExecutionEngine(Protocol):
    def get_capabilities(self) -> Mapping[str, CapabilityStatus]: ...

    def get_implemented_config_paths(self) -> frozenset[str]: ...

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None: ...

    async def stop(self, account_id: int) -> None: ...

    async def pause(self, account_id: int) -> None: ...

    async def resume(self, account_id: int) -> None: ...

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None: ...

    async def on_redeem_codes_updated(self) -> None: ...

    async def set_task_paused(
        self, account_id: int, target_id: str, paused: bool
    ) -> dict[str, Any]: ...

    async def clear_task_degradation(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]: ...

    async def trigger_task_now(
        self, account_id: int, task_id: str
    ) -> dict[str, Any]: ...


class EngineSink:
    """执行引擎向本地 SQLite 状态仓单向异步推送快照、事件与兑换结果的唯一写入端口。"""

    def __init__(self, store: StateStore) -> None:
        self._store = store

    @property
    def store(self) -> StateStore:
        return self._store

    async def activate_epoch(self, account_id: int, epoch: str) -> bool:
        return self._store.activate_account_epoch(account_id, epoch)

    async def publish_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        self._store.upsert_engine_capabilities(
            engine_type, capabilities, updated_at=updated_at
        )

    async def push_scheduling_projection(
        self,
        account_id: int,
        *,
        engine_type: str,
        epoch: str,
        config_revision: int,
        projection_version: int,
        projection: Mapping[str, Any],
        updated_at: int | None = None,
    ) -> bool:
        return self._store.upsert_scheduling_projection(
            account_id,
            engine_type=engine_type,
            epoch=epoch,
            config_revision=config_revision,
            projection_version=projection_version,
            projection=projection,
            updated_at=updated_at,
        )

    async def clear_scheduling_projection(self, account_id: int) -> None:
        self._store.clear_scheduling_projection(account_id)

    async def freeze_snapshot(
        self,
        account_id: int,
        *,
        scheduler: Mapping[str, Any] | None = _UNSET,
    ) -> int | None:
        return self._store.freeze_runtime_snapshot(account_id, scheduler=scheduler)

    async def update_snapshot_scheduler(
        self,
        account_id: int,
        scheduler: Mapping[str, Any] | None,
        *,
        updated_at: int | None = None,
        run_status: str | None = None,
    ) -> int | None:
        return self._store.update_runtime_snapshot_scheduler(
            account_id,
            scheduler,
            updated_at=updated_at,
            run_status=run_status,
        )

    async def trip_circuit_breaker(
        self,
        account_id: int,
        epoch: str,
        reason: str,
        snapshot_path: str | None = None,
        fault_code: str = "",
        stage: str = "",
        *,
        module: str = "登录与连接",
        title: str = "触发安全熔断，已保护性停机",
        ts: int | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        return self._store.trip_circuit_breaker(
            account_id,
            epoch,
            reason,
            snapshot_path=snapshot_path,
            fault_code=fault_code,
            stage=stage,
            module=module,
            title=title,
            ts=ts,
            meta=meta,
        )

    async def push_snapshot(
        self,
        account_id: int,
        *,
        epoch: str,
        online: bool,
        limited: bool = False,
        stale: bool = False,
        run_status: str = "running",
        role_card: dict[str, Any] | None = None,
        role_entities: dict[str, Any] | None = None,
        modules: dict[str, Any] | None = None,
        chat_state: dict[str, Any] | None = None,
        updated_at: int | None = None,
        revision_delta: int = 1,
        runtime_metadata: dict[str, Any] | None = None,
        scheduler: Mapping[str, Any] | None = _UNSET,
    ) -> int:
        return self._store.upsert_runtime_snapshot(
            account_id,
            epoch=epoch,
            online=online,
            limited=limited,
            stale=stale,
            run_status=run_status,
            role_card=role_card or {},
            role_entities=role_entities,
            modules=modules or {},
            chat_state=chat_state or {},
            updated_at=updated_at,
            revision_delta=revision_delta,
            runtime_metadata=runtime_metadata,
            scheduler=scheduler,
        )

    async def push_chat_delta(
        self,
        account_id: int,
        *,
        epoch: str,
        chat_state: dict[str, Any],
        updated_at: int | None = None,
    ) -> int:
        return self._store.update_chat_state(
            account_id, epoch=epoch, chat_state=chat_state, updated_at=updated_at
        )

    async def append_event(
        self,
        account_id: int,
        *,
        epoch: str,
        ts: int,
        module: str,
        status: str = "info",
        title: str,
        desc: str = "",
        event_id: str | None = None,
        wait_reason: str = "",
        error_reason: str = "",
        kv: list[dict[str, Any]] | None = None,
        gains: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        return self._store.insert_event(
            account_id,
            epoch=epoch,
            ts=ts,
            module=module,
            status=status,
            title=title,
            desc=desc,
            event_id=event_id,
            payload={
                "waitReason": wait_reason,
                "errorReason": error_reason,
                "kv": kv or [],
                "gains": gains or [],
                "meta": meta or {},
            },
        )

    async def append_events_batch(
        self,
        account_id: int,
        events: list[dict[str, Any]],
    ) -> list[int]:
        return self._store.insert_events_batch(account_id, events)

    async def next_daily_wave_no(self, account_id: int, *, started_at_ms: int) -> int:
        return self._store.next_daily_wave_no(account_id, started_at_ms=started_at_ms)

    async def upsert_wave_log(
        self,
        account_id: int,
        *,
        wave_id: str,
        epoch: str,
        wave_no: int,
        wake_kind: str,
        status: str,
        started_at: int,
        ended_at: int | None = None,
        updated_at: int | None = None,
        active_duration_ms: int = 0,
        total_duration_ms: int = 0,
        wait_duration_ms: int = 0,
        hud_gate_duration_ms: int = 0,
        rounds_started: int = 0,
        yield_count: int = 0,
        pause_count: int = 0,
        action_count: int = 0,
        noop_count: int = 0,
        issue_count: int = 0,
        modules: list[str] | tuple[str, ...] | None = None,
        payload: Mapping[str, Any] | None = None,
        allow_bind_epoch: bool = False,
    ) -> int:
        return self._store.upsert_wave_log(
            account_id,
            wave_id=wave_id,
            epoch=epoch,
            wave_no=wave_no,
            wake_kind=wake_kind,
            status=status,
            started_at=started_at,
            ended_at=ended_at,
            updated_at=updated_at,
            active_duration_ms=active_duration_ms,
            total_duration_ms=total_duration_ms,
            wait_duration_ms=wait_duration_ms,
            hud_gate_duration_ms=hud_gate_duration_ms,
            rounds_started=rounds_started,
            yield_count=yield_count,
            pause_count=pause_count,
            action_count=action_count,
            noop_count=noop_count,
            issue_count=issue_count,
            modules=modules,
            payload=payload,
            allow_bind_epoch=allow_bind_epoch,
        )

    async def register_redeem_code(self, code: str, *, note: str = "") -> dict[str, Any]:
        return self._store.upsert_redeem_code(code, note=note)

    async def list_pending_redeem_codes(
        self,
        account_id: int,
        *,
        include_failed: bool = False,
    ) -> list[dict[str, Any]]:
        return self._store.list_pending_active_redeem_codes_for_account(
            account_id, include_failed=include_failed
        )

    async def report_redeem_result(
        self,
        account_id: int,
        code_id: int,
        *,
        status: str,
        message: str = "",
        is_global_expired: bool = False,
        domain: str | None = None,
        epoch: str | None = None,
        updated_at: int | None = None,
    ) -> None:
        self._store.upsert_redeem_ledger(
            account_id,
            code_id,
            status=status,
            message=message,
            is_global_expired=is_global_expired,
            domain=domain,
            epoch=epoch,
            updated_at=updated_at,
        )

    # --- Real Engine Ledger & Runtime State ---

    async def get_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.get_real_engine_daily_ledger(
            account_id, day_key=day_key, now_ms=now_ms
        )

    async def update_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
        guild_orders_delta: int = 0,
        guild_orders_completed: int | None = None,
        cargo_loads_delta: int = 0,
        cargo_loads_completed: int | None = None,
        resident_orders_delta: int = 0,
        resident_orders_completed: int | None = None,
        trials_exhausted_patch: Mapping[str, bool] | None = None,
        evening_tasks_claimed: bool | None = None,
        fixed_reduction_calibrated: bool | None = None,
        fixed_reduction_secs: int | None = None,
        reduction_profile: Mapping[str, Any] | None = None,
        add_observed_instant_items: Iterable[str] | None = None,
        observed_instant_items: Iterable[str] | None = None,
        module_states_patch: Mapping[str, Mapping[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            guild_orders_delta=guild_orders_delta,
            guild_orders_completed=guild_orders_completed,
            cargo_loads_delta=cargo_loads_delta,
            cargo_loads_completed=cargo_loads_completed,
            resident_orders_delta=resident_orders_delta,
            resident_orders_completed=resident_orders_completed,
            trials_exhausted_patch=trials_exhausted_patch,
            evening_tasks_claimed=evening_tasks_claimed,
            fixed_reduction_calibrated=fixed_reduction_calibrated,
            fixed_reduction_secs=fixed_reduction_secs,
            reduction_profile=reduction_profile,
            add_observed_instant_items=add_observed_instant_items,
            observed_instant_items=observed_instant_items,
            module_states_patch=module_states_patch,
        )

    async def get_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.get_module_daily_state(
            account_id,
            module_id,
            day_key=day_key,
            now_ms=now_ms,
        )

    async def update_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, Any],
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        return self._store.update_module_daily_state(
            account_id,
            module_id,
            patch,
            day_key=day_key,
            now_ms=now_ms,
            replace=replace,
        )

    async def increment_guild_orders_completed(
        self,
        account_id: int,
        delta: int = 1,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            guild_orders_delta=delta,
        )

    async def mark_trial_exhausted(
        self,
        account_id: int,
        trial_key: str,
        *,
        exhausted: bool = True,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            trials_exhausted_patch={trial_key: exhausted},
        )

    async def mark_evening_tasks_claimed(
        self,
        account_id: int,
        *,
        claimed: bool = True,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            evening_tasks_claimed=claimed,
        )

    async def save_fixed_reduction_calibration(
        self,
        account_id: int,
        *,
        fixed_reduction_secs: int,
        reduction_profile: Mapping[str, Any] | None = None,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            fixed_reduction_calibrated=True,
            fixed_reduction_secs=fixed_reduction_secs,
            reduction_profile=reduction_profile or {},
        )

    async def append_observed_instant_items(
        self,
        account_id: int,
        items: Iterable[str],
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_daily_ledger(
            account_id,
            day_key=day_key,
            now_ms=now_ms,
            add_observed_instant_items=items,
        )

    async def get_runtime_state(self, account_id: int) -> dict[str, Any]:
        return self._store.get_real_engine_runtime_state(account_id)

    async def update_runtime_state(
        self,
        account_id: int,
        *,
        now_ms: int | None = None,
        idle_chest_last_claimed_at: int | None = _UNSET,
        idle_chest_next_due_at: int | None = _UNSET,
        training_bubble_last_claimed_at: int | None = _UNSET,
        training_bubble_next_due_at: int | None = _UNSET,
        floater_last_scanned_at: int | None = _UNSET,
        floater_next_due_at: int | None = _UNSET,
        last_cooldown_tier: str | None = None,
        next_wake_min_at: int | None = _UNSET,
        next_wake_max_at: int | None = _UNSET,
        next_wake_at: int | None = _UNSET,
        farm_plots_replace: Mapping[int | str, Mapping[str, Any]] | None = None,
        farm_plots_upsert: Mapping[int | str, Mapping[str, Any]] | None = None,
        farm_plots_remove: Iterable[int | str] | None = None,
        cooldowns_patch: Mapping[str, int | None] | None = None,
        paused_tasks: Iterable[str] | None = None,
        verified_auto_gather_scenes: Iterable[str] | None = None,
        add_verified_auto_gather_scenes: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_runtime_state(
            account_id,
            now_ms=now_ms,
            idle_chest_last_claimed_at=idle_chest_last_claimed_at,
            idle_chest_next_due_at=idle_chest_next_due_at,
            training_bubble_last_claimed_at=training_bubble_last_claimed_at,
            training_bubble_next_due_at=training_bubble_next_due_at,
            floater_last_scanned_at=floater_last_scanned_at,
            floater_next_due_at=floater_next_due_at,
            last_cooldown_tier=last_cooldown_tier,
            next_wake_min_at=next_wake_min_at,
            next_wake_max_at=next_wake_max_at,
            next_wake_at=next_wake_at,
            farm_plots_replace=farm_plots_replace,
            farm_plots_upsert=farm_plots_upsert,
            farm_plots_remove=farm_plots_remove,
            cooldowns_patch=cooldowns_patch,
            paused_tasks=paused_tasks,
            verified_auto_gather_scenes=verified_auto_gather_scenes,
            add_verified_auto_gather_scenes=add_verified_auto_gather_scenes,
        )

    async def get_paused_tasks(self, account_id: int) -> list[str]:
        return self._store.get_paused_tasks(account_id)

    async def set_paused_tasks(
        self,
        account_id: int,
        paused_tasks: Iterable[str],
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        return self._store.set_paused_tasks(
            account_id,
            paused_tasks,
            now_ms=now_ms,
        )

    async def upsert_farm_plots(
        self,
        account_id: int,
        plots: Mapping[int | str, Mapping[str, Any]],
        *,
        remove_plots: Iterable[int | str] | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self._store.update_real_engine_runtime_state(
            account_id,
            now_ms=now_ms,
            farm_plots_upsert=plots,
            farm_plots_remove=remove_plots,
        )

    async def get_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
    ) -> dict[str, int]:
        return self._store.get_module_cooldowns(account_id, module_id)

    async def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        return self._store.update_module_cooldowns(
            account_id,
            module_id,
            patch,
            now_ms=now_ms,
            replace=replace,
        )
