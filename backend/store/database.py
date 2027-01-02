"""SQLite WAL 状态仓薄门面：统一装配领域子仓储并按 ADR-0040 冻结顶层兼容契约。

ADR-0040 门面冻结约定：
- 保留既有顶层兼容方法确保历史后端调用与测试 100% 向后兼容；
- 不再向 `StateStore` 追加新的透传方法；新增仓储能力一律直接调用显式子仓储
  （如 `store.accounts` / `store.configs` / `store.runtime_events` / `store.wave_logs` /
  `store.redeem_codes` / `store.real_engine` 及其表域子仓储）。
"""

from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from backend.store.session import (
    ACTIVE_RUN_STATUSES as ACTIVE_RUN_STATUSES,
    CIRCUIT_BREAKER_RESERVED_META_KEYS as CIRCUIT_BREAKER_RESERVED_META_KEYS,
    SCHEMA_DDL as SCHEMA_DDL,
    SHANGHAI_TZ as SHANGHAI_TZ,
    VALID_REDEEM_LEDGER_STATUSES as VALID_REDEEM_LEDGER_STATUSES,
    _CONFLICT_STATUS_LABELS as _CONFLICT_STATUS_LABELS,
    _UNSET as _UNSET,
    DatabaseSession,
    EngineWindowConflictError as EngineWindowConflictError,
    default_now_ms as _default_now_ms_fn,
    filter_circuit_breaker_extra_meta as filter_circuit_breaker_extra_meta,
    merge_circuit_breaker_meta as merge_circuit_breaker_meta,
)
from backend.store.accounts import AccountRepository
from backend.store.configs import ConfigRepository
from backend.store.real_engine import RealEngineRepository
from backend.store.redeem_codes import RedeemCodeRepository
from backend.store.runtime_events import RuntimeSnapshotEventRepository
from backend.store.wave_logs import WaveLogRepository


class StateStore:
    """开启 WAL 与外键级联约束的本地 SQLite 单库状态仓对外薄门面。"""

    def __init__(self, db_path: Path, *, clock: Callable[[], int] | None = None) -> None:
        self.db_path = Path(db_path)
        self._session = DatabaseSession(
            self.db_path,
            clock=clock,
            open_connection_fn=lambda: self._open_connection(),
        )
        self._clock: Callable[[], int] = self._session.clock
        self.accounts = AccountRepository(self._session)
        self.configs = ConfigRepository(self._session)
        self.runtime_events = RuntimeSnapshotEventRepository(self._session)
        self.wave_logs = WaveLogRepository(self._session)
        self.redeem_codes = RedeemCodeRepository(self._session)
        self.real_engine = RealEngineRepository(self._session)
        self._init_schema()

    @property
    def session(self) -> DatabaseSession:
        return self._session

    def _open_connection(self) -> sqlite3.Connection:
        return self._session.open_raw_connection()

    def connection(self) -> AbstractContextManager[sqlite3.Connection]:
        return self._session.connection()

    def transaction(self) -> AbstractContextManager[sqlite3.Connection]:
        return self._session.transaction()

    def _init_schema(self) -> None:
        self._session.init_schema()

    def get_database_health(self) -> dict[str, Any]:
        return self._session.get_database_health()

    @staticmethod
    def _default_now_ms() -> int:
        return _default_now_ms_fn()

    def _now_ms(self) -> int:
        return self._session.now_ms()

    # --- 域 1：角色档案、启停互斥与代际 ---

    def list_accounts(self) -> list[dict[str, Any]]:
        return self.accounts.list_accounts()

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.get_account(account_id)

    def create_account(
        self,
        *,
        nickname: str,
        channel: str,
        server_name: str,
        server_no: str,
        account_code: str,
        sort_order: int | None,
        engine_binding: dict[str, Any],
        default_desired_config: dict[str, Any],
        default_card_prefs: dict[str, Any],
    ) -> dict[str, Any]:
        return self.accounts.create_account(
            nickname=nickname,
            channel=channel,
            server_name=server_name,
            server_no=server_no,
            account_code=account_code,
            sort_order=sort_order,
            engine_binding=engine_binding,
            default_desired_config=default_desired_config,
            default_card_prefs=default_card_prefs,
        )

    def update_account(
        self,
        account_id: int,
        *,
        nickname: str | None = None,
        channel: str | None = None,
        server_name: str | None = None,
        server_no: str | None = None,
        account_code: str | None = None,
        sort_order: int | None = None,
        engine_binding: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        return self.accounts.update_account(
            account_id,
            nickname=nickname,
            channel=channel,
            server_name=server_name,
            server_no=server_no,
            account_code=account_code,
            sort_order=sort_order,
            engine_binding=engine_binding,
        )

    def reorder_accounts(self, ordered_ids: list[int]) -> list[dict[str, Any]]:
        return self.accounts.reorder_accounts(ordered_ids)

    def get_player_records(self, account_ids: list[int]) -> list[dict[str, Any]]:
        return self.accounts.get_player_records(account_ids)

    def activate_account_epoch(self, account_id: int, epoch: str) -> bool:
        return self.accounts.activate_account_epoch(account_id, epoch)

    def begin_account_start(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.begin_account_start(account_id)

    def complete_account_start_sync(self, account_id: int) -> None:
        self.accounts.complete_account_start_sync(account_id)

    def begin_account_stop(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.begin_account_stop(account_id)

    def complete_account_stop_sync(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.complete_account_stop_sync(account_id)

    def mark_account_transition_error(self, account_id: int, error_message: str) -> None:
        self.accounts.mark_account_transition_error(account_id, error_message)

    def set_account_started(self, account_id: int, is_started: bool) -> dict[str, Any] | None:
        return self.accounts.set_account_started(account_id, is_started)

    def delete_account(self, account_id: int) -> bool:
        return self.accounts.delete_account(account_id)

    def get_account_card_prefs(self, account_id: int) -> dict[str, Any] | None:
        return self.accounts.get_account_card_prefs(account_id)

    def save_account_card_prefs(
        self, account_id: int, raw_prefs: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        return self.accounts.save_account_card_prefs(account_id, raw_prefs)

    # --- 域 2：期望配置与 20 版修订环 ---

    def save_account_desired_config(
        self,
        account_id: int,
        desired_config: dict[str, Any],
        *,
        source: str = "manual_save",
        note: str = "",
    ) -> dict[str, Any] | None:
        return self.configs.save_account_desired_config(
            account_id, desired_config, source=source, note=note
        )

    def get_account_config(self, account_id: int) -> dict[str, Any] | None:
        return self.configs.get_account_config(account_id)

    def list_config_revisions(self, account_id: int) -> dict[str, Any] | None:
        return self.configs.list_config_revisions(account_id)

    def save_account_config(
        self,
        account_id: int,
        *,
        desired_config: dict[str, Any],
        source: str = "manual_save",
        note: str = "",
    ) -> dict[str, Any] | None:
        return self.configs.save_account_config(
            account_id, desired_config=desired_config, source=source, note=note
        )

    def get_config_revision_detail(
        self, account_id: int, revision: int
    ) -> dict[str, Any] | None:
        return self.configs.get_config_revision_detail(account_id, revision)

    # --- 域 3：运行快照、安全熔断与事件历史 ---

    def upsert_runtime_snapshot(
        self,
        account_id: int,
        *,
        epoch: str,
        online: bool,
        limited: bool,
        stale: bool,
        run_status: str,
        role_card: dict[str, Any],
        role_entities: dict[str, Any] | None,
        modules: dict[str, Any],
        chat_state: dict[str, Any],
        updated_at: int | None = None,
        revision_delta: int = 1,
        runtime_metadata: dict[str, Any] | None = None,
        scheduler: Mapping[str, Any] | None = _UNSET,
    ) -> int:
        return self.runtime_events.upsert_runtime_snapshot(
            account_id,
            epoch=epoch,
            online=online,
            limited=limited,
            stale=stale,
            run_status=run_status,
            role_card=role_card,
            role_entities=role_entities,
            modules=modules,
            chat_state=chat_state,
            updated_at=updated_at,
            revision_delta=revision_delta,
            runtime_metadata=runtime_metadata,
            scheduler=scheduler,
        )

    def update_runtime_snapshot_scheduler(
        self,
        account_id: int,
        scheduler: Mapping[str, Any] | None,
        *,
        updated_at: int | None = None,
        run_status: str | None = None,
    ) -> int | None:
        return self.runtime_events.update_runtime_snapshot_scheduler(
            account_id,
            scheduler,
            updated_at=updated_at,
            run_status=run_status,
        )

    def get_runtime_snapshot(self, account_id: int) -> dict[str, Any] | None:
        return self.runtime_events.get_runtime_snapshot(account_id)

    def reset_runtime_snapshot_for_rebind(
        self, account_id: int, *, new_epoch: str
    ) -> int | None:
        return self.runtime_events.reset_runtime_snapshot_for_rebind(
            account_id, new_epoch=new_epoch
        )

    def freeze_runtime_snapshot(
        self,
        account_id: int,
        *,
        scheduler: Mapping[str, Any] | None = _UNSET,
    ) -> int | None:
        return self.runtime_events.freeze_runtime_snapshot(account_id, scheduler=scheduler)

    def trip_circuit_breaker(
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
        return self.runtime_events.trip_circuit_breaker(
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

    def query_evt_history(
        self,
        account_id: int,
        *,
        direction: str = "older",
        limit: int = 200,
        cursor: str | None = None,
        module: str | None = None,
    ) -> dict[str, Any] | None:
        return self.runtime_events.query_evt_history(
            account_id,
            direction=direction,
            limit=limit,
            cursor=cursor,
            module=module,
        )

    def update_chat_state(
        self,
        account_id: int,
        *,
        epoch: str,
        chat_state: dict[str, Any],
        updated_at: int | None = None,
    ) -> int:
        return self.runtime_events.update_chat_state(
            account_id,
            epoch=epoch,
            chat_state=chat_state,
            updated_at=updated_at,
        )

    def insert_event(
        self,
        account_id: int,
        *,
        epoch: str,
        ts: int,
        module: str,
        status: str,
        title: str,
        desc: str,
        event_id: str | None,
        payload: dict[str, Any],
    ) -> int:
        return self.runtime_events.insert_event(
            account_id,
            epoch=epoch,
            ts=ts,
            module=module,
            status=status,
            title=title,
            desc=desc,
            event_id=event_id,
            payload=payload,
        )

    def insert_events_batch(
        self,
        account_id: int,
        events: list[dict[str, Any]],
    ) -> list[int]:
        return self.runtime_events.insert_events_batch(account_id, events)

    def next_daily_wave_no(self, account_id: int, *, started_at_ms: int) -> int:
        return self.wave_logs.next_daily_wave_no(account_id, started_at_ms=started_at_ms)

    def upsert_wave_log(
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
        return self.wave_logs.upsert_wave_log(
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

    def query_wave_logs(
        self,
        account_id: int,
        *,
        direction: str = "older",
        limit: int = 50,
        cursor: str | None = None,
        module: str | None = None,
        issues_only: bool = False,
    ) -> dict[str, Any] | None:
        return self.wave_logs.query_wave_logs(
            account_id,
            direction=direction,
            limit=limit,
            cursor=cursor,
            module=module,
            issues_only=issues_only,
        )

    # --- 域 4：游戏兑换码池与双域隔离台账 ---

    def list_redeem_codes_with_ledgers(self) -> dict[str, Any]:
        return self.redeem_codes.list_redeem_codes_with_ledgers()

    def get_redeem_code_detail(self, code_id: int) -> dict[str, Any] | None:
        return self.redeem_codes.get_redeem_code_detail(code_id)

    def batch_register_redeem_codes(
        self,
        raw_codes: list[str],
        *,
        note: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        return self.redeem_codes.batch_register_redeem_codes(
            raw_codes, note=note, enabled=enabled
        )

    def update_redeem_code(
        self,
        code_id: int,
        *,
        note: str | None = None,
        enabled: bool | None = None,
        reactivate: bool = False,
    ) -> dict[str, Any] | None:
        return self.redeem_codes.update_redeem_code(
            code_id, note=note, enabled=enabled, reactivate=reactivate
        )

    def retry_account_redeem_code(self, code_id: int, account_id: int) -> dict[str, Any]:
        return self.redeem_codes.retry_account_redeem_code(code_id, account_id)

    def delete_redeem_code(self, code_id: int) -> bool:
        return self.redeem_codes.delete_redeem_code(code_id)

    def list_pending_active_redeem_codes_for_account(
        self, account_id: int, *, include_failed: bool = False
    ) -> list[dict[str, Any]]:
        return self.redeem_codes.list_pending_active_redeem_codes_for_account(
            account_id, include_failed=include_failed
        )

    def upsert_redeem_code(self, code: str, *, note: str = "") -> dict[str, Any]:
        return self.redeem_codes.upsert_redeem_code(code, note=note)

    def upsert_redeem_ledger(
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
        self.redeem_codes.upsert_redeem_ledger(
            account_id,
            code_id,
            status=status,
            message=message,
            is_global_expired=is_global_expired,
            domain=domain,
            epoch=epoch,
            updated_at=updated_at,
        )

    # --- 域 5：真实引擎能力、排产投影、每日台账与跨轮运行态 ---

    def upsert_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        self.real_engine.upsert_engine_capabilities(
            engine_type, capabilities, updated_at=updated_at
        )

    def get_engine_capabilities(self, engine_type: str) -> dict[str, str]:
        return self.real_engine.get_engine_capabilities(engine_type)

    def upsert_scheduling_projection(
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
        return self.real_engine.upsert_scheduling_projection(
            account_id,
            engine_type=engine_type,
            epoch=epoch,
            config_revision=config_revision,
            projection_version=projection_version,
            projection=projection,
            updated_at=updated_at,
        )

    def clear_scheduling_projection(self, account_id: int) -> None:
        self.real_engine.clear_scheduling_projection(account_id)

    def get_scheduling_projection(self, account_id: int) -> dict[str, Any] | None:
        return self.real_engine.get_scheduling_projection(account_id)

    def get_real_engine_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self.real_engine.get_real_engine_daily_ledger(
            account_id, day_key=day_key, now_ms=now_ms
        )

    def update_real_engine_daily_ledger(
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
        return self.real_engine.update_real_engine_daily_ledger(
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

    def get_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self.real_engine.get_module_daily_state(
            account_id, module_id, day_key=day_key, now_ms=now_ms
        )

    def update_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, Any],
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        return self.real_engine.update_module_daily_state(
            account_id,
            module_id,
            patch,
            day_key=day_key,
            now_ms=now_ms,
            replace=replace,
        )

    def get_real_engine_runtime_state(self, account_id: int) -> dict[str, Any]:
        return self.real_engine.get_real_engine_runtime_state(account_id)

    def update_real_engine_runtime_state(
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
        return self.real_engine.update_real_engine_runtime_state(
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

    def get_paused_tasks(self, account_id: int) -> list[str]:
        return self.real_engine.get_paused_tasks(account_id)

    def set_paused_tasks(
        self,
        account_id: int,
        paused_tasks: Iterable[str],
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        return self.real_engine.set_paused_tasks(
            account_id,
            paused_tasks,
            now_ms=now_ms,
        )

    def get_module_cooldowns(self, account_id: int, module_id: str) -> dict[str, int]:
        return self.real_engine.get_module_cooldowns(account_id, module_id)

    def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        return self.real_engine.update_module_cooldowns(
            account_id,
            module_id,
            patch,
            now_ms=now_ms,
            replace=replace,
        )

    def get_homeland_cobweb_cache(
        self,
        account_id: int,
    ) -> dict[tuple[int, int], tuple[str, int]]:
        return self.real_engine.get_homeland_cobweb_cache(account_id)

    def upsert_homeland_cobweb_cell(
        self,
        account_id: int,
        row: int,
        col: int,
        name: str,
        level: int,
        *,
        now_ms: int | None = None,
    ) -> None:
        self.real_engine.upsert_homeland_cobweb_cell(
            account_id,
            row,
            col,
            name,
            level,
            now_ms=now_ms,
        )

    def upsert_homeland_cobweb_cells(
        self,
        account_id: int,
        entries: Mapping[tuple[int, int], tuple[str, int]],
        *,
        now_ms: int | None = None,
    ) -> int:
        return self.real_engine.upsert_homeland_cobweb_cells(
            account_id,
            entries,
            now_ms=now_ms,
        )

    def delete_homeland_cobweb_cell(self, account_id: int, row: int, col: int) -> bool:
        return self.real_engine.delete_homeland_cobweb_cell(account_id, row, col)

    def clear_homeland_cobweb_cache(self, account_id: int) -> int:
        return self.real_engine.clear_homeland_cobweb_cache(account_id)
