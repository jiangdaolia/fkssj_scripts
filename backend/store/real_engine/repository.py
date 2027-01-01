"""真实引擎组合仓储：装配四大表域子仓储并保持对外接口 100% 兼容。"""

from __future__ import annotations

import sqlite3
from typing import Any, Iterable, Mapping

from backend.store.real_engine._common import normalize_module_id
from backend.store.real_engine.daily_ledger import DailyLedgerRepository
from backend.store.real_engine.homeland_cobweb import HomelandCobwebRepository
from backend.store.real_engine.projections import EngineProjectionRepository
from backend.store.real_engine.runtime_state import RuntimeStateRepository
from backend.store.session import _UNSET, DatabaseSession


class RealEngineRepository:
    """域 5：组合装配投影、每日台账、跨轮运行态与网状格缓存四个表域子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session
        self.projections = EngineProjectionRepository(session)
        self.daily_ledger = DailyLedgerRepository(session)
        self.runtime_state = RuntimeStateRepository(session)
        self.homeland_cobweb = HomelandCobwebRepository(session)

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _normalize_module_id(module_id: str) -> str:
        return normalize_module_id(module_id)

    @staticmethod
    def _serialize_daily_ledger_row(
        account_id: int,
        day_key: str,
        row: sqlite3.Row | None,
    ) -> dict[str, Any]:
        return DailyLedgerRepository.serialize_row(account_id, day_key, row)

    @classmethod
    def _serialize_runtime_state_row(
        cls,
        account_id: int,
        row: sqlite3.Row | None,
    ) -> dict[str, Any]:
        return RuntimeStateRepository.serialize_row(account_id, row)

    # --- 表域 1：能力投影与排产投影 ---

    def upsert_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        self.projections.upsert_engine_capabilities(
            engine_type, capabilities, updated_at=updated_at
        )

    def get_engine_capabilities(self, engine_type: str) -> dict[str, str]:
        return self.projections.get_engine_capabilities(engine_type)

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
        return self.projections.upsert_scheduling_projection(
            account_id,
            engine_type=engine_type,
            epoch=epoch,
            config_revision=config_revision,
            projection_version=projection_version,
            projection=projection,
            updated_at=updated_at,
        )

    def clear_scheduling_projection(self, account_id: int) -> None:
        self.projections.clear_scheduling_projection(account_id)

    def get_scheduling_projection(self, account_id: int) -> dict[str, Any] | None:
        return self.projections.get_scheduling_projection(account_id)

    # --- 表域 2：每日台账与模块命名空间日状态 ---

    def get_real_engine_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return self.daily_ledger.get_real_engine_daily_ledger(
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
        return self.daily_ledger.update_real_engine_daily_ledger(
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
        return self.daily_ledger.get_module_daily_state(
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
        return self.daily_ledger.update_module_daily_state(
            account_id,
            module_id,
            patch,
            day_key=day_key,
            now_ms=now_ms,
            replace=replace,
        )

    # --- 表域 3：跨轮运行态、暂停任务与模块冷却 ---

    def get_real_engine_runtime_state(self, account_id: int) -> dict[str, Any]:
        return self.runtime_state.get_real_engine_runtime_state(account_id)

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
        return self.runtime_state.update_real_engine_runtime_state(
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
        return self.runtime_state.get_paused_tasks(account_id)

    def set_paused_tasks(
        self,
        account_id: int,
        paused_tasks: Iterable[str],
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        return self.runtime_state.set_paused_tasks(
            account_id, paused_tasks, now_ms=now_ms
        )

    def get_module_cooldowns(self, account_id: int, module_id: str) -> dict[str, int]:
        return self.runtime_state.get_module_cooldowns(account_id, module_id)

    def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        return self.runtime_state.update_module_cooldowns(
            account_id, module_id, patch, now_ms=now_ms, replace=replace
        )

    # --- 表域 4：家园工坊网状格缓存 ---

    def get_homeland_cobweb_cache(
        self,
        account_id: int,
    ) -> dict[tuple[int, int], tuple[str, int]]:
        return self.homeland_cobweb.get_homeland_cobweb_cache(account_id)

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
        self.homeland_cobweb.upsert_homeland_cobweb_cell(
            account_id, row, col, name, level, now_ms=now_ms
        )

    def upsert_homeland_cobweb_cells(
        self,
        account_id: int,
        entries: Mapping[tuple[int, int], tuple[str, int]],
        *,
        now_ms: int | None = None,
    ) -> int:
        return self.homeland_cobweb.upsert_homeland_cobweb_cells(
            account_id, entries, now_ms=now_ms
        )

    def delete_homeland_cobweb_cell(self, account_id: int, row: int, col: int) -> bool:
        return self.homeland_cobweb.delete_homeland_cobweb_cell(account_id, row, col)

    def clear_homeland_cobweb_cache(self, account_id: int) -> int:
        return self.homeland_cobweb.clear_homeland_cobweb_cache(account_id)


__all__ = ["RealEngineRepository"]
