"""表域 2：真实引擎每日台账与模块命名空间日状态子仓储（real_engine_daily_ledgers）。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Iterable, Mapping

from backend.store.real_engine._common import build_upsert_sql, normalize_module_id
from backend.store.session import SHANGHAI_TZ, DatabaseSession

_DAILY_LEDGER_COLUMNS: tuple[str, ...] = (
    "account_id",
    "day_key",
    "guild_orders_completed",
    "cargo_loads_completed",
    "resident_orders_completed",
    "trials_exhausted_json",
    "evening_tasks_claimed",
    "fixed_reduction_calibrated",
    "fixed_reduction_secs",
    "reduction_profile_json",
    "observed_instant_items_json",
    "module_states_json",
    "updated_at",
)

_SELECT_DAILY_LEDGER_SQL = (
    f"SELECT {', '.join(_DAILY_LEDGER_COLUMNS)} "
    "FROM real_engine_daily_ledgers WHERE account_id = ? AND day_key = ?;"
)

_UPSERT_DAILY_LEDGER_FULL_SQL = build_upsert_sql(
    "real_engine_daily_ledgers",
    _DAILY_LEDGER_COLUMNS,
    conflict_columns=("account_id", "day_key"),
)

_UPSERT_DAILY_LEDGER_MODULE_STATES_SQL = build_upsert_sql(
    "real_engine_daily_ledgers",
    _DAILY_LEDGER_COLUMNS,
    conflict_columns=("account_id", "day_key"),
    update_columns=("module_states_json", "updated_at"),
)


class DailyLedgerRepository:
    """管理 `real_engine_daily_ledgers` 每日计数、减时标定与模块命名空间日状态。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    def _resolve_shanghai_day_key(
        self,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> str:
        if day_key is not None and str(day_key).strip():
            return str(day_key).strip()
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        return datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")

    @staticmethod
    def _fetch_row(
        conn: sqlite3.Connection,
        account_id: int,
        resolved_day: str,
    ) -> sqlite3.Row | None:
        return conn.execute(_SELECT_DAILY_LEDGER_SQL, (account_id, resolved_day)).fetchone()

    @staticmethod
    def serialize_row(
        account_id: int,
        day_key: str,
        row: sqlite3.Row | None,
    ) -> dict[str, Any]:
        if row is None:
            return {
                "accountId": int(account_id),
                "dayKey": day_key,
                "exists": False,
                "guildOrdersCompleted": 0,
                "cargoLoadsCompleted": 0,
                "residentOrdersCompleted": 0,
                "trialsExhausted": {},
                "eveningTasksClaimed": False,
                "fixedReductionCalibrated": False,
                "fixedReductionSecs": 0,
                "reductionProfile": {},
                "observedInstantItems": [],
                "moduleStates": {},
                "updatedAt": None,
            }
        try:
            trials = json.loads(row["trials_exhausted_json"] or "{}")
            if not isinstance(trials, dict):
                trials = {}
        except Exception:
            trials = {}
        try:
            profile = json.loads(row["reduction_profile_json"] or "{}")
            if not isinstance(profile, dict):
                profile = {}
        except Exception:
            profile = {}
        try:
            instant_items = json.loads(row["observed_instant_items_json"] or "[]")
            if not isinstance(instant_items, list):
                instant_items = []
        except Exception:
            instant_items = []
        try:
            raw_module_states = json.loads(row["module_states_json"] or "{}")
            module_states = (
                {
                    str(mod_id): dict(mod_state)
                    for mod_id, mod_state in raw_module_states.items()
                    if str(mod_id).strip() and isinstance(mod_state, Mapping)
                }
                if isinstance(raw_module_states, dict)
                else {}
            )
        except Exception:
            module_states = {}
        return {
            "accountId": int(row["account_id"]),
            "dayKey": str(row["day_key"]),
            "exists": True,
            "guildOrdersCompleted": int(row["guild_orders_completed"]),
            "cargoLoadsCompleted": int(row["cargo_loads_completed"]),
            "residentOrdersCompleted": int(row["resident_orders_completed"]),
            "trialsExhausted": {str(k): bool(v) for k, v in trials.items()},
            "eveningTasksClaimed": bool(row["evening_tasks_claimed"]),
            "fixedReductionCalibrated": bool(row["fixed_reduction_calibrated"]),
            "fixedReductionSecs": int(row["fixed_reduction_secs"]),
            "reductionProfile": profile,
            "observedInstantItems": [str(item) for item in instant_items if str(item).strip()],
            "moduleStates": module_states,
            "updatedAt": int(row["updated_at"]),
        }

    @staticmethod
    def _build_upsert_params(
        account_id: int,
        resolved_day: str,
        *,
        guild_orders: int,
        cargo_loads: int,
        resident_orders: int,
        trials_exhausted: Mapping[str, bool],
        evening_claimed: bool,
        fixed_reduction_calibrated: bool,
        fixed_reduction_secs: int,
        reduction_profile: Mapping[str, Any],
        observed_instant_items: list[str],
        module_states: Mapping[str, Mapping[str, Any]],
        updated_at: int,
    ) -> tuple[Any, ...]:
        return (
            account_id,
            resolved_day,
            guild_orders,
            cargo_loads,
            resident_orders,
            json.dumps(trials_exhausted, ensure_ascii=False),
            1 if evening_claimed else 0,
            1 if fixed_reduction_calibrated else 0,
            fixed_reduction_secs,
            json.dumps(reduction_profile, ensure_ascii=False),
            json.dumps(observed_instant_items, ensure_ascii=False),
            json.dumps(module_states, ensure_ascii=False),
            updated_at,
        )

    def get_real_engine_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=now_ms)
        aid = int(account_id)
        with self._session.connection() as conn:
            row = self._fetch_row(conn, aid, resolved_day)
        return self.serialize_row(aid, resolved_day, row)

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
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=ts_ms)
        aid = int(account_id)

        with self._session.transaction() as conn:
            cur = self.serialize_row(aid, resolved_day, self._fetch_row(conn, aid, resolved_day))

            next_guild = (
                max(0, int(guild_orders_completed))
                if guild_orders_completed is not None
                else max(0, cur["guildOrdersCompleted"] + int(guild_orders_delta))
            )
            next_cargo = (
                max(0, int(cargo_loads_completed))
                if cargo_loads_completed is not None
                else max(0, cur["cargoLoadsCompleted"] + int(cargo_loads_delta))
            )
            next_resident = (
                max(0, int(resident_orders_completed))
                if resident_orders_completed is not None
                else max(0, cur["residentOrdersCompleted"] + int(resident_orders_delta))
            )

            next_trials = dict(cur["trialsExhausted"])
            if trials_exhausted_patch is not None:
                for trial_key, flag in trials_exhausted_patch.items():
                    clean_key = str(trial_key or "").strip()
                    if clean_key:
                        next_trials[clean_key] = bool(flag)

            next_evening = (
                bool(evening_tasks_claimed)
                if evening_tasks_claimed is not None
                else bool(cur["eveningTasksClaimed"])
            )
            next_calibrated = (
                bool(fixed_reduction_calibrated)
                if fixed_reduction_calibrated is not None
                else bool(cur["fixedReductionCalibrated"])
            )
            next_reduction_secs = (
                max(0, int(fixed_reduction_secs))
                if fixed_reduction_secs is not None
                else int(cur["fixedReductionSecs"])
            )
            next_profile = (
                dict(reduction_profile)
                if reduction_profile is not None
                else dict(cur["reductionProfile"])
            )

            if observed_instant_items is not None:
                deduped: list[str] = []
                seen: set[str] = set()
                for item in observed_instant_items:
                    cleaned = str(item or "").strip()
                    if cleaned and cleaned not in seen:
                        seen.add(cleaned)
                        deduped.append(cleaned)
                next_instant_items = deduped
            else:
                next_instant_items = list(cur["observedInstantItems"])
                if add_observed_instant_items is not None:
                    seen_cur = set(next_instant_items)
                    for item in add_observed_instant_items:
                        cleaned = str(item or "").strip()
                        if cleaned and cleaned not in seen_cur:
                            seen_cur.add(cleaned)
                            next_instant_items.append(cleaned)

            next_module_states = {
                mod_id: dict(mod_state) for mod_id, mod_state in cur["moduleStates"].items()
            }
            if module_states_patch is not None:
                for raw_mod_id, mod_patch in module_states_patch.items():
                    clean_mod = normalize_module_id(raw_mod_id)
                    if mod_patch is None:
                        next_module_states.pop(clean_mod, None)
                    else:
                        merged_mod = dict(next_module_states.get(clean_mod, {}))
                        merged_mod.update({str(k): v for k, v in mod_patch.items()})
                        next_module_states[clean_mod] = merged_mod

            conn.execute(
                _UPSERT_DAILY_LEDGER_FULL_SQL,
                self._build_upsert_params(
                    aid,
                    resolved_day,
                    guild_orders=next_guild,
                    cargo_loads=next_cargo,
                    resident_orders=next_resident,
                    trials_exhausted=next_trials,
                    evening_claimed=next_evening,
                    fixed_reduction_calibrated=next_calibrated,
                    fixed_reduction_secs=next_reduction_secs,
                    reduction_profile=next_profile,
                    observed_instant_items=next_instant_items,
                    module_states=next_module_states,
                    updated_at=ts_ms,
                ),
            )
            saved_row = self._fetch_row(conn, aid, resolved_day)
        return self.serialize_row(aid, resolved_day, saved_row)

    def get_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_mod = normalize_module_id(module_id)
        ledger = self.get_real_engine_daily_ledger(account_id, day_key=day_key, now_ms=now_ms)
        raw = ledger["moduleStates"].get(clean_mod)
        return dict(raw) if isinstance(raw, Mapping) else {}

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
        clean_mod = normalize_module_id(module_id)
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=ts_ms)
        aid = int(account_id)
        normalized_patch = {str(k): v for k, v in patch.items()}

        with self._session.transaction() as conn:
            cur = self.serialize_row(aid, resolved_day, self._fetch_row(conn, aid, resolved_day))
            next_module_states = {
                mod_id: dict(mod_state) for mod_id, mod_state in cur["moduleStates"].items()
            }
            if replace:
                if normalized_patch:
                    next_module_states[clean_mod] = dict(normalized_patch)
                else:
                    next_module_states.pop(clean_mod, None)
            else:
                merged = dict(next_module_states.get(clean_mod, {}))
                merged.update(normalized_patch)
                next_module_states[clean_mod] = merged

            conn.execute(
                _UPSERT_DAILY_LEDGER_MODULE_STATES_SQL,
                self._build_upsert_params(
                    aid,
                    resolved_day,
                    guild_orders=cur["guildOrdersCompleted"],
                    cargo_loads=cur["cargoLoadsCompleted"],
                    resident_orders=cur["residentOrdersCompleted"],
                    trials_exhausted=cur["trialsExhausted"],
                    evening_claimed=bool(cur["eveningTasksClaimed"]),
                    fixed_reduction_calibrated=bool(cur["fixedReductionCalibrated"]),
                    fixed_reduction_secs=cur["fixedReductionSecs"],
                    reduction_profile=cur["reductionProfile"],
                    observed_instant_items=cur["observedInstantItems"],
                    module_states=next_module_states,
                    updated_at=ts_ms,
                ),
            )
            saved_row = self._fetch_row(conn, aid, resolved_day)
        saved = self.serialize_row(aid, resolved_day, saved_row)
        result = saved["moduleStates"].get(clean_mod)
        return dict(result) if isinstance(result, Mapping) else {}


__all__ = ["DailyLedgerRepository"]
