"""真实引擎能力投影、排产投影、每日台账（含模块命名空间）与跨轮运行态子仓储。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Iterable, Mapping

from backend.store.session import (
    SHANGHAI_TZ,
    _UNSET,
    DatabaseSession,
    verify_or_bind_epoch_in_tx,
)


class RealEngineRepository:
    """域 5：真实引擎能力投影、排产投影、每日台账与跨轮运行态子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _normalize_module_id(module_id: str) -> str:
        clean = str(module_id or "").strip()
        if not clean or ":" in clean:
            raise ValueError(f"非法的模块命名空间标识: {module_id!r}")
        return clean

    def upsert_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        clean_type = str(engine_type or "").strip()
        if not clean_type:
            return
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        payload_json = json.dumps(
            {str(k): str(v) for k, v in capabilities.items()},
            ensure_ascii=False,
        )
        with self._session.transaction() as conn:
            conn.execute(
                """
                INSERT INTO engine_capability_projections (engine_type, capabilities_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(engine_type) DO UPDATE SET
                    capabilities_json = excluded.capabilities_json,
                    updated_at = excluded.updated_at;
                """,
                (clean_type, payload_json, ts_ms),
            )

    def get_engine_capabilities(self, engine_type: str) -> dict[str, str]:
        clean_type = str(engine_type or "mock").strip() or "mock"
        with self._session.connection() as conn:
            row = conn.execute(
                "SELECT capabilities_json FROM engine_capability_projections WHERE engine_type = ?;",
                (clean_type,),
            ).fetchone()
        if row is None:
            return {"default": "mock" if clean_type == "mock" else "unimplemented"}
        try:
            loaded = json.loads(row["capabilities_json"])
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            pass
        return {"default": "mock" if clean_type == "mock" else "unimplemented"}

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
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(conn, account_id, epoch, allow_bind=True):
                return False
            conn.execute(
                """
                INSERT INTO scheduling_projections (
                    account_id, engine_type, epoch, config_revision,
                    projection_version, projection_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    engine_type = excluded.engine_type,
                    epoch = excluded.epoch,
                    config_revision = excluded.config_revision,
                    projection_version = excluded.projection_version,
                    projection_json = excluded.projection_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    account_id,
                    str(engine_type or "wechat_vision"),
                    str(epoch),
                    int(config_revision),
                    int(projection_version),
                    json.dumps(dict(projection), ensure_ascii=False),
                    ts_ms,
                ),
            )
        return True

    def clear_scheduling_projection(self, account_id: int) -> None:
        with self._session.transaction() as conn:
            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;",
                (account_id,),
            )

    def get_scheduling_projection(self, account_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, engine_type, epoch, config_revision,
                       projection_version, projection_json, updated_at
                FROM scheduling_projections
                WHERE account_id = ?;
                """,
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "accountId": int(row["account_id"]),
            "engineType": str(row["engine_type"]),
            "epoch": str(row["epoch"]),
            "configRevision": int(row["config_revision"]),
            "projectionVersion": int(row["projection_version"]),
            "projection": json.loads(row["projection_json"]),
            "updatedAt": int(row["updated_at"]),
        }

    # --- Real Engine Daily Ledger ---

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
    def _serialize_daily_ledger_row(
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

    def get_real_engine_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=now_ms)
        with self._session.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, module_states_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (int(account_id), resolved_day),
            ).fetchone()
        return self._serialize_daily_ledger_row(int(account_id), resolved_day, row)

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
            existing_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, module_states_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (aid, resolved_day),
            ).fetchone()
            cur = self._serialize_daily_ledger_row(aid, resolved_day, existing_row)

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
                    clean_mod = self._normalize_module_id(raw_mod_id)
                    if mod_patch is None:
                        next_module_states.pop(clean_mod, None)
                    else:
                        merged_mod = dict(next_module_states.get(clean_mod, {}))
                        merged_mod.update({str(k): v for k, v in mod_patch.items()})
                        next_module_states[clean_mod] = merged_mod

            conn.execute(
                """
                INSERT INTO real_engine_daily_ledgers (
                    account_id, day_key, guild_orders_completed, cargo_loads_completed,
                    resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                    fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                    observed_instant_items_json, module_states_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, day_key) DO UPDATE SET
                    guild_orders_completed = excluded.guild_orders_completed,
                    cargo_loads_completed = excluded.cargo_loads_completed,
                    resident_orders_completed = excluded.resident_orders_completed,
                    trials_exhausted_json = excluded.trials_exhausted_json,
                    evening_tasks_claimed = excluded.evening_tasks_claimed,
                    fixed_reduction_calibrated = excluded.fixed_reduction_calibrated,
                    fixed_reduction_secs = excluded.fixed_reduction_secs,
                    reduction_profile_json = excluded.reduction_profile_json,
                    observed_instant_items_json = excluded.observed_instant_items_json,
                    module_states_json = excluded.module_states_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    aid,
                    resolved_day,
                    next_guild,
                    next_cargo,
                    next_resident,
                    json.dumps(next_trials, ensure_ascii=False),
                    1 if next_evening else 0,
                    1 if next_calibrated else 0,
                    next_reduction_secs,
                    json.dumps(next_profile, ensure_ascii=False),
                    json.dumps(next_instant_items, ensure_ascii=False),
                    json.dumps(next_module_states, ensure_ascii=False),
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, module_states_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (aid, resolved_day),
            ).fetchone()
        return self._serialize_daily_ledger_row(aid, resolved_day, saved_row)

    def get_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        clean_mod = self._normalize_module_id(module_id)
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
        clean_mod = self._normalize_module_id(module_id)
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=ts_ms)
        aid = int(account_id)
        normalized_patch = {str(k): v for k, v in patch.items()}

        with self._session.transaction() as conn:
            existing_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, module_states_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (aid, resolved_day),
            ).fetchone()
            cur = self._serialize_daily_ledger_row(aid, resolved_day, existing_row)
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
                """
                INSERT INTO real_engine_daily_ledgers (
                    account_id, day_key, guild_orders_completed, cargo_loads_completed,
                    resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                    fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                    observed_instant_items_json, module_states_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, day_key) DO UPDATE SET
                    module_states_json = excluded.module_states_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    aid,
                    resolved_day,
                    cur["guildOrdersCompleted"],
                    cur["cargoLoadsCompleted"],
                    cur["residentOrdersCompleted"],
                    json.dumps(cur["trialsExhausted"], ensure_ascii=False),
                    1 if cur["eveningTasksClaimed"] else 0,
                    1 if cur["fixedReductionCalibrated"] else 0,
                    cur["fixedReductionSecs"],
                    json.dumps(cur["reductionProfile"], ensure_ascii=False),
                    json.dumps(cur["observedInstantItems"], ensure_ascii=False),
                    json.dumps(next_module_states, ensure_ascii=False),
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, module_states_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (aid, resolved_day),
            ).fetchone()
        saved = self._serialize_daily_ledger_row(aid, resolved_day, saved_row)
        result = saved["moduleStates"].get(clean_mod)
        return dict(result) if isinstance(result, Mapping) else {}

    # --- Real Engine Cross-Cycle Runtime State & Module Cooldowns ---

    @staticmethod
    def _normalize_farm_plots(raw: Mapping[Any, Any]) -> dict[str, dict[str, Any]]:
        normalized: dict[str, dict[str, Any]] = {}
        for raw_idx, entry in raw.items():
            if not isinstance(entry, Mapping):
                continue
            key_str = str(raw_idx).strip()
            if not key_str:
                continue
            try:
                plot_index = int(entry.get("plotIndex", key_str))
            except (TypeError, ValueError):
                continue
            crop_name = str(entry.get("crop", "") or "").strip()
            if not crop_name:
                continue
            item: dict[str, Any] = {
                "plotIndex": plot_index,
                "crop": crop_name,
            }
            if entry.get("plantedAt") is not None:
                item["plantedAt"] = int(entry["plantedAt"])
            for extra_k, extra_v in entry.items():
                if extra_k not in ("plotIndex", "crop", "plantedAt"):
                    item[str(extra_k)] = extra_v
            normalized[str(plot_index)] = item
        return normalized

    @staticmethod
    def _normalize_unique_str_list(raw: Iterable[Any] | None) -> list[str]:
        if raw is None or isinstance(raw, (str, bytes)):
            return []
        cleaned = {str(item or "").strip() for item in raw if str(item or "").strip()}
        return sorted(cleaned)

    @classmethod
    def _normalize_paused_tasks(cls, raw: Iterable[Any] | None) -> list[str]:
        return cls._normalize_unique_str_list(raw)

    @classmethod
    def _normalize_verified_auto_gather_scenes(
        cls, raw: Iterable[Any] | None
    ) -> list[str]:
        return cls._normalize_unique_str_list(raw)

    @classmethod
    def _serialize_runtime_state_row(
        cls,
        account_id: int,
        row: sqlite3.Row | None,
    ) -> dict[str, Any]:
        if row is None:
            return {
                "accountId": int(account_id),
                "exists": False,
                "idleChestLastClaimedAt": None,
                "idleChestNextDueAt": None,
                "trainingBubbleLastClaimedAt": None,
                "trainingBubbleNextDueAt": None,
                "floaterLastScannedAt": None,
                "floaterNextDueAt": None,
                "lastCooldownTier": "",
                "nextWakeMinAt": None,
                "nextWakeMaxAt": None,
                "nextWakeAt": None,
                "farmPlots": {},
                "cooldowns": {},
                "pausedTasks": [],
                "verifiedAutoGatherScenes": [],
                "updatedAt": None,
            }
        try:
            raw_plots = json.loads(row["farm_plots_json"] or "{}")
            farm_plots = cls._normalize_farm_plots(raw_plots) if isinstance(raw_plots, dict) else {}
        except Exception:
            farm_plots = {}
        try:
            raw_cds = json.loads(row["cooldowns_json"] or "{}")
            cooldowns = (
                {str(k): int(v) for k, v in raw_cds.items() if v is not None}
                if isinstance(raw_cds, dict)
                else {}
            )
        except Exception:
            cooldowns = {}
        try:
            raw_paused_json = row["paused_tasks_json"] if "paused_tasks_json" in row.keys() else "[]"
            raw_paused = json.loads(raw_paused_json or "[]")
            paused_tasks = (
                cls._normalize_paused_tasks(raw_paused) if isinstance(raw_paused, list) else []
            )
        except Exception:
            paused_tasks = []
        try:
            raw_verified_json = (
                row["verified_auto_gather_scenes_json"]
                if "verified_auto_gather_scenes_json" in row.keys()
                else "[]"
            )
            raw_verified = json.loads(raw_verified_json or "[]")
            verified_auto_gather_scenes = (
                cls._normalize_verified_auto_gather_scenes(raw_verified)
                if isinstance(raw_verified, list)
                else []
            )
        except Exception:
            verified_auto_gather_scenes = []
        return {
            "accountId": int(row["account_id"]),
            "exists": True,
            "idleChestLastClaimedAt": (
                int(row["idle_chest_last_claimed_at"])
                if row["idle_chest_last_claimed_at"] is not None
                else None
            ),
            "idleChestNextDueAt": (
                int(row["idle_chest_next_due_at"])
                if row["idle_chest_next_due_at"] is not None
                else None
            ),
            "trainingBubbleLastClaimedAt": (
                int(row["training_bubble_last_claimed_at"])
                if row["training_bubble_last_claimed_at"] is not None
                else None
            ),
            "trainingBubbleNextDueAt": (
                int(row["training_bubble_next_due_at"])
                if row["training_bubble_next_due_at"] is not None
                else None
            ),
            "floaterLastScannedAt": (
                int(row["floater_last_scanned_at"])
                if row["floater_last_scanned_at"] is not None
                else None
            ),
            "floaterNextDueAt": (
                int(row["floater_next_due_at"])
                if row["floater_next_due_at"] is not None
                else None
            ),
            "lastCooldownTier": str(row["last_cooldown_tier"] or ""),
            "nextWakeMinAt": (
                int(row["next_wake_min_at"]) if row["next_wake_min_at"] is not None else None
            ),
            "nextWakeMaxAt": (
                int(row["next_wake_max_at"]) if row["next_wake_max_at"] is not None else None
            ),
            "nextWakeAt": (
                int(row["next_wake_at"]) if row["next_wake_at"] is not None else None
            ),
            "farmPlots": farm_plots,
            "cooldowns": cooldowns,
            "pausedTasks": paused_tasks,
            "verifiedAutoGatherScenes": verified_auto_gather_scenes,
            "updatedAt": int(row["updated_at"]),
        }

    def get_real_engine_runtime_state(self, account_id: int) -> dict[str, Any]:
        aid = int(account_id)
        with self._session.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, paused_tasks_json,
                       verified_auto_gather_scenes_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
        return self._serialize_runtime_state_row(aid, row)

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
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        aid = int(account_id)

        def _pick_ts(incoming: Any, current: int | None) -> int | None:
            if incoming is _UNSET:
                return current
            return int(incoming) if incoming is not None else None

        with self._session.transaction() as conn:
            existing_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, paused_tasks_json,
                       verified_auto_gather_scenes_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
            cur = self._serialize_runtime_state_row(aid, existing_row)

            next_idle_last = _pick_ts(idle_chest_last_claimed_at, cur["idleChestLastClaimedAt"])
            next_idle_due = _pick_ts(idle_chest_next_due_at, cur["idleChestNextDueAt"])
            next_train_last = _pick_ts(
                training_bubble_last_claimed_at, cur["trainingBubbleLastClaimedAt"]
            )
            next_train_due = _pick_ts(
                training_bubble_next_due_at, cur["trainingBubbleNextDueAt"]
            )
            next_floater_last = _pick_ts(floater_last_scanned_at, cur["floaterLastScannedAt"])
            next_floater_due = _pick_ts(floater_next_due_at, cur["floaterNextDueAt"])
            next_tier = (
                str(last_cooldown_tier).strip()
                if last_cooldown_tier is not None
                else str(cur["lastCooldownTier"])
            )
            next_wake_min = _pick_ts(next_wake_min_at, cur["nextWakeMinAt"])
            next_wake_max = _pick_ts(next_wake_max_at, cur["nextWakeMaxAt"])
            next_wake = _pick_ts(next_wake_at, cur["nextWakeAt"])

            if farm_plots_replace is not None:
                next_plots = self._normalize_farm_plots(farm_plots_replace)
            else:
                next_plots = dict(cur["farmPlots"])
                if farm_plots_remove is not None:
                    for raw_idx in farm_plots_remove:
                        next_plots.pop(str(raw_idx).strip(), None)
                if farm_plots_upsert is not None:
                    next_plots.update(self._normalize_farm_plots(farm_plots_upsert))

            next_cooldowns = dict(cur["cooldowns"])
            if cooldowns_patch is not None:
                for cd_key, cd_val in cooldowns_patch.items():
                    clean_cd = str(cd_key or "").strip()
                    if not clean_cd:
                        continue
                    if cd_val is None:
                        next_cooldowns.pop(clean_cd, None)
                    else:
                        next_cooldowns[clean_cd] = int(cd_val)

            next_paused_tasks = (
                self._normalize_paused_tasks(paused_tasks)
                if paused_tasks is not None
                else list(cur["pausedTasks"])
            )
            if verified_auto_gather_scenes is not None:
                next_verified_auto_scenes = self._normalize_verified_auto_gather_scenes(
                    verified_auto_gather_scenes
                )
            else:
                merged_verified = set(cur["verifiedAutoGatherScenes"])
                if add_verified_auto_gather_scenes is not None:
                    merged_verified.update(
                        self._normalize_verified_auto_gather_scenes(
                            add_verified_auto_gather_scenes
                        )
                    )
                next_verified_auto_scenes = sorted(merged_verified)

            conn.execute(
                """
                INSERT INTO real_engine_runtime_state (
                    account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                    training_bubble_last_claimed_at, training_bubble_next_due_at,
                    floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                    next_wake_min_at, next_wake_max_at, next_wake_at,
                    farm_plots_json, cooldowns_json, paused_tasks_json,
                    verified_auto_gather_scenes_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    idle_chest_last_claimed_at = excluded.idle_chest_last_claimed_at,
                    idle_chest_next_due_at = excluded.idle_chest_next_due_at,
                    training_bubble_last_claimed_at = excluded.training_bubble_last_claimed_at,
                    training_bubble_next_due_at = excluded.training_bubble_next_due_at,
                    floater_last_scanned_at = excluded.floater_last_scanned_at,
                    floater_next_due_at = excluded.floater_next_due_at,
                    last_cooldown_tier = excluded.last_cooldown_tier,
                    next_wake_min_at = excluded.next_wake_min_at,
                    next_wake_max_at = excluded.next_wake_max_at,
                    next_wake_at = excluded.next_wake_at,
                    farm_plots_json = excluded.farm_plots_json,
                    cooldowns_json = excluded.cooldowns_json,
                    paused_tasks_json = excluded.paused_tasks_json,
                    verified_auto_gather_scenes_json = excluded.verified_auto_gather_scenes_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    aid,
                    next_idle_last,
                    next_idle_due,
                    next_train_last,
                    next_train_due,
                    next_floater_last,
                    next_floater_due,
                    next_tier,
                    next_wake_min,
                    next_wake_max,
                    next_wake,
                    json.dumps(next_plots, ensure_ascii=False),
                    json.dumps(next_cooldowns, ensure_ascii=False),
                    json.dumps(next_paused_tasks, ensure_ascii=False),
                    json.dumps(next_verified_auto_scenes, ensure_ascii=False),
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, paused_tasks_json,
                       verified_auto_gather_scenes_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
        return self._serialize_runtime_state_row(aid, saved_row)

    def get_paused_tasks(self, account_id: int) -> list[str]:
        return list(self.get_real_engine_runtime_state(account_id)["pausedTasks"])

    def set_paused_tasks(
        self,
        account_id: int,
        paused_tasks: Iterable[str],
        *,
        now_ms: int | None = None,
    ) -> list[str]:
        saved = self.update_real_engine_runtime_state(
            account_id,
            now_ms=now_ms,
            paused_tasks=paused_tasks,
        )
        return list(saved["pausedTasks"])

    def get_module_cooldowns(self, account_id: int, module_id: str) -> dict[str, int]:
        clean_mod = self._normalize_module_id(module_id)
        prefix = f"{clean_mod}:"
        state = self.get_real_engine_runtime_state(account_id)
        return {
            key[len(prefix) :]: int(val)
            for key, val in state["cooldowns"].items()
            if key.startswith(prefix) and len(key) > len(prefix)
        }

    def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        clean_mod = self._normalize_module_id(module_id)
        prefix = f"{clean_mod}:"
        normalized_patch: dict[str, int | None] = {}
        for raw_key, raw_val in patch.items():
            clean_key = str(raw_key or "").strip()
            if not clean_key:
                raise ValueError(f"非法的模块冷却键: {raw_key!r}")
            normalized_patch[clean_key] = int(raw_val) if raw_val is not None else None

        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        aid = int(account_id)

        with self._session.transaction() as conn:
            existing_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, paused_tasks_json,
                       verified_auto_gather_scenes_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
            cur = self._serialize_runtime_state_row(aid, existing_row)

            next_cooldowns = dict(cur["cooldowns"])
            if replace:
                for key in list(next_cooldowns.keys()):
                    if key.startswith(prefix):
                        next_cooldowns.pop(key, None)

            for clean_key, cd_val in normalized_patch.items():
                namespaced = f"{prefix}{clean_key}"
                if cd_val is None:
                    next_cooldowns.pop(namespaced, None)
                else:
                    next_cooldowns[namespaced] = cd_val

            conn.execute(
                """
                INSERT INTO real_engine_runtime_state (
                    account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                    training_bubble_last_claimed_at, training_bubble_next_due_at,
                    floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                    next_wake_min_at, next_wake_max_at, next_wake_at,
                    farm_plots_json, cooldowns_json, paused_tasks_json,
                    verified_auto_gather_scenes_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    cooldowns_json = excluded.cooldowns_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    aid,
                    cur["idleChestLastClaimedAt"],
                    cur["idleChestNextDueAt"],
                    cur["trainingBubbleLastClaimedAt"],
                    cur["trainingBubbleNextDueAt"],
                    cur["floaterLastScannedAt"],
                    cur["floaterNextDueAt"],
                    cur["lastCooldownTier"],
                    cur["nextWakeMinAt"],
                    cur["nextWakeMaxAt"],
                    cur["nextWakeAt"],
                    json.dumps(cur["farmPlots"], ensure_ascii=False),
                    json.dumps(next_cooldowns, ensure_ascii=False),
                    json.dumps(cur["pausedTasks"], ensure_ascii=False),
                    json.dumps(cur["verifiedAutoGatherScenes"], ensure_ascii=False),
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, paused_tasks_json,
                       verified_auto_gather_scenes_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
        saved = self._serialize_runtime_state_row(aid, saved_row)
        return {
            key[len(prefix) :]: int(val)
            for key, val in saved["cooldowns"].items()
            if key.startswith(prefix) and len(key) > len(prefix)
        }

    # ------------------------------------------------------------------
    # 家园工坊网状格坐标持久化缓存（按角色档案隔离，删除角色自动级联清理）
    # ------------------------------------------------------------------

    def get_homeland_cobweb_cache(
        self,
        account_id: int,
    ) -> dict[tuple[int, int], tuple[str, int]]:
        aid = int(account_id)
        with self._session.connection() as conn:
            rows = conn.execute(
                """
                SELECT row_idx, col_idx, item_name, item_level
                FROM homeland_cobweb_cache
                WHERE account_id = ?
                ORDER BY row_idx ASC, col_idx ASC;
                """,
                (aid,),
            ).fetchall()
        return {
            (int(r["row_idx"]), int(r["col_idx"])): (str(r["item_name"]), int(r["item_level"]))
            for r in rows
        }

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
        clean_name = str(name or "").strip()
        lv = int(level)
        if not clean_name or lv <= 0:
            raise ValueError(f"非法的网状格缓存条目: name={name!r}, level={level!r}")
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            conn.execute(
                """
                INSERT INTO homeland_cobweb_cache (
                    account_id, row_idx, col_idx, item_name, item_level, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, row_idx, col_idx) DO UPDATE SET
                    item_name = excluded.item_name,
                    item_level = excluded.item_level,
                    updated_at = excluded.updated_at;
                """,
                (int(account_id), int(row), int(col), clean_name, lv, ts_ms),
            )

    def upsert_homeland_cobweb_cells(
        self,
        account_id: int,
        entries: Mapping[tuple[int, int], tuple[str, int]],
        *,
        now_ms: int | None = None,
    ) -> int:
        if not entries:
            return 0
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        aid = int(account_id)
        params: list[tuple[int, int, int, str, int, int]] = []
        for (row, col), (raw_name, raw_level) in entries.items():
            clean_name = str(raw_name or "").strip()
            lv = int(raw_level)
            if not clean_name or lv <= 0:
                raise ValueError(f"非法的网状格缓存条目: ({row}, {col}) -> ({raw_name!r}, {raw_level!r})")
            params.append((aid, int(row), int(col), clean_name, lv, ts_ms))
        with self._session.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO homeland_cobweb_cache (
                    account_id, row_idx, col_idx, item_name, item_level, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, row_idx, col_idx) DO UPDATE SET
                    item_name = excluded.item_name,
                    item_level = excluded.item_level,
                    updated_at = excluded.updated_at;
                """,
                params,
            )
        return len(params)

    def delete_homeland_cobweb_cell(self, account_id: int, row: int, col: int) -> bool:
        with self._session.transaction() as conn:
            cur = conn.execute(
                """
                DELETE FROM homeland_cobweb_cache
                WHERE account_id = ? AND row_idx = ? AND col_idx = ?;
                """,
                (int(account_id), int(row), int(col)),
            )
            return int(cur.rowcount or 0) > 0

    def clear_homeland_cobweb_cache(self, account_id: int) -> int:
        with self._session.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM homeland_cobweb_cache WHERE account_id = ?;",
                (int(account_id),),
            )
            return int(cur.rowcount or 0)
