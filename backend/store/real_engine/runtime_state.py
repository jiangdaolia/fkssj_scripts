"""表域 3：真实引擎跨轮运行态、暂停任务与模块冷却子仓储（real_engine_runtime_state）。"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Iterable, Mapping

from backend.store.real_engine._common import build_upsert_sql, normalize_module_id
from backend.store.session import _UNSET, DatabaseSession

_RUNTIME_STATE_COLUMNS: tuple[str, ...] = (
    "account_id",
    "idle_chest_last_claimed_at",
    "idle_chest_next_due_at",
    "training_bubble_last_claimed_at",
    "training_bubble_next_due_at",
    "floater_last_scanned_at",
    "floater_next_due_at",
    "last_cooldown_tier",
    "next_wake_min_at",
    "next_wake_max_at",
    "next_wake_at",
    "farm_plots_json",
    "cooldowns_json",
    "paused_tasks_json",
    "verified_auto_gather_scenes_json",
    "updated_at",
)

_SELECT_RUNTIME_STATE_SQL = (
    f"SELECT {', '.join(_RUNTIME_STATE_COLUMNS)} "
    "FROM real_engine_runtime_state WHERE account_id = ?;"
)

_UPSERT_RUNTIME_STATE_FULL_SQL = build_upsert_sql(
    "real_engine_runtime_state",
    _RUNTIME_STATE_COLUMNS,
    conflict_columns=("account_id",),
)

_UPSERT_RUNTIME_STATE_COOLDOWNS_SQL = build_upsert_sql(
    "real_engine_runtime_state",
    _RUNTIME_STATE_COLUMNS,
    conflict_columns=("account_id",),
    update_columns=("cooldowns_json", "updated_at"),
)


def _pick_ts(incoming: Any, current: int | None) -> int | None:
    if incoming is _UNSET:
        return current
    return int(incoming) if incoming is not None else None


class RuntimeStateRepository:
    """管理 `real_engine_runtime_state` 跨轮状态、暂停任务清单与模块命名空间冷却。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _fetch_row(conn: sqlite3.Connection, account_id: int) -> sqlite3.Row | None:
        return conn.execute(_SELECT_RUNTIME_STATE_SQL, (account_id,)).fetchone()

    @staticmethod
    def normalize_farm_plots(raw: Mapping[Any, Any]) -> dict[str, dict[str, Any]]:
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
    def normalize_unique_str_list(raw: Iterable[Any] | None) -> list[str]:
        if raw is None or isinstance(raw, (str, bytes)):
            return []
        cleaned = {str(item or "").strip() for item in raw if str(item or "").strip()}
        return sorted(cleaned)

    @classmethod
    def serialize_row(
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
            farm_plots = cls.normalize_farm_plots(raw_plots) if isinstance(raw_plots, dict) else {}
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
                cls.normalize_unique_str_list(raw_paused) if isinstance(raw_paused, list) else []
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
                cls.normalize_unique_str_list(raw_verified) if isinstance(raw_verified, list) else []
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

    @staticmethod
    def _build_upsert_params(
        account_id: int,
        *,
        idle_last: int | None,
        idle_due: int | None,
        train_last: int | None,
        train_due: int | None,
        floater_last: int | None,
        floater_due: int | None,
        cooldown_tier: str,
        wake_min: int | None,
        wake_max: int | None,
        wake_at: int | None,
        farm_plots: Mapping[str, Any],
        cooldowns: Mapping[str, int],
        paused_tasks: list[str],
        verified_auto_scenes: list[str],
        updated_at: int,
    ) -> tuple[Any, ...]:
        return (
            account_id,
            idle_last,
            idle_due,
            train_last,
            train_due,
            floater_last,
            floater_due,
            cooldown_tier,
            wake_min,
            wake_max,
            wake_at,
            json.dumps(farm_plots, ensure_ascii=False),
            json.dumps(cooldowns, ensure_ascii=False),
            json.dumps(paused_tasks, ensure_ascii=False),
            json.dumps(verified_auto_scenes, ensure_ascii=False),
            updated_at,
        )

    def get_real_engine_runtime_state(self, account_id: int) -> dict[str, Any]:
        aid = int(account_id)
        with self._session.connection() as conn:
            row = self._fetch_row(conn, aid)
        return self.serialize_row(aid, row)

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

        with self._session.transaction() as conn:
            cur = self.serialize_row(aid, self._fetch_row(conn, aid))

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
                next_plots = self.normalize_farm_plots(farm_plots_replace)
            else:
                next_plots = dict(cur["farmPlots"])
                if farm_plots_remove is not None:
                    for raw_idx in farm_plots_remove:
                        next_plots.pop(str(raw_idx).strip(), None)
                if farm_plots_upsert is not None:
                    next_plots.update(self.normalize_farm_plots(farm_plots_upsert))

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
                self.normalize_unique_str_list(paused_tasks)
                if paused_tasks is not None
                else list(cur["pausedTasks"])
            )
            if verified_auto_gather_scenes is not None:
                next_verified_auto_scenes = self.normalize_unique_str_list(
                    verified_auto_gather_scenes
                )
            else:
                merged_verified = set(cur["verifiedAutoGatherScenes"])
                if add_verified_auto_gather_scenes is not None:
                    merged_verified.update(
                        self.normalize_unique_str_list(add_verified_auto_gather_scenes)
                    )
                next_verified_auto_scenes = sorted(merged_verified)

            conn.execute(
                _UPSERT_RUNTIME_STATE_FULL_SQL,
                self._build_upsert_params(
                    aid,
                    idle_last=next_idle_last,
                    idle_due=next_idle_due,
                    train_last=next_train_last,
                    train_due=next_train_due,
                    floater_last=next_floater_last,
                    floater_due=next_floater_due,
                    cooldown_tier=next_tier,
                    wake_min=next_wake_min,
                    wake_max=next_wake_max,
                    wake_at=next_wake,
                    farm_plots=next_plots,
                    cooldowns=next_cooldowns,
                    paused_tasks=next_paused_tasks,
                    verified_auto_scenes=next_verified_auto_scenes,
                    updated_at=ts_ms,
                ),
            )
            saved_row = self._fetch_row(conn, aid)
        return self.serialize_row(aid, saved_row)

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

    @staticmethod
    def _extract_module_cooldowns(cooldowns: Mapping[str, int], prefix: str) -> dict[str, int]:
        return {
            key[len(prefix) :]: int(val)
            for key, val in cooldowns.items()
            if key.startswith(prefix) and len(key) > len(prefix)
        }

    def get_module_cooldowns(self, account_id: int, module_id: str) -> dict[str, int]:
        clean_mod = normalize_module_id(module_id)
        prefix = f"{clean_mod}:"
        state = self.get_real_engine_runtime_state(account_id)
        return self._extract_module_cooldowns(state["cooldowns"], prefix)

    def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        clean_mod = normalize_module_id(module_id)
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
            cur = self.serialize_row(aid, self._fetch_row(conn, aid))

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
                _UPSERT_RUNTIME_STATE_COOLDOWNS_SQL,
                self._build_upsert_params(
                    aid,
                    idle_last=cur["idleChestLastClaimedAt"],
                    idle_due=cur["idleChestNextDueAt"],
                    train_last=cur["trainingBubbleLastClaimedAt"],
                    train_due=cur["trainingBubbleNextDueAt"],
                    floater_last=cur["floaterLastScannedAt"],
                    floater_due=cur["floaterNextDueAt"],
                    cooldown_tier=cur["lastCooldownTier"],
                    wake_min=cur["nextWakeMinAt"],
                    wake_max=cur["nextWakeMaxAt"],
                    wake_at=cur["nextWakeAt"],
                    farm_plots=cur["farmPlots"],
                    cooldowns=next_cooldowns,
                    paused_tasks=cur["pausedTasks"],
                    verified_auto_scenes=cur["verifiedAutoGatherScenes"],
                    updated_at=ts_ms,
                ),
            )
            saved_row = self._fetch_row(conn, aid)
        saved = self.serialize_row(aid, saved_row)
        return self._extract_module_cooldowns(saved["cooldowns"], prefix)


__all__ = ["RuntimeStateRepository"]
