"""SQLite WAL 状态仓与五类核心持久化表契约。"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping
from zoneinfo import ZoneInfo

from backend.engine.card_prefs import sanitize_card_preferences

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
ACTIVE_RUN_STATUSES = frozenset({"running", "cooling", "yielding", "paused", "resting"})
VALID_REDEEM_LEDGER_STATUSES = frozenset(
    {"pending", "redeemed", "skipped_expired", "skipped_claimed", "failed"}
)
_UNSET: Any = object()
CIRCUIT_BREAKER_RESERVED_META_KEYS: frozenset[str] = frozenset(
    {"faultCode", "snapshotPath", "stage"}
)


def filter_circuit_breaker_extra_meta(
    meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """过滤安全熔断扩展元数据，移除由标准参数保护的 faultCode / snapshotPath / stage 键。"""
    if not isinstance(meta, Mapping):
        return {}
    return {
        str(key): value
        for key, value in meta.items()
        if str(key) not in CIRCUIT_BREAKER_RESERVED_META_KEYS
    }


def merge_circuit_breaker_meta(
    meta: Mapping[str, Any] | None,
    *,
    fault_code: str = "",
    snapshot_path: str | None = None,
    stage: str = "",
    omit_empty: bool = True,
) -> dict[str, Any]:
    """合并安全熔断元数据，确保标准键始终由标准参数主导而不被扩展字段覆盖。"""
    merged = filter_circuit_breaker_extra_meta(meta)
    if not omit_empty:
        merged["faultCode"] = str(fault_code)
        merged["snapshotPath"] = str(snapshot_path) if snapshot_path else None
        merged["stage"] = str(stage)
        return merged
    if snapshot_path:
        merged["snapshotPath"] = str(snapshot_path)
    if stage:
        merged["stage"] = str(stage)
    if fault_code:
        merged["faultCode"] = str(fault_code)
    return merged

_CONFLICT_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "starting": "启动同步中",
}


class EngineWindowConflictError(RuntimeError):
    """单机单微信窗口并发互斥冲突异常（供启动路由映射为 HTTP 409 Conflict）。"""

    def __init__(
        self,
        message: str,
        *,
        conflicting_account_id: int,
        conflicting_nickname: str,
        conflicting_status: str,
    ) -> None:
        super().__init__(message)
        self.conflicting_account_id = conflicting_account_id
        self.conflicting_nickname = conflicting_nickname
        self.conflicting_status = conflicting_status

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS game_accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nickname TEXT NOT NULL,
    account_code TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    server_name TEXT NOT NULL DEFAULT '',
    server_no TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    is_started INTEGER NOT NULL DEFAULT 0,
    sync_state TEXT NOT NULL DEFAULT 'idle',
    active_epoch TEXT NOT NULL DEFAULT 'ep-0',
    epoch_awaiting_bind INTEGER NOT NULL DEFAULT 1,
    retired_epochs_json TEXT NOT NULL DEFAULT '[]',
    engine_binding_json TEXT NOT NULL,
    event_card_prefs_json TEXT NOT NULL,
    desired_config_json TEXT NOT NULL,
    config_revision INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS desired_config_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL,
    source TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    config_json TEXT NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_config_revisions_account_rev
    ON desired_config_revisions(account_id, revision DESC);

CREATE TABLE IF NOT EXISTS runtime_snapshots (
    account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
    epoch TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    online INTEGER NOT NULL DEFAULT 0,
    limited INTEGER NOT NULL DEFAULT 0,
    stale INTEGER NOT NULL DEFAULT 0,
    run_status TEXT NOT NULL DEFAULT 'stopped',
    role_card_json TEXT NOT NULL,
    role_entities_json TEXT,
    modules_json TEXT NOT NULL,
    chat_state_json TEXT NOT NULL,
    runtime_metadata_json TEXT,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS evt_history (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    epoch TEXT NOT NULL,
    ts INTEGER NOT NULL,
    module TEXT NOT NULL,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    desc TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evt_history_account_ts_seq
    ON evt_history(account_id, ts DESC, seq DESC);

CREATE INDEX IF NOT EXISTS idx_evt_history_account_module_ts_seq
    ON evt_history(account_id, module, ts DESC, seq DESC);

CREATE TABLE IF NOT EXISTS redeem_codes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL,
    code_norm TEXT NOT NULL UNIQUE,
    note TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    global_status TEXT NOT NULL DEFAULT 'active',
    real_status TEXT NOT NULL DEFAULT 'active',
    mock_status TEXT NOT NULL DEFAULT 'active',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS redeem_code_ledger (
    code_id INTEGER NOT NULL REFERENCES redeem_codes(id) ON DELETE CASCADE,
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    domain TEXT NOT NULL DEFAULT 'real',
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (code_id, account_id, domain)
);

CREATE INDEX IF NOT EXISTS idx_redeem_ledger_account
    ON redeem_code_ledger(account_id, domain);

CREATE TABLE IF NOT EXISTS engine_capability_projections (
    engine_type TEXT PRIMARY KEY,
    capabilities_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduling_projections (
    account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
    engine_type TEXT NOT NULL,
    epoch TEXT NOT NULL,
    config_revision INTEGER NOT NULL,
    projection_version INTEGER NOT NULL,
    projection_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS real_engine_daily_ledgers (
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    day_key TEXT NOT NULL,
    guild_orders_completed INTEGER NOT NULL DEFAULT 0,
    cargo_loads_completed INTEGER NOT NULL DEFAULT 0,
    resident_orders_completed INTEGER NOT NULL DEFAULT 0,
    trials_exhausted_json TEXT NOT NULL DEFAULT '{}',
    evening_tasks_claimed INTEGER NOT NULL DEFAULT 0,
    fixed_reduction_calibrated INTEGER NOT NULL DEFAULT 0,
    fixed_reduction_secs INTEGER NOT NULL DEFAULT 0,
    reduction_profile_json TEXT NOT NULL DEFAULT '{}',
    observed_instant_items_json TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (account_id, day_key)
);

CREATE TABLE IF NOT EXISTS real_engine_runtime_state (
    account_id INTEGER PRIMARY KEY REFERENCES game_accounts(id) ON DELETE CASCADE,
    idle_chest_last_claimed_at INTEGER,
    idle_chest_next_due_at INTEGER,
    training_bubble_last_claimed_at INTEGER,
    training_bubble_next_due_at INTEGER,
    floater_last_scanned_at INTEGER,
    floater_next_due_at INTEGER,
    last_cooldown_tier TEXT NOT NULL DEFAULT '',
    next_wake_min_at INTEGER,
    next_wake_max_at INTEGER,
    next_wake_at INTEGER,
    farm_plots_json TEXT NOT NULL DEFAULT '{}',
    cooldowns_json TEXT NOT NULL DEFAULT '{}',
    updated_at INTEGER NOT NULL
);
"""


class StateStore:
    """开启 WAL 与外键级联约束的本地 SQLite 单库状态仓。"""

    def __init__(self, db_path: Path, *, clock: Callable[[], int] | None = None) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock: Callable[[], int] = clock or self._default_now_ms
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_DDL)
            # executescript commits pending transactions; re-assert foreign_keys on this handle
            conn.execute("PRAGMA foreign_keys = ON;")
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(game_accounts);").fetchall()
            }
            migrations = [
                ("sync_state", "TEXT NOT NULL DEFAULT 'idle'"),
                ("active_epoch", "TEXT NOT NULL DEFAULT 'ep-0'"),
                ("epoch_awaiting_bind", "INTEGER NOT NULL DEFAULT 1"),
                ("retired_epochs_json", "TEXT NOT NULL DEFAULT '[]'"),
            ]
            for col_name, col_ddl in migrations:
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE game_accounts ADD COLUMN {col_name} {col_ddl};"
                    )

            snapshot_cols = {
                str(row["name"]) for row in conn.execute("PRAGMA table_info(runtime_snapshots);")
            }
            if "runtime_metadata_json" not in snapshot_cols:
                conn.execute("ALTER TABLE runtime_snapshots ADD COLUMN runtime_metadata_json TEXT;")

            rc_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(redeem_codes);").fetchall()
            }
            if "real_status" not in rc_cols:
                conn.execute(
                    "ALTER TABLE redeem_codes ADD COLUMN real_status TEXT NOT NULL DEFAULT 'active';"
                )
            if "mock_status" not in rc_cols:
                conn.execute(
                    "ALTER TABLE redeem_codes ADD COLUMN mock_status TEXT NOT NULL DEFAULT 'active';"
                )

            ledger_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(redeem_code_ledger);").fetchall()
            }
            if "domain" not in ledger_cols:
                conn.executescript(
                    """
                    ALTER TABLE redeem_code_ledger RENAME TO redeem_code_ledger_legacy;
                    CREATE TABLE redeem_code_ledger (
                        code_id INTEGER NOT NULL REFERENCES redeem_codes(id) ON DELETE CASCADE,
                        account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
                        domain TEXT NOT NULL DEFAULT 'real',
                        status TEXT NOT NULL,
                        message TEXT NOT NULL DEFAULT '',
                        updated_at INTEGER NOT NULL,
                        PRIMARY KEY (code_id, account_id, domain)
                    );
                    INSERT INTO redeem_code_ledger (code_id, account_id, domain, status, message, updated_at)
                    SELECT code_id, account_id, 'real', status, message, updated_at
                    FROM redeem_code_ledger_legacy;
                    DROP TABLE redeem_code_ledger_legacy;
                    CREATE INDEX IF NOT EXISTS idx_redeem_ledger_account
                        ON redeem_code_ledger(account_id, domain);
                    """
                )
                conn.execute("PRAGMA foreign_keys = ON;")
            conn.commit()

    def get_database_health(self) -> dict[str, Any]:
        with self.connection() as conn:
            journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            foreign_keys = bool(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            table_counts = {
                "accounts": int(conn.execute("SELECT COUNT(*) FROM game_accounts;").fetchone()[0]),
                "configRevisions": int(
                    conn.execute("SELECT COUNT(*) FROM desired_config_revisions;").fetchone()[0]
                ),
                "runtimeSnapshots": int(
                    conn.execute("SELECT COUNT(*) FROM runtime_snapshots;").fetchone()[0]
                ),
                "events": int(conn.execute("SELECT COUNT(*) FROM evt_history;").fetchone()[0]),
                "redeemCodes": int(
                    conn.execute("SELECT COUNT(*) FROM redeem_codes;").fetchone()[0]
                ),
                "redeemLedgerEntries": int(
                    conn.execute("SELECT COUNT(*) FROM redeem_code_ledger;").fetchone()[0]
                ),
                "realEngineDailyLedgers": int(
                    conn.execute("SELECT COUNT(*) FROM real_engine_daily_ledgers;").fetchone()[0]
                ),
                "realEngineRuntimeStates": int(
                    conn.execute("SELECT COUNT(*) FROM real_engine_runtime_state;").fetchone()[0]
                ),
            }
        return {
            "journalMode": journal_mode,
            "foreignKeys": foreign_keys,
            "counts": table_counts,
        }

    @staticmethod
    def _default_now_ms() -> int:
        return int(time.time() * 1000)

    def _now_ms(self) -> int:
        return int(self._clock())

    @staticmethod
    def _default_role_card(server_name: str = "") -> dict[str, Any]:
        return {
            "level": 1,
            "powerText": "--",
            "diamondText": "--",
            "goldText": "--",
            "guildName": "未同步",
            "arenaRank": "--",
            "leagueRankText": "--",
            "leagueScoreText": "--",
            "leagueDanText": "--",
            "cargoRemainingText": "--",
            "worldBossText": "--",
            "guildAidTimes": 0,
            "guildOrderTimes": 0,
            "season": server_name or "S1",
            "seasonRemainingText": "待启动同步",
            "chipMineText": "暂无运行快照",
            "updatedAtText": "尚未启动",
        }

    @staticmethod
    def _derive_runtime_statuses(
        *,
        is_started: bool,
        sync_state: str = "idle",
        snap_online: Any,
        snap_status: Any,
    ) -> tuple[bool, str, str]:
        is_online = bool(snap_online) if snap_online is not None else False
        raw_status = str(snap_status) if snap_status else None
        norm_sync = str(sync_state or "idle")

        if norm_sync == "error" or raw_status == "error":
            return False, "error", "error"

        if not is_started:
            if norm_sync == "stopping" or raw_status == "stopping":
                return False, "stopping", "stopping"
            return False, "stopped", "offline"

        if norm_sync == "starting":
            return False, "starting", "starting"

        if is_online:
            runtime_status = raw_status if raw_status in ACTIVE_RUN_STATUSES else "running"
            return True, runtime_status, runtime_status

        if raw_status is None or raw_status in ("stopped", "starting"):
            return False, "starting", "starting"

        return False, "offline", "offline"

    def _runtime_metadata(self, raw: str | None, status: str) -> dict[str, Any]:
        metadata = json.loads(raw) if raw else {}
        return {
            "startupReadyAtMs": metadata.get("startupReadyAtMs") if status == "running" else None,
            "startupGraceWaiting": bool(metadata.get("startupGraceWaiting")) if status == "running" else False,
            "serverNowMs": self._now_ms(),
            "yieldReason": metadata.get("yieldReason") if status == "yielding" else None,
            "yieldSource": metadata.get("yieldSource") if status == "yielding" else None,
            "yieldForegroundApp": metadata.get("yieldForegroundApp") if status == "yielding" else None,
        }

    def _serialize_account_row(self, row: sqlite3.Row) -> dict[str, Any]:
        account_id = int(row["id"])
        account_code = str(row["account_code"] or f"local_{account_id:02d}")
        channel = str(row["channel"])
        server_name = str(row["server_name"])
        server_no = str(row["server_no"])
        sort_order = int(row["sort_order"])
        is_started = bool(row["is_started"])
        engine_binding = json.loads(row["engine_binding_json"])
        raw_card_prefs = (
            json.loads(row["event_card_prefs_json"]) if row["event_card_prefs_json"] else {}
        )
        card_prefs = sanitize_card_preferences(raw_card_prefs)
        config_revision = int(row["config_revision"])
        created_at = int(row["created_at"])
        updated_at = int(row["updated_at"])

        row_keys = row.keys()
        snap_status = row["snap_run_status"] if "snap_run_status" in row_keys else None
        snap_online = row["snap_online"] if "snap_online" in row_keys else None
        snap_role_card_raw = (
            row["snap_role_card_json"] if "snap_role_card_json" in row_keys else None
        )
        snap_epoch = str(row["snap_epoch"]) if "snap_epoch" in row_keys and row["snap_epoch"] else None
        sync_state = str(row["sync_state"]) if "sync_state" in row_keys and row["sync_state"] else "idle"
        active_epoch = (
            str(row["active_epoch"])
            if "active_epoch" in row_keys and row["active_epoch"] and str(row["active_epoch"]) != "ep-0"
            else snap_epoch
        )

        if snap_role_card_raw:
            role_card = json.loads(snap_role_card_raw)
        else:
            role_card = self._default_role_card(server_name)

        is_online, run_status, _ = self._derive_runtime_statuses(
            is_started=is_started,
            sync_state=sync_state,
            snap_online=snap_online,
            snap_status=snap_status,
        )

        return {
            "id": account_id,
            "nickname": str(row["nickname"]),
            "username": account_code,
            "accountCode": account_code,
            "channel": channel,
            "platform": channel,
            "serverName": server_name,
            "server_name": server_name,
            "serverNo": server_no,
            "server_id": server_no,
            "sortOrder": sort_order,
            "sort_order": sort_order,
            "isStarted": is_started,
            "is_started": is_started,
            "runStatus": run_status,
            **self._runtime_metadata(row["snap_runtime_metadata_json"], run_status),
            "syncing": sync_state in ("starting", "stopping"),
            "isOnline": is_online,
            "epoch": active_epoch,
            "engineBinding": engine_binding,
            "engine_binding": engine_binding,
            "cardPrefs": card_prefs,
            "configRevision": config_revision,
            "config_revision": config_revision,
            "roleCard": role_card,
            "createdAt": created_at,
            "created_at": created_at,
            "updatedAt": updated_at,
            "updated_at": updated_at,
        }

    def list_accounts(self) -> list[dict[str, Any]]:
        query = """
            SELECT
                a.*,
                s.epoch AS snap_epoch,
                s.run_status AS snap_run_status,
                s.runtime_metadata_json AS snap_runtime_metadata_json,
                s.online AS snap_online,
                s.role_card_json AS snap_role_card_json
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            ORDER BY a.sort_order ASC, a.id ASC;
        """
        with self.connection() as conn:
            rows = conn.execute(query).fetchall()
        return [self._serialize_account_row(row) for row in rows]

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        query = """
            SELECT
                a.*,
                s.epoch AS snap_epoch,
                s.run_status AS snap_run_status,
                s.runtime_metadata_json AS snap_runtime_metadata_json,
                s.online AS snap_online,
                s.role_card_json AS snap_role_card_json
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            WHERE a.id = ?;
        """
        with self.connection() as conn:
            row = conn.execute(query, (account_id,)).fetchone()
        return self._serialize_account_row(row) if row is not None else None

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
        now_ms = self._now_ms()
        config_json = json.dumps(default_desired_config, ensure_ascii=False)
        binding_json = json.dumps(engine_binding, ensure_ascii=False)
        card_prefs_json = json.dumps(sanitize_card_preferences(default_card_prefs), ensure_ascii=False)

        with self.transaction() as conn:
            if sort_order is None:
                max_order_row = conn.execute(
                    "SELECT COALESCE(MAX(sort_order), -10) FROM game_accounts;"
                ).fetchone()
                resolved_sort_order = int(max_order_row[0]) + 10
            else:
                resolved_sort_order = int(sort_order)

            cursor = conn.execute(
                """
                INSERT INTO game_accounts (
                    nickname, account_code, channel, server_name, server_no,
                    sort_order, is_started, engine_binding_json, event_card_prefs_json,
                    desired_config_json, config_revision, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, 1, ?, ?);
                """,
                (
                    nickname,
                    account_code,
                    channel,
                    server_name,
                    server_no,
                    resolved_sort_order,
                    binding_json,
                    card_prefs_json,
                    config_json,
                    now_ms,
                    now_ms,
                ),
            )
            account_id = int(cursor.lastrowid)
            if not account_code:
                generated_code = f"local_{account_id:02d}"
                conn.execute(
                    "UPDATE game_accounts SET account_code = ? WHERE id = ?;",
                    (generated_code, account_id),
                )

            conn.execute(
                """
                INSERT INTO desired_config_revisions (
                    account_id, revision, source, note, config_json, created_at
                ) VALUES (?, 1, 'init', '新建角色默认配置', ?, ?);
                """,
                (account_id, config_json, now_ms),
            )
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

        created = self.get_account(account_id)
        assert created is not None
        return created

    def save_account_desired_config(
        self,
        account_id: int,
        desired_config: dict[str, Any],
        *,
        source: str = "manual_save",
        note: str = "",
    ) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        config_json = json.dumps(desired_config, ensure_ascii=False)
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT config_revision FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            next_revision = int(row["config_revision"]) + 1
            conn.execute(
                """
                UPDATE game_accounts
                SET desired_config_json = ?, config_revision = ?, updated_at = ?
                WHERE id = ?;
                """,
                (config_json, next_revision, now_ms, account_id),
            )
            conn.execute(
                """
                INSERT INTO desired_config_revisions (
                    account_id, revision, source, note, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (account_id, next_revision, source, note, config_json, now_ms),
            )
            conn.execute(
                """
                DELETE FROM desired_config_revisions
                WHERE account_id = ?
                  AND id NOT IN (
                      SELECT id FROM desired_config_revisions
                      WHERE account_id = ?
                      ORDER BY revision DESC
                      LIMIT 20
                  );
                """,
                (account_id, account_id),
            )
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
        return self.get_account_config(account_id)

    def get_account_config(self, account_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT id, config_revision, desired_config_json, updated_at FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "accountId": int(row["id"]),
            "configRevision": int(row["config_revision"]),
            "desiredConfig": json.loads(row["desired_config_json"]),
            "updatedAt": int(row["updated_at"]),
        }

    def list_config_revisions(self, account_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            acc = conn.execute(
                "SELECT id, config_revision FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            rows = conn.execute(
                """
                SELECT revision, source, note, created_at
                FROM desired_config_revisions
                WHERE account_id = ?
                ORDER BY revision DESC;
                """,
                (account_id,),
            ).fetchall()
        return {
            "accountId": int(acc["id"]),
            "currentRevision": int(acc["config_revision"]),
            "revisions": [
                {
                    "revision": int(r["revision"]),
                    "source": str(r["source"]),
                    "note": str(r["note"]),
                    "createdAt": int(r["created_at"]),
                }
                for r in rows
            ],
        }

    def save_account_config(
        self,
        account_id: int,
        *,
        desired_config: dict[str, Any],
        source: str = "manual_save",
        note: str = "",
    ) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        config_json = json.dumps(desired_config, ensure_ascii=False)
        with self.transaction() as conn:
            acc = conn.execute(
                """
                SELECT id, config_revision, is_started, engine_binding_json
                FROM game_accounts
                WHERE id = ?;
                """,
                (account_id,),
            ).fetchone()
            if acc is None:
                return None

            next_rev = int(acc["config_revision"]) + 1
            conn.execute(
                """
                UPDATE game_accounts
                SET desired_config_json = ?, config_revision = ?, updated_at = ?
                WHERE id = ?;
                """,
                (config_json, next_rev, now_ms, account_id),
            )
            conn.execute(
                """
                INSERT INTO desired_config_revisions (
                    account_id, revision, source, note, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (account_id, next_rev, source, note, config_json, now_ms),
            )
            conn.execute(
                """
                DELETE FROM desired_config_revisions
                WHERE account_id = ?
                  AND id NOT IN (
                      SELECT id FROM desired_config_revisions
                      WHERE account_id = ?
                      ORDER BY revision DESC
                      LIMIT 20
                  );
                """,
                (account_id, account_id),
            )
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

        return {
            "accountId": account_id,
            "configRevision": next_rev,
            "desiredConfig": json.loads(config_json),
            "updatedAt": now_ms,
            "isStarted": bool(acc["is_started"]),
            "engineBinding": json.loads(acc["engine_binding_json"]),
        }

    def get_config_revision_detail(
        self, account_id: int, revision: int
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, revision, source, note, config_json, created_at
                FROM desired_config_revisions
                WHERE account_id = ? AND revision = ?;
                """,
                (account_id, revision),
            ).fetchone()
        if row is None:
            return None
        return {
            "accountId": int(row["account_id"]),
            "revision": int(row["revision"]),
            "source": str(row["source"]),
            "note": str(row["note"]),
            "desiredConfig": json.loads(row["config_json"]),
            "createdAt": int(row["created_at"]),
        }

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
        now_ms = self._now_ms()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM game_accounts WHERE id = ?;", (account_id,)
            ).fetchone()
            if existing is None:
                return None

            assignments: list[str] = ["updated_at = ?"]
            params: list[Any] = [now_ms]

            if nickname is not None:
                assignments.append("nickname = ?")
                params.append(nickname)
            if channel is not None:
                assignments.append("channel = ?")
                params.append(channel)
            if server_name is not None:
                assignments.append("server_name = ?")
                params.append(server_name)
            if server_no is not None:
                assignments.append("server_no = ?")
                params.append(server_no)
            if account_code is not None:
                assignments.append("account_code = ?")
                params.append(account_code or f"local_{account_id:02d}")
            if sort_order is not None:
                assignments.append("sort_order = ?")
                params.append(int(sort_order))
            if engine_binding is not None:
                assignments.append("engine_binding_json = ?")
                params.append(json.dumps(engine_binding, ensure_ascii=False))

            params.append(account_id)
            conn.execute(
                f"UPDATE game_accounts SET {', '.join(assignments)} WHERE id = ?;",
                params,
            )
            if engine_binding is not None:
                self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

        return self.get_account(account_id)

    def reorder_accounts(self, ordered_ids: list[int]) -> list[dict[str, Any]]:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            all_rows = conn.execute(
                "SELECT id FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            existing_ids = [int(r["id"]) for r in all_rows]
            existing_set = set(existing_ids)

            unknown = [aid for aid in ordered_ids if aid not in existing_set]
            if unknown:
                raise ValueError(f"包含不存在的角色档案 ID: {unknown}")

            seen: set[int] = set()
            final_order: list[int] = []
            for aid in ordered_ids:
                if aid not in seen:
                    seen.add(aid)
                    final_order.append(aid)
            for aid in existing_ids:
                if aid not in seen:
                    seen.add(aid)
                    final_order.append(aid)

            for idx, aid in enumerate(final_order):
                conn.execute(
                    "UPDATE game_accounts SET sort_order = ?, updated_at = ? WHERE id = ?;",
                    (idx * 10, now_ms, aid),
                )

        return self.list_accounts()

    def get_player_records(self, account_ids: list[int]) -> list[dict[str, Any]]:
        if not account_ids:
            return []
        placeholders = ",".join("?" for _ in account_ids)
        query = f"""
            SELECT
                a.id,
                a.nickname,
                a.server_name,
                a.server_no,
                a.is_started,
                a.sync_state,
                a.active_epoch,
                s.epoch AS snap_epoch,
                s.revision AS snap_revision,
                s.online AS snap_online,
                s.run_status AS snap_run_status,
                s.runtime_metadata_json AS snap_runtime_metadata_json,
                s.role_card_json AS snap_role_card_json,
                s.role_entities_json AS snap_role_entities_json,
                s.updated_at AS snap_updated_at
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            WHERE a.id IN ({placeholders});
        """
        with self.connection() as conn:
            rows = conn.execute(query, account_ids).fetchall()

        row_by_id = {int(r["id"]): r for r in rows}
        results: list[dict[str, Any]] = []
        for aid in account_ids:
            row = row_by_id.get(aid)
            if row is None:
                continue
            is_started = bool(row["is_started"])
            sync_state = str(row["sync_state"] or "idle")
            is_online, runtime_status, outer_status = self._derive_runtime_statuses(
                is_started=is_started,
                sync_state=sync_state,
                snap_online=row["snap_online"],
                snap_status=row["snap_run_status"],
            )
            role_card = (
                json.loads(row["snap_role_card_json"])
                if row["snap_role_card_json"]
                else self._default_role_card(str(row["server_name"]))
            )
            role_entities = (
                json.loads(row["snap_role_entities_json"])
                if row["snap_role_entities_json"]
                else None
            )
            resolved_epoch = (
                str(row["snap_epoch"])
                if row["snap_epoch"]
                else (
                    str(row["active_epoch"])
                    if row["active_epoch"] and str(row["active_epoch"]) != "ep-0"
                    else None
                )
            )

            results.append(
                {
                    "id": aid,
                    "isStarted": is_started,
                    "isOnline": is_online,
                    "status": outer_status,
                    "runtime": {
                        "status": runtime_status,
                        **self._runtime_metadata(row["snap_runtime_metadata_json"], runtime_status),
                        "syncing": sync_state in ("starting", "stopping"),
                        "epoch": resolved_epoch,
                        "revision": int(row["snap_revision"]) if row["snap_revision"] is not None else 0,
                        "updatedAt": int(row["snap_updated_at"]) if row["snap_updated_at"] is not None else None,
                    },
                    "record": {
                        "isOnline": is_online,
                        "player": {
                            "nickname": str(row["nickname"]),
                            "nickName": str(row["nickname"]),
                        },
                        "roleCard": role_card,
                        "roleEntities": role_entities,
                    },
                }
            )
        return results

    @staticmethod
    def _append_retired_epoch(raw_json: str | None, old_epoch: str | None) -> str:
        try:
            items = list(json.loads(raw_json or "[]"))
        except Exception:
            items = []
        cleaned = [str(x) for x in items if x and str(x) != "ep-0"]
        if old_epoch and old_epoch != "ep-0" and old_epoch not in cleaned:
            cleaned.append(old_epoch)
        if len(cleaned) > 64:
            cleaned = cleaned[-64:]
        return json.dumps(cleaned, ensure_ascii=False)

    def _verify_or_bind_epoch_in_tx(
        self,
        conn: sqlite3.Connection,
        account_id: int,
        incoming_epoch: str,
        *,
        allow_bind: bool = False,
    ) -> bool:
        acc = conn.execute(
            """
            SELECT active_epoch, epoch_awaiting_bind, retired_epochs_json
            FROM game_accounts
            WHERE id = ?;
            """,
            (account_id,),
        ).fetchone()
        if acc is None:
            return False

        clean_incoming = str(incoming_epoch or "").strip()
        if not clean_incoming:
            return False

        active_ep = str(acc["active_epoch"] or "ep-0")
        awaiting_bind = bool(acc["epoch_awaiting_bind"])
        try:
            retired_set = set(json.loads(acc["retired_epochs_json"] or "[]"))
        except Exception:
            retired_set = set()

        if clean_incoming in retired_set:
            return False

        if clean_incoming == active_ep and not awaiting_bind:
            return True

        if clean_incoming == active_ep and awaiting_bind and active_ep != "ep-0":
            conn.execute(
                "UPDATE game_accounts SET epoch_awaiting_bind = 0 WHERE id = ?;",
                (account_id,),
            )
            return True

        if allow_bind and awaiting_bind and clean_incoming != "ep-0":
            next_retired = self._append_retired_epoch(
                acc["retired_epochs_json"],
                active_ep if active_ep != clean_incoming else None,
            )
            conn.execute(
                """
                UPDATE game_accounts
                SET active_epoch = ?, epoch_awaiting_bind = 0, retired_epochs_json = ?
                WHERE id = ?;
                """,
                (clean_incoming, next_retired, account_id),
            )
            return True

        return False

    def activate_account_epoch(self, account_id: int, epoch: str) -> bool:
        """由执行引擎启动新会话时注册权威活跃代际 active_epoch，淘汰上一代际。"""
        clean_ep = str(epoch or "").strip()
        if not clean_ep or clean_ep == "ep-0":
            return False
        now_ms = self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return False
            prev_ep = str(acc["active_epoch"] or "ep-0")
            try:
                retired_set = set(json.loads(acc["retired_epochs_json"] or "[]"))
            except Exception:
                retired_set = set()
            if clean_ep in retired_set:
                return False
            next_retired = self._append_retired_epoch(
                acc["retired_epochs_json"],
                prev_ep if prev_ep != clean_ep else None,
            )
            conn.execute(
                """
                UPDATE game_accounts
                SET active_epoch = ?, epoch_awaiting_bind = 0, retired_epochs_json = ?, updated_at = ?
                WHERE id = ?;
                """,
                (clean_ep, next_retired, now_ms, account_id),
            )
        return True

    def begin_account_start(self, account_id: int) -> dict[str, Any] | None:
        """两阶段启动第一阶段：原子校验单微信窗口互斥并持久化 is_started=1 与 starting 过渡同步态。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT id, active_epoch, retired_epochs_json, engine_binding_json
                FROM game_accounts
                WHERE id = ?;
                """,
                (account_id,),
            ).fetchone()
            if row is None:
                return None

            try:
                target_binding = json.loads(row["engine_binding_json"] or "{}")
            except Exception:
                target_binding = {}
            target_engine_type = str(target_binding.get("engineType", "mock"))

            if target_engine_type == "wechat_vision":
                active_others = conn.execute(
                    """
                    SELECT
                        a.id,
                        a.nickname,
                        a.sync_state,
                        a.engine_binding_json,
                        s.online AS snap_online,
                        s.run_status AS snap_run_status
                    FROM game_accounts a
                    LEFT JOIN runtime_snapshots s ON s.account_id = a.id
                    WHERE a.id != ? AND a.is_started = 1;
                    """,
                    (account_id,),
                ).fetchall()
                for other in active_others:
                    try:
                        other_binding = json.loads(other["engine_binding_json"] or "{}")
                    except Exception:
                        other_binding = {}
                    if str(other_binding.get("engineType", "mock")) != "wechat_vision":
                        continue
                    _, other_status, _ = self._derive_runtime_statuses(
                        is_started=True,
                        sync_state=str(other["sync_state"] or "idle"),
                        snap_online=other["snap_online"],
                        snap_status=other["snap_run_status"],
                    )
                    if other_status == "error":
                        continue
                    other_id = int(other["id"])
                    other_name = str(other["nickname"])
                    status_label = _CONFLICT_STATUS_LABELS.get(other_status, other_status)
                    raise EngineWindowConflictError(
                        f"单机单微信窗口互斥：真实视觉引擎当前已被角色「{other_name}」(#{other_id}，状态：{status_label})占用，请先停止该角色后再启动。",
                        conflicting_account_id=other_id,
                        conflicting_nickname=other_name,
                        conflicting_status=other_status,
                    )

            prev_ep = str(row["active_epoch"] or "ep-0")
            next_retired = self._append_retired_epoch(row["retired_epochs_json"], prev_ep)
            conn.execute(
                """
                UPDATE game_accounts
                SET is_started = 1,
                    sync_state = 'starting',
                    epoch_awaiting_bind = 1,
                    retired_epochs_json = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (next_retired, now_ms, account_id),
            )
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET online = 0, run_status = 'starting', runtime_metadata_json = NULL
                WHERE account_id = ?;
                """,
                (account_id,),
            )
        return self.get_account(account_id)

    def complete_account_start_sync(self, account_id: int) -> None:
        """当引擎 start 协程返回且尚未报错时，结束 starting 过渡态恢复 idle。"""
        with self.transaction() as conn:
            conn.execute(
                "UPDATE game_accounts SET sync_state = 'idle' WHERE id = ? AND sync_state = 'starting';",
                (account_id,),
            )

    def begin_account_stop(self, account_id: int) -> dict[str, Any] | None:
        """两阶段停止第一阶段：原子持久化 is_started=0 与 stopping 过渡同步态。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM game_accounts WHERE id = ?;", (account_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE game_accounts
                SET is_started = 0, sync_state = 'stopping', epoch_awaiting_bind = 0, updated_at = ?
                WHERE id = ?;
                """,
                (now_ms, account_id),
            )
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET online = 0, run_status = 'stopping', runtime_metadata_json = NULL
                WHERE account_id = ?;
                """,
                (account_id,),
            )
        return self.get_account(account_id)

    def complete_account_stop_sync(self, account_id: int) -> dict[str, Any] | None:
        """两阶段停止第二阶段收尾：将 stopping 过渡同步态收敛为 stopped。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM game_accounts WHERE id = ?;", (account_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                UPDATE game_accounts
                SET sync_state = 'idle', updated_at = ?
                WHERE id = ? AND sync_state = 'stopping';
                """,
                (now_ms, account_id),
            )
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET online = 0, run_status = 'stopped', runtime_metadata_json = NULL
                WHERE account_id = ? AND run_status = 'stopping';
                """,
                (account_id,),
            )
        return self.get_account(account_id)

    def mark_account_transition_error(self, account_id: int, error_message: str) -> None:
        """后台启停任务异常时将状态收敛为 error 并写入错误事件。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return
            ep = str(acc["active_epoch"] or "ep-0")
            if ep == "ep-0":
                ep = f"err-{account_id}-{now_ms}"
            conn.execute(
                """
                UPDATE game_accounts
                SET sync_state = 'error', active_epoch = ?, epoch_awaiting_bind = 0, updated_at = ?
                WHERE id = ?;
                """,
                (ep, now_ms, account_id),
            )
            cur = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur["revision"]) + 1) if cur is not None else 1
            if cur is None:
                role_card_json = json.dumps(
                    self._default_role_card(str(acc["server_name"])), ensure_ascii=False
                )
                conn.execute(
                    """
                    INSERT INTO runtime_snapshots (
                        account_id, epoch, revision, online, limited, stale, run_status,
                        role_card_json, role_entities_json, modules_json, chat_state_json, updated_at
                    ) VALUES (?, ?, ?, 0, 0, 0, 'error', ?, NULL, '{}', '{}', ?);
                    """,
                    (account_id, ep, next_rev, role_card_json, now_ms),
                )
            else:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'error', runtime_metadata_json = NULL, revision = ?, updated_at = ?
                    WHERE account_id = ?;
                    """,
                    (next_rev, now_ms, account_id),
                )
            payload_json = json.dumps(
                {"waitReason": "", "errorReason": error_message, "kv": [], "gains": [], "meta": {}},
                ensure_ascii=False,
            )
            cur_evt = conn.execute(
                """
                INSERT INTO evt_history (
                    event_id, account_id, epoch, ts, module, status, title, desc, payload_json
                ) VALUES ('pending', ?, ?, ?, '登录与连接', 'error', '执行引擎启停过渡异常', ?, ?);
                """,
                (account_id, ep, now_ms, error_message, payload_json),
            )
            evt_seq = int(cur_evt.lastrowid)
            conn.execute(
                "UPDATE evt_history SET event_id = ? WHERE seq = ?;",
                (f"evt-{evt_seq}", evt_seq),
            )

    def set_account_started(self, account_id: int, is_started: bool) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id, active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            if is_started:
                prev_ep = str(row["active_epoch"] or "ep-0")
                next_retired = self._append_retired_epoch(row["retired_epochs_json"], prev_ep)
                conn.execute(
                    """
                    UPDATE game_accounts
                    SET is_started = 1,
                        sync_state = 'starting',
                        epoch_awaiting_bind = 1,
                        retired_epochs_json = ?,
                        updated_at = ?
                    WHERE id = ?;
                    """,
                    (next_retired, now_ms, account_id),
                )
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'starting', runtime_metadata_json = NULL
                    WHERE account_id = ?;
                    """,
                    (account_id,),
                )
            else:
                conn.execute(
                    """
                    UPDATE game_accounts
                    SET is_started = 0, sync_state = 'idle', epoch_awaiting_bind = 0, updated_at = ?
                    WHERE id = ?;
                    """,
                    (now_ms, account_id),
                )
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'stopped', runtime_metadata_json = NULL
                    WHERE account_id = ?;
                    """,
                    (account_id,),
                )
                conn.execute(
                    "DELETE FROM scheduling_projections WHERE account_id = ?;",
                    (account_id,),
                )
        return self.get_account(account_id)

    def delete_account(self, account_id: int) -> bool:
        """在单个开启外键约束的数据库事务内原子级联硬删除角色档案及全部子表记录。"""
        with self.transaction() as conn:
            fk_enabled = bool(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            if not fk_enabled:
                raise RuntimeError("SQLite PRAGMA foreign_keys 未开启，拒绝执行删除")
            cursor = conn.execute("DELETE FROM game_accounts WHERE id = ?;", (account_id,))
            return cursor.rowcount > 0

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
    ) -> int:
        ts_ms = updated_at if updated_at is not None else self._now_ms()
        step_delta = max(1, int(revision_delta))
        with self.transaction() as conn:
            if not self._verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=True
            ):
                return 0
            if online or run_status in ACTIVE_RUN_STATUSES:
                conn.execute(
                    "UPDATE game_accounts SET sync_state = 'idle' WHERE id = ? AND sync_state IN ('starting', 'error');",
                    (account_id,),
                )
            cur_row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur_row["revision"]) + step_delta) if cur_row is not None else step_delta
            conn.execute(
                """
                INSERT INTO runtime_snapshots (
                    account_id, epoch, revision, online, limited, stale, run_status,
                    role_card_json, role_entities_json, modules_json, chat_state_json, runtime_metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    epoch = excluded.epoch,
                    revision = excluded.revision,
                    online = excluded.online,
                    limited = excluded.limited,
                    stale = excluded.stale,
                    run_status = excluded.run_status,
                    role_card_json = excluded.role_card_json,
                    role_entities_json = excluded.role_entities_json,
                    modules_json = excluded.modules_json,
                    chat_state_json = excluded.chat_state_json,
                    runtime_metadata_json = excluded.runtime_metadata_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    account_id,
                    epoch,
                    next_rev,
                    1 if online else 0,
                    1 if limited else 0,
                    1 if stale else 0,
                    run_status,
                    json.dumps(role_card, ensure_ascii=False),
                    json.dumps(role_entities, ensure_ascii=False)
                    if role_entities is not None
                    else None,
                    json.dumps(modules, ensure_ascii=False),
                    json.dumps(chat_state, ensure_ascii=False),
                    json.dumps(runtime_metadata, ensure_ascii=False) if runtime_metadata else None,
                    ts_ms,
                ),
            )
        return next_rev

    def get_runtime_snapshot(self, account_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            acc = conn.execute(
                "SELECT id, server_name FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            row = conn.execute(
                "SELECT * FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
        if row is None:
            return {
                "accountId": account_id,
                "epoch": "ep-0",
                "revision": 0,
                "online": False,
                "limited": False,
                "stale": False,
                "runStatus": "stopped",
                **self._runtime_metadata(None, "stopped"),
                "roleCard": self._default_role_card(str(acc["server_name"])),
                "roleEntities": None,
                "modules": {},
                "chatState": {},
                "updatedAt": 0,
            }
        return {
            "accountId": int(row["account_id"]),
            "epoch": str(row["epoch"]),
            "revision": int(row["revision"]),
            "online": bool(row["online"]),
            "limited": bool(row["limited"]),
            "stale": bool(row["stale"]),
            "runStatus": str(row["run_status"]),
            **self._runtime_metadata(row["runtime_metadata_json"], str(row["run_status"])),
            "roleCard": json.loads(row["role_card_json"]),
            "roleEntities": (
                json.loads(row["role_entities_json"]) if row["role_entities_json"] else None
            ),
            "modules": json.loads(row["modules_json"]),
            "chatState": json.loads(row["chat_state_json"]),
            "updatedAt": int(row["updated_at"]),
        }

    def get_account_card_prefs(self, account_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT event_card_prefs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
        if row is None:
            return None
        raw = json.loads(row["event_card_prefs_json"]) if row["event_card_prefs_json"] else {}
        return sanitize_card_preferences(raw)

    def save_account_card_prefs(
        self, account_id: int, raw_prefs: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        cleaned = sanitize_card_preferences(raw_prefs)
        prefs_json = json.dumps(cleaned, ensure_ascii=False)
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if existing is None:
                return None
            conn.execute(
                "UPDATE game_accounts SET event_card_prefs_json = ?, updated_at = ? WHERE id = ?;",
                (prefs_json, now_ms, account_id),
            )
        return cleaned

    def reset_runtime_snapshot_for_rebind(self, account_id: int, *, new_epoch: str) -> int | None:
        """切换引擎类型时停止旧运行态、复位 is_started=0、分配新 epoch 并彻底净空旧引擎残留快照与事件流。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            prev_ep = str(acc["active_epoch"] or "ep-0")
            next_retired = self._append_retired_epoch(
                acc["retired_epochs_json"],
                prev_ep if prev_ep != new_epoch else None,
            )
            conn.execute(
                """
                UPDATE game_accounts
                SET is_started = 0,
                    sync_state = 'idle',
                    active_epoch = ?,
                    epoch_awaiting_bind = 0,
                    retired_epochs_json = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (new_epoch, next_retired, now_ms, account_id),
            )
            # 清理旧引擎残留事件与活动排产投影，避免切换引擎后混入旧会话残留数据
            conn.execute("DELETE FROM evt_history WHERE account_id = ?;", (account_id,))
            conn.execute("DELETE FROM scheduling_projections WHERE account_id = ?;", (account_id,))
            cur = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur["revision"]) + 1) if cur is not None else 1
            run_st = "stopped"
            role_card_json = json.dumps(
                self._default_role_card(str(acc["server_name"])), ensure_ascii=False
            )
            conn.execute(
                """
                INSERT INTO runtime_snapshots (
                    account_id, epoch, revision, online, limited, stale, run_status,
                    role_card_json, role_entities_json, modules_json, chat_state_json, updated_at
                ) VALUES (?, ?, ?, 0, 0, 0, ?, ?, NULL, '{}', '{}', ?)
                ON CONFLICT(account_id) DO UPDATE SET
                    epoch = excluded.epoch,
                    revision = excluded.revision,
                    online = 0,
                    limited = 0,
                    stale = 0,
                    run_status = excluded.run_status,
                    role_card_json = excluded.role_card_json,
                    role_entities_json = NULL,
                    modules_json = '{}',
                    chat_state_json = '{}',
                    runtime_metadata_json = NULL,
                    updated_at = excluded.updated_at;
                """,
                (account_id, new_epoch, next_rev, run_st, role_card_json, now_ms),
            )
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
        return next_rev

    def freeze_runtime_snapshot(self, account_id: int) -> int | None:
        """冻结最后一份运行快照（online=0, run_status='stopped'），完整保留快照载荷与最后时间戳。"""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            next_rev = int(row["revision"]) + 1
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET online = 0, run_status = 'stopped', runtime_metadata_json = NULL, revision = ?
                WHERE account_id = ?;
                """,
                (next_rev, account_id),
            )
            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;",
                (account_id,),
            )
            return next_rev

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
        """原子安全熔断：单事务复位 is_started=0、置 run_status='error'、完整保留停机前最后快照与模块数据、
        清理活动排产投影并追加携带 errorReason 与 meta.snapshotPath 的 error 级别聚合事件。"""
        now_ms = int(ts) if ts is not None else self._now_ms()
        clean_reason = str(reason or "触发安全熔断保护性停机").strip() or "触发安全熔断保护性停机"
        clean_epoch = str(epoch or "").strip()

        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None

            resolved_epoch = clean_epoch or str(acc["active_epoch"] or "ep-0")
            if resolved_epoch == "ep-0":
                resolved_epoch = f"err-{account_id}-{now_ms}"
            elif clean_epoch and not self._verify_or_bind_epoch_in_tx(
                conn, account_id, resolved_epoch, allow_bind=True
            ):
                return None

            conn.execute(
                """
                UPDATE game_accounts
                SET is_started = 0,
                    sync_state = 'error',
                    active_epoch = ?,
                    epoch_awaiting_bind = 0,
                    updated_at = ?
                WHERE id = ?;
                """,
                (resolved_epoch, now_ms, account_id),
            )

            cur = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur["revision"]) + 1) if cur is not None else 1
            if cur is None:
                role_card_json = json.dumps(
                    self._default_role_card(str(acc["server_name"])), ensure_ascii=False
                )
                conn.execute(
                    """
                    INSERT INTO runtime_snapshots (
                        account_id, epoch, revision, online, limited, stale, run_status,
                        role_card_json, role_entities_json, modules_json, chat_state_json, updated_at
                    ) VALUES (?, ?, ?, 0, 0, 0, 'error', ?, NULL, '{}', '{}', ?);
                    """,
                    (account_id, resolved_epoch, next_rev, role_card_json, now_ms),
                )
            else:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'error', runtime_metadata_json = NULL, revision = ?
                    WHERE account_id = ?;
                    """,
                    (next_rev, account_id),
                )

            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;",
                (account_id,),
            )

            event_meta = merge_circuit_breaker_meta(
                meta,
                fault_code=fault_code,
                snapshot_path=snapshot_path,
                stage=stage,
                omit_empty=True,
            )

            payload_json = json.dumps(
                {
                    "waitReason": "",
                    "errorReason": clean_reason,
                    "kv": [],
                    "gains": [],
                    "meta": event_meta,
                },
                ensure_ascii=False,
            )
            cur_evt = conn.execute(
                """
                INSERT INTO evt_history (
                    event_id, account_id, epoch, ts, module, status, title, desc, payload_json
                ) VALUES ('pending', ?, ?, ?, ?, 'error', ?, ?, ?);
                """,
                (
                    account_id,
                    resolved_epoch,
                    now_ms,
                    str(module or "登录与连接"),
                    str(title or "触发安全熔断，已保护性停机"),
                    clean_reason,
                    payload_json,
                ),
            )
            evt_seq = int(cur_evt.lastrowid)
            conn.execute(
                "UPDATE evt_history SET event_id = ? WHERE seq = ?;",
                (f"evt-{evt_seq}", evt_seq),
            )
            max_ts_row = conn.execute(
                "SELECT MAX(ts) AS max_ts FROM evt_history WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            max_ts = int(max_ts_row["max_ts"]) if max_ts_row and max_ts_row["max_ts"] else now_ms
            self._prune_account_events_in_tx(conn, account_id, max_ts - 72 * 3600 * 1000)

        return {
            "accountId": account_id,
            "epoch": resolved_epoch,
            "revision": next_rev,
            "eventSeq": evt_seq,
        }

    @staticmethod
    def _prune_account_events_in_tx(
        conn: sqlite3.Connection, account_id: int, cutoff_ts: int
    ) -> None:
        conn.execute(
            "DELETE FROM evt_history WHERE account_id = ? AND ts < ?;",
            (account_id, cutoff_ts),
        )
        boundary = conn.execute(
            """
            SELECT ts, seq FROM evt_history
            WHERE account_id = ?
            ORDER BY ts DESC, seq DESC
            LIMIT 1 OFFSET 9999;
            """,
            (account_id,),
        ).fetchone()
        if boundary is not None:
            b_ts = int(boundary["ts"])
            b_seq = int(boundary["seq"])
            conn.execute(
                """
                DELETE FROM evt_history
                WHERE account_id = ?
                  AND (ts < ? OR (ts = ? AND seq < ?));
                """,
                (account_id, b_ts, b_ts, b_seq),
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
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT id, active_epoch FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None

            max_ts_row = conn.execute(
                "SELECT MAX(ts) AS max_ts FROM evt_history WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            max_evt_ts = (
                int(max_ts_row["max_ts"])
                if max_ts_row and max_ts_row["max_ts"] is not None
                else 0
            )
            anchor_now_ms = max(max_evt_ts, self._now_ms())
            gc_cutoff_ts = anchor_now_ms - (72 * 3600 * 1000)
            window_cutoff_ts = anchor_now_ms - (24 * 3600 * 1000)

            # 1. 状态仓存储层保持 72h / 10,000 条惰性 GC 裁剪不变
            self._prune_account_events_in_tx(conn, account_id, gc_cutoff_ts)

            snap_row = conn.execute(
                "SELECT epoch FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            retained_latest_row = conn.execute(
                """
                SELECT epoch, ts, seq FROM evt_history
                WHERE account_id = ?
                ORDER BY ts DESC, seq DESC
                LIMIT 1;
                """,
                (account_id,),
            ).fetchone()
            retained_oldest_row = conn.execute(
                """
                SELECT ts, seq FROM evt_history
                WHERE account_id = ?
                ORDER BY ts ASC, seq ASC
                LIMIT 1;
                """,
                (account_id,),
            ).fetchone()

            # 2. 抽屉展示层（首屏、游标回翻与模块计数）统一限制在近 24 小时展示窗口内
            window_latest_row = conn.execute(
                """
                SELECT epoch, ts, seq FROM evt_history
                WHERE account_id = ? AND ts >= ?
                ORDER BY ts DESC, seq DESC
                LIMIT 1;
                """,
                (account_id, window_cutoff_ts),
            ).fetchone()
            window_oldest_row = conn.execute(
                """
                SELECT ts, seq FROM evt_history
                WHERE account_id = ? AND ts >= ?
                ORDER BY ts ASC, seq ASC
                LIMIT 1;
                """,
                (account_id, window_cutoff_ts),
            ).fetchone()

            acc_active_ep = str(acc["active_epoch"] or "ep-0")
            active_epoch = (
                str(snap_row["epoch"])
                if snap_row is not None
                else (
                    acc_active_ep
                    if acc_active_ep != "ep-0"
                    else (
                        str(retained_latest_row["epoch"])
                        if retained_latest_row is not None
                        else "ep-0"
                    )
                )
            )

            cursor_ts: int | None = None
            cursor_seq: int | None = None
            if cursor:
                parts = cursor.split(":")
                if len(parts) < 4 or parts[0] != "v2":
                    raise LookupError("非法的 v2 事件游标格式")
                try:
                    cur_seq = int(parts[-1])
                    cur_ts = int(parts[-2])
                    cur_epoch = ":".join(parts[1:-2])
                except ValueError as exc:
                    raise LookupError("非法的 v2 事件游标数值") from exc

                if cur_epoch != active_epoch:
                    raise LookupError("事件游标所属 epoch 已失效")
                if cur_ts < window_cutoff_ts:
                    raise LookupError("事件游标已超出近 24 小时展示窗口")

                anchor = conn.execute(
                    "SELECT seq FROM evt_history WHERE account_id = ? AND seq = ? AND ts = ? AND ts >= ?;",
                    (account_id, cur_seq, cur_ts, window_cutoff_ts),
                ).fetchone()
                if anchor is None:
                    raise LookupError("事件游标指向的历史记录已被清理或不存在")

                cursor_ts = cur_ts
                cursor_seq = cur_seq

            where_clauses = ["account_id = ?", "ts >= ?"]
            params: list[Any] = [account_id, window_cutoff_ts]
            if module:
                where_clauses.append("module = ?")
                params.append(module)

            if cursor_ts is not None and cursor_seq is not None:
                if direction == "newer":
                    where_clauses.append("(ts > ? OR (ts = ? AND seq > ?))")
                    params.extend([cursor_ts, cursor_ts, cursor_seq])
                else:
                    where_clauses.append("(ts < ? OR (ts = ? AND seq < ?))")
                    params.extend([cursor_ts, cursor_ts, cursor_seq])

            order_sql = "ASC" if direction == "newer" else "DESC"
            fetch_limit = max(1, min(int(limit), 500))
            rows = conn.execute(
                f"""
                SELECT seq, event_id, epoch, ts, module, status, title, desc, payload_json
                FROM evt_history
                WHERE {' AND '.join(where_clauses)}
                ORDER BY ts {order_sql}, seq {order_sql}
                LIMIT ?;
                """,
                [*params, fetch_limit + 1],
            ).fetchall()

            has_more = len(rows) > fetch_limit
            page_rows = rows[:fetch_limit]
            if direction == "newer":
                page_rows = list(reversed(page_rows))

            module_counts_rows = conn.execute(
                """
                SELECT module, COUNT(*) AS cnt
                FROM evt_history
                WHERE account_id = ? AND ts >= ?
                GROUP BY module
                ORDER BY cnt DESC, module ASC;
                """,
                (account_id, window_cutoff_ts),
            ).fetchall()

        events: list[dict[str, Any]] = []
        for r in page_rows:
            payload = json.loads(r["payload_json"])
            events.append(
                {
                    "id": str(r["event_id"]),
                    "seq": int(r["seq"]),
                    "epoch": str(r["epoch"]),
                    "ts": int(r["ts"]),
                    "module": str(r["module"]),
                    "status": str(r["status"]),
                    "title": str(r["title"]),
                    "desc": str(r["desc"]),
                    "waitReason": payload.get("waitReason", ""),
                    "errorReason": payload.get("errorReason", ""),
                    "kv": payload.get("kv", []),
                    "gains": payload.get("gains", []),
                    "meta": payload.get("meta", {}),
                }
            )

        next_cursor: str | None = None
        if page_rows:
            tail = page_rows[0] if direction == "newer" else page_rows[-1]
            next_cursor = f"v2:{active_epoch}:{int(tail['ts'])}:{int(tail['seq'])}"
        elif direction == "newer" and cursor:
            next_cursor = cursor

        live_cursor: str | None = None
        if window_latest_row is not None:
            live_cursor = f"v2:{active_epoch}:{int(window_latest_row['ts'])}:{int(window_latest_row['seq'])}"

        available_from_ts = int(window_oldest_row["ts"]) if window_oldest_row is not None else None
        retained_oldest_ts = (
            int(retained_oldest_row["ts"]) if retained_oldest_row is not None else None
        )
        retained_latest_ts = (
            int(retained_latest_row["ts"]) if retained_latest_row is not None else None
        )

        return {
            "success": True,
            "protocol": 2,
            "epoch": active_epoch,
            "events": events,
            "nextCursor": next_cursor,
            "liveCursor": live_cursor,
            "hasMore": has_more,
            "availableFrom": available_from_ts,
            "retainedFrom": retained_oldest_ts,
            "retainedTo": retained_latest_ts,
            "modules": [
                {"module": str(m["module"]), "count": int(m["cnt"])} for m in module_counts_rows
            ],
        }

    def update_chat_state(
        self,
        account_id: int,
        *,
        epoch: str,
        chat_state: dict[str, Any],
        updated_at: int | None = None,
    ) -> int:
        ts_ms = updated_at if updated_at is not None else self._now_ms()
        with self.transaction() as conn:
            if not self._verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=False
            ):
                return 0
            row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return 0
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET epoch = ?, chat_state_json = ?, updated_at = ?
                WHERE account_id = ?;
                """,
                (epoch, json.dumps(chat_state, ensure_ascii=False), ts_ms, account_id),
            )
            return int(row["revision"])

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
        with self.transaction() as conn:
            if not self._verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=False
            ):
                return 0
            cursor = conn.execute(
                """
                INSERT INTO evt_history (
                    event_id, account_id, epoch, ts, module, status, title, desc, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    event_id or "pending",
                    account_id,
                    epoch,
                    ts,
                    module,
                    status,
                    title,
                    desc,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            seq = int(cursor.lastrowid)
            if not event_id:
                conn.execute(
                    "UPDATE evt_history SET event_id = ? WHERE seq = ?;",
                    (f"evt-{seq}", seq),
                )
            max_ts_row = conn.execute(
                "SELECT MAX(ts) AS max_ts FROM evt_history WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            anchor_ts = int(max_ts_row["max_ts"]) if max_ts_row and max_ts_row["max_ts"] is not None else ts
            self._prune_account_events_in_tx(conn, account_id, anchor_ts - (72 * 3600 * 1000))
        return seq

    def insert_events_batch(
        self,
        account_id: int,
        events: list[dict[str, Any]],
    ) -> list[int]:
        """单事务批量写入结构化事件并执行一次 72h / 10,000 条惰性 GC。"""
        if not events:
            return []
        seqs: list[int] = []
        with self.transaction() as conn:
            for item in events:
                item_epoch = str(item["epoch"])
                if not self._verify_or_bind_epoch_in_tx(
                    conn, account_id, item_epoch, allow_bind=False
                ):
                    continue
                raw_eid = item.get("event_id")
                payload_json = json.dumps(item.get("payload", {}), ensure_ascii=False)
                cursor = conn.execute(
                    """
                    INSERT INTO evt_history (
                        event_id, account_id, epoch, ts, module, status, title, desc, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        raw_eid or "pending",
                        account_id,
                        item_epoch,
                        int(item["ts"]),
                        str(item["module"]),
                        str(item.get("status", "info")),
                        str(item["title"]),
                        str(item.get("desc", "")),
                        payload_json,
                    ),
                )
                seq = int(cursor.lastrowid)
                if not raw_eid:
                    conn.execute(
                        "UPDATE evt_history SET event_id = ? WHERE seq = ?;",
                        (f"evt-{seq}", seq),
                    )
                seqs.append(seq)
            if not seqs:
                return []
            max_ts_row = conn.execute(
                "SELECT MAX(ts) AS max_ts FROM evt_history WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            anchor_ts = (
                int(max_ts_row["max_ts"])
                if max_ts_row and max_ts_row["max_ts"] is not None
                else max(int(item["ts"]) for item in events)
            )
            self._prune_account_events_in_tx(conn, account_id, anchor_ts - (72 * 3600 * 1000))
        return seqs

    @staticmethod
    def _is_auto_redeem_enabled(desired_config_json: str) -> bool:
        try:
            cfg = json.loads(desired_config_json)
        except Exception:
            return True
        return bool(cfg.get("welfare", {}).get("redeemCode", True))

    @staticmethod
    def _account_redeem_domain(engine_binding_json: str) -> str:
        try:
            binding = json.loads(engine_binding_json)
        except Exception:
            return "mock"
        engine_type = (
            str(binding.get("engineType", "mock"))
            if isinstance(binding, Mapping)
            else "mock"
        )
        return "mock" if engine_type == "mock" else "real"

    def _collect_eligible_redeem_accounts(
        self, conn: sqlite3.Connection
    ) -> tuple[dict[int, str], list[dict[str, Any]], dict[int, sqlite3.Row]]:
        acc_rows = conn.execute(
            """
            SELECT id, nickname, server_name, desired_config_json, engine_binding_json
            FROM game_accounts
            ORDER BY sort_order ASC, id ASC;
            """
        ).fetchall()
        eligible_domains: dict[int, str] = {}
        ineligible_accounts: list[dict[str, Any]] = []
        acc_by_id: dict[int, sqlite3.Row] = {}
        for acc in acc_rows:
            aid = int(acc["id"])
            acc_by_id[aid] = acc
            if self._is_auto_redeem_enabled(str(acc["desired_config_json"])):
                eligible_domains[aid] = self._account_redeem_domain(
                    str(acc["engine_binding_json"])
                )
            else:
                ineligible_accounts.append(
                    {
                        "accountId": aid,
                        "nickname": str(acc["nickname"]),
                        "serverName": str(acc["server_name"]),
                    }
                )
        return eligible_domains, ineligible_accounts, acc_by_id

    def _sync_eligible_redeem_ledgers_in_tx(
        self, conn: sqlite3.Connection, now_ms: int
    ) -> tuple[dict[int, str], list[dict[str, Any]], dict[int, sqlite3.Row]]:
        eligible_domains, ineligible_accounts, acc_by_id = self._collect_eligible_redeem_accounts(
            conn
        )

        if ineligible_accounts:
            ineligible_ids = [a["accountId"] for a in ineligible_accounts]
            placeholders = ",".join("?" for _ in ineligible_ids)
            conn.execute(
                f"""
                DELETE FROM redeem_code_ledger
                WHERE account_id IN ({placeholders}) AND status = 'pending';
                """,
                ineligible_ids,
            )

        if eligible_domains:
            code_rows = conn.execute(
                "SELECT id, real_status, mock_status FROM redeem_codes ORDER BY id ASC;"
            ).fetchall()
            for c_row in code_rows:
                cid = int(c_row["id"])
                real_expired = str(c_row["real_status"]) == "expired"
                mock_expired = str(c_row["mock_status"]) == "expired"
                for aid, dom in eligible_domains.items():
                    is_exp = mock_expired if dom == "mock" else real_expired
                    init_status = "skipped_expired" if is_exp else "pending"
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO redeem_code_ledger (
                            code_id, account_id, domain, status, message, updated_at
                        ) VALUES (?, ?, ?, ?, '', ?);
                        """,
                        (cid, aid, dom, init_status, now_ms),
                    )

        return eligible_domains, ineligible_accounts, acc_by_id

    def _serialize_redeem_code_with_ledger_in_tx(
        self,
        conn: sqlite3.Connection,
        code_row: sqlite3.Row,
        acc_by_id: dict[int, sqlite3.Row],
        eligible_domains: dict[int, str],
    ) -> dict[str, Any]:
        cid = int(code_row["id"])
        ledger_rows = conn.execute(
            """
            SELECT l.account_id, l.domain, l.status, l.message, l.updated_at
            FROM redeem_code_ledger l
            JOIN game_accounts a ON a.id = l.account_id
            WHERE l.code_id = ?
            ORDER BY a.sort_order ASC, a.id ASC;
            """,
            (cid,),
        ).fetchall()

        summary: dict[str, int] = {
            "pending": 0,
            "redeemed": 0,
            "skipped_expired": 0,
            "skipped_claimed": 0,
            "failed": 0,
        }
        ledger_items: list[dict[str, Any]] = []
        for lr in ledger_rows:
            aid = int(lr["account_id"])
            acc = acc_by_id.get(aid)
            if acc is None:
                continue
            acc_domain = self._account_redeem_domain(str(acc["engine_binding_json"]))
            if str(lr["domain"]) != acc_domain:
                continue
            st = str(lr["status"])
            is_eligible = aid in eligible_domains
            if not is_eligible and st == "pending":
                continue
            if st in summary:
                summary[st] += 1
            ledger_items.append(
                {
                    "accountId": aid,
                    "nickname": str(acc["nickname"]),
                    "serverName": str(acc["server_name"]),
                    "domain": acc_domain,
                    "autoRedeemEnabled": is_eligible,
                    "status": st,
                    "message": str(lr["message"]),
                    "updatedAt": int(lr["updated_at"]),
                }
            )

        real_st = str(code_row["real_status"])
        mock_st = str(code_row["mock_status"])
        has_real_account = any(
            self._account_redeem_domain(str(acc["engine_binding_json"])) == "real"
            for acc in acc_by_id.values()
        )
        effective_global_status = (
            real_st if (has_real_account or not acc_by_id) else mock_st
        )

        return {
            "id": cid,
            "code": str(code_row["code"]),
            "note": str(code_row["note"]),
            "enabled": bool(code_row["enabled"]),
            "globalStatus": effective_global_status,
            "realStatus": real_st,
            "mockStatus": mock_st,
            "createdAt": int(code_row["created_at"]),
            "updatedAt": int(code_row["updated_at"]),
            "ledger": ledger_items,
            "summary": summary,
        }

    def list_redeem_codes_with_ledgers(self) -> dict[str, Any]:
        with self.connection() as conn:
            eligible_domains, ineligible_accounts, acc_by_id = (
                self._collect_eligible_redeem_accounts(conn)
            )
            code_rows = conn.execute(
                "SELECT * FROM redeem_codes ORDER BY id DESC;"
            ).fetchall()
            items = [
                self._serialize_redeem_code_with_ledger_in_tx(
                    conn, c_row, acc_by_id, eligible_domains
                )
                for c_row in code_rows
            ]
        return {
            "items": items,
            "ineligibleAccounts": ineligible_accounts,
        }

    def get_redeem_code_detail(self, code_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            code_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if code_row is None:
                return None
            eligible_domains, _, acc_by_id = self._collect_eligible_redeem_accounts(conn)
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, code_row, acc_by_id, eligible_domains
            )

    def batch_register_redeem_codes(
        self,
        raw_codes: list[str],
        *,
        note: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        cleaned_tokens = [token.strip() for token in raw_codes if token and token.strip()]
        if not cleaned_tokens:
            raise ValueError("请至少输入一个有效的游戏兑换码")

        now_ms = self._now_ms()
        clean_note = note.strip()
        created_ids: list[int] = []
        duplicates: list[str] = []
        seen_norms_in_batch: set[str] = set()

        with self.transaction() as conn:
            for literal in cleaned_tokens:
                norm = literal.upper()
                if norm in seen_norms_in_batch:
                    duplicates.append(literal)
                    continue
                seen_norms_in_batch.add(norm)

                existing = conn.execute(
                    "SELECT id FROM redeem_codes WHERE code_norm = ?;", (norm,)
                ).fetchone()
                if existing is not None:
                    duplicates.append(literal)
                    continue

                cursor = conn.execute(
                    """
                    INSERT INTO redeem_codes (
                        code, code_norm, note, enabled, global_status, real_status, mock_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'active', 'active', 'active', ?, ?);
                    """,
                    (literal, norm, clean_note, 1 if enabled else 0, now_ms, now_ms),
                )
                created_ids.append(int(cursor.lastrowid))

            eligible_domains, _, acc_by_id = self._sync_eligible_redeem_ledgers_in_tx(
                conn, now_ms
            )

            created_items: list[dict[str, Any]] = []
            for cid in created_ids:
                c_row = conn.execute(
                    "SELECT * FROM redeem_codes WHERE id = ?;", (cid,)
                ).fetchone()
                assert c_row is not None
                created_items.append(
                    self._serialize_redeem_code_with_ledger_in_tx(
                        conn, c_row, acc_by_id, eligible_domains
                    )
                )

        return {
            "created": created_items,
            "duplicates": duplicates,
            "createdCount": len(created_items),
            "duplicateCount": len(duplicates),
        }

    def update_redeem_code(
        self,
        code_id: int,
        *,
        note: str | None = None,
        enabled: bool | None = None,
        reactivate: bool = False,
    ) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if existing is None:
                return None

            assignments = ["updated_at = ?"]
            params: list[Any] = [now_ms]

            if note is not None:
                assignments.append("note = ?")
                params.append(note.strip())
            if enabled is not None:
                assignments.append("enabled = ?")
                params.append(1 if enabled else 0)
            if reactivate:
                assignments.append("global_status = 'active'")
                assignments.append("real_status = 'active'")
                assignments.append("mock_status = 'active'")
                if enabled is None:
                    assignments.append("enabled = 1")

            params.append(code_id)
            conn.execute(
                f"UPDATE redeem_codes SET {', '.join(assignments)} WHERE id = ?;",
                params,
            )

            eligible_domains, _, acc_by_id = self._sync_eligible_redeem_ledgers_in_tx(
                conn, now_ms
            )
            if reactivate:
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'pending', message = '', updated_at = ?
                    WHERE code_id = ? AND status = 'skipped_expired';
                    """,
                    (now_ms, code_id),
                )

            c_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            assert c_row is not None
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_domains
            )

    def retry_account_redeem_code(self, code_id: int, account_id: int) -> dict[str, Any]:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            c_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if c_row is None:
                raise KeyError(f"游戏兑换码 #{code_id} 不存在")
            acc_row = conn.execute(
                "SELECT id, desired_config_json, engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc_row is None:
                raise KeyError(f"角色档案 #{account_id} 不存在")
            acc_domain = self._account_redeem_domain(str(acc_row["engine_binding_json"]))
            domain_status = (
                str(c_row["mock_status"])
                if acc_domain == "mock"
                else str(c_row["real_status"])
            )
            if domain_status == "expired":
                raise RuntimeError("该游戏兑换码已全局过期熔断，请先手动重新激活")
            if not self._is_auto_redeem_enabled(str(acc_row["desired_config_json"])):
                raise RuntimeError("该角色尚未开启自动领取游戏兑换码（welfare.redeemCode）")

            ledger_row = conn.execute(
                "SELECT status FROM redeem_code_ledger WHERE code_id = ? AND account_id = ? AND domain = ?;",
                (code_id, account_id, acc_domain),
            ).fetchone()
            if ledger_row is not None and str(ledger_row["status"]) in (
                "redeemed",
                "skipped_claimed",
            ):
                raise RuntimeError("该角色已完成兑换或已领过该礼包，无需重置重试")

            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, domain, status, message, updated_at)
                VALUES (?, ?, ?, 'pending', '', ?)
                ON CONFLICT(code_id, account_id, domain) DO UPDATE SET
                    status = 'pending',
                    message = '',
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, acc_domain, now_ms),
            )

            eligible_domains, _, acc_by_id = self._sync_eligible_redeem_ledgers_in_tx(
                conn, now_ms
            )
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_domains
            )

    def delete_redeem_code(self, code_id: int) -> bool:
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM redeem_codes WHERE id = ?;", (code_id,))
            return cursor.rowcount > 0

    def list_pending_active_redeem_codes_for_account(
        self, account_id: int, *, include_failed: bool = False
    ) -> list[dict[str, Any]]:
        """纯只读查询指定角色在当前绑定执行域（mock / real）下的待领取有效游戏兑换码（零写副作用）。"""
        with self.connection() as conn:
            acc = conn.execute(
                "SELECT desired_config_json, engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None or not self._is_auto_redeem_enabled(str(acc["desired_config_json"])):
                return []
            acc_domain = self._account_redeem_domain(str(acc["engine_binding_json"]))
            status_col = "mock_status" if acc_domain == "mock" else "real_status"
            status_filter = "l.status IN ('pending', 'failed')" if include_failed else "l.status = 'pending'"
            rows = conn.execute(
                f"""
                SELECT c.id AS code_id, c.code, c.note
                FROM redeem_codes c
                JOIN redeem_code_ledger l ON l.code_id = c.id
                WHERE l.account_id = ?
                  AND l.domain = ?
                  AND {status_filter}
                  AND c.enabled = 1
                  AND c.{status_col} = 'active'
                ORDER BY c.id ASC;
                """,
                (account_id, acc_domain),
            ).fetchall()
        return [
            {
                "codeId": int(r["code_id"]),
                "code": str(r["code"]),
                "note": str(r["note"]),
            }
            for r in rows
        ]

    def _project_welfare_redeem_snapshot_in_tx(
        self,
        conn: sqlite3.Connection,
        account_id: int,
        now_ms: int,
        *,
        domain: str,
    ) -> None:
        snap_row = conn.execute(
            "SELECT revision, modules_json FROM runtime_snapshots WHERE account_id = ?;",
            (account_id,),
        ).fetchone()
        if snap_row is None:
            return

        redeemed_rows = conn.execute(
            """
            SELECT c.code, l.message, l.updated_at
            FROM redeem_code_ledger l
            JOIN redeem_codes c ON c.id = l.code_id
            WHERE l.account_id = ? AND l.domain = ? AND l.status = 'redeemed'
            ORDER BY l.updated_at DESC, c.id DESC
            LIMIT 15;
            """,
            (account_id, domain),
        ).fetchall()

        table_rows: list[dict[str, Any]] = []
        for rr in redeemed_rows:
            ts_ms = int(rr["updated_at"])
            time_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).strftime(
                "%Y/%m/%d %H:%M:%S"
            )
            table_rows.append(
                {
                    "code": str(rr["code"]),
                    "at": ts_ms // 1000,
                    "time": time_str,
                    "category": "本地全局池",
                    "result": "领取成功",
                    "reward": str(rr["message"] or "已入账"),
                }
            )

        total_redeemed_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM redeem_code_ledger WHERE account_id = ? AND domain = ? AND status = 'redeemed';",
                (account_id, domain),
            ).fetchone()[0]
        )

        modules = json.loads(snap_row["modules_json"])
        prev_welfare = modules.get("福利") if isinstance(modules.get("福利"), dict) else {}
        prev_layout = (
            prev_welfare.get("layout") if isinstance(prev_welfare.get("layout"), dict) else {}
        )
        prev_overview = prev_layout.get("overview")
        merged_layout: dict[str, Any] = {
            "schemaVersion": 2,
            "timeline": True,
            "alert": None,
            "headerStats": [
                {"label": "已兑总数", "value": total_redeemed_count, "color": "blue"}
            ],
            "kvList": [
                {"label": "当前状态", "value": "自动兑奖已就绪"},
                {
                    "label": "最近更新",
                    "value": datetime.fromtimestamp(
                        now_ms / 1000.0, tz=SHANGHAI_TZ
                    ).strftime("%Y/%m/%d %H:%M:%S"),
                },
            ],
            "tables": [
                {
                    "label": "最近领取成功记录（最多15条）",
                    "columns": [
                        {"key": "time", "label": "领取时间"},
                        {"key": "category", "label": "分类"},
                        {"key": "code", "label": "兑换码"},
                        {"key": "result", "label": "结果"},
                        {"key": "reward", "label": "奖励"},
                    ],
                    "rows": table_rows,
                }
            ],
        }
        if isinstance(prev_overview, dict):
            merged_layout["overview"] = prev_overview

        welfare_card_payload: dict[str, Any] = {
            "layout": merged_layout,
            "updatedAt": now_ms,
        }
        if isinstance(prev_welfare.get("latest"), dict):
            welfare_card_payload["latest"] = prev_welfare["latest"]

        modules["兑换码领取"] = welfare_card_payload
        modules["福利"] = welfare_card_payload
        next_rev = int(snap_row["revision"]) + 1
        conn.execute(
            """
            UPDATE runtime_snapshots
            SET modules_json = ?, revision = ?, updated_at = ?
            WHERE account_id = ?;
            """,
            (json.dumps(modules, ensure_ascii=False), next_rev, now_ms, account_id),
        )

    def upsert_redeem_code(self, code: str, *, note: str = "") -> dict[str, Any]:
        trimmed = code.strip()
        if not trimmed:
            raise ValueError("游戏兑换码不能为空")
        norm = trimmed.upper()
        now_ms = self._now_ms()
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM redeem_codes WHERE code_norm = ?;", (norm,)
            ).fetchone()
            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO redeem_codes (
                        code, code_norm, note, enabled, global_status, real_status, mock_status, created_at, updated_at
                    ) VALUES (?, ?, ?, 1, 'active', 'active', 'active', ?, ?);
                    """,
                    (trimmed, norm, note.strip(), now_ms, now_ms),
                )
                code_id = int(cursor.lastrowid)
            else:
                code_id = int(existing["id"])
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            row = conn.execute("SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)).fetchone()
        assert row is not None
        return {
            "id": int(row["id"]),
            "code": str(row["code"]),
            "note": str(row["note"]),
            "enabled": bool(row["enabled"]),
            "globalStatus": str(row["real_status"]),
            "realStatus": str(row["real_status"]),
            "mockStatus": str(row["mock_status"]),
            "createdAt": int(row["created_at"]),
        }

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
        effective_status = "skipped_expired" if is_global_expired else status
        if effective_status not in VALID_REDEEM_LEDGER_STATUSES:
            raise ValueError(f"非法的兑换码台账状态: {effective_status}")

        now_ms = updated_at if updated_at is not None else self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return
            if epoch is not None and not self._verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=False
            ):
                return

            bound_domain = self._account_redeem_domain(str(acc["engine_binding_json"]))
            if domain is not None and domain in ("mock", "real") and domain != bound_domain:
                # 拒绝跨执行域迟到写入污染当前角色台账
                return
            target_domain = bound_domain

            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, domain, status, message, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(code_id, account_id, domain) DO UPDATE SET
                    status = excluded.status,
                    message = excluded.message,
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, target_domain, effective_status, message, now_ms),
            )
            if is_global_expired:
                if target_domain == "mock":
                    conn.execute(
                        "UPDATE redeem_codes SET mock_status = 'expired', updated_at = ? WHERE id = ?;",
                        (now_ms, code_id),
                    )
                else:
                    conn.execute(
                        "UPDATE redeem_codes SET real_status = 'expired', global_status = 'expired', updated_at = ? WHERE id = ?;",
                        (now_ms, code_id),
                    )
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'skipped_expired',
                        message = CASE WHEN message = '' THEN ? ELSE message END,
                        updated_at = ?
                    WHERE code_id = ?
                      AND domain = ?
                      AND status NOT IN ('redeemed', 'skipped_claimed');
                    """,
                    (
                        message or "全局过期熔断自动跳过",
                        now_ms,
                        code_id,
                        target_domain,
                    ),
                )
            if effective_status == "redeemed":
                self._project_welfare_redeem_snapshot_in_tx(
                    conn, account_id, now_ms, domain=target_domain
                )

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
        ts_ms = updated_at if updated_at is not None else self._now_ms()
        payload_json = json.dumps(
            {str(k): str(v) for k, v in capabilities.items()},
            ensure_ascii=False,
        )
        with self.transaction() as conn:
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
        with self.connection() as conn:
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
        ts_ms = updated_at if updated_at is not None else self._now_ms()
        with self.transaction() as conn:
            if not self._verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=True
            ):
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
        with self.transaction() as conn:
            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;",
                (account_id,),
            )

    def get_scheduling_projection(self, account_id: int) -> dict[str, Any] | None:
        with self.connection() as conn:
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

    # --- Real Engine Ledger & Runtime State ---

    def _resolve_shanghai_day_key(
        self,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> str:
        if day_key is not None and str(day_key).strip():
            return str(day_key).strip()
        ts_ms = int(now_ms) if now_ms is not None else self._now_ms()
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
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, updated_at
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
    ) -> dict[str, Any]:
        ts_ms = int(now_ms) if now_ms is not None else self._now_ms()
        resolved_day = self._resolve_shanghai_day_key(day_key=day_key, now_ms=ts_ms)
        aid = int(account_id)

        with self.transaction() as conn:
            existing_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, updated_at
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

            conn.execute(
                """
                INSERT INTO real_engine_daily_ledgers (
                    account_id, day_key, guild_orders_completed, cargo_loads_completed,
                    resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                    fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                    observed_instant_items_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, day_key, guild_orders_completed, cargo_loads_completed,
                       resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
                       fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
                       observed_instant_items_json, updated_at
                FROM real_engine_daily_ledgers
                WHERE account_id = ? AND day_key = ?;
                """,
                (aid, resolved_day),
            ).fetchone()
        return self._serialize_daily_ledger_row(aid, resolved_day, saved_row)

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
            "updatedAt": int(row["updated_at"]),
        }

    def get_real_engine_runtime_state(self, account_id: int) -> dict[str, Any]:
        aid = int(account_id)
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, updated_at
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
    ) -> dict[str, Any]:
        ts_ms = int(now_ms) if now_ms is not None else self._now_ms()
        aid = int(account_id)

        def _pick_ts(incoming: Any, current: int | None) -> int | None:
            if incoming is _UNSET:
                return current
            return int(incoming) if incoming is not None else None

        with self.transaction() as conn:
            existing_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, updated_at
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

            conn.execute(
                """
                INSERT INTO real_engine_runtime_state (
                    account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                    training_bubble_last_claimed_at, training_bubble_next_due_at,
                    floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                    next_wake_min_at, next_wake_max_at, next_wake_at,
                    farm_plots_json, cooldowns_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    ts_ms,
                ),
            )
            saved_row = conn.execute(
                """
                SELECT account_id, idle_chest_last_claimed_at, idle_chest_next_due_at,
                       training_bubble_last_claimed_at, training_bubble_next_due_at,
                       floater_last_scanned_at, floater_next_due_at, last_cooldown_tier,
                       next_wake_min_at, next_wake_max_at, next_wake_at,
                       farm_plots_json, cooldowns_json, updated_at
                FROM real_engine_runtime_state
                WHERE account_id = ?;
                """,
                (aid,),
            ).fetchone()
        return self._serialize_runtime_state_row(aid, saved_row)



