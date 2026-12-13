"""SQLite WAL 状态仓与五类核心持久化表契约。"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from zoneinfo import ZoneInfo

from backend.engine.card_prefs import sanitize_card_preferences

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
VALID_REDEEM_LEDGER_STATUSES = frozenset(
    {"pending", "redeemed", "skipped_expired", "skipped_claimed", "failed"}
)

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
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS redeem_code_ledger (
    code_id INTEGER NOT NULL REFERENCES redeem_codes(id) ON DELETE CASCADE,
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (code_id, account_id)
);

CREATE INDEX IF NOT EXISTS idx_redeem_ledger_account
    ON redeem_code_ledger(account_id);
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
        *, is_started: bool, snap_online: Any, snap_status: Any
    ) -> tuple[bool, str, str]:
        is_online = bool(snap_online) if snap_online is not None else False
        raw_status = str(snap_status) if snap_status else None

        if not is_started:
            return False, "stopped", "offline"

        if is_online:
            runtime_status = "resting" if raw_status == "resting" else "running"
            return True, runtime_status, runtime_status

        if raw_status is None or raw_status in ("stopped", "starting"):
            return False, "starting", "starting"

        return False, "offline", "offline"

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

        if snap_role_card_raw:
            role_card = json.loads(snap_role_card_raw)
        else:
            role_card = self._default_role_card(server_name)

        is_online, run_status, _ = self._derive_runtime_statuses(
            is_started=is_started,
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
            "isOnline": is_online,
            "epoch": snap_epoch,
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
                s.epoch AS snap_epoch,
                s.revision AS snap_revision,
                s.online AS snap_online,
                s.run_status AS snap_run_status,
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
            is_online, runtime_status, outer_status = self._derive_runtime_statuses(
                is_started=is_started,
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

            results.append(
                {
                    "id": aid,
                    "isStarted": is_started,
                    "isOnline": is_online,
                    "status": outer_status,
                    "runtime": {
                        "status": runtime_status,
                        "epoch": str(row["snap_epoch"]) if row["snap_epoch"] else None,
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

    def set_account_started(self, account_id: int, is_started: bool) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT id FROM game_accounts WHERE id = ?;", (account_id,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE game_accounts SET is_started = ?, updated_at = ? WHERE id = ?;",
                (1 if is_started else 0, now_ms, account_id),
            )
            if is_started:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'starting'
                    WHERE account_id = ?;
                    """,
                    (account_id,),
                )
            else:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'stopped'
                    WHERE account_id = ?;
                    """,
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
    ) -> int:
        ts_ms = updated_at if updated_at is not None else self._now_ms()
        with self.transaction() as conn:
            cur_row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur_row["revision"]) + 1) if cur_row is not None else 1
            conn.execute(
                """
                INSERT INTO runtime_snapshots (
                    account_id, epoch, revision, online, limited, stale, run_status,
                    role_card_json, role_entities_json, modules_json, chat_state_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
        """切换引擎类型时分配新 epoch 并彻底净空旧引擎残留快照与事件流（严禁 Mock 假数据泄漏到真实引擎）。"""
        now_ms = self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, is_started FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            # 清理旧引擎残留事件，避免切换引擎后历史流混入 MockEngine 模拟事件
            conn.execute("DELETE FROM evt_history WHERE account_id = ?;", (account_id,))
            cur = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur["revision"]) + 1) if cur is not None else 1
            run_st = "starting" if bool(acc["is_started"]) else "stopped"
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
                    updated_at = excluded.updated_at;
                """,
                (account_id, new_epoch, next_rev, run_st, role_card_json, now_ms),
            )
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
                SET online = 0, run_status = 'stopped', revision = ?
                WHERE account_id = ?;
                """,
                (next_rev, account_id),
            )
            return next_rev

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
                "SELECT id FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None

            max_ts_row = conn.execute(
                "SELECT MAX(ts) AS max_ts FROM evt_history WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            max_evt_ts = int(max_ts_row["max_ts"]) if max_ts_row and max_ts_row["max_ts"] is not None else 0
            cutoff_ts = max(max_evt_ts, self._now_ms()) - (72 * 3600 * 1000)

            # 读取前执行惰性 72h / 10,000 条 GC，确保已过期游标稳定返回 410 Gone
            self._prune_account_events_in_tx(conn, account_id, cutoff_ts)

            snap_row = conn.execute(
                "SELECT epoch FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            latest_evt_row = conn.execute(
                """
                SELECT epoch, ts, seq FROM evt_history
                WHERE account_id = ?
                ORDER BY ts DESC, seq DESC
                LIMIT 1;
                """,
                (account_id,),
            ).fetchone()
            oldest_evt_row = conn.execute(
                """
                SELECT ts, seq FROM evt_history
                WHERE account_id = ?
                ORDER BY ts ASC, seq ASC
                LIMIT 1;
                """,
                (account_id,),
            ).fetchone()

            active_epoch = (
                str(snap_row["epoch"])
                if snap_row is not None
                else (str(latest_evt_row["epoch"]) if latest_evt_row is not None else "ep-0")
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

                anchor = conn.execute(
                    "SELECT seq FROM evt_history WHERE account_id = ? AND seq = ? AND ts = ?;",
                    (account_id, cur_seq, cur_ts),
                ).fetchone()
                if anchor is None:
                    raise LookupError("事件游标指向的历史记录已被清理或不存在")

                cursor_ts = cur_ts
                cursor_seq = cur_seq

            where_clauses = ["account_id = ?"]
            params: list[Any] = [account_id]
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
                WHERE account_id = ?
                GROUP BY module
                ORDER BY cnt DESC, module ASC;
                """,
                (account_id,),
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
        if latest_evt_row is not None:
            live_cursor = (
                f"v2:{active_epoch}:{int(latest_evt_row['ts'])}:{int(latest_evt_row['seq'])}"
            )

        oldest_ts = int(oldest_evt_row["ts"]) if oldest_evt_row is not None else None
        latest_ts = int(latest_evt_row["ts"]) if latest_evt_row is not None else None

        return {
            "success": True,
            "protocol": 2,
            "epoch": active_epoch,
            "events": events,
            "nextCursor": next_cursor,
            "liveCursor": live_cursor,
            "hasMore": has_more,
            "availableFrom": oldest_ts,
            "retainedFrom": oldest_ts,
            "retainedTo": latest_ts,
            "modules": [
                {"module": str(m["module"]), "count": int(m["cnt"])} for m in module_counts_rows
            ],
        }

    def update_chat_state(
        self, account_id: int, *, epoch: str, chat_state: dict[str, Any]
    ) -> int:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return self.upsert_runtime_snapshot(
                    account_id,
                    epoch=epoch,
                    online=True,
                    limited=False,
                    stale=False,
                    run_status="running",
                    role_card=self._default_role_card(),
                    role_entities=None,
                    modules={},
                    chat_state=chat_state,
                    updated_at=now_ms,
                )
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET epoch = ?, chat_state_json = ?, updated_at = ?
                WHERE account_id = ?;
                """,
                (epoch, json.dumps(chat_state, ensure_ascii=False), now_ms, account_id),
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
                        str(item["epoch"]),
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

    def _sync_eligible_redeem_ledgers_in_tx(
        self, conn: sqlite3.Connection, now_ms: int
    ) -> tuple[set[int], list[dict[str, Any]]]:
        acc_rows = conn.execute(
            """
            SELECT id, nickname, server_name, desired_config_json
            FROM game_accounts
            ORDER BY sort_order ASC, id ASC;
            """
        ).fetchall()
        eligible_ids: list[int] = []
        ineligible_accounts: list[dict[str, Any]] = []
        for acc in acc_rows:
            aid = int(acc["id"])
            if self._is_auto_redeem_enabled(str(acc["desired_config_json"])):
                eligible_ids.append(aid)
            else:
                ineligible_accounts.append(
                    {
                        "accountId": aid,
                        "nickname": str(acc["nickname"]),
                        "serverName": str(acc["server_name"]),
                    }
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

        if eligible_ids:
            code_rows = conn.execute(
                "SELECT id, global_status FROM redeem_codes ORDER BY id ASC;"
            ).fetchall()
            for c_row in code_rows:
                cid = int(c_row["id"])
                init_status = (
                    "skipped_expired"
                    if str(c_row["global_status"]) == "expired"
                    else "pending"
                )
                for aid in eligible_ids:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO redeem_code_ledger (
                            code_id, account_id, status, message, updated_at
                        ) VALUES (?, ?, ?, '', ?);
                        """,
                        (cid, aid, init_status, now_ms),
                    )

        return set(eligible_ids), ineligible_accounts

    def _serialize_redeem_code_with_ledger_in_tx(
        self,
        conn: sqlite3.Connection,
        code_row: sqlite3.Row,
        acc_by_id: dict[int, sqlite3.Row],
        eligible_ids: set[int],
    ) -> dict[str, Any]:
        cid = int(code_row["id"])
        ledger_rows = conn.execute(
            """
            SELECT l.account_id, l.status, l.message, l.updated_at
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
            st = str(lr["status"])
            if aid not in eligible_ids and st == "pending":
                continue
            acc = acc_by_id.get(aid)
            if acc is None:
                continue
            if st in summary:
                summary[st] += 1
            ledger_items.append(
                {
                    "accountId": aid,
                    "nickname": str(acc["nickname"]),
                    "serverName": str(acc["server_name"]),
                    "autoRedeemEnabled": aid in eligible_ids,
                    "status": st,
                    "message": str(lr["message"]),
                    "updatedAt": int(lr["updated_at"]),
                }
            )

        return {
            "id": cid,
            "code": str(code_row["code"]),
            "note": str(code_row["note"]),
            "enabled": bool(code_row["enabled"]),
            "globalStatus": str(code_row["global_status"]),
            "createdAt": int(code_row["created_at"]),
            "updatedAt": int(code_row["updated_at"]),
            "ledger": ledger_items,
            "summary": summary,
        }

    def list_redeem_codes_with_ledgers(self) -> dict[str, Any]:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            eligible_ids, ineligible_accounts = self._sync_eligible_redeem_ledgers_in_tx(
                conn, now_ms
            )
            acc_rows = conn.execute(
                "SELECT id, nickname, server_name FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            acc_by_id = {int(r["id"]): r for r in acc_rows}
            code_rows = conn.execute(
                "SELECT * FROM redeem_codes ORDER BY id DESC;"
            ).fetchall()
            items = [
                self._serialize_redeem_code_with_ledger_in_tx(
                    conn, c_row, acc_by_id, eligible_ids
                )
                for c_row in code_rows
            ]
        return {
            "items": items,
            "ineligibleAccounts": ineligible_accounts,
        }

    def get_redeem_code_detail(self, code_id: int) -> dict[str, Any] | None:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            code_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if code_row is None:
                return None
            eligible_ids, _ = self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            acc_rows = conn.execute(
                "SELECT id, nickname, server_name FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            acc_by_id = {int(r["id"]): r for r in acc_rows}
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, code_row, acc_by_id, eligible_ids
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
                        code, code_norm, note, enabled, global_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'active', ?, ?);
                    """,
                    (literal, norm, clean_note, 1 if enabled else 0, now_ms, now_ms),
                )
                created_ids.append(int(cursor.lastrowid))

            eligible_ids, _ = self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            acc_rows = conn.execute(
                "SELECT id, nickname, server_name FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            acc_by_id = {int(r["id"]): r for r in acc_rows}

            created_items: list[dict[str, Any]] = []
            for cid in created_ids:
                c_row = conn.execute(
                    "SELECT * FROM redeem_codes WHERE id = ?;", (cid,)
                ).fetchone()
                assert c_row is not None
                created_items.append(
                    self._serialize_redeem_code_with_ledger_in_tx(
                        conn, c_row, acc_by_id, eligible_ids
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
                if enabled is None:
                    assignments.append("enabled = 1")

            params.append(code_id)
            conn.execute(
                f"UPDATE redeem_codes SET {', '.join(assignments)} WHERE id = ?;",
                params,
            )

            eligible_ids, _ = self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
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
            acc_rows = conn.execute(
                "SELECT id, nickname, server_name FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            acc_by_id = {int(r["id"]): r for r in acc_rows}
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_ids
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
                "SELECT id, desired_config_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc_row is None:
                raise KeyError(f"角色档案 #{account_id} 不存在")
            if str(c_row["global_status"]) == "expired":
                raise RuntimeError("该游戏兑换码已全局过期熔断，请先手动重新激活")
            if not self._is_auto_redeem_enabled(str(acc_row["desired_config_json"])):
                raise RuntimeError("该角色尚未开启自动领取游戏兑换码（welfare.redeemCode）")

            ledger_row = conn.execute(
                "SELECT status FROM redeem_code_ledger WHERE code_id = ? AND account_id = ?;",
                (code_id, account_id),
            ).fetchone()
            if ledger_row is not None and str(ledger_row["status"]) in (
                "redeemed",
                "skipped_claimed",
            ):
                raise RuntimeError("该角色已完成兑换或已领过该礼包，无需重置重试")

            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, status, message, updated_at)
                VALUES (?, ?, 'pending', '', ?)
                ON CONFLICT(code_id, account_id) DO UPDATE SET
                    status = 'pending',
                    message = '',
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, now_ms),
            )

            eligible_ids, _ = self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            all_acc_rows = conn.execute(
                "SELECT id, nickname, server_name FROM game_accounts ORDER BY sort_order ASC, id ASC;"
            ).fetchall()
            acc_by_id = {int(r["id"]): r for r in all_acc_rows}
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_ids
            )

    def delete_redeem_code(self, code_id: int) -> bool:
        with self.transaction() as conn:
            cursor = conn.execute("DELETE FROM redeem_codes WHERE id = ?;", (code_id,))
            return cursor.rowcount > 0

    def list_pending_active_redeem_codes_for_account(
        self, account_id: int
    ) -> list[dict[str, Any]]:
        now_ms = self._now_ms()
        with self.transaction() as conn:
            acc = conn.execute(
                "SELECT desired_config_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None or not self._is_auto_redeem_enabled(str(acc["desired_config_json"])):
                return []
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            rows = conn.execute(
                """
                SELECT c.id AS code_id, c.code, c.note
                FROM redeem_codes c
                JOIN redeem_code_ledger l ON l.code_id = c.id
                WHERE l.account_id = ?
                  AND l.status = 'pending'
                  AND c.enabled = 1
                  AND c.global_status = 'active'
                ORDER BY c.id ASC;
                """,
                (account_id,),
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
        self, conn: sqlite3.Connection, account_id: int, now_ms: int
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
            WHERE l.account_id = ? AND l.status = 'redeemed'
            ORDER BY l.updated_at DESC, c.id DESC
            LIMIT 15;
            """,
            (account_id,),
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
                "SELECT COUNT(*) FROM redeem_code_ledger WHERE account_id = ? AND status = 'redeemed';",
                (account_id,),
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
                        code, code_norm, note, enabled, global_status, created_at, updated_at
                    ) VALUES (?, ?, ?, 1, 'active', ?, ?);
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
            "globalStatus": str(row["global_status"]),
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
    ) -> None:
        effective_status = "skipped_expired" if is_global_expired else status
        if effective_status not in VALID_REDEEM_LEDGER_STATUSES:
            raise ValueError(f"非法的兑换码台账状态: {effective_status}")

        now_ms = self._now_ms()
        with self.transaction() as conn:
            self._sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, status, message, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code_id, account_id) DO UPDATE SET
                    status = excluded.status,
                    message = excluded.message,
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, effective_status, message, now_ms),
            )
            if is_global_expired:
                conn.execute(
                    "UPDATE redeem_codes SET global_status = 'expired', updated_at = ? WHERE id = ?;",
                    (now_ms, code_id),
                )
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'skipped_expired',
                        message = CASE WHEN message = '' THEN ? ELSE message END,
                        updated_at = ?
                    WHERE code_id = ?
                      AND status NOT IN ('redeemed', 'skipped_claimed');
                    """,
                    (message or "全局过期熔断自动跳过", now_ms, code_id),
                )
            if effective_status == "redeemed":
                self._project_welfare_redeem_snapshot_in_tx(conn, account_id, now_ms)



