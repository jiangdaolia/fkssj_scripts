"""SQLite WAL 状态仓与五类核心持久化表契约。"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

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

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
    def _now_ms() -> int:
        return int(time.time() * 1000)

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

    def _serialize_account_row(self, row: sqlite3.Row) -> dict[str, Any]:
        account_id = int(row["id"])
        account_code = str(row["account_code"] or f"local_{account_id:02d}")
        channel = str(row["channel"])
        server_name = str(row["server_name"])
        server_no = str(row["server_no"])
        sort_order = int(row["sort_order"])
        is_started = bool(row["is_started"])
        engine_binding = json.loads(row["engine_binding_json"])
        config_revision = int(row["config_revision"])
        created_at = int(row["created_at"])
        updated_at = int(row["updated_at"])

        snap_status = row["snap_run_status"] if "snap_run_status" in row.keys() else None
        snap_online = row["snap_online"] if "snap_online" in row.keys() else None
        snap_role_card_raw = row["snap_role_card_json"] if "snap_role_card_json" in row.keys() else None

        if snap_role_card_raw:
            role_card = json.loads(snap_role_card_raw)
        else:
            role_card = self._default_role_card(server_name)

        if is_started:
            run_status = str(snap_status) if snap_status in ("running", "resting") else "running"
        else:
            run_status = "stopped"

        is_online = bool(snap_online) if snap_online is not None else False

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
            "engineBinding": engine_binding,
            "engine_binding": engine_binding,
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
        card_prefs_json = json.dumps(default_card_prefs, ensure_ascii=False)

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
                s.online AS snap_online,
                s.run_status AS snap_run_status,
                s.role_card_json AS snap_role_card_json,
                s.role_entities_json AS snap_role_entities_json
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
            is_online = bool(row["snap_online"]) if row["snap_online"] is not None else False
            snap_status = str(row["snap_run_status"]) if row["snap_run_status"] else None

            if is_started:
                runtime_status = snap_status if snap_status in ("running", "resting") else "running"
            else:
                runtime_status = "stopped"

            outer_status = runtime_status if is_online or is_started else "offline"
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
                    "runtime": {"status": runtime_status},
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
            if not is_started:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET online = 0, run_status = 'stopped', updated_at = ?
                    WHERE account_id = ?;
                    """,
                    (now_ms, account_id),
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
        cutoff_ts = ts - (72 * 3600 * 1000)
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
            # 惰性 GC：72 小时与单角色 10,000 条上限
            conn.execute(
                "DELETE FROM evt_history WHERE account_id = ? AND ts < ?;",
                (account_id, cutoff_ts),
            )
            conn.execute(
                """
                DELETE FROM evt_history
                WHERE account_id = ?
                  AND seq NOT IN (
                      SELECT seq FROM evt_history
                      WHERE account_id = ?
                      ORDER BY ts DESC, seq DESC
                      LIMIT 10000
                  );
                """,
                (account_id, account_id),
            )
        return seq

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
        now_ms = self._now_ms()
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, status, message, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code_id, account_id) DO UPDATE SET
                    status = excluded.status,
                    message = excluded.message,
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, status, message, now_ms),
            )
            if is_global_expired:
                conn.execute(
                    "UPDATE redeem_codes SET global_status = 'expired', updated_at = ? WHERE id = ?;",
                    (now_ms, code_id),
                )
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'skipped_expired', updated_at = ?
                    WHERE code_id = ? AND status = 'pending';
                    """,
                    (now_ms, code_id),
                )



