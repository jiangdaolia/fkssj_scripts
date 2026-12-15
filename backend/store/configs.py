"""期望配置与 20 版滚动修订环子仓储。"""

from __future__ import annotations

import json
from typing import Any

from backend.store.redeem_codes import sync_eligible_redeem_ledgers_in_tx
from backend.store.session import DatabaseSession


class ConfigRepository:
    """域 2：期望配置读写与 20 版滚动修订环子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    def save_account_desired_config(
        self,
        account_id: int,
        desired_config: dict[str, Any],
        *,
        source: str = "manual_save",
        note: str = "",
    ) -> dict[str, Any] | None:
        now_ms = self._session.now_ms()
        config_json = json.dumps(desired_config, ensure_ascii=False)
        with self._session.transaction() as conn:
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
            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
        return self.get_account_config(account_id)

    def get_account_config(self, account_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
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
        with self._session.connection() as conn:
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
        now_ms = self._session.now_ms()
        config_json = json.dumps(desired_config, ensure_ascii=False)
        with self._session.transaction() as conn:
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
            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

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
        with self._session.connection() as conn:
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
