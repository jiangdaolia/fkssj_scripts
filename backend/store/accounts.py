"""角色档案 CRUD、排序、启停互斥与代际管理子仓储。"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Mapping

from backend.engine.card_prefs import sanitize_card_preferences
from backend.store.redeem_codes import sync_eligible_redeem_ledgers_in_tx
from backend.store.session import (
    _CONFLICT_STATUS_LABELS,
    DatabaseSession,
    EngineWindowConflictError,
    append_retired_epoch,
    build_scheduler_summary,
    parse_retired_epochs_strict,
    build_runtime_metadata,
    default_role_card,
    derive_runtime_statuses,
)


class AccountRepository:
    """域 1：角色档案、启停互斥与代际管理子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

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
        snap_epoch = (
            str(row["snap_epoch"]) if "snap_epoch" in row_keys and row["snap_epoch"] else None
        )
        sync_state = (
            str(row["sync_state"]) if "sync_state" in row_keys and row["sync_state"] else "idle"
        )
        active_epoch = (
            str(row["active_epoch"])
            if "active_epoch" in row_keys
            and row["active_epoch"]
            and str(row["active_epoch"]) != "ep-0"
            else snap_epoch
        )

        if snap_role_card_raw:
            role_card = json.loads(snap_role_card_raw)
        else:
            role_card = default_role_card(server_name)

        is_online, run_status, _ = derive_runtime_statuses(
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
            **build_runtime_metadata(
                row["snap_runtime_metadata_json"], run_status, self._session.now_ms()
            ),
            "syncing": sync_state in ("starting", "stopping"),
            "isOnline": is_online,
            "epoch": active_epoch,
            "engineBinding": engine_binding,
            "engine_binding": engine_binding,
            "cardPrefs": card_prefs,
            "configRevision": config_revision,
            "config_revision": config_revision,
            "roleCard": role_card,
            "schedulerSummary": build_scheduler_summary(
                row["snap_scheduler_json"] if "snap_scheduler_json" in row_keys else None
            ),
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
                s.scheduler_json AS snap_scheduler_json,
                s.online AS snap_online,
                s.role_card_json AS snap_role_card_json
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            ORDER BY a.sort_order ASC, a.id ASC;
        """
        with self._session.connection() as conn:
            rows = conn.execute(query).fetchall()
        return [self._serialize_account_row(row) for row in rows]

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        query = """
            SELECT
                a.*,
                s.epoch AS snap_epoch,
                s.run_status AS snap_run_status,
                s.runtime_metadata_json AS snap_runtime_metadata_json,
                s.scheduler_json AS snap_scheduler_json,
                s.online AS snap_online,
                s.role_card_json AS snap_role_card_json
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            WHERE a.id = ?;
        """
        with self._session.connection() as conn:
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
        now_ms = self._session.now_ms()
        config_json = json.dumps(default_desired_config, ensure_ascii=False)
        binding_json = json.dumps(engine_binding, ensure_ascii=False)
        card_prefs_json = json.dumps(
            sanitize_card_preferences(default_card_prefs), ensure_ascii=False
        )

        with self._session.transaction() as conn:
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
            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

        created = self.get_account(account_id)
        assert created is not None
        return created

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
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
                sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

        return self.get_account(account_id)

    def reorder_accounts(self, ordered_ids: list[int]) -> list[dict[str, Any]]:
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
                s.scheduler_json AS snap_scheduler_json,
                s.role_card_json AS snap_role_card_json,
                s.role_entities_json AS snap_role_entities_json,
                s.updated_at AS snap_updated_at
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            WHERE a.id IN ({placeholders});
        """
        with self._session.connection() as conn:
            rows = conn.execute(query, account_ids).fetchall()

        row_by_id = {int(r["id"]): r for r in rows}
        results: list[dict[str, Any]] = []
        for aid in account_ids:
            row = row_by_id.get(aid)
            if row is None:
                continue
            is_started = bool(row["is_started"])
            sync_state = str(row["sync_state"] or "idle")
            is_online, runtime_status, outer_status = derive_runtime_statuses(
                is_started=is_started,
                sync_state=sync_state,
                snap_online=row["snap_online"],
                snap_status=row["snap_run_status"],
            )
            role_card = (
                json.loads(row["snap_role_card_json"])
                if row["snap_role_card_json"]
                else default_role_card(str(row["server_name"]))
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
                        **build_runtime_metadata(
                            row["snap_runtime_metadata_json"],
                            runtime_status,
                            self._session.now_ms(),
                        ),
                        "syncing": sync_state in ("starting", "stopping"),
                        "epoch": resolved_epoch,
                        "revision": (
                            int(row["snap_revision"]) if row["snap_revision"] is not None else 0
                        ),
                        "updatedAt": (
                            int(row["snap_updated_at"])
                            if row["snap_updated_at"] is not None
                            else None
                        ),
                        "schedulerSummary": build_scheduler_summary(row["snap_scheduler_json"]),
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

    def activate_account_epoch(self, account_id: int, epoch: str) -> bool:
        """由执行引擎启动新会话时注册权威活跃代际 active_epoch，淘汰上一代际。"""
        clean_ep = str(epoch or "").strip()
        if not clean_ep or clean_ep == "ep-0":
            return False
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            acc = conn.execute(
                "SELECT active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return False
            prev_ep = str(acc["active_epoch"] or "ep-0")
            retired_set = parse_retired_epochs_strict(
                acc["retired_epochs_json"],
                account_id=account_id,
                incoming_epoch=clean_ep,
            )
            if retired_set is None:
                return False
            if clean_ep in retired_set:
                return False
            next_retired = append_retired_epoch(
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
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
                    _, other_status, _ = derive_runtime_statuses(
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
            next_retired = append_retired_epoch(row["retired_epochs_json"], prev_ep)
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
        with self._session.transaction() as conn:
            conn.execute(
                "UPDATE game_accounts SET sync_state = 'idle' WHERE id = ? AND sync_state = 'starting';",
                (account_id,),
            )

    def begin_account_stop(self, account_id: int) -> dict[str, Any] | None:
        """两阶段停止第一阶段：原子持久化 is_started=0 与 stopping 过渡同步态。"""
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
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
                    default_role_card(str(acc["server_name"])), ensure_ascii=False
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
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            row = conn.execute(
                "SELECT id, active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            if is_started:
                prev_ep = str(row["active_epoch"] or "ep-0")
                next_retired = append_retired_epoch(row["retired_epochs_json"], prev_ep)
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
        with self._session.transaction() as conn:
            fk_enabled = bool(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            if not fk_enabled:
                raise RuntimeError("SQLite PRAGMA foreign_keys 未开启，拒绝执行删除")
            cursor = conn.execute("DELETE FROM game_accounts WHERE id = ?;", (account_id,))
            return cursor.rowcount > 0

    def get_account_card_prefs(self, account_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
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
        now_ms = self._session.now_ms()
        cleaned = sanitize_card_preferences(raw_prefs)
        prefs_json = json.dumps(cleaned, ensure_ascii=False)
        with self._session.transaction() as conn:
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
