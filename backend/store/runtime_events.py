"""运行快照、安全熔断与结构化事件历史子仓储。"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Mapping

from backend.store.cursor_pagination import (
    DEFAULT_DISPLAY_WINDOW_MS,
    DEFAULT_RETENTION_MS,
    CompositeCursorSpec,
    prune_account_records_from_latest_in_tx,
    prune_account_records_in_tx,
    query_composite_cursor_page_in_tx,
)
from backend.store.redeem_codes import sync_eligible_redeem_ledgers_in_tx
from backend.store.session import (
    ACTIVE_RUN_STATUSES,
    _UNSET,
    DatabaseSession,
    append_retired_epoch,
    build_runtime_metadata,
    default_role_card,
    merge_circuit_breaker_meta,
    verify_or_bind_epoch_in_tx,
)

EVENT_HISTORY_PAGINATION_SPEC = CompositeCursorSpec(
    table="evt_history",
    ts_column="ts",
    cursor_prefix="v2",
    entity_label="事件",
    missing_anchor_message="事件游标指向的历史记录已被清理或不存在",
    select_columns="seq, event_id, epoch, ts, module, status, title, desc, payload_json",
    max_retained_rows=10_000,
    max_limit=500,
    retention_ms=DEFAULT_RETENTION_MS,
    display_window_ms=DEFAULT_DISPLAY_WINDOW_MS,
    include_retained_bounds=True,
    epoch_fallback_from_retained=True,
)


class RuntimeSnapshotEventRepository:
    """域 3：运行快照、安全熔断、聊天状态与事件历史（72h/10k 惰性 GC）子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _prune_account_events_in_tx(
        conn: sqlite3.Connection, account_id: int, cutoff_ts: int
    ) -> None:
        prune_account_records_in_tx(conn, EVENT_HISTORY_PAGINATION_SPEC, account_id, cutoff_ts)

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
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        step_delta = max(1, int(revision_delta))
        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(conn, account_id, epoch, allow_bind=True):
                return 0
            if online or run_status in ACTIVE_RUN_STATUSES:
                conn.execute(
                    "UPDATE game_accounts SET sync_state = 'idle' WHERE id = ? AND sync_state IN ('starting', 'error');",
                    (account_id,),
                )
            cur_row = conn.execute(
                "SELECT revision, scheduler_json FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (
                (int(cur_row["revision"]) + step_delta) if cur_row is not None else step_delta
            )
            if scheduler is _UNSET:
                scheduler_json = (
                    cur_row["scheduler_json"] if cur_row is not None else None
                )
            elif scheduler is None:
                scheduler_json = None
            else:
                scheduler_json = json.dumps(dict(scheduler), ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO runtime_snapshots (
                    account_id, epoch, revision, online, limited, stale, run_status,
                    role_card_json, role_entities_json, modules_json, chat_state_json,
                    runtime_metadata_json, scheduler_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    scheduler_json = excluded.scheduler_json,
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
                    scheduler_json,
                    ts_ms,
                ),
            )
        return next_rev

    def update_runtime_snapshot_scheduler(
        self,
        account_id: int,
        scheduler: Mapping[str, Any] | None,
        *,
        updated_at: int | None = None,
        run_status: str | None = None,
    ) -> int | None:
        """原地更新 runtime_snapshots.scheduler_json 并递增 revision（默认不改变 online/run_status/modules_json）。"""
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        scheduler_json = (
            json.dumps(dict(scheduler), ensure_ascii=False) if scheduler is not None else None
        )
        with self._session.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            cur_row = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            if cur_row is None:
                next_rev = 1
                role_card_json = json.dumps(
                    default_role_card(str(acc["server_name"])), ensure_ascii=False
                )
                epoch = str(acc["active_epoch"] or "ep-0")
                init_status = str(run_status or "stopped")
                init_online = 1 if init_status == "running" else 0
                conn.execute(
                    """
                    INSERT INTO runtime_snapshots (
                        account_id, epoch, revision, online, limited, stale, run_status,
                        role_card_json, role_entities_json, modules_json, chat_state_json,
                        runtime_metadata_json, scheduler_json, updated_at
                    ) VALUES (?, ?, ?, ?, 0, 0, ?, ?, NULL, '{}', '{}', NULL, ?, ?);
                    """,
                    (
                        account_id,
                        epoch,
                        next_rev,
                        init_online,
                        init_status,
                        role_card_json,
                        scheduler_json,
                        ts_ms,
                    ),
                )
                return next_rev
            next_rev = int(cur_row["revision"]) + 1
            if run_status is not None:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET scheduler_json = ?, run_status = ?, revision = ?, updated_at = ?
                    WHERE account_id = ?;
                    """,
                    (scheduler_json, str(run_status), next_rev, ts_ms, account_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE runtime_snapshots
                    SET scheduler_json = ?, revision = ?, updated_at = ?
                    WHERE account_id = ?;
                    """,
                    (scheduler_json, next_rev, ts_ms, account_id),
                )
            return next_rev

    def get_runtime_snapshot(self, account_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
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
                **build_runtime_metadata(None, "stopped", self._session.now_ms()),
                "roleCard": default_role_card(str(acc["server_name"])),
                "roleEntities": None,
                "modules": {},
                "chatState": {},
                "scheduler": None,
                "updatedAt": 0,
            }
        raw_scheduler_json = (
            row["scheduler_json"] if "scheduler_json" in row.keys() else None
        )
        return {
            "accountId": int(row["account_id"]),
            "epoch": str(row["epoch"]),
            "revision": int(row["revision"]),
            "online": bool(row["online"]),
            "limited": bool(row["limited"]),
            "stale": bool(row["stale"]),
            "runStatus": str(row["run_status"]),
            **build_runtime_metadata(
                row["runtime_metadata_json"], str(row["run_status"]), self._session.now_ms()
            ),
            "roleCard": json.loads(row["role_card_json"]),
            "roleEntities": (
                json.loads(row["role_entities_json"]) if row["role_entities_json"] else None
            ),
            "modules": json.loads(row["modules_json"]),
            "chatState": json.loads(row["chat_state_json"]),
            "scheduler": json.loads(raw_scheduler_json) if raw_scheduler_json else None,
            "updatedAt": int(row["updated_at"]),
        }

    def reset_runtime_snapshot_for_rebind(
        self, account_id: int, *, new_epoch: str
    ) -> int | None:
        """切换引擎类型时停止旧运行态、复位 is_started=0、分配新 epoch 并彻底净空旧引擎残留快照与事件流。"""
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch, retired_epochs_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None
            prev_ep = str(acc["active_epoch"] or "ep-0")
            next_retired = append_retired_epoch(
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
            # 清理旧引擎残留事件、波次日志与活动排产投影，避免切换引擎后混入旧会话残留数据
            conn.execute("DELETE FROM evt_history WHERE account_id = ?;", (account_id,))
            conn.execute("DELETE FROM wave_logs WHERE account_id = ?;", (account_id,))
            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;", (account_id,)
            )
            cur = conn.execute(
                "SELECT revision FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            next_rev = (int(cur["revision"]) + 1) if cur is not None else 1
            run_st = "stopped"
            role_card_json = json.dumps(
                default_role_card(str(acc["server_name"])), ensure_ascii=False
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
                    scheduler_json = NULL,
                    updated_at = excluded.updated_at;
                """,
                (account_id, new_epoch, next_rev, run_st, role_card_json, now_ms),
            )
            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
        return next_rev

    def freeze_runtime_snapshot(
        self,
        account_id: int,
        *,
        scheduler: Mapping[str, Any] | None = _UNSET,
    ) -> int | None:
        """冻结最后一份运行快照（online=0, run_status='stopped'），完整保留快照载荷、调度态与最后时间戳。"""
        with self._session.transaction() as conn:
            row = conn.execute(
                "SELECT revision, scheduler_json FROM runtime_snapshots WHERE account_id = ?;",
                (account_id,),
            ).fetchone()
            if row is None:
                return None
            next_rev = int(row["revision"]) + 1
            if scheduler is _UNSET:
                next_scheduler_json = row["scheduler_json"]
            elif scheduler is None:
                next_scheduler_json = None
            else:
                next_scheduler_json = json.dumps(dict(scheduler), ensure_ascii=False)
            conn.execute(
                """
                UPDATE runtime_snapshots
                SET online = 0, run_status = 'stopped', runtime_metadata_json = NULL,
                    scheduler_json = ?, revision = ?
                WHERE account_id = ?;
                """,
                (next_scheduler_json, next_rev, account_id),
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
        now_ms = int(ts) if ts is not None else self._session.now_ms()
        clean_reason = (
            str(reason or "触发安全熔断保护性停机").strip() or "触发安全熔断保护性停机"
        )
        clean_epoch = str(epoch or "").strip()

        with self._session.transaction() as conn:
            acc = conn.execute(
                "SELECT id, server_name, active_epoch FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return None

            resolved_epoch = clean_epoch or str(acc["active_epoch"] or "ep-0")
            if resolved_epoch == "ep-0":
                resolved_epoch = f"err-{account_id}-{now_ms}"
            elif clean_epoch and not verify_or_bind_epoch_in_tx(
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
                    default_role_card(str(acc["server_name"])), ensure_ascii=False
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
            prune_account_records_from_latest_in_tx(
                conn, EVENT_HISTORY_PAGINATION_SPEC, account_id, now_ms
            )

        return {
            "accountId": account_id,
            "epoch": resolved_epoch,
            "revision": next_rev,
            "eventSeq": evt_seq,
        }

    def query_evt_history(
        self,
        account_id: int,
        *,
        direction: str = "older",
        limit: int = 200,
        cursor: str | None = None,
        module: str | None = None,
    ) -> dict[str, Any] | None:
        extra_where = ["module = ?"] if module else []
        extra_params = [module] if module else []
        with self._session.transaction() as conn:
            page = query_composite_cursor_page_in_tx(
                conn,
                EVENT_HISTORY_PAGINATION_SPEC,
                account_id=account_id,
                now_ms=self._session.now_ms(),
                direction=direction,
                limit=limit,
                cursor=cursor,
                extra_where=extra_where,
                extra_params=extra_params,
            )
            if page is None:
                return None

            module_counts_rows = conn.execute(
                """
                SELECT module, COUNT(*) AS cnt
                FROM evt_history
                WHERE account_id = ? AND ts >= ?
                GROUP BY module
                ORDER BY cnt DESC, module ASC;
                """,
                (account_id, page.window_cutoff_ts),
            ).fetchall()

        events: list[dict[str, Any]] = []
        for r in page.rows:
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

        return {
            "success": True,
            "protocol": 2,
            "epoch": page.epoch,
            "events": events,
            "nextCursor": page.next_cursor,
            "liveCursor": page.live_cursor,
            "hasMore": page.has_more,
            "availableFrom": page.available_from,
            "retainedFrom": page.retained_from,
            "retainedTo": page.retained_to,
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
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(conn, account_id, epoch, allow_bind=False):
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
        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(conn, account_id, epoch, allow_bind=False):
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
            prune_account_records_from_latest_in_tx(
                conn, EVENT_HISTORY_PAGINATION_SPEC, account_id, ts
            )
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
        with self._session.transaction() as conn:
            for item in events:
                item_epoch = str(item["epoch"])
                if not verify_or_bind_epoch_in_tx(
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
            prune_account_records_from_latest_in_tx(
                conn,
                EVENT_HISTORY_PAGINATION_SPEC,
                account_id,
                max(int(item["ts"]) for item in events),
            )
        return seqs
