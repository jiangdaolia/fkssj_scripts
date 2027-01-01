"""波次执行日志子仓储：按波次持久化执行明细、实际/总耗时与异常问题（72h/2000 波惰性 GC + 近 24h 展示窗）。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Mapping, Sequence

from backend.store.cursor_pagination import (
    DEFAULT_DISPLAY_WINDOW_MS,
    DEFAULT_RETENTION_MS,
    CompositeCursorSpec,
    prune_account_records_from_latest_in_tx,
    prune_account_records_in_tx,
    query_composite_cursor_page_in_tx,
)
from backend.store.session import SHANGHAI_TZ, DatabaseSession, verify_or_bind_epoch_in_tx

WAVE_LOG_RETENTION_MS = DEFAULT_RETENTION_MS
WAVE_LOG_DISPLAY_WINDOW_MS = DEFAULT_DISPLAY_WINDOW_MS
WAVE_LOG_MAX_RETAINED_ROWS = 2000

WAVE_LOG_PAGINATION_SPEC = CompositeCursorSpec(
    table="wave_logs",
    ts_column="started_at",
    cursor_prefix="w2",
    entity_label="波次",
    missing_anchor_message="波次游标指向的记录已被清理或不存在",
    select_columns="*",
    max_retained_rows=WAVE_LOG_MAX_RETAINED_ROWS,
    max_limit=200,
    retention_ms=WAVE_LOG_RETENTION_MS,
    display_window_ms=WAVE_LOG_DISPLAY_WINDOW_MS,
    include_retained_bounds=False,
    epoch_fallback_from_retained=False,
)


def _shanghai_day_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


def _normalize_modules(modules: Sequence[str] | None) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in modules or ():
        name = str(raw or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        cleaned.append(name)
    return cleaned


def _row_to_wave_dict(row: sqlite3.Row) -> dict[str, Any]:
    try:
        modules = json.loads(row["modules_json"] or "[]")
        if not isinstance(modules, list):
            modules = []
    except (TypeError, ValueError):
        modules = []
    try:
        payload = json.loads(row["payload_json"] or "{}")
        if not isinstance(payload, dict):
            payload = {}
    except (TypeError, ValueError):
        payload = {}

    ended_raw = row["ended_at"]
    started_val = int(row["started_at"])
    raw_day_key = row["day_key"] if "day_key" in row.keys() else ""
    day_key = str(raw_day_key or "").strip() or _shanghai_day_key(started_val)
    return {
        "waveId": str(row["wave_id"]),
        "seq": int(row["seq"]),
        "epoch": str(row["epoch"]),
        "dayKey": day_key,
        "waveNo": int(row["wave_no"]),
        "wakeKind": str(row["wake_kind"]),
        "status": str(row["status"]),
        "startedAt": started_val,
        "endedAt": int(ended_raw) if ended_raw is not None else None,
        "updatedAt": int(row["updated_at"]),
        "activeDurationMs": int(row["active_duration_ms"]),
        "totalDurationMs": int(row["total_duration_ms"]),
        "waitDurationMs": int(row["wait_duration_ms"]),
        "hudGateDurationMs": int(row["hud_gate_duration_ms"]),
        "roundsStarted": int(row["rounds_started"]),
        "yieldCount": int(row["yield_count"]),
        "pauseCount": int(row["pause_count"]),
        "reconnectCount": int(payload.get("reconnectCount", 0) or 0),
        "hudGateRuns": int(payload.get("hudGateRuns", 0) or 0),
        "actionCount": int(row["action_count"]),
        "noopCount": int(row["noop_count"]),
        "issueCount": int(row["issue_count"]),
        "modules": [str(m) for m in modules if str(m).strip()],
        "tasks": list(payload.get("tasks") or []),
        "issues": list(payload.get("issues") or []),
        "interrupts": list(payload.get("interrupts") or []),
        "nextState": str(payload.get("nextState") or ""),
        "nextWakeAt": (
            int(payload["nextWakeAt"])
            if payload.get("nextWakeAt") is not None
            else None
        ),
        "nextWakeKind": payload.get("nextWakeKind"),
    }


class WaveLogRepository:
    """按波次存储与查询执行明细、耗时分解与异常现场。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _prune_account_waves_in_tx(
        conn: sqlite3.Connection, account_id: int, cutoff_ts: int
    ) -> None:
        prune_account_records_in_tx(conn, WAVE_LOG_PAGINATION_SPEC, account_id, cutoff_ts)

    def next_daily_wave_no(self, account_id: int, *, started_at_ms: int) -> int:
        """按 Asia/Shanghai 自然日（锚定开始时刻）为单个角色档案分配连续波次编号；突发异常不占号。"""
        day_key = _shanghai_day_key(int(started_at_ms))
        with self._session.connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(MAX(wave_no), 0) AS max_no
                FROM wave_logs
                WHERE account_id = ?
                  AND day_key = ?
                  AND wake_kind != 'incident';
                """,
                (account_id, day_key),
            ).fetchone()
        max_no = int(row["max_no"]) if row is not None and row["max_no"] is not None else 0
        return max_no + 1

    def upsert_wave_log(
        self,
        account_id: int,
        *,
        wave_id: str,
        epoch: str,
        wave_no: int,
        wake_kind: str,
        status: str,
        started_at: int,
        ended_at: int | None = None,
        updated_at: int | None = None,
        active_duration_ms: int = 0,
        total_duration_ms: int = 0,
        wait_duration_ms: int = 0,
        hud_gate_duration_ms: int = 0,
        rounds_started: int = 0,
        yield_count: int = 0,
        pause_count: int = 0,
        action_count: int = 0,
        noop_count: int = 0,
        issue_count: int = 0,
        modules: Sequence[str] | None = None,
        payload: Mapping[str, Any] | None = None,
        allow_bind_epoch: bool = False,
    ) -> int:
        clean_wave_id = str(wave_id or "").strip()
        if not clean_wave_id:
            return 0
        now_ms = int(updated_at) if updated_at is not None else self._session.now_ms()
        norm_modules = _normalize_modules(modules)
        modules_json = json.dumps(norm_modules, ensure_ascii=False)
        payload_json = json.dumps(dict(payload or {}), ensure_ascii=False)
        resolved_wake = str(wake_kind or "regular")
        resolved_wave_no = 0 if resolved_wake == "incident" else max(1, int(wave_no))
        resolved_day_key = _shanghai_day_key(int(started_at))

        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=allow_bind_epoch
            ):
                return 0
            conn.execute(
                """
                INSERT INTO wave_logs (
                    wave_id, account_id, epoch, day_key, wave_no, wake_kind, status,
                    started_at, ended_at, updated_at,
                    active_duration_ms, total_duration_ms, wait_duration_ms, hud_gate_duration_ms,
                    rounds_started, yield_count, pause_count,
                    action_count, noop_count, issue_count,
                    modules_json, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account_id, wave_id) DO UPDATE SET
                    epoch = excluded.epoch,
                    day_key = excluded.day_key,
                    wave_no = excluded.wave_no,
                    wake_kind = excluded.wake_kind,
                    status = excluded.status,
                    started_at = excluded.started_at,
                    ended_at = excluded.ended_at,
                    updated_at = excluded.updated_at,
                    active_duration_ms = excluded.active_duration_ms,
                    total_duration_ms = excluded.total_duration_ms,
                    wait_duration_ms = excluded.wait_duration_ms,
                    hud_gate_duration_ms = excluded.hud_gate_duration_ms,
                    rounds_started = excluded.rounds_started,
                    yield_count = excluded.yield_count,
                    pause_count = excluded.pause_count,
                    action_count = excluded.action_count,
                    noop_count = excluded.noop_count,
                    issue_count = excluded.issue_count,
                    modules_json = excluded.modules_json,
                    payload_json = excluded.payload_json;
                """,
                (
                    clean_wave_id,
                    account_id,
                    str(epoch),
                    resolved_day_key,
                    resolved_wave_no,
                    resolved_wake,
                    str(status or "running"),
                    int(started_at),
                    int(ended_at) if ended_at is not None else None,
                    now_ms,
                    max(0, int(active_duration_ms)),
                    max(0, int(total_duration_ms)),
                    max(0, int(wait_duration_ms)),
                    max(0, int(hud_gate_duration_ms)),
                    max(0, int(rounds_started)),
                    max(0, int(yield_count)),
                    max(0, int(pause_count)),
                    max(0, int(action_count)),
                    max(0, int(noop_count)),
                    max(0, int(issue_count)),
                    modules_json,
                    payload_json,
                ),
            )
            seq_row = conn.execute(
                "SELECT seq FROM wave_logs WHERE account_id = ? AND wave_id = ?;",
                (account_id, clean_wave_id),
            ).fetchone()
            seq = int(seq_row["seq"]) if seq_row is not None else 0
            prune_account_records_from_latest_in_tx(
                conn, WAVE_LOG_PAGINATION_SPEC, account_id, int(started_at)
            )
        return seq

    @staticmethod
    def _row_has_module(row: sqlite3.Row, module_name: str) -> bool:
        try:
            c_mods = json.loads(row["modules_json"] or "[]")
        except (TypeError, ValueError):
            return False
        return isinstance(c_mods, list) and module_name in c_mods

    def query_wave_logs(
        self,
        account_id: int,
        *,
        direction: str = "older",
        limit: int = 50,
        cursor: str | None = None,
        module: str | None = None,
        issues_only: bool = False,
    ) -> dict[str, Any] | None:
        clean_mod = str(module or "").strip() or None
        extra_where = ["(issue_count > 0 OR status = 'circuit_breaker')"] if issues_only else []
        predicate = (
            (lambda cand: self._row_has_module(cand, clean_mod))
            if clean_mod is not None
            else None
        )

        with self._session.transaction() as conn:
            page = query_composite_cursor_page_in_tx(
                conn,
                WAVE_LOG_PAGINATION_SPEC,
                account_id=account_id,
                now_ms=self._session.now_ms(),
                direction=direction,
                limit=limit,
                cursor=cursor,
                extra_where=extra_where,
                row_predicate=predicate,
            )
            if page is None:
                return None

            # 读取近 24h 全量元信息以计算准确的 summary 与各模块波次计数
            window_meta_rows = conn.execute(
                """
                SELECT wake_kind, status, active_duration_ms, issue_count, modules_json
                FROM wave_logs
                WHERE account_id = ? AND started_at >= ?;
                """,
                (account_id, page.window_cutoff_ts),
            ).fetchall()

        module_counts: dict[str, int] = {}
        total_waves_in_scope = 0
        issue_waves_in_scope = 0
        running_waves_in_scope = 0
        completed_duration_sum = 0
        completed_duration_count = 0

        for mr in window_meta_rows:
            try:
                mods = json.loads(mr["modules_json"] or "[]")
                if not isinstance(mods, list):
                    mods = []
            except (TypeError, ValueError):
                mods = []
            norm_mods = [str(m) for m in mods if str(m).strip()]
            for mname in norm_mods:
                module_counts[mname] = module_counts.get(mname, 0) + 1

            if clean_mod is not None and clean_mod not in norm_mods:
                continue

            total_waves_in_scope += 1
            has_issue = (
                int(mr["issue_count"] or 0) > 0
                or str(mr["status"] or "") == "circuit_breaker"
            )
            if has_issue:
                issue_waves_in_scope += 1
            if str(mr["status"] or "") == "running":
                running_waves_in_scope += 1
            elif str(mr["wake_kind"] or "") != "incident":
                completed_duration_sum += max(0, int(mr["active_duration_ms"] or 0))
                completed_duration_count += 1

        waves = [_row_to_wave_dict(r) for r in page.rows]
        avg_active_ms = (
            int(round(completed_duration_sum / completed_duration_count))
            if completed_duration_count > 0
            else 0
        )

        sorted_modules = sorted(
            module_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )
        return {
            "success": True,
            "protocol": 2,
            "epoch": page.epoch,
            "waves": waves,
            "nextCursor": page.next_cursor,
            "liveCursor": page.live_cursor,
            "hasMore": page.has_more,
            "availableFrom": page.available_from,
            "summary": {
                "totalWaves": total_waves_in_scope,
                "issueWaves": issue_waves_in_scope,
                "runningWaves": running_waves_in_scope,
                "avgActiveDurationMs": avg_active_ms,
            },
            "modules": [
                {"module": mod_name, "count": cnt} for mod_name, cnt in sorted_modules
            ],
        }
