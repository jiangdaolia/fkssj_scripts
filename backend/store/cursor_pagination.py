"""共享复合游标分页引擎：统一事件流（v2）与波次日志（w2）的 72h 惰性清理、24h 展示窗与双向翻页。"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Sequence

DEFAULT_RETENTION_MS = 72 * 3600 * 1000
DEFAULT_DISPLAY_WINDOW_MS = 24 * 3600 * 1000

_SAFE_SQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class CompositeCursorSpec:
    """描述一张按 (account_id, ts, seq) 复合游标分页并支持 72h/上限惰性清理的表契约。"""

    table: str
    ts_column: str
    cursor_prefix: str
    entity_label: str
    missing_anchor_message: str
    select_columns: str
    max_retained_rows: int
    max_limit: int
    retention_ms: int = DEFAULT_RETENTION_MS
    display_window_ms: int = DEFAULT_DISPLAY_WINDOW_MS
    include_retained_bounds: bool = False
    epoch_fallback_from_retained: bool = False

    def __post_init__(self) -> None:
        if not _SAFE_SQL_IDENTIFIER_RE.match(self.table):
            raise ValueError(f"非法的表名标识: {self.table!r}")
        if not _SAFE_SQL_IDENTIFIER_RE.match(self.ts_column):
            raise ValueError(f"非法的时间戳列名标识: {self.ts_column!r}")
        if self.max_retained_rows < 1:
            raise ValueError(f"max_retained_rows 必须 >= 1: {self.max_retained_rows!r}")
        if self.max_limit < 1:
            raise ValueError(f"max_limit 必须 >= 1: {self.max_limit!r}")


@dataclass(frozen=True)
class ParsedCompositeCursor:
    """解析后的 `<prefix>:<epoch>:<ts>:<seq>` 复合游标三元组。"""

    prefix: str
    epoch: str
    ts: int
    seq: int


@dataclass(frozen=True)
class CursorPageResult:
    """单次复合游标分页查询结果与窗口边界元信息。"""

    epoch: str
    rows: list[sqlite3.Row]
    next_cursor: str | None
    live_cursor: str | None
    has_more: bool
    available_from: int | None
    retained_from: int | None
    retained_to: int | None
    window_cutoff_ts: int
    anchor_now_ms: int


def format_composite_cursor(prefix: str, epoch: str, ts: int, seq: int) -> str:
    """编码 `<prefix>:<epoch>:<ts>:<seq>` 复合游标字符串。"""
    return f"{prefix}:{epoch}:{int(ts)}:{int(seq)}"


def parse_composite_cursor(
    cursor: str,
    *,
    expected_prefix: str,
    entity_label: str,
) -> ParsedCompositeCursor:
    """解析并校验复合游标字符串；格式或数值非法时抛出 LookupError（供路由映射 HTTP 410）。"""
    parts = cursor.split(":")
    if len(parts) < 4 or parts[0] != expected_prefix:
        raise LookupError(f"非法的 {expected_prefix} {entity_label}游标格式")
    try:
        cur_seq = int(parts[-1])
        cur_ts = int(parts[-2])
        cur_epoch = ":".join(parts[1:-2])
    except ValueError as exc:
        raise LookupError(f"非法的 {expected_prefix} {entity_label}游标数值") from exc
    return ParsedCompositeCursor(
        prefix=expected_prefix,
        epoch=cur_epoch,
        ts=cur_ts,
        seq=cur_seq,
    )


def prune_account_records_in_tx(
    conn: sqlite3.Connection,
    spec: CompositeCursorSpec,
    account_id: int,
    cutoff_ts: int,
) -> None:
    """在当前事务内按时间截断与最大保留行数上限执行单角色惰性 GC。"""
    table = spec.table
    ts_col = spec.ts_column
    conn.execute(
        f"DELETE FROM {table} WHERE account_id = ? AND {ts_col} < ?;",
        (account_id, cutoff_ts),
    )
    boundary = conn.execute(
        f"""
        SELECT {ts_col}, seq FROM {table}
        WHERE account_id = ?
        ORDER BY {ts_col} DESC, seq DESC
        LIMIT 1 OFFSET ?;
        """,
        (account_id, spec.max_retained_rows - 1),
    ).fetchone()
    if boundary is not None:
        b_ts = int(boundary[ts_col])
        b_seq = int(boundary["seq"])
        conn.execute(
            f"""
            DELETE FROM {table}
            WHERE account_id = ?
              AND ({ts_col} < ? OR ({ts_col} = ? AND seq < ?));
            """,
            (account_id, b_ts, b_ts, b_seq),
        )


def prune_account_records_from_latest_in_tx(
    conn: sqlite3.Connection,
    spec: CompositeCursorSpec,
    account_id: int,
    fallback_ts: int,
) -> None:
    """以当前角色最新记录时间戳为锚点执行 72h / 最大条数惰性 GC。"""
    max_ts_row = conn.execute(
        f"SELECT MAX({spec.ts_column}) AS max_ts FROM {spec.table} WHERE account_id = ?;",
        (account_id,),
    ).fetchone()
    anchor_ts = (
        int(max_ts_row["max_ts"])
        if max_ts_row is not None and max_ts_row["max_ts"] is not None
        else int(fallback_ts)
    )
    prune_account_records_in_tx(conn, spec, account_id, anchor_ts - spec.retention_ms)


def query_composite_cursor_page_in_tx(
    conn: sqlite3.Connection,
    spec: CompositeCursorSpec,
    *,
    account_id: int,
    now_ms: int,
    direction: str = "older",
    limit: int = 200,
    cursor: str | None = None,
    extra_where: Sequence[str] = (),
    extra_params: Sequence[Any] = (),
    row_predicate: Callable[[sqlite3.Row], bool] | None = None,
) -> CursorPageResult | None:
    """在已开启的事务中执行共享复合游标分页查询（含 72h 惰性 GC、24h 展示窗与锚点校验）。"""
    acc = conn.execute(
        "SELECT id, active_epoch FROM game_accounts WHERE id = ?;",
        (account_id,),
    ).fetchone()
    if acc is None:
        return None

    table = spec.table
    ts_col = spec.ts_column

    max_ts_row = conn.execute(
        f"SELECT MAX({ts_col}) AS max_ts FROM {table} WHERE account_id = ?;",
        (account_id,),
    ).fetchone()
    max_row_ts = (
        int(max_ts_row["max_ts"])
        if max_ts_row is not None and max_ts_row["max_ts"] is not None
        else 0
    )
    anchor_now_ms = max(max_row_ts, int(now_ms))
    gc_cutoff_ts = anchor_now_ms - spec.retention_ms
    window_cutoff_ts = anchor_now_ms - spec.display_window_ms

    prune_account_records_in_tx(conn, spec, account_id, gc_cutoff_ts)

    snap_row = conn.execute(
        "SELECT epoch FROM runtime_snapshots WHERE account_id = ?;",
        (account_id,),
    ).fetchone()

    retained_latest_row: sqlite3.Row | None = None
    retained_oldest_row: sqlite3.Row | None = None
    if spec.include_retained_bounds or spec.epoch_fallback_from_retained:
        retained_latest_row = conn.execute(
            f"""
            SELECT epoch, {ts_col}, seq FROM {table}
            WHERE account_id = ?
            ORDER BY {ts_col} DESC, seq DESC
            LIMIT 1;
            """,
            (account_id,),
        ).fetchone()
    if spec.include_retained_bounds:
        retained_oldest_row = conn.execute(
            f"""
            SELECT {ts_col}, seq FROM {table}
            WHERE account_id = ?
            ORDER BY {ts_col} ASC, seq ASC
            LIMIT 1;
            """,
            (account_id,),
        ).fetchone()

    window_latest_row = conn.execute(
        f"""
        SELECT epoch, {ts_col}, seq FROM {table}
        WHERE account_id = ? AND {ts_col} >= ?
        ORDER BY {ts_col} DESC, seq DESC
        LIMIT 1;
        """,
        (account_id, window_cutoff_ts),
    ).fetchone()
    window_oldest_row = conn.execute(
        f"""
        SELECT {ts_col}, seq FROM {table}
        WHERE account_id = ? AND {ts_col} >= ?
        ORDER BY {ts_col} ASC, seq ASC
        LIMIT 1;
        """,
        (account_id, window_cutoff_ts),
    ).fetchone()

    acc_active_ep = str(acc["active_epoch"] or "ep-0")
    fallback_epoch_row = (
        retained_latest_row if spec.epoch_fallback_from_retained else window_latest_row
    )
    active_epoch = (
        str(snap_row["epoch"])
        if snap_row is not None
        else (
            acc_active_ep
            if acc_active_ep != "ep-0"
            else (str(fallback_epoch_row["epoch"]) if fallback_epoch_row is not None else "ep-0")
        )
    )

    cursor_ts: int | None = None
    cursor_seq: int | None = None
    if cursor:
        parsed = parse_composite_cursor(
            cursor,
            expected_prefix=spec.cursor_prefix,
            entity_label=spec.entity_label,
        )
        if parsed.epoch != active_epoch:
            raise LookupError(f"{spec.entity_label}游标所属 epoch 已失效")
        if parsed.ts < window_cutoff_ts:
            raise LookupError(f"{spec.entity_label}游标已超出近 24 小时展示窗口")

        anchor = conn.execute(
            f"""
            SELECT seq FROM {table}
            WHERE account_id = ? AND seq = ? AND {ts_col} = ? AND {ts_col} >= ?;
            """,
            (account_id, parsed.seq, parsed.ts, window_cutoff_ts),
        ).fetchone()
        if anchor is None:
            raise LookupError(spec.missing_anchor_message)

        cursor_ts = parsed.ts
        cursor_seq = parsed.seq

    where_clauses = ["account_id = ?", f"{ts_col} >= ?"]
    params: list[Any] = [account_id, window_cutoff_ts]
    if extra_where:
        where_clauses.extend(extra_where)
    if extra_params:
        params.extend(extra_params)

    if cursor_ts is not None and cursor_seq is not None:
        if direction == "newer":
            where_clauses.append(f"({ts_col} > ? OR ({ts_col} = ? AND seq > ?))")
            params.extend([cursor_ts, cursor_ts, cursor_seq])
        else:
            where_clauses.append(f"({ts_col} < ? OR ({ts_col} = ? AND seq < ?))")
            params.extend([cursor_ts, cursor_ts, cursor_seq])

    order_sql = "ASC" if direction == "newer" else "DESC"
    fetch_limit = max(1, min(int(limit), spec.max_limit))

    if row_predicate is None:
        rows = conn.execute(
            f"""
            SELECT {spec.select_columns}
            FROM {table}
            WHERE {' AND '.join(where_clauses)}
            ORDER BY {ts_col} {order_sql}, seq {order_sql}
            LIMIT ?;
            """,
            [*params, fetch_limit + 1],
        ).fetchall()
    else:
        candidates = conn.execute(
            f"""
            SELECT {spec.select_columns}
            FROM {table}
            WHERE {' AND '.join(where_clauses)}
            ORDER BY {ts_col} {order_sql}, seq {order_sql};
            """,
            params,
        ).fetchall()
        rows = []
        for cand in candidates:
            if row_predicate(cand):
                rows.append(cand)
                if len(rows) > fetch_limit:
                    break

    has_more = len(rows) > fetch_limit
    page_rows = list(rows[:fetch_limit])
    if direction == "newer":
        page_rows = list(reversed(page_rows))

    next_cursor: str | None = None
    if page_rows:
        tail = page_rows[0] if direction == "newer" else page_rows[-1]
        next_cursor = format_composite_cursor(
            spec.cursor_prefix, active_epoch, int(tail[ts_col]), int(tail["seq"])
        )
    elif direction == "newer" and cursor:
        next_cursor = cursor

    live_cursor: str | None = None
    if window_latest_row is not None:
        live_cursor = format_composite_cursor(
            spec.cursor_prefix,
            active_epoch,
            int(window_latest_row[ts_col]),
            int(window_latest_row["seq"]),
        )

    available_from = int(window_oldest_row[ts_col]) if window_oldest_row is not None else None
    retained_from = (
        int(retained_oldest_row[ts_col]) if retained_oldest_row is not None else None
    )
    retained_to = (
        int(retained_latest_row[ts_col]) if retained_latest_row is not None else None
    )

    return CursorPageResult(
        epoch=active_epoch,
        rows=page_rows,
        next_cursor=next_cursor,
        live_cursor=live_cursor,
        has_more=has_more,
        available_from=available_from,
        retained_from=retained_from,
        retained_to=retained_to,
        window_cutoff_ts=window_cutoff_ts,
        anchor_now_ms=anchor_now_ms,
    )


__all__ = [
    "DEFAULT_DISPLAY_WINDOW_MS",
    "DEFAULT_RETENTION_MS",
    "CompositeCursorSpec",
    "CursorPageResult",
    "ParsedCompositeCursor",
    "format_composite_cursor",
    "parse_composite_cursor",
    "prune_account_records_from_latest_in_tx",
    "prune_account_records_in_tx",
    "query_composite_cursor_page_in_tx",
]
