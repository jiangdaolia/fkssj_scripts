"""SQLite WAL 共享会话、事务并发锁与跨仓储公共辅助契约。"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from zoneinfo import ZoneInfo

from backend.store.circuit_breaker_meta import (
    CIRCUIT_BREAKER_RESERVED_META_KEYS as CIRCUIT_BREAKER_RESERVED_META_KEYS,
    filter_circuit_breaker_extra_meta as filter_circuit_breaker_extra_meta,
    merge_circuit_breaker_meta as merge_circuit_breaker_meta,
)
from backend.store.migrations import (
    SCHEMA_DDL as SCHEMA_DDL,
    apply_schema_and_migrations,
)

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
ACTIVE_RUN_STATUSES = frozenset({"running", "cooling", "yielding", "paused", "resting"})
VALID_REDEEM_LEDGER_STATUSES = frozenset(
    {"pending", "redeemed", "skipped_expired", "skipped_claimed", "failed"}
)
_UNSET: Any = object()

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


def default_now_ms() -> int:
    return int(time.time() * 1000)


def default_role_card(server_name: str = "") -> dict[str, Any]:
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


def derive_runtime_statuses(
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


def build_runtime_metadata(raw: str | None, status: str, now_ms: int) -> dict[str, Any]:
    metadata = json.loads(raw) if raw else {}
    return {
        "startupReadyAtMs": metadata.get("startupReadyAtMs") if status == "running" else None,
        "startupGraceWaiting": (
            bool(metadata.get("startupGraceWaiting")) if status == "running" else False
        ),
        "serverNowMs": now_ms,
        "yieldReason": metadata.get("yieldReason") if status == "yielding" else None,
        "yieldSource": metadata.get("yieldSource") if status == "yielding" else None,
        "yieldForegroundApp": metadata.get("yieldForegroundApp") if status == "yielding" else None,
    }


def build_scheduler_summary(raw_scheduler_json: str | None) -> dict[str, Any] | None:
    """从 runtime_snapshots.scheduler_json 提炼首页角色卡片所需的极简调度摘要。"""
    if not raw_scheduler_json:
        return None
    try:
        data = json.loads(raw_scheduler_json)
    except Exception:
        return None
    if not isinstance(data, Mapping):
        return None
    tasks = data.get("tasks")
    bootstraps = data.get("bootstrapTasks")
    task_list = tasks if isinstance(tasks, list) else []
    boot_list = bootstraps if isinstance(bootstraps, list) else []
    paused_count = sum(
        1
        for item in task_list
        if isinstance(item, Mapping)
        and item.get("state") == "suspended"
        and item.get("reason") == "manual_paused"
    )
    degraded_count = sum(
        1
        for item in (*task_list, *boot_list)
        if isinstance(item, Mapping)
        and item.get("state") == "suspended"
        and item.get("reason") == "degraded"
    )
    return {
        "queueState": str(data.get("queueState") or "idle"),
        "runningTaskId": data.get("runningTaskId"),
        "runningDisplayName": data.get("runningDisplayName"),
        "nextWakeAtMs": data.get("nextWakeAtMs"),
        "nextWakeKind": data.get("nextWakeKind"),
        "pausedCount": paused_count,
        "degradedCount": degraded_count,
    }


def parse_retired_epochs_strict(
    raw_json: str | None,
    *,
    account_id: int,
    incoming_epoch: str,
) -> set[str] | None:
    """严格解析 `retired_epochs_json`：损坏或非 list 时记录 ERROR 并返回 None（fail-closed）。"""
    try:
        parsed = json.loads(raw_json or "[]")
    except Exception as exc:
        logger.error(
            "Corrupted retired_epochs_json for account_id=%s; rejecting epoch=%r (fail-closed): %s",
            account_id,
            incoming_epoch,
            exc,
        )
        return None
    if not isinstance(parsed, list):
        logger.error(
            "Unexpected non-list retired_epochs_json (%s) for account_id=%s; rejecting epoch=%r (fail-closed)",
            type(parsed).__name__,
            account_id,
            incoming_epoch,
        )
        return None
    return {str(item) for item in parsed if item is not None}


def append_retired_epoch(raw_json: str | None, old_epoch: str | None) -> str:
    try:
        parsed = json.loads(raw_json or "[]")
    except Exception as exc:
        logger.warning(
            "Failed to parse retired_epochs_json; rebuilding retired epoch list: raw=%r error=%s",
            raw_json,
            exc,
        )
        items: list[Any] = []
    else:
        if not isinstance(parsed, list):
            logger.warning(
                "Unexpected non-list retired_epochs_json (%s); rebuilding retired epoch list: raw=%r",
                type(parsed).__name__,
                raw_json,
            )
            items = []
        else:
            items = parsed
    cleaned = [str(x) for x in items if x and str(x) != "ep-0"]
    if old_epoch and old_epoch != "ep-0" and old_epoch not in cleaned:
        cleaned.append(old_epoch)
    if len(cleaned) > 64:
        cleaned = cleaned[-64:]
    return json.dumps(cleaned, ensure_ascii=False)


def verify_or_bind_epoch_in_tx(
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
    retired_set = parse_retired_epochs_strict(
        acc["retired_epochs_json"],
        account_id=account_id,
        incoming_epoch=clean_incoming,
    )
    if retired_set is None:
        return False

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
        next_retired = append_retired_epoch(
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


class DatabaseSession:
    """共享的 SQLite WAL 连接配置、幂等迁移与进程内事务并发锁管理器。"""

    def __init__(
        self,
        db_path: Path,
        *,
        clock: Callable[[], int] | None = None,
        open_connection_fn: Callable[[], sqlite3.Connection] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock: Callable[[], int] = clock or default_now_ms
        self._tx_lock = threading.RLock()
        self._open_connection_fn = open_connection_fn or self.open_raw_connection

    @property
    def tx_lock(self) -> threading.RLock:
        return self._tx_lock

    @property
    def clock(self) -> Callable[[], int]:
        return self._clock

    def now_ms(self) -> int:
        return int(self._clock())

    def open_raw_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_connection_fn()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._tx_lock:
            conn = self._open_connection_fn()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self._tx_lock:
            with self.connection() as conn:
                apply_schema_and_migrations(conn)
                conn.commit()

    def get_database_health(self) -> dict[str, Any]:
        with self.connection() as conn:
            journal_mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
            foreign_keys = bool(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            table_counts = {
                "accounts": int(
                    conn.execute("SELECT COUNT(*) FROM game_accounts;").fetchone()[0]
                ),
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
