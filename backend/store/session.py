"""SQLite WAL 共享会话、事务并发锁、Schema 迁移与跨仓储公共辅助契约。"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
ACTIVE_RUN_STATUSES = frozenset({"running", "cooling", "yielding", "paused", "resting"})
VALID_REDEEM_LEDGER_STATUSES = frozenset(
    {"pending", "redeemed", "skipped_expired", "skipped_claimed", "failed"}
)
_UNSET: Any = object()
CIRCUIT_BREAKER_RESERVED_META_KEYS: frozenset[str] = frozenset(
    {"faultCode", "snapshotPath", "stage"}
)

_CONFLICT_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "starting": "启动同步中",
}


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
    scheduler_json TEXT,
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

CREATE TABLE IF NOT EXISTS wave_logs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    wave_id TEXT NOT NULL,
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    epoch TEXT NOT NULL,
    day_key TEXT NOT NULL DEFAULT '',
    wave_no INTEGER NOT NULL DEFAULT 1,
    wake_kind TEXT NOT NULL DEFAULT 'regular',
    status TEXT NOT NULL DEFAULT 'running',
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    updated_at INTEGER NOT NULL,
    active_duration_ms INTEGER NOT NULL DEFAULT 0,
    total_duration_ms INTEGER NOT NULL DEFAULT 0,
    wait_duration_ms INTEGER NOT NULL DEFAULT 0,
    hud_gate_duration_ms INTEGER NOT NULL DEFAULT 0,
    rounds_started INTEGER NOT NULL DEFAULT 0,
    yield_count INTEGER NOT NULL DEFAULT 0,
    pause_count INTEGER NOT NULL DEFAULT 0,
    action_count INTEGER NOT NULL DEFAULT 0,
    noop_count INTEGER NOT NULL DEFAULT 0,
    issue_count INTEGER NOT NULL DEFAULT 0,
    modules_json TEXT NOT NULL DEFAULT '[]',
    payload_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(account_id, wave_id)
);

CREATE INDEX IF NOT EXISTS idx_wave_logs_account_started_seq
    ON wave_logs(account_id, started_at DESC, seq DESC);

CREATE INDEX IF NOT EXISTS idx_wave_logs_account_day_no
    ON wave_logs(account_id, day_key, wave_no DESC);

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
    module_states_json TEXT NOT NULL DEFAULT '{}',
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
    paused_tasks_json TEXT NOT NULL DEFAULT '[]',
    verified_auto_gather_scenes_json TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS homeland_cobweb_cache (
    account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
    row_idx INTEGER NOT NULL,
    col_idx INTEGER NOT NULL,
    item_name TEXT NOT NULL,
    item_level INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (account_id, row_idx, col_idx)
);
"""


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
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(runtime_snapshots);")
                }
                if "runtime_metadata_json" not in snapshot_cols:
                    conn.execute(
                        "ALTER TABLE runtime_snapshots ADD COLUMN runtime_metadata_json TEXT;"
                    )
                if "scheduler_json" not in snapshot_cols:
                    conn.execute(
                        "ALTER TABLE runtime_snapshots ADD COLUMN scheduler_json TEXT;"
                    )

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

                daily_ledger_cols = {
                    str(r["name"])
                    for r in conn.execute(
                        "PRAGMA table_info(real_engine_daily_ledgers);"
                    ).fetchall()
                }
                if "module_states_json" not in daily_ledger_cols:
                    conn.execute(
                        "ALTER TABLE real_engine_daily_ledgers ADD COLUMN module_states_json TEXT NOT NULL DEFAULT '{}';"
                    )

                wave_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(wave_logs);").fetchall()
                }
                if "day_key" not in wave_cols:
                    conn.execute(
                        "ALTER TABLE wave_logs ADD COLUMN day_key TEXT NOT NULL DEFAULT '';"
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_wave_logs_account_day_no
                            ON wave_logs(account_id, day_key, wave_no DESC);
                        """
                    )
                missing_day_rows = conn.execute(
                    "SELECT seq, started_at FROM wave_logs WHERE day_key = '';"
                ).fetchall()
                if missing_day_rows:
                    conn.executemany(
                        "UPDATE wave_logs SET day_key = ? WHERE seq = ?;",
                        [
                            (
                                datetime.fromtimestamp(
                                    int(r["started_at"]) / 1000.0, tz=SHANGHAI_TZ
                                ).strftime("%Y-%m-%d"),
                                int(r["seq"]),
                            )
                            for r in missing_day_rows
                        ],
                    )

                runtime_state_cols = {
                    str(r["name"])
                    for r in conn.execute(
                        "PRAGMA table_info(real_engine_runtime_state);"
                    ).fetchall()
                }
                if "paused_tasks_json" not in runtime_state_cols:
                    conn.execute(
                        "ALTER TABLE real_engine_runtime_state ADD COLUMN paused_tasks_json TEXT NOT NULL DEFAULT '[]';"
                    )
                if "verified_auto_gather_scenes_json" not in runtime_state_cols:
                    conn.execute(
                        "ALTER TABLE real_engine_runtime_state ADD COLUMN verified_auto_gather_scenes_json TEXT NOT NULL DEFAULT '[]';"
                    )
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
