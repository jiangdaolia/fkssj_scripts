"""SQLite 本地状态仓建表 DDL 与幂等增量迁移脚本。"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Sequence
from zoneinfo import ZoneInfo

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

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

_COLUMN_MIGRATIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "game_accounts",
        (
            ("sync_state", "TEXT NOT NULL DEFAULT 'idle'"),
            ("active_epoch", "TEXT NOT NULL DEFAULT 'ep-0'"),
            ("epoch_awaiting_bind", "INTEGER NOT NULL DEFAULT 1"),
            ("retired_epochs_json", "TEXT NOT NULL DEFAULT '[]'"),
        ),
    ),
    (
        "runtime_snapshots",
        (
            ("runtime_metadata_json", "TEXT"),
            ("scheduler_json", "TEXT"),
        ),
    ),
    (
        "redeem_codes",
        (
            ("real_status", "TEXT NOT NULL DEFAULT 'active'"),
            ("mock_status", "TEXT NOT NULL DEFAULT 'active'"),
        ),
    ),
    (
        "real_engine_daily_ledgers",
        (("module_states_json", "TEXT NOT NULL DEFAULT '{}'"),),
    ),
    (
        "real_engine_runtime_state",
        (
            ("paused_tasks_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("verified_auto_gather_scenes_json", "TEXT NOT NULL DEFAULT '[]'"),
        ),
    ),
)


def _get_table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {
        str(row["name"])
        for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    }


def _ensure_columns(
    conn: sqlite3.Connection,
    table_name: str,
    columns: Sequence[tuple[str, str]],
) -> set[str]:
    existing_cols = _get_table_columns(conn, table_name)
    for col_name, col_ddl in columns:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl};")
            existing_cols.add(col_name)
    return existing_cols


def _migrate_redeem_code_ledger_domain(conn: sqlite3.Connection) -> None:
    ledger_cols = _get_table_columns(conn, "redeem_code_ledger")
    if not ledger_cols or "domain" in ledger_cols:
        return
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


def _migrate_wave_logs_day_key(conn: sqlite3.Connection) -> None:
    wave_cols = _get_table_columns(conn, "wave_logs")
    if not wave_cols:
        return
    if "day_key" not in wave_cols:
        conn.execute("ALTER TABLE wave_logs ADD COLUMN day_key TEXT NOT NULL DEFAULT '';")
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
                        int(row["started_at"]) / 1000.0, tz=_SHANGHAI_TZ
                    ).strftime("%Y-%m-%d"),
                    int(row["seq"]),
                )
                for row in missing_day_rows
            ],
        )


def apply_schema_and_migrations(conn: sqlite3.Connection) -> None:
    """执行基础 DDL 建表与所有历史库幂等增量迁移（调用方负责提交事务）。"""
    # 若旧库已存在无 domain / day_key 列的表，须先补齐结构再执行含索引的 SCHEMA_DDL
    _migrate_redeem_code_ledger_domain(conn)
    _migrate_wave_logs_day_key(conn)

    conn.executescript(SCHEMA_DDL)
    # executescript commits pending transactions; re-assert foreign_keys on this handle
    conn.execute("PRAGMA foreign_keys = ON;")

    for table_name, columns in _COLUMN_MIGRATIONS:
        _ensure_columns(conn, table_name, columns)

    _migrate_redeem_code_ledger_domain(conn)
    _migrate_wave_logs_day_key(conn)


__all__ = [
    "SCHEMA_DDL",
    "apply_schema_and_migrations",
]
