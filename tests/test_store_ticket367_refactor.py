"""Ticket #367: SQLite 仓储收口、共享复合游标分页引擎与单任务会话构造器契约测试。"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore


def _create_test_account(store: StateStore, nickname: str = "测试角色", code: str = "acc_1") -> int:
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code=code,
        sort_order=None,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    return int(acc["id"])


def test_config_save_paths_share_single_transaction_and_preserve_rolling_20_revisions(
    tmp_path: Path,
) -> None:
    """save_account_desired_config 与 save_account_config 共用单一保存事务并保持返回契约与 20 版滚动环。"""
    clock_ms = [1_780_000_000_000]
    store = StateStore(tmp_path / "configs.db", clock=lambda: clock_ms[0])
    aid = _create_test_account(store)
    assets = load_static_asset_bundle()

    # 校验不存在账号两条路径均返回 None
    empty_cfg = assets.clone_default_desired_config()
    assert store.save_account_desired_config(99999, empty_cfg) is None
    assert store.save_account_config(99999, desired_config=empty_cfg) is None

    # 交替通过两条入口连续保存 22 次，验证修订号递增、滚动保留最近 20 版及返回字段契约
    for i in range(1, 23):
        clock_ms[0] += 1_000
        cfg = assets.clone_default_desired_config()
        cfg["island"]["cargo"] = bool(i % 2 == 0)
        if i % 2 == 1:
            res = store.save_account_desired_config(
                aid,
                cfg,
                source="desired_api",
                note=f"note-{i}",
            )
            assert res is not None
            assert set(res.keys()) == {
                "accountId",
                "configRevision",
                "desiredConfig",
                "updatedAt",
            }
            assert res["accountId"] == aid
            assert res["configRevision"] == i + 1
            assert res["desiredConfig"]["island"]["cargo"] is False
            assert res["updatedAt"] == clock_ms[0]
        else:
            res = store.save_account_config(
                aid,
                desired_config=cfg,
                source="config_api",
                note=f"note-{i}",
            )
            assert res is not None
            assert set(res.keys()) == {
                "accountId",
                "configRevision",
                "desiredConfig",
                "updatedAt",
                "isStarted",
                "engineBinding",
            }
            assert res["accountId"] == aid
            assert res["configRevision"] == i + 1
            assert res["desiredConfig"]["island"]["cargo"] is True
            assert res["updatedAt"] == clock_ms[0]
            assert res["isStarted"] is False
            assert res["engineBinding"]["engineType"] == "wechat_vision"

    rev_list = store.list_config_revisions(aid)
    assert rev_list is not None
    assert rev_list["currentRevision"] == 23
    assert len(rev_list["revisions"]) == 20
    assert rev_list["revisions"][0]["revision"] == 23
    assert rev_list["revisions"][-1]["revision"] == 4

    # 验证 ConfigRepository 内部仅存在单一保存事务语句，不再双写 INSERT INTO desired_config_revisions
    import backend.store.configs as configs_mod

    src = inspect.getsource(configs_mod)
    assert src.count("INSERT INTO desired_config_revisions") == 1
    assert src.count("DELETE FROM desired_config_revisions") == 1


def test_state_store_facade_preserves_frozen_compatibility_surface(tmp_path: Path) -> None:
    """ADR-0040：StateStore 冻结顶层门面保留全部历史兼容方法且不破坏子仓储装配。"""
    store = StateStore(tmp_path / "facade.db")
    assert store.accounts.session is store.session
    assert store.configs.session is store.session
    assert store.runtime_events.session is store.session
    assert store.wave_logs.session is store.session
    assert store.redeem_codes.session is store.session
    assert store.real_engine.session is store.session
    expected_methods = {
        "list_accounts",
        "get_account",
        "create_account",
        "update_account",
        "reorder_accounts",
        "get_player_records",
        "activate_account_epoch",
        "begin_account_start",
        "complete_account_start_sync",
        "begin_account_stop",
        "complete_account_stop_sync",
        "mark_account_transition_error",
        "set_account_started",
        "delete_account",
        "get_account_card_prefs",
        "save_account_card_prefs",
        "save_account_desired_config",
        "get_account_config",
        "list_config_revisions",
        "save_account_config",
        "get_config_revision_detail",
        "upsert_runtime_snapshot",
        "update_runtime_snapshot_scheduler",
        "get_runtime_snapshot",
        "reset_runtime_snapshot_for_rebind",
        "freeze_runtime_snapshot",
        "trip_circuit_breaker",
        "query_evt_history",
        "update_chat_state",
        "insert_event",
        "insert_events_batch",
        "next_daily_wave_no",
        "upsert_wave_log",
        "query_wave_logs",
        "list_redeem_codes_with_ledgers",
        "get_redeem_code_detail",
        "batch_register_redeem_codes",
        "update_redeem_code",
        "retry_account_redeem_code",
        "delete_redeem_code",
        "list_pending_active_redeem_codes_for_account",
        "upsert_redeem_code",
        "upsert_redeem_ledger",
        "upsert_engine_capabilities",
        "get_engine_capabilities",
        "upsert_scheduling_projection",
        "clear_scheduling_projection",
        "get_scheduling_projection",
        "get_real_engine_daily_ledger",
        "update_real_engine_daily_ledger",
        "get_module_daily_state",
        "update_module_daily_state",
        "get_real_engine_runtime_state",
        "update_real_engine_runtime_state",
        "get_paused_tasks",
        "set_paused_tasks",
        "get_module_cooldowns",
        "update_module_cooldowns",
        "get_homeland_cobweb_cache",
        "upsert_homeland_cobweb_cell",
        "upsert_homeland_cobweb_cells",
        "delete_homeland_cobweb_cell",
        "clear_homeland_cobweb_cache",
        "get_database_health",
        "connection",
        "transaction",
    }
    actual_public = {
        name
        for name, obj in inspect.getmembers(StateStore, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    assert actual_public == expected_methods


def test_circuit_breaker_meta_module_sanitizes_reserved_keys_and_reexports_from_session() -> None:
    """安全熔断元数据清洗独立至 circuit_breaker_meta.py，且 session/database 保持兼容重导出。"""
    from backend.store import database, session
    from backend.store.circuit_breaker_meta import (
        CIRCUIT_BREAKER_RESERVED_META_KEYS,
        filter_circuit_breaker_extra_meta,
        merge_circuit_breaker_meta,
    )

    assert session.CIRCUIT_BREAKER_RESERVED_META_KEYS is CIRCUIT_BREAKER_RESERVED_META_KEYS
    assert session.filter_circuit_breaker_extra_meta is filter_circuit_breaker_extra_meta
    assert session.merge_circuit_breaker_meta is merge_circuit_breaker_meta
    assert database.merge_circuit_breaker_meta is merge_circuit_breaker_meta

    raw_meta = {
        "faultCode": "SPOOFED",
        "snapshotPath": "/spoof.png",
        "stage": "spoof_stage",
        "customKey": "keep_me",
        "attempt": 2,
    }
    assert filter_circuit_breaker_extra_meta(raw_meta) == {
        "customKey": "keep_me",
        "attempt": 2,
    }
    assert filter_circuit_breaker_extra_meta(None) == {}

    merged_omit = merge_circuit_breaker_meta(
        raw_meta,
        fault_code="HUD_UNCLEAN",
        snapshot_path=None,
        stage="exit_gate",
        omit_empty=True,
    )
    assert merged_omit == {
        "customKey": "keep_me",
        "attempt": 2,
        "faultCode": "HUD_UNCLEAN",
        "stage": "exit_gate",
    }

    merged_full = merge_circuit_breaker_meta(
        raw_meta,
        fault_code="",
        snapshot_path=None,
        stage="enter",
        omit_empty=False,
    )
    assert merged_full == {
        "customKey": "keep_me",
        "attempt": 2,
        "faultCode": "",
        "snapshotPath": None,
        "stage": "enter",
    }


def test_migrations_module_handles_legacy_schema_upgrades_and_day_key_backfill(
    tmp_path: Path,
) -> None:
    """建表 DDL 与幂等增量迁移独立至 migrations.py，支持旧库表列补全、兑换台账域迁移与波次日期回填。"""
    import sqlite3

    from backend.store import database, session
    from backend.store.migrations import SCHEMA_DDL, apply_schema_and_migrations

    assert session.SCHEMA_DDL is SCHEMA_DDL
    assert database.SCHEMA_DDL is SCHEMA_DDL

    db_path = tmp_path / "legacy_all.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE game_accounts (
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
        CREATE TABLE runtime_snapshots (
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
        CREATE TABLE redeem_codes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT NOT NULL,
            code_norm TEXT NOT NULL UNIQUE,
            note TEXT NOT NULL DEFAULT '',
            enabled INTEGER NOT NULL DEFAULT 1,
            global_status TEXT NOT NULL DEFAULT 'active',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE redeem_code_ledger (
            code_id INTEGER NOT NULL REFERENCES redeem_codes(id) ON DELETE CASCADE,
            account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
            status TEXT NOT NULL,
            message TEXT NOT NULL DEFAULT '',
            updated_at INTEGER NOT NULL,
            PRIMARY KEY (code_id, account_id)
        );
        CREATE TABLE wave_logs (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            wave_id TEXT NOT NULL,
            account_id INTEGER NOT NULL REFERENCES game_accounts(id) ON DELETE CASCADE,
            epoch TEXT NOT NULL,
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
        CREATE TABLE real_engine_runtime_state (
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
            updated_at INTEGER NOT NULL
        );
        INSERT INTO game_accounts (
            id, nickname, account_code, channel, server_name, server_no,
            engine_binding_json, event_card_prefs_json, desired_config_json,
            created_at, updated_at
        ) VALUES (
            1, '旧号', 'old1', 'wechat', 'S1', '1',
            '{"engineType": "wechat_vision"}', '{}', '{}', 1000, 1000
        );
        INSERT INTO redeem_codes (id, code, code_norm, created_at, updated_at)
        VALUES (10, 'VIP666', 'vip666', 1000, 1000);
        INSERT INTO redeem_code_ledger (code_id, account_id, status, message, updated_at)
        VALUES (10, 1, 'redeemed', 'ok', 2000);
        INSERT INTO wave_logs (wave_id, account_id, epoch, started_at, updated_at)
        VALUES ('w-legacy', 1, 'ep-1', 1778420000000, 1778420005000);
        """
    )
    conn.commit()

    # 连续两次调用验证完全幂等
    apply_schema_and_migrations(conn)
    conn.commit()
    apply_schema_and_migrations(conn)
    conn.commit()

    ledger_row = conn.execute(
        "SELECT domain, status FROM redeem_code_ledger WHERE code_id = 10 AND account_id = 1;"
    ).fetchone()
    assert ledger_row["domain"] == "real"
    assert ledger_row["status"] == "redeemed"

    wave_row = conn.execute("SELECT day_key FROM wave_logs WHERE wave_id = 'w-legacy';").fetchone()
    assert wave_row["day_key"] == "2026-05-10"

    rt_cols = {
        str(r["name"])
        for r in conn.execute("PRAGMA table_info(real_engine_runtime_state);").fetchall()
    }
    assert {"paused_tasks_json", "verified_auto_gather_scenes_json"} <= rt_cols
    conn.close()


def test_shared_composite_cursor_pagination_engine_covers_events_and_waves_equivalently(
    tmp_path: Path,
) -> None:
    """事件流（v2）与波次日志（w2）共用同一复合游标分页引擎：双向翻页、同毫秒 seq 破平、24h 展示窗与 72h 惰性 GC。"""
    import pytest

    from backend.store.cursor_pagination import (
        CompositeCursorSpec,
        format_composite_cursor,
        parse_composite_cursor,
        prune_account_records_in_tx,
    )

    # 1. 游标编解码（含 epoch 内含冒号）与非法格式拦截
    encoded = format_composite_cursor("v2", "real:1:ep-a", 1_790_000_000_000, 42)
    assert encoded == "v2:real:1:ep-a:1790000000000:42"
    parsed = parse_composite_cursor(encoded, expected_prefix="v2", entity_label="事件")
    assert parsed.prefix == "v2"
    assert parsed.epoch == "real:1:ep-a"
    assert parsed.ts == 1_790_000_000_000
    assert parsed.seq == 42

    with pytest.raises(LookupError, match="非法的 v2 事件游标格式"):
        parse_composite_cursor("w2:ep1:100:1", expected_prefix="v2", entity_label="事件")
    with pytest.raises(LookupError, match="非法的 w2 波次游标数值"):
        parse_composite_cursor("w2:ep1:bad:1", expected_prefix="w2", entity_label="波次")

    base_ms = 1_795_000_000_000
    hour_ms = 3600 * 1000
    clock_ms = [base_ms]
    store = StateStore(tmp_path / "pagination.db", clock=lambda: clock_ms[0])
    aid = _create_test_account(store, "分页角色", "pg_1")
    epoch = "real:1:ep-pg"
    assert store.activate_account_epoch(aid, epoch) is True

    # 2. 事件流：注入 >72h（待 GC）、30h 前（72h 内但超出 24h 窗）与近 24h 同毫秒多条事件
    old_gc_ts = base_ms - 80 * hour_ms
    mid_retained_ts = base_ms - 30 * hour_ms
    same_ts = base_ms - 2 * hour_ms
    latest_ts = base_ms - 1 * hour_ms

    store.insert_events_batch(
        aid,
        [
            {"epoch": epoch, "ts": old_gc_ts, "module": "工厂", "status": "info", "title": "超72h", "payload": {}},
            {"epoch": epoch, "ts": mid_retained_ts, "module": "工厂", "status": "info", "title": "30h保留", "payload": {}},
            {"epoch": epoch, "ts": same_ts, "module": "工厂", "status": "info", "title": "同毫秒A", "payload": {}},
            {"epoch": epoch, "ts": same_ts, "module": "农田", "status": "info", "title": "同毫秒B", "payload": {}},
            {"epoch": epoch, "ts": latest_ts, "module": "工厂", "status": "info", "title": "最新", "payload": {}},
        ],
    )

    page1 = store.query_evt_history(aid, direction="older", limit=2)
    assert page1 is not None
    assert page1["epoch"] == epoch
    assert [e["title"] for e in page1["events"]] == ["最新", "同毫秒B"]
    assert page1["hasMore"] is True
    assert page1["availableFrom"] == same_ts
    assert page1["retainedFrom"] == mid_retained_ts
    assert page1["retainedTo"] == latest_ts
    assert page1["liveCursor"] == format_composite_cursor(
        "v2", epoch, latest_ts, page1["events"][0]["seq"]
    )
    assert page1["modules"] == [
        {"module": "工厂", "count": 2},
        {"module": "农田", "count": 1},
    ]

    # older 翻页通过 (ts, seq) 破平正确取到「同毫秒A」且不跨出 24h 展示窗
    page2 = store.query_evt_history(aid, direction="older", limit=2, cursor=page1["nextCursor"])
    assert page2 is not None
    assert [e["title"] for e in page2["events"]] == ["同毫秒A"]
    assert page2["hasMore"] is False

    # newer 反向翻页与顶部空页保留原 cursor
    newer1 = store.query_evt_history(aid, direction="newer", limit=1, cursor=page2["nextCursor"])
    assert newer1 is not None
    assert [e["title"] for e in newer1["events"]] == ["同毫秒B"]
    assert newer1["hasMore"] is True

    newer_top = store.query_evt_history(aid, direction="newer", limit=5, cursor=page1["liveCursor"])
    assert newer_top is not None
    assert newer_top["events"] == []
    assert newer_top["nextCursor"] == page1["liveCursor"]
    assert newer_top["hasMore"] is False

    # 游标越界（30h 前超出 24h 展示窗）与过期 epoch 均抛 LookupError
    with pytest.raises(LookupError, match="近 24 小时"):
        store.query_evt_history(
            aid,
            cursor=format_composite_cursor("v2", epoch, mid_retained_ts, 2),
        )
    with pytest.raises(LookupError, match="epoch 已失效"):
        store.query_evt_history(
            aid,
            cursor=format_composite_cursor("v2", "other-ep", latest_ts, page1["events"][0]["seq"]),
        )

    # 3. 波次日志：同毫秒 seq 破平、双向翻页、72h GC、24h 展示窗与模块/异常过滤
    store.upsert_wave_log(
        aid, wave_id="w-gc", epoch=epoch, wave_no=1, wake_kind="regular",
        status="completed", started_at=old_gc_ts, modules=["工厂"],
    )
    store.upsert_wave_log(
        aid, wave_id="w-30h", epoch=epoch, wave_no=1, wake_kind="regular",
        status="completed", started_at=mid_retained_ts, modules=["工厂"],
    )
    store.upsert_wave_log(
        aid, wave_id="w-a", epoch=epoch, wave_no=1, wake_kind="regular",
        status="completed", started_at=same_ts, active_duration_ms=10_000, modules=["工厂"],
    )
    store.upsert_wave_log(
        aid, wave_id="w-b", epoch=epoch, wave_no=2, wake_kind="regular",
        status="completed_with_issues", started_at=same_ts, active_duration_ms=20_000,
        issue_count=1, modules=["农田", "工厂"],
    )
    store.upsert_wave_log(
        aid, wave_id="w-c", epoch=epoch, wave_no=3, wake_kind="regular",
        status="completed", started_at=latest_ts, active_duration_ms=30_000, modules=["农田"],
    )

    w_p1 = store.query_wave_logs(aid, direction="older", limit=2)
    assert w_p1 is not None
    assert [w["waveId"] for w in w_p1["waves"]] == ["w-c", "w-b"]
    assert w_p1["hasMore"] is True
    assert w_p1["availableFrom"] == same_ts
    assert w_p1["summary"]["totalWaves"] == 3
    assert w_p1["summary"]["issueWaves"] == 1
    assert w_p1["summary"]["avgActiveDurationMs"] == 20_000

    w_p2 = store.query_wave_logs(aid, direction="older", limit=2, cursor=w_p1["nextCursor"])
    assert w_p2 is not None
    assert [w["waveId"] for w in w_p2["waves"]] == ["w-a"]
    assert w_p2["hasMore"] is False

    w_newer = store.query_wave_logs(aid, direction="newer", limit=5, cursor=w_p2["nextCursor"])
    assert w_newer is not None
    assert [w["waveId"] for w in w_newer["waves"]] == ["w-c", "w-b"]
    assert w_newer["hasMore"] is False

    w_newer_empty = store.query_wave_logs(aid, direction="newer", limit=5, cursor=w_p1["liveCursor"])
    assert w_newer_empty is not None
    assert w_newer_empty["waves"] == []
    assert w_newer_empty["nextCursor"] == w_p1["liveCursor"]

    w_mod = store.query_wave_logs(aid, module="工厂", limit=1)
    assert w_mod is not None
    assert [w["waveId"] for w in w_mod["waves"]] == ["w-b"]
    assert w_mod["hasMore"] is True

    # 4. 校验最大条数上限惰性裁剪通过共享原语生效
    cap_spec = CompositeCursorSpec(
        table="evt_history",
        ts_column="ts",
        cursor_prefix="v2",
        entity_label="事件",
        missing_anchor_message="事件游标指向的历史记录已被清理或不存在",
        select_columns="seq, event_id, epoch, ts, module, status, title, desc, payload_json",
        max_retained_rows=2,
        max_limit=500,
    )
    with store.transaction() as conn:
        prune_account_records_in_tx(conn, cap_spec, aid, cutoff_ts=0)
        remaining = conn.execute(
            "SELECT COUNT(*) FROM evt_history WHERE account_id = ?;",
            (aid,),
        ).fetchone()[0]
    assert remaining == 2


def test_real_engine_repository_split_by_table_domain_eliminates_duplicate_long_sql(
    tmp_path: Path,
) -> None:
    """真实引擎仓储按四大表域拆分子包，共享会话且消除重复长列 SELECT/UPSERT SQL。"""
    import pytest

    import backend.store.real_engine as real_engine_pkg
    from backend.store.real_engine import (
        DailyLedgerRepository,
        EngineProjectionRepository,
        HomelandCobwebRepository,
        RealEngineRepository,
        RuntimeStateRepository,
    )

    assert Path(real_engine_pkg.__file__).name == "__init__.py"

    clock_ms = [1_796_000_000_000]
    store = StateStore(tmp_path / "real_engine_split.db", clock=lambda: clock_ms[0])
    aid = _create_test_account(store, "表域测试角色", "re_dom_1")
    assert store.activate_account_epoch(aid, "ep-re-1") is True

    repo = store.real_engine
    assert isinstance(repo, RealEngineRepository)
    assert isinstance(repo.projections, EngineProjectionRepository)
    assert isinstance(repo.daily_ledger, DailyLedgerRepository)
    assert isinstance(repo.runtime_state, RuntimeStateRepository)
    assert isinstance(repo.homeland_cobweb, HomelandCobwebRepository)
    assert {
        repo.session,
        repo.projections.session,
        repo.daily_ledger.session,
        repo.runtime_state.session,
        repo.homeland_cobweb.session,
    } == {store.session}

    # 1. 表域 1：能力投影与排产投影
    repo.projections.upsert_engine_capabilities("wechat_vision", {"island.farm": "connected"})
    assert repo.projections.get_engine_capabilities("wechat_vision") == {
        "island.farm": "connected"
    }
    assert (
        repo.projections.upsert_scheduling_projection(
            aid,
            engine_type="wechat_vision",
            epoch="ep-re-1",
            config_revision=2,
            projection_version=1,
            projection={"groups": ["farm"]},
        )
        is True
    )
    proj = repo.projections.get_scheduling_projection(aid)
    assert proj is not None
    assert proj["projection"] == {"groups": ["farm"]}
    repo.projections.clear_scheduling_projection(aid)
    assert repo.projections.get_scheduling_projection(aid) is None

    # 2. 表域 2：每日台账与模块命名空间日状态
    daily = repo.daily_ledger.update_real_engine_daily_ledger(
        aid,
        day_key="2026-06-01",
        guild_orders_delta=3,
        add_observed_instant_items=["淡水", "木板", "淡水"],
        module_states_patch={"world.radar": {"done": True}},
    )
    assert daily["guildOrdersCompleted"] == 3
    assert daily["observedInstantItems"] == ["淡水", "木板"]
    assert repo.daily_ledger.get_module_daily_state(aid, "world.radar", day_key="2026-06-01") == {
        "done": True
    }
    mod_updated = repo.daily_ledger.update_module_daily_state(
        aid, "world.radar", {"count": 2}, day_key="2026-06-01"
    )
    assert mod_updated == {"done": True, "count": 2}

    # 3. 表域 3：跨轮运行态、暂停任务与模块冷却
    rt = repo.runtime_state.update_real_engine_runtime_state(
        aid,
        last_cooldown_tier="short",
        farm_plots_upsert={1: {"crop": "小麦", "plantedAt": clock_ms[0]}},
        paused_tasks=["island.farm:replant", "island.farm:replant"],
        add_verified_auto_gather_scenes=["fishing"],
    )
    assert rt["lastCooldownTier"] == "short"
    assert rt["farmPlots"]["1"]["crop"] == "小麦"
    assert repo.runtime_state.get_paused_tasks(aid) == ["island.farm:replant"]
    assert rt["verifiedAutoGatherScenes"] == ["fishing"]
    cds = repo.runtime_state.update_module_cooldowns(aid, "island.museum", {"nextDueAt": 999})
    assert cds == {"nextDueAt": 999}
    assert repo.runtime_state.get_module_cooldowns(aid, "island.museum") == {"nextDueAt": 999}

    # 4. 表域 4：家园工坊网状格缓存
    repo.homeland_cobweb.upsert_homeland_cobweb_cell(aid, 0, 1, "渔网", 2)
    count = repo.homeland_cobweb.upsert_homeland_cobweb_cells(
        aid, {(0, 2): ("木材", 3), (1, 0): ("绳索", 1)}
    )
    assert count == 2
    assert repo.homeland_cobweb.get_homeland_cobweb_cache(aid) == {
        (0, 1): ("渔网", 2),
        (0, 2): ("木材", 3),
        (1, 0): ("绳索", 1),
    }
    assert repo.homeland_cobweb.delete_homeland_cobweb_cell(aid, 0, 1) is True
    assert repo.homeland_cobweb.clear_homeland_cobweb_cache(aid) == 2
    with pytest.raises(ValueError):
        repo.homeland_cobweb.upsert_homeland_cobweb_cell(aid, 0, 0, "", 1)

    # 5. 校验重复长 SQL 已收敛：每张宽表仅保留单一列清单与查询定义
    daily_src = inspect.getsource(DailyLedgerRepository)
    runtime_src = inspect.getsource(RuntimeStateRepository)
    assert daily_src.count("FROM real_engine_daily_ledgers") <= 1
    assert runtime_src.count("FROM real_engine_runtime_state") <= 1


def test_standalone_task_session_builder_programmatic_lifecycle_and_thin_cli_adapter(
    tmp_path: Path,
) -> None:
    """单任务会话构造器支持零 argparse 编程复用、资源确定性释放，且 run_task.py 保持轻量 CLI 适配层。"""
    import numpy as np
    import pytest

    from backend.cli import run_task as run_task_mod
    from backend.cli.task_session_builder import (
        StandaloneSessionAbortError,
        StandaloneTaskSessionBuilder,
        StandaloneTaskSessionConfig,
    )
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.runtime.window_mutex import FakeWindowLockProbe
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    template_store = VisionTemplateStore()
    clean = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 140, 160), dtype=np.uint8)
    for name in template_store.clean_hud_anchor_names:
        anchor = template_store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        clean[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anchor.image_bgr
    panel = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 65), dtype=np.uint8)

    observed: dict[str, Any] = {}

    class _BuilderDemoTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="builder.demo:run",
            display_name="构造器演示任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, ctx, *, session=None) -> EntryVerificationResult:
            _ = session
            return EntryVerificationResult.ok(target_name="builder_panel")

        async def execute(self, ctx, *, entry, session=None) -> TaskExecutionDraft:
            from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger

            _ = (entry, session)
            observed["stock"] = dict(ctx.ledger.stock) if ctx.ledger is not None else {}
            ad_ledger = get_rewarded_ad_ledger(ctx)
            observed["max_ads"] = (
                ad_ledger.override_max_ads
                if ad_ledger is not None
                else None
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="builder_ok", before=0, after=1, delta=1),),
            )

        async def withdraw(self, ctx, *, reason: WithdrawReason, session=None) -> None:
            _ = (ctx, reason, session)

    class _BuilderDemoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="builder.demo", target_card="福利")

        def task_units(self):
            return (_BuilderDemoTask(),)

    registry = ModuleRegistry([_BuilderDemoMod()])
    probe = FakeWindowLockProbe(occupied=False)

    # 1. 正常沙盒构造、上下文管理执行与退出后自动释放窗口锁和临时目录
    bundle = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel), ("f2", clean)],
        template_store=template_store,
    )
    cfg = StandaloneTaskSessionConfig(
        task_id="builder.demo:run",
        max_ads=2,
        inject_stock={"木板": 12},
    )
    builder = StandaloneTaskSessionBuilder(
        cfg,
        ports=bundle.ports,
        window_lock_probe=probe,
        registry=registry,
    )
    with builder.build() as session:
        assert probe.probe().occupied is True
        sandbox_root = session.temp_root
        assert sandbox_root.is_dir()
        report = session.run()
        assert report.ok is True
    assert probe.probe().occupied is False
    assert not sandbox_root.exists()
    assert observed["stock"]["木板"] == 12
    assert observed["max_ads"] == 2

    # 2. --persist 指向不存在角色时抛出结构化中断异常，并自动释放窗口锁不泄漏
    empty_db = tmp_path / "empty_persist.db"
    StateStore(empty_db)
    bundle_missing = build_offline_platform_ports(
        frames=[("f0", clean)],
        template_store=template_store,
    )
    with pytest.raises(StandaloneSessionAbortError) as exc_info:
        StandaloneTaskSessionBuilder(
            StandaloneTaskSessionConfig(
                task_id="builder.demo:run",
                persist=True,
                account_id=999,
                db_path=empty_db,
            ),
            ports=bundle_missing.ports,
            window_lock_probe=probe,
            registry=registry,
        ).build()
    assert exc_info.value.error_code == "ACCOUNT_NOT_FOUND"
    assert exc_info.value.exit_code == 2
    assert probe.probe().occupied is False

    # 3. 未知任务与非法 max_ads 均在抢锁前快速失败
    with pytest.raises(StandaloneSessionAbortError) as unk_exc:
        StandaloneTaskSessionBuilder(
            StandaloneTaskSessionConfig(task_id="unknown.task:nope"),
            ports=bundle_missing.ports,
            window_lock_probe=probe,
            registry=registry,
        ).build()
    assert unk_exc.value.error_code == "UNKNOWN_TASK"
    assert unk_exc.value.exit_code == 2

    # 4. 校验 run_task_command 已瘦身为薄命令行适配层（< 200 行）
    run_cmd_lines = len(inspect.getsource(run_task_mod.run_task_command).splitlines())
    assert run_cmd_lines < 200




