"""Ticket #47: 每日台账模块命名空间槽位、跨轮冷却隔离与状态仓五域子仓储拆分测试。"""

from __future__ import annotations

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from backend.engine.protocol import EngineSink
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import EngineWindowConflictError, StateStore

SHANGHAI = ZoneInfo("Asia/Shanghai")


def test_legacy_daily_ledger_table_migrates_idempotently_adding_module_states_json_without_data_loss(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_daily_ledger.db"

    # 构造升级前的旧版数据库：已存在 real_engine_daily_ledgers 表与真实台账行，但尚无 module_states_json 列
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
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
        CREATE TABLE real_engine_daily_ledgers (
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
            updated_at INTEGER NOT NULL,
            PRIMARY KEY (account_id, day_key)
        );
        INSERT INTO game_accounts (
            id, nickname, account_code, channel, server_name, server_no,
            engine_binding_json, event_card_prefs_json, desired_config_json,
            created_at, updated_at
        ) VALUES (
            7, '旧库测试角色', 'legacy_07', 'wechat', 'S1', '7',
            '{"engineType": "wechat_vision"}', '{"version": 1, "order": [], "hidden": []}', '{}',
            1700000000000, 1700000000000
        );
        INSERT INTO real_engine_daily_ledgers (
            account_id, day_key, guild_orders_completed, cargo_loads_completed,
            resident_orders_completed, trials_exhausted_json, evening_tasks_claimed,
            fixed_reduction_calibrated, fixed_reduction_secs, reduction_profile_json,
            observed_instant_items_json, updated_at
        ) VALUES (
            7, '2026-05-10', 4, 2, 5, '{"heroExp": true}', 1, 1, 1200,
            '{"commissionSecs": 600}', '["淡水"]', 1778420000000
        );
        """
    )
    conn.commit()
    conn.close()

    # 首次打开完成增量迁移，第二次打开验证完全幂等
    store1 = StateStore(db_path)
    store2 = StateStore(db_path)

    ledger = store2.get_real_engine_daily_ledger(7, day_key="2026-05-10")
    assert ledger["exists"] is True
    assert ledger["guildOrdersCompleted"] == 4
    assert ledger["cargoLoadsCompleted"] == 2
    assert ledger["residentOrdersCompleted"] == 5
    assert ledger["trialsExhausted"] == {"heroExp": True}
    assert ledger["eveningTasksClaimed"] is True
    assert ledger["fixedReductionCalibrated"] is True
    assert ledger["fixedReductionSecs"] == 1200
    assert ledger["reductionProfile"] == {"commissionSecs": 600}
    assert ledger["observedInstantItems"] == ["淡水"]
    assert ledger["moduleStates"] == {}
    assert store1.get_real_engine_daily_ledger(7, day_key="2026-05-11")["moduleStates"] == {}


def _create_real_account(store: StateStore, nickname: str, code: str) -> int:
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code=code,
        sort_order=None,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    return int(acc["id"])


@pytest.mark.asyncio
async def test_module_daily_state_isolated_by_account_day_and_module_and_cascades_on_delete(
    tmp_path: Path,
) -> None:
    # 2026-05-10 23:59:30+08:00（UTC 为 15:59:30）
    clock_box = [int(datetime(2026, 5, 10, 23, 59, 30, tzinfo=SHANGHAI).timestamp() * 1000)]
    db_path = tmp_path / "module_daily_state.db"
    store = StateStore(db_path, clock=lambda: clock_box[0])
    sink = EngineSink(store)

    aid_a = _create_real_account(store, "角色A", "acc_a")
    aid_b = _create_real_account(store, "角色B", "acc_b")

    # 初始为空，空/非法 module_id 必须拒绝
    assert await sink.get_module_daily_state(aid_a, "world.boss") == {}
    with pytest.raises(ValueError):
        await sink.get_module_daily_state(aid_a, "   ")
    with pytest.raises(ValueError):
        await sink.update_module_daily_state(aid_a, "bad:mod", {"count": 1})

    # 同时写入既有首批 10 模块强类型列与多模块 module_states_json，验证完全隔离不互踩
    await sink.increment_guild_orders_completed(aid_a, delta=2)
    res_boss = await sink.update_module_daily_state(
        aid_a, "world.boss", {"attempts": 1, "claimed": False, "lastReward": None}
    )
    assert res_boss == {"attempts": 1, "claimed": False, "lastReward": None}

    res_boss_2 = await sink.update_module_daily_state(
        aid_a, "world.boss", {"attempts": 2, "claimed": True}
    )
    assert res_boss_2 == {"attempts": 2, "claimed": True, "lastReward": None}

    # 同一账号不同模块、相似前缀模块互不串味
    await sink.update_module_daily_state(aid_a, "world.boss.elite", {"attempts": 9})
    await sink.update_module_daily_state(aid_a, "island.museum", {"donations": 3})
    # 不同账号同一模块互不串味
    await sink.update_module_daily_state(aid_b, "world.boss", {"attempts": 7})

    # 更新既有强类型列绝不覆写 module_states_json
    await sink.update_daily_ledger(aid_a, cargo_loads_delta=1)
    # 通过 update_daily_ledger 的 module_states_patch 也能批量更新并支持置 None 清除指定模块
    await sink.update_daily_ledger(
        aid_a,
        module_states_patch={
            "island.museum": {"completed": True},
            "world.boss.elite": None,
        },
    )

    # 重启重开验证持久性、replace 语义与既有列完整性
    reopened_store = StateStore(db_path, clock=lambda: clock_box[0])
    reopened_sink = EngineSink(reopened_store)

    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss") == {
        "attempts": 2,
        "claimed": True,
        "lastReward": None,
    }
    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss.elite") == {}
    assert await reopened_sink.get_module_daily_state(aid_a, "island.museum") == {
        "donations": 3,
        "completed": True,
    }
    assert await reopened_sink.get_module_daily_state(aid_b, "world.boss") == {"attempts": 7}

    replaced = await reopened_sink.update_module_daily_state(
        aid_a, "island.museum", {"reset": True}, replace=True
    )
    assert replaced == {"reset": True}
    assert await reopened_sink.get_module_daily_state(aid_a, "island.museum") == {"reset": True}

    full_ledger_a = await reopened_sink.get_daily_ledger(aid_a)
    assert full_ledger_a["guildOrdersCompleted"] == 2
    assert full_ledger_a["cargoLoadsCompleted"] == 1
    assert full_ledger_a["moduleStates"] == {
        "world.boss": {"attempts": 2, "claimed": True, "lastReward": None},
        "island.museum": {"reset": True},
    }

    # 跨越 Asia/Shanghai 00:00 自动按新日期键隔离，旧日数据完整保留
    clock_box[0] = int(datetime(2026, 5, 11, 0, 0, 5, tzinfo=SHANGHAI).timestamp() * 1000)
    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss") == {}
    assert await reopened_sink.get_module_daily_state(
        aid_a, "world.boss", day_key="2026-05-10"
    ) == {"attempts": 2, "claimed": True, "lastReward": None}

    await reopened_sink.update_module_daily_state(aid_a, "world.boss", {"attempts": 1})
    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss") == {"attempts": 1}

    # 删除角色 A -> 角色 A 的多日台账均随 ON DELETE CASCADE 清空，角色 B 不受影响
    assert reopened_store.delete_account(aid_a) is True
    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss", day_key="2026-05-10") == {}
    assert await reopened_sink.get_module_daily_state(aid_a, "world.boss", day_key="2026-05-11") == {}
    assert await reopened_sink.get_module_daily_state(aid_b, "world.boss", day_key="2026-05-10") == {
        "attempts": 7
    }


@pytest.mark.asyncio
async def test_module_cooldowns_isolated_by_account_and_module_persist_across_midnight_and_cascade(
    tmp_path: Path,
) -> None:
    t0 = int(datetime(2026, 5, 10, 23, 30, 0, tzinfo=SHANGHAI).timestamp() * 1000)
    t_next_day = int(datetime(2026, 5, 11, 8, 0, 0, tzinfo=SHANGHAI).timestamp() * 1000)
    clock_box = [t0]
    db_path = tmp_path / "module_cooldowns.db"

    store = StateStore(db_path, clock=lambda: clock_box[0])
    sink = EngineSink(store)
    aid_a = _create_real_account(store, "冷却角色A", "cd_a")
    aid_b = _create_real_account(store, "冷却角色B", "cd_b")

    assert await sink.get_module_cooldowns(aid_a, "island.pet") == {}
    with pytest.raises(ValueError):
        await sink.get_module_cooldowns(aid_a, "")
    with pytest.raises(ValueError):
        await sink.update_module_cooldowns(aid_a, "island:pet", {"nextDueAt": t0})
    with pytest.raises(ValueError):
        await sink.update_module_cooldowns(aid_a, "island.pet", {"   ": t0})

    # 先写入既有首批 10 模块运行态列与扁平冷却键
    await sink.update_runtime_state(
        aid_a,
        idle_chest_last_claimed_at=t0,
        last_cooldown_tier="normal",
        cooldowns_patch={"smelterBubbleNextDueAt": t0 + 18_000_000},
    )

    # 写入相似前缀的两个模块冷却及另一账号冷却
    cd_pet = await sink.update_module_cooldowns(
        aid_a,
        "island.pet",
        {"lastRunAt": t0, "nextDueAt": t0 + 3_600_000},
    )
    assert cd_pet == {"lastRunAt": t0, "nextDueAt": t0 + 3_600_000}

    await sink.update_module_cooldowns(
        aid_a,
        "island.pet.breed",
        {"nextDueAt": t0 + 7_200_000},
    )
    await sink.update_module_cooldowns(
        aid_b,
        "island.pet",
        {"nextDueAt": t0 + 900_000},
    )

    # 删除单键仅影响该模块
    cd_pet_after_del = await sink.update_module_cooldowns(
        aid_a,
        "island.pet",
        {"lastRunAt": None, "extraDueAt": t0 + 1_800_000},
    )
    assert cd_pet_after_del == {"nextDueAt": t0 + 3_600_000, "extraDueAt": t0 + 1_800_000}

    # replace=True 仅替换目标模块命名空间，不伤害相似前缀模块与旧扁平键
    cd_pet_replaced = await sink.update_module_cooldowns(
        aid_a,
        "island.pet",
        {"nextDueAt": t0 + 5_400_000},
        replace=True,
    )
    assert cd_pet_replaced == {"nextDueAt": t0 + 5_400_000}

    # 跨越 Asia/Shanghai 午夜并重启数据库 -> 跨轮冷却依旧持久保留
    clock_box[0] = t_next_day
    reopened_store = StateStore(db_path, clock=lambda: clock_box[0])
    reopened_sink = EngineSink(reopened_store)

    assert await reopened_sink.get_module_cooldowns(aid_a, "island.pet") == {
        "nextDueAt": t0 + 5_400_000
    }
    assert await reopened_sink.get_module_cooldowns(aid_a, "island.pet.breed") == {
        "nextDueAt": t0 + 7_200_000
    }
    assert await reopened_sink.get_module_cooldowns(aid_b, "island.pet") == {
        "nextDueAt": t0 + 900_000
    }

    runtime_a = await reopened_sink.get_runtime_state(aid_a)
    assert runtime_a["idleChestLastClaimedAt"] == t0
    assert runtime_a["lastCooldownTier"] == "normal"
    assert runtime_a["cooldowns"]["smelterBubbleNextDueAt"] == t0 + 18_000_000

    # 硬删除角色 A -> 级联清理，角色 B 保持完好
    assert reopened_store.delete_account(aid_a) is True
    assert await reopened_sink.get_module_cooldowns(aid_a, "island.pet") == {}
    assert await reopened_sink.get_module_cooldowns(aid_b, "island.pet") == {
        "nextDueAt": t0 + 900_000
    }


def test_state_store_facade_wires_five_domain_repositories_sharing_wal_session_and_tx_lock(
    tmp_path: Path,
) -> None:
    from backend.store.accounts import AccountRepository
    from backend.store.configs import ConfigRepository
    from backend.store.real_engine import RealEngineRepository
    from backend.store.redeem_codes import RedeemCodeRepository
    from backend.store.runtime_events import RuntimeSnapshotEventRepository

    db_path = tmp_path / "split_store.db"
    store = StateStore(db_path)

    # 5 个领域子仓储装配完整，且共享同一底层会话（WAL 连接工厂与并发事务锁）
    assert isinstance(store.accounts, AccountRepository)
    assert isinstance(store.configs, ConfigRepository)
    assert isinstance(store.runtime_events, RuntimeSnapshotEventRepository)
    assert isinstance(store.redeem_codes, RedeemCodeRepository)
    assert isinstance(store.real_engine, RealEngineRepository)

    sessions = {
        store.accounts.session,
        store.configs.session,
        store.runtime_events.session,
        store.redeem_codes.session,
        store.real_engine.session,
    }
    assert len(sessions) == 1
    shared_session = next(iter(sessions))
    assert shared_session.db_path == db_path
    assert shared_session.tx_lock is not None

    # 验证单窗口互斥异常类型与行为 100% 保持兼容
    aid_a = _create_real_account(store, "互斥角色A", "mutex_a")
    aid_b = _create_real_account(store, "互斥角色B", "mutex_b")
    store.begin_account_start(aid_a)
    with pytest.raises(EngineWindowConflictError) as exc_info:
        store.begin_account_start(aid_b)
    assert exc_info.value.conflicting_account_id == aid_a
    assert exc_info.value.conflicting_nickname == "互斥角色A"
    assert exc_info.value.conflicting_status == "starting"

    # 多线程并发跨子仓储写事务：共享锁 + WAL BEGIN IMMEDIATE 下零锁冲突、零丢写
    store.activate_account_epoch(aid_a, "ep-concurrent-1")
    assets = load_static_asset_bundle()

    def _worker_daily(idx: int) -> None:
        store.update_module_daily_state(aid_a, f"custom.mod_{idx}", {"done": True, "seq": idx})

    def _worker_cooldown(idx: int) -> None:
        store.update_module_cooldowns(aid_a, f"custom.cd_{idx}", {"nextDueAt": 1_700_000_000_000 + idx})

    def _worker_event(idx: int) -> None:
        store.insert_event(
            aid_a,
            epoch="ep-concurrent-1",
            ts=1_700_000_000_000 + idx,
            module="登录与连接",
            status="info",
            title=f"并发事件-{idx}",
            desc="并发写入校验",
            event_id=None,
            payload={},
        )

    def _worker_config(idx: int) -> None:
        cfg = assets.clone_default_desired_config()
        cfg["island"]["cargo"] = bool(idx % 2 == 0)
        store.save_account_config(aid_a, desired_config=cfg, source="manual_save", note=f"rev-{idx}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for i in range(10):
            futures.append(pool.submit(_worker_daily, i))
            futures.append(pool.submit(_worker_cooldown, i))
            futures.append(pool.submit(_worker_event, i))
        for i in range(4):
            futures.append(pool.submit(_worker_config, i))
        for fut in futures:
            fut.result()

    ledger = store.get_real_engine_daily_ledger(aid_a)
    assert len(ledger["moduleStates"]) == 10
    for i in range(10):
        assert ledger["moduleStates"][f"custom.mod_{i}"] == {"done": True, "seq": i}
        assert store.get_module_cooldowns(aid_a, f"custom.cd_{i}") == {
            "nextDueAt": 1_700_000_000_000 + i
        }
    assert store.get_database_health()["counts"]["events"] == 10
    assert store.get_account_config(aid_a)["configRevision"] == 5


@pytest.mark.parametrize(
    "corrupted_json",
    [
        "{not-valid-json",
        '{"ep-old": true}',
        "123",
        '"ep-old"',
    ],
)
def test_corrupted_or_non_list_retired_epochs_json_fails_closed_and_logs_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    corrupted_json: str,
) -> None:
    from backend.store.session import verify_or_bind_epoch_in_tx

    store = StateStore(tmp_path / "epoch_corrupt.db")
    aid = _create_real_account(store, "纪元校验角色", "ep_corrupt")
    assert store.activate_account_epoch(aid, "ep-active-1") is True

    with store.transaction() as conn:
        conn.execute(
            "UPDATE game_accounts SET retired_epochs_json = ? WHERE id = ?;",
            (corrupted_json, aid),
        )

    with caplog.at_level(logging.ERROR, logger="backend.store.session"):
        caplog.clear()
        with store.transaction() as conn:
            assert (
                verify_or_bind_epoch_in_tx(conn, aid, "ep-active-1", allow_bind=False)
                is False
            )
            assert (
                verify_or_bind_epoch_in_tx(conn, aid, "ep-new-2", allow_bind=True)
                is False
            )

        # 通过 StateStore 公共写事件接缝同样安全拒绝写入，绝不放行损坏态绕过旧 epoch 拦截
        inserted = store.insert_event(
            aid,
            epoch="ep-active-1",
            ts=1_700_000_000_001,
            module="登录与连接",
            status="info",
            title="损坏态测试事件",
            desc="应被安全拒绝",
            event_id=None,
            payload={},
        )
        assert inserted == 0
        assert store.activate_account_epoch(aid, "ep-new-3") is False

    error_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_records) >= 2
    assert all(str(aid) in r.getMessage() for r in error_records)
    assert store.get_database_health()["counts"]["events"] == 0


def test_append_retired_epoch_logs_warning_and_rebuilds_on_corrupted_or_non_list_input_while_normal_flow_intact(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import json

    from backend.store.session import append_retired_epoch

    with caplog.at_level(logging.WARNING, logger="backend.store.session"):
        caplog.clear()
        rebuilt_from_bad_json = append_retired_epoch("{broken-json", "ep-1")
        assert json.loads(rebuilt_from_bad_json) == ["ep-1"]

        rebuilt_from_dict = append_retired_epoch('{"legacy": 1}', "ep-2")
        assert json.loads(rebuilt_from_dict) == ["ep-2"]

        rebuilt_from_int = append_retired_epoch("42", "ep-3")
        assert json.loads(rebuilt_from_int) == ["ep-3"]

    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warning_records) == 3

    # 正常 epoch 流转零回归：新 epoch 激活、旧 epoch 退役后被拦截、活跃 epoch 放行
    store = StateStore(tmp_path / "epoch_normal.db")
    aid = _create_real_account(store, "正常纪元角色", "ep_normal")
    assert store.activate_account_epoch(aid, "ep-1") is True
    assert store.activate_account_epoch(aid, "ep-2") is True
    assert store.activate_account_epoch(aid, "ep-1") is False

    assert (
        store.insert_event(
            aid,
            epoch="ep-1",
            ts=1_700_000_000_010,
            module="登录与连接",
            status="info",
            title="退役纪元事件",
            desc="应被拦截",
            event_id=None,
            payload={},
        )
        == 0
    )
    ok_evt = store.insert_event(
        aid,
        epoch="ep-2",
        ts=1_700_000_000_020,
        module="登录与连接",
        status="info",
        title="活跃纪元事件",
        desc="应正常写入",
        event_id=None,
        payload={},
    )
    assert ok_evt > 0
    assert store.get_database_health()["counts"]["events"] == 1
