"""Ticket #33 公开接缝测试：158 项常驻四层配方 DAG 水合、秒产保守预判与真实引擎 SQLite 跨轮次台账持久化。"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import (
    compute_topological_net_gaps,
    estimate_effective_craft_seconds,
    is_predicted_instant_craft,
    load_and_validate_recipe_catalog,
    predict_instant_craft_items,
    project_scheduling_config,
)
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore


def test_recipe_loader_allows_null_duration_and_slot_and_preserves_unlock_level_for_unsampled_recipes(
    tmp_path: Path,
) -> None:
    sample_yaml = tmp_path / "unsampled_recipes.yaml"
    sample_yaml.write_text(
        """
schemaVersion: 1
items:
  塑料:
    category: gatherable
    gatherMethod: 拾荒
  废金属:
    category: gatherable
    gatherMethod: 潜水
  玻璃:
    category: gatherable
    gatherMethod: 潜水
  木材:
    category: gatherable
    gatherMethod: 拾荒
  淡水:
    category: crafted
    building: 海水提取厂
    slot: 0
    unlockLevel: 1
    durationSeconds: 90
    stockCap: 50
    ingredients:
      木材: 5
      塑料: 5
  铜锭:
    category: crafted
    building: 金属厂
    slot: null
    unlockLevel: 2
    durationSeconds: null
    stockCap: 50
    ingredients:
      废金属: 80
      玻璃: 60
      淡水: 7
  电线:
    category: crafted
    building: 建材厂
    slot: null
    unlockLevel: 3
    durationSeconds: null
    ingredients:
      铜锭: 1
      塑料: 80
""",
        encoding="utf-8",
    )

    catalog = load_and_validate_recipe_catalog(sample_yaml)

    assert catalog["淡水"].slot == 0
    assert catalog["淡水"].duration_seconds == 90
    assert catalog["淡水"].unlock_level == 1

    assert catalog["铜锭"].slot is None
    assert catalog["铜锭"].duration_seconds is None
    assert catalog["铜锭"].unlock_level == 2
    assert catalog["铜锭"].stock_cap == 50

    assert catalog["电线"].slot is None
    assert catalog["电线"].duration_seconds is None
    assert catalog["电线"].unlock_level == 3
    assert catalog["电线"].stock_cap == 50

    # 多级拓扑净需求缺口拆解穿透未采样配方：电线(2) -> 铜锭(2)+塑料(160) -> 淡水(14)+废金属(160)+玻璃(120) -> 木材(70)+塑料(70)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    projection = project_scheduling_config(cfg)

    plan = compute_topological_net_gaps(
        projection,
        demands_by_source={"trade": {"电线": 2}},
        inventory={"电线": 0, "铜锭": 1, "淡水": 4},
        in_production={"淡水": 2},
        recipes=catalog,
    )
    # 电线缺 2 -> 需铜锭 2（库存 1 -> 净缺 1）+ 塑料 160
    # 铜锭净缺 1 -> 需淡水 7（库存 4 + 在产 2 -> 净缺 1）+ 废金属 80 + 玻璃 60
    # 淡水净缺 1 -> 需木材 5 + 塑料 5
    assert plan.factory_net_gaps == {"电线": 2, "铜锭": 1, "淡水": 1}
    assert plan.gatherable_net_gaps == {"塑料": 165, "废金属": 80, "玻璃": 60, "木材": 5}

    # 秒产保守预判：
    # 1) 淡水 90s <= 固定减时 120s -> 有效耗时 0s -> 预判为秒产
    assert estimate_effective_craft_seconds(catalog["淡水"], fixed_reduction_seconds=120) == 0.0
    assert is_predicted_instant_craft(catalog["淡水"], fixed_reduction_seconds=120) is True
    # 2) 固定减时不足（50s），淡水 90s -> 有效耗时 40s -> 非秒产
    assert estimate_effective_craft_seconds(catalog["淡水"], fixed_reduction_seconds=50) == 40.0
    assert is_predicted_instant_craft(catalog["淡水"], fixed_reduction_seconds=50) is False
    # 3) 百分比加速 + 固定减时公式：90 / (1 + 0.5) - 56 = 4.0s，在 threshold_seconds=5 下命中秒产，在默认下界 0 下不命中
    assert estimate_effective_craft_seconds(
        catalog["淡水"], fixed_reduction_seconds=56, speed_bonus_ratio=0.5
    ) == pytest.approx(4.0)
    assert (
        is_predicted_instant_craft(
            catalog["淡水"], fixed_reduction_seconds=56, speed_bonus_ratio=0.5, threshold_seconds=0
        )
        is False
    )
    assert (
        is_predicted_instant_craft(
            catalog["淡水"], fixed_reduction_seconds=56, speed_bonus_ratio=0.5, threshold_seconds=5
        )
        is True
    )
    # 4) 未采样高级配方（durationSeconds: None）即使固定减时极高也保守返回非秒产
    assert estimate_effective_craft_seconds(catalog["电线"], fixed_reduction_seconds=99999) is None
    assert (
        is_predicted_instant_craft(
            catalog["电线"], fixed_reduction_seconds=99999, threshold_seconds=5
        )
        is False
    )
    # 5) 实机首次排产 <= 5s 动态收录进 observed_instant_items 后，即识别为秒产
    assert (
        is_predicted_instant_craft(
            "电线",
            fixed_reduction_seconds=120,
            observed_instant_items={"电线"},
            recipes=catalog,
        )
        is True
    )
    predicted = predict_instant_craft_items(
        fixed_reduction_seconds=120,
        observed_instant_items={"电线"},
        recipes=catalog,
    )
    assert predicted == frozenset({"淡水", "电线"})


def test_recipe_loader_rejects_negative_slot_duration_or_invalid_unlock_level(
    tmp_path: Path,
) -> None:
    bad_duration_yaml = tmp_path / "bad_dur.yaml"
    bad_duration_yaml.write_text(
        """
schemaVersion: 1
items:
  淡水:
    category: crafted
    building: 海水提取厂
    slot: 0
    durationSeconds: -10
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="durationSeconds"):
        load_and_validate_recipe_catalog(bad_duration_yaml)

    bad_slot_yaml = tmp_path / "bad_slot.yaml"
    bad_slot_yaml.write_text(
        """
schemaVersion: 1
items:
  淡水:
    category: crafted
    building: 海水提取厂
    slot: -1
    durationSeconds: 90
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="slot"):
        load_and_validate_recipe_catalog(bad_slot_yaml)

    bad_unlock_yaml = tmp_path / "bad_unlock.yaml"
    bad_unlock_yaml.write_text(
        """
schemaVersion: 1
items:
  淡水:
    category: crafted
    building: 海水提取厂
    unlockLevel: 0
    durationSeconds: 90
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unlockLevel"):
        load_and_validate_recipe_catalog(bad_unlock_yaml)


def test_hydrated_recipes_yaml_covers_all_158_permanent_crafted_items_and_excludes_event_factory() -> None:
    catalog = load_and_validate_recipe_catalog()

    assert len(catalog) == 179
    crafted = {k: v for k, v in catalog.items() if v.category == "crafted"}
    crops = {k: v for k, v in catalog.items() if v.category == "crop"}
    gatherables = {k: v for k, v in catalog.items() if v.category == "gatherable"}
    restricted = {k: v for k, v in catalog.items() if v.category == "restricted_raw"}

    assert len(crafted) == 158
    assert len(crops) == 13
    assert len(gatherables) == 7
    assert len(restricted) == 1

    # 严格剔除限时活动工坊产物
    assert "捞月钩" not in catalog
    assert all(n.building_official != "活动工坊" for n in catalog.values())

    # 15 座常驻生产建筑各品类精确计数
    by_building: dict[str, int] = {}
    for node in crafted.values():
        by_building[node.building_official] = by_building.get(node.building_official, 0) + 1
    assert by_building == {
        "选种厂": 13,
        "海水提取厂": 10,
        "农作物厨房": 12,
        "切鱼厂": 11,
        "家具作坊": 12,
        "材料厂": 11,
        "药品厂": 10,
        "玩具厂": 12,
        "建材厂": 9,
        "金属厂": 8,
        "海产厨房": 12,
        "服装作坊": 11,
        "日用品厂": 12,
        "兵工厂": 6,
        "饰品厂": 9,
    }

    # 49 项既有实测产品保留精确 durationSeconds 与 slot，其余 109 项为 null 且具备 unlockLevel
    sampled = [n for n in crafted.values() if n.duration_seconds is not None]
    unsampled = [n for n in crafted.values() if n.duration_seconds is None]
    assert len(sampled) == 49
    assert len(unsampled) == 109
    assert all(n.slot is not None for n in sampled)
    assert all(n.slot is None for n in unsampled)
    assert all(n.unlock_level is not None and n.unlock_level >= 1 for n in crafted.values())

    # 抽检关键已实测条目耗时与槽位保持原值
    expected_measured = {
        "小麦种子": ("选种厂", 0, 1800),
        "橡胶种子": ("选种厂", 12, 1800),
        "淡水": ("海水提取厂", 0, 90),
        "黏土": ("海水提取厂", 2, 1800),
        "粗铁": ("金属厂", 0, 1200),
        "生鱼片": ("切鱼厂", 0, 90),
        "鱼油胶囊": ("药品厂", 0, 5400),
        "晾衣架": ("日用品厂", 1, 2400),
        "卷纸": ("日用品厂", 2, 3600),
        "木板": ("建材厂", 0, 780),
        "墙纸": ("建材厂", 1, 1800),
        "耐火砖": ("兵工厂", 0, 1800),
        "液态金属": ("兵工厂", 5, 1800),
    }
    for item_name, (bldg, slot, dur) in expected_measured.items():
        node = catalog[item_name]
        assert (node.building_official, node.slot, node.duration_seconds) == (bldg, slot, dur)

    # 名称归一核验：绿洲原种、废金属及官方中文名
    assert "种子" not in catalog
    assert "金属" not in catalog
    assert dict(catalog["小麦种子"].ingredients) == {"绿洲原种": 1700}
    assert dict(catalog["橡胶种子"].ingredients) == {"绿洲原种": 18500}
    assert dict(catalog["铜锭"].ingredients)["废金属"] == 80
    for official_name in ("藻泥胶原面膜", "深潜套装", "晾衣架"):
        assert official_name in catalog
    for legacy_alias in ("养颜胶囊", "浮潜套装", "晾衣绳"):
        assert legacy_alias not in catalog

    # 饰品厂 9 项高级配方具备精确前置依赖
    assert catalog["珊瑚手串"].building_official == "饰品厂"
    assert catalog["珊瑚手串"].unlock_level == 9
    assert dict(catalog["珊瑚手串"].ingredients) == {"鱼": 800, "橡胶": 2, "颜料": 2}


def test_hydrated_dag_decomposes_high_tier_unsampled_recipes_and_conservatively_predicts_instant_craft() -> None:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    projection = project_scheduling_config(cfg)

    # 1) 珊瑚手串（饰品厂 Lv.9，durationSeconds=None）：需 鱼(800) + 橡胶(2) + 颜料(2)
    #    橡胶(2) -> 需种 1 块地 -> 橡胶种子(1) -> 绿洲原种(18500)
    #    颜料(2) -> 需 废金属(800) + 海藻(800) + 碎布(800)
    plan_coral = compute_topological_net_gaps(
        projection,
        demands_by_source={"trade": {"珊瑚手串": 1}},
        inventory={},
        in_production={},
    )
    assert plan_coral.factory_net_gaps == {
        "珊瑚手串": 1,
        "颜料": 2,
        "橡胶种子": 1,
    }
    assert plan_coral.farm_crop_gaps["橡胶"].net_gap == 2
    assert plan_coral.farm_crop_gaps["橡胶"].plots_needed == 1
    assert plan_coral.restricted_raw_needs == {"绿洲原种": 18500}
    assert plan_coral.gatherable_net_gaps == {
        "鱼": 800,
        "废金属": 800,
        "海藻": 800,
        "碎布": 800,
    }

    # 2) 深潜套装（服装作坊 Lv.8，durationSeconds=None）四层拓扑链：
    #    深潜套装(1) -> 氧气瓶(1) + 布匹(2) + 防水漆(1)
    #    氧气瓶(1) -> 粗铁(6) + 电线(1) + 木材(300)
    #    电线(1) -> 铜锭(1) + 塑料(80)
    #    防水漆(1) -> 鱼油(4) + 塑料(200) + 废金属(200)
    #    粗铁(6) -> 废金属(240) + 淡水(24)；铜锭(1) -> 废金属(80) + 玻璃(60) + 淡水(7)
    #    若库存已有 粗铁(4)、淡水(11)、布匹(2)，仅净缺口向下传播
    plan_suit = compute_topological_net_gaps(
        projection,
        demands_by_source={"trade": {"深潜套装": 1}},
        inventory={"粗铁": 4, "淡水": 11, "布匹": 2},
        in_production={"鱼油": 1},
    )
    # 粗铁净缺 2 -> 需淡水 8；铜锭净缺 1 -> 需淡水 7；淡水合计 15 扣库存 11 -> 净缺 4
    # 鱼油需 4 扣在产 1 -> 净缺 3；布匹库存已满足 -> 净缺 0 不出现
    assert plan_suit.factory_net_gaps == {
        "深潜套装": 1,
        "氧气瓶": 1,
        "防水漆": 1,
        "电线": 1,
        "铜锭": 1,
        "粗铁": 2,
        "鱼油": 3,
        "淡水": 4,
    }
    assert "布匹" not in plan_suit.factory_net_gaps

    # 3) 秒产预判在全量 158 项上对未采样项保守返回 False，对已实测且满足固定减时项返回 True
    predicted = predict_instant_craft_items(fixed_reduction_seconds=1200)
    assert "淡水" in predicted
    assert "生鱼片" in predicted
    assert "粗铁" in predicted
    assert "粗纸" not in predicted  # 1500s > 1200s
    assert "珊瑚手串" not in predicted  # durationSeconds=None 保守非秒产
    assert "遥控船" not in predicted  # durationSeconds=None 保守非秒产
    assert is_predicted_instant_craft("珊瑚手串", fixed_reduction_seconds=999999) is False


def test_state_store_migrates_legacy_db_smoothly_and_exposes_ledger_tables_in_health(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy_console.db"

    # 模拟升级前的旧版 SQLite 数据库（仅有 game_accounts 与已有角色，尚无两张真实引擎台账表）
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
        INSERT INTO game_accounts (
            nickname, account_code, channel, server_name, server_no,
            engine_binding_json, event_card_prefs_json, desired_config_json,
            created_at, updated_at
        ) VALUES (
            '旧版测试角色', 'legacy_01', 'wechat', 'S1', '1',
            '{"engineType": "wechat_vision"}', '{"version": 1, "order": [], "hidden": []}', '{}',
            1700000000000, 1700000000000
        );
        """
    )
    conn.commit()
    conn.close()

    # 用 StateStore 打开旧库：平滑无损迁移，保留原有角色并自动建立两张台账表
    store = StateStore(db_path)
    health = store.get_database_health()
    assert health["journalMode"] == "wal"
    assert health["foreignKeys"] is True
    assert health["counts"]["accounts"] == 1
    assert health["counts"]["realEngineDailyLedgers"] == 0
    assert health["counts"]["realEngineRuntimeStates"] == 0

    accounts = store.list_accounts()
    assert len(accounts) == 1
    assert accounts[0]["nickname"] == "旧版测试角色"


@pytest.mark.asyncio
async def test_engine_sink_daily_ledger_persists_and_rolls_over_at_shanghai_midnight(
    tmp_path: Path,
) -> None:
    shanghai = ZoneInfo("Asia/Shanghai")
    # 2026-05-10 23:59:30+08:00（UTC 仍为 15:59:30，验证按 Asia/Shanghai 自然日隔离）
    clock_box = [int(datetime(2026, 5, 10, 23, 59, 30, tzinfo=shanghai).timestamp() * 1000)]
    db_path = tmp_path / "daily_ledger.db"
    assets = load_static_asset_bundle()

    store = StateStore(db_path, clock=lambda: clock_box[0])
    sink = EngineSink(store)
    account = store.create_account(
        nickname="真实视觉主号",
        channel="wechat",
        server_name="S1",
        server_no="101",
        account_code="real_01",
        sort_order=10,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    aid = int(account["id"])

    initial = await sink.get_daily_ledger(aid)
    assert initial["dayKey"] == "2026-05-10"
    assert initial["exists"] is False
    assert initial["guildOrdersCompleted"] == 0
    assert initial["trialsExhausted"] == {}
    assert initial["eveningTasksClaimed"] is False
    assert initial["fixedReductionCalibrated"] is False
    assert initial["fixedReductionSecs"] == 0
    assert initial["observedInstantItems"] == []

    # 写入联盟募兵计数、三大试炼耗尽标记、晚间任务、固定减时档案及动态追加秒产清单
    await sink.increment_guild_orders_completed(aid, delta=1)
    await sink.increment_guild_orders_completed(aid, delta=2)
    await sink.update_daily_ledger(aid, cargo_loads_delta=1, resident_orders_delta=4)
    await sink.mark_trial_exhausted(aid, "heroExp")
    await sink.mark_trial_exhausted(aid, "enhanceStone")
    await sink.mark_trial_exhausted(aid, "seaBeastExp")
    await sink.mark_evening_tasks_claimed(aid)
    await sink.save_fixed_reduction_calibration(
        aid,
        fixed_reduction_secs=1260,
        reduction_profile={"commissionSecs": 720, "collectionSecs": 540, "speedBonusRatio": 0.25},
    )
    await sink.append_observed_instant_items(aid, ["淡水", "电线"])
    await sink.append_observed_instant_items(aid, ["电线", "铜锭"])

    # 重新打开同一 SQLite 数据库，确认 23:59:55+08:00 仍在 2026-05-10 且数据 100% 保留
    clock_box[0] = int(datetime(2026, 5, 10, 23, 59, 55, tzinfo=shanghai).timestamp() * 1000)
    reopened_store = StateStore(db_path, clock=lambda: clock_box[0])
    reopened_sink = EngineSink(reopened_store)
    day1 = await reopened_sink.get_daily_ledger(aid)
    assert day1["dayKey"] == "2026-05-10"
    assert day1["exists"] is True
    assert day1["guildOrdersCompleted"] == 3
    assert day1["cargoLoadsCompleted"] == 1
    assert day1["residentOrdersCompleted"] == 4
    assert day1["trialsExhausted"] == {
        "heroExp": True,
        "enhanceStone": True,
        "seaBeastExp": True,
    }
    assert day1["eveningTasksClaimed"] is True
    assert day1["fixedReductionCalibrated"] is True
    assert day1["fixedReductionSecs"] == 1260
    assert day1["reductionProfile"] == {
        "commissionSecs": 720,
        "collectionSecs": 540,
        "speedBonusRatio": 0.25,
    }
    assert day1["observedInstantItems"] == ["淡水", "电线", "铜锭"]

    # 拨动虚拟时钟跨越 Asia/Shanghai 00:00 -> 自动隔离至 2026-05-11，旧日数据绝不串入
    clock_box[0] = int(datetime(2026, 5, 11, 0, 0, 5, tzinfo=shanghai).timestamp() * 1000)
    day2 = await reopened_sink.get_daily_ledger(aid)
    assert day2["dayKey"] == "2026-05-11"
    assert day2["exists"] is False
    assert day2["guildOrdersCompleted"] == 0
    assert day2["trialsExhausted"] == {}
    assert day2["eveningTasksClaimed"] is False
    assert day2["fixedReductionCalibrated"] is False
    assert day2["fixedReductionSecs"] == 0
    assert day2["reductionProfile"] == {}
    assert day2["observedInstantItems"] == []

    # 在新日期写入不影响历史日期键
    await reopened_sink.increment_guild_orders_completed(aid, delta=1)
    assert (await reopened_sink.get_daily_ledger(aid))["guildOrdersCompleted"] == 1
    assert (await reopened_sink.get_daily_ledger(aid, day_key="2026-05-10"))["guildOrdersCompleted"] == 3
    assert reopened_store.get_database_health()["counts"]["realEngineDailyLedgers"] == 2


@pytest.mark.asyncio
async def test_engine_sink_runtime_state_persists_across_reopen_and_cascades_on_account_delete(
    tmp_path: Path,
) -> None:
    shanghai = ZoneInfo("Asia/Shanghai")
    t0 = int(datetime(2026, 5, 10, 22, 0, 0, tzinfo=shanghai).timestamp() * 1000)
    t1 = t0 + 15 * 60 * 1000
    clock_box = [t0]
    db_path = tmp_path / "runtime_state.db"
    assets = load_static_asset_bundle()

    store = StateStore(db_path, clock=lambda: clock_box[0])
    sink = EngineSink(store)
    acc_a = store.create_account(
        nickname="角色A",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="real_a",
        sort_order=10,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_b = store.create_account(
        nickname="角色B",
        channel="wechat",
        server_name="S1",
        server_no="2",
        account_code="real_b",
        sort_order=20,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    aid_a = int(acc_a["id"])
    aid_b = int(acc_b["id"])

    empty_state = await sink.get_runtime_state(aid_a)
    assert empty_state["exists"] is False
    assert empty_state["farmPlots"] == {}
    assert empty_state["lastCooldownTier"] == ""

    # 写入两张台账表数据：低频冷却时间戳（5h 挂机宝箱/气泡、15m 漂浮物）、唤醒区间与农田地块台账
    await sink.increment_guild_orders_completed(aid_a, delta=2)
    await sink.increment_guild_orders_completed(aid_b, delta=1)

    await sink.update_runtime_state(
        aid_a,
        idle_chest_last_claimed_at=t0,
        idle_chest_next_due_at=t0 + 5 * 3600 * 1000,
        training_bubble_last_claimed_at=t0,
        training_bubble_next_due_at=t0 + 4 * 3600 * 1000,
        floater_last_scanned_at=t0,
        floater_next_due_at=t1,
        last_cooldown_tier="busy",
        next_wake_min_at=t0 + 4 * 60 * 1000,
        next_wake_max_at=t0 + 8 * 60 * 1000,
        next_wake_at=t0 + 6 * 60 * 1000,
        cooldowns_patch={"smelterBubbleNextDueAt": t0 + 5 * 3600 * 1000},
    )
    await sink.upsert_farm_plots(
        aid_a,
        {
            0: {"crop": "小麦", "plantedAt": t0},
            1: {"crop": "橡胶", "plantedAt": t0},
        },
    )
    # 模拟收割地块 0 并补种地块 2
    clock_box[0] = t1
    await sink.upsert_farm_plots(
        aid_a,
        {2: {"crop": "番茄", "plantedAt": t1}},
        remove_plots=[0],
    )
    await sink.upsert_farm_plots(aid_b, {0: {"crop": "玉米", "plantedAt": t1}})

    # 跨日 + 重新打开同一 SQLite 数据库，确认跨日运行态与农田地块台账 100% 保留
    clock_box[0] = int(datetime(2026, 5, 11, 8, 30, 0, tzinfo=shanghai).timestamp() * 1000)
    reopened_store = StateStore(db_path, clock=lambda: clock_box[0])
    reopened_sink = EngineSink(reopened_store)

    restored_a = await reopened_sink.get_runtime_state(aid_a)
    assert restored_a["exists"] is True
    assert restored_a["idleChestLastClaimedAt"] == t0
    assert restored_a["idleChestNextDueAt"] == t0 + 5 * 3600 * 1000
    assert restored_a["trainingBubbleLastClaimedAt"] == t0
    assert restored_a["trainingBubbleNextDueAt"] == t0 + 4 * 3600 * 1000
    assert restored_a["floaterLastScannedAt"] == t0
    assert restored_a["floaterNextDueAt"] == t1
    assert restored_a["lastCooldownTier"] == "busy"
    assert restored_a["nextWakeMinAt"] == t0 + 4 * 60 * 1000
    assert restored_a["nextWakeMaxAt"] == t0 + 8 * 60 * 1000
    assert restored_a["nextWakeAt"] == t0 + 6 * 60 * 1000
    assert restored_a["cooldowns"] == {"smelterBubbleNextDueAt": t0 + 5 * 3600 * 1000}
    assert restored_a["farmPlots"] == {
        "1": {"plotIndex": 1, "crop": "橡胶", "plantedAt": t0},
        "2": {"plotIndex": 2, "crop": "番茄", "plantedAt": t1},
    }

    health_before = reopened_store.get_database_health()
    assert health_before["counts"]["realEngineDailyLedgers"] == 2
    assert health_before["counts"]["realEngineRuntimeStates"] == 2

    # 硬删除角色 A -> 两张台账表对应记录随 ON DELETE CASCADE 自动彻底清空，角色 B 不受影响
    assert reopened_store.delete_account(aid_a) is True
    health_after_a = reopened_store.get_database_health()
    assert health_after_a["counts"]["realEngineDailyLedgers"] == 1
    assert health_after_a["counts"]["realEngineRuntimeStates"] == 1

    assert (await reopened_sink.get_daily_ledger(aid_a, day_key="2026-05-10"))["exists"] is False
    assert (await reopened_sink.get_runtime_state(aid_a))["exists"] is False
    assert (await reopened_sink.get_daily_ledger(aid_b, day_key="2026-05-10"))["guildOrdersCompleted"] == 1
    assert (await reopened_sink.get_runtime_state(aid_b))["farmPlots"] == {
        "0": {"plotIndex": 0, "crop": "玉米", "plantedAt": t1}
    }

    # 硬删除角色 B -> 两张台账表计数归零
    assert reopened_store.delete_account(aid_b) is True
    health_after_b = reopened_store.get_database_health()
    assert health_after_b["counts"]["realEngineDailyLedgers"] == 0
    assert health_after_b["counts"]["realEngineRuntimeStates"] == 0




