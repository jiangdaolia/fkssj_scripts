"""ADR-0029 精确字段级能力真值源、自底向上聚合与防漂移测试。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.app import create_app
from backend.engine.capabilities import (
    DEFAULT_25_CARD_MODULES,
    extract_engine_implemented_config_paths,
    resolve_account_capabilities,
)
from backend.engine.core.contracts import (
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import (
    ModuleRegistry,
)
from backend.engine.modules.battle.trial import BattleTrialModule
from backend.engine.modules.island.building import IslandBuildingModule
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.testing import build_offline_platform_ports

# 全部 25 个已注册真实玩法模块经代码实证的精确非 hidden 配置路径集合（106 项，含 61 项开关）
EXPECTED_IMPLEMENTED_CONFIG_PATHS: frozenset[str] = frozenset(
    {
        # island.basic (3)
        "basic.reconnectInterval",
        "basic.hostingTime",
        "basic.taskPriorities",
        # island.building (2)
        "island.building.enabled",
        "island.building.collect",
        # island.factory (29)
        "island.factory.enabled",
        "island.factory.gain",
        "island.factory.produce",
        "island.factory.disabledFactories",
        "island.factory.seedStockMin",
        "island.factory.keepStock",
        "island.factory.cycleMinutes",
        "island.factory.arsenalStock.耐火砖",
        "island.factory.arsenalStock.高温合金",
        "island.factory.arsenalStock.炮弹",
        "island.factory.arsenalStock.压电陶瓷",
        "island.factory.arsenalStock.碳纤维",
        "island.factory.arsenalStock.液态金属",
        "island.factory.seedRestock",
        "island.factory.seedStock.小麦种子",
        "island.factory.seedStock.玉米种子",
        "island.factory.seedStock.土豆种子",
        "island.factory.seedStock.番茄种子",
        "island.factory.seedStock.胡萝卜种子",
        "island.factory.seedStock.卷心菜种子",
        "island.factory.seedStock.大豆种子",
        "island.factory.seedStock.南瓜种子",
        "island.factory.seedStock.辣椒种子",
        "island.factory.seedStock.茄子种子",
        "island.factory.seedStock.花菜种子",
        "island.factory.seedStock.可可豆种子",
        "island.factory.seedStock.橡胶种子",
        "island.factory.demandProduce",
        "island.factory.demandPriority",
        "island.factory.freshWaterStock",
        # island.farm (7)
        "island.farm.enabled",
        "island.farm.harvest",
        "island.farm.plantingEnabled",
        "island.farm.plantMode",
        "island.farm.demandPriority",
        "island.farm.cropSettings",
        "island.farm.seedFactory",
        # island.gather.* & island.floater (5)
        "gather.salvage",
        "gather.fishing",
        "gather.diving",
        "gather.floater",
        "gather.floaterCollectWhenFull",
        # island.resident (9，含 ADR-0038 外卖袋领奖 orderReward 与独立农产品衍生物开关 skipSeedProducts)
        "island.resident.enabled",
        "island.resident.skipCropOrders",
        "island.resident.skipSeedProducts",
        "island.resident.skipProductionRequiredOrders",
        "island.resident.skipMetalOrders",
        "island.resident.stockThreshold",
        "island.resident.blockedMaterials",
        "island.resident.dailyCap",
        "island.resident.orderReward",
        # island.cargo (2)
        "island.cargo",
        "island.cargoDailyLoadLimit",
        # island.choiceEvent (1)
        "island.choiceEvent",
        # island.museum (3)
        "island.museum.enabled",
        "island.museum.factor",
        "island.museum.maps",
        # island.equip (6，装备厂自动领取与自动打造核心闭环 + ADR-0035 周五周活动门控 7 项)
        "island.equip.enabled",
        "island.equip.collect",
        "island.equip.make",
        "island.equip.makeTypes",
        "island.equip.makeQualities",
        "island.equip.universal",
        "activity.weekly.enabled",
        "activity.weekly.equipment.enabled",
        "activity.weekly.equipment.qualityOrder",
        "activity.weekly.equipment.timeRange",
        "activity.weekly.equipment.stopCondition",
        "activity.weekly.equipment.scoreTarget",
        "activity.weekly.equipment.customScore",
        # island.homeland (10，ADR-0032 家园工坊无钻闭环)
        "island.homeland.enabled",
        "island.homeland.workshop.enabled",
        "island.homeland.workshop.autoCompose",
        "island.homeland.workshop.staminaReserve",
        "island.homeland.workshop.submitOrders",
        "island.homeland.workshop.useStaminaBottles",
        "island.homeland.workshop.bottleLevel",
        "island.homeland.workshop.useCoins",
        "island.homeland.workshop.coinLevel",
        "island.homeland.workshop.buyFree",
        # island.pet.breed (7，海兽培育室核心闭环 + ADR-0035 周二周活动门控 6 项)
        "island.pet.enabled",
        "island.pet.claim",
        "island.pet.breed",
        "island.pet.breedSpecies",
        "island.pet.breedMinQuality",
        "island.pet.universal",
        "island.pet.dailyBreed",
        "activity.weekly.pet.enabled",
        "activity.weekly.pet.qualityOrder",
        "activity.weekly.pet.timeRange",
        "activity.weekly.pet.stopCondition",
        "activity.weekly.pet.scoreTarget",
        "activity.weekly.pet.customScore",
        # hero.growth (2 + ADR-0036 周日英雄培育门控 5 项，含 Issue #321 零万能碎片自动升星与白名单)
        "hero.heroes",
        "hero.starUp",
        "activity.weekly.hero.enabled",
        "activity.weekly.hero.timeRange",
        "activity.weekly.hero.stopCondition",
        "activity.weekly.hero.scoreTarget",
        "activity.weekly.hero.customScore",
        # hero.recruit (3，含 Issue #320 招募卡批量招募与积分宝箱)
        "hero.recruit.enabled",
        "hero.recruit.paid",
        "hero.recruit.task",
        # antique.recruit (3，含 Issue #320 藏品券批量搜集)
        "antique.enabled",
        "antique.recruit.enabled",
        "antique.recruit.paid",
        # antique.core (7，含 Issue #322 零万能碎片升星/激活与周三藏品培养门控；绝不启用 antique.suit.*)
        "antique.upgrade",
        "antique.activate",
        "activity.weekly.antique.enabled",
        "activity.weekly.antique.timeRange",
        "activity.weekly.antique.stopCondition",
        "activity.weekly.antique.scoreTarget",
        "activity.weekly.antique.customScore",
        # battle.arena (3)
        "battle.arena.enabled",
        "battle.arena.sweep",
        "battle.arena.keepTickets",
        # battle.trial (1)
        "battle.trial.enabled",
        # battle.league (4)
        "battle.league.enabled",
        "battle.league.hangupReward",
        "battle.league.challenge",
        "battle.league.keepTickets",
        # world.radar (8)
        "world.radar.enabled",
        "world.radar.pirate",
        "world.radar.collectRes",
        "world.radar.citySpy",
        "world.radar.other",
        "world.radar.fixed",
        "world.radar.refugee",
        "world.fleet.powerMarginPct",
        "world.fleet.repair",
        "world.fleet.repairThresholds",
        # world.treasureLoot (40)
        "world.treasureLoot.enabled",
        "world.treasureLoot.fleets.0.enabled",
        "world.treasureLoot.fleets.0.levels",
        "world.treasureLoot.fleets.0.hours",
        "world.treasureLoot.fleets.0.participationMode",
        "world.treasureLoot.fleets.0.departureProgressMax",
        "world.treasureLoot.fleets.0.maxPersonalProgress",
        "world.treasureLoot.fleets.0.repeatAttack",
        "world.treasureLoot.fleets.0.filterReward",
        "world.treasureLoot.fleets.0.rewardMatchMode",
        "world.treasureLoot.fleets.0.rewardMatchCount",
        "world.treasureLoot.fleets.0.rewardFilter",
        "world.treasureLoot.fleets.0.requiredReward",
        "world.treasureLoot.fleets.0.excludedRewards",
        "world.treasureLoot.fleets.1.enabled",
        "world.treasureLoot.fleets.1.levels",
        "world.treasureLoot.fleets.1.hours",
        "world.treasureLoot.fleets.1.participationMode",
        "world.treasureLoot.fleets.1.departureProgressMax",
        "world.treasureLoot.fleets.1.maxPersonalProgress",
        "world.treasureLoot.fleets.1.repeatAttack",
        "world.treasureLoot.fleets.1.filterReward",
        "world.treasureLoot.fleets.1.rewardMatchMode",
        "world.treasureLoot.fleets.1.rewardMatchCount",
        "world.treasureLoot.fleets.1.rewardFilter",
        "world.treasureLoot.fleets.1.requiredReward",
        "world.treasureLoot.fleets.1.excludedRewards",
        "world.treasureLoot.fleets.2.enabled",
        "world.treasureLoot.fleets.2.levels",
        "world.treasureLoot.fleets.2.hours",
        "world.treasureLoot.fleets.2.participationMode",
        "world.treasureLoot.fleets.2.departureProgressMax",
        "world.treasureLoot.fleets.2.maxPersonalProgress",
        "world.treasureLoot.fleets.2.repeatAttack",
        "world.treasureLoot.fleets.2.filterReward",
        "world.treasureLoot.fleets.2.rewardMatchMode",
        "world.treasureLoot.fleets.2.rewardMatchCount",
        "world.treasureLoot.fleets.2.rewardFilter",
        "world.treasureLoot.fleets.2.requiredReward",
        "world.treasureLoot.fleets.2.excludedRewards",
        # guild.order (4)
        "guild.enabled",
        "guild.order",
        "guild.orderDailyLimit",
        "guild.orderShortage",
        # welfare.daily (7)
        "welfare.otherRewards",
        "welfare.mainTask",
        "welfare.dailyTask",
        "welfare.dailyActivity",
        "welfare.weeklyActivity",
        "welfare.redeemCode",
        "battle.stage.afk.enabled",
        # 5 rewarded-ad modules (8)
        "welfare.rewardedAd.enabled",
        "welfare.rewardedAd.maxPerWake",
        "welfare.rewardedAd.adShop.enabled",
        "welfare.rewardedAd.adShop.items",
        "welfare.rewardedAd.heroRecruit.enabled",
        "welfare.rewardedAd.antiqueRecruit.enabled",
        "welfare.rewardedAd.trialSweep.enabled",
        "welfare.rewardedAd.stageAfkBonus.enabled",
        "world.cityWar.enabled",
        "world.cityWar.online",
        "world.cityWar.fleets.0.enabled",
        "world.cityWar.fleets.1.enabled",
        "world.cityWar.fleets.2.enabled",
        # activity.weekOrder (1，严守零钻石红线不声明 buyMissing)
        "world.weekOrder.enabled",
    }
)


def test_all_registered_modules_implemented_config_paths_match_visible_schema() -> None:
    """防漂移守卫：全部已注册真实模块声明的 implemented_config_paths 必须 100% 精确存在于 schema.json 非 hidden 字段中。"""
    assets = load_static_asset_bundle()
    visible_regular_fields: dict[str, dict] = {}
    hidden_fields: set[str] = set()
    for tab in assets.schema["tabs"]:
        for grp in tab["groups"]:
            for fld in grp["fields"]:
                fpath = str(fld["path"])
                if fld.get("hidden"):
                    hidden_fields.add(fpath)
                elif not fpath.startswith("@"):
                    visible_regular_fields[fpath] = fld

    reg = build_default_module_registry()
    assert len(reg) == 33

    for mod in reg:
        mod_id = mod.descriptor.module_id
        mod_paths = reg.implemented_config_paths_for_module(mod_id)
        assert mod_paths, f"模块 {mod_id} 必须声明非空的精确 implemented_config_paths"
        invalid = mod_paths - set(visible_regular_fields)
        assert not invalid, (
            f"模块 {mod_id} 声明了不存在或非可见精确字段的路径: {sorted(invalid)}"
        )
        leaked_hidden = mod_paths & hidden_fields
        assert not leaked_hidden, (
            f"模块 {mod_id} 禁止声明 hidden 字段: {sorted(leaked_hidden)}"
        )

    derived = reg.derive_implemented_config_paths()
    assert derived == EXPECTED_IMPLEMENTED_CONFIG_PATHS

    # 精确校验开关数量（100 个真实生效开关，含 #318/#319/#320/#321/#322 周活动、英雄自动升星、藏品升星/激活、随机事件与 skipSeedProducts）
    implemented_switches = {
        p for p in derived if visible_regular_fields[p].get("kind") == "switch"
    }
    assert len(implemented_switches) == 100

    # ADR-0035：4 组历史隐藏 .weekly 字段严禁启用或进入已实现路径
    for legacy_hidden_weekly in (
        "island.pet.breedWeekly.enabled",
        "island.pet.breedWeekly.targetScore",
        "island.equip.weekly.enabled",
        "island.equip.weekly.targetScore",
        "hero.recruit.weekly.enabled",
        "hero.recruit.weekly.targetScore",
        "antique.weekly.enabled",
        "antique.weekly.targetScore",
    ):
        assert legacy_hidden_weekly in hidden_fields
        assert legacy_hidden_weekly not in derived

    # 契约反例校验：禁止元组前缀、虚拟开关与非法空白/点分路径
    with pytest.raises(TypeError):
        ModuleDescriptor(
            module_id="test.bad_tuple",
            implemented_config_paths=(("island", "building"),),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        ModuleDescriptor(
            module_id="test.bad_virtual",
            implemented_config_paths=("@recruit",),
        )
    with pytest.raises(ValueError):
        TaskDescriptor(
            task_id="test.bad_path:run",
            display_name="非法路径任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            implemented_config_paths=("island..building",),
        )


def test_field_level_capabilities_zero_false_greens_and_bottom_up_aggregation() -> None:
    """精确校验字段级状态、虚拟开关聚合、跨模块点亮、消除全部假绿分组及页签汇总。"""
    assets = load_static_asset_bundle()
    reg = build_default_module_registry()
    resolved = resolve_account_capabilities(
        assets,
        reg.derive_capabilities(),
        "wechat_vision",
        implemented_config_paths=reg.derive_implemented_config_paths(),
    )

    fields = resolved["fields"]
    section_progress = resolved["sectionProgress"]
    sections = resolved["sections"]
    tabs = resolved["tabs"]

    # 1. 所有非 hidden 字段全覆盖，无 hidden 字段混入
    expected_visible_paths: set[str] = set()
    for tab in assets.schema["tabs"]:
        for grp in tab["groups"]:
            for fld in grp["fields"]:
                if not fld.get("hidden"):
                    expected_visible_paths.add(str(fld["path"]))
    assert set(fields.keys()) == expected_visible_paths

    # 2. 精确普通字段二态校验
    for p in EXPECTED_IMPLEMENTED_CONFIG_PATHS:
        assert fields[p] == "connected", f"已实现字段 {p} 必须为 connected"
    for p, st in fields.items():
        if not p.startswith("@") and p not in EXPECTED_IMPLEMENTED_CONFIG_PATHS:
            assert st == "unimplemented", f"未实现字段 {p} 严禁假绿（实际={st}）"

    # 3. 虚拟折叠父开关聚合校验
    assert fields["@recruit"] == "partial"
    assert fields["@guildAid"] == "unimplemented"
    assert fields["@supplyRetained"] == "unimplemented"

    # 4. 跨模块消费字段自动点亮对应分组
    assert fields["battle.stage.afk.enabled"] == "connected"
    assert section_progress["battle:主线闯关"] == {
        "status": "partial",
        "implementedCount": 1,
        "totalCount": 7,
        "label": "部分实现 1/7",
    }
    assert sections["battle:主线闯关"] == "partial"

    assert fields["world.fleet.powerMarginPct"] == "connected"
    assert section_progress["world:舰队设置"] == {
        "status": "partial",
        "implementedCount": 3,
        "totalCount": 6,
        "label": "部分实现 3/6",
    }
    assert sections["world:舰队设置"] == "partial"

    # 5. 全部原“假绿”分组已彻底修正为 partial 或 unimplemented
    for unimpl_path in (
        "island.building.build",
        "island.building.upgrade",
        "island.building.finish",
        "island.building.speedUp",
        "island.building.disabledBuildings",
        "island.building.keepBlueprints",
        "island.factory.autoMaterialMode",
        "island.factory.rushQueuedDemand",
        "island.factory.freshWaterRush",
        "island.factory.freshWaterRushMinRemainSecs",
        "island.farm.demandSpeedUp",
        "island.resident.minExp",
        "island.resident.minGold",
        "island.homeland.workshop.buyDiamonds",
        "island.homeland.upgrade",
        "battle.trial.samePowerRetryCount",
        "battle.trial.heroExp.challenge",
        "battle.trial.heroExp.rubySweep",
        "battle.trial.forge.challenge",
        "battle.trial.forge.rubySweep",
        "battle.trial.petExp.challenge",
        "battle.trial.petExp.rubySweep",
        "welfare.claim",
        "welfare.monthCard",
        "welfare.seasonCard",
        "welfare.email",
        "world.weekOrder.buyMissing",
    ):
        assert fields[unimpl_path] == "unimplemented"

    assert fields["world.weekOrder.enabled"] == "connected"
    assert fields["world.weekOrder.buyMissing"] == "unimplemented"
    assert section_progress["activity:不差钱商人"] == {
        "status": "partial",
        "implementedCount": 1,
        "totalCount": 2,
        "label": "部分实现 1/2",
    }
    assert sections["activity:不差钱商人"] == "partial"
    assert section_progress["activity:周（每日）活动"] == {
        "status": "partial",
        "implementedCount": 23,
        "totalCount": 35,
        "label": "部分实现 23/35",
    }
    assert sections["activity:周（每日）活动"] == "partial"
    assert section_progress["antique:藏品"] == {
        "status": "partial",
        "implementedCount": 5,
        "totalCount": 10,
        "label": "部分实现 5/10",
    }
    assert sections["antique:藏品"] == "partial"
    for suit_path in (
        "antique.suit.enabled",
        "antique.suit.activate",
        "antique.suit.levelUp",
        "antique.suit.priority",
        "antique.suit.targetLevel",
    ):
        assert fields[suit_path] == "unimplemented"
    assert resolved["demandSources"]["weekOrder"] == "connected"
    assert resolved["logCards"]["活动"] == "partial"

    assert section_progress["island:建筑"] == {
        "status": "partial",
        "implementedCount": 2,
        "totalCount": 8,
        "label": "部分实现 2/8",
    }
    assert section_progress["island:工厂"] == {
        "status": "partial",
        "implementedCount": 30,
        "totalCount": 34,
        "label": "部分实现 30/34",
    }
    assert section_progress["island:农田"] == {
        "status": "partial",
        "implementedCount": 7,
        "totalCount": 8,
        "label": "部分实现 7/8",
    }
    assert section_progress["island:居民需求"] == {
        "status": "partial",
        "implementedCount": 9,
        "totalCount": 11,
        "label": "部分实现 9/11",
    }
    assert section_progress["island:家园"] == {
        "status": "partial",
        "implementedCount": 10,
        "totalCount": 23,
        "label": "部分实现 10/23",
    }
    assert section_progress["welfare:福利"] == {
        "status": "partial",
        "implementedCount": 6,
        "totalCount": 18,
        "label": "部分实现 6/18",
    }
    assert section_progress["battle:试炼副本"] == {
        "status": "partial",
        "implementedCount": 1,
        "totalCount": 2,
        "label": "部分实现 1/2",
    }
    for trial_sub in (
        "battle:英雄经验副本",
        "battle:强化石副本",
        "battle:海兽经验副本",
    ):
        assert section_progress[trial_sub] == {
            "status": "unimplemented",
            "implementedCount": 0,
            "totalCount": 2,
            "label": "尚未实现",
        }
        assert sections[trial_sub] == "unimplemented"

    # 6. 全量实现分组准确标为 connected
    for full_sec, cnt in (
        ("island:基础设置", 3),
        ("island:贸易港口", 2),
        ("world:联盟情报", 7),
        ("welfare:激励广告", 8),
    ):
        assert section_progress[full_sec] == {
            "status": "connected",
            "implementedCount": cnt,
            "totalCount": cnt,
            "label": "已实现",
        }
        assert sections[full_sec] == "connected"

    # 7. 全隐藏兼容分组安全回退
    assert section_progress["activity:机械蛞蝓入侵"] == {
        "status": "unimplemented",
        "implementedCount": 0,
        "totalCount": 0,
        "label": "尚未实现",
    }

    # 8. sections 与 sectionProgress 100% 对齐，tabs 向上聚合
    assert {k: v["status"] for k, v in section_progress.items()} == sections
    assert tabs["welfare"] == {
        "status": "partial",
        "label": "部分实现 2/2",
        "connectedCount": 2,
        "totalCount": 2,
    }
    assert tabs["world"]["label"] == "部分实现 6/14"
    assert tabs["battle"]["label"] == "部分实现 4/9"
    assert tabs["activity"] == {
        "status": "partial",
        "label": "部分实现 2/16",
        "connectedCount": 2,
        "totalCount": 16,
    }
    assert tabs["cityWar"]["status"] == "partial"


@pytest.mark.asyncio
async def test_mock_and_real_capabilities_http_api_truth_source_and_log_cards_alignment(
    tmp_path: Path,
) -> None:
    """验证 HTTP 接口下 mock 与 real 角色均暴露真实字段进度，mock 保留 logCards=mock，real 日志卡片与配置分组同口径。"""
    app = create_app(
        db_path=tmp_path / "data" / "console.db",
        enable_mock_background_loop=False,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            mock_role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟能力校验号",
                        "channel": "微信小游戏",
                        "serverName": "1服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            real_role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真实能力校验号",
                        "channel": "微信小游戏",
                        "serverName": "2服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]

            mock_cap = (
                await client.get(f"/api/game-accounts/{mock_role['id']}/capabilities")
            ).json()["data"]
            real_cap = (
                await client.get(f"/api/game-accounts/{real_role['id']}/capabilities")
            ).json()["data"]
            mock_evt = (
                await client.get(f"/api/game-accounts/evt-state?id={mock_role['id']}")
            ).json()["data"]
            real_evt = (
                await client.get(f"/api/game-accounts/evt-state?id={real_role['id']}")
            ).json()["data"]

            # 1. mock 角色：engineType=mock、logCards 全 mock，但 fields/sectionProgress/sections/tabs/demandSources 与真实引擎一致
            assert mock_cap["engineType"] == "mock"
            assert set(mock_cap["logCards"].keys()) == set(DEFAULT_25_CARD_MODULES)
            assert all(v == "mock" for v in mock_cap["logCards"].values())
            assert all(v == "mock" for v in mock_cap["capabilities"].values())
            assert all(v == "mock" for v in mock_evt["capabilities"].values())

            assert mock_cap["fields"] == real_cap["fields"]
            assert mock_cap["sectionProgress"] == real_cap["sectionProgress"]
            assert mock_cap["sections"] == real_cap["sections"]
            assert mock_cap["tabs"] == real_cap["tabs"]
            assert mock_cap["demandSources"] == real_cap["demandSources"]
            assert "mock" not in set(mock_cap["fields"].values())
            assert "mock" not in set(mock_cap["sections"].values())

            # 2. real 角色：logCards 与对应配置分组保持同一真相口径，且与 evt-state.capabilities 完全一致
            assert real_cap["engineType"] == "wechat_vision"
            assert (
                real_cap["logCards"]
                == real_cap["capabilities"]
                == real_evt["capabilities"]
            )

            assert real_cap["logCards"]["登录与连接"] == "connected"
            assert real_cap["logCards"]["贸易港口"] == "connected"
            for partial_card in (
                "建筑",
                "工厂",
                "农田",
                "居民需求",
                "资源",
                "福利",
                "试炼副本",
                "博物馆探宝",
                "联盟",
                "世界",
                "英雄",
                "藏品",
                "竞技场",
                "积分赛",
                "活动",
            ):
                assert real_cap["logCards"][partial_card] == "partial", (
                    f"真实引擎下卡片「{partial_card}」存在未实现字段，必须为 partial"
                )
            for unimpl_card in (
                "聊天",
                "海商王",
                "联盟商船",
                "闯关",
                "钻石统计",
                "远征副本",
            ):
                assert real_cap["logCards"][unimpl_card] == "unimplemented"
            assert real_cap["logCards"]["装备厂"] == "partial"
            assert real_cap["logCards"]["海兽"] == "partial"


def test_subset_engine_and_raw_caps_dict_never_produce_false_greens(
    tmp_path: Path,
) -> None:
    """验证 RealExecutionEngine 子集对象与 raw_caps dict 两种输入途径均严格遵守精确字段清单。"""
    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "subset.db")
    sink = EngineSink(store)
    subset_reg = ModuleRegistry((IslandBuildingModule(), BattleTrialModule()))
    subset_engine = RealExecutionEngine(
        sink,
        module_registry=subset_reg,
        platform_ports=build_offline_platform_ports(frames=[]).ports,
        enable_background_loop=False,
    )

    assert subset_engine.get_implemented_config_paths() == frozenset(
        {
            "island.building.enabled",
            "island.building.collect",
            "battle.trial.enabled",
        }
    )

    by_engine = resolve_account_capabilities(assets, subset_engine, "wechat_vision")
    assert by_engine["fields"]["island.building.enabled"] == "connected"
    assert by_engine["fields"]["island.building.collect"] == "connected"
    assert by_engine["fields"]["island.building.build"] == "unimplemented"
    assert by_engine["fields"]["battle.trial.enabled"] == "connected"
    assert by_engine["fields"]["battle.trial.samePowerRetryCount"] == "unimplemented"
    assert by_engine["fields"]["island.factory.enabled"] == "unimplemented"
    assert by_engine["sections"]["island:建筑"] == "partial"
    assert by_engine["sections"]["battle:试炼副本"] == "partial"
    assert by_engine["sections"]["battle:英雄经验副本"] == "unimplemented"
    assert by_engine["logCards"]["建筑"] == "partial"
    assert by_engine["logCards"]["试炼副本"] == "partial"
    assert by_engine["logCards"]["工厂"] == "unimplemented"

    # 仅传入 raw_caps dict 时同样严格使用精确字段清单，绝不产生整组假绿
    by_dict = resolve_account_capabilities(
        assets,
        {"island.building": "connected"},
        "wechat_vision",
    )
    assert by_dict["fields"]["island.building.enabled"] == "connected"
    assert by_dict["fields"]["island.building.collect"] == "connected"
    assert by_dict["fields"]["island.building.build"] == "unimplemented"
    assert by_dict["sections"]["island:建筑"] == "partial"
    assert by_dict["logCards"]["建筑"] == "partial"


def test_extract_engine_implemented_config_paths_preserves_explicit_empty_set() -> None:
    """单一 helper 必须严格区分无方法/返回 None 与显式空集 frozenset()/set()/()，绝不把显式空集吞成 None。"""

    class _NoMethodEngine:
        pass

    class _NoneEngine:
        def get_implemented_config_paths(self):
            return None

    class _EmptyFrozenSetEngine:
        def get_implemented_config_paths(self) -> frozenset[str]:
            return frozenset()

    class _EmptyTupleEngine:
        def get_implemented_config_paths(self) -> tuple[str, ...]:
            return ()

    class _CustomPathsEngine:
        def get_implemented_config_paths(self) -> list[str]:
            return [" island.building.collect ", "", "basic.hostingTime"]

    assert extract_engine_implemented_config_paths(None) is None
    assert (
        extract_engine_implemented_config_paths({"island.building": "connected"})
        is None
    )
    assert extract_engine_implemented_config_paths(_NoMethodEngine()) is None
    assert extract_engine_implemented_config_paths(_NoneEngine()) is None

    empty_fs = extract_engine_implemented_config_paths(_EmptyFrozenSetEngine())
    assert empty_fs == frozenset()
    assert empty_fs is not None

    empty_tp = extract_engine_implemented_config_paths(_EmptyTupleEngine())
    assert empty_tp == frozenset()
    assert empty_tp is not None

    assert extract_engine_implemented_config_paths(_CustomPathsEngine()) == frozenset(
        {"island.building.collect", "basic.hostingTime"}
    )


@pytest.mark.asyncio
async def test_explicit_empty_implemented_config_paths_returns_zero_connected_fields(
    tmp_path: Path,
) -> None:
    """当自定义引擎显式返回 frozenset() 时，解析器与 HTTP 能力接口必须准确返回 0 项已实现字段（绝不回退默认 95 项）。"""
    assets = load_static_asset_bundle()

    # 1. 直接调用 resolve_account_capabilities 显式传入 frozenset()（即使传入默认 24 个已注册真实模块能力字典）
    default_reg = build_default_module_registry()
    resolved_empty = resolve_account_capabilities(
        assets,
        default_reg.derive_capabilities(),
        "wechat_vision",
        implemented_config_paths=frozenset(),
    )
    connected_fields = [
        p for p, st in resolved_empty["fields"].items() if st == "connected"
    ]
    partial_fields = [
        p for p, st in resolved_empty["fields"].items() if st == "partial"
    ]
    assert connected_fields == []
    assert partial_fields == []
    assert all(st == "unimplemented" for st in resolved_empty["fields"].values())
    assert all(st == "unimplemented" for st in resolved_empty["sections"].values())

    # 2. HTTP 路由层：自定义引擎显式返回 frozenset() 时，/capabilities 必须返回 0 项已实现字段，evt-state 保持同口径
    class _EmptyImplementedEngine:
        def get_capabilities(self) -> dict[str, str]:
            return {"island.building": "connected", "island.cargo": "connected"}

        def get_implemented_config_paths(self) -> frozenset[str]:
            return frozenset()

    app = create_app(
        db_path=tmp_path / "data" / "empty_engine.db",
        enable_mock_background_loop=False,
    )
    async with app.router.lifespan_context(app):
        app.state.engines["wechat_vision"] = _EmptyImplementedEngine()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            real_role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "零实现自定义引擎号",
                        "channel": "微信小游戏",
                        "serverName": "9服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]

            cap_data = (
                await client.get(f"/api/game-accounts/{real_role['id']}/capabilities")
            ).json()["data"]
            evt_data = (
                await client.get(f"/api/game-accounts/evt-state?id={real_role['id']}")
            ).json()["data"]

            non_virtual_connected = [
                p
                for p, st in cap_data["fields"].items()
                if not p.startswith("@") and st == "connected"
            ]
            assert non_virtual_connected == []
            assert all(st == "unimplemented" for st in cap_data["fields"].values())
            assert cap_data["logCards"] == evt_data["capabilities"]
            assert cap_data["logCards"]["贸易港口"] == "partial"
            assert cap_data["logCards"]["建筑"] == "partial"
