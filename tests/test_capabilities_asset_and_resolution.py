"""单一静态能力资产 capabilities.json 驱动的能力解析、别名规范化与复合聚合测试。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    CAPABILITY_ALIAS_TO_CANONICAL,
    CARD_CAPABILITY_ALIASES,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    COMPOSITE_SECTION_CAPABILITY_MODULES,
    DEMAND_SOURCE_TO_CAPABILITY_MODULE,
    LOG_CARD_TO_CAPABILITY_MODULE,
    SECTION_TO_CAPABILITY_MODULE,
    resolve_account_capabilities,
    resolve_account_card_capabilities,
)
from backend.schema.assets import load_static_asset_bundle


def test_default_capability_mappings_cover_all_sections_demands_cards_and_composites() -> None:
    assert len(SECTION_TO_CAPABILITY_MODULE) == 68
    assert len(DEMAND_SOURCE_TO_CAPABILITY_MODULE) == 12
    assert len(LOG_CARD_TO_CAPABILITY_MODULE) == 25
    assert len(CARD_CAPABILITY_ALIASES) == 25
    assert len(CAPABILITY_ALIAS_TO_CANONICAL) == 11
    assert len(ALL_CAPABILITY_MODULE_IDS) == 69

    assert COMPOSITE_SECTION_CAPABILITY_MODULES == {
        "guild:联盟": ("guild.order", "guild.aidAndTech"),
        "island:采集": (
            "island.gather.salvage",
            "island.gather.fishing",
            "island.gather.diving",
            "island.floater",
            "island.gather.enhance",
            "island.gather.extra",
        ),
        "hero:英雄": ("hero.recruit", "hero.growth"),
        "antique:藏品": ("antique.recruit", "antique.core"),
        "welfare:激励广告": (
            "welfare.adShop",
            "hero.adRecruit",
            "antique.adRecruit",
            "battle.trial.adSweep",
            "battle.stage.adAfk",
        ),
    }
    assert COMPOSITE_LOG_CARD_CAPABILITY_MODULES == {
        "活动": ("activity.general", "activity.weekOrder"),
        "联盟": ("guild.order", "guild.aidAndTech", "guild.fortification"),
        "海兽": ("island.pet.breed", "island.pet.combat"),
        "资源": (
            "island.gather.salvage",
            "island.gather.fishing",
            "island.gather.diving",
            "island.floater",
        ),
        "世界": (
            "world.fleet",
            "world.report",
            "world.treasureLoot",
            "world.chipMine",
            "world.worldBoss",
            "world.pirate",
            "world.radar",
            "world.resField",
            "cityWar.core",
        ),
        "英雄": ("hero.recruit", "hero.growth"),
        "藏品": ("antique.recruit", "antique.core"),
        "福利": (
            "welfare.daily",
            "welfare.adShop",
            "hero.adRecruit",
            "antique.adRecruit",
            "battle.trial.adSweep",
            "battle.stage.adAfk",
        ),
    }


def test_world_composite_card_aggregates_radar_and_world_submodules_across_engines() -> None:
    """「世界」复合卡片：零世界子模块 unimplemented、仅 world.radar partial、九子面板全齐 connected、模拟引擎 mock。"""
    bundle = load_static_asset_bundle()

    # 1. 未注册任何世界子模块（含仅注册无关岛屿模块）-> 零回归保持 unimplemented
    none_resolved = resolve_account_capabilities(
        bundle, {"island.basic": "connected"}, "wechat_vision"
    )
    assert none_resolved["logCards"]["世界"] == "unimplemented"
    assert none_resolved["sections"]["world:联盟情报"] == "unimplemented"

    # 2. 仅注册 world.radar -> 「世界」卡片自动聚合为 partial，配置分组「联盟情报」点亮为 connected
    radar_only = resolve_account_capabilities(bundle, {"world.radar": "connected"}, "wechat_vision")
    assert radar_only["logCards"]["世界"] == "partial"
    assert radar_only["capabilities"]["世界"] == "partial"
    assert radar_only["sections"]["world:联盟情报"] == "connected"
    assert radar_only["tabs"]["world"]["status"] == "partial"
    assert (
        resolve_account_card_capabilities("wechat_vision", {"world.radar": "connected"})["世界"]
        == "partial"
    )

    # 3. 全部世界子模块（九个世界子面板对应模块）就绪 -> connected
    all_world = {
        mod_id: "connected"
        for mod_id in (
            "world.fleet",
            "world.report",
            "world.treasureLoot",
            "world.chipMine",
            "world.worldBoss",
            "world.pirate",
            "world.radar",
            "world.resField",
            "cityWar.core",
        )
    }
    all_world_field_paths = frozenset(
        str(fld["path"])
        for tab in bundle.schema["tabs"]
        if tab["key"] in ("world", "cityWar")
        for grp in tab["groups"]
        for fld in grp["fields"]
        if not fld.get("hidden") and not str(fld["path"]).startswith("@")
    )
    full_resolved = resolve_account_capabilities(
        bundle, all_world, "wechat_vision", implemented_config_paths=all_world_field_paths
    )
    assert full_resolved["logCards"]["世界"] == "connected"

    # 缺任意一个世界子模块仍诚实为 partial
    missing_city_war = {k: v for k, v in all_world.items() if k != "cityWar.core"}
    assert (
        resolve_account_capabilities(
            bundle, missing_city_war, "wechat_vision", implemented_config_paths=all_world_field_paths
        )["logCards"]["世界"]
        == "partial"
    )

    # 4. 历史整组别名 "world" 显式 connected 仍整卡直通（向后兼容）
    assert (
        resolve_account_capabilities(bundle, {"world": "connected"}, "wechat_vision")["logCards"]["世界"]
        == "connected"
    )

    # 5. 模拟引擎继续保持 mock
    mock_resolved = resolve_account_capabilities(bundle, {"world.radar": "connected"}, "mock")
    assert mock_resolved["logCards"]["世界"] == "mock"
    assert resolve_account_card_capabilities("mock", {})["世界"] == "mock"


def test_world_radar_module_descriptor_routes_to_world_card() -> None:
    """world.radar 模块未显式声明 target_card 时由 compositeLogCards 自动归属到「世界」卡片。"""
    from backend.engine.core.contracts import ModuleDescriptor

    assert ModuleDescriptor(module_id="world.radar").target_card == "世界"
    assert ModuleDescriptor(module_id="world.fleet").target_card == "世界"
    # 聊天虽属 world 域，但归属独立「聊天」卡片
    assert ModuleDescriptor(module_id="world.chat").target_card == "聊天"


def test_resolve_account_capabilities_reads_mappings_from_asset_bundle_dynamically(
    tmp_path: Path,
) -> None:
    repo_assets = Path(__file__).resolve().parents[1] / "backend" / "assets"
    custom_assets_dir = tmp_path / "custom_assets"
    shutil.copytree(repo_assets, custom_assets_dir)

    cap_path = custom_assets_dir / "capabilities.json"
    cap_data = json.loads(cap_path.read_text(encoding="utf-8"))
    # 在自定义静态资产中修改分组、需求源与复合卡片规则，验证解析器绝不回退到硬编码字典
    cap_data["sections"]["island:博物馆"] = "custom.museum.v2"
    cap_data["demandSources"]["museum"] = "custom.museum.v2"
    cap_data["compositeLogCards"]["博物馆探宝"] = ["island.museum", "custom.museum.v2"]
    cap_path.write_text(json.dumps(cap_data, ensure_ascii=False, indent=2), encoding="utf-8")

    custom_bundle = load_static_asset_bundle(custom_assets_dir)
    resolved = resolve_account_capabilities(
        custom_bundle,
        {"custom.museum.v2": "connected"},
        "wechat_vision",
    )

    assert resolved["sections"]["island:博物馆"] == "connected"
    assert resolved["demandSources"]["museum"] == "connected"
    assert resolved["logCards"]["博物馆探宝"] == "partial"

    resolved_all = resolve_account_capabilities(
        custom_bundle,
        {"island.museum": "connected", "custom.museum.v2": "connected"},
        "wechat_vision",
    )
    assert resolved_all["logCards"]["博物馆探宝"] == "connected"

    direct_cards = resolve_account_card_capabilities(
        "wechat_vision",
        {"custom.museum.v2": "connected"},
        capabilities_asset=custom_bundle.capabilities,
    )
    assert direct_cards["博物馆探宝"] == "partial"


def test_composite_sections_and_cards_aggregate_unimplemented_partial_connected_and_mock() -> None:
    bundle = load_static_asset_bundle()

    # 1. 全未实现 -> unimplemented
    none_resolved = resolve_account_capabilities(bundle, {}, "wechat_vision")
    assert none_resolved["sections"]["guild:联盟"] == "unimplemented"
    assert none_resolved["logCards"]["联盟"] == "unimplemented"
    assert none_resolved["logCards"]["海兽"] == "unimplemented"

    # 2. 混合已实现/未实现 -> partial
    mixed_resolved = resolve_account_capabilities(
        bundle,
        {"guild.order": "connected", "island.pet.breed": "connected"},
        "wechat_vision",
    )
    assert mixed_resolved["sections"]["guild:联盟"] == "partial"
    assert mixed_resolved["logCards"]["联盟"] == "partial"
    assert mixed_resolved["logCards"]["海兽"] == "partial"
    assert mixed_resolved["tabs"]["guild"]["label"] == "部分实现 1/3"

    # 3. 全部子模块已实现 -> connected
    full_resolved = resolve_account_capabilities(
        bundle,
        {
            "guild.order": "connected",
            "guild.aidAndTech": "connected",
            "guild.fortification": "connected",
            "island.pet.breed": "connected",
            "island.pet.combat": "connected",
        },
        "wechat_vision",
    )
    assert full_resolved["sections"]["guild:联盟"] == "connected"
    assert full_resolved["logCards"]["联盟"] == "connected"
    # island.pet.breed 已接入一期核心字段（feed/decompose 为二期未实现），零假绿聚合为 partial
    assert full_resolved["logCards"]["海兽"] == "partial"

    # 4. mock 引擎 -> 配置分组基于真实默认注册表推导，日志卡片保持全量 mock
    mock_resolved = resolve_account_capabilities(bundle, {}, "mock")
    assert mock_resolved["sections"]["guild:联盟"] == "partial"
    assert mock_resolved["logCards"]["联盟"] == "mock"
    assert mock_resolved["logCards"]["海兽"] == "mock"


def test_capability_aliases_normalize_to_canonical_modules_and_support_group_aliases() -> None:
    bundle = load_static_asset_bundle()

    resolved = resolve_account_capabilities(
        bundle,
        {
            "welfare.free": "connected",
            "island.harbor": "connected",
            "guild": "connected",
        },
        "wechat_vision",
    )

    assert resolved["modules"]["welfare.daily"] == "connected"
    assert resolved["sections"]["welfare:福利"] == "partial"
    assert resolved["logCards"]["福利"] == "partial"

    assert resolved["modules"]["island.cargo"] == "connected"
    assert resolved["sections"]["island:贸易港口"] == "connected"
    assert resolved["demandSources"]["trade"] == "connected"
    assert resolved["logCards"]["贸易港口"] == "connected"

    # 整组别名 "guild": "connected" 将复合卡片「联盟」识别为 connected
    assert resolved["logCards"]["联盟"] == "connected"


def test_gather_composite_section_resource_card_and_alias_short_circuit_guard() -> None:
    """方案 6A：island:采集 四模块全注册诚实聚合为 partial；资源卡片子集 partial/全齐 connected，不被 island.basic 短路，且保留 island.gather/resources 兼容别名。"""
    bundle = load_static_asset_bundle()

    # 1. 仅注册 island.basic（登录与连接主模块）时，「资源」卡片不得被 cardAliases 中的 island.basic 误短路为 connected
    basic_only = resolve_account_capabilities(
        bundle,
        {"island.basic": "connected"},
        "wechat_vision",
    )
    assert basic_only["logCards"]["登录与连接"] == "connected"
    assert basic_only["logCards"]["资源"] == "unimplemented"
    assert basic_only["sections"]["island:采集"] == "unimplemented"

    # 2. 注册 island.basic + 采集子集（如拾荒+漂浮物）-> island:采集 为 partial，「资源」卡片必须诚实为 partial（绝不因 island.basic 短路）
    subset_resolved = resolve_account_capabilities(
        bundle,
        {
            "island.basic": "connected",
            "island.gather.salvage": "connected",
            "island.floater": "connected",
        },
        "wechat_vision",
    )
    assert subset_resolved["sections"]["island:采集"] == "partial"
    assert subset_resolved["logCards"]["资源"] == "partial"

    # 3. 四大采集模块全齐 -> island:采集 诚实为 partial（5/12，含未实现的钥匙开箱/采集升级/资源包），「资源」卡片与配置分组同口径保持 partial
    four_gather_resolved = resolve_account_capabilities(
        bundle,
        {
            "island.basic": "connected",
            "island.gather.salvage": "connected",
            "island.gather.fishing": "connected",
            "island.gather.diving": "connected",
            "island.floater": "connected",
        },
        "wechat_vision",
    )
    assert four_gather_resolved["sections"]["island:采集"] == "partial"
    assert four_gather_resolved["logCards"]["资源"] == "partial"

    # 4. 全部 6 项采集细粒度模块实现时，island:采集 才升格为 connected
    all_six_resolved = resolve_account_capabilities(
        bundle,
        {
            "island.gather.salvage": "connected",
            "island.gather.fishing": "connected",
            "island.gather.diving": "connected",
            "island.floater": "connected",
            "island.gather.enhance": "connected",
            "island.gather.extra": "connected",
        },
        "wechat_vision",
    )
    assert all_six_resolved["sections"]["island:采集"] == "connected"
    assert all_six_resolved["logCards"]["资源"] == "connected"

    # 5. 向后兼容历史快照与外部调用：显式声明 island.gather 或 resources 为 connected 时，「资源」卡片仍解析为 connected
    legacy_gather = resolve_account_capabilities(
        bundle,
        {"island.gather": "connected"},
        "wechat_vision",
    )
    assert legacy_gather["logCards"]["资源"] == "connected"

    legacy_resources = resolve_account_capabilities(
        bundle,
        {"resources": "connected"},
        "wechat_vision",
    )
    assert legacy_resources["logCards"]["资源"] == "connected"


def test_module_descriptor_infers_target_card_from_capabilities_asset_without_prefix_hardcode() -> None:
    """ModuleDescriptor.target_card 自动推导严格遵循 capabilities.json 单一静态资产，不依赖 island.gather. 前缀硬编码。"""
    from backend.engine.core.contracts import ModuleDescriptor

    for mod_id in (
        "island.gather.salvage",
        "island.gather.fishing",
        "island.gather.diving",
        "island.floater",
        "island.gather",
    ):
        assert ModuleDescriptor(module_id=mod_id).target_card == "资源"

    assert ModuleDescriptor(module_id="island.basic").target_card == "登录与连接"
    # 未列入 compositeLogCards["资源"] 的任意 island.gather.* 键不得因前缀特判被误归属至「资源」
    assert ModuleDescriptor(module_id="island.gather.enhance").target_card == ""
    assert ModuleDescriptor(module_id="island.gather.unknown_probe").target_card == ""
