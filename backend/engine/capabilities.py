"""细粒度子模块三态能力声明（CapabilityModuleId）与九大页签/67分组/12需求源/25日志卡片权威映射。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping

from backend.engine.card_prefs import (
    DEFAULT_25_CARD_MODULES,
    EXCLUDED_LEGACY_CARD_NAMES,
    WORLD_9_SECTION_KEYS,
    sanitize_card_preferences,
)
from backend.schema.assets import StaticAssetBundle

if TYPE_CHECKING:
    from backend.engine.protocol import ExecutionEngine

CapabilityStatus = Literal["mock", "connected", "unimplemented"]

# 67 个配置分组 ("<tab>:<section>") -> 规范 CapabilityModuleId
SECTION_TO_CAPABILITY_MODULE: dict[str, str] = {
    # 1. 基地 (17 groups: 7 connected in MVP, 10 unimplemented)
    "island:基础设置": "island.basic",
    "island:建筑": "island.building",
    "island:工厂": "island.factory",
    "island:农田": "island.farm",
    "island:采集": "island.gather",
    "island:居民需求": "island.resident",
    "island:贸易港口": "island.cargo",
    "island:随机事件": "island.choiceEvent",
    "island:海兽培育室": "island.pet.breed",
    "island:海兽战备室": "island.pet.combat",
    "island:装备厂": "island.equip",
    "island:博物馆": "island.museum",
    "island:家园": "island.homeland",
    "island:加速设置": "island.accelerator",
    "island:钻石设置": "island.diamond",
    "island:每日点金": "island.dailyGold",
    "island:折扣商店": "island.discountShop",
    # 2. 英雄 (2 groups)
    "hero:英雄": "hero.growth",
    "hero:英雄补给": "hero.supply",
    # 3. 藏品 (1 group)
    "antique:藏品": "antique.core",
    # 4. 挑战 (9 groups: 4 free trial groups connected in MVP, 5 unimplemented)
    "battle:队伍阵型": "battle.formations",
    "battle:主线闯关": "battle.stage",
    "battle:竞技场": "battle.arena",
    "battle:试炼副本": "battle.trial",
    "battle:英雄经验副本": "battle.trial",
    "battle:强化石副本": "battle.trial",
    "battle:海兽经验副本": "battle.trial",
    "battle:积分赛": "battle.league",
    "battle:远征副本": "battle.expedition",
    # 5. 世界 (14 groups)
    "world:战报奖励": "world.report",
    "world:舰队设置": "world.fleet",
    "world:世界BOSS": "world.worldBoss",
    "world:海盗": "world.pirate",
    "world:资源地": "world.resField",
    "world:硅矿": "world.chipMine",
    "world:硅矿 · 舰队1": "world.chipMine",
    "world:硅矿 · 舰队2": "world.chipMine",
    "world:硅矿 · 舰队3": "world.chipMine",
    "world:搁浅的货轮": "world.treasureLoot",
    "world:搁浅的货轮 · 舰队1": "world.treasureLoot",
    "world:搁浅的货轮 · 舰队2": "world.treasureLoot",
    "world:搁浅的货轮 · 舰队3": "world.treasureLoot",
    "world:联盟情报": "world.radar",
    # 6. 联盟 (3 groups: 募兵子集为 guild.order，互助/科技/商船/工事尚未落地)
    "guild:联盟": "guild.aidAndTech",
    "guild:联盟商船": "guild.merchant",
    "guild:联盟工事": "guild.fortification",
    # 7. 活动 (16 groups)
    "activity:不差钱商人": "activity.weekOrder",
    "activity:超凡英雄活动": "activity.heroRaid",
    "activity:海商王": "activity.seaKing",
    "activity:周（每日）活动": "activity.weekly",
    "activity:活动设置": "activity.general",
    "activity:酆都诡事": "activity.fengdu",
    "activity:龙王罗盘": "activity.compass",
    "activity:远古邪龟": "activity.ancientTurtle",
    "activity:远古邪龟 · 出征舰队1": "activity.ancientTurtle",
    "activity:远古邪龟 · 出征舰队2": "activity.ancientTurtle",
    "activity:远古邪龟 · 出征舰队3": "activity.ancientTurtle",
    "activity:走江踏浪": "activity.riverWaves",
    "activity:双节活动（中秋国庆活动）": "activity.midAutumn",
    "activity:水世界牌": "activity.cardGame",
    "activity:机械蛞蝓入侵": "activity.mechanicalSlug",
    "activity:极限试炼": "activity.ultraTrial",
    # 8. 福利 (1 group: connected in MVP)
    "welfare:福利": "welfare.daily",
    # 9. 城战 (4 groups)
    "cityWar:城战": "cityWar.core",
    "cityWar:城战 · 舰队1": "cityWar.core",
    "cityWar:城战 · 舰队2": "cityWar.core",
    "cityWar:城战 · 舰队3": "cityWar.core",
}

# 12 类需求优先级来源 -> 规范 CapabilityModuleId（MVP 已实现 4 类，尚未实现 8 类）
DEMAND_SOURCE_TO_CAPABILITY_MODULE: dict[str, str] = {
    "trade": "island.cargo",
    "museum": "island.museum",
    "guildShip": "guild.merchant",
    "heroRaid": "activity.heroRaid",
    "guild": "guild.order",
    "resident": "island.resident",
    "weekOrder": "activity.weekOrder",
    "building": "island.building.construct",
    "refugee": "island.refugee",
    "petAdvance": "island.pet.combat",
    "petFeed": "island.pet.breed",
    "factory": "island.factory",
}

# 25 类日志抽屉卡片 -> 主规范 CapabilityModuleId
LOG_CARD_TO_CAPABILITY_MODULE: dict[str, str] = {
    "登录与连接": "island.basic",
    "资源": "island.basic",
    "世界": "world.fleet",
    "聊天": "world.chat",
    "活动": "activity.general",
    "海商王": "activity.seaKing",
    "联盟商船": "guild.merchant",
    "工厂": "island.factory",
    "农田": "island.farm",
    "居民需求": "island.resident",
    "联盟": "guild.order",
    "建筑": "island.building",
    "贸易港口": "island.cargo",
    "博物馆探宝": "island.museum",
    "闯关": "battle.stage",
    "装备厂": "island.equip",
    "海兽": "island.pet.breed",
    "英雄": "hero.growth",
    "藏品": "antique.core",
    "试炼副本": "battle.trial",
    "福利": "welfare.daily",
    "钻石统计": "island.diamond",
    "竞技场": "battle.arena",
    "积分赛": "battle.league",
    "远征副本": "battle.expedition",
}

# 25 类日志卡片兼容别名 CapabilityModuleId（支持自定义引擎适配器按简写或同义域声明）
CARD_CAPABILITY_ALIASES: dict[str, tuple[str, ...]] = {
    "登录与连接": ("island.basic", "basic", "login"),
    "资源": ("island.basic", "island.gather", "resources"),
    "世界": ("world.fleet", "world"),
    "聊天": ("world.chat", "chat"),
    "活动": ("activity.general", "activity"),
    "海商王": ("activity.seaKing", "world.trade"),
    "联盟商船": ("guild.merchant", "guild.guildShip"),
    "工厂": ("island.factory", "factory"),
    "农田": ("island.farm", "farm"),
    "居民需求": ("island.resident", "resident"),
    "联盟": ("guild.order", "guild"),
    "建筑": ("island.building", "building"),
    "贸易港口": ("island.cargo", "island.harbor", "island.trade", "trade"),
    "博物馆探宝": ("island.museum", "museum"),
    "闯关": ("battle.stage", "stage"),
    "装备厂": ("island.equip", "island.equipment", "equipment"),
    "海兽": ("island.pet.breed", "island.pet.combat", "island.pet", "pet"),
    "英雄": ("hero.growth", "hero"),
    "藏品": ("antique.core", "antique"),
    "试炼副本": ("battle.trial", "trial"),
    "福利": ("welfare.daily", "welfare.free", "welfare.redeemCode", "welfare"),
    "钻石统计": ("island.diamond", "diamond"),
    "竞技场": ("battle.arena", "arena"),
    "积分赛": ("battle.league", "league"),
    "远征副本": ("battle.expedition", "expedition"),
}

CAPABILITY_ALIAS_TO_CANONICAL: dict[str, str] = {
    "welfare.free": "welfare.daily",
    "welfare.redeemCode": "welfare.daily",
    "island.harbor": "island.cargo",
    "island.trade": "island.cargo",
    "island.equipment": "island.equip",
    "island.pet": "island.pet.breed",
    "world": "world.fleet",
    "chat": "world.chat",
    "activity": "activity.general",
    "hero": "hero.growth",
    "antique": "antique.core",
}

ALL_CAPABILITY_MODULE_IDS: tuple[str, ...] = tuple(
    sorted(
        set(SECTION_TO_CAPABILITY_MODULE.values())
        | set(DEMAND_SOURCE_TO_CAPABILITY_MODULE.values())
        | set(LOG_CARD_TO_CAPABILITY_MODULE.values())
    )
)

MVP_CONNECTED_REAL_MODULES: frozenset[str] = frozenset(
    {
        "island.basic",
        "island.building",
        "island.factory",
        "island.farm",
        "island.gather",
        "island.resident",
        "island.cargo",
        "guild.order",
        "welfare.daily",
        "battle.trial",
    }
)


def build_default_capabilities(engine_type: str) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in ALL_CAPABILITY_MODULE_IDS}
    return {
        mod: ("connected" if mod in MVP_CONNECTED_REAL_MODULES else "unimplemented")
        for mod in ALL_CAPABILITY_MODULE_IDS
    }


def format_capability_badge_label(status: CapabilityStatus) -> str:
    if status == "connected":
        return "已实现"
    if status == "mock":
        return "尚未实现（当前为模拟数据）"
    return "尚未实现"


def _resolve_base_module_map(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str],
) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in ALL_CAPABILITY_MODULE_IDS}

    raw_caps = dict(raw_capabilities or {})
    # 默认占位引擎 {"default": "unimplemented"} 采用真实引擎 MVP 10 模块默认能力表；
    # 自定义引擎若显式返回了具体模块映射（不含 default），则严格以其显式声明集为准，其余置 unimplemented
    if not raw_caps or (set(raw_caps.keys()) == {"default"}):
        default_val = raw_caps.get("default")
        if default_val == "connected":
            return {mod: "connected" for mod in ALL_CAPABILITY_MODULE_IDS}
        return build_default_capabilities(engine_type)

    fallback: CapabilityStatus = (
        "connected" if raw_caps.get("default") == "connected" else "unimplemented"
    )
    base_modules: dict[str, CapabilityStatus] = {
        mod: fallback for mod in ALL_CAPABILITY_MODULE_IDS
    }
    for key, raw_val in raw_caps.items():
        if key == "default":
            continue
        status_val: CapabilityStatus = (
            "connected" if str(raw_val) == "connected" else "unimplemented"
        )
        canonical = CAPABILITY_ALIAS_TO_CANONICAL.get(key, key)
        base_modules[canonical] = status_val
        if key != canonical:
            base_modules[key] = status_val
    return base_modules


def resolve_account_card_capabilities(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str],
) -> dict[str, CapabilityStatus]:
    """解析指定引擎类型下全部 25 类默认日志模块卡片的三态能力（mock / connected / unimplemented）。"""
    if engine_type == "mock":
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    raw_caps = dict(raw_capabilities or {})
    base_modules = _resolve_base_module_map(engine_type, raw_caps)
    resolved: dict[str, CapabilityStatus] = {}

    for card_name in DEFAULT_25_CARD_MODULES:
        if card_name in raw_caps:
            resolved[card_name] = (
                "connected" if str(raw_caps[card_name]) == "connected" else "unimplemented"
            )
            continue
        primary_id = LOG_CARD_TO_CAPABILITY_MODULE[card_name]
        status = base_modules.get(primary_id, "unimplemented")
        if status != "connected":
            for alias_id in CARD_CAPABILITY_ALIASES.get(card_name, ()):
                if raw_caps.get(alias_id) == "connected":
                    status = "connected"
                    break
        resolved[card_name] = "connected" if status == "connected" else "unimplemented"
    return resolved


def resolve_account_capabilities(
    assets: StaticAssetBundle,
    engine: ExecutionEngine,
    engine_type: str,
) -> dict[str, Any]:
    raw_caps = dict(engine.get_capabilities() or {})
    base_modules = _resolve_base_module_map(engine_type, raw_caps)
    fallback_status: CapabilityStatus = "mock" if engine_type == "mock" else "unimplemented"

    sections: dict[str, CapabilityStatus] = {}
    tabs_summary: dict[str, dict[str, Any]] = {}
    for tab in assets.schema.get("tabs", []):
        tab_key = str(tab["key"])
        groups = tab.get("groups", [])
        total_count = len(groups)
        connected_count = 0
        all_mock = True
        for grp in groups:
            sec_key = f"{tab_key}:{grp['label']}"
            mod_id = SECTION_TO_CAPABILITY_MODULE.get(sec_key, f"{tab_key}.unknown")
            sec_status = base_modules.get(mod_id, fallback_status)
            sections[sec_key] = sec_status
            if sec_status == "connected":
                connected_count += 1
            if sec_status != "mock":
                all_mock = False

        if engine_type == "mock" and all_mock:
            tabs_summary[tab_key] = {
                "status": "mock",
                "label": "尚未实现（当前为模拟数据）",
                "connectedCount": 0,
                "totalCount": total_count,
            }
        elif total_count > 0 and connected_count == total_count:
            tabs_summary[tab_key] = {
                "status": "connected",
                "label": "已实现",
                "connectedCount": connected_count,
                "totalCount": total_count,
            }
        elif connected_count > 0:
            tabs_summary[tab_key] = {
                "status": "partial",
                "label": f"部分实现 {connected_count}/{total_count}",
                "connectedCount": connected_count,
                "totalCount": total_count,
            }
        else:
            tabs_summary[tab_key] = {
                "status": "unimplemented",
                "label": "尚未实现",
                "connectedCount": 0,
                "totalCount": total_count,
            }

    demand_sources: dict[str, CapabilityStatus] = {}
    for src_key, mod_id in DEMAND_SOURCE_TO_CAPABILITY_MODULE.items():
        demand_sources[src_key] = base_modules.get(mod_id, fallback_status)

    log_cards = resolve_account_card_capabilities(engine_type, raw_caps)

    return {
        "engineType": engine_type,
        "modules": base_modules,
        "sections": sections,
        "demandSources": demand_sources,
        "logCards": log_cards,
        "capabilities": log_cards,
        "tabs": tabs_summary,
    }


__all__ = [
    "ALL_CAPABILITY_MODULE_IDS",
    "CapabilityStatus",
    "DEFAULT_25_CARD_MODULES",
    "DEMAND_SOURCE_TO_CAPABILITY_MODULE",
    "EXCLUDED_LEGACY_CARD_NAMES",
    "LOG_CARD_TO_CAPABILITY_MODULE",
    "MVP_CONNECTED_REAL_MODULES",
    "SECTION_TO_CAPABILITY_MODULE",
    "WORLD_9_SECTION_KEYS",
    "build_default_capabilities",
    "format_capability_badge_label",
    "resolve_account_capabilities",
    "resolve_account_card_capabilities",
    "sanitize_card_preferences",
]
