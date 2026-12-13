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

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]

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


# 复合配置分组 -> 包含的细粒度子模块集合（混合 connected 与 unimplemented 时聚合为 partial）
COMPOSITE_SECTION_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = {
    "guild:联盟": ("guild.order", "guild.aidAndTech"),
}

# 复合日志抽屉卡片 -> 包含的细粒度子模块集合（混合 connected 与 unimplemented 时聚合为 partial）
COMPOSITE_LOG_CARD_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = {
    "联盟": ("guild.order", "guild.aidAndTech", "guild.fortification"),
    "海兽": ("island.pet.breed", "island.pet.combat"),
}


def _aggregate_composite_status(statuses: tuple[CapabilityStatus, ...]) -> CapabilityStatus:
    if not statuses:
        return "unimplemented"
    if all(st == "mock" for st in statuses):
        return "mock"
    has_connected = any(st in ("connected", "partial") for st in statuses)
    all_connected = all(st == "connected" for st in statuses)
    if all_connected:
        return "connected"
    if has_connected:
        return "partial"
    return "unimplemented"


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
    if status == "partial":
        return "部分实现"
    if status == "mock":
        return "尚未实现（当前为模拟数据）"
    return "尚未实现"


def _normalize_declared_status(raw_val: Any) -> CapabilityStatus:
    val = str(raw_val or "").strip()
    if val == "connected":
        return "connected"
    if val == "partial":
        return "partial"
    if val == "mock":
        return "mock"
    return "unimplemented"


def _resolve_base_module_map(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str] | None,
) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in ALL_CAPABILITY_MODULE_IDS}

    raw_caps = dict(raw_capabilities or {})
    # 严格尊重绑定引擎返回的显式声明：缺失声明或 {"default": "unimplemented"} 一律降级为 unimplemented，
    # 绝不用硬编码 MVP 列表反向升格为 connected
    fallback: CapabilityStatus = (
        "connected" if str(raw_caps.get("default", "")) == "connected" else "unimplemented"
    )
    base_modules: dict[str, CapabilityStatus] = {
        mod: fallback for mod in ALL_CAPABILITY_MODULE_IDS
    }
    for key, raw_val in raw_caps.items():
        if key == "default":
            continue
        status_val = _normalize_declared_status(raw_val)
        if status_val == "mock":
            status_val = "unimplemented"
        canonical = CAPABILITY_ALIAS_TO_CANONICAL.get(key, key)
        base_modules[canonical] = status_val
        if key != canonical:
            base_modules[key] = status_val
    return base_modules


def resolve_account_card_capabilities(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str] | None,
) -> dict[str, CapabilityStatus]:
    """解析指定引擎类型下全部 25 类默认日志模块卡片的能力状态（mock / connected / partial / unimplemented）。"""
    if engine_type == "mock":
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    raw_caps = dict(raw_capabilities or {})
    base_modules = _resolve_base_module_map(engine_type, raw_caps)
    resolved: dict[str, CapabilityStatus] = {}

    for card_name in DEFAULT_25_CARD_MODULES:
        if card_name in raw_caps:
            direct_st = _normalize_declared_status(raw_caps[card_name])
            resolved[card_name] = (
                direct_st if direct_st in ("connected", "partial") else "unimplemented"
            )
            continue

        composite_mods = COMPOSITE_LOG_CARD_CAPABILITY_MODULES.get(card_name)
        if composite_mods is not None:
            # 若显式通过整组别名（如 "guild": "connected"）声明整卡已实现，则直接采用
            explicit_group_connected = any(
                alias_id not in composite_mods
                and str(raw_caps.get(alias_id, "")) == "connected"
                for alias_id in CARD_CAPABILITY_ALIASES.get(card_name, ())
            )
            if explicit_group_connected:
                resolved[card_name] = "connected"
            else:
                sub_statuses = tuple(
                    base_modules.get(sub_mod, "unimplemented") for sub_mod in composite_mods
                )
                resolved[card_name] = _aggregate_composite_status(sub_statuses)
            continue

        primary_id = LOG_CARD_TO_CAPABILITY_MODULE[card_name]
        status = base_modules.get(primary_id, "unimplemented")
        if status not in ("connected", "partial"):
            for alias_id in CARD_CAPABILITY_ALIASES.get(card_name, ()):
                alias_val = str(raw_caps.get(alias_id, ""))
                if alias_val in ("connected", "partial"):
                    status = "connected" if alias_val == "connected" else "partial"
                    break
        resolved[card_name] = status if status in ("connected", "partial") else "unimplemented"
    return resolved


def resolve_account_capabilities(
    assets: StaticAssetBundle,
    engine_or_capabilities: ExecutionEngine | Mapping[str, str] | None,
    engine_type: str,
) -> dict[str, Any]:
    if engine_or_capabilities is None:
        raw_caps: dict[str, str] = {}
    elif isinstance(engine_or_capabilities, Mapping):
        raw_caps = {str(k): str(v) for k, v in engine_or_capabilities.items()}
    else:
        raw_caps = {str(k): str(v) for k, v in (engine_or_capabilities.get_capabilities() or {}).items()}
    base_modules = _resolve_base_module_map(engine_type, raw_caps)
    fallback_status: CapabilityStatus = "mock" if engine_type == "mock" else "unimplemented"

    sections: dict[str, CapabilityStatus] = {}
    tabs_summary: dict[str, dict[str, Any]] = {}
    for tab in assets.schema.get("tabs", []):
        tab_key = str(tab["key"])
        groups = tab.get("groups", [])
        total_count = len(groups)
        connected_count = 0
        partial_count = 0
        all_mock = True
        for grp in groups:
            sec_key = f"{tab_key}:{grp['label']}"
            composite_sec_mods = COMPOSITE_SECTION_CAPABILITY_MODULES.get(sec_key)
            if engine_type != "mock" and composite_sec_mods is not None:
                sec_status = _aggregate_composite_status(
                    tuple(base_modules.get(m, fallback_status) for m in composite_sec_mods)
                )
            else:
                mod_id = SECTION_TO_CAPABILITY_MODULE.get(sec_key, f"{tab_key}.unknown")
                sec_status = base_modules.get(mod_id, fallback_status)
            sections[sec_key] = sec_status
            if sec_status == "connected":
                connected_count += 1
            elif sec_status == "partial":
                partial_count += 1
            if sec_status != "mock":
                all_mock = False

        active_group_count = connected_count + partial_count
        if engine_type == "mock" and all_mock:
            tabs_summary[tab_key] = {
                "status": "mock",
                "label": "尚未实现（当前为模拟数据）",
                "connectedCount": 0,
                "totalCount": total_count,
            }
        elif total_count > 0 and connected_count == total_count and partial_count == 0:
            tabs_summary[tab_key] = {
                "status": "connected",
                "label": "已实现",
                "connectedCount": connected_count,
                "totalCount": total_count,
            }
        elif active_group_count > 0:
            tabs_summary[tab_key] = {
                "status": "partial",
                "label": f"部分实现 {active_group_count}/{total_count}",
                "connectedCount": active_group_count,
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
