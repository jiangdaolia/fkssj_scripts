"""25 类默认日志卡片模块权威清单、细粒度能力映射与卡片偏好清洗规则。"""

from __future__ import annotations

from typing import Any, Literal, Mapping

CapabilityStatus = Literal["mock", "connected", "unimplemented"]

DEFAULT_25_CARD_MODULES: tuple[str, ...] = (
    "登录与连接",
    "资源",
    "世界",
    "聊天",
    "活动",
    "海商王",
    "联盟商船",
    "工厂",
    "农田",
    "居民需求",
    "联盟",
    "建筑",
    "贸易港口",
    "博物馆探宝",
    "闯关",
    "装备厂",
    "海兽",
    "英雄",
    "藏品",
    "试炼副本",
    "福利",
    "钻石统计",
    "竞技场",
    "积分赛",
    "远征副本",
)

WORLD_9_SECTION_KEYS: tuple[tuple[str, str], ...] = (
    ("fleet", "舰队"),
    ("reports", "战报奖励"),
    ("cargo", "搁浅的货轮"),
    ("chipMine", "硅矿"),
    ("boss", "世界 BOSS"),
    ("pirate", "海盗"),
    ("radar", "联盟情报"),
    ("resField", "资源地"),
    ("cityWar", "城战"),
)

EXCLUDED_LEGACY_CARD_NAMES: frozenset[str] = frozenset(
    {"全部", "城战", "硅矿", "远古邪龟", "走江踏浪"}
)

# 25 类日志卡片到规范 CapabilityModuleId 的多重映射（对接 #28 真实引擎渐进挂载）
CARD_TO_CAPABILITY_IDS: dict[str, tuple[str, ...]] = {
    "登录与连接": ("island.basic", "basic", "login"),
    "资源": ("island.basic", "island.gather", "resources"),
    "世界": ("world",),
    "聊天": ("chat", "world.chat"),
    "活动": ("activity",),
    "海商王": ("world.trade", "activity.seaKing", "activity"),
    "联盟商船": ("guild.merchant", "guild.guildShip"),
    "工厂": ("island.factory", "factory"),
    "农田": ("island.farm", "farm"),
    "居民需求": ("island.resident", "resident"),
    "联盟": ("guild.order", "guild"),
    "建筑": ("island.building", "building"),
    "贸易港口": ("island.harbor", "island.trade", "trade"),
    "博物馆探宝": ("island.museum", "museum"),
    "闯关": ("battle.stage", "stage"),
    "装备厂": ("island.equipment", "equipment"),
    "海兽": ("island.pet", "pet"),
    "英雄": ("hero",),
    "藏品": ("antique",),
    "试炼副本": ("battle.trial", "trial"),
    "福利": ("welfare.free", "welfare.redeemCode", "welfare"),
    "钻石统计": ("island.diamond", "diamond"),
    "竞技场": ("battle.arena", "arena"),
    "积分赛": ("battle.league", "league"),
    "远征副本": ("battle.expedition", "expedition"),
}


def resolve_account_card_capabilities(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str],
) -> dict[str, CapabilityStatus]:
    """解析指定引擎类型下全部 25 类默认日志模块卡片的三态能力（mock / connected / unimplemented）。"""
    if engine_type == "mock":
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    default_raw = str(raw_capabilities.get("default", "unimplemented"))
    fallback: CapabilityStatus = "connected" if default_raw == "connected" else "unimplemented"

    resolved: dict[str, CapabilityStatus] = {}
    for card_name in DEFAULT_25_CARD_MODULES:
        matched: str | None = None
        if card_name in raw_capabilities:
            matched = str(raw_capabilities[card_name])
        else:
            for cap_id in CARD_TO_CAPABILITY_IDS.get(card_name, ()):
                if cap_id in raw_capabilities:
                    matched = str(raw_capabilities[cap_id])
                    break
        if matched is None:
            resolved[card_name] = fallback
        else:
            resolved[card_name] = "connected" if matched == "connected" else "unimplemented"
    return resolved


def _clean_card_name_list(raw_items: Any) -> list[str]:
    if not isinstance(raw_items, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if not name or len(name) > 80 or name in EXCLUDED_LEGACY_CARD_NAMES:
            continue
        if name in seen:
            continue
        seen.add(name)
        result.append(name)
        if len(result) >= 100:
            break
    return result


def sanitize_card_preferences(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """按 module-projections.json 契约清洗卡片偏好，并确保 25 类默认模块卡片 100% 完整保留在 order 中。"""
    source = raw if isinstance(raw, Mapping) else {}
    cleaned_order = _clean_card_name_list(source.get("order", []))
    seen = set(cleaned_order)
    for default_mod in DEFAULT_25_CARD_MODULES:
        if default_mod not in seen:
            seen.add(default_mod)
            cleaned_order.append(default_mod)

    order_set = set(cleaned_order)
    cleaned_hidden = [
        name for name in _clean_card_name_list(source.get("hidden", [])) if name in order_set
    ]
    return {
        "version": 1,
        "order": cleaned_order,
        "hidden": cleaned_hidden,
    }
