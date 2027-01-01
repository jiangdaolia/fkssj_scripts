"""25 类默认日志卡片模块权威清单、9 个世界子面板定义与卡片偏好清洗规则（ADR-0040 归位配置契约层）。"""

from __future__ import annotations

from typing import Any, Mapping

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


__all__ = [
    "DEFAULT_25_CARD_MODULES",
    "EXCLUDED_LEGACY_CARD_NAMES",
    "WORLD_9_SECTION_KEYS",
    "sanitize_card_preferences",
]
