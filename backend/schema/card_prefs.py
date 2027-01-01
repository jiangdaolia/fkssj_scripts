"""25 类默认日志卡片模块权威清单、9 个世界子面板定义与卡片偏好清洗规则（ADR-0040 归位配置契约层）。

全部静态元数据统一从单一真值源 `backend/assets/capabilities.json` 派生。
"""

from __future__ import annotations

from typing import Any, Literal, Mapping

from backend.schema.assets import load_capabilities_asset

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]

_CAPABILITIES_ASSET: dict[str, Any] = load_capabilities_asset()

DEFAULT_25_CARD_MODULES: tuple[str, ...] = tuple(_CAPABILITIES_ASSET["defaultLogCardOrder"])

WORLD_9_SECTION_KEYS: tuple[tuple[str, str], ...] = tuple(
    (str(item["key"]), str(item["name"])) for item in _CAPABILITIES_ASSET["worldSections"]
)

EXCLUDED_LEGACY_CARD_NAMES: frozenset[str] = frozenset(
    _CAPABILITIES_ASSET["excludedLegacyCardNames"]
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
