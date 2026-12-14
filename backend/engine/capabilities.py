"""细粒度子模块三态能力声明（CapabilityModuleId）与九大页签/67分组/12需求源/25日志卡片权威映射。

全部静态能力映射均从单一真值源 `backend/assets/capabilities.json` 加载，前后端同源消费。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Mapping

from backend.engine.card_prefs import (
    DEFAULT_25_CARD_MODULES,
    EXCLUDED_LEGACY_CARD_NAMES,
    WORLD_9_SECTION_KEYS,
    sanitize_card_preferences,
)
from backend.schema.assets import (
    StaticAssetBundle,
    load_capabilities_asset,
    validate_capabilities_asset,
)

if TYPE_CHECKING:
    from backend.engine.protocol import ExecutionEngine

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]


@dataclass(frozen=True)
class _CapabilityMappings:
    sections: dict[str, str]
    demand_sources: dict[str, str]
    log_cards: dict[str, str]
    card_aliases: dict[str, tuple[str, ...]]
    alias_to_canonical: dict[str, str]
    composite_sections: dict[str, tuple[str, ...]]
    composite_log_cards: dict[str, tuple[str, ...]]
    all_module_ids: tuple[str, ...]


def _build_capability_mappings(raw_asset: Mapping[str, Any]) -> _CapabilityMappings:
    validated = validate_capabilities_asset(raw_asset)
    sections = dict(validated["sections"])
    demand_sources = dict(validated["demandSources"])
    log_cards = dict(validated["logCards"])
    card_aliases = {k: tuple(v) for k, v in validated["cardAliases"].items()}
    alias_to_canonical = dict(validated["aliasToCanonical"])
    composite_sections = {k: tuple(v) for k, v in validated["compositeSections"].items()}
    composite_log_cards = {k: tuple(v) for k, v in validated["compositeLogCards"].items()}

    all_ids: set[str] = (
        set(sections.values())
        | set(demand_sources.values())
        | set(log_cards.values())
    )
    for mod_tuple in composite_sections.values():
        all_ids.update(mod_tuple)
    for mod_tuple in composite_log_cards.values():
        all_ids.update(mod_tuple)

    return _CapabilityMappings(
        sections=sections,
        demand_sources=demand_sources,
        log_cards=log_cards,
        card_aliases=card_aliases,
        alias_to_canonical=alias_to_canonical,
        composite_sections=composite_sections,
        composite_log_cards=composite_log_cards,
        all_module_ids=tuple(sorted(all_ids)),
    )


_DEFAULT_CAPABILITIES_ASSET: dict[str, Any] = load_capabilities_asset()
_DEFAULT_MAPPINGS: _CapabilityMappings = _build_capability_mappings(_DEFAULT_CAPABILITIES_ASSET)

# 以下模块级常量全部由唯一共享静态资产 backend/assets/capabilities.json 派生
SECTION_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.sections)
DEMAND_SOURCE_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.demand_sources)
LOG_CARD_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.log_cards)
CARD_CAPABILITY_ALIASES: dict[str, tuple[str, ...]] = dict(_DEFAULT_MAPPINGS.card_aliases)
CAPABILITY_ALIAS_TO_CANONICAL: dict[str, str] = dict(_DEFAULT_MAPPINGS.alias_to_canonical)
ALL_CAPABILITY_MODULE_IDS: tuple[str, ...] = _DEFAULT_MAPPINGS.all_module_ids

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

# 复合配置分组 / 复合日志抽屉卡片 -> 包含的细粒度子模块集合（混合 connected 与 unimplemented 时聚合为 partial）
COMPOSITE_SECTION_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = dict(
    _DEFAULT_MAPPINGS.composite_sections
)
COMPOSITE_LOG_CARD_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = dict(
    _DEFAULT_MAPPINGS.composite_log_cards
)


def _resolve_mappings(capabilities_asset: Mapping[str, Any] | None) -> _CapabilityMappings:
    if capabilities_asset is None:
        return _DEFAULT_MAPPINGS
    return _build_capability_mappings(capabilities_asset)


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
    *,
    mappings: _CapabilityMappings = _DEFAULT_MAPPINGS,
) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in mappings.all_module_ids}

    raw_caps = dict(raw_capabilities or {})
    # 严格尊重绑定引擎返回的显式声明：缺失声明或 {"default": "unimplemented"} 一律降级为 unimplemented，
    # 绝不用硬编码 MVP 列表反向升格为 connected
    fallback: CapabilityStatus = (
        "connected" if str(raw_caps.get("default", "")) == "connected" else "unimplemented"
    )
    base_modules: dict[str, CapabilityStatus] = {
        mod: fallback for mod in mappings.all_module_ids
    }
    for key, raw_val in raw_caps.items():
        if key == "default":
            continue
        status_val = _normalize_declared_status(raw_val)
        if status_val == "mock":
            status_val = "unimplemented"
        canonical = mappings.alias_to_canonical.get(key, key)
        base_modules[canonical] = status_val
        if key != canonical:
            base_modules[key] = status_val
    return base_modules


def resolve_account_card_capabilities(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str] | None,
    *,
    capabilities_asset: Mapping[str, Any] | None = None,
) -> dict[str, CapabilityStatus]:
    """解析指定引擎类型下全部 25 类默认日志模块卡片的能力状态（mock / connected / partial / unimplemented）。"""
    if engine_type == "mock":
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    mappings = _resolve_mappings(capabilities_asset)
    raw_caps = dict(raw_capabilities or {})
    base_modules = _resolve_base_module_map(engine_type, raw_caps, mappings=mappings)
    resolved: dict[str, CapabilityStatus] = {}

    for card_name in DEFAULT_25_CARD_MODULES:
        if card_name in raw_caps:
            direct_st = _normalize_declared_status(raw_caps[card_name])
            resolved[card_name] = (
                direct_st if direct_st in ("connected", "partial") else "unimplemented"
            )
            continue

        composite_mods = mappings.composite_log_cards.get(card_name)
        if composite_mods is not None:
            # 若显式通过整组别名（如 "guild": "connected"）声明整卡已实现，则直接采用
            explicit_group_connected = any(
                alias_id not in composite_mods
                and str(raw_caps.get(alias_id, "")) == "connected"
                for alias_id in mappings.card_aliases.get(card_name, ())
            )
            if explicit_group_connected:
                resolved[card_name] = "connected"
            else:
                sub_statuses = tuple(
                    base_modules.get(sub_mod, "unimplemented") for sub_mod in composite_mods
                )
                resolved[card_name] = _aggregate_composite_status(sub_statuses)
            continue

        primary_id = mappings.log_cards[card_name]
        status = base_modules.get(primary_id, "unimplemented")
        if status not in ("connected", "partial"):
            for alias_id in mappings.card_aliases.get(card_name, ()):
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

    capabilities_asset = getattr(assets, "capabilities", None)
    mappings = _resolve_mappings(capabilities_asset)
    base_modules = _resolve_base_module_map(engine_type, raw_caps, mappings=mappings)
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
            composite_sec_mods = mappings.composite_sections.get(sec_key)
            if engine_type != "mock" and composite_sec_mods is not None:
                sec_status = _aggregate_composite_status(
                    tuple(base_modules.get(m, fallback_status) for m in composite_sec_mods)
                )
            else:
                mod_id = mappings.sections.get(sec_key, f"{tab_key}.unknown")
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
    for src_key, mod_id in mappings.demand_sources.items():
        demand_sources[src_key] = base_modules.get(mod_id, fallback_status)

    log_cards = resolve_account_card_capabilities(
        engine_type,
        raw_caps,
        capabilities_asset=capabilities_asset,
    )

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
    "CAPABILITY_ALIAS_TO_CANONICAL",
    "CARD_CAPABILITY_ALIASES",
    "COMPOSITE_LOG_CARD_CAPABILITY_MODULES",
    "COMPOSITE_SECTION_CAPABILITY_MODULES",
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
