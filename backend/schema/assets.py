"""只读静态 JSON 资产加载与完整性校验。"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

REQUIRED_ASSET_FILES: tuple[str, ...] = (
    "schema.json",
    "editors.json",
    "migrations.json",
    "share-schema.json",
    "sea-salt.json",
    "module-projections.json",
    "merged-offline-seed-catalog.json",
    "world-map-scenario-1.json",
    "evt-state.sanitized.json",
    "evt-history.sanitized.json",
    "capabilities.json",
)


@dataclass(frozen=True)
class StaticAssetBundle:
    assets_dir: Path
    schema: dict[str, Any]
    editors: dict[str, Any]
    migrations: dict[str, Any]
    share_schema: dict[str, Any]
    sea_salt: dict[str, Any]
    module_projections: dict[str, Any]
    seed_catalog: dict[str, Any]
    world_map_scenario_1: dict[str, Any]
    evt_state_sample: dict[str, Any]
    evt_history_sample: dict[str, Any]
    capabilities: dict[str, Any]
    recipes: dict[str, Any]
    health_summary: dict[str, Any]

    def clone_default_desired_config(self) -> dict[str, Any]:
        """返回完整 673 项标准默认期望配置树的独立深拷贝。"""
        return copy.deepcopy(self.schema["defaults"])

    def default_card_preferences(self) -> dict[str, Any]:
        """返回默认日志抽屉卡片顺序与显隐偏好。"""
        template = self.module_projections.get("cardPreferences", {}).get("json", {})
        return copy.deepcopy(template) if isinstance(template, dict) and template else {
            "version": 1,
            "order": [],
            "hidden": [],
        }


def _read_json_file(assets_dir: Path, filename: str) -> dict[str, Any]:
    path = assets_dir / filename
    if not path.is_file():
        raise RuntimeError(f"缺少必需的只读静态资产文件: {filename} ({path})")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive parse wrapper
        raise RuntimeError(f"静态资产 JSON 解析失败: {filename}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"静态资产顶层结构必须为 JSON 对象: {filename}")
    return data


def _validate_str_mapping(
    raw: Any, field_name: str, *, allow_empty: bool = False
) -> dict[str, str]:
    if not isinstance(raw, Mapping) or (not allow_empty and len(raw) == 0):
        raise RuntimeError(f"capabilities.json 缺少有效的 {field_name} 字符串映射")
    result: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip():
            raise RuntimeError(f"capabilities.json 的 {field_name} 包含非法的空键或非字符串值: {k!r}")
        result[k] = v
    return result


def _validate_str_list_mapping(
    raw: Any, field_name: str, *, allow_empty_dict: bool = True
) -> dict[str, list[str]]:
    if not isinstance(raw, Mapping) or (not allow_empty_dict and len(raw) == 0):
        raise RuntimeError(f"capabilities.json 缺少有效的 {field_name} 列表映射")
    result: dict[str, list[str]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, list) or len(v) == 0:
            raise RuntimeError(f"capabilities.json 的 {field_name} 条目必须为非空字符串列表: {k!r}")
        cleaned: list[str] = []
        for item in v:
            if not isinstance(item, str) or not item.strip():
                raise RuntimeError(f"capabilities.json 的 {field_name}[{k!r}] 包含非法元素: {item!r}")
            cleaned.append(item)
        result[k] = cleaned
    return result


def validate_capabilities_asset(
    data: Mapping[str, Any],
    *,
    schema: Mapping[str, Any] | None = None,
    module_projections: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """校验 capabilities.json 静态能力真值资产的完整性与跨资产一致性。"""
    if data.get("schemaVersion") != 1:
        raise RuntimeError("capabilities.json 必须声明 schemaVersion=1")

    sections = _validate_str_mapping(data.get("sections"), "sections")
    demand_sources = _validate_str_mapping(data.get("demandSources"), "demandSources")
    log_cards = _validate_str_mapping(data.get("logCards"), "logCards")
    card_aliases = _validate_str_list_mapping(
        data.get("cardAliases"), "cardAliases", allow_empty_dict=False
    )
    alias_to_canonical = _validate_str_mapping(
        data.get("aliasToCanonical"), "aliasToCanonical", allow_empty=True
    )
    composite_sections = _validate_str_list_mapping(
        data.get("compositeSections"), "compositeSections"
    )
    composite_log_cards = _validate_str_list_mapping(
        data.get("compositeLogCards"), "compositeLogCards"
    )

    if schema is not None:
        expected_sections = {
            f"{tab['key']}:{grp['label']}"
            for tab in schema.get("tabs", [])
            for grp in tab.get("groups", [])
        }
        missing_sections = sorted(expected_sections - set(sections.keys()))
        if missing_sections:
            raise RuntimeError(
                f"capabilities.json 缺少 schema.json 中的配置分组映射: {missing_sections[:5]}"
            )

    if module_projections is not None:
        expected_cards = {
            str(m["name"])
            for m in module_projections.get("modules", [])
            if isinstance(m, Mapping) and m.get("name")
        }
        missing_cards = sorted(expected_cards - set(log_cards.keys()))
        if missing_cards:
            raise RuntimeError(
                f"capabilities.json 缺少 module-projections.json 中的日志卡片映射: {missing_cards[:5]}"
            )

    missing_composite_sections = sorted(set(composite_sections.keys()) - set(sections.keys()))
    if missing_composite_sections:
        raise RuntimeError(
            f"capabilities.json 的 compositeSections 引用了未知配置分组: {missing_composite_sections}"
        )

    missing_composite_cards = sorted(set(composite_log_cards.keys()) - set(log_cards.keys()))
    if missing_composite_cards:
        raise RuntimeError(
            f"capabilities.json 的 compositeLogCards 引用了未知日志卡片: {missing_composite_cards}"
        )

    return {
        "schemaVersion": 1,
        "sections": sections,
        "demandSources": demand_sources,
        "logCards": log_cards,
        "cardAliases": card_aliases,
        "aliasToCanonical": alias_to_canonical,
        "compositeSections": composite_sections,
        "compositeLogCards": composite_log_cards,
    }


def load_capabilities_asset(assets_dir: Path | None = None) -> dict[str, Any]:
    """独立加载并校验 capabilities.json（供能力解析模块作为默认单一真值源使用）。"""
    target_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    return validate_capabilities_asset(_read_json_file(target_dir, "capabilities.json"))


def load_schema_asset(assets_dir: Path | None = None) -> dict[str, Any]:
    """独立加载只读 schema.json（供能力解析模块在未显式传入 StaticAssetBundle 时使用）。"""
    target_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    return _read_json_file(target_dir, "schema.json")


def load_static_asset_bundle(assets_dir: Path | None = None) -> StaticAssetBundle:
    target_dir = Path(assets_dir) if assets_dir is not None else DEFAULT_ASSETS_DIR
    loaded = {name: _read_json_file(target_dir, name) for name in REQUIRED_ASSET_FILES}

    schema = loaded["schema.json"]
    tabs = schema.get("tabs", [])
    defaults = schema.get("defaults", {})
    group_count = sum(len(t.get("groups", [])) for t in tabs)
    all_fields = [f for t in tabs for g in t.get("groups", []) for f in g.get("fields", [])]
    visible_count = sum(1 for f in all_fields if not f.get("hidden"))
    hidden_count = sum(1 for f in all_fields if f.get("hidden"))
    if len(all_fields) != schema.get("fieldCount") or len(all_fields) <= 0:
        raise RuntimeError("schema.json 字段总数校验不通过")
    if not isinstance(defaults, dict) or len(defaults) == 0:
        raise RuntimeError("schema.json 缺少有效的 defaults 默认配置树")

    editors = loaded["editors.json"]
    editor_list = editors.get("editors", [])
    if not isinstance(editor_list, list) or len(editor_list) == 0:
        raise RuntimeError("editors.json 缺少子编辑器契约列表")

    migrations = loaded["migrations.json"]
    mappings = migrations.get("mappings", [])
    shape_norm = migrations.get("shapeNormalization", [])
    if not isinstance(mappings, list) or len(mappings) == 0:
        raise RuntimeError("migrations.json 缺少旧键迁移映射表")

    share_schema = loaded["share-schema.json"]
    sections = share_schema.get("sections", {})
    limits = share_schema.get("limits", {})
    if not isinstance(sections, (dict, list)) or len(sections) == 0:
        raise RuntimeError("share-schema.json 缺少页签分享归属定义")

    sea_salt = loaded["sea-salt.json"]
    palette = sea_salt.get("palette", {})
    rules = sea_salt.get("rules", [])
    if not sea_salt.get("skinAttribute") or not isinstance(palette, dict) or len(palette) == 0:
        raise RuntimeError("sea-salt.json 缺少主题令牌定义")

    module_projections = loaded["module-projections.json"]
    proj_modules = module_projections.get("modules", [])
    world_sections = module_projections.get("worldSections", [])
    world_layers = module_projections.get("worldMapLayers", [])
    if not isinstance(proj_modules, list) or len(proj_modules) == 0:
        raise RuntimeError("module-projections.json 缺少日志模块投影定义")

    seed_catalog = loaded["merged-offline-seed-catalog.json"]
    options = seed_catalog.get("options", {})
    sub_catalogs = seed_catalog.get("dynamicSubCatalogs", {})
    empty_option_groups = [k for k, v in options.items() if not v]
    if not isinstance(options, dict) or len(options) == 0 or empty_option_groups:
        raise RuntimeError(f"merged-offline-seed-catalog.json 存在空置候选组: {empty_option_groups}")
    city_war_maps = sub_catalogs.get("cityWar", {}).get("maps", [])
    s2_cities = next((m.get("cities", []) for m in city_war_maps if m.get("id") == 2), [])

    world_map_s1 = loaded["world-map-scenario-1.json"]
    s1_data = world_map_s1.get("data", {})
    s1_cities = s1_data.get("cities", [])
    s1_runs = s1_data.get("territoryRuns", [])
    if not s1_cities or not s1_runs:
        raise RuntimeError("world-map-scenario-1.json 缺少城池或领地游程数据")

    evt_state_sample = loaded["evt-state.sanitized.json"]
    evt_history_sample = loaded["evt-history.sanitized.json"]
    state_data = evt_state_sample.get("data", {})
    history_data = evt_history_sample.get("data", {})
    if state_data.get("protocol") != 2 or history_data.get("protocol") != 2:
        raise RuntimeError("运行态脱敏样本协议版本必须为 protocol=2")

    capabilities = validate_capabilities_asset(
        loaded["capabilities.json"],
        schema=schema,
        module_projections=module_projections,
    )

    from backend.engine.scheduling_projector import load_and_validate_recipe_catalog

    recipes_path = target_dir / "recipes.yaml"
    try:
        recipe_catalog = load_and_validate_recipe_catalog(recipes_path)
    except Exception as exc:
        raise RuntimeError(f"声明式配方资产 recipes.yaml 校验不通过: {exc}") from exc

    recipe_summary = {
        "schemaVersion": 1,
        "itemCount": len(recipe_catalog),
        "craftedCount": sum(1 for n in recipe_catalog.values() if n.category == "crafted"),
        "cropCount": sum(1 for n in recipe_catalog.values() if n.category == "crop"),
        "gatherableCount": sum(1 for n in recipe_catalog.values() if n.category == "gatherable"),
        "restrictedRawCount": sum(
            1 for n in recipe_catalog.values() if n.category == "restricted_raw"
        ),
    }

    max_bytes = (
        limits.get("maxJsonBytes")
        or limits.get("maxBytes")
        or limits.get("maxUtf8Bytes")
        or 0
    )

    health_summary = {
        "schema": {
            "version": schema.get("version"),
            "tabCount": len(tabs),
            "groupCount": group_count,
            "fieldCount": len(all_fields),
            "visibleFieldCount": visible_count,
            "hiddenFieldCount": hidden_count,
            "defaultNamespaceCount": len(defaults),
        },
        "editors": {
            "editorCount": len(editor_list),
        },
        "migrations": {
            "mappingCount": len(mappings),
            "shapeNormalizationCount": len(shape_norm),
        },
        "shareSchema": {
            "schemaVersion": share_schema.get("schemaVersion"),
            "sectionCount": len(sections),
            "maxBytes": max_bytes,
        },
        "seaSalt": {
            "skinAttribute": sea_salt.get("skinAttribute"),
            "paletteCount": len(palette),
            "ruleCount": len(rules),
        },
        "moduleProjections": {
            "moduleCount": len(proj_modules),
            "worldSectionCount": len(world_sections),
            "worldMapLayerCount": len(world_layers),
        },
        "seedCatalog": {
            "optionGroupCount": len(options),
            "emptyOptionGroupCount": len(empty_option_groups),
            "dynamicSubCatalogCount": len(sub_catalogs),
            "scenario2CityCount": len(s2_cities),
        },
        "worldMapScenario1": {
            "scenarioId": s1_data.get("id"),
            "cityCount": len(s1_cities),
            "territoryRunCount": len(s1_runs),
        },
        "runtimeSamples": {
            "evtStateProtocol": state_data.get("protocol"),
            "evtHistoryProtocol": history_data.get("protocol"),
            "evtHistoryEventCount": len(history_data.get("events", [])),
        },
        "recipes": recipe_summary,
        "capabilities": {
            "schemaVersion": capabilities["schemaVersion"],
            "sectionCount": len(capabilities["sections"]),
            "demandSourceCount": len(capabilities["demandSources"]),
            "logCardCount": len(capabilities["logCards"]),
            "compositeSectionCount": len(capabilities["compositeSections"]),
            "compositeLogCardCount": len(capabilities["compositeLogCards"]),
            "aliasCount": len(capabilities["aliasToCanonical"]),
        },
    }

    return StaticAssetBundle(
        assets_dir=target_dir,
        schema=schema,
        editors=editors,
        migrations=migrations,
        share_schema=share_schema,
        sea_salt=sea_salt,
        module_projections=module_projections,
        seed_catalog=seed_catalog,
        world_map_scenario_1=world_map_s1,
        evt_state_sample=evt_state_sample,
        evt_history_sample=evt_history_sample,
        capabilities=capabilities,
        recipes=recipe_catalog,
        health_summary=health_summary,
    )
