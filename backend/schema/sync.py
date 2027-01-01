"""期望配置四项跨字段联动同步器、声明式锁定字段兜底与分享预览伴随路径单一真相源。"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping
from typing import Any

from backend.schema.assets import StaticAssetBundle
from backend.schema.path_utils import dedup_preserve_order, get_path, has_path, set_path
from backend.schema.task_priorities import (
    reconcile_task_priorities_and_demand_priority,
    write_synced_demand_priority,
)

# 四项跨字段同步规则对应的伴随联动路径声明（供配置分享码预览统一复用，消除双写）
CROSS_FIELD_COMPANION_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("basic.taskPriorities",),
        ("island.factory.demandPriority", "island.farm.demandPriority"),
    ),
    (
        ("island.factory.demandPriority",),
        (
            "basic.taskPriorities",
            "island.farm.demandPriority",
            "island.factory.demandSpeedUpSources",
            "island.farm.demandSpeedUpSources",
        ),
    ),
    (
        ("island.farm.demandPriority",),
        (
            "basic.taskPriorities",
            "island.factory.demandPriority",
            "island.factory.demandSpeedUpSources",
            "island.farm.demandSpeedUpSources",
        ),
    ),
    (
        ("island.farm.harvest",),
        ("island.farm.plantingEnabled",),
    ),
    (
        ("island.farm.plantingEnabled",),
        ("island.farm.harvest",),
    ),
)


def sync_demand_priority(
    raw_source: Mapping[str, Any],
    target: dict[str, Any],
    catalog: Mapping[str, Any],
    *,
    previous_config: Mapping[str, Any] | None = None,
) -> None:
    """规则 1：工厂与农田 12 类需求优先级双向同步，并按集合子集伴随裁剪双侧加速/催熟源。"""
    fac_path = ("island", "factory", "demandPriority")
    farm_path = ("island", "farm", "demandPriority")
    has_fac = has_path(raw_source, fac_path) and isinstance(
        get_path(raw_source, fac_path), list
    )
    has_farm = has_path(raw_source, farm_path) and isinstance(
        get_path(raw_source, farm_path), list
    )

    if has_fac and not has_farm:
        chosen = list(get_path(raw_source, fac_path))
    elif has_farm and not has_fac:
        chosen = list(get_path(raw_source, farm_path))
    elif has_fac and has_farm:
        fac_list = list(get_path(raw_source, fac_path))
        farm_list = list(get_path(raw_source, farm_path))
        if fac_list != farm_list and previous_config is not None:
            prev_list = get_path(previous_config, fac_path)
            if farm_list != prev_list and fac_list == prev_list:
                chosen = farm_list
            else:
                chosen = fac_list
        else:
            chosen = fac_list
    else:
        chosen = list(target.get("island", {}).get("factory", {}).get("demandPriority", []))

    known_sources = {
        str(opt.get("value"))
        for opt in catalog.get("options", {}).get("demandSources", [])
        if isinstance(opt, Mapping) and "value" in opt
    }
    normalized_priority = dedup_preserve_order(
        [str(s) for s in chosen if str(s) in known_sources]
    )
    write_synced_demand_priority(target, normalized_priority)


def sync_farm_harvest_and_planting(
    raw_source: Mapping[str, Any],
    target: dict[str, Any],
    *,
    previous_config: Mapping[str, Any] | None = None,
) -> None:
    """规则 2：农田「自动收割」与「开启种植」双向联动同步。

    - 仅单边传入时，同步另一项与传入值保持一致；
    - 双边同时传入且值不一致时：若有 `previous_config` 且仅单边相对旧值变化，则以变化侧为准；
      否则取两者逻辑与（兼容历史默认 `harvest=True, plantingEnabled=False` 不意外开启种植）。
    """
    island_target = target.get("island")
    if not isinstance(island_target, dict) or not isinstance(island_target.get("farm"), dict):
        return
    farm_target = island_target["farm"]
    harvest_path = ("island", "farm", "harvest")
    planting_path = ("island", "farm", "plantingEnabled")
    has_harvest = has_path(raw_source, harvest_path)
    has_planting = has_path(raw_source, planting_path)

    if has_harvest and not has_planting:
        linked = bool(get_path(raw_source, harvest_path))
    elif has_planting and not has_harvest:
        linked = bool(get_path(raw_source, planting_path))
    elif has_harvest and has_planting:
        h_val = bool(get_path(raw_source, harvest_path))
        p_val = bool(get_path(raw_source, planting_path))
        if h_val != p_val and previous_config is not None:
            prev_h = get_path(previous_config, harvest_path)
            prev_p = get_path(previous_config, planting_path)
            h_changed = prev_h is not None and h_val != bool(prev_h)
            p_changed = prev_p is not None and p_val != bool(prev_p)
            if h_changed and not p_changed:
                linked = h_val
            elif p_changed and not h_changed:
                linked = p_val
            else:
                linked = h_val and p_val
        else:
            linked = h_val and p_val
    else:
        linked = bool(farm_target.get("harvest", True)) and bool(
            farm_target.get("plantingEnabled", True)
        )

    farm_target["harvest"] = linked
    farm_target["plantingEnabled"] = linked


def sync_hero_appoint_priority(
    target: dict[str, Any],
    defaults: Mapping[str, Any],
) -> None:
    """规则 3：英雄委任优先级仅保留已知项、保序去重并补齐剩余默认项。"""
    default_ap = list(defaults.get("hero", {}).get("appointPriority", []))
    hero_obj = target.get("hero")
    if not isinstance(hero_obj, dict) or not default_ap:
        return
    cur_ap = hero_obj.get("appointPriority")
    if isinstance(cur_ap, list):
        valid_ap = dedup_preserve_order([x for x in cur_ap if x in default_ap])
        for item in default_ap:
            if item not in valid_ap:
                valid_ap.append(item)
        hero_obj["appointPriority"] = valid_ap


def normalize_city_war_fleet_orders(target: dict[str, Any]) -> None:
    """规则 4：城战舰队指令结构存在时，将 null 城市列表与跟随玩家名归一为空容器/空串。"""
    cw_fleets = target.get("world", {}).get("cityWar", {}).get("fleets", [])
    if not isinstance(cw_fleets, list):
        return
    for fleet in cw_fleets:
        if isinstance(fleet, dict) and isinstance(fleet.get("orders"), list):
            for order in fleet["orders"]:
                if isinstance(order, dict):
                    if order.get("cityIds") is None:
                        order["cityIds"] = []
                    if order.get("excludeCityIds") is None:
                        order["excludeCityIds"] = []
                    if order.get("followPlayer") is None:
                        order["followPlayer"] = ""


def enforce_locked_schema_fields(
    config: dict[str, Any],
    assets: StaticAssetBundle,
    *,
    tabs: Collection[str] | None = None,
    only_if_present: bool = False,
) -> None:
    """将 schema.json 中声明为 locked=True 的字段强制矫正为 lockedValue（如原子工厂双开关）。"""
    allowed_tabs = set(tabs) if tabs is not None else None
    for tab in assets.schema.get("tabs", []):
        tab_key = str(tab.get("key", ""))
        if allowed_tabs is not None and tab_key not in allowed_tabs:
            continue
        for grp in tab.get("groups", []):
            for field in grp.get("fields", []):
                if field.get("locked") is not True or "lockedValue" not in field:
                    continue
                path = str(field.get("path", ""))
                if not path or path.startswith("@"):
                    continue
                parts = path.split(".")
                if only_if_present and not has_path(config, parts):
                    continue
                locked_val = field["lockedValue"]
                if isinstance(locked_val, (bool, int, float, str)) or locked_val is None:
                    set_path(config, parts, locked_val)
                else:
                    set_path(config, parts, copy.deepcopy(locked_val))


def apply_cross_field_sync(
    target: dict[str, Any],
    raw_source: Mapping[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
    *,
    tabs: Collection[str] | None = None,
    previous_config: Mapping[str, Any] | None = None,
) -> None:
    """统一执行全部跨字段同步、上中层优先级对齐与声明式锁定字段兜底（配置归一化与分享码共源）。"""
    allowed_tabs = set(tabs) if tabs is not None else None

    if allowed_tabs is None or "hero" in allowed_tabs:
        sync_hero_appoint_priority(target, assets.schema.get("defaults", {}))

    if allowed_tabs is None or "cityWar" in allowed_tabs:
        normalize_city_war_fleet_orders(target)

    if allowed_tabs is None or "island" in allowed_tabs:
        sync_demand_priority(
            raw_source, target, catalog, previous_config=previous_config
        )
        reconcile_task_priorities_and_demand_priority(
            target, raw_source, assets.editors, previous_config=previous_config
        )
        sync_farm_harvest_and_planting(
            raw_source, target, previous_config=previous_config
        )

    enforce_locked_schema_fields(target, assets, tabs=allowed_tabs)


def compute_expanded_companion_paths(
    payload: Mapping[str, Any],
    share_schema: Mapping[str, Any],
) -> list[str]:
    """合并 share-schema.json 伴随路径规则与跨字段同步伴随路径清单，返回保序去重列表。"""
    expanded: list[str] = []
    for rule in share_schema.get("preview", {}).get("expandedPatchPaths", []):
        if not isinstance(rule, Mapping):
            continue
        triggers = rule.get("whenAnyPresent", [])
        target_path = rule.get("path")
        if not isinstance(target_path, str):
            continue
        if any(has_path(payload, str(tp)) for tp in triggers):
            expanded.append(target_path)

    for triggers, companions in CROSS_FIELD_COMPANION_RULES:
        if any(has_path(payload, tp) for tp in triggers):
            expanded.extend(companions)

    return list(dict.fromkeys(expanded))


__all__ = [
    "CROSS_FIELD_COMPANION_RULES",
    "apply_cross_field_sync",
    "compute_expanded_companion_paths",
    "enforce_locked_schema_fields",
    "normalize_city_war_fleet_orders",
    "sync_demand_priority",
    "sync_farm_harvest_and_planting",
    "sync_hero_appoint_priority",
]
