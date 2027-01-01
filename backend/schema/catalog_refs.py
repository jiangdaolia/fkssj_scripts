"""未收录候选词典开放实体引用的零深拷贝只读遍历扫描器。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.schema.assets import StaticAssetBundle
from backend.schema.hosting_time import is_finite_number
from backend.schema.path_utils import get_path, has_path

OPEN_ENTITY_OPTION_GROUPS: frozenset[str] = frozenset(
    {
        "heroes",
        "petSpecies",
        "supplyAttributes",
        "supplyBags",
        "materials",
        "orderMaterials",
        "residentMaterials",
        "fortificationMaterials",
        "merchantMaterials",
        "merchantRewardItems",
        "merchantRewards",
        "rewards",
        "guildItems",
        "seedStockItems",
        "buildingTypes",
        "antiqueSuits",
        "cargoRewards",
        "cities",
        "maps",
        "moonSweepStages",
        "museumFactors",
        "equipTypes",
        "techs",
        "pirates",
        "homelandProducts",
        "discountShopProducts",
        "uniqueLotteryRewards",
        "riverWavesItems",
        "avoidGuilds",
        "targetGuilds",
    }
)


class _UnknownRefCollector:
    """按 `(path, catalogKey, str(value))` 保序去重收集未收录词典引用。"""

    def __init__(self) -> None:
        self.refs: list[dict[str, Any]] = []
        self._seen: set[tuple[str, str, str]] = set()

    def record(self, path: str, catalog_key: str, val: Any) -> None:
        key = (path, catalog_key, str(val))
        if key not in self._seen:
            self._seen.add(key)
            self.refs.append({"path": path, "catalogKey": catalog_key, "value": val})


def _collect_known_hero_ids(catalog: Mapping[str, Any]) -> set[str]:
    options_map = catalog.get("options", {})
    heroes_opts = options_map.get("heroes", []) if isinstance(options_map, Mapping) else []
    dyn_heroes = (
        catalog.get("dynamicSubCatalogs", {})
        .get("formationAndEntities", {})
        .get("heroes", [])
        if isinstance(catalog.get("dynamicSubCatalogs"), Mapping)
        else []
    )
    return (
        {str(o.get("value")) for o in heroes_opts if isinstance(o, Mapping) and "value" in o}
        | {str(o.get("id")) for o in heroes_opts if isinstance(o, Mapping) and "id" in o}
        | {str(h.get("heroId")) for h in dyn_heroes if isinstance(h, Mapping) and "heroId" in h}
    )


def _scan_schema_open_fields(
    config: Mapping[str, Any],
    assets: StaticAssetBundle,
    options_map: Mapping[str, Any],
    collector: _UnknownRefCollector,
) -> None:
    defaults_tree = assets.schema.get("defaults", {})
    allowed_cache: dict[str, tuple[set[Any], set[str]]] = {}

    def get_allowed(opt_key: str) -> tuple[set[Any], set[str]]:
        cached = allowed_cache.get(opt_key)
        if cached is not None:
            return cached
        opt_items = options_map.get(opt_key, [])
        vals = {opt.get("value") for opt in opt_items if isinstance(opt, Mapping)}
        str_vals = {str(v) for v in vals}
        allowed_cache[opt_key] = (vals, str_vals)
        return vals, str_vals

    for tab in assets.schema.get("tabs", []):
        for grp in tab.get("groups", []):
            for field in grp.get("fields", []):
                kind = field.get("kind")
                opt_key = field.get("options")
                if (
                    kind not in ("select", "checkbox", "ordered")
                    or not isinstance(opt_key, str)
                    or opt_key not in OPEN_ENTITY_OPTION_GROUPS
                ):
                    continue
                path = str(field["path"])
                if path.startswith("@"):
                    continue
                parts = path.split(".")
                if not has_path(config, parts):
                    continue
                val = get_path(config, parts)
                default_val = get_path(defaults_tree, parts)
                allowed_values, allowed_str_values = get_allowed(opt_key)
                is_list_field = (
                    kind in ("checkbox", "ordered")
                    or field.get("mode") in ("multiple", "tags")
                    or isinstance(default_val, list)
                )
                if is_list_field:
                    if not isinstance(val, list):
                        continue
                    for item in val:
                        if not isinstance(item, (str, int)) or isinstance(item, bool):
                            continue
                        if item not in allowed_values and str(item) not in allowed_str_values:
                            collector.record(path, opt_key, item)
                else:
                    if val == default_val or (val is None and field.get("nullable")):
                        continue
                    if not isinstance(val, (str, int)) or isinstance(val, bool):
                        continue
                    if val not in allowed_values and str(val) not in allowed_str_values:
                        collector.record(path, opt_key, val)


def _scan_island_and_pirate_refs(
    config: Mapping[str, Any],
    assets: StaticAssetBundle,
    options_map: Mapping[str, Any],
    collector: _UnknownRefCollector,
) -> None:
    defaults_tree = assets.schema.get("defaults", {})

    seed_stock = get_path(config, ("island", "factory", "seedStock"))
    if isinstance(seed_stock, Mapping):
        known_seeds = {
            str(o.get("value"))
            for o in options_map.get("seedStockItems", [])
            if isinstance(o, Mapping) and "value" in o
        }
        for seed_key in seed_stock:
            sk = str(seed_key)
            if sk not in known_seeds:
                collector.record(f"island.factory.seedStock.{sk}", "seedStockItems", sk)

    crop_settings = get_path(config, ("island", "farm", "cropSettings"))
    if isinstance(crop_settings, list):
        default_crops = {
            str(c.get("itemId"))
            for c in get_path(defaults_tree, ("island", "farm", "cropSettings"), []) or []
            if isinstance(c, Mapping) and "itemId" in c
        }
        known_crop_names = (
            default_crops
            | {
                str(o.get("value"))
                for o in options_map.get("guildItems", [])
                if isinstance(o, Mapping) and "value" in o
            }
            | {
                str(o.get("value"))
                for o in options_map.get("materials", [])
                if isinstance(o, Mapping) and "value" in o
            }
        )
        for c_idx, c_row in enumerate(crop_settings):
            if not isinstance(c_row, Mapping):
                continue
            c_id = str(c_row.get("itemId", "")).strip()
            if c_id and c_id not in known_crop_names:
                collector.record(f"island.farm.cropSettings.{c_idx}.itemId", "materials", c_id)

    sweep_types = get_path(config, ("world", "pirate", "sweepTypes"))
    if isinstance(sweep_types, list):
        known_pirates = {
            str(o.get("value"))
            for o in options_map.get("pirates", [])
            if isinstance(o, Mapping) and "value" in o
        }
        for s_idx, sw in enumerate(sweep_types):
            if not isinstance(sw, Mapping):
                continue
            sw_type = str(sw.get("type", "")).strip()
            if sw_type and sw_type not in known_pirates:
                collector.record(f"world.pirate.sweepTypes.{s_idx}.type", "pirates", sw_type)


def _scan_hero_supply_puzzle_refs(
    config: Mapping[str, Any],
    options_map: Mapping[str, Any],
    known_hero_ids: set[str],
    collector: _UnknownRefCollector,
) -> None:
    heroes_list = get_path(config, ("hero", "supply", "puzzle", "heroes"))
    if not isinstance(heroes_list, list):
        return
    known_attr_ids = {
        int(o.get("value"))
        for o in options_map.get("supplyAttributes", [])
        if isinstance(o, Mapping) and is_finite_number(o.get("value"))
    }
    for idx, h in enumerate(heroes_list):
        if not isinstance(h, Mapping):
            continue
        hid = str(h.get("heroId", "")).strip()
        if hid and hid not in known_hero_ids:
            collector.record(f"hero.supply.puzzle.heroes.{idx}.heroId", "heroes", hid)
        attrs = h.get("attributes")
        if isinstance(attrs, list):
            for aid_val in attrs:
                if (
                    isinstance(aid_val, int)
                    and not isinstance(aid_val, bool)
                    and aid_val not in known_attr_ids
                ):
                    collector.record(
                        f"hero.supply.puzzle.heroes.{idx}.attributes",
                        "supplyAttributes",
                        aid_val,
                    )


def _scan_battle_formation_refs(
    config: Mapping[str, Any],
    options_map: Mapping[str, Any],
    known_hero_ids: set[str],
    collector: _UnknownRefCollector,
) -> None:
    plans = get_path(config, ("battle", "formationPlans"))
    if not isinstance(plans, list):
        return
    known_pet_species = {
        str(o.get("value"))
        for o in options_map.get("petSpecies", [])
        if isinstance(o, Mapping) and "value" in o
    }
    for p_idx, plan in enumerate(plans):
        if not isinstance(plan, Mapping):
            continue
        fm = plan.get("formation")
        if not isinstance(fm, Mapping):
            continue
        raw_pet_uid = fm.get("petUid")
        if isinstance(raw_pet_uid, str):
            pet_uid = raw_pet_uid.strip()
            if pet_uid.startswith("species:"):
                species_name = pet_uid[len("species:") :].strip()
                if species_name and species_name not in known_pet_species:
                    collector.record(
                        f"battle.formationPlans.{p_idx}.formation.petUid",
                        "petSpecies",
                        species_name,
                    )
        hps = fm.get("heroPositions")
        if isinstance(hps, list):
            for h_idx, hp in enumerate(hps):
                if not isinstance(hp, Mapping):
                    continue
                hid = str(hp.get("heroId", "")).strip()
                if hid and hid not in known_hero_ids:
                    collector.record(
                        f"battle.formationPlans.{p_idx}.formation.heroPositions.{h_idx}.heroId",
                        "heroes",
                        hid,
                    )


def _scan_world_city_war_refs(
    config: Mapping[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
    collector: _UnknownRefCollector,
) -> None:
    cw = get_path(config, ("world", "cityWar"))
    if not isinstance(cw, Mapping):
        return
    raw_scenario = cw.get("mapScenarioId")
    if raw_scenario not in (1, 2):
        raw_scenario = get_path(assets.schema.get("defaults", {}), ("world", "cityWar", "mapScenarioId"), 1)
    if raw_scenario not in (1, 2):
        return
    scenario_id = int(raw_scenario)
    cw_maps = get_path(catalog, ("dynamicSubCatalogs", "cityWar", "maps"), [])
    known_cities_for_map = {
        int(c["id"])
        for m in (cw_maps if isinstance(cw_maps, list) else [])
        if isinstance(m, Mapping) and m.get("id") == scenario_id
        for c in (m.get("cities", []) if isinstance(m.get("cities"), list) else [])
        if isinstance(c, Mapping) and "id" in c
    }
    if not known_cities_for_map:
        return
    fleets = cw.get("fleets")
    if not isinstance(fleets, list):
        return
    for f_idx, fleet in enumerate(fleets):
        if not isinstance(fleet, Mapping):
            continue
        if "orders" not in fleet:
            goto_cid = fleet.get("gotoCityId", 0)
            if (
                isinstance(goto_cid, int)
                and not isinstance(goto_cid, bool)
                and goto_cid > 0
                and goto_cid not in known_cities_for_map
            ):
                collector.record(f"world.cityWar.fleets.{f_idx}.gotoCityId", "cities", goto_cid)
            continue
        orders = fleet.get("orders")
        if not isinstance(orders, list):
            continue
        for o_idx, order in enumerate(orders):
            if not isinstance(order, Mapping):
                continue
            for c_field in ("cityIds", "excludeCityIds"):
                c_list = order.get(c_field)
                if not isinstance(c_list, list):
                    continue
                for cid in c_list:
                    if (
                        isinstance(cid, int)
                        and not isinstance(cid, bool)
                        and cid > 0
                        and cid not in known_cities_for_map
                    ):
                        collector.record(
                            f"world.cityWar.fleets.{f_idx}.orders.{o_idx}.{c_field}",
                            "cities",
                            cid,
                        )


def _scan_ultra_trial_refs(
    config: Mapping[str, Any],
    catalog: Mapping[str, Any],
    collector: _UnknownRefCollector,
) -> None:
    diffs = get_path(config, ("activity", "ultraTrial", "manual", "difficulties"))
    if not isinstance(diffs, Mapping):
        return
    ut_groups = get_path(catalog, ("dynamicSubCatalogs", "ultraTrial", "groups"), [])
    known_level_ids: set[int] = set()
    known_group_ids: set[int] = set()
    for grp in ut_groups if isinstance(ut_groups, list) else []:
        if not isinstance(grp, Mapping) or not isinstance(grp.get("id"), int):
            continue
        known_group_ids.add(int(grp["id"]))
        for lv in grp.get("levels", []) if isinstance(grp.get("levels"), list) else []:
            if isinstance(lv, Mapping) and isinstance(lv.get("id"), int):
                known_level_ids.add(int(lv["id"]))

    for dk, dplan in diffs.items():
        if dk not in ("0", "1", "2") or not isinstance(dplan, Mapping):
            continue
        aids = dplan.get("affixIds")
        if isinstance(aids, list) and known_level_ids:
            for aid_val in aids:
                if (
                    isinstance(aid_val, int)
                    and not isinstance(aid_val, bool)
                    and aid_val > 0
                    and aid_val not in known_level_ids
                ):
                    collector.record(
                        f"activity.ultraTrial.manual.difficulties.{dk}.affixIds",
                        "ultraTrialAffixes",
                        aid_val,
                    )
        aprio = dplan.get("affixPriority")
        if isinstance(aprio, list) and known_group_ids:
            for gid_val in aprio:
                if (
                    isinstance(gid_val, int)
                    and not isinstance(gid_val, bool)
                    and gid_val > 0
                    and gid_val not in known_group_ids
                ):
                    collector.record(
                        f"activity.ultraTrial.manual.difficulties.{dk}.affixPriority",
                        "ultraTrialGroups",
                        gid_val,
                    )


def scan_unknown_catalog_refs(
    config: Mapping[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """零深拷贝只读遍历期望配置树，汇总所有未收录于候选词典的开放实体引用。"""
    if not isinstance(config, Mapping):
        return []
    options_raw = catalog.get("options", {})
    options_map: Mapping[str, Any] = options_raw if isinstance(options_raw, Mapping) else {}
    collector = _UnknownRefCollector()

    _scan_schema_open_fields(config, assets, options_map, collector)
    _scan_island_and_pirate_refs(config, assets, options_map, collector)

    known_hero_ids = _collect_known_hero_ids(catalog)
    _scan_hero_supply_puzzle_refs(config, options_map, known_hero_ids, collector)
    _scan_battle_formation_refs(config, options_map, known_hero_ids, collector)
    _scan_world_city_war_refs(config, assets, catalog, collector)
    _scan_ultra_trial_refs(config, catalog, collector)

    return collector.refs


def collect_unknown_catalog_refs(
    config: Mapping[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """兼容旧公开名称：零深拷贝只读扫描已持久化期望配置中的未收录开放实体引用。"""
    return scan_unknown_catalog_refs(config, assets, catalog)


__all__ = [
    "OPEN_ENTITY_OPTION_GROUPS",
    "collect_unknown_catalog_refs",
    "scan_unknown_catalog_refs",
]
