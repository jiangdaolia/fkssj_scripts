"""期望配置 52 条历史旧键通配符迁移与旧字面量转换引擎。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from backend.schema.assets import StaticAssetBundle
from backend.schema.path_utils import (
    dedup_preserve_order,
    delete_wildcard_path,
    expand_wildcard_matches,
    get_path,
    has_path,
    set_path,
    substitute_wildcards,
)

HERO_SUPPLY_ATTR_VALUE_MAP: dict[str, int] = {
    "intimidation": 42,
    "suppression": 43,
    "attack": 5,
    "skillPower": 6,
    "hp": 4,
    "attackSpeed": 10,
    "armorPenetration": 16,
    "resistancePenetration": 18,
    "arenaDamageUp": 31,
    "arenaDamageDown": 32,
    "fixedDamageUp": 33,
    "fixedDamageDown": 34,
    "highDamageDefense": 35,
    "lowDamageBoost": 36,
    "attackBreak": 37,
    "skillPowerBreak": 38,
    "armorBoost": 40,
    "resistanceBoost": 41,
}

HERO_SUPPLY_LEVEL_VALUE_MAP: dict[str, int] = {
    "BLUE_5": 1,
    "PURPLE_4": 2,
    "PURPLE_5": 3,
    "ORANGE_3": 4,
    "ORANGE_4": 5,
    "ORANGE_5": 6,
    "RED_1": 7,
    "RED_2": 8,
    "RED_3": 9,
    "RED_4": 10,
}

HERO_SUPPLY_BAG_VALUE_MAP: dict[str, str] = {
    "WHITE": "普通补给材料",
    "GREEN": "优秀补给材料",
    "BLUE": "稀有补给材料",
    "PURPLE": "史诗补给材料",
    "ORANGE": "传说补给材料",
}

GUILD_NAME_VALUE_MAP: dict[str, int] = {
    "太阳岛": 1,
    "雄水城": 1,
    "铁锈湾": 2,
    "峰水城": 2,
    "水之都": 3,
    "望水城": 3,
    "风栖港": 4,
    "沧水城": 4,
    "阔水城": 5,
    "浪水城": 6,
    "凌水城": 7,
    "天水城": 8,
}

SIMPLE_RENAME_OPERATION = "优先保留当前字段，缺失时迁移旧值"

BOOLEAN_EXPAND_MODULES: tuple[str, ...] = (
    "battle.stage",
    "battle.arena",
    "world.chipMine",
    "world.radar",
    "world.resField",
    "world.worldBoss",
    "world.cityWar",
)

DEPRECATED_PATHS_TO_DELETE: tuple[str, ...] = (
    "island.factory.rawReserve",
    "island.factory.demandRush",
    "island.factory.demandSpeedUpMinStock",
    "island.factory.stockReserve",
    "island.farm.stockReserve",
    "island.farm.demandPlant",
    "world.treasureLoot.fleets.*.helpAlly",
    "world.treasureLoot.fleets.*.emptyOnly",
)


def _expand_legacy_boolean_modules(data: dict[str, Any]) -> None:
    """步骤 1：将旧布尔模块形态展开为对象。"""
    for mod_path in BOOLEAN_EXPAND_MODULES:
        parts = mod_path.split(".")
        if has_path(data, parts):
            val = get_path(data, parts)
            if isinstance(val, bool):
                expanded: dict[str, Any] = {"enabled": val}
                if mod_path == "battle.arena":
                    expanded["challenge"] = val
                set_path(data, parts, expanded)


def _flatten_legacy_guild_continue_help(data: dict[str, Any]) -> None:
    """步骤 2：将 guild.continueHelp 旧对象铺平为顶层布尔与附属键（须在通配符迁移前执行）。"""
    guild_obj = data.get("guild")
    if not (isinstance(guild_obj, dict) and isinstance(guild_obj.get("continueHelp"), dict)):
        return
    legacy_ch = guild_obj.pop("continueHelp")
    method_map = {
        "levelDesc": "level",
        "requestOrder": "list",
        "stockDesc": "stock",
    }
    guild_obj["continueHelp"] = bool(legacy_ch.get("enabled", False))
    raw_method = legacy_ch.get("method") or legacy_ch.get("mode")
    if "continueHelpMode" not in guild_obj and isinstance(raw_method, str):
        guild_obj["continueHelpMode"] = method_map.get(raw_method, raw_method)
    field_pairs = (
        ("items", "continueHelpItems"),
        ("blockedItems", "continueHelpBlockedItems"),
        ("skipCrops", "continueHelpSkipCrops"),
        ("skipMetal", "continueHelpSkipMetal"),
        ("time", "continueHelpTime"),
        ("nicknameKeywords", "continueHelpNicknameKeywords"),
        ("minStock", "continueHelpMinStock"),
    )
    for old_k, new_k in field_pairs:
        if new_k not in guild_obj and old_k in legacy_ch:
            guild_obj[new_k] = copy.deepcopy(legacy_ch[old_k])


def _apply_declarative_wildcard_renames(
    data: dict[str, Any], assets: StaticAssetBundle
) -> None:
    """步骤 3：执行 migrations.json 中所有标准单源→单目标（含 * 通配符）重命名。"""
    for mapping in assets.migrations.get("mappings", []):
        if mapping.get("operation") != SIMPLE_RENAME_OPERATION:
            continue
        from_list = mapping.get("from", [])
        to_list = mapping.get("to", [])
        if len(from_list) != 1 or len(to_list) != 1:
            continue
        src_parts = str(from_list[0]).split(".")
        dst_parts = str(to_list[0]).split(".")
        for concrete_src, src_val in expand_wildcard_matches(data, src_parts):
            concrete_dst = substitute_wildcards(dst_parts, src_parts, concrete_src)
            if not has_path(data, concrete_dst):
                set_path(data, concrete_dst, copy.deepcopy(src_val))
        delete_wildcard_path(data, src_parts)


def _migrate_guild_and_welfare_fields(data: dict[str, Any]) -> None:
    """步骤 4–6：迁移联盟商人登船模式、援助模式字面量与福利翻牌旧结构。"""
    guild_obj = data.get("guild")
    if isinstance(guild_obj, dict) and isinstance(guild_obj.get("merchant"), dict):
        merchant = guild_obj["merchant"]
        if "fallbackJoin" in merchant:
            fb_val = merchant.pop("fallbackJoin")
            if "boardingMode" not in merchant:
                merchant["boardingMode"] = (
                    "fallback" if fb_val in (True, 1, "true") else "red_first"
                )

    if isinstance(guild_obj, dict) and guild_obj.get("aidMode") == "triple":
        guild_obj["aidMode"] = "three"

    welfare_obj = data.get("welfare")
    if isinstance(welfare_obj, dict) and isinstance(welfare_obj.get("luckyFlip"), dict):
        lf = welfare_obj.pop("luckyFlip")
        ul = welfare_obj.setdefault("uniqueLottery", {})
        if isinstance(ul, dict):
            for k in ("enabled", "buyTickets", "keepTickets"):
                if k not in ul and k in lf:
                    ul[k] = lf[k]
            if "prize" not in ul and "draw" in lf:
                ul["prize"] = lf["draw"]
            if "reward" not in ul and "prize" in lf:
                ul["reward"] = lf["prize"]


def _migrate_island_pet_farm_resident_fields(data: dict[str, Any]) -> None:
    """步骤 7、8、12：迁移海兽升级目标、农田旧种植开关与居民屏蔽物资别名。"""
    island_obj = data.get("island")
    if not isinstance(island_obj, dict):
        return

    if isinstance(island_obj.get("pet"), dict):
        pet_obj = island_obj["pet"]
        if "levelUpTargets" not in pet_obj and isinstance(
            pet_obj.get("levelUpTargetLevel"), (int, float)
        ):
            lvl = int(pet_obj["levelUpTargetLevel"])
            pet_obj["levelUpTargets"] = [lvl, lvl, lvl]

    if isinstance(island_obj.get("farm"), dict):
        farm_obj = island_obj["farm"]
        auto_plant = farm_obj.pop("autoPlant", None)
        manual_plant = farm_obj.pop("plant", None)
        farm_obj.pop("speedUp", None)
        farm_obj.pop("speedUpThreshold", None)
        if "plantingEnabled" not in farm_obj and (
            auto_plant is True or manual_plant is True
        ):
            farm_obj["plantingEnabled"] = True
            if "harvest" not in farm_obj:
                farm_obj["harvest"] = True
        if "plantMode" not in farm_obj:
            if auto_plant is True:
                farm_obj["plantMode"] = "automatic"
            elif manual_plant is True:
                farm_obj["plantMode"] = "custom"

    if isinstance(island_obj.get("resident"), dict):
        res_obj = island_obj["resident"]
        if isinstance(res_obj.get("blockedMaterials"), list):
            res_obj["blockedMaterials"] = dedup_preserve_order(
                [
                    "藻泥胶原面膜" if item == "养颜胶囊" else item
                    for item in res_obj["blockedMaterials"]
                ]
            )


def _migrate_world_and_activity_fields(data: dict[str, Any]) -> None:
    """步骤 9–11：迁移世界舰队追击目标、搁浅货轮顶层时段与极限试炼旧结构。"""
    world_obj = data.get("world")
    if isinstance(world_obj, dict) and isinstance(world_obj.get("fleet"), dict):
        fleet_cfg = world_obj["fleet"]
        legacy_kw = fleet_cfg.pop("chaseKeywords", None)
        legacy_guilds_raw = fleet_cfg.pop("chaseGuilds", None)
        mapped_guilds: list[int] | None = None
        if isinstance(legacy_guilds_raw, list):
            mapped_guilds = dedup_preserve_order(
                [
                    GUILD_NAME_VALUE_MAP[g]
                    if isinstance(g, str) and g in GUILD_NAME_VALUE_MAP
                    else int(g)
                    for g in legacy_guilds_raw
                    if (isinstance(g, str) and (g in GUILD_NAME_VALUE_MAP or g.isdigit()))
                    or isinstance(g, int)
                ]
            )
        if legacy_kw is not None or mapped_guilds is not None:
            arena_targets = [["battle", "arena"]] + [
                ["world", "chipMine", "fleets", str(i)] for i in range(3)
            ]
            for prefix in arena_targets:
                if legacy_kw is not None and not has_path(data, prefix + ["chaseKeywords"]):
                    set_path(data, prefix + ["chaseKeywords"], legacy_kw)
                if mapped_guilds is not None and not has_path(data, prefix + ["chaseGuilds"]):
                    set_path(data, prefix + ["chaseGuilds"], copy.deepcopy(mapped_guilds))

    if isinstance(world_obj, dict) and isinstance(world_obj.get("treasureLoot"), dict):
        tl = world_obj["treasureLoot"]
        if "hours" in tl:
            top_hours = tl.pop("hours")
            if isinstance(top_hours, list):
                fleets = tl.setdefault("fleets", [{}, {}, {}])
                if isinstance(fleets, list):
                    while len(fleets) < 3:
                        fleets.append({})
                    for i in range(3):
                        if isinstance(fleets[i], dict) and "hours" not in fleets[i]:
                            fleets[i]["hours"] = copy.deepcopy(top_hours)

    activity_obj = data.get("activity")
    if not isinstance(activity_obj, dict):
        return
    ext = activity_obj.pop("extremeTrial", None)
    ut = activity_obj.get("ultraTrial")
    if isinstance(ext, dict) or (isinstance(ut, dict) and "autoClaim" in ut):
        if not isinstance(ut, dict):
            ut = {}
            activity_obj["ultraTrial"] = ut
        if isinstance(ext, dict):
            for k in ("enabled", "autoChallenge", "retryCount"):
                if k not in ut and k in ext:
                    ut[k] = ext[k]
        ut_auto_claim = ut.pop("autoClaim", None)
        ext_auto_claim = ext.get("autoClaim") if isinstance(ext, dict) else None
        if "autoReward" not in ut:
            if ut_auto_claim is not None:
                ut["autoReward"] = bool(ut_auto_claim)
            elif ext_auto_claim is not None:
                ut["autoReward"] = bool(ext_auto_claim)

    if isinstance(ut, dict) and isinstance(ut.get("manual"), dict):
        manual = ut["manual"]
        if (
            "difficulties" not in manual
            and isinstance(manual.get("affixIds"), list)
            and len(manual["affixIds"]) > 0
        ):
            diff_key = str(manual.get("difficulty", 0))
            if diff_key not in ("0", "1", "2"):
                diff_key = "0"
            manual["difficulties"] = {
                k: {
                    "affixIds": copy.deepcopy(manual["affixIds"]) if k == diff_key else [],
                    "incremental": False,
                    "affixPriority": [],
                }
                for k in ("0", "1", "2")
            }


def _normalize_legacy_hero_supply_heroes(raw_heroes: list[Any]) -> list[dict[str, Any]]:
    norm_heroes: list[dict[str, Any]] = []
    seen_hids: set[str] = set()
    for h in raw_heroes:
        if not isinstance(h, dict):
            continue
        raw_hid = h.get("heroId")
        if raw_hid is None or str(raw_hid).strip() == "":
            continue
        hid = str(raw_hid).strip()
        if hid in seen_hids:
            continue
        seen_hids.add(hid)
        raw_attrs = h.get("attributes") if isinstance(h.get("attributes"), list) else []
        mapped_attrs: list[int] = []
        for a in raw_attrs:
            if isinstance(a, str) and a in HERO_SUPPLY_ATTR_VALUE_MAP:
                mapped_attrs.append(HERO_SUPPLY_ATTR_VALUE_MAP[a])
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                mapped_attrs.append(int(a))
            elif isinstance(a, str) and a.isdigit():
                mapped_attrs.append(int(a))
        mapped_attrs = dedup_preserve_order(mapped_attrs)
        attr_str_set = {str(a) for a in mapped_attrs}

        raw_thresh = h.get("thresholds") if isinstance(h.get("thresholds"), dict) else {}
        mapped_thresh: dict[str, Any] = {}
        for tk, tv in raw_thresh.items():
            norm_tk = (
                str(HERO_SUPPLY_ATTR_VALUE_MAP[tk])
                if tk in HERO_SUPPLY_ATTR_VALUE_MAP
                else str(tk)
            )
            if norm_tk in attr_str_set:
                mapped_thresh[norm_tk] = tv

        norm_heroes.append(
            {
                "heroId": hid,
                "attributes": mapped_attrs,
                "thresholds": mapped_thresh,
            }
        )
    return norm_heroes


def _migrate_hero_fields(data: dict[str, Any]) -> None:
    """步骤 13–14：补齐 hero.appointPriority 旧六项缺省建筑位并迁移 hero.supply 旧字面量。"""
    hero_obj = data.get("hero")
    if not isinstance(hero_obj, dict):
        return

    if isinstance(hero_obj.get("appointPriority"), list):
        ap = list(hero_obj["appointPriority"])
        legacy_six = {"production", "training", "trade", "farming", "pet", "equipment"}
        if "building" not in ap and set(ap) == legacy_six and len(ap) == 6:
            ap.insert(3, "building")
        hero_obj["appointPriority"] = ap

    supply = hero_obj.get("supply")
    if not isinstance(supply, dict):
        return

    prod = supply.get("production")
    if isinstance(prod, dict):
        if isinstance(prod.get("bags"), list):
            prod["bags"] = dedup_preserve_order(
                [HERO_SUPPLY_BAG_VALUE_MAP.get(str(b), b) for b in prod["bags"]]
            )
        if isinstance(prod.get("reserves"), dict):
            prod["reserves"] = {
                HERO_SUPPLY_BAG_VALUE_MAP.get(str(rk), str(rk)): rv
                for rk, rv in prod["reserves"].items()
            }

    puzzle = supply.get("puzzle")
    if isinstance(puzzle, dict):
        for lvl_key in (
            "minLevel",
            "minimumLevel",
            "targetLevel",
            "retainMinLevel",
            "retainMaxLevel",
        ):
            lv = puzzle.get(lvl_key)
            if isinstance(lv, str) and lv in HERO_SUPPLY_LEVEL_VALUE_MAP:
                puzzle[lvl_key] = HERO_SUPPLY_LEVEL_VALUE_MAP[lv]

        if isinstance(puzzle.get("excludedAttributes"), list):
            puzzle["excludedAttributes"] = dedup_preserve_order(
                [
                    HERO_SUPPLY_ATTR_VALUE_MAP[a]
                    if isinstance(a, str) and a in HERO_SUPPLY_ATTR_VALUE_MAP
                    else a
                    for a in puzzle["excludedAttributes"]
                ]
            )

        if isinstance(puzzle.get("heroes"), list):
            puzzle["heroes"] = _normalize_legacy_hero_supply_heroes(puzzle["heroes"])


def _migrate_legacy_guild_name_literals(data: dict[str, Any]) -> None:
    """步骤 15：联盟名旧字面量映射（chaseGuilds / avoidGuild / targetGuilds）。"""
    for path_pattern in (
        "battle.arena.chaseGuilds",
        "world.chipMine.fleets.*.chaseGuilds",
        "world.pirate.targetGuilds",
    ):
        for concrete, val in expand_wildcard_matches(data, path_pattern.split(".")):
            if isinstance(val, list):
                set_path(
                    data,
                    concrete,
                    dedup_preserve_order(
                        [
                            GUILD_NAME_VALUE_MAP[x]
                            if isinstance(x, str) and x in GUILD_NAME_VALUE_MAP
                            else x
                            for x in val
                        ]
                    ),
                )
    for concrete, val in expand_wildcard_matches(
        data, "world.treasureLoot.fleets.*.avoidGuild".split(".")
    ):
        if isinstance(val, str) and val in GUILD_NAME_VALUE_MAP:
            set_path(data, concrete, GUILD_NAME_VALUE_MAP[val])


def _normalize_legacy_time_ranges(
    data: dict[str, Any], assets: StaticAssetBundle
) -> None:
    """步骤 16：将 timeRange 二元数组与 startTime/endTime 旧对象归一为 {start, end}。"""
    for tab in assets.schema.get("tabs", []):
        for grp in tab.get("groups", []):
            for field in grp.get("fields", []):
                if field.get("kind") != "timeRange":
                    continue
                f_parts = str(field["path"]).split(".")
                if not has_path(data, f_parts):
                    continue
                tr_val = get_path(data, f_parts)
                if isinstance(tr_val, list) and len(tr_val) == 2:
                    set_path(
                        data, f_parts, {"start": str(tr_val[0]), "end": str(tr_val[1])}
                    )
                elif isinstance(tr_val, dict) and (
                    "startTime" in tr_val or "endTime" in tr_val
                ):
                    set_path(
                        data,
                        f_parts,
                        {
                            "start": str(tr_val.get("start", tr_val.get("startTime", "00:00"))),
                            "end": str(tr_val.get("end", tr_val.get("endTime", "00:00"))),
                        },
                    )


def _migrate_island_factory_and_building_aliases(
    data: dict[str, Any], catalog: Mapping[str, Any]
) -> None:
    """步骤 17–18：将 disabledFactories 与 disabledBuildings 的历史标签/别名归一为标准 value。"""
    island_obj = data.get("island")
    if not isinstance(island_obj, dict):
        return
    options = catalog.get("options", {})

    if isinstance(island_obj.get("factory"), dict):
        fac_obj = island_obj["factory"]
        if isinstance(fac_obj.get("disabledFactories"), list):
            label_to_val = {
                str(opt.get("label")): str(opt.get("value"))
                for opt in options.get("factoryTypes", [])
                if isinstance(opt, dict)
            }
            norm_facs: list[str] = []
            for item in fac_obj["disabledFactories"]:
                s = str(item)
                if s == "选种厂" or s.startswith("选种厂（"):
                    s = "种子厂"
                elif s in label_to_val:
                    s = label_to_val[s]
                norm_facs.append(s)
            fac_obj["disabledFactories"] = dedup_preserve_order(norm_facs)

    if isinstance(island_obj.get("building"), dict):
        bld_obj = island_obj["building"]
        if isinstance(bld_obj.get("disabledBuildings"), list):
            b_alias_map: dict[str, str] = {}
            for opt in options.get("buildingTypes", []):
                if not isinstance(opt, dict):
                    continue
                val_str = str(opt.get("value"))
                b_alias_map[val_str] = val_str
                if "label" in opt:
                    b_alias_map[str(opt["label"])] = val_str
                for bt in opt.get("buildTypes", []) or []:
                    b_alias_map[str(bt)] = val_str
            bld_obj["disabledBuildings"] = dedup_preserve_order(
                [b_alias_map.get(str(x), str(x)) for x in bld_obj["disabledBuildings"]]
            )


def _delete_deprecated_paths(data: dict[str, Any]) -> None:
    """步骤 19：移除历史废弃字段。"""
    for dep_pattern in DEPRECATED_PATHS_TO_DELETE:
        delete_wildcard_path(data, dep_pattern.split("."))


def apply_legacy_migrations(
    raw_input: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
) -> dict[str, Any]:
    """执行 migrations.json 定义的全部 52 条历史旧键通配符迁移与旧字面量转换。"""
    data = copy.deepcopy(raw_input)
    # 物理剥离外置引擎绑定字段，绝不混入期望配置
    data.pop("engine_binding", None)
    data.pop("engineBinding", None)

    _expand_legacy_boolean_modules(data)
    _flatten_legacy_guild_continue_help(data)
    _apply_declarative_wildcard_renames(data, assets)
    _migrate_guild_and_welfare_fields(data)
    _migrate_island_pet_farm_resident_fields(data)
    _migrate_world_and_activity_fields(data)
    _migrate_hero_fields(data)
    _migrate_legacy_guild_name_literals(data)
    _normalize_legacy_time_ranges(data, assets)
    _migrate_island_factory_and_building_aliases(data, catalog)
    _delete_deprecated_paths(data)

    return data


__all__ = [
    "BOOLEAN_EXPAND_MODULES",
    "DEPRECATED_PATHS_TO_DELETE",
    "GUILD_NAME_VALUE_MAP",
    "HERO_SUPPLY_ATTR_VALUE_MAP",
    "HERO_SUPPLY_BAG_VALUE_MAP",
    "HERO_SUPPLY_LEVEL_VALUE_MAP",
    "SIMPLE_RENAME_OPERATION",
    "apply_legacy_migrations",
]
