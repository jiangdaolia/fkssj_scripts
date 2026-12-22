"""期望配置 52 条旧键通配符迁移、默认树回填、需求优先级双向同步与双层校验引擎。"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Collection
from typing import Any
from urllib.parse import urlsplit

from backend.schema.assets import StaticAssetBundle
from backend.schema.task_priorities import (
    canonicalize_task_priorities,
    load_task_priorities_spec,
    reconcile_task_priorities_and_demand_priority,
    validate_task_priorities_structure,
    write_synced_demand_priority,
)


class ConfigValidationError(ValueError):
    """期望配置权威跨字段或类型边界校验失败。"""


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

_HOSTING_SEG_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")
_HHMM_RE = re.compile(r"^(\d{2}):(\d{2})$")


def normalize_and_validate_hosting_time(raw: Any) -> str:
    """使用 1440 位分钟级掩码校验并归一化 basic.hostingTime（首尾 00:00 相接自动合并、全天归一为空串、0 分钟全空硬拦截）。"""
    if not isinstance(raw, str):
        raise ConfigValidationError("basic.hostingTime 必须为字符串")
    if raw == "":
        return ""
    trimmed = raw.strip()
    if not trimmed:
        raise ConfigValidationError("托管时间窗格式无效（全天请传空字符串）")

    segments = [seg.strip() for seg in trimmed.split(",")]
    if any(not seg for seg in segments):
        raise ConfigValidationError("basic.hostingTime 包含空时间段")

    mask = [False] * 1440
    for seg in segments:
        m = _HOSTING_SEG_RE.fullmatch(seg)
        if not m:
            raise ConfigValidationError(f"托管时间段格式必须为 HH:mm-HH:mm: {seg}")
        sh, sm, eh, em = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        if not (0 <= sh <= 23 and 0 <= sm <= 59):
            raise ConfigValidationError(f"托管时间段起点越界: {seg}")
        if not ((0 <= eh <= 23 and 0 <= em <= 59) or (eh == 24 and em == 0)):
            raise ConfigValidationError(f"托管时间段终点越界: {seg}")
        s_min = sh * 60 + sm
        e_min = eh * 60 + em
        if s_min == e_min or (s_min == 0 and e_min == 0):
            raise ConfigValidationError(f"托管时间段起止不可相等: {seg}")
        if s_min < e_min:
            for idx in range(s_min, e_min):
                mask[idx] = True
        else:
            for idx in range(s_min, 1440):
                mask[idx] = True
            for idx in range(0, e_min):
                mask[idx] = True

    active_minutes = sum(1 for bit in mask if bit)
    if active_minutes <= 0:
        raise ConfigValidationError("托管时间窗至少需保留 1 分钟活跃时段，禁止保存 0 分钟空掩码")
    if active_minutes == 1440:
        return ""

    ranges: list[list[int]] = []
    i = 0
    while i < 1440:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < 1440 and mask[i]:
            i += 1
        ranges.append([start, i])

    if len(ranges) >= 2 and ranges[0][0] == 0 and ranges[-1][1] == 1440:
        head = ranges.pop(0)
        ranges[-1][1] = head[1]

    def fmt_min(total: int) -> str:
        return f"{total // 60:02d}:{total % 60:02d}"

    return ",".join(f"{fmt_min(s)}-{fmt_min(e)}" for s, e in ranges)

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


def _has_exact_path(root: Any, parts: list[str]) -> bool:
    cur = root
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False
    return True


def _get_exact_path(root: Any, parts: list[str]) -> Any:
    cur = root
    for part in parts:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def _set_exact_path(root: dict[str, Any], parts: list[str], value: Any) -> None:
    cur: Any = root
    for idx in range(len(parts) - 1):
        part = parts[idx]
        next_part = parts[idx + 1]
        if isinstance(cur, dict):
            if part not in cur or not isinstance(cur[part], (dict, list)):
                cur[part] = [] if next_part.isdigit() else {}
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            pos = int(part)
            while len(cur) <= pos:
                cur.append([] if next_part.isdigit() else {})
            if not isinstance(cur[pos], (dict, list)):
                cur[pos] = [] if next_part.isdigit() else {}
            cur = cur[pos]
        else:
            return
    last = parts[-1]
    if isinstance(cur, dict):
        cur[last] = value
    elif isinstance(cur, list) and last.isdigit():
        pos = int(last)
        while len(cur) <= pos:
            cur.append(None)
        cur[pos] = value


def _delete_wildcard_path(root: Any, parts: list[str]) -> None:
    if not parts:
        return
    head, tail = parts[0], parts[1:]
    if head == "*":
        if isinstance(root, list):
            for item in root:
                _delete_wildcard_path(item, tail)
        return
    if not tail:
        if isinstance(root, dict):
            root.pop(head, None)
        return
    if isinstance(root, dict) and head in root:
        _delete_wildcard_path(root[head], tail)
    elif isinstance(root, list) and head.isdigit() and int(head) < len(root):
        _delete_wildcard_path(root[int(head)], tail)


def _expand_wildcard_matches(root: Any, pattern_parts: list[str]) -> list[tuple[list[str], Any]]:
    results: list[tuple[list[str], Any]] = []

    def walk(node: Any, idx: int, concrete: list[str]) -> None:
        if idx == len(pattern_parts):
            results.append((concrete, node))
            return
        token = pattern_parts[idx]
        if token == "*":
            if isinstance(node, list):
                for i, elem in enumerate(node):
                    walk(elem, idx + 1, concrete + [str(i)])
        elif isinstance(node, dict) and token in node:
            walk(node[token], idx + 1, concrete + [token])
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            walk(node[int(token)], idx + 1, concrete + [token])

    walk(root, 0, [])
    return results


def _substitute_wildcards(target_parts: list[str], source_pattern: list[str], source_concrete: list[str]) -> list[str]:
    wildcard_values = [
        c for p, c in zip(source_pattern, source_concrete) if p == "*"
    ]
    out: list[str] = []
    w_idx = 0
    for token in target_parts:
        if token == "*" and w_idx < len(wildcard_values):
            out.append(wildcard_values[w_idx])
            w_idx += 1
        else:
            out.append(token)
    return out


def _dedup_preserve_order(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        key = item if isinstance(item, (str, int, float, bool)) else repr(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def apply_legacy_migrations(
    raw_input: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """执行 migrations.json 定义的全部 52 条历史旧键通配符迁移与旧字面量转换。"""
    data = copy.deepcopy(raw_input)
    # 物理剥离外置引擎绑定字段，绝不混入期望配置
    data.pop("engine_binding", None)
    data.pop("engineBinding", None)

    # 1. 旧布尔模块形态展开为对象
    for mod_path in BOOLEAN_EXPAND_MODULES:
        parts = mod_path.split(".")
        if _has_exact_path(data, parts):
            val = _get_exact_path(data, parts)
            if isinstance(val, bool):
                expanded: dict[str, Any] = {"enabled": val}
                if mod_path == "battle.arena":
                    expanded["challenge"] = val
                _set_exact_path(data, parts, expanded)

    # 2. guild.continueHelp 旧对象铺平（必须在常规布尔归一前执行）
    guild_obj = data.get("guild")
    if isinstance(guild_obj, dict) and isinstance(guild_obj.get("continueHelp"), dict):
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

    # 3. 执行 migrations.json 中所有标准单源→单目标（含 * 通配符）迁移
    for mapping in assets.migrations.get("mappings", []):
        if mapping.get("operation") != SIMPLE_RENAME_OPERATION:
            continue
        from_list = mapping.get("from", [])
        to_list = mapping.get("to", [])
        if len(from_list) != 1 or len(to_list) != 1:
            continue
        src_parts = str(from_list[0]).split(".")
        dst_parts = str(to_list[0]).split(".")
        for concrete_src, src_val in _expand_wildcard_matches(data, src_parts):
            concrete_dst = _substitute_wildcards(dst_parts, src_parts, concrete_src)
            if not _has_exact_path(data, concrete_dst):
                _set_exact_path(data, concrete_dst, copy.deepcopy(src_val))
        _delete_wildcard_path(data, src_parts)

    # 4. guild.merchant.fallbackJoin -> boardingMode（当 boardingMode 与 joinMode 均缺失时）
    if isinstance(guild_obj, dict) and isinstance(guild_obj.get("merchant"), dict):
        merchant = guild_obj["merchant"]
        if "fallbackJoin" in merchant:
            fb_val = merchant.pop("fallbackJoin")
            if "boardingMode" not in merchant:
                merchant["boardingMode"] = (
                    "fallback" if fb_val in (True, 1, "true") else "red_first"
                )

    # 5. guild.aidMode: triple -> three
    if isinstance(guild_obj, dict) and guild_obj.get("aidMode") == "triple":
        guild_obj["aidMode"] = "three"

    # 6. welfare.luckyFlip -> welfare.uniqueLottery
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

    # 7. island.pet.levelUpTargetLevel -> levelUpTargets（复制三次）
    island_obj = data.get("island")
    if isinstance(island_obj, dict) and isinstance(island_obj.get("pet"), dict):
        pet_obj = island_obj["pet"]
        if "levelUpTargets" not in pet_obj and isinstance(
            pet_obj.get("levelUpTargetLevel"), (int, float)
        ):
            lvl = int(pet_obj["levelUpTargetLevel"])
            pet_obj["levelUpTargets"] = [lvl, lvl, lvl]

    # 8. island.farm 旧种植与加速字段迁移
    if isinstance(island_obj, dict) and isinstance(island_obj.get("farm"), dict):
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

    # 9. world.fleet.chaseKeywords / chaseGuilds -> arena & chipMine.fleets[0..2]
    world_obj = data.get("world")
    if isinstance(world_obj, dict) and isinstance(world_obj.get("fleet"), dict):
        fleet_cfg = world_obj["fleet"]
        legacy_kw = fleet_cfg.pop("chaseKeywords", None)
        legacy_guilds_raw = fleet_cfg.pop("chaseGuilds", None)
        mapped_guilds: list[int] | None = None
        if isinstance(legacy_guilds_raw, list):
            mapped_guilds = _dedup_preserve_order(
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
                if legacy_kw is not None and not _has_exact_path(
                    data, prefix + ["chaseKeywords"]
                ):
                    _set_exact_path(data, prefix + ["chaseKeywords"], legacy_kw)
                if mapped_guilds is not None and not _has_exact_path(
                    data, prefix + ["chaseGuilds"]
                ):
                    _set_exact_path(
                        data, prefix + ["chaseGuilds"], copy.deepcopy(mapped_guilds)
                    )

    # 10. world.treasureLoot.hours -> fleets[0..2].hours，再删除顶层 hours
    if isinstance(world_obj, dict) and isinstance(
        world_obj.get("treasureLoot"), dict
    ):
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

    # 11. activity.extremeTrial.* & ultraTrial.autoClaim -> activity.ultraTrial.*
    activity_obj = data.get("activity")
    if isinstance(activity_obj, dict):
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

        # activity.ultraTrial.manual 旧 difficulty/affixIds -> difficulties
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
                        "affixIds": copy.deepcopy(manual["affixIds"])
                        if k == diff_key
                        else [],
                        "incremental": False,
                        "affixPriority": [],
                    }
                    for k in ("0", "1", "2")
                }

    # 12. island.resident.blockedMaterials: 养颜胶囊 -> 藻泥胶原面膜 并去重
    if isinstance(island_obj, dict) and isinstance(island_obj.get("resident"), dict):
        res_obj = island_obj["resident"]
        if isinstance(res_obj.get("blockedMaterials"), list):
            res_obj["blockedMaterials"] = _dedup_preserve_order(
                [
                    "藻泥胶原面膜" if item == "养颜胶囊" else item
                    for item in res_obj["blockedMaterials"]
                ]
            )

    # 13. hero.appointPriority 旧六项缺 building 时插入第 4 位（索引 3）
    hero_obj = data.get("hero")
    if isinstance(hero_obj, dict) and isinstance(hero_obj.get("appointPriority"), list):
        ap = list(hero_obj["appointPriority"])
        legacy_six = {
            "production",
            "training",
            "trade",
            "farming",
            "pet",
            "equipment",
        }
        if "building" not in ap and set(ap) == legacy_six and len(ap) == 6:
            ap.insert(3, "building")
        hero_obj["appointPriority"] = ap

    # 14. hero.supply 旧字面量（属性名、等级枚举、垃圾袋品质）迁移
    if isinstance(hero_obj, dict) and isinstance(hero_obj.get("supply"), dict):
        supply = hero_obj["supply"]
        prod = supply.get("production")
        if isinstance(prod, dict):
            if isinstance(prod.get("bags"), list):
                prod["bags"] = _dedup_preserve_order(
                    [
                        HERO_SUPPLY_BAG_VALUE_MAP.get(str(b), b)
                        for b in prod["bags"]
                    ]
                )
            if isinstance(prod.get("reserves"), dict):
                mapped_res: dict[str, Any] = {}
                for rk, rv in prod["reserves"].items():
                    mapped_res[HERO_SUPPLY_BAG_VALUE_MAP.get(str(rk), str(rk))] = rv
                prod["reserves"] = mapped_res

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
                puzzle["excludedAttributes"] = _dedup_preserve_order(
                    [
                        HERO_SUPPLY_ATTR_VALUE_MAP[a]
                        if isinstance(a, str) and a in HERO_SUPPLY_ATTR_VALUE_MAP
                        else a
                        for a in puzzle["excludedAttributes"]
                    ]
                )

            if isinstance(puzzle.get("heroes"), list):
                norm_heroes: list[dict[str, Any]] = []
                seen_hids: set[str] = set()
                for h in puzzle["heroes"]:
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
                    mapped_attrs = _dedup_preserve_order(mapped_attrs)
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
                puzzle["heroes"] = norm_heroes

    # 15. 联盟名旧字面量映射（chaseGuilds / avoidGuild / targetGuilds）
    for path_pattern in (
        "battle.arena.chaseGuilds",
        "world.chipMine.fleets.*.chaseGuilds",
        "world.pirate.targetGuilds",
    ):
        for concrete, val in _expand_wildcard_matches(data, path_pattern.split(".")):
            if isinstance(val, list):
                _set_exact_path(
                    data,
                    concrete,
                    _dedup_preserve_order(
                        [
                            GUILD_NAME_VALUE_MAP[x]
                            if isinstance(x, str) and x in GUILD_NAME_VALUE_MAP
                            else x
                            for x in val
                        ]
                    ),
                )
    for concrete, val in _expand_wildcard_matches(
        data, "world.treasureLoot.fleets.*.avoidGuild".split(".")
    ):
        if isinstance(val, str) and val in GUILD_NAME_VALUE_MAP:
            _set_exact_path(data, concrete, GUILD_NAME_VALUE_MAP[val])

    # 16. timeRange 二元数组与 startTime/endTime 旧对象归一为 {start, end}
    all_fields = [
        f
        for t in assets.schema.get("tabs", [])
        for g in t.get("groups", [])
        for f in g.get("fields", [])
    ]
    for field in all_fields:
        if field.get("kind") != "timeRange":
            continue
        f_parts = str(field["path"]).split(".")
        if _has_exact_path(data, f_parts):
            tr_val = _get_exact_path(data, f_parts)
            if isinstance(tr_val, list) and len(tr_val) == 2:
                _set_exact_path(
                    data, f_parts, {"start": str(tr_val[0]), "end": str(tr_val[1])}
                )
            elif isinstance(tr_val, dict) and (
                "startTime" in tr_val or "endTime" in tr_val
            ):
                _set_exact_path(
                    data,
                    f_parts,
                    {
                        "start": str(tr_val.get("start", tr_val.get("startTime", "00:00"))),
                        "end": str(tr_val.get("end", tr_val.get("endTime", "00:00"))),
                    },
                )

    # 17. disabledFactories 选种厂 -> 种子厂 & 目录标签映射为 value
    options = catalog.get("options", {})
    if isinstance(island_obj, dict) and isinstance(island_obj.get("factory"), dict):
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
            fac_obj["disabledFactories"] = _dedup_preserve_order(norm_facs)

    # 18. disabledBuildings 标签/buildTypes 别名归一为 value
    if isinstance(island_obj, dict) and isinstance(island_obj.get("building"), dict):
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
            bld_obj["disabledBuildings"] = _dedup_preserve_order(
                [b_alias_map.get(str(x), str(x)) for x in bld_obj["disabledBuildings"]]
            )

    # 19. 移除历史废弃字段
    for dep_pattern in DEPRECATED_PATHS_TO_DELETE:
        _delete_wildcard_path(data, dep_pattern.split("."))

    return data


def _merge_with_default_tree(default_node: Any, user_node: Any) -> Any:
    if user_node is None:
        return copy.deepcopy(default_node)
    if isinstance(default_node, dict):
        if not isinstance(user_node, dict):
            return copy.deepcopy(default_node)
        merged: dict[str, Any] = {}
        for k, def_val in default_node.items():
            if k in user_node:
                # 保留用户显式传入的 null（用于 nullable 字段或校验器捕获）
                if user_node[k] is None:
                    merged[k] = None
                else:
                    merged[k] = _merge_with_default_tree(def_val, user_node[k])
            else:
                merged[k] = copy.deepcopy(def_val)
        # 保留 schema 扩展子结构（如 activity.ultraTrial.manual.difficulties、world.cityWar.fleets[*].orders）
        for extra_k, extra_v in user_node.items():
            if extra_k not in merged:
                merged[extra_k] = copy.deepcopy(extra_v)
        return merged
    if (
        isinstance(default_node, list)
        and len(default_node) > 0
        and isinstance(default_node[0], dict)
        and len(default_node) == 3
        and "itemId" not in default_node[0]
    ):
        # 固定长度 3 舰队对象数组（chipMine.fleets, treasureLoot.fleets, cityWar.fleets, ancientTurtle.fleets）
        if not isinstance(user_node, list):
            return copy.deepcopy(default_node)
        out_list: list[Any] = []
        for idx, def_elem in enumerate(default_node):
            if idx < len(user_node) and isinstance(user_node[idx], dict):
                out_list.append(_merge_with_default_tree(def_elem, user_node[idx]))
            else:
                out_list.append(copy.deepcopy(def_elem))
        return out_list
    return copy.deepcopy(user_node)


def _sync_demand_priority(
    migrated_raw: dict[str, Any],
    merged: dict[str, Any],
    catalog: dict[str, Any],
    previous_config: dict[str, Any] | None = None,
) -> None:
    fac_path = ["island", "factory", "demandPriority"]
    farm_path = ["island", "farm", "demandPriority"]
    has_fac = _has_exact_path(migrated_raw, fac_path) and isinstance(
        _get_exact_path(migrated_raw, fac_path), list
    )
    has_farm = _has_exact_path(migrated_raw, farm_path) and isinstance(
        _get_exact_path(migrated_raw, farm_path), list
    )

    if has_fac and not has_farm:
        chosen = list(_get_exact_path(migrated_raw, fac_path))
    elif has_farm and not has_fac:
        chosen = list(_get_exact_path(migrated_raw, farm_path))
    elif has_fac and has_farm:
        fac_list = list(_get_exact_path(migrated_raw, fac_path))
        farm_list = list(_get_exact_path(migrated_raw, farm_path))
        if fac_list != farm_list and previous_config is not None:
            prev_list = _get_exact_path(previous_config, fac_path)
            if farm_list != prev_list and fac_list == prev_list:
                chosen = farm_list
            else:
                chosen = fac_list
        else:
            chosen = fac_list
    else:
        chosen = list(merged["island"]["factory"]["demandPriority"])

    known_sources = {
        str(opt.get("value"))
        for opt in catalog.get("options", {}).get("demandSources", [])
        if isinstance(opt, dict) and "value" in opt
    }
    normalized_priority = _dedup_preserve_order(
        [str(s) for s in chosen if str(s) in known_sources]
    )
    write_synced_demand_priority(merged, normalized_priority)


def _sync_farm_harvest_and_planting(
    migrated_raw: dict[str, Any],
    merged: dict[str, Any],
    *,
    previous_config: dict[str, Any] | None = None,
) -> None:
    """农田「自动收割」与「开启种植」已绑定为单次进出独立循环，后端归一化保持双开关严格双向联动。

    - 仅单边传入时，同步另一项与传入值保持一致；
    - 双边同时传入且值不一致时：若有 `previous_config` 且仅单边相对旧值变化，则以变化侧为准；
      否则取两者逻辑与（兼容历史默认 `harvest=True, plantingEnabled=False` 配置不意外开启种植）。
    """
    island_merged = merged.get("island")
    if not isinstance(island_merged, dict) or not isinstance(island_merged.get("farm"), dict):
        return
    farm_merged = island_merged["farm"]
    harvest_path = ["island", "farm", "harvest"]
    planting_path = ["island", "farm", "plantingEnabled"]
    has_harvest = _has_exact_path(migrated_raw, harvest_path)
    has_planting = _has_exact_path(migrated_raw, planting_path)

    if has_harvest and not has_planting:
        linked = bool(_get_exact_path(migrated_raw, harvest_path))
    elif has_planting and not has_harvest:
        linked = bool(_get_exact_path(migrated_raw, planting_path))
    elif has_harvest and has_planting:
        h_val = bool(_get_exact_path(migrated_raw, harvest_path))
        p_val = bool(_get_exact_path(migrated_raw, planting_path))
        if h_val != p_val and previous_config is not None:
            prev_h = _get_exact_path(previous_config, harvest_path)
            prev_p = _get_exact_path(previous_config, planting_path)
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
        linked = bool(farm_merged.get("harvest", True)) and bool(
            farm_merged.get("plantingEnabled", True)
        )

    farm_merged["harvest"] = linked
    farm_merged["plantingEnabled"] = linked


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
                if only_if_present and not _has_exact_path(config, parts):
                    continue
                _set_exact_path(config, parts, copy.deepcopy(field["lockedValue"]))


def normalize_desired_config(
    raw_input: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
    *,
    previous_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """完整归一化管线：52 条旧键通配符迁移 -> 673 项默认树补齐 -> 路径规则、需求优先级与全局调度优先级双向同步。"""
    migrated = apply_legacy_migrations(raw_input, assets, catalog)
    defaults = assets.clone_default_desired_config()
    merged = _merge_with_default_tree(defaults, migrated)

    # 仅保留默认树已知的 12 个顶层命名空间，剔除根级未知残留键
    merged = {k: merged[k] for k in defaults.keys() if k in merged}

    # hero.appointPriority 只保留已知值，去重后补齐剩余默认项
    default_ap = list(defaults["hero"]["appointPriority"])
    cur_ap = merged["hero"].get("appointPriority")
    if isinstance(cur_ap, list):
        valid_ap = _dedup_preserve_order([x for x in cur_ap if x in default_ap])
        for item in default_ap:
            if item not in valid_ap:
                valid_ap.append(item)
        merged["hero"]["appointPriority"] = valid_ap

    # world.cityWar.fleets[*].orders 结构存在时归一 null 城市列表与跟随玩家
    cw_fleets = merged.get("world", {}).get("cityWar", {}).get("fleets", [])
    if isinstance(cw_fleets, list):
        for fleet in cw_fleets:
            if isinstance(fleet, dict) and "orders" in fleet and isinstance(fleet["orders"], list):
                for order in fleet["orders"]:
                    if isinstance(order, dict):
                        if order.get("cityIds") is None:
                            order["cityIds"] = []
                        if order.get("excludeCityIds") is None:
                            order["excludeCityIds"] = []
                        if order.get("followPlayer") is None:
                            order["followPlayer"] = ""

    # 工厂与农田 12 类需求优先级双向同步（清空为 [] 时保持空数组不补回默认）
    _sync_demand_priority(migrated, merged, catalog, previous_config=previous_config)

    # 上层 basic.taskPriorities 与中层 demandPriority 双向槽位原地置换及冲突静默对齐
    reconcile_task_priorities_and_demand_priority(
        merged,
        migrated,
        assets.editors,
        previous_config=previous_config,
    )

    # 农田「自动收割」与「开启种植」绑定联动（收割与补种合并为单任务独立循环，控制台双开关保持同步）
    _sync_farm_harvest_and_planting(migrated, merged, previous_config=previous_config)

    # 声明式锁定字段强兜底（如原子工厂闭环下永久锁定开启的 gain / produce）
    enforce_locked_schema_fields(merged, assets)

    return merged


def _parse_hhmm(val: Any, *, allow_24: bool) -> int:
    if not isinstance(val, str):
        raise ConfigValidationError(f"时间格式必须为 HH:mm 字符串: {val!r}")
    m = _HHMM_RE.fullmatch(val)
    if not m:
        raise ConfigValidationError(f"时间格式必须为 HH:mm: {val!r}")
    hh, mm = int(m.group(1)), int(m.group(2))
    if allow_24 and hh == 24 and mm == 0:
        return 1440
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ConfigValidationError(f"时间数值越界: {val!r}")
    return hh * 60 + mm


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def validate_and_finalize_desired_config(
    config: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """执行后端权威双层校验与跨字段校验：
    - 封闭协议控制流枚举非法值、数值上下界越界、0 分钟托管时间窗等一律抛出 ConfigValidationError；
    - 开放游戏实体 ID 原样保留，未收录于候选词典的引用汇总为 unknownCatalogRefs[] 返回。
    """
    finalized = copy.deepcopy(config)
    unknown_refs: list[dict[str, Any]] = []
    seen_unknowns: set[tuple[str, str, str]] = set()

    def record_unknown(path: str, catalog_key: str, val: Any) -> None:
        key = (path, catalog_key, str(val))
        if key not in seen_unknowns:
            seen_unknowns.add(key)
            unknown_refs.append(
                {"path": path, "catalogKey": catalog_key, "value": val}
            )

    # 1. basic.hostingTime (1440 位分钟掩码归并与全空拦截)、basic.reconnectInterval 与 basic.taskPriorities
    basic = finalized.get("basic", {})
    basic["hostingTime"] = normalize_and_validate_hosting_time(basic.get("hostingTime", ""))
    reconnect_ms = basic.get("reconnectInterval")
    if not _is_finite_number(reconnect_ms) or not (60_000 <= float(reconnect_ms) <= 59_940_000):
        raise ConfigValidationError("basic.reconnectInterval 必须介于 1–999 分钟（60000–59940000 毫秒）")

    raw_task_priorities = basic.get("taskPriorities", {})
    try:
        validate_task_priorities_structure(raw_task_priorities)
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc
    tp_spec = load_task_priorities_spec(assets.editors)
    basic["taskPriorities"] = canonicalize_task_priorities(raw_task_priorities, tp_spec)

    # 2. hero.supply.scanIntervalMinutes（空串恢复 10，否则须为正安全整数）
    supply = finalized.get("hero", {}).get("supply", {})
    raw_scan = supply.get("scanIntervalMinutes", 10)
    if raw_scan in ("", None):
        supply["scanIntervalMinutes"] = 10
    elif isinstance(raw_scan, str) and raw_scan.strip().isdigit():
        parsed_scan = int(raw_scan.strip())
        if parsed_scan <= 0 or parsed_scan > 100_000:
            raise ConfigValidationError("hero.supply.scanIntervalMinutes 必须为正整数")
        supply["scanIntervalMinutes"] = parsed_scan
    elif isinstance(raw_scan, int) and not isinstance(raw_scan, bool) and 1 <= raw_scan <= 100_000:
        supply["scanIntervalMinutes"] = raw_scan
    else:
        raise ConfigValidationError("hero.supply.scanIntervalMinutes 必须为正整数")

    # 3. proxy.fishManager HTTP(S) 线路安全校验（禁止凭据、查询参数与片段）
    fish_mgr = finalized.get("proxy", {}).get("fishManager", {})
    if isinstance(fish_mgr, dict):
        for url_key in ("baseUrl", "fishApiBase"):
            url_val = fish_mgr.get(url_key)
            if url_val is None or url_val == "":
                continue
            if not isinstance(url_val, str):
                raise ConfigValidationError(f"proxy.fishManager.{url_key} 必须为 URL 字符串")
            parsed = urlsplit(url_val)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ConfigValidationError(f"proxy.fishManager.{url_key} 必须使用 http/https 协议")
            if parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ConfigValidationError(
                    f"proxy.fishManager.{url_key} 禁止包含用户名、密码、查询参数或片段"
                )

    # 4. Schema 全量字段级类型、数值范围、封闭枚举与开放实体词典双层检查
    options_map = catalog.get("options", {})
    defaults_tree = assets.schema.get("defaults", {})
    all_fields = [
        f
        for t in assets.schema.get("tabs", [])
        for g in t.get("groups", [])
        for f in g.get("fields", [])
    ]

    for field in all_fields:
        path = str(field["path"])
        if path.startswith("@"):
            continue
        parts = path.split(".")
        val = _get_exact_path(finalized, parts)
        default_val = _get_exact_path(defaults_tree, parts)
        kind = field.get("kind")

        if kind == "switch":
            if not isinstance(val, bool):
                raise ConfigValidationError(f"{path} 必须为布尔值")

        elif kind == "number":
            if val is None:
                if not field.get("nullable"):
                    raise ConfigValidationError(f"{path} 不允许为空 (null)")
                continue
            if not _is_finite_number(val):
                raise ConfigValidationError(f"{path} 必须为有限数字")
            f_min = field.get("min")
            f_max = field.get("max")
            if f_min is not None and float(val) < float(f_min):
                raise ConfigValidationError(f"{path} 不能小于最小值 {f_min}")
            if f_max is not None and float(val) > float(f_max):
                raise ConfigValidationError(f"{path} 不能大于最大值 {f_max}")

        elif kind == "timeRange":
            if not isinstance(val, dict):
                raise ConfigValidationError(f"{path} 必须为 {{start, end}} 时间段对象")
            allow_eod = bool(field.get("endOfDay"))
            st_m = _parse_hhmm(val.get("start"), allow_24=False)
            ed_m = _parse_hhmm(val.get("end"), allow_24=True)
            if allow_eod and ed_m <= st_m:
                raise ConfigValidationError(f"{path} 结束时间必须晚于开始时间")

        elif kind == "time":
            if val != "" and val is not None:
                _parse_hhmm(val, allow_24=False)

        elif kind == "keywordTags":
            if not isinstance(val, str):
                raise ConfigValidationError(f"{path} 必须为关键词字符串")
            tokens = _dedup_preserve_order(
                [tok.strip() for tok in re.split(r"[,\n]+", val) if tok.strip()]
            )
            cleaned_kw = ",".join(tokens)
            if len(cleaned_kw) > 256:
                raise ConfigValidationError(f"{path} 关键词总长度不能超过 256 字符")
            _set_exact_path(finalized, parts, cleaned_kw)

        elif kind in ("radio", "select", "checkbox", "ordered"):
            opt_key = field.get("options")
            static_opts = field.get("staticOptions")
            if not isinstance(opt_key, str) and not isinstance(static_opts, list):
                # 无静态候选绑定（如 mode='tags' 的自由昵称关键词数组）
                if field.get("mode") in ("tags", "multiple") and not isinstance(val, list):
                    raise ConfigValidationError(f"{path} 必须为列表")
                continue

            opt_items = (
                options_map.get(opt_key, [])
                if isinstance(opt_key, str)
                else list(static_opts or [])
            )
            allowed_values = {opt.get("value") for opt in opt_items if isinstance(opt, dict)}
            allowed_str_values = {str(v) for v in allowed_values}
            is_open_entity = (
                kind != "radio"
                and isinstance(opt_key, str)
                and opt_key in OPEN_ENTITY_OPTION_GROUPS
            )

            is_list_field = (
                kind in ("checkbox", "ordered")
                or field.get("mode") in ("multiple", "tags")
                or isinstance(default_val, list)
            )
            if is_list_field:
                if not isinstance(val, list):
                    raise ConfigValidationError(f"{path} 必须为数组")
                for item in val:
                    if not isinstance(item, (str, int)) or isinstance(item, bool):
                        raise ConfigValidationError(f"{path} 包含非法元素类型: {item!r}")
                    in_catalog = (item in allowed_values) or (
                        str(item) in allowed_str_values
                    )
                    if not in_catalog:
                        if is_open_entity:
                            record_unknown(path, opt_key, item)
                        else:
                            raise ConfigValidationError(
                                f"{path} 包含非法枚举项: {item!r}"
                            )
            else:
                if val == default_val or (val is None and field.get("nullable")):
                    continue
                if not isinstance(val, (str, int)) or isinstance(val, bool):
                    raise ConfigValidationError(f"{path} 枚举值类型非法: {val!r}")
                in_catalog = (val in allowed_values) or (
                    str(val) in allowed_str_values
                )
                if not in_catalog:
                    if is_open_entity:
                        record_unknown(path, opt_key, val)
                    else:
                        raise ConfigValidationError(
                            f"{path} 非法枚举值: {val!r}"
                        )

    # 5. 五大子编辑器核心结构、开放扩展字典键与跨字段不变量校验
    # 5.0 作物种子库存字典扩展键、农作物序列与海盗扫荡开放实体检查
    seed_stock = finalized.get("island", {}).get("factory", {}).get("seedStock", {})
    if isinstance(seed_stock, dict):
        known_seeds = {
            str(o.get("value"))
            for o in options_map.get("seedStockItems", [])
            if isinstance(o, dict) and "value" in o
        }
        for seed_key, seed_val in seed_stock.items():
            if not _is_finite_number(seed_val) or not (0 <= float(seed_val) <= 80):
                raise ConfigValidationError(
                    f"island.factory.seedStock.{seed_key} 必须在 0–80 之间"
                )
            if str(seed_key) not in known_seeds:
                record_unknown(
                    f"island.factory.seedStock.{seed_key}",
                    "seedStockItems",
                    str(seed_key),
                )

    crop_settings = finalized.get("island", {}).get("farm", {}).get("cropSettings", [])
    if isinstance(crop_settings, list):
        default_crops = {
            str(c.get("itemId"))
            for c in defaults_tree.get("island", {}).get("farm", {}).get("cropSettings", [])
            if isinstance(c, dict) and "itemId" in c
        }
        known_crop_names = default_crops | {
            str(o.get("value"))
            for o in options_map.get("guildItems", [])
            if isinstance(o, dict) and "value" in o
        } | {
            str(o.get("value"))
            for o in options_map.get("materials", [])
            if isinstance(o, dict) and "value" in o
        }
        for c_idx, c_row in enumerate(crop_settings):
            if not isinstance(c_row, dict) or not str(c_row.get("itemId", "")).strip():
                raise ConfigValidationError(f"island.farm.cropSettings[{c_idx}] 缺少有效 itemId")
            c_stock = c_row.get("stock")
            if c_stock is not None and (
                not _is_finite_number(c_stock) or not (0 <= float(c_stock) <= 400)
            ):
                raise ConfigValidationError(
                    f"island.farm.cropSettings[{c_idx}].stock 必须在 0–400 之间"
                )
            c_id = str(c_row["itemId"]).strip()
            if c_id not in known_crop_names:
                record_unknown(f"island.farm.cropSettings.{c_idx}.itemId", "materials", c_id)

    sweep_types = finalized.get("world", {}).get("pirate", {}).get("sweepTypes", [])
    if isinstance(sweep_types, list):
        known_pirates = {
            str(o.get("value"))
            for o in options_map.get("pirates", [])
            if isinstance(o, dict) and "value" in o
        }
        for s_idx, sw in enumerate(sweep_types):
            if not isinstance(sw, dict) or not str(sw.get("type", "")).strip():
                raise ConfigValidationError(f"world.pirate.sweepTypes[{s_idx}] 缺少有效 type")
            sw_cnt = sw.get("count")
            if sw_cnt is not None and (
                not _is_finite_number(sw_cnt) or not (1 <= float(sw_cnt) <= 999)
            ):
                raise ConfigValidationError(
                    f"world.pirate.sweepTypes[{s_idx}].count 必须在 1–999 之间或为空"
                )
            sw_type = str(sw["type"]).strip()
            if sw_type not in known_pirates:
                record_unknown(f"world.pirate.sweepTypes.{s_idx}.type", "pirates", sw_type)

    # 5.1 英雄补给拼图 (hero.supply.puzzle)
    known_hero_ids = (
        {
            str(o.get("value"))
            for o in options_map.get("heroes", [])
            if isinstance(o, dict) and "value" in o
        }
        | {
            str(o.get("id"))
            for o in options_map.get("heroes", [])
            if isinstance(o, dict) and "id" in o
        }
        | {
            str(h.get("heroId"))
            for h in catalog.get("dynamicSubCatalogs", {})
            .get("formationAndEntities", {})
            .get("heroes", [])
            if isinstance(h, dict) and "heroId" in h
        }
    )
    known_pet_species = {
        str(o.get("value"))
        for o in options_map.get("petSpecies", [])
        if isinstance(o, dict) and "value" in o
    }
    puzzle = supply.get("puzzle", {})
    if isinstance(puzzle, dict):
        r_min = puzzle.get("retainMinLevel", 1)
        r_max = puzzle.get("retainMaxLevel", 8)
        if not _is_finite_number(r_min) or not _is_finite_number(r_max) or int(r_min) > int(r_max):
            raise ConfigValidationError(
                "hero.supply.puzzle.retainMinLevel 不能大于 retainMaxLevel"
            )
        known_attr_ids = {
            int(o.get("value"))
            for o in options_map.get("supplyAttributes", [])
            if isinstance(o, dict) and _is_finite_number(o.get("value"))
        }
        heroes_list = puzzle.get("heroes", [])
        if not isinstance(heroes_list, list):
            raise ConfigValidationError("hero.supply.puzzle.heroes 必须为数组")
        for idx, h in enumerate(heroes_list):
            if not isinstance(h, dict) or not str(h.get("heroId", "")).strip():
                raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}] 缺少有效 heroId")
            hid = str(h["heroId"]).strip()
            if hid not in known_hero_ids:
                record_unknown(f"hero.supply.puzzle.heroes.{idx}.heroId", "heroes", hid)
            attrs = h.get("attributes", [])
            if not isinstance(attrs, list):
                raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}].attributes 必须为数组")
            for aid_val in attrs:
                if not isinstance(aid_val, int) or isinstance(aid_val, bool):
                    raise ConfigValidationError(f"补给属性 ID 必须为整数: {aid_val!r}")
                if aid_val not in known_attr_ids:
                    record_unknown(
                        f"hero.supply.puzzle.heroes.{idx}.attributes",
                        "supplyAttributes",
                        aid_val,
                    )
            thresh = h.get("thresholds", {})
            if not isinstance(thresh, dict):
                raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}].thresholds 必须为对象")
            attr_str_keys = {str(a) for a in attrs}
            for tk, tv in thresh.items():
                if str(tk) not in attr_str_keys:
                    raise ConfigValidationError(
                        f"hero.supply.puzzle.heroes[{idx}].thresholds 包含未勾选属性键: {tk}"
                    )
                if not _is_finite_number(tv) or not (0 <= float(tv) <= 100_000):
                    raise ConfigValidationError(
                        f"hero.supply.puzzle.heroes[{idx}].thresholds[{tk}] 须在 0–100000 之间"
                    )

    # 5.2 队伍阵型 (battle.formationPlans)
    plans = finalized.get("battle", {}).get("formationPlans", [])
    if not isinstance(plans, list) or len(plans) > 10:
        raise ConfigValidationError("battle.formationPlans 必须为不超过 10 套的数组")
    seen_plan_ids: set[str] = set()
    for p_idx, plan in enumerate(plans):
        if not isinstance(plan, dict):
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}] 必须为对象")
        pid = str(plan.get("id", "")).strip()
        pname = str(plan.get("name", ""))
        if not pid or pid in seen_plan_ids:
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}].id 必须非空且唯一")
        seen_plan_ids.add(pid)
        if not pname.strip() or len(pname) > 80:
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}].name 长度须为 1–80 字符")
        fm = plan.get("formation")
        if not isinstance(fm, dict):
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}].formation 必须为对象")
        preset_id = fm.get("presetId")
        if not isinstance(preset_id, int) or isinstance(preset_id, bool) or preset_id <= 0:
            raise ConfigValidationError(f"阵型方案 {pname} 的 presetId 必须为正整数")
        raw_pet_uid = fm.get("petUid")
        if not isinstance(raw_pet_uid, str) or not raw_pet_uid.strip():
            raise ConfigValidationError(f"阵型方案 {pname} 的 petUid 必须为非空字符串")
        pet_uid = raw_pet_uid.strip()
        if pet_uid.startswith("species:"):
            species_name = pet_uid[len("species:") :].strip()
            if not species_name:
                raise ConfigValidationError(f"阵型方案 {pname} 的离线海兽品种名不能为空")
            fm["petUid"] = f"species:{species_name}"
            if species_name not in known_pet_species:
                record_unknown(
                    f"battle.formationPlans.{p_idx}.formation.petUid",
                    "petSpecies",
                    species_name,
                )
        else:
            fm["petUid"] = pet_uid

        hps = fm.get("heroPositions", [])
        if not isinstance(hps, list) or len(hps) == 0 or len(hps) > 5:
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}] 每套须包含 1–5 名英雄")
        seen_h: set[str] = set()
        seen_pos: set[tuple[int, int]] = set()
        for h_idx, hp in enumerate(hps):
            if not isinstance(hp, dict):
                raise ConfigValidationError("heroPositions 元素必须为对象")
            hid = str(hp.get("heroId", "")).strip()
            pos = hp.get("pos", {})
            if not hid or hid in seen_h:
                raise ConfigValidationError(f"阵型方案 {pname} 包含重复或空英雄 ID")
            seen_h.add(hid)
            if hid not in known_hero_ids:
                record_unknown(
                    f"battle.formationPlans.{p_idx}.formation.heroPositions.{h_idx}.heroId",
                    "heroes",
                    hid,
                )
            if not isinstance(pos, dict) or not _is_finite_number(pos.get("x")) or not _is_finite_number(pos.get("y")):
                raise ConfigValidationError(f"阵型方案 {pname} 坐标无效")
            coord = (int(pos["x"]), int(pos["y"]))
            if not (0 <= coord[0] <= 5 and 0 <= coord[1] <= 6):
                raise ConfigValidationError(f"阵型方案 {pname} 棋盘坐标越界: {coord}")
            if coord in seen_pos:
                raise ConfigValidationError(f"阵型方案 {pname} 存在重叠槽位坐标 {coord}")
            seen_pos.add(coord)

    # 5.3 城战三舰队指令 (world.cityWar)
    cw = finalized.get("world", {}).get("cityWar", {})
    if isinstance(cw, dict):
        if cw.get("mapScenarioId") not in (1, 2):
            raise ConfigValidationError("world.cityWar.mapScenarioId 仅允许 1 (S1) 或 2 (S2)")
        scenario_id = int(cw["mapScenarioId"])
        cw_maps = catalog.get("dynamicSubCatalogs", {}).get("cityWar", {}).get("maps", [])
        known_cities_for_map = {
            int(c["id"])
            for m in cw_maps
            if isinstance(m, dict) and m.get("id") == scenario_id
            for c in m.get("cities", [])
            if isinstance(c, dict) and "id" in c
        }
        for f_idx, fleet in enumerate(cw.get("fleets", [])):
            if not isinstance(fleet, dict):
                continue
            if "orders" not in fleet:
                goto_cid = fleet.get("gotoCityId", 0)
                if (
                    isinstance(goto_cid, int)
                    and not isinstance(goto_cid, bool)
                    and goto_cid > 0
                    and known_cities_for_map
                    and goto_cid not in known_cities_for_map
                ):
                    record_unknown(
                        f"world.cityWar.fleets.{f_idx}.gotoCityId",
                        "cities",
                        goto_cid,
                    )
                continue
            orders = fleet["orders"]
            if not isinstance(orders, list):
                raise ConfigValidationError(f"world.cityWar.fleets[{f_idx}].orders 必须为数组")
            for o_idx, order in enumerate(orders):
                if not isinstance(order, dict):
                    raise ConfigValidationError(f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} 必须为对象")
                if order.get("role") not in ("attack", "defend", "assemble"):
                    raise ConfigValidationError(
                        f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} role 非法: {order.get('role')!r}"
                    )
                if order.get("targetMode") not in ("conditions", "cities", "follow"):
                    raise ConfigValidationError(
                        f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} targetMode 非法: {order.get('targetMode')!r}"
                    )
                if "defenderPowerPct" in order:
                    d_pct = order["defenderPowerPct"]
                    if not _is_finite_number(d_pct) or not (5 <= float(d_pct) <= 500):
                        raise ConfigValidationError(
                            f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} defenderPowerPct 须在 5–500 之间"
                        )
                if "minDefenders" in order:
                    m_def = order["minDefenders"]
                    if not _is_finite_number(m_def) or not (1 <= float(m_def) <= 1000):
                        raise ConfigValidationError(
                            f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} minDefenders 须在 1–1000 之间"
                        )
                if "followFleet" in order:
                    f_flt = order["followFleet"]
                    if not isinstance(f_flt, int) or isinstance(f_flt, bool) or f_flt not in (1, 2, 3):
                        raise ConfigValidationError(
                            f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} followFleet 仅允许 1–3"
                        )
                if "minOwnDefenders" in order:
                    m_own = order["minOwnDefenders"]
                    if not _is_finite_number(m_own) or float(m_own) < 0:
                        raise ConfigValidationError(
                            f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} minOwnDefenders 不能为负数"
                        )
                for c_field in ("cityIds", "excludeCityIds"):
                    c_list = order.get(c_field, [])
                    if not isinstance(c_list, list):
                        raise ConfigValidationError(f"城战指令 {c_field} 必须为数组")
                    dedup_cids: list[int] = []
                    for cid in c_list:
                        if not isinstance(cid, int) or isinstance(cid, bool) or cid <= 0:
                            raise ConfigValidationError(f"城战城市 ID 必须为正整数: {cid!r}")
                        if cid not in dedup_cids:
                            dedup_cids.append(cid)
                        if known_cities_for_map and cid not in known_cities_for_map:
                            record_unknown(
                                f"world.cityWar.fleets.{f_idx}.orders.{o_idx}.{c_field}",
                                "cities",
                                cid,
                            )
                    order[c_field] = dedup_cids

    # 5.4 极限试炼分难度词条 (activity.ultraTrial.manual.difficulties)
    ut_manual = finalized.get("activity", {}).get("ultraTrial", {}).get("manual", {})
    if isinstance(ut_manual, dict):
        if "maxAttempts" in ut_manual:
            max_att = ut_manual["maxAttempts"]
            if not _is_finite_number(max_att) or not (0 <= float(max_att) <= 1000):
                raise ConfigValidationError("activity.ultraTrial.manual.maxAttempts 须在 0–1000 之间")
    if isinstance(ut_manual, dict) and "difficulties" in ut_manual:
        diffs = ut_manual["difficulties"]
        if not isinstance(diffs, dict) or any(k not in ("0", "1", "2") for k in diffs.keys()):
            raise ConfigValidationError(
                "activity.ultraTrial.manual.difficulties 仅允许键 '0'、'1'、'2'"
            )
        ut_groups = catalog.get("dynamicSubCatalogs", {}).get("ultraTrial", {}).get("groups", [])
        known_level_ids: set[int] = set()
        known_group_ids: set[int] = set()
        level_to_group: dict[int, int] = {}
        for grp in ut_groups:
            if not isinstance(grp, dict) or not isinstance(grp.get("id"), int):
                continue
            gid = int(grp["id"])
            known_group_ids.add(gid)
            for lv in grp.get("levels", []):
                if isinstance(lv, dict) and isinstance(lv.get("id"), int):
                    lid = int(lv["id"])
                    known_level_ids.add(lid)
                    level_to_group[lid] = gid
        for dk, dplan in diffs.items():
            if not isinstance(dplan, dict):
                raise ConfigValidationError(f"极限试炼难度 {dk} 配置必须为对象")
            if "incremental" in dplan and not isinstance(dplan["incremental"], bool):
                raise ConfigValidationError(f"极限试炼难度 {dk} incremental 必须为布尔值")
            aids = dplan.get("affixIds", [])
            if not isinstance(aids, list):
                raise ConfigValidationError(f"极限试炼难度 {dk} affixIds 必须为数组")
            chosen_groups: set[int] = set()
            dedup_aids: list[int] = []
            for aid_val in aids:
                if not isinstance(aid_val, int) or isinstance(aid_val, bool) or aid_val <= 0:
                    raise ConfigValidationError(f"极限试炼词条 ID 必须为正整数: {aid_val!r}")
                if aid_val not in dedup_aids:
                    dedup_aids.append(aid_val)
                else:
                    continue
                if aid_val in level_to_group:
                    grp_id = level_to_group[aid_val]
                    if grp_id in chosen_groups:
                        raise ConfigValidationError(
                            f"极限试炼难度 {dk} 同一词条组 #{grp_id} 仅允许互斥单选一个星级"
                        )
                    chosen_groups.add(grp_id)
                elif known_level_ids:
                    record_unknown(
                        f"activity.ultraTrial.manual.difficulties.{dk}.affixIds",
                        "ultraTrialAffixes",
                        aid_val,
                    )
            dplan["affixIds"] = dedup_aids

            aprio = dplan.get("affixPriority", [])
            if not isinstance(aprio, list):
                raise ConfigValidationError(f"极限试炼难度 {dk} affixPriority 必须为数组")
            dedup_prio: list[int] = []
            for gid_val in aprio:
                if not isinstance(gid_val, int) or isinstance(gid_val, bool) or gid_val <= 0:
                    raise ConfigValidationError(f"极限试炼词条组 ID 必须为正整数: {gid_val!r}")
                if gid_val not in dedup_prio:
                    dedup_prio.append(gid_val)
                if known_group_ids and gid_val not in known_group_ids:
                    record_unknown(
                        f"activity.ultraTrial.manual.difficulties.{dk}.affixPriority",
                        "ultraTrialGroups",
                        gid_val,
                    )
            dplan["affixPriority"] = dedup_prio

    # 6. 搁浅货轮跨字段校验：固定奖励不可同时在排除列表，且按命中数筛选时有效候选 >= 2
    tl_fleets = finalized.get("world", {}).get("treasureLoot", {}).get("fleets", [])
    if isinstance(tl_fleets, list):
        for f_idx, fleet in enumerate(tl_fleets):
            if not isinstance(fleet, dict):
                continue
            req_reward = fleet.get("requiredReward")
            if isinstance(req_reward, str):
                req_reward = req_reward.strip() or None
                fleet["requiredReward"] = req_reward
            excluded = fleet.get("excludedRewards", [])
            if req_reward and isinstance(excluded, list) and req_reward in excluded:
                raise ConfigValidationError(
                    f"搁浅货轮舰队 {f_idx + 1} 的必选奖励「{req_reward}」不能同时出现在排除奖励中"
                )
            if (
                fleet.get("enabled")
                and fleet.get("filterReward")
                and fleet.get("rewardMatchMode") == "count"
            ):
                selected_rewards = set(fleet.get("rewardFilter", []) or [])
                if req_reward:
                    selected_rewards.add(req_reward)
                if isinstance(excluded, list):
                    selected_rewards -= set(excluded)
                eff_count = len(selected_rewards)
                match_cnt = fleet.get("rewardMatchCount", 2)
                if eff_count < 2 or not _is_finite_number(match_cnt) or not (
                    2 <= int(match_cnt) <= min(20, eff_count)
                ):
                    raise ConfigValidationError(
                        f"搁浅货轮舰队 {f_idx + 1} 启用多奖励数量匹配时至少需 2 项有效候选，且命中数须在 2..min(20, 候选数)"
                    )

    # 7. 周活动自定义目标积分必填校验
    weekly = finalized.get("activity", {}).get("weekly", {})
    if isinstance(weekly, dict) and weekly.get("enabled"):
        for sub_key in ("farming", "pet", "antique", "orders", "equipment", "hero"):
            sub = weekly.get(sub_key)
            if (
                isinstance(sub, dict)
                and sub.get("enabled")
                and sub.get("stopCondition") == "score"
                and sub.get("scoreTarget") == "custom"
                and sub.get("customScore") is None
            ):
                raise ConfigValidationError(
                    f"activity.weekly.{sub_key}.customScore 在自定义积分停止条件下不能为空"
                )

    return finalized, unknown_refs


def collect_unknown_catalog_refs(
    config: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> list[dict[str, Any]]:
    """针对最新热合并词典只读扫描已持久化期望配置中的未收录开放实体引用。"""
    try:
        normalized = normalize_desired_config(config, assets, catalog)
        _, unknown_refs = validate_and_finalize_desired_config(
            normalized, assets, catalog
        )
        return unknown_refs
    except ConfigValidationError:
        return []
