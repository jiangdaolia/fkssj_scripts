"""期望配置各玩法域权威校验器（基础配置、全量 Schema 字段、五大子编辑器与跨字段不变量）。"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from backend.schema.assets import StaticAssetBundle
from backend.schema.catalog_refs import (
    OPEN_ENTITY_OPTION_GROUPS,
    scan_unknown_catalog_refs,
)
from backend.schema.errors import ConfigValidationError
from backend.schema.hosting_time import (
    is_finite_number,
    normalize_and_validate_hosting_time,
    parse_hhmm,
)
from backend.schema.path_utils import dedup_preserve_order, get_path, set_path
from backend.schema.task_priorities import (
    canonicalize_task_priorities,
    load_task_priorities_spec,
    validate_task_priorities_structure,
)


def _validate_basic_domain(finalized: dict[str, Any], assets: StaticAssetBundle) -> None:
    """校验 basic.hostingTime、basic.reconnectInterval 与 basic.taskPriorities。"""
    basic = finalized.get("basic", {})
    basic["hostingTime"] = normalize_and_validate_hosting_time(basic.get("hostingTime", ""))
    reconnect_ms = basic.get("reconnectInterval")
    if not is_finite_number(reconnect_ms) or not (60_000 <= float(reconnect_ms) <= 59_940_000):
        raise ConfigValidationError(
            "basic.reconnectInterval 必须介于 1–999 分钟（60000–59940000 毫秒）"
        )

    raw_task_priorities = basic.get("taskPriorities", {})
    try:
        validate_task_priorities_structure(raw_task_priorities)
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc
    tp_spec = load_task_priorities_spec(assets.editors)
    basic["taskPriorities"] = canonicalize_task_priorities(raw_task_priorities, tp_spec)


def _validate_supply_scan_and_proxy_domain(finalized: dict[str, Any]) -> None:
    """校验 hero.supply.scanIntervalMinutes 与 proxy.fishManager HTTP(S) 安全地址。"""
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

    fish_mgr = finalized.get("proxy", {}).get("fishManager", {})
    if not isinstance(fish_mgr, dict):
        return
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


def _validate_schema_choice_field(
    field: dict[str, Any],
    path: str,
    val: Any,
    default_val: Any,
    options_map: Mapping[str, Any],
) -> None:
    kind = field.get("kind")
    opt_key = field.get("options")
    static_opts = field.get("staticOptions")
    if not isinstance(opt_key, str) and not isinstance(static_opts, list):
        if field.get("mode") in ("tags", "multiple") and not isinstance(val, list):
            raise ConfigValidationError(f"{path} 必须为列表")
        return

    is_open_entity = (
        kind != "radio"
        and isinstance(opt_key, str)
        and opt_key in OPEN_ENTITY_OPTION_GROUPS
    )
    opt_items = (
        options_map.get(opt_key, []) if isinstance(opt_key, str) else list(static_opts or [])
    )
    allowed_values = (
        set() if is_open_entity else {opt.get("value") for opt in opt_items if isinstance(opt, dict)}
    )
    allowed_str_values = {str(v) for v in allowed_values}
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
            if not is_open_entity and item not in allowed_values and str(item) not in allowed_str_values:
                raise ConfigValidationError(f"{path} 包含非法枚举项: {item!r}")
        return

    if val == default_val or (val is None and field.get("nullable")):
        return
    if not isinstance(val, (str, int)) or isinstance(val, bool):
        raise ConfigValidationError(f"{path} 枚举值类型非法: {val!r}")
    if not is_open_entity and val not in allowed_values and str(val) not in allowed_str_values:
        raise ConfigValidationError(f"{path} 非法枚举值: {val!r}")


def _validate_schema_fields(
    finalized: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
) -> None:
    """执行 schema.json 全量字段级类型、数值边界、时间段、关键词与封闭枚举校验。"""
    options_map = catalog.get("options", {})
    defaults_tree = assets.schema.get("defaults", {})
    for tab in assets.schema.get("tabs", []):
        for grp in tab.get("groups", []):
            for field in grp.get("fields", []):
                path = str(field["path"])
                if path.startswith("@"):
                    continue
                parts = path.split(".")
                val = get_path(finalized, parts)
                default_val = get_path(defaults_tree, parts)
                kind = field.get("kind")

                if kind == "switch":
                    if not isinstance(val, bool):
                        raise ConfigValidationError(f"{path} 必须为布尔值")
                elif kind == "number":
                    if val is None:
                        if not field.get("nullable"):
                            raise ConfigValidationError(f"{path} 不允许为空 (null)")
                        continue
                    if not is_finite_number(val):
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
                    st_m = parse_hhmm(val.get("start"), allow_24=False)
                    ed_m = parse_hhmm(val.get("end"), allow_24=True)
                    if bool(field.get("endOfDay")) and ed_m <= st_m:
                        raise ConfigValidationError(f"{path} 结束时间必须晚于开始时间")
                elif kind == "time":
                    if val != "" and val is not None:
                        parse_hhmm(val, allow_24=False)
                elif kind == "keywordTags":
                    if not isinstance(val, str):
                        raise ConfigValidationError(f"{path} 必须为关键词字符串")
                    tokens = dedup_preserve_order(
                        [tok.strip() for tok in re.split(r"[,\n]+", val) if tok.strip()]
                    )
                    cleaned_kw = ",".join(tokens)
                    if len(cleaned_kw) > 256:
                        raise ConfigValidationError(f"{path} 关键词总长度不能超过 256 字符")
                    set_path(finalized, parts, cleaned_kw)
                elif kind in ("radio", "select", "checkbox", "ordered"):
                    _validate_schema_choice_field(field, path, val, default_val, options_map)


def _validate_island_and_pirate_structures(finalized: dict[str, Any]) -> None:
    """校验作物种子库存扩展键、农作物序列与海盗扫荡目标数值边界。"""
    seed_stock = finalized.get("island", {}).get("factory", {}).get("seedStock", {})
    if isinstance(seed_stock, dict):
        for seed_key, seed_val in seed_stock.items():
            if not is_finite_number(seed_val) or not (0 <= float(seed_val) <= 80):
                raise ConfigValidationError(
                    f"island.factory.seedStock.{seed_key} 必须在 0–80 之间"
                )

    crop_settings = finalized.get("island", {}).get("farm", {}).get("cropSettings", [])
    if isinstance(crop_settings, list):
        for c_idx, c_row in enumerate(crop_settings):
            if not isinstance(c_row, dict) or not str(c_row.get("itemId", "")).strip():
                raise ConfigValidationError(f"island.farm.cropSettings[{c_idx}] 缺少有效 itemId")
            c_stock = c_row.get("stock")
            if c_stock is not None and (
                not is_finite_number(c_stock) or not (0 <= float(c_stock) <= 400)
            ):
                raise ConfigValidationError(
                    f"island.farm.cropSettings[{c_idx}].stock 必须在 0–400 之间"
                )

    sweep_types = finalized.get("world", {}).get("pirate", {}).get("sweepTypes", [])
    if isinstance(sweep_types, list):
        for s_idx, sw in enumerate(sweep_types):
            if not isinstance(sw, dict) or not str(sw.get("type", "")).strip():
                raise ConfigValidationError(f"world.pirate.sweepTypes[{s_idx}] 缺少有效 type")
            sw_cnt = sw.get("count")
            if sw_cnt is not None and (
                not is_finite_number(sw_cnt) or not (1 <= float(sw_cnt) <= 999)
            ):
                raise ConfigValidationError(
                    f"world.pirate.sweepTypes[{s_idx}].count 必须在 1–999 之间或为空"
                )


def _validate_hero_supply_puzzle(finalized: dict[str, Any]) -> None:
    """校验英雄补给拼图 (hero.supply.puzzle) 等级下上限与属性阈值一致性。"""
    puzzle = finalized.get("hero", {}).get("supply", {}).get("puzzle", {})
    if not isinstance(puzzle, dict):
        return
    r_min = puzzle.get("retainMinLevel", 1)
    r_max = puzzle.get("retainMaxLevel", 8)
    if not is_finite_number(r_min) or not is_finite_number(r_max) or int(r_min) > int(r_max):
        raise ConfigValidationError("hero.supply.puzzle.retainMinLevel 不能大于 retainMaxLevel")
    heroes_list = puzzle.get("heroes", [])
    if not isinstance(heroes_list, list):
        raise ConfigValidationError("hero.supply.puzzle.heroes 必须为数组")
    for idx, h in enumerate(heroes_list):
        if not isinstance(h, dict) or not str(h.get("heroId", "")).strip():
            raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}] 缺少有效 heroId")
        attrs = h.get("attributes", [])
        if not isinstance(attrs, list):
            raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}].attributes 必须为数组")
        for aid_val in attrs:
            if not isinstance(aid_val, int) or isinstance(aid_val, bool):
                raise ConfigValidationError(f"补给属性 ID 必须为整数: {aid_val!r}")
        thresh = h.get("thresholds", {})
        if not isinstance(thresh, dict):
            raise ConfigValidationError(f"hero.supply.puzzle.heroes[{idx}].thresholds 必须为对象")
        attr_str_keys = {str(a) for a in attrs}
        for tk, tv in thresh.items():
            if str(tk) not in attr_str_keys:
                raise ConfigValidationError(
                    f"hero.supply.puzzle.heroes[{idx}].thresholds 包含未勾选属性键: {tk}"
                )
            if not is_finite_number(tv) or not (0 <= float(tv) <= 100_000):
                raise ConfigValidationError(
                    f"hero.supply.puzzle.heroes[{idx}].thresholds[{tk}] 须在 0–100000 之间"
                )


def _validate_battle_formations(finalized: dict[str, Any]) -> None:
    """校验队伍阵型方案 (battle.formationPlans) 结构、海兽品种前缀与棋盘坐标无重叠。"""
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
        else:
            fm["petUid"] = pet_uid

        hps = fm.get("heroPositions", [])
        if not isinstance(hps, list) or len(hps) == 0 or len(hps) > 5:
            raise ConfigValidationError(f"battle.formationPlans[{p_idx}] 每套须包含 1–5 名英雄")
        seen_h: set[str] = set()
        seen_pos: set[tuple[int, int]] = set()
        for hp in hps:
            if not isinstance(hp, dict):
                raise ConfigValidationError("heroPositions 元素必须为对象")
            hid = str(hp.get("heroId", "")).strip()
            pos = hp.get("pos", {})
            if not hid or hid in seen_h:
                raise ConfigValidationError(f"阵型方案 {pname} 包含重复或空英雄 ID")
            seen_h.add(hid)
            if (
                not isinstance(pos, dict)
                or not is_finite_number(pos.get("x"))
                or not is_finite_number(pos.get("y"))
            ):
                raise ConfigValidationError(f"阵型方案 {pname} 坐标无效")
            coord = (int(pos["x"]), int(pos["y"]))
            if not (0 <= coord[0] <= 5 and 0 <= coord[1] <= 6):
                raise ConfigValidationError(f"阵型方案 {pname} 棋盘坐标越界: {coord}")
            if coord in seen_pos:
                raise ConfigValidationError(f"阵型方案 {pname} 存在重叠槽位坐标 {coord}")
            seen_pos.add(coord)


def _validate_world_city_war(finalized: dict[str, Any]) -> None:
    """校验联盟城战三舰队指令 (world.cityWar) 枚举与范围不变量并去重城市列表。"""
    cw = finalized.get("world", {}).get("cityWar", {})
    if not isinstance(cw, dict):
        return
    if cw.get("mapScenarioId") not in (1, 2):
        raise ConfigValidationError("world.cityWar.mapScenarioId 仅允许 1 (S1) 或 2 (S2)")
    for f_idx, fleet in enumerate(cw.get("fleets", [])):
        if not isinstance(fleet, dict) or "orders" not in fleet:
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
                if not is_finite_number(d_pct) or not (5 <= float(d_pct) <= 500):
                    raise ConfigValidationError(
                        f"城战舰队 {f_idx + 1} 指令 #{o_idx + 1} defenderPowerPct 须在 5–500 之间"
                    )
            if "minDefenders" in order:
                m_def = order["minDefenders"]
                if not is_finite_number(m_def) or not (1 <= float(m_def) <= 1000):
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
                if not is_finite_number(m_own) or float(m_own) < 0:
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
                order[c_field] = dedup_cids


def _validate_ultra_trial(finalized: dict[str, Any], catalog: Mapping[str, Any]) -> None:
    """校验极限试炼分难度词条 (activity.ultraTrial.manual.difficulties) 与同组星级互斥。"""
    ut_manual = finalized.get("activity", {}).get("ultraTrial", {}).get("manual", {})
    if not isinstance(ut_manual, dict):
        return
    if "maxAttempts" in ut_manual:
        max_att = ut_manual["maxAttempts"]
        if not is_finite_number(max_att) or not (0 <= float(max_att) <= 1000):
            raise ConfigValidationError("activity.ultraTrial.manual.maxAttempts 须在 0–1000 之间")
    if "difficulties" not in ut_manual:
        return

    diffs = ut_manual["difficulties"]
    if not isinstance(diffs, dict) or any(k not in ("0", "1", "2") for k in diffs.keys()):
        raise ConfigValidationError(
            "activity.ultraTrial.manual.difficulties 仅允许键 '0'、'1'、'2'"
        )
    ut_groups = catalog.get("dynamicSubCatalogs", {}).get("ultraTrial", {}).get("groups", [])
    level_to_group: dict[int, int] = {}
    for grp in ut_groups:
        if not isinstance(grp, dict) or not isinstance(grp.get("id"), int):
            continue
        gid = int(grp["id"])
        for lv in grp.get("levels", []):
            if isinstance(lv, dict) and isinstance(lv.get("id"), int):
                level_to_group[int(lv["id"])] = gid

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
            if aid_val in dedup_aids:
                continue
            dedup_aids.append(aid_val)
            if aid_val in level_to_group:
                grp_id = level_to_group[aid_val]
                if grp_id in chosen_groups:
                    raise ConfigValidationError(
                        f"极限试炼难度 {dk} 同一词条组 #{grp_id} 仅允许互斥单选一个星级"
                    )
                chosen_groups.add(grp_id)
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
        dplan["affixPriority"] = dedup_prio


def _validate_treasure_loot_and_weekly(finalized: dict[str, Any]) -> None:
    """校验搁浅的货轮跨字段奖励冲突与周活动自定义目标积分必填规则。"""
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
                if (
                    eff_count < 2
                    or not is_finite_number(match_cnt)
                    or not (2 <= int(match_cnt) <= min(20, eff_count))
                ):
                    raise ConfigValidationError(
                        f"搁浅货轮舰队 {f_idx + 1} 启用多奖励数量匹配时至少需 2 项有效候选，且命中数须在 2..min(20, 候选数)"
                    )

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


def validate_and_finalize_desired_config(
    config: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """执行后端权威双层校验与跨字段校验：
    - 封闭协议控制流枚举非法值、数值上下界越界、0 分钟托管时间窗等一律抛出 ConfigValidationError；
    - 开放游戏实体 ID 原样保留，未收录于候选词典的引用统一经零深拷贝只读扫描器汇总为 unknownCatalogRefs[] 返回。
    """
    finalized = copy.deepcopy(config)

    _validate_basic_domain(finalized, assets)
    _validate_supply_scan_and_proxy_domain(finalized)
    _validate_schema_fields(finalized, assets, catalog)
    _validate_island_and_pirate_structures(finalized)
    _validate_hero_supply_puzzle(finalized)
    _validate_battle_formations(finalized)
    _validate_world_city_war(finalized)
    _validate_ultra_trial(finalized, catalog)
    _validate_treasure_loot_and_weekly(finalized)

    unknown_refs = scan_unknown_catalog_refs(finalized, assets, catalog)
    return finalized, unknown_refs


__all__ = [
    "OPEN_ENTITY_OPTION_GROUPS",
    "validate_and_finalize_desired_config",
]
