"""`basic.taskPriorities` 全局调度优先级规范化、默认补位与 `demandPriority` 双向槽位同步引擎（ADR-0012）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

TASK_PRIORITY_TIERS: tuple[str, ...] = ("P0", "P1", "P2", "P3")
_TIER_RANK: dict[str, int] = {tier: idx for idx, tier in enumerate(TASK_PRIORITY_TIERS)}

_FALLBACK_DEFAULT_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "id": "cityWar.core:battle",
        "label": "城战自动出征与宝箱",
        "defaultTier": "P0",
        "defaultOrder": 1,
    },
    {
        "id": "island.cargo",
        "label": "贸易订单",
        "defaultTier": "P1",
        "defaultOrder": 10,
        "demandSource": "trade",
    },
    {
        "id": "guild.order:recruit",
        "label": "联盟募兵",
        "defaultTier": "P1",
        "defaultOrder": 20,
        "demandSource": "guild",
    },
    {
        "id": "island.resident:deliver",
        "label": "居民订单",
        "defaultTier": "P1",
        "defaultOrder": 30,
        "demandSource": "resident",
    },
    {
        "id": "activity.weekOrder:deliver",
        "label": "不差钱商人",
        "defaultTier": "P1",
        "defaultOrder": 40,
        "demandSource": "weekOrder",
    },
    {
        "id": "world.treasureLoot:loot",
        "label": "搁浅的货轮抢船",
        "defaultTier": "P0",
        "defaultOrder": 10,
    },
    {
        "id": "island.farm:replant",
        "label": "农田收割与补种",
        "defaultTier": "P3",
        "defaultOrder": 100,
    },
    {
        "id": "island.factory:produce",
        "label": "生产建筑排产",
        "defaultTier": "P2",
        "defaultOrder": 20,
    },
    {
        "id": "world.radar",
        "label": "联盟情报",
        "defaultTier": "P2",
        "defaultOrder": 30,
    },
    {
        "id": "battle.trial:sweep",
        "label": "试炼副本扫荡",
        "defaultTier": "P3",
        "defaultOrder": 10,
    },
    {
        "id": "welfare.daily:evening_tasks",
        "label": "晚间任务领奖",
        "defaultTier": "P3",
        "defaultOrder": 20,
    },
    {
        "id": "welfare.daily:idle_chest",
        "label": "挂机宝箱领取",
        "defaultTier": "P3",
        "defaultOrder": 30,
    },
    {
        "id": "battle.league:hangup_reward",
        "label": "积分赛挂机奖励",
        "defaultTier": "P3",
        "defaultOrder": 35,
    },
    {
        "id": "battle.arena:sweep",
        "label": "竞技场定时扫荡",
        "defaultTier": "P3",
        "defaultOrder": 36,
    },
    {
        "id": "battle.league:challenge",
        "label": "积分赛自动挑战",
        "defaultTier": "P3",
        "defaultOrder": 36,
    },
    {
        "id": "island.building:facility_bubbles",
        "label": "设施经验气泡",
        "defaultTier": "P3",
        "defaultOrder": 40,
    },
    {
        "id": "welfare.daily:redeem_codes",
        "label": "兑换码自动领取",
        "defaultTier": "P3",
        "defaultOrder": 50,
    },
    {
        "id": "island.museum:explore",
        "label": "博物馆探宝派遣",
        "defaultTier": "P3",
        "defaultOrder": 55,
    },
    {
        "id": "hero.growth:star_up",
        "label": "英雄自动升星",
        "defaultTier": "P3",
        "defaultOrder": 55,
    },
    {
        "id": "hero.recruit:free",
        "label": "英雄免费招募",
        "defaultTier": "P3",
        "defaultOrder": 56,
    },
    {
        "id": "antique.recruit:free",
        "label": "藏品免费搜集",
        "defaultTier": "P3",
        "defaultOrder": 57,
    },
    {
        "id": "antique.core:cultivate",
        "label": "藏品升星与培养",
        "defaultTier": "P3",
        "defaultOrder": 57,
    },
    {
        "id": "island.homeland:workshop",
        "label": "家园工坊合成",
        "defaultTier": "P3",
        "defaultOrder": 58,
    },
    {
        "id": "island.equip:forge",
        "label": "装备厂自动锻造",
        "defaultTier": "P3",
        "defaultOrder": 59,
    },
    {
        "id": "island.pet.breed:breed",
        "label": "海兽培育室自动培育",
        "defaultTier": "P3",
        "defaultOrder": 60,
    },
    {
        "id": "island.floater:scan",
        "label": "漂浮物打捞",
        "defaultTier": "P3",
        "defaultOrder": 60,
    },
    {
        "id": "island.gather.salvage:collect",
        "label": "拾荒主动补采",
        "defaultTier": "P3",
        "defaultOrder": 70,
    },
    {
        "id": "island.gather.fishing:collect",
        "label": "钓鱼主动补采",
        "defaultTier": "P3",
        "defaultOrder": 80,
    },
    {
        "id": "island.gather.diving:collect",
        "label": "潜水主动补采",
        "defaultTier": "P3",
        "defaultOrder": 90,
    },
    {
        "id": "welfare.adShop:claim",
        "label": "广告商店激励广告",
        "defaultTier": "P3",
        "defaultOrder": 110,
    },
    {
        "id": "hero.adRecruit:claim",
        "label": "英雄视频招募",
        "defaultTier": "P3",
        "defaultOrder": 120,
    },
    {
        "id": "antique.adRecruit:claim",
        "label": "藏品视频搜集",
        "defaultTier": "P3",
        "defaultOrder": 130,
    },
    {
        "id": "battle.trial.adSweep:claim",
        "label": "试炼广告扫荡",
        "defaultTier": "P3",
        "defaultOrder": 140,
    },
    {
        "id": "battle.stage.adAfk:claim",
        "label": "闯关挂机 2 小时收益",
        "defaultTier": "P3",
        "defaultOrder": 150,
    },
)

_FALLBACK_BOOTSTRAP_IDS: frozenset[str] = frozenset(
    {
        "island.basic:calibration",
        "island.building:collector",
    }
)

_FALLBACK_COLLAPSED_ALIASES: dict[str, str] = {
    "island.cargo:berth_1": "island.cargo",
    "island.cargo:berth_2": "island.cargo",
    "island.cargo:berth_3": "island.cargo",
}


@dataclass(frozen=True)
class TaskPriorityGroupMeta:
    """单个可排档调度任务分组的静态元数据。"""

    group_id: str
    label: str
    default_tier: str
    default_order: int
    demand_source: str | None = None


@dataclass(frozen=True)
class TaskPrioritiesSpec:
    """从 `editors.json` 加载的全局调度优先级单一真值元数据集。"""

    default_groups: tuple[TaskPriorityGroupMeta, ...]
    bootstrap_task_ids: frozenset[str]
    collapsed_aliases: Mapping[str, str]
    source_to_group: Mapping[str, str]
    group_to_source: Mapping[str, str]
    default_shared_sources: tuple[str, ...]
    label_by_group: Mapping[str, str]
    meta_by_group: Mapping[str, TaskPriorityGroupMeta]


def load_task_priorities_spec(editors_asset: Mapping[str, Any] | None = None) -> TaskPrioritiesSpec:
    """从 `editors.json`（缺失时使用内置规范回退）加载 `basic.taskPriorities` 元数据契约。"""
    entry: Mapping[str, Any] | None = None
    if isinstance(editors_asset, Mapping):
        for item in editors_asset.get("editors", []):
            if isinstance(item, Mapping) and item.get("path") == "basic.taskPriorities":
                entry = item
                break

    raw_groups = (
        entry.get("defaultGroups")
        if entry is not None and isinstance(entry.get("defaultGroups"), list)
        else list(_FALLBACK_DEFAULT_GROUPS)
    )
    groups: list[TaskPriorityGroupMeta] = []
    for raw in raw_groups:
        if not isinstance(raw, Mapping):
            continue
        gid = str(raw.get("id") or "").strip()
        tier = str(raw.get("defaultTier") or "P3").strip()
        if not gid or tier not in _TIER_RANK:
            continue
        ds_raw = raw.get("demandSource")
        ds = str(ds_raw).strip() if isinstance(ds_raw, str) and ds_raw.strip() else None
        groups.append(
            TaskPriorityGroupMeta(
                group_id=gid,
                label=str(raw.get("label") or gid),
                default_tier=tier,
                default_order=int(raw.get("defaultOrder", 100)),
                demand_source=ds,
            )
        )
    groups.sort(key=lambda g: (_TIER_RANK[g.default_tier], g.default_order, g.group_id))

    raw_boot = (
        entry.get("bootstrapTaskIds")
        if entry is not None and isinstance(entry.get("bootstrapTaskIds"), list)
        else list(_FALLBACK_BOOTSTRAP_IDS)
    )
    bootstrap_ids = frozenset(str(x).strip() for x in raw_boot if str(x).strip())

    raw_aliases = (
        entry.get("collapsedTaskAliases")
        if entry is not None and isinstance(entry.get("collapsedTaskAliases"), Mapping)
        else _FALLBACK_COLLAPSED_ALIASES
    )
    aliases = {
        str(k).strip(): str(v).strip()
        for k, v in raw_aliases.items()
        if str(k).strip() and str(v).strip()
    }

    source_to_group: dict[str, str] = {}
    group_to_source: dict[str, str] = {}
    shared_sources: list[str] = []
    for g in groups:
        if g.demand_source:
            source_to_group[g.demand_source] = g.group_id
            group_to_source[g.group_id] = g.demand_source
            shared_sources.append(g.demand_source)

    return TaskPrioritiesSpec(
        default_groups=tuple(groups),
        bootstrap_task_ids=bootstrap_ids,
        collapsed_aliases=aliases,
        source_to_group=source_to_group,
        group_to_source=group_to_source,
        default_shared_sources=tuple(shared_sources),
        label_by_group={g.group_id: g.label for g in groups},
        meta_by_group={g.group_id: g for g in groups},
    )


def validate_task_priorities_structure(raw: Any) -> None:
    """校验 `basic.taskPriorities` 结构合法性（仅允许 {} 或键限于 P0..P3 的字符串数组映射）。"""
    if not isinstance(raw, dict):
        raise ValueError("basic.taskPriorities 必须为对象（默认 {} 或含 P0–P3 键的映射）")
    for k, v in raw.items():
        if not isinstance(k, str) or k not in _TIER_RANK:
            raise ValueError(
                f"basic.taskPriorities 仅允许档位键 P0、P1、P2、P3，发现非法键: {k!r}"
            )
        if not isinstance(v, list):
            raise ValueError(f"basic.taskPriorities.{k} 必须为字符串数组")
        for elem in v:
            if not isinstance(elem, str) or not elem.strip():
                raise ValueError(f"basic.taskPriorities.{k} 仅允许非空字符串任务标识: {elem!r}")


def is_valid_raw_task_priorities_shape(raw: Any) -> bool:
    try:
        validate_task_priorities_structure(raw)
        return True
    except ValueError:
        return False


def canonicalize_task_priorities(
    raw: Any,
    spec: TaskPrioritiesSpec,
) -> dict[str, list[str]]:
    """归一化合法的 `basic.taskPriorities`：
    - 折叠 `island.cargo:berth_1..3` -> `island.cargo`；
    - 剔除 4 项 `bootstrap` 建账任务；
    - 跨 `P0 -> P3` 按首次出现去重；
    - 全空时返回稀疏默认值 `{}`，否则返回规范 4 档映射 `{P0, P1, P2, P3}`。
    """
    if not isinstance(raw, Mapping) or len(raw) == 0:
        return {}
    seen: set[str] = set()
    out: dict[str, list[str]] = {tier: [] for tier in TASK_PRIORITY_TIERS}
    total = 0
    for tier in TASK_PRIORITY_TIERS:
        entries = raw.get(tier)
        if not isinstance(entries, (list, tuple)):
            continue
        for item in entries:
            if not isinstance(item, str):
                continue
            cleaned = item.strip()
            if not cleaned:
                continue
            cleaned = spec.collapsed_aliases.get(cleaned, cleaned)
            if cleaned in spec.bootstrap_task_ids:
                continue
            if cleaned in seen:
                continue
            seen.add(cleaned)
            out[tier].append(cleaned)
            total += 1
    if total == 0:
        return {}
    return out


def resolve_effective_task_priority_tiers(
    raw_tp: Mapping[str, Any] | None,
    spec: TaskPrioritiesSpec,
) -> dict[str, list[str]]:
    """将稀疏 `{}` 或局部自定义映射展开为完整 4 档有序视图（未出现在用户列表中的内置/新增模块自动按默认档位与顺位补位）。"""
    canon = canonicalize_task_priorities(raw_tp, spec)
    tiers: dict[str, list[str]] = {
        tier: list(canon.get(tier, [])) for tier in TASK_PRIORITY_TIERS
    }
    present: set[str] = {gid for lst in tiers.values() for gid in lst}
    for meta in spec.default_groups:
        if meta.group_id not in present:
            tiers[meta.default_tier].append(meta.group_id)
            present.add(meta.group_id)
    return tiers


def _shared_sources_order_from_task_priorities(
    raw_tp: Mapping[str, Any] | None,
    spec: TaskPrioritiesSpec,
) -> list[str]:
    eff = resolve_effective_task_priority_tiers(raw_tp, spec)
    ordered: list[str] = []
    for tier in TASK_PRIORITY_TIERS:
        for gid in eff[tier]:
            src = spec.group_to_source.get(gid)
            if src is not None and src not in ordered:
                ordered.append(src)
    return ordered


def sync_demand_priority_from_task_priorities(
    demand_priority: Sequence[str],
    task_priorities: Mapping[str, Any] | None,
    spec: TaskPrioritiesSpec,
) -> list[str]:
    """仅对 `demandPriority` 中存在的共有活跃消费源执行槽位原地置换（保留未实现源与 `factory` 既有索引）。"""
    result = [str(s) for s in demand_priority]
    tp_source_order = _shared_sources_order_from_task_priorities(task_priorities, spec)
    dp_set = set(result)
    desired_common_order = [s for s in tp_source_order if s in dp_set]
    if len(desired_common_order) <= 1:
        return result

    common_set = set(desired_common_order)
    slot_indices = [idx for idx, src in enumerate(result) if src in common_set]
    for pos, src in zip(slot_indices, desired_common_order):
        result[pos] = src
    return result


def _locate_group(tiers: Mapping[str, list[str]], group_id: str) -> tuple[str, int] | None:
    for tier in TASK_PRIORITY_TIERS:
        lst = tiers[tier]
        if group_id in lst:
            return tier, lst.index(group_id)
    return None


def sync_task_priorities_from_demand_priority(
    current_tp: Mapping[str, Any] | None,
    next_dp: Sequence[str],
    prev_dp: Sequence[str] | None,
    spec: TaskPrioritiesSpec,
) -> dict[str, list[str]]:
    """当单边修改 `demandPriority` 时同步更新 `basic.taskPriorities`：
    - 共有活跃消费源按新顺位原地置换 `(tier, index)` 槽位（含跨大档位换序防倒挂）；
    - 从 `demandPriority` 移除的活跃消费源落入 `P2` 末尾；
    - 重新加回 `demandPriority` 的消费源回归对应顺位（默认 `P1`）而非挤占其他源到 `P2`；
    - 若原为 `{}` 且共有消费源顺序与默认一致且全部在列，则保持稀疏默认值 `{}`。
    """
    canon_cur = canonicalize_task_priorities(current_tp, spec)
    next_shared = [str(s) for s in next_dp if str(s) in spec.source_to_group]
    missing_shared = [s for s in spec.default_shared_sources if s not in set(next_shared)]

    # 若原配置为默认 {} 且共有消费源顺序/成员与默认完全一致，保持稀疏默认 {}
    if not canon_cur and not missing_shared and tuple(next_shared) == spec.default_shared_sources:
        return {}

    # 决定操作底表：空配置从完整默认 4 档起手；已自定义配置尽量保留用户显式槽位结构
    if not canon_cur:
        working = resolve_effective_task_priority_tiers({}, spec)
    else:
        working = {tier: list(canon_cur[tier]) for tier in TASK_PRIORITY_TIERS}
        # 确保所有涉及重排的共有消费源都在 working 中占槽（未出现的补至其默认档位）
        present = {gid for lst in working.values() for gid in lst}
        for src in next_shared:
            gid = spec.source_to_group[src]
            if gid not in present:
                meta = spec.meta_by_group[gid]
                working[meta.default_tier].append(gid)
                present.add(gid)

    prev_shared_set = (
        {str(s) for s in prev_dp if str(s) in spec.source_to_group}
        if prev_dp is not None
        else set(spec.default_shared_sources)
    )

    # 1. 先处理从 demandPriority 移除的消费源 -> 抽离旧槽并移至 P2 末尾（保留 P2 默认产供项在前）
    if missing_shared:
        # 若 P2 中缺少内置默认 P2 任务（如 factory:produce），确保它们位于被降级消费源之前
        all_present = {gid for lst in working.values() for gid in lst}
        for meta in spec.default_groups:
            if meta.default_tier == "P2" and meta.group_id not in all_present:
                working["P2"].append(meta.group_id)
                all_present.add(meta.group_id)
        for src in missing_shared:
            gid = spec.source_to_group[src]
            loc = _locate_group(working, gid)
            if loc is not None:
                working[loc[0]].pop(loc[1])
            working["P2"].append(gid)

    # 2. 处理留在 / 新加回 demandPriority 的共有消费源
    if next_shared:
        # 区分原本已在 demandPriority 中并继续保留的源 vs 刚刚重新加回 demandPriority 的源
        retained_sources = [s for s in next_shared if s in prev_shared_set]
        readded_sources = [s for s in next_shared if s not in prev_shared_set]

        # 对新加回的源：先从旧位置（通常是 P2 末尾）移除，稍后按邻居顺位插回 P1（或目标档位）
        for src in readded_sources:
            gid = spec.source_to_group[src]
            loc = _locate_group(working, gid)
            if loc is not None:
                working[loc[0]].pop(loc[1])

        # 对原有保留源：收集其当前 (tier, idx) 槽位，按优先序排序后原地置换（实现跨档换序槽位交换）
        retained_groups = [spec.source_to_group[s] for s in retained_sources]
        slots: list[tuple[str, int]] = []
        for gid in retained_groups:
            loc = _locate_group(working, gid)
            if loc is not None:
                slots.append(loc)
        slots.sort(key=lambda pair: (_TIER_RANK[pair[0]], pair[1]))
        for (tier, idx), gid in zip(slots, retained_groups):
            working[tier][idx] = gid

        # 将重新加回的源按 next_shared 相对顺位插入（默认归入邻近同源档位或 P1）
        for pos_idx, src in enumerate(next_shared):
            if src not in readded_sources:
                continue
            gid = spec.source_to_group[src]
            # 查找其后继已落位源；若有则插在其前，否则查找前驱已落位源插在其后，均无则入默认档位 P1
            inserted = False
            for after_src in next_shared[pos_idx + 1 :]:
                after_loc = _locate_group(working, spec.source_to_group[after_src])
                if after_loc is not None:
                    working[after_loc[0]].insert(after_loc[1], gid)
                    inserted = True
                    break
            if not inserted:
                for before_src in reversed(next_shared[:pos_idx]):
                    before_loc = _locate_group(working, spec.source_to_group[before_src])
                    if before_loc is not None:
                        working[before_loc[0]].insert(before_loc[1] + 1, gid)
                        inserted = True
                        break
            if not inserted:
                meta = spec.meta_by_group[gid]
                working[meta.default_tier].append(gid)

    return canonicalize_task_priorities(working, spec)


def _has_exact_path(root: Any, parts: Sequence[str]) -> bool:
    cur = root
    for p in parts:
        if isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        else:
            return False
    return True


def _get_exact_path(root: Any, parts: Sequence[str]) -> Any:
    cur = root
    for p in parts:
        if isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        else:
            return None
    return cur


def reconcile_task_priorities_and_demand_priority(
    merged: dict[str, Any],
    raw_source: Mapping[str, Any],
    editors_asset: Mapping[str, Any] | None,
    *,
    previous_config: Mapping[str, Any] | None = None,
) -> None:
    """在 `merged` 上执行 `basic.taskPriorities` 与 `demandPriority` 双向同步及双边冲突上层静默对齐。

    裁决规则（ADR-0012 / #80）：
    - 若 `basic.taskPriorities` 原始形态非法（非 dict / 非法档位键 / 非字符串元素），原样保留供校验器抛 422；
    - 单边改 `basic.taskPriorities`（含从自定义一键清空回 `{}`）：按上层顺序对 `demandPriority` 共有消费源槽位原地置换；
    - 单边改 `demandPriority`：对共有消费源执行 `(tier, index)` 槽位原地置换（含跨档换序防倒挂），移除项落入 `P2` 末尾；
    - 同次保存或外部 JSON / 分享码导入同时提供且发生双边冲突：自动以上层 `basic.taskPriorities` 为准静默对齐 `demandPriority`，绝不 422 阻断。
    """
    spec = load_task_priorities_spec(editors_asset)
    basic = merged.setdefault("basic", {})
    raw_tp_present = _has_exact_path(raw_source, ("basic", "taskPriorities"))
    raw_tp_val = (
        _get_exact_path(raw_source, ("basic", "taskPriorities"))
        if raw_tp_present
        else basic.get("taskPriorities", {})
    )

    if raw_tp_present and raw_tp_val is None:
        basic["taskPriorities"] = {}
        raw_tp_val = {}
    elif not is_valid_raw_task_priorities_shape(raw_tp_val):
        # 保留非法载荷供 validate_and_finalize_desired_config 抛出 422
        basic["taskPriorities"] = copy.deepcopy(raw_tp_val)
        return

    cur_tp = canonicalize_task_priorities(raw_tp_val, spec)
    cur_dp = [str(s) for s in merged["island"]["factory"].get("demandPriority", [])]

    if previous_config is not None:
        prev_tp_raw = _get_exact_path(previous_config, ("basic", "taskPriorities"))
        prev_tp = (
            canonicalize_task_priorities(prev_tp_raw, spec)
            if is_valid_raw_task_priorities_shape(prev_tp_raw)
            else {}
        )
        prev_dp_raw = _get_exact_path(previous_config, ("island", "factory", "demandPriority"))
        prev_dp = [str(s) for s in prev_dp_raw] if isinstance(prev_dp_raw, list) else []

        tp_changed = cur_tp != prev_tp
        dp_changed = cur_dp != prev_dp

        if tp_changed and not dp_changed:
            # Case A: 单边修改 basic.taskPriorities（含一键恢复默认 {}）
            next_dp = sync_demand_priority_from_task_priorities(cur_dp, cur_tp, spec)
            basic["taskPriorities"] = cur_tp
            write_synced_demand_priority(merged, next_dp)
            return

        if dp_changed and not tp_changed:
            # Case B: 单边修改 demandPriority
            next_tp = sync_task_priorities_from_demand_priority(cur_tp, cur_dp, prev_dp, spec)
            basic["taskPriorities"] = next_tp
            write_synced_demand_priority(merged, cur_dp)
            return

        if tp_changed and dp_changed:
            # Case C: 同次保存双边同时变动 -> 若上层非空则上层静默胜出；若上层被清空回 {} 且同时改了 dp 则以新 dp 驱动
            if cur_tp:
                next_dp = sync_demand_priority_from_task_priorities(cur_dp, cur_tp, spec)
                basic["taskPriorities"] = cur_tp
                write_synced_demand_priority(merged, next_dp)
            else:
                next_tp = sync_task_priorities_from_demand_priority({}, cur_dp, prev_dp, spec)
                basic["taskPriorities"] = next_tp
                write_synced_demand_priority(merged, cur_dp)
            return

        # Case D: 均未变化 -> 仍保底一致性（若已有非空上层且与 dp 存在漂移，静默对齐）
        basic["taskPriorities"] = cur_tp
        if cur_tp:
            aligned_dp = sync_demand_priority_from_task_priorities(cur_dp, cur_tp, spec)
            write_synced_demand_priority(merged, aligned_dp)
        return

    # 无 previous_config（外部 JSON / 配置分享码 / 回滚导入）：
    # 1) 若上层 basic.taskPriorities 非空：以上层为准静默对齐 demandPriority（解决所有双边冲突，绝不 422）
    # 2) 若上层缺省或为 {}：保持 {}，但若导入明确携带了与默认不同顺位/缺省共有源的 demandPriority，则同步 taskPriorities
    has_dp_in_raw = _has_exact_path(raw_source, ("island", "factory", "demandPriority")) or (
        _has_exact_path(raw_source, ("island", "farm", "demandPriority"))
    )
    if cur_tp:
        aligned_dp = sync_demand_priority_from_task_priorities(cur_dp, cur_tp, spec)
        basic["taskPriorities"] = cur_tp
        write_synced_demand_priority(merged, aligned_dp)
    elif has_dp_in_raw:
        synced_tp = sync_task_priorities_from_demand_priority({}, cur_dp, None, spec)
        basic["taskPriorities"] = synced_tp
        write_synced_demand_priority(merged, cur_dp)
    else:
        basic["taskPriorities"] = {}


def write_synced_demand_priority(merged: dict[str, Any], next_dp: Sequence[str]) -> None:
    """将同步后的 `demandPriority` 写回工厂与农田两分支，并按集合子集裁剪各自的 `demandSpeedUpSources`。"""
    normalized_dp = [str(s) for s in next_dp]
    priority_set = set(normalized_dp)
    merged["island"]["factory"]["demandPriority"] = list(normalized_dp)
    merged["island"]["farm"]["demandPriority"] = list(normalized_dp)
    for branch_key in ("factory", "farm"):
        cur_speed = merged["island"][branch_key].get("demandSpeedUpSources", [])
        if isinstance(cur_speed, list):
            merged["island"][branch_key]["demandSpeedUpSources"] = list(
                dict.fromkeys(str(s) for s in cur_speed if str(s) in priority_set)
            )
        else:
            merged["island"][branch_key]["demandSpeedUpSources"] = []


def format_task_priorities_summary(
    val: Any,
    editors_asset: Mapping[str, Any] | None = None,
) -> str:
    """将 `basic.taskPriorities` 格式化为分享码差异预览可读摘要。"""
    if not isinstance(val, Mapping) or len(val) == 0:
        return "默认（按模块默认档位与顺位）"
    spec = load_task_priorities_spec(editors_asset)
    parts: list[str] = []
    for tier in TASK_PRIORITY_TIERS:
        items = val.get(tier)
        if isinstance(items, list) and items:
            labels = [spec.label_by_group.get(str(x), str(x)) for x in items]
            if len(labels) > 4:
                text = f"{'、'.join(labels[:3])} 等 {len(labels)} 项"
            else:
                text = "、".join(labels)
            parts.append(f"{tier}: {text}")
    return " | ".join(parts) if parts else "默认（按模块默认档位与顺位）"


__all__ = [
    "TASK_PRIORITY_TIERS",
    "TaskPrioritiesSpec",
    "TaskPriorityGroupMeta",
    "canonicalize_task_priorities",
    "format_task_priorities_summary",
    "is_valid_raw_task_priorities_shape",
    "load_task_priorities_spec",
    "reconcile_task_priorities_and_demand_priority",
    "resolve_effective_task_priority_tiers",
    "sync_demand_priority_from_task_priorities",
    "sync_task_priorities_from_demand_priority",
    "validate_task_priorities_structure",
    "write_synced_demand_priority",
]
