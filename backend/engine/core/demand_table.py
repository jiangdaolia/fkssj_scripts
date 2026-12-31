"""纯被动模块需求表（`ModuleDemandTable`）与按表礼让/优先级抵扣纯领域核心（ADR-0027 / Spec #202）。

职责边界：
- 纯内存、零 SQLite、零视觉、零 IO、零调度器耦合；不触发任何阻塞等待、自动唤醒或跨模块提权。
- 统一「总需量」单向数据流：每个模块或调度任务在物资不足时覆盖登记自身所需的物资名称与总需量
  （仅保留正整数；为空或全 <= 0 时自动删行）。
- 优先级排序唯一以期望配置 `demandPriority` 为准；对独立 `farm` 来源行，若 `demandPriority`
  未显式包含 `"farm"`，自动插入 `"factory"` 之前（无 `"factory"` 则置于常规消费源之后）；
  未在列表中的来源统一落入末尾。
- 提供纯函数只读查询：
  1. `compute_higher_priority_forbidden_items`：沿配方表递归展开严格更高优先级有效需求行的
     物品自身 + 上游制作材料（`crafted`，含选种厂作物种子）+ 上游农作物（`crop`），严格排除
     7 类基础原料（`gatherable`）与赛季受限原种（`restricted_raw`）。
  2. `compute_priority_deducted_demands`：按优先级从高到低逐行抵扣实测 `stock + in_progress`
     并支持自顶向下多级配方展开，避免对已在产父配方重复扣减原料，供工厂与农田规划器直接复用。
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from backend.engine.recipe_dag import (
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RESTRICTED_RAW_MATERIALS,
    RecipeNode,
)

if TYPE_CHECKING:
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.safety_runtime import EpochDegradationRegistry
    from backend.engine.scheduling_projector import SchedulingProjection

FARM_DEMAND_SOURCE = "farm"
FACTORY_DEMAND_SOURCE = "factory"
SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY = "_scheduler_paused_task_ids"
_SEED_FACTORY_OFFICIAL_NAME = "选种厂"


def _disabled_demand_sources_from_projection(
    projection: SchedulingProjection,
) -> set[str]:
    """从 `SchedulingProjection` 统一解析所有开关关闭的需求源（含已移出 `demandPriority` 后关闭开关的来源）。"""
    disabled: set[str] = set()
    for ds, reason in projection.dropped_demand_sources:
        if reason == "switch_disabled":
            clean_ds = str(ds or "").strip()
            if clean_ds:
                disabled.add(clean_ds)
    for raw_ds in getattr(projection, "disabled_demand_sources", ()):
        clean_ds = str(raw_ds or "").strip()
        if clean_ds:
            disabled.add(clean_ds)
    connected = set(projection.connected_modules)
    if (not connected or "island.cargo" in connected) and not projection.trade.enabled:
        disabled.add("trade")
    if (not connected or "island.resident" in connected) and not projection.resident.enabled:
        disabled.add("resident")
    if (not connected or "guild.order" in connected) and not projection.guild_recruitment.enabled:
        disabled.add("guild")
    if (
        (not connected or "activity.weekOrder" in connected)
        and getattr(projection, "week_order_enabled", None) is False
    ):
        disabled.add("weekOrder")
    if (not connected or "island.farm" in connected) and not (
        projection.farm.enabled and projection.farm.planting_enabled
    ):
        disabled.add(FARM_DEMAND_SOURCE)
    if (not connected or "island.factory" in connected) and not projection.factory.enabled:
        disabled.add(FACTORY_DEMAND_SOURCE)
    return disabled


def _clean_positive_demands(raw: Mapping[str, int] | None) -> dict[str, int]:
    """清洗需求映射：仅保留非空品名且值为正整数的条目，显式拒绝布尔值。"""
    if not raw:
        return {}
    cleaned: dict[str, int] = {}
    for raw_item, raw_qty in raw.items():
        if isinstance(raw_qty, bool):
            raise ValueError(f"物资 {raw_item!r} 的需求数量不能为布尔值: {raw_qty!r}")
        item = str(raw_item or "").strip()
        if not item:
            continue
        qty = int(raw_qty)
        if qty > 0:
            cleaned[item] = qty
    return cleaned


def resolve_effective_demand_priority(
    demand_priority: Sequence[str] = (),
) -> tuple[str, ...]:
    """根据 `demandPriority` 计算规范有效顺位（自动安放未显式声明的 `farm` 来源）。"""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_src in demand_priority:
        src = str(raw_src or "").strip()
        if not src or src in seen:
            continue
        seen.add(src)
        ordered.append(src)

    if FARM_DEMAND_SOURCE not in seen:
        if FACTORY_DEMAND_SOURCE in ordered:
            factory_idx = ordered.index(FACTORY_DEMAND_SOURCE)
            ordered.insert(factory_idx, FARM_DEMAND_SOURCE)
        else:
            ordered.append(FARM_DEMAND_SOURCE)
    return tuple(ordered)


def resolve_demand_source_rank(
    demand_source: str | None,
    demand_priority: Sequence[str] = (),
) -> int:
    """返回指定 `demand_source` 在规范优先级顺位中的 0-based 排名（未列来源落入末尾）。"""
    effective = resolve_effective_demand_priority(demand_priority)
    clean_ds = str(demand_source or "").strip()
    if clean_ds and clean_ds in effective:
        return effective.index(clean_ds)
    return len(effective)


@dataclass(frozen=True)
class DemandTableEntry:
    """模块需求表内的单条只读来源记录。"""

    source_id: str
    demand_source: str
    module_id: str
    demands: Mapping[str, int]
    updated_seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.demands, MappingProxyType):
            object.__setattr__(self, "demands", MappingProxyType(dict(self.demands)))


@dataclass(frozen=True)
class OrderedDemandRow:
    """经禁用/暂停/降级过滤并按 `demandPriority` 排序后的活跃只读需求行。"""

    source_id: str
    demand_source: str
    module_id: str
    priority_rank: int
    demands: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.demands, MappingProxyType):
            object.__setattr__(self, "demands", MappingProxyType(dict(self.demands)))


class ModuleDemandTable:
    """会话内纯被动模块需求表（仅存于内存，不写 SQLite，零调度副作用）。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry | None = None,
        epoch: str | None = None,
        day_key: str | None = None,
    ) -> None:
        self._registry: ModuleRegistry | None = registry
        self._epoch: str | None = str(epoch).strip() if epoch else None
        self._day_key: str | None = str(day_key).strip() if day_key else None
        self._entries: dict[str, DemandTableEntry] = {}
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    @property
    def epoch(self) -> str | None:
        return self._epoch

    @property
    def day_key(self) -> str | None:
        return self._day_key

    def bind_registry(self, registry: ModuleRegistry | None) -> None:
        self._registry = registry

    def ensure_epoch(self, epoch: str | None) -> bool:
        """校验会话代际；若发生 epoch 切换则整表清零并返回 True。"""
        clean = str(epoch or "").strip()
        if not clean:
            return False
        if self._epoch is not None and self._epoch != clean:
            self._epoch = clean
            self.clear_all()
            return True
        self._epoch = clean
        return False

    def ensure_day_key(self, day_key: str | None) -> bool:
        """校验 `Asia/Shanghai` 自然日键；跨 0 点切日时整表清零并返回 True。"""
        clean = str(day_key or "").strip()
        if not clean:
            return False
        if self._day_key is not None and self._day_key != clean:
            self._day_key = clean
            self.clear_all()
            return True
        self._day_key = clean
        return False

    def _resolve_source_metadata(
        self,
        source_id: str,
        *,
        demand_source: str | None,
        module_id: str | None,
    ) -> tuple[str, str]:
        resolved_ds = str(demand_source or "").strip()
        resolved_mod = str(module_id or "").strip()

        if self._registry is not None:
            tdesc = self._registry.get_task(source_id)
            if tdesc is not None:
                if not resolved_ds and tdesc.demand_source:
                    resolved_ds = str(tdesc.demand_source).strip()
                if not resolved_mod:
                    mod = self._registry.module_for_task(source_id)
                    if mod is not None:
                        resolved_mod = str(mod.descriptor.module_id).strip()
            else:
                mod = self._registry.get(source_id)
                if mod is not None:
                    if not resolved_ds and mod.descriptor.demand_source:
                        resolved_ds = str(mod.descriptor.demand_source).strip()
                    if not resolved_mod:
                        resolved_mod = str(mod.descriptor.module_id).strip()

        existing = self._entries.get(source_id)
        if not resolved_ds and existing is not None:
            resolved_ds = existing.demand_source
        if not resolved_mod and existing is not None:
            resolved_mod = existing.module_id

        if not resolved_mod:
            resolved_mod = source_id.split(":", 1)[0].strip() or source_id
        if not resolved_ds:
            resolved_ds = source_id
        return resolved_ds, resolved_mod

    def set_demands(
        self,
        source_id: str,
        demands: Mapping[str, int],
        *,
        demand_source: str | None = None,
        module_id: str | None = None,
    ) -> bool:
        """覆盖登记单个来源的物资总需量；若清洗后为空则自动删除该行。"""
        clean_id = str(source_id or "").strip()
        if not clean_id:
            raise ValueError("source_id 不能为空")
        cleaned = _clean_positive_demands(demands)
        if not cleaned:
            return self.clear_source(clean_id)

        resolved_ds, resolved_mod = self._resolve_source_metadata(
            clean_id,
            demand_source=demand_source,
            module_id=module_id,
        )
        self._seq += 1
        self._entries[clean_id] = DemandTableEntry(
            source_id=clean_id,
            demand_source=resolved_ds,
            module_id=resolved_mod,
            demands=cleaned,
            updated_seq=self._seq,
        )
        return True

    def clear_source(self, source_id: str) -> bool:
        """删除单个规范来源行，返回该行此前是否存在。"""
        clean_id = str(source_id or "").strip()
        if not clean_id:
            return False
        return self._entries.pop(clean_id, None) is not None

    def clear_sources(self, source_ids: Iterable[str]) -> tuple[str, ...]:
        """批量删除多个来源行，返回实际被清除的 source_id 有序元组。"""
        removed: list[str] = []
        for raw_id in source_ids:
            clean_id = str(raw_id or "").strip()
            if clean_id and self._entries.pop(clean_id, None) is not None:
                removed.append(clean_id)
        return tuple(removed)

    def clear_module(self, module_id: str) -> tuple[str, ...]:
        """清除归属指定模块的全部行（匹配 `module_id`、精确 `source_id`、`module_id:*` 及注册表下属任务）。"""
        clean_mod = str(module_id or "").strip()
        if not clean_mod:
            return ()
        registry_task_ids: set[str] = set()
        if self._registry is not None:
            for tdesc in self._registry.tasks_for_module(clean_mod):
                registry_task_ids.add(tdesc.task_id)

        prefix = f"{clean_mod}:"
        to_remove = [
            sid
            for sid, entry in self._entries.items()
            if entry.module_id == clean_mod
            or sid == clean_mod
            or sid.startswith(prefix)
            or sid in registry_task_ids
        ]
        for sid in to_remove:
            self._entries.pop(sid, None)
        return tuple(sorted(to_remove))

    def clear_demand_source(self, demand_source: str) -> tuple[str, ...]:
        """清除所有归属指定逻辑需求源（如 `trade` / `guild` / `resident` / `farm`）的行。"""
        clean_ds = str(demand_source or "").strip()
        if not clean_ds:
            return ()
        to_remove = [
            sid
            for sid, entry in self._entries.items()
            if entry.demand_source == clean_ds
        ]
        for sid in to_remove:
            self._entries.pop(sid, None)
        return tuple(sorted(to_remove))

    def clear_all(self) -> int:
        """整表清零（跨自然日 0 点、人工退让恢复或重启会话），返回清除的行数。"""
        count = len(self._entries)
        self._entries.clear()
        return count

    # ------------------------------------------------------------------
    # 只读查询、投影剪枝、活跃排序视图与快照导出
    # ------------------------------------------------------------------

    def has_source(self, source_id: str) -> bool:
        return str(source_id or "").strip() in self._entries

    def get_entry(self, source_id: str) -> DemandTableEntry | None:
        return self._entries.get(str(source_id or "").strip())

    def get_demands(self, source_id: str) -> dict[str, int]:
        entry = self._entries.get(str(source_id or "").strip())
        return dict(entry.demands) if entry is not None else {}

    def prune_for_projection(self, projection: SchedulingProjection | None) -> tuple[str, ...]:
        """根据最新配置投影立即清除已被开关关闭的需求源对应行。"""
        if projection is None:
            return ()
        removed: list[str] = []
        for ds in sorted(_disabled_demand_sources_from_projection(projection)):
            removed.extend(self.clear_demand_source(ds))
        return tuple(sorted(set(removed)))

    def rank_for_source(
        self,
        demand_source: str | None,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: SchedulingProjection | None = None,
    ) -> int:
        raw_priority: Sequence[str]
        if demand_priority is not None:
            raw_priority = demand_priority
        elif projection is not None:
            raw_priority = projection.factory.active_demand_priority
        else:
            raw_priority = ()
        return resolve_demand_source_rank(demand_source, raw_priority)

    def active_rows(
        self,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: SchedulingProjection | None = None,
        disabled_module_ids: Collection[str] = (),
        enabled_module_ids: Collection[str] | None = None,
        disabled_demand_sources: Collection[str] = (),
        paused_task_ids: Collection[str] = (),
        degraded_task_ids: Collection[str] = (),
        degradation: EpochDegradationRegistry | None = None,
        registry: ModuleRegistry | None = None,
    ) -> tuple[OrderedDemandRow, ...]:
        """生成按 `demandPriority` 排序且已自动排除禁用/暂停/降级来源的活跃只读视图。"""
        raw_priority: Sequence[str]
        if demand_priority is not None:
            raw_priority = demand_priority
        elif projection is not None:
            raw_priority = projection.factory.active_demand_priority
        else:
            raw_priority = ()

        effective_priority = resolve_effective_demand_priority(raw_priority)
        rank_lookup = {ds: idx for idx, ds in enumerate(effective_priority)}
        tail_rank = len(effective_priority)

        disabled_mods = {str(m).strip() for m in disabled_module_ids if str(m).strip()}
        enabled_mods = (
            {str(m).strip() for m in enabled_module_ids if str(m).strip()}
            if enabled_module_ids is not None
            else None
        )
        disabled_ds = {str(s).strip() for s in disabled_demand_sources if str(s).strip()}
        if projection is not None:
            disabled_ds.update(_disabled_demand_sources_from_projection(projection))

        paused_set = {str(p).strip() for p in paused_task_ids if str(p).strip()}
        degraded_set = {str(d).strip() for d in degraded_task_ids if str(d).strip()}
        eff_registry = registry if registry is not None else self._registry

        rows: list[OrderedDemandRow] = []
        for entry in self._entries.values():
            if not entry.demands:
                continue
            if entry.module_id in disabled_mods or entry.source_id in disabled_mods:
                continue
            if enabled_mods is not None and (
                entry.module_id not in enabled_mods and entry.source_id not in enabled_mods
            ):
                continue
            if entry.demand_source in disabled_ds:
                continue
            if entry.source_id in paused_set or entry.module_id in paused_set:
                continue
            if entry.source_id in degraded_set or entry.module_id in degraded_set:
                continue
            if eff_registry is not None and (paused_set or degraded_set):
                tdesc = eff_registry.get_task(entry.source_id)
                if tdesc is not None and tdesc.priority_group:
                    if tdesc.priority_group in paused_set or tdesc.priority_group in degraded_set:
                        continue
            if degradation is not None and (
                degradation.is_task_degraded(entry.source_id)
                or degradation.is_module_degraded(entry.module_id)
                or degradation.is_module_degraded(entry.source_id)
            ):
                continue

            rank = rank_lookup.get(entry.demand_source, tail_rank)
            rows.append(
                OrderedDemandRow(
                    source_id=entry.source_id,
                    demand_source=entry.demand_source,
                    module_id=entry.module_id,
                    priority_rank=rank,
                    demands=entry.demands,
                )
            )

        rows.sort(key=lambda r: (r.priority_rank, r.source_id))
        return tuple(rows)

    def to_snapshot(
        self,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: SchedulingProjection | None = None,
        disabled_module_ids: Collection[str] = (),
        enabled_module_ids: Collection[str] | None = None,
        disabled_demand_sources: Collection[str] = (),
        paused_task_ids: Collection[str] = (),
        degraded_task_ids: Collection[str] = (),
        degradation: EpochDegradationRegistry | None = None,
        registry: ModuleRegistry | None = None,
    ) -> list[dict[str, Any]]:
        """导出按优先级顺序排列的只读快照载荷（供 `evt-state.scheduler` 推盘）。"""
        rows = self.active_rows(
            demand_priority=demand_priority,
            projection=projection,
            disabled_module_ids=disabled_module_ids,
            enabled_module_ids=enabled_module_ids,
            disabled_demand_sources=disabled_demand_sources,
            paused_task_ids=paused_task_ids,
            degraded_task_ids=degraded_task_ids,
            degradation=degradation,
            registry=registry,
        )
        return [
            {
                "sourceId": row.source_id,
                "demandSource": row.demand_source,
                "moduleId": row.module_id,
                "priorityRank": row.priority_rank,
                "demands": dict(row.demands),
            }
            for row in rows
        ]


# ===========================================================================
# 纯函数按表礼让查询与按优先级逐行抵扣/多级配方展开（零 IO、零调度器耦合）
# ===========================================================================


def _is_raw_non_forbidden_item(
    item: str,
    recipes: Mapping[str, RecipeNode],
) -> bool:
    """判断物品是否属于严禁纳入按表礼让禁耗集合的底层基础原料或赛季受限原种。"""
    if item in GATHERABLE_RAW_MATERIALS or item in RESTRICTED_RAW_MATERIALS:
        return True
    node = recipes.get(item)
    if node is not None and node.category in ("gatherable", "restricted_raw"):
        return True
    return False


def compute_higher_priority_forbidden_items(
    ordered_rows: Sequence[OrderedDemandRow],
    caller_rank: int,
    *,
    caller_source_id: str | None = None,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> frozenset[str]:
    """计算严格高于 `caller_rank` 的有效需求行所对应的按表礼让禁耗品集合。

    规则：
    - 仅纳入 `row.priority_rank < caller_rank` 且非调用方自身的活跃需求行；
    - 沿 `recipes` 递归展开为「物品自身 + 上游制作材料（`crafted`，含选种厂作物种子）+ 上游农作物（`crop`）」；
    - 严格排除 7 类基础原料（`gatherable`）与赛季受限原种（`restricted_raw`），即使被直接登记也绝不入选。
    """
    clean_caller_id = str(caller_source_id or "").strip() or None
    target_rank = int(caller_rank)
    forbidden: set[str] = set()
    visited: set[str] = set()

    def _expand_item(raw_item: str) -> None:
        item = str(raw_item or "").strip()
        if not item or item in visited:
            return
        visited.add(item)
        if _is_raw_non_forbidden_item(item, recipes):
            return
        node = recipes.get(item)
        if node is None:
            # 未在配方表登记的非底层物品：保留物品自身供调用方礼让
            forbidden.add(item)
            return
        if node.category in ("crafted", "crop"):
            forbidden.add(item)
            for child_name, _qty in node.ingredients:
                _expand_item(child_name)

    for row in ordered_rows:
        if row.priority_rank >= target_rank:
            continue
        if clean_caller_id is not None and row.source_id == clean_caller_id:
            continue
        for item_name, qty in row.demands.items():
            if int(qty) > 0:
                _expand_item(item_name)

    return frozenset(forbidden)


def _compute_recipe_depth(
    item: str,
    recipes: Mapping[str, RecipeNode],
    memo: dict[str, int],
    visiting: set[str],
) -> int:
    if item in memo:
        return memo[item]
    if item in visiting:
        return 0
    node = recipes.get(item)
    if node is None or not node.ingredients:
        memo[item] = 0
        return 0
    visiting.add(item)
    depth = 1 + max(
        _compute_recipe_depth(child, recipes, memo, visiting)
        for child, _qty in node.ingredients
    )
    visiting.remove(item)
    memo[item] = depth
    return depth


@dataclass(frozen=True)
class RowDeductedDemand:
    """单条活跃需求行经实测库存与在产抵扣及配方展开后的净需明细。"""

    source_id: str
    demand_source: str
    module_id: str
    priority_rank: int
    direct_demands: Mapping[str, int]
    direct_net_demands: Mapping[str, int]
    crafted_net_demands: Mapping[str, int]
    crop_net_demands: Mapping[str, int]

    def __post_init__(self) -> None:
        for attr in (
            "direct_demands",
            "direct_net_demands",
            "crafted_net_demands",
            "crop_net_demands",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                object.__setattr__(self, attr, MappingProxyType(dict(val)))


@dataclass(frozen=True)
class PriorityDeductedDemandPlan:
    """按 `demandPriority` 逐行抵扣实测库存与在产并自顶向下展开配方后的纯领域规划结果。"""

    ordered_rows: tuple[OrderedDemandRow, ...]
    row_results: tuple[RowDeductedDemand, ...]
    direct_net_demands: Mapping[str, int]
    crafted_net_demands: Mapping[str, int]
    crafted_by_building: Mapping[str, Mapping[str, int]]
    crop_net_demands: Mapping[str, int]
    crop_plots_needed: Mapping[str, int]
    item_best_priority_rank: Mapping[str, int]
    item_sources: Mapping[str, tuple[str, ...]]
    remaining_available: Mapping[str, int]
    gatherable_needed: Mapping[str, int] = field(default_factory=dict)
    restricted_raw_needed: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in (
            "direct_net_demands",
            "crafted_net_demands",
            "crop_net_demands",
            "crop_plots_needed",
            "item_best_priority_rank",
            "item_sources",
            "remaining_available",
            "gatherable_needed",
            "restricted_raw_needed",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                object.__setattr__(self, attr, MappingProxyType(dict(val)))
        if not isinstance(self.crafted_by_building, MappingProxyType):
            frozen_bldg = {
                bldg: MappingProxyType(dict(items))
                for bldg, items in self.crafted_by_building.items()
            }
            object.__setattr__(self, "crafted_by_building", MappingProxyType(frozen_bldg))


def compute_priority_deducted_demands(
    ordered_rows: Sequence[OrderedDemandRow],
    *,
    stock: Mapping[str, int] | None = None,
    in_progress: Mapping[str, int] | None = None,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    expand_recipes: bool = True,
    expand_crop_to_seed: bool = True,
    crop_yield_per_plot: int | None = None,
) -> PriorityDeductedDemandPlan:
    """按优先级从高到低逐行抵扣实测 `stock + in_progress` 并自顶向下展开多级配方。

    不变量：
    - 严格按 `priority_rank` 升序逐行消费共享可用池 `stock + in_progress`；
    - 单行内部按配方深度由高到低（父先于子）展开，仅按父产物净需量折算子原料，绝不对已在产
      或已有库存覆盖的父产物重复扣减子原料；
    - 跨行同类农作物按累计净需量折算增量地块数，避免把同块地余产重复计入多颗种子。
    """
    sorted_rows = tuple(sorted(ordered_rows, key=lambda r: (r.priority_rank, r.source_id)))

    remaining_avail: dict[str, int] = {}
    for src_map in (stock or {}, in_progress or {}):
        for raw_item, raw_qty in src_map.items():
            item = str(raw_item or "").strip()
            if not item:
                continue
            qty = max(0, int(raw_qty))
            if qty > 0:
                remaining_avail[item] = remaining_avail.get(item, 0) + qty

    depth_memo: dict[str, int] = {}
    for item_name in recipes:
        _compute_recipe_depth(item_name, recipes, depth_memo, set())

    total_direct_net: dict[str, int] = {}
    total_crafted_net: dict[str, int] = {}
    total_crafted_by_building: dict[str, dict[str, int]] = {}
    total_crop_net: dict[str, int] = {}
    total_gatherable: dict[str, int] = {}
    total_restricted_raw: dict[str, int] = {}

    item_best_rank: dict[str, int] = {}
    item_sources_acc: dict[str, list[str]] = {}
    cumulative_net_by_item: dict[str, int] = {}
    cumulative_batches_by_item: dict[str, int] = {}
    row_results: list[RowDeductedDemand] = []

    def _record_item_attribution(item: str, rank: int, source_id: str) -> None:
        prev_rank = item_best_rank.get(item)
        if prev_rank is None or rank < prev_rank:
            item_best_rank[item] = rank
        srcs = item_sources_acc.setdefault(item, [])
        if source_id not in srcs:
            srcs.append(source_id)

    def _resolve_batch_yield(node: RecipeNode) -> int:
        if node.category == "crop" and crop_yield_per_plot is not None and crop_yield_per_plot > 0:
            return int(crop_yield_per_plot)
        return max(1, int(node.yield_per_batch))

    for row in sorted_rows:
        direct_gross: dict[str, int] = {
            str(k).strip(): int(v)
            for k, v in row.demands.items()
            if str(k).strip() and int(v) > 0
        }
        derived_gross: dict[str, int] = {}
        pending_items: set[str] = set(direct_gross.keys())
        processed_items: set[str] = set()

        row_direct_net: dict[str, int] = {}
        row_crafted_net: dict[str, int] = {}
        row_crop_net: dict[str, int] = {}

        while pending_items:
            # 始终选取深度最大的未处理物品（父配方严格先于子原料处理）
            next_item = max(
                pending_items,
                key=lambda it: (depth_memo.get(it, 0), it),
            )
            pending_items.remove(next_item)
            processed_items.add(next_item)

            d_gross = direct_gross.get(next_item, 0)
            c_gross = derived_gross.get(next_item, 0)
            total_gross = d_gross + c_gross
            if total_gross <= 0:
                continue

            avail = remaining_avail.get(next_item, 0)
            # 先抵扣本行直接需求，再抵扣本行配方派生需求
            take_direct = min(avail, d_gross)
            avail_after_direct = avail - take_direct
            d_net = d_gross - take_direct

            take_derived = min(avail_after_direct, c_gross)
            new_avail = avail_after_direct - take_derived
            c_net = c_gross - take_derived

            if new_avail > 0:
                remaining_avail[next_item] = new_avail
            else:
                remaining_avail.pop(next_item, None)

            if d_net > 0:
                row_direct_net[next_item] = d_net
                total_direct_net[next_item] = total_direct_net.get(next_item, 0) + d_net

            item_net = d_net + c_net
            if item_net <= 0:
                continue

            _record_item_attribution(next_item, row.priority_rank, row.source_id)
            node = recipes.get(next_item)
            if node is None:
                continue

            if node.category == "crafted":
                row_crafted_net[next_item] = row_crafted_net.get(next_item, 0) + item_net
                total_crafted_net[next_item] = total_crafted_net.get(next_item, 0) + item_net
                if node.building_official:
                    bldg_map = total_crafted_by_building.setdefault(node.building_official, {})
                    bldg_map[next_item] = bldg_map.get(next_item, 0) + item_net
            elif node.category == "crop":
                row_crop_net[next_item] = row_crop_net.get(next_item, 0) + item_net
                total_crop_net[next_item] = total_crop_net.get(next_item, 0) + item_net
            elif node.category == "gatherable":
                total_gatherable[next_item] = total_gatherable.get(next_item, 0) + item_net
                continue
            elif node.category == "restricted_raw":
                total_restricted_raw[next_item] = total_restricted_raw.get(next_item, 0) + item_net
                continue

            if not expand_recipes or not node.ingredients:
                continue
            if node.category == "crop" and not expand_crop_to_seed:
                continue

            batch_yield = _resolve_batch_yield(node)
            prev_batches = cumulative_batches_by_item.get(next_item, 0)
            new_cum_net = cumulative_net_by_item.get(next_item, 0) + item_net
            new_cum_batches = math.ceil(new_cum_net / batch_yield)
            delta_batches = new_cum_batches - prev_batches
            cumulative_net_by_item[next_item] = new_cum_net
            cumulative_batches_by_item[next_item] = new_cum_batches

            if delta_batches <= 0:
                continue

            for child_name, per_batch_qty in node.ingredients:
                child_qty = delta_batches * int(per_batch_qty)
                if child_qty <= 0 or child_name in processed_items:
                    continue
                derived_gross[child_name] = derived_gross.get(child_name, 0) + child_qty
                pending_items.add(child_name)

        row_results.append(
            RowDeductedDemand(
                source_id=row.source_id,
                demand_source=row.demand_source,
                module_id=row.module_id,
                priority_rank=row.priority_rank,
                direct_demands=direct_gross,
                direct_net_demands=row_direct_net,
                crafted_net_demands=row_crafted_net,
                crop_net_demands=row_crop_net,
            )
        )

    crop_plots_needed: dict[str, int] = {}
    for crop_name, net_qty in total_crop_net.items():
        node = recipes.get(crop_name)
        yield_val = (
            _resolve_batch_yield(node)
            if node is not None
            else (int(crop_yield_per_plot) if (crop_yield_per_plot and crop_yield_per_plot > 0) else 5)
        )
        crop_plots_needed[crop_name] = math.ceil(net_qty / yield_val)

    return PriorityDeductedDemandPlan(
        ordered_rows=sorted_rows,
        row_results=tuple(row_results),
        direct_net_demands=total_direct_net,
        crafted_net_demands=total_crafted_net,
        crafted_by_building=total_crafted_by_building,
        crop_net_demands=total_crop_net,
        crop_plots_needed=crop_plots_needed,
        item_best_priority_rank=item_best_rank,
        item_sources={k: tuple(v) for k, v in item_sources_acc.items()},
        remaining_available=remaining_avail,
        gatherable_needed=total_gatherable,
        restricted_raw_needed=total_restricted_raw,
    )


class HigherPriorityForbiddenCache:
    """按 `caller_rank` 惰性缓存严格更高优先级按表礼让禁耗品集合（彻底消除 `dict.setdefault` 急切求值失效）。"""

    def __init__(
        self,
        ordered_rows: Sequence[OrderedDemandRow],
        *,
        caller_source_id: str | None = None,
        recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    ) -> None:
        self._rows: tuple[OrderedDemandRow, ...] = tuple(ordered_rows)
        self._caller_source_id = caller_source_id
        self._recipes = recipes
        self._cache: dict[int, frozenset[str]] = {}
        self._restock_rank: int | None = (
            max(int(r.priority_rank) for r in self._rows) + 1
            if self._rows
            else None
        )

    def for_rank(self, caller_rank: int) -> frozenset[str]:
        if not self._rows:
            return frozenset()
        rank = int(caller_rank)
        cached = self._cache.get(rank)
        if cached is None:
            cached = compute_higher_priority_forbidden_items(
                self._rows,
                rank,
                caller_source_id=self._caller_source_id,
                recipes=self._recipes,
            )
            self._cache[rank] = cached
        return cached

    def for_restock(self) -> frozenset[str]:
        if self._restock_rank is None:
            return frozenset()
        return self.for_rank(self._restock_rank)


def compute_factory_deducted_demands(
    ordered_rows: Sequence[OrderedDemandRow],
    *,
    stock: Mapping[str, int] | None = None,
    in_progress: Mapping[str, int] | None = None,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    crop_yield_per_plot: int | None = None,
) -> PriorityDeductedDemandPlan:
    """工厂专用单源需求抵扣规划：杜绝外部订单 `crop -> seed` 展开与独立 `farm` 种子行双重线性累加。

    不变量：
    1. 先剥离全部选种厂种子条目（区分 `farm` 独立种子行与直接点名种子的非 `farm` 行），
       对其余所有行运行 `compute_priority_deducted_demands(..., expand_crop_to_seed=False)`，
       算出常规厂/兵工厂制作材料净需与外部订单展开的 `crop_plots_needed`；
    2. 对每种选种厂作物种子，合并总毛需量为：
       `direct_non_farm_seed_gross + max(farm_seed_gross, crop_derived_seed_gross)`；
    3. 在统一可用池 `stock + in_progress` 上一次性抵扣该合并总需量，得出选种厂真实净需量并同步
       归因与上游原料统计（如 `绿洲原种`）。
    """
    sorted_rows = tuple(sorted(ordered_rows, key=lambda r: (r.priority_rank, r.source_id)))

    def _is_seed_factory_item(item_name: str) -> bool:
        node = recipes.get(item_name)
        return (
            node is not None
            and node.category == "crafted"
            and node.building_official == _SEED_FACTORY_OFFICIAL_NAME
        )

    farm_seed_gross: dict[str, int] = {}
    farm_seed_best_rank: dict[str, int] = {}
    farm_seed_sources: dict[str, list[str]] = {}

    direct_non_farm_seed_gross: dict[str, int] = {}
    direct_non_farm_seed_best_rank: dict[str, int] = {}
    direct_non_farm_seed_sources: dict[str, list[str]] = {}

    sanitized_rows: list[OrderedDemandRow] = []

    def _record_seed_meta(
        rank_map: dict[str, int],
        src_map: dict[str, list[str]],
        seed_name: str,
        rank: int,
        source_id: str,
    ) -> None:
        prev = rank_map.get(seed_name)
        if prev is None or rank < prev:
            rank_map[seed_name] = rank
        srcs = src_map.setdefault(seed_name, [])
        if source_id not in srcs:
            srcs.append(source_id)

    for row in sorted_rows:
        kept_demands: dict[str, int] = {}
        is_farm_row = row.demand_source == FARM_DEMAND_SOURCE
        for raw_item, raw_qty in row.demands.items():
            item_name = str(raw_item or "").strip()
            qty = int(raw_qty)
            if not item_name or qty <= 0:
                continue
            if _is_seed_factory_item(item_name):
                if is_farm_row:
                    farm_seed_gross[item_name] = farm_seed_gross.get(item_name, 0) + qty
                    _record_seed_meta(
                        farm_seed_best_rank,
                        farm_seed_sources,
                        item_name,
                        row.priority_rank,
                        row.source_id,
                    )
                else:
                    direct_non_farm_seed_gross[item_name] = (
                        direct_non_farm_seed_gross.get(item_name, 0) + qty
                    )
                    _record_seed_meta(
                        direct_non_farm_seed_best_rank,
                        direct_non_farm_seed_sources,
                        item_name,
                        row.priority_rank,
                        row.source_id,
                    )
            else:
                kept_demands[item_name] = qty
        if kept_demands:
            sanitized_rows.append(
                OrderedDemandRow(
                    source_id=row.source_id,
                    demand_source=row.demand_source,
                    module_id=row.module_id,
                    priority_rank=row.priority_rank,
                    demands=kept_demands,
                )
            )

    base_plan = compute_priority_deducted_demands(
        sanitized_rows,
        stock=stock,
        in_progress=in_progress,
        recipes=recipes,
        expand_recipes=True,
        expand_crop_to_seed=False,
        crop_yield_per_plot=crop_yield_per_plot,
    )

    crop_derived_seed_gross: dict[str, int] = {}
    crop_derived_seed_best_rank: dict[str, int] = {}
    crop_derived_seed_sources: dict[str, list[str]] = {}

    for crop_name, plots_needed in base_plan.crop_plots_needed.items():
        if int(plots_needed) <= 0:
            continue
        crop_node = recipes.get(crop_name)
        if crop_node is None:
            continue
        crop_rank = base_plan.item_best_priority_rank.get(crop_name)
        crop_srcs = base_plan.item_sources.get(crop_name, ())
        for ing_name, req_qty in crop_node.ingredients:
            if int(req_qty) <= 0 or not _is_seed_factory_item(ing_name):
                continue
            need_qty = int(plots_needed) * int(req_qty)
            crop_derived_seed_gross[ing_name] = crop_derived_seed_gross.get(ing_name, 0) + need_qty
            if crop_rank is not None:
                prev_r = crop_derived_seed_best_rank.get(ing_name)
                if prev_r is None or crop_rank < prev_r:
                    crop_derived_seed_best_rank[ing_name] = crop_rank
            if crop_srcs:
                s_list = crop_derived_seed_sources.setdefault(ing_name, [])
                for sid in crop_srcs:
                    if sid not in s_list:
                        s_list.append(sid)

    all_seeds = sorted(
        set(farm_seed_gross) | set(crop_derived_seed_gross) | set(direct_non_farm_seed_gross)
    )
    if not all_seeds:
        return base_plan

    total_direct_net = dict(base_plan.direct_net_demands)
    total_crafted_net = dict(base_plan.crafted_net_demands)
    total_crafted_by_building: dict[str, dict[str, int]] = {
        bldg: dict(items) for bldg, items in base_plan.crafted_by_building.items()
    }
    item_best_rank = dict(base_plan.item_best_priority_rank)
    item_sources_acc: dict[str, list[str]] = {
        k: list(v) for k, v in base_plan.item_sources.items()
    }
    remaining_avail = dict(base_plan.remaining_available)
    total_gatherable = dict(base_plan.gatherable_needed)
    total_restricted_raw = dict(base_plan.restricted_raw_needed)

    for seed_name in all_seeds:
        direct_non_farm = direct_non_farm_seed_gross.get(seed_name, 0)
        farm_gross = farm_seed_gross.get(seed_name, 0)
        crop_gross = crop_derived_seed_gross.get(seed_name, 0)
        merged_gross = direct_non_farm + max(farm_gross, crop_gross)
        if merged_gross <= 0:
            continue

        avail = remaining_avail.get(seed_name, 0)
        take = min(avail, merged_gross)
        new_avail = avail - take
        if new_avail > 0:
            remaining_avail[seed_name] = new_avail
        else:
            remaining_avail.pop(seed_name, None)

        net_need = merged_gross - take
        if net_need <= 0:
            continue

        total_crafted_net[seed_name] = total_crafted_net.get(seed_name, 0) + net_need
        sf_bucket = total_crafted_by_building.setdefault(_SEED_FACTORY_OFFICIAL_NAME, {})
        sf_bucket[seed_name] = sf_bucket.get(seed_name, 0) + net_need

        direct_gross_total = direct_non_farm + farm_gross
        if direct_gross_total > 0:
            direct_net = max(0, min(net_need, direct_gross_total - min(avail, direct_gross_total)))
            if direct_net > 0:
                total_direct_net[seed_name] = total_direct_net.get(seed_name, 0) + direct_net

        candidate_ranks: list[int] = []
        if direct_non_farm > 0 and seed_name in direct_non_farm_seed_best_rank:
            candidate_ranks.append(direct_non_farm_seed_best_rank[seed_name])
        if farm_gross > 0 and seed_name in farm_seed_best_rank:
            candidate_ranks.append(farm_seed_best_rank[seed_name])
        if crop_gross > 0 and seed_name in crop_derived_seed_best_rank:
            candidate_ranks.append(crop_derived_seed_best_rank[seed_name])
        if candidate_ranks:
            best_r = min(candidate_ranks)
            prev_r = item_best_rank.get(seed_name)
            if prev_r is None or best_r < prev_r:
                item_best_rank[seed_name] = best_r

        srcs_out = item_sources_acc.setdefault(seed_name, [])
        for src_map in (
            direct_non_farm_seed_sources,
            crop_derived_seed_sources,
            farm_seed_sources,
        ):
            for sid in src_map.get(seed_name, ()):
                if sid not in srcs_out:
                    srcs_out.append(sid)

        seed_node = recipes.get(seed_name)
        if seed_node is not None and seed_node.ingredients:
            batch_yield = max(1, int(seed_node.yield_per_batch))
            batches = math.ceil(net_need / batch_yield)
            for child_name, per_batch_qty in seed_node.ingredients:
                child_gross = batches * int(per_batch_qty)
                if child_gross <= 0:
                    continue
                child_avail = remaining_avail.get(child_name, 0)
                child_take = min(child_avail, child_gross)
                child_new_avail = child_avail - child_take
                if child_new_avail > 0:
                    remaining_avail[child_name] = child_new_avail
                else:
                    remaining_avail.pop(child_name, None)
                child_net = child_gross - child_take
                if child_net <= 0:
                    continue
                child_node = recipes.get(child_name)
                if child_node is not None and child_node.category == "gatherable":
                    total_gatherable[child_name] = total_gatherable.get(child_name, 0) + child_net
                elif child_node is not None and child_node.category == "restricted_raw":
                    total_restricted_raw[child_name] = (
                        total_restricted_raw.get(child_name, 0) + child_net
                    )

    return PriorityDeductedDemandPlan(
        ordered_rows=sorted_rows,
        row_results=base_plan.row_results,
        direct_net_demands=total_direct_net,
        crafted_net_demands=total_crafted_net,
        crafted_by_building=total_crafted_by_building,
        crop_net_demands=base_plan.crop_net_demands,
        crop_plots_needed=base_plan.crop_plots_needed,
        item_best_priority_rank=item_best_rank,
        item_sources={k: tuple(v) for k, v in item_sources_acc.items()},
        remaining_available=remaining_avail,
        gatherable_needed=total_gatherable,
        restricted_raw_needed=total_restricted_raw,
    )


def resolve_demand_table(ctx: Any) -> ModuleDemandTable | None:
    """统一解析当前会话的纯被动 `ModuleDemandTable`（兼容 `TaskExecutionContext` 与 `CycleContext`）。"""
    if ctx is None:
        return None
    table = getattr(ctx, "demand_table", None)
    if table is not None:
        return table
    as_legacy = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(as_legacy):
        legacy = as_legacy()
        if legacy is not None:
            return getattr(legacy, "demand_table", None)
    return None


def resolve_paused_task_ids(ctx: Any) -> tuple[str, ...]:
    """从上下文 `runtime_state['pausedTasks']` 与调度器注入输出中提取去重暂停任务/分组集合。"""
    if ctx is None:
        return ()
    found: set[str] = set()

    def _collect(source_ctx: Any) -> None:
        rt = getattr(source_ctx, "runtime_state", None)
        if isinstance(rt, Mapping):
            raw_paused = rt.get("pausedTasks")
            if isinstance(raw_paused, (list, tuple, set, frozenset)):
                for item in raw_paused:
                    clean = str(item or "").strip()
                    if clean:
                        found.add(clean)
        get_out = getattr(source_ctx, "get_output", None)
        if callable(get_out):
            sched_paused = get_out(SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY)
            if isinstance(sched_paused, (list, tuple, set, frozenset)):
                for item in sched_paused:
                    clean = str(item or "").strip()
                    if clean:
                        found.add(clean)

    _collect(ctx)
    as_legacy = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(as_legacy):
        legacy = as_legacy()
        if legacy is not None and legacy is not ctx:
            _collect(legacy)
    return tuple(sorted(found))


def resolve_active_demand_rows(
    ctx: Any,
    *,
    demand_priority: Sequence[str] | None = None,
    projection: SchedulingProjection | None = None,
    disabled_module_ids: Collection[str] = (),
    enabled_module_ids: Collection[str] | None = None,
    disabled_demand_sources: Collection[str] = (),
    paused_task_ids: Collection[str] = (),
    degraded_task_ids: Collection[str] = (),
    degradation: EpochDegradationRegistry | None = None,
    registry: ModuleRegistry | None = None,
) -> tuple[OrderedDemandRow, ...]:
    """统一读取活跃需求表视图，自动透传 `paused_task_ids`（来自 `runtime_state['pausedTasks']` 与调度器）与 `degradation`。"""
    table = resolve_demand_table(ctx)
    if table is None:
        return ()
    eff_proj = projection if projection is not None else getattr(ctx, "projection", None)
    eff_deg = degradation if degradation is not None else getattr(ctx, "degradation", None)
    merged_paused = set(resolve_paused_task_ids(ctx))
    for item in paused_task_ids:
        clean = str(item or "").strip()
        if clean:
            merged_paused.add(clean)
    return table.active_rows(
        demand_priority=demand_priority,
        projection=eff_proj,
        disabled_module_ids=disabled_module_ids,
        enabled_module_ids=enabled_module_ids,
        disabled_demand_sources=disabled_demand_sources,
        paused_task_ids=merged_paused,
        degraded_task_ids=degraded_task_ids,
        degradation=eff_deg,
        registry=registry,
    )


__all__ = [
    "DemandTableEntry",
    "FACTORY_DEMAND_SOURCE",
    "FARM_DEMAND_SOURCE",
    "HigherPriorityForbiddenCache",
    "ModuleDemandTable",
    "OrderedDemandRow",
    "PriorityDeductedDemandPlan",
    "RowDeductedDemand",
    "SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY",
    "compute_factory_deducted_demands",
    "compute_higher_priority_forbidden_items",
    "compute_priority_deducted_demands",
    "resolve_active_demand_rows",
    "resolve_demand_source_rank",
    "resolve_demand_table",
    "resolve_effective_demand_priority",
    "resolve_paused_task_ids",
]
