"""纯领域配方拓扑需求抵扣规划与按表礼让计算器（ADR-0027 / ADR-0040 / Spec #356 #365）。

职责边界：
- 零 IO、零视觉、零调度器耦合；纯函数与不可变结果 dataclass。
- 与内核纯数据表 `backend.engine.core.demand_table` 单向解耦：仅消费 `OrderedDemandRow` 与
  `FARM_DEMAND_SOURCE`，结合四层配方 DAG `backend.engine.recipe_dag` 提供：
  1. `compute_higher_priority_forbidden_items` 与 `HigherPriorityForbiddenCache`：
     沿配方图谱递归展开严格更高优先级有效需求行的物品自身 + 上游制作材料（`crafted`）+
     上游农作物（`crop`），严格排除 7 类基础原料（`gatherable`）与赛季受限原种（`restricted_raw`）。
  2. `compute_priority_deducted_demands`：按优先级从高到低逐行抵扣实测 `stock + in_progress`
     并自顶向下展开多级配方，绝不对已在产或已有库存覆盖的父产物重复扣减子原料。
  3. `compute_factory_deducted_demands`：工厂专用单源需求抵扣规划，由配方图谱动态识别农作物
     对应的作物种子及其所属生产建筑（零硬编码具体建筑名），避免外部订单 `crop -> seed` 展开
     与独立 `farm` 种子行双重线性累加。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType

from backend.engine.core.demand_table import (
    FARM_DEMAND_SOURCE,
    OrderedDemandRow,
)
from backend.engine.recipe_dag import (
    CANONICAL_SEED_ITEMS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RESTRICTED_RAW_MATERIALS,
    RecipeNode,
)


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
    - 沿 `recipes` 递归展开为「物品自身 + 上游制作材料（`crafted`，含作物种子）+ 上游农作物（`crop`）」；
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


def _collect_crop_seed_items(recipes: Mapping[str, RecipeNode]) -> frozenset[str]:
    """从配方图谱动态识别全部由生产建筑制造、且供农作物播种消耗的作物种子集合。"""
    seed_items: set[str] = set()
    for node in recipes.values():
        if node.category != "crop":
            continue
        for ing_name, req_qty in node.ingredients:
            if int(req_qty) <= 0:
                continue
            ing_node = recipes.get(ing_name)
            if ing_node is not None and ing_node.category == "crafted":
                seed_items.add(ing_name)
    for canonical_seed in CANONICAL_SEED_ITEMS:
        cand_node = recipes.get(canonical_seed)
        if cand_node is not None and cand_node.category == "crafted":
            seed_items.add(canonical_seed)
    return frozenset(seed_items)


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
    1. 依据 `recipes` 图谱动态识别全部作物种子（农作物配方的 `crafted` 原料），剥离种子条目
       （区分 `farm` 独立种子行与直接点名种子的非 `farm` 行），对其余所有行运行
       `compute_priority_deducted_demands(..., expand_crop_to_seed=False)`；
    2. 对每种作物种子，合并总毛需量为：
       `direct_non_farm_seed_gross + max(farm_seed_gross, crop_derived_seed_gross)`；
    3. 在统一可用池 `stock + in_progress` 上一次性抵扣该合并总需量，按各节点声明的
       `building_official` 归桶并同步归因与上游原料统计。
    """
    sorted_rows = tuple(sorted(ordered_rows, key=lambda r: (r.priority_rank, r.source_id)))
    seed_items = _collect_crop_seed_items(recipes)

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
            if item_name in seed_items:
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
            if int(req_qty) <= 0 or ing_name not in seed_items:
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

        seed_node = recipes.get(seed_name)
        total_crafted_net[seed_name] = total_crafted_net.get(seed_name, 0) + net_need
        seed_building = seed_node.building_official if seed_node is not None else None
        if seed_building:
            sf_bucket = total_crafted_by_building.setdefault(seed_building, {})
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


__all__ = [
    "HigherPriorityForbiddenCache",
    "PriorityDeductedDemandPlan",
    "RowDeductedDemand",
    "compute_factory_deducted_demands",
    "compute_higher_priority_forbidden_items",
    "compute_priority_deducted_demands",
]
