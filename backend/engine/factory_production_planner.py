"""纯领域统一工厂生产规划器（ADR-0020 / ADR-0024 / ADR-0026 / ADR-0027 / Issue #155 / #157 / #181 / #188 / #204）。

职责边界：
- 零视觉、零 IO、零 asyncio、零调度器耦合；全部对外接口为纯函数与不可变 dataclass。
- 合并常规生产建筑的「模块需求表排产」与「闲时补库」为单一确定决策内核；
  队列容量固定 6/6 全用（不预留空槽），选种厂与兵工厂保持专属规划器，绝不纳入常规厂统一盲补。
- 基于物理总库存 `raw_inventory`、在产 `in_progress_by_item` 与被动模块需求表 `demand_rows`
  （通过 `compute_priority_deducted_demands` 自顶向下按配方表展开并按 `demandPriority` 逐行抵扣）
  计算净需生产量及最高关联需求优先级；移除数字库存预留与自由库存双扣路径。
- 非秒产低优排产（含低优模块排产与闲时补库）通过 `compute_higher_priority_forbidden_items`
  执行按表品名级礼让（含上游制作材料与农作物，严格排除 7 类基础原料与受限原种）；
  空厂秒产原地补满水位严格豁免礼让，直接补满。
- 统一空厂与短剩余非空厂的「接近但不超过 5 分钟（空厂第 1 槽单件超 5 分钟除外）」封顶规则，
  并重新导出 `< 5 秒` 进厂判空原语与第 2 波多厂离线规划/从短到长排序接口。
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Collection, Literal, Mapping, Sequence

from backend.engine.core.demand_table import (
    HigherPriorityForbiddenCache as HigherPriorityForbiddenCache,
    OrderedDemandRow as OrderedDemandRow,
    PriorityDeductedDemandPlan as PriorityDeductedDemandPlan,
    compute_factory_deducted_demands as compute_factory_deducted_demands,
    compute_higher_priority_forbidden_items as compute_higher_priority_forbidden_items,
    compute_priority_deducted_demands as compute_priority_deducted_demands,
)
from backend.engine.factory_progress_ledger import (
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S as DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S as DEFAULT_MIN_BATCH_DURATION_S,
    EntryQueueClassification as EntryQueueClassification,
    classify_entry_queue_snapshot as classify_entry_queue_snapshot,
    is_single_unlocked_item_building as is_single_unlocked_item_building,
    is_terminal_factory_building as is_terminal_factory_building,
)
from backend.engine.factory_wave2_planner import (
    DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT as DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT,
    DEFAULT_RESTOCK_TOP_TIER_WEIGHT as DEFAULT_RESTOCK_TOP_TIER_WEIGHT,
    Wave2BuildingPlan as Wave2BuildingPlan,
    Wave2BuildingSnapshot as Wave2BuildingSnapshot,
    Wave2SortBucket as Wave2SortBucket,
    compute_building_restock_tier_weights as compute_building_restock_tier_weights,
    compute_ring_shortest_distance as compute_ring_shortest_distance,
    list_unfulfilled_building_instant_items as list_unfulfilled_building_instant_items,
    plan_wave2_buildings as plan_wave2_buildings,
    resolve_cycle_overshoot_policy as resolve_cycle_overshoot_policy,
)
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)

EXCLUDED_REGULAR_FACTORY_BUILDINGS: frozenset[str] = frozenset({"选种厂", "兵工厂"})
DEFAULT_QUEUE_CAPACITY: int = 6
FRESH_WATER_ITEM: str = "淡水"

PriorityTier = Literal["order", "fresh_water", "restock"]
CycleStopReason = Literal[
    "probe_slot1",
    "duration_threshold_reached",
    "queue_full",
    "stopped_on_unknown_slot",
    "no_more_candidates",
]


@dataclass(frozen=True)
class InstantTopUpAction:
    """空厂畅通秒产原地补满水位的单个动作。"""

    item: str
    building: str
    quantity: int
    depth: int
    target: int
    current_total: int
    slot: int | None
    duration_seconds: int | None
    consumed_ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class ConsumedInstantRefillPlan:
    """按本次生产实际消耗精准触发的秒产回补集合。"""

    same_building_items: tuple[str, ...]
    other_empty_buildings_to_refill: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.other_empty_buildings_to_refill, MappingProxyType):
            object.__setattr__(
                self,
                "other_empty_buildings_to_refill",
                MappingProxyType(dict(self.other_empty_buildings_to_refill)),
            )

    @property
    def has_refills(self) -> bool:
        return bool(self.same_building_items or self.other_empty_buildings_to_refill)

    @property
    def other_empty_building_names(self) -> tuple[str, ...]:
        return tuple(self.other_empty_buildings_to_refill.keys())

    @property
    def other_building_item_pairs(self) -> tuple[tuple[str, str], ...]:
        pairs: list[tuple[str, str]] = []
        for bldg, items in self.other_empty_buildings_to_refill.items():
            for item in items:
                pairs.append((bldg, item))
        return tuple(pairs)


@dataclass(frozen=True)
class QueuedInstantSlotAction:
    """非空厂（队首阻塞）利用剩余空位排队补产本厂已知秒产的单个动作。"""

    item: str
    building: str
    quantity: int
    depth: int
    target: int
    downstream_need: int
    self_gap: int
    slot: int | None
    consumed_ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class NextItemDecision:
    """单座常规生产建筑当前最优先的可排非秒产或未知耗时项决策。"""

    item: str
    building: str
    priority_tier: PriorityTier
    is_order_demand: bool
    is_known_duration: bool
    known_duration_s: float | None
    order_priority_rank: int | None
    order_gap: int
    restock_gap: int
    downstream_need: int
    depth: int
    slot: int | None
    unit_ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class PlannedQueueStep:
    """单厂动态排产循环中的单步（1 件）排产记录。"""

    slot_index: int
    item: str
    building: str
    priority_tier: PriorityTier
    is_order_demand: bool
    is_known_duration: bool
    known_duration_s: float | None
    unit_ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class EmptyBuildingCyclePlan:
    """单座常规生产建筑统一 `<= 5 分钟` 封顶排产循环的完整规划结果。"""

    building: str
    steps: tuple[PlannedQueueStep, ...]
    probe_slot1_item: str | None
    probe_slot1_decision: NextItemDecision | None
    stopped_on_unknown_slot: bool
    stop_reason: CycleStopReason
    estimated_claim_duration_s: float
    occupied_slots_before_instant_fill: int
    consumed_ingredients: Mapping[str, int]
    same_building_instant_fills: tuple[QueuedInstantSlotAction, ...]
    other_empty_buildings_to_refill: Mapping[str, tuple[str, ...]]
    projected_raw_inventory: Mapping[str, int]
    projected_in_progress: Mapping[str, int]

    def __post_init__(self) -> None:
        for attr in (
            "consumed_ingredients",
            "other_empty_buildings_to_refill",
            "projected_raw_inventory",
            "projected_in_progress",
        ):
            val = getattr(self, attr)
            if not isinstance(val, MappingProxyType):
                object.__setattr__(self, attr, MappingProxyType(dict(val)))

    @property
    def total_occupied_slots(self) -> int:
        return self.occupied_slots_before_instant_fill + sum(
            action.quantity for action in self.same_building_instant_fills
        )


def _normalize_building_set(raw: Collection[str] | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(o for name in raw if (o := normalize_factory_to_official(str(name))))


def _normalize_building_item_sets(
    raw: Mapping[str, Collection[str]] | None,
) -> dict[str, frozenset[str]]:
    if not raw:
        return {}
    out: dict[str, frozenset[str]] = {}
    for key, items in raw.items():
        if not (official := normalize_factory_to_official(str(key))):
            continue
        cleaned = frozenset(str(it).strip() for it in items if str(it).strip())
        out[official] = out[official] | cleaned if official in out else cleaned
    return out


def _normalize_item_int_map(raw: Mapping[str, int] | None) -> dict[str, int]:
    return {str(k).strip(): max(0, int(v)) for k, v in raw.items() if str(k).strip()} if raw else {}


def _normalize_item_set(raw: Collection[str] | None) -> frozenset[str]:
    return frozenset(str(x).strip() for x in raw if str(x).strip()) if raw else frozenset()


def _normalize_known_durations(raw: Mapping[str, float] | None) -> dict[str, float]:
    if not raw:
        return {}
    return {n: float(v) for k, v in raw.items() if (n := str(k).strip()) and v is not None and float(v) > 0.0}


def compute_factory_demand_plan(
    demand_rows: Sequence[OrderedDemandRow] | None,
    *,
    raw_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> PriorityDeductedDemandPlan:
    """基于物理总库存、在产与模块需求表活跃行，自顶向下展开配方并合并选种厂种子需求后统一抵扣。"""
    return compute_factory_deducted_demands(
        tuple(demand_rows or ()),
        stock=raw_inventory,
        in_progress=in_progress_by_item,
        recipes=recipes,
    )


def compute_restock_forbidden_items(
    demand_rows: Sequence[OrderedDemandRow] | None,
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> frozenset[str]:
    """计算闲时补库与淡水补仓（严格低于全部模块需求表行）的按表礼让禁耗品集合。"""
    rows = tuple(demand_rows or ())
    if not rows:
        return frozenset()
    return compute_higher_priority_forbidden_items(
        rows, max(int(row.priority_rank) for row in rows) + 1, recipes=recipes
    )


def has_forbidden_ingredient(node: RecipeNode, forbidden_items: Collection[str]) -> bool:
    """判断配方直接原料中是否存在命中按表礼让禁耗品集合的物资。"""
    if not forbidden_items or not node.ingredients:
        return False
    return any(ing in forbidden_items for ing, qty in node.ingredients if qty > 0)


def is_non_instant_yielded_by_demand_table(
    node: RecipeNode,
    demand_rows: Sequence[OrderedDemandRow] | None,
    *,
    target_priority_rank: int | None,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> bool:
    """判断非秒产排产（或闲时补库）所需原料是否命中严格更高优先级模块禁耗品集合。"""
    rows = tuple(demand_rows or ())
    if not rows or not node.ingredients:
        return False
    caller_rank = (
        int(target_priority_rank)
        if target_priority_rank is not None
        else max(int(row.priority_rank) for row in rows) + 1
    )
    return has_forbidden_ingredient(
        node,
        compute_higher_priority_forbidden_items(rows, caller_rank, recipes=recipes),
    )


def _item_effective_cap(node: RecipeNode, stock_cap: int) -> int:
    cap_ceiling = max(1, int(stock_cap))
    node_cap = node.stock_cap if (node.stock_cap and node.stock_cap > 0) else DEFAULT_NATIVE_STOCK_CAP
    return min(int(node_cap), cap_ceiling)


def _slot_sort_key(node: RecipeNode) -> int:
    return node.slot if node.slot is not None else 999_999


def compute_crafted_depths(
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> dict[str, int]:
    """预计算所有 crafted 制作材料的拓扑深度（仅沿 crafted -> crafted 边递增）。"""
    crafted_nodes = {
        name: node
        for name, node in recipes.items()
        if node.category == "crafted"
    }
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def _dfs(item: str) -> int:
        if item in memo:
            return memo[item]
        if item in visiting:
            raise ValueError(f"crafted 配方存在非法循环依赖: {item}")
        visiting.add(item)
        node = crafted_nodes[item]
        children = [child for child, qty in node.ingredients if qty > 0 and child in crafted_nodes]
        depth = 0 if not children else 1 + max(_dfs(c) for c in children)
        visiting.remove(item)
        memo[item] = depth
        return depth

    for item_name in crafted_nodes:
        _dfs(item_name)
    return memo


def _resolve_eligible_regular_nodes(
    recipes: Mapping[str, RecipeNode],
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
) -> dict[str, RecipeNode]:
    """返回所有未禁用且已解锁常规生产建筑的 crafted 制作材料节点（排除选种厂与兵工厂）。"""
    disabled_set = _normalize_building_set(disabled_factories)
    norm_unlocked = (
        _normalize_building_item_sets(unlocked_items_by_building)
        if unlocked_items_by_building is not None
        else None
    )

    eligible: dict[str, RecipeNode] = {}
    for item_name, node in recipes.items():
        if node.category != "crafted":
            continue
        building = normalize_factory_to_official(node.building_official)
        if (
            not building
            or building in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or building in disabled_set
        ):
            continue
        if norm_unlocked is not None:
            unlocked_for_bldg = norm_unlocked.get(building)
            if unlocked_for_bldg is None or item_name not in unlocked_for_bldg:
                continue
        eligible[item_name] = node
    return eligible


def _has_enough_ingredients(
    node: RecipeNode,
    available_inventory: Mapping[str, int],
) -> bool:
    for ing_name, per_unit in node.ingredients:
        if per_unit <= 0:
            continue
        if available_inventory.get(ing_name, 0) < int(per_unit):
            return False
    return True


def resolve_regular_factory_targets(
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    keep_stock: int = 0,
    fresh_water_stock: int = 0,
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
) -> dict[str, int]:
    """计算所有未禁用已解锁常规生产建筑各制作材料的目标备货水位。

    规则：
    - 始终排除 `选种厂` 与 `兵工厂`（两者保留专属水位规划器）；
    - 当 `unlocked_items_by_building` 非 None 时，仅纳入该映射中显式已解锁的建筑及物品；
    - 常规项目标水位为 `min(keep_stock, item_stock_cap, stock_cap)`；
    - 若 `fresh_water_stock > 0` 且 `淡水` 已解锁且海水提取厂未禁用，淡水目标取
      `min(max(keep_stock, fresh_water_stock), item_stock_cap, stock_cap)`。
    """
    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    eff_keep = max(0, int(keep_stock))
    eff_fw = max(0, int(fresh_water_stock))

    targets: dict[str, int] = {}
    for item_name, node in eligible.items():
        item_cap = _item_effective_cap(node, stock_cap)
        base_target = min(eff_keep, item_cap)
        if item_name == FRESH_WATER_ITEM and eff_fw > 0:
            target = min(max(base_target, eff_fw), item_cap)
        else:
            target = base_target
        if target > 0:
            targets[item_name] = target
    return targets


def _compute_restock_cascade_demands(
    recipes: Mapping[str, RecipeNode],
    *,
    targets: Mapping[str, int],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int],
    permanent_instant_items: frozenset[str],
    depths: Mapping[str, int],
    forbidden_for_restock: frozenset[str] = frozenset(),
) -> dict[str, tuple[int, int, int]]:
    """自顶向下计算备货水位级联需求，返回 `item -> (self_gap, downstream_need, total_need)`。"""
    eligible_targets: dict[str, int] = {
        item: int(target)
        for item, target in targets.items()
        if item in recipes and recipes[item].category == "crafted" and int(target) > 0
    }
    if not eligible_targets:
        return {}

    producible = frozenset(eligible_targets.keys())
    ordered_top_down = sorted(
        eligible_targets.keys(),
        key=lambda it: (-depths.get(it, 0), it),
    )

    downstream_acc: dict[str, int] = {}
    result: dict[str, tuple[int, int, int]] = {}

    for item in ordered_top_down:
        node = recipes[item]
        target = eligible_targets[item]
        owned = raw_inventory.get(item, 0)
        in_prog = in_progress_by_item.get(item, 0)
        current_total = owned + in_prog

        self_gap = max(0, target - current_total)
        downstream_need = downstream_acc.get(item, 0)
        total_need = max(0, target + downstream_need - current_total)
        result[item] = (self_gap, downstream_need, total_need)

        if total_need <= 0:
            continue

        # 闲时补库非秒产若命中高优模块禁耗品，礼让跳过，不向上游传播无效闲时级联需求
        if item not in permanent_instant_items and has_forbidden_ingredient(
            node, forbidden_for_restock
        ):
            continue

        # 仅当外部不可自产原料可支撑时才向上游常规制作材料传播级联需求
        expandable_need = total_need
        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            ing_node = recipes.get(ing_name)
            is_producible = (
                ing_node is not None
                and ing_node.category == "crafted"
                and ing_name in producible
            )
            if not is_producible:
                expandable_need = min(
                    expandable_need, raw_inventory.get(ing_name, 0) // int(per_unit)
                )
                if expandable_need <= 0:
                    break

        if expandable_need <= 0:
            continue

        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            if ing_name in producible:
                downstream_acc[ing_name] = (
                    downstream_acc.get(ing_name, 0) + expandable_need * int(per_unit)
                )

    return result


def plan_empty_building_instant_topups(
    building: str,
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    targets: Mapping[str, int],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int] | None = None,
    permanent_instant_items: Collection[str] = (),
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    is_building_empty: bool = True,
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
) -> tuple[InstantTopUpAction, ...]:
    """仅针对队列为空的常规生产建筑，列出待补满至目标水位的已知秒产动作。

    规则：
    - 仅当 `is_building_empty=True` 且建筑未禁用、不属于选种厂/兵工厂时生效；
    - 无 6 槽限制，**严格豁免按表礼让**，直接使用原始物理总库存 `raw_inventory` 判定原料可达性
      并推演同厂上游秒产产出；
    - 若传入 `demand_rows` 且 `demand_produce_enabled=True`，通过 `compute_priority_deducted_demands`
      结合实测库存与在产计算各品净需量并抬高目标水位；
    - 按拓扑深度升序 → 配方原始耗时升序 → 槽位升序排列，同厂自依赖先上游后下游。
    """
    if not is_building_empty:
        return ()

    norm_bldg = normalize_factory_to_official(building)
    disabled_set = _normalize_building_set(disabled_factories)
    if (
        not norm_bldg
        or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
        or norm_bldg in disabled_set
    ):
        return ()

    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    instant_set = _normalize_item_set(permanent_instant_items)
    work_raw = _normalize_item_int_map(raw_inventory)
    in_prog = _normalize_item_int_map(in_progress_by_item)
    demand_net_map: Mapping[str, int] = (
        compute_factory_demand_plan(
            demand_rows,
            raw_inventory=work_raw,
            in_progress_by_item=in_prog,
            recipes=recipes,
        ).crafted_net_demands
        if (demand_produce_enabled and demand_rows)
        else {}
    )
    depths = compute_crafted_depths(recipes)

    building_instants = [
        (item, node)
        for item, node in eligible.items()
        if normalize_factory_to_official(node.building_official) == norm_bldg
        and item in instant_set
    ]
    if not building_instants:
        return ()

    building_instants.sort(
        key=lambda pair: (
            depths.get(pair[0], 0),
            pair[1].duration_seconds if pair[1].duration_seconds is not None else 999_999,
            _slot_sort_key(pair[1]),
            pair[0],
        )
    )

    actions: list[InstantTopUpAction] = []
    for item, node in building_instants:
        item_cap = _item_effective_cap(node, stock_cap)
        current_total = work_raw.get(item, 0) + in_prog.get(item, 0)
        base_target = min(max(0, int(targets.get(item, 0))), item_cap)
        net_need = int(demand_net_map.get(item, 0))
        order_need_target = (
            min(current_total + net_need, item_cap)
            if net_need > 0
            else 0
        )
        eff_target = max(base_target, order_need_target)
        gap = max(0, eff_target - current_total)
        if gap <= 0:
            continue

        max_craftable = gap
        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            max_craftable = min(max_craftable, work_raw.get(ing_name, 0) // int(per_unit))
            if max_craftable <= 0:
                break

        if max_craftable <= 0:
            continue

        consumed: list[tuple[str, int]] = []
        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            used = max_craftable * int(per_unit)
            work_raw[ing_name] = max(0, work_raw.get(ing_name, 0) - used)
            consumed.append((ing_name, used))

        # 空厂畅通秒产立等可取，立即可供同厂更深层秒产使用
        work_raw[item] = work_raw.get(item, 0) + max_craftable
        actions.append(
            InstantTopUpAction(
                item=item,
                building=norm_bldg,
                quantity=max_craftable,
                depth=depths.get(item, 0),
                target=eff_target,
                current_total=current_total,
                slot=node.slot,
                duration_seconds=node.duration_seconds,
                consumed_ingredients=tuple(consumed),
            )
        )

    return tuple(actions)


def collect_consumed_instant_refills(
    consumed_ingredients: Mapping[str, int],
    *,
    current_building: str,
    current_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int] | None = None,
    targets: Mapping[str, int],
    permanent_instant_items: Collection[str],
    empty_buildings: Collection[str],
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    disabled_factories: Collection[str] = (),
) -> ConsumedInstantRefillPlan:
    """精准按本次实际消耗的原料触发秒产回补。

    仅检查 `consumed_ingredients` 中消耗量 > 0、属于 `permanent_instant_items` 且
    `current_inventory[ing] + in_progress[ing] < targets[ing]` 的常规厂秒产制作材料：
    - 属于 `current_building` -> 归入 `same_building_items`；
    - 属于 `empty_buildings` 中的其他空厂 -> 归入 `other_empty_buildings_to_refill`；
    - 基础原料、农作物、非秒产、未低于水位或所属其他厂非空 -> 绝不触发。
    """
    norm_current = normalize_factory_to_official(current_building)
    instant_set = _normalize_item_set(permanent_instant_items)
    empty_set = _normalize_building_set(empty_buildings)
    disabled_set = _normalize_building_set(disabled_factories)
    inv_map = _normalize_item_int_map(current_inventory)
    in_prog = _normalize_item_int_map(in_progress_by_item)
    depths = compute_crafted_depths(recipes)

    same_items: list[str] = []
    other_by_bldg: dict[str, list[str]] = {}

    for raw_ing, raw_qty in consumed_ingredients.items():
        ing = str(raw_ing).strip()
        qty = int(raw_qty)
        if not ing or qty <= 0 or ing not in instant_set:
            continue

        node = recipes.get(ing)
        if node is None or node.category != "crafted":
            continue
        bldg = normalize_factory_to_official(node.building_official)
        if (
            not bldg
            or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or bldg in disabled_set
        ):
            continue

        target = max(0, int(targets.get(ing, 0)))
        if target <= 0:
            continue
        current_total = inv_map.get(ing, 0) + in_prog.get(ing, 0)
        if current_total >= target:
            continue

        if bldg == norm_current:
            if ing not in same_items:
                same_items.append(ing)
        elif bldg in empty_set:
            bucket = other_by_bldg.setdefault(bldg, [])
            if ing not in bucket:
                bucket.append(ing)

    def _item_sort_key(item: str) -> tuple[int, int, str]:
        node = recipes[item]
        return (depths.get(item, 0), _slot_sort_key(node), item)

    same_items.sort(key=_item_sort_key)
    ordered_other: dict[str, tuple[str, ...]] = {}
    for bldg in sorted(
        other_by_bldg.keys(),
        key=lambda b: (min(depths.get(it, 0) for it in other_by_bldg[b]), b),
    ):
        items = sorted(other_by_bldg[bldg], key=_item_sort_key)
        ordered_other[bldg] = tuple(items)

    return ConsumedInstantRefillPlan(
        same_building_items=tuple(same_items),
        other_empty_buildings_to_refill=ordered_other,
    )


def plan_non_empty_building_instant_slot_fill(
    building: str,
    *,
    occupied_slots: int,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    targets: Mapping[str, int],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int] | None = None,
    permanent_instant_items: Collection[str] = (),
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    downstream_needs: Mapping[str, int] | None = None,
    allowed_items: Collection[str] | None = None,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY,
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
) -> tuple[QueuedInstantSlotAction, ...]:
    """针对非空厂（队首阻塞，含玩家手排队列）在不取消既有队列前提下，用剩余空位补产本厂已知秒产。

    规则：
    - `free_slots = max(0, queue_capacity - occupied_slots)`；若为 0 直接返回空元组；
    - 非空厂排队补秒产不享有空厂秒产礼让豁免：若所需原料命中严格高于当前目标优先级的
      模块需求表禁耗品，则主动礼让跳过；
    - 计入 `owned + in_progress` 低于目标水位且物理原料充足的本厂已知秒产；
    - 逐槽按「级联下游需求降序 → 自身缺口降序 → 拓扑深度升序」分配，至多填满 6/6；
    - 处于队首阻塞态，排入空位的秒产仅递增在产数而不增加即刻可用库存。
    """
    free_slots = max(0, int(queue_capacity) - max(0, int(occupied_slots)))
    if free_slots <= 0:
        return ()

    norm_bldg = normalize_factory_to_official(building)
    disabled_set = _normalize_building_set(disabled_factories)
    if (
        not norm_bldg
        or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
        or norm_bldg in disabled_set
    ):
        return ()

    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    instant_set = _normalize_item_set(permanent_instant_items)
    work_raw = _normalize_item_int_map(raw_inventory)
    work_in_prog = _normalize_item_int_map(in_progress_by_item)
    depths = compute_crafted_depths(recipes)
    rows_tuple = tuple(demand_rows or ())
    forbidden_cache = HigherPriorityForbiddenCache(rows_tuple, recipes=recipes)
    forbidden_for_restock = forbidden_cache.for_restock()

    allowed_set = _normalize_item_set(allowed_items) if allowed_items is not None else None
    building_instants = [
        (item, node)
        for item, node in eligible.items()
        if normalize_factory_to_official(node.building_official) == norm_bldg
        and item in instant_set
        and (allowed_set is None or item in allowed_set)
    ]
    if not building_instants:
        return ()

    if downstream_needs is not None:
        ds_map = _normalize_item_int_map(downstream_needs)
    else:
        cascade = _compute_restock_cascade_demands(
            recipes,
            targets=targets,
            raw_inventory=work_raw,
            in_progress_by_item=work_in_prog,
            permanent_instant_items=instant_set,
            depths=depths,
            forbidden_for_restock=forbidden_for_restock,
        )
        ds_map = {item: info[1] for item, info in cascade.items()}

    # 逐槽选择当前最紧缺的本厂已知秒产，记录每项分配量与首次选中的顺序
    picked_order: list[str] = []
    picked_qty: dict[str, int] = {}
    picked_initial_gap: dict[str, int] = {}
    picked_target: dict[str, int] = {}
    picked_consumed: dict[str, dict[str, int]] = {}

    for _ in range(free_slots):
        demand_plan = (
            compute_factory_demand_plan(
                rows_tuple,
                raw_inventory=work_raw,
                in_progress_by_item=work_in_prog,
                recipes=recipes,
            )
            if (demand_produce_enabled and rows_tuple)
            else None
        )
        best_choice: tuple[tuple[int, int, int, int, str], str, RecipeNode, int, int] | None = None

        for item, node in building_instants:
            item_cap = _item_effective_cap(node, stock_cap)
            target = min(max(0, int(targets.get(item, 0))), item_cap)
            if target <= 0:
                continue
            current_total = work_raw.get(item, 0) + work_in_prog.get(item, 0)
            gap = target - current_total
            if gap <= 0 or current_total >= item_cap:
                continue
            if not _has_enough_ingredients(node, work_raw):
                continue

            if rows_tuple:
                order_net = (
                    demand_plan.crafted_net_demands.get(item, 0)
                    if demand_plan is not None
                    else 0
                )
                if order_net > 0 and demand_plan is not None:
                    rank = demand_plan.item_best_priority_rank.get(item, 999_999)
                    forbidden = forbidden_cache.for_rank(rank)
                else:
                    forbidden = forbidden_for_restock
                if has_forbidden_ingredient(node, forbidden):
                    continue

            ds_need = ds_map.get(item, 0)
            sort_key = (
                -ds_need,
                -gap,
                depths.get(item, 0),
                _slot_sort_key(node),
                item,
            )
            if best_choice is None or sort_key < best_choice[0]:
                best_choice = (sort_key, item, node, target, gap)

        if best_choice is None:
            break

        _, chosen_item, chosen_node, chosen_target, chosen_gap = best_choice
        if chosen_item not in picked_qty:
            picked_order.append(chosen_item)
            picked_qty[chosen_item] = 0
            picked_initial_gap[chosen_item] = chosen_gap
            picked_target[chosen_item] = chosen_target
            picked_consumed[chosen_item] = {}

        picked_qty[chosen_item] += 1
        work_in_prog[chosen_item] = work_in_prog.get(chosen_item, 0) + 1
        item_cons = picked_consumed[chosen_item]
        for ing_name, per_unit in chosen_node.ingredients:
            if per_unit <= 0:
                continue
            used = int(per_unit)
            work_raw[ing_name] = max(0, work_raw.get(ing_name, 0) - used)
            item_cons[ing_name] = item_cons.get(ing_name, 0) + used

    actions: list[QueuedInstantSlotAction] = []
    for item in picked_order:
        node = recipes[item]
        actions.append(
            QueuedInstantSlotAction(
                item=item,
                building=norm_bldg,
                quantity=picked_qty[item],
                depth=depths.get(item, 0),
                target=picked_target[item],
                downstream_need=ds_map.get(item, 0),
                self_gap=picked_initial_gap[item],
                slot=node.slot,
                consumed_ingredients=tuple(picked_consumed[item].items()),
            )
        )

    return tuple(actions)


def _item_consumes_instant_via_chain(
    item: str,
    target_instants: frozenset[str],
    recipes: Mapping[str, RecipeNode],
    all_instants: frozenset[str],
    memo: dict[str, bool],
) -> bool:
    """判断制造 `item` 是否直接或经由已知秒产中间链消费 `target_instants` 中的任一秒产。"""
    if item in memo:
        return memo[item]
    node = recipes.get(item)
    if node is None:
        memo[item] = False
        return False
    # 防止极端自定义配方出错；正常配方已在加载时校验无环
    memo[item] = False
    for ing_name, per_unit in node.ingredients:
        if per_unit <= 0:
            continue
        if ing_name in target_instants:
            memo[item] = True
            return True
        if ing_name in all_instants and _item_consumes_instant_via_chain(
            ing_name, target_instants, recipes, all_instants, memo
        ):
            memo[item] = True
            return True
    return False


def order_empty_buildings_for_production(
    empty_buildings: Collection[str],
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    permanent_instant_items: Collection[str] = (),
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    potential_items_by_building: Mapping[str, Collection[str]] | None = None,
    targets: Mapping[str, int] | None = None,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
    raw_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    building_visit_order: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """对待排产的空厂排序，优先排不产秒产或所产秒产不被其余未排空厂消费的厂。

    规则：
    - 将「所产已知秒产会被其他未排空厂潜在待产项消费」的上游秒产厂置后，
      减少过早用非秒产锁死上游秒产厂的队首；
    - 迭代剥离无下游未排消费者的空厂；同组内完全不产已知秒产的厂优先，
      若出现双向互相消费环则优先破除被消费度最低的厂。
    """
    disabled_set = _normalize_building_set(disabled_factories)
    instant_set = _normalize_item_set(permanent_instant_items)
    inv_map = _normalize_item_int_map(raw_inventory)
    in_prog = _normalize_item_int_map(in_progress_by_item)
    demand_net_map: Mapping[str, int] = (
        compute_factory_demand_plan(
            demand_rows,
            raw_inventory=inv_map,
            in_progress_by_item=in_prog,
            recipes=recipes,
        ).crafted_net_demands
        if (demand_produce_enabled and demand_rows)
        else {}
    )

    # 保留去重后的合法空厂集合
    unique_buildings: list[str] = []
    seen_bldg: set[str] = set()
    for raw_bldg in empty_buildings:
        official = normalize_factory_to_official(str(raw_bldg))
        if (
            not official
            or official in seen_bldg
            or official in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or official in disabled_set
        ):
            continue
        seen_bldg.add(official)
        unique_buildings.append(official)

    if len(unique_buildings) <= 1:
        return tuple(unique_buildings)

    visit_rank: dict[str, int] = {}
    if building_visit_order:
        for idx, raw_bldg in enumerate(building_visit_order):
            official = normalize_factory_to_official(str(raw_bldg))
            if official and official not in visit_rank:
                visit_rank[official] = idx
    for idx, bldg in enumerate(unique_buildings):
        visit_rank.setdefault(bldg, 100_000 + idx)

    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    norm_potentials = (
        _normalize_building_item_sets(potential_items_by_building)
        if potential_items_by_building is not None
        else None
    )

    instants_by_bldg: dict[str, frozenset[str]] = {}
    potentials_by_bldg: dict[str, tuple[str, ...]] = {}
    has_gap_filter = targets is not None or demand_rows is not None

    for bldg in unique_buildings:
        bldg_instants = frozenset(
            item
            for item, node in eligible.items()
            if normalize_factory_to_official(node.building_official) == bldg
            and item in instant_set
        )
        instants_by_bldg[bldg] = bldg_instants

        if norm_potentials is not None:
            cand_items = [
                it
                for it in norm_potentials.get(bldg, ())
                if it in recipes and it not in instant_set
            ]
        else:
            cand_items = []
            for item, node in eligible.items():
                if normalize_factory_to_official(node.building_official) != bldg:
                    continue
                if item in instant_set:
                    continue
                if has_gap_filter:
                    current_total = inv_map.get(item, 0) + in_prog.get(item, 0)
                    target = max(0, int(targets.get(item, 0))) if targets is not None else 0
                    has_order = int(demand_net_map.get(item, 0)) > 0
                    if not has_order and current_total >= target:
                        continue
                cand_items.append(item)
        potentials_by_bldg[bldg] = tuple(cand_items)

    # 预计算 directed_consumers[u] = 所有消费 u 所产已知秒产的其他空厂集合
    directed_consumers: dict[str, set[str]] = {b: set() for b in unique_buildings}
    for u in unique_buildings:
        u_instants = instants_by_bldg[u]
        if not u_instants:
            continue
        memo: dict[str, bool] = {}
        for v in unique_buildings:
            if v == u:
                continue
            for item in potentials_by_bldg[v]:
                if _item_consumes_instant_via_chain(
                    item, u_instants, recipes, instant_set, memo
                ):
                    directed_consumers[u].add(v)
                    break

    remaining: set[str] = set(unique_buildings)
    ordered: list[str] = []

    while remaining:
        active_consumer_count = {
            b: len(directed_consumers[b] & remaining) for b in remaining
        }
        unconstrained = [b for b in remaining if active_consumer_count[b] == 0]
        pool = unconstrained if unconstrained else list(remaining)

        picked = min(
            pool,
            key=lambda b: (
                active_consumer_count[b],
                0 if len(instants_by_bldg[b]) == 0 else 1,
                len(instants_by_bldg[b]),
                visit_rank.get(b, 999_999),
                b,
            ),
        )
        ordered.append(picked)
        remaining.remove(picked)

    return tuple(ordered)


def select_next_item_for_empty_building(
    building: str,
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    keep_stock: int = 0,
    fresh_water_stock: int = 0,
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    demand_produce_enabled: bool = True,
    raw_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    permanent_instant_items: Collection[str] = (),
    daily_known_durations_s: Mapping[str, float] | None = None,
    daily_non_instant_items: Collection[str] | None = None,
    strict_max_known_duration_s: float | None = None,
    max_known_duration_s: float | None = None,
    require_known_duration: bool = False,
) -> NextItemDecision | None:
    """在单座生产建筑当前实时物理库存与在产状态下，按统一优先级选出最优先的 1 个可排非秒产或未知项。

    统一优先级：
    1. 模块需求表净需（`demand_produce_enabled=True` 且存在按 `demandPriority` 抵扣库存与在产后的直接或配方展开净需）：
       按最高关联需求优先级 `priority_rank` 升序 → 拓扑深度升序 → 净需量降序；
    2. 淡水优先补仓水位（`fresh_water_stock > 0` 且 `淡水` 低于水位）；
    3. 闲时补库水位缺口（`keep_stock > 0`，ADR-0026）：
       对同厂已解锁非秒产按解锁阶位分配 `3:1` 线性递减底层权重 `w`（秒产剥离后权重自动顺延），
       按精确有理数加权相对水位 `Fraction(current_total) / max(1, target * w + downstream_need)` 升序 →
       `downstream_need > 0` 优先 → `current_total`（`owned + in_progress`）升序 →
       拓扑深度 `depth` 升序 → 总缺口/下游需求/自身缺口降序 → 槽位升序。

    所有候选均须满足：
    - 不属于 `permanent_instant_items`；
    - 当前物理总库存 `raw_inventory` 原料足够造 1 件且 `owned + in_progress < cap`；
    - 遵守按表品名级礼让：所耗原料不得命中严格高于当前目标优先级的高优模块禁耗品集合
      （含上游制作材料与农作物，严格排除 7 类基础原料与受限原种）；为同优或更高优目标排产允许消耗；
    - 若传入 `max_known_duration_s`（统一 `<= 5 分钟` 续排预算），仅保留当日已知正耗时且
      `known_dur <= max_known_duration_s` 的候选（含等号，自动跳过未知耗时与超预算项）；
    - 若传入 `strict_max_known_duration_s`（兼容既有调用方），额外要求严格 `< strict_max_known_duration_s`。
    """
    norm_bldg = normalize_factory_to_official(building)
    disabled_set = _normalize_building_set(disabled_factories)
    if (
        not norm_bldg
        or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
        or norm_bldg in disabled_set
    ):
        return None

    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    building_items = [
        (item, node)
        for item, node in eligible.items()
        if normalize_factory_to_official(node.building_official) == norm_bldg
    ]
    if not building_items:
        return None

    raw_inv = _normalize_item_int_map(raw_inventory)
    in_prog = _normalize_item_int_map(in_progress_by_item)
    instant_set = _normalize_item_set(permanent_instant_items)
    known_durations = _normalize_known_durations(daily_known_durations_s)
    non_instant_set = (
        _normalize_item_set(daily_non_instant_items)
        if daily_non_instant_items is not None
        else None
    )
    prioritize_unprobed = (
        non_instant_set is not None
        and max_known_duration_s is None
        and strict_max_known_duration_s is None
        and not require_known_duration
    )
    depths = compute_crafted_depths(recipes)
    rows_tuple = tuple(demand_rows or ())

    # 1. 模块需求表按优先级逐行抵扣物理库存与在产（含自顶向下多级配方展开）
    eff_order_gaps: Mapping[str, int] = {}
    eff_order_prios: Mapping[str, int] = {}
    if demand_produce_enabled and rows_tuple:
        demand_plan = compute_factory_demand_plan(
            rows_tuple,
            raw_inventory=raw_inv,
            in_progress_by_item=in_prog,
            recipes=recipes,
        )
        eff_order_gaps = demand_plan.crafted_net_demands
        eff_order_prios = demand_plan.item_best_priority_rank

    forbidden_cache = HigherPriorityForbiddenCache(rows_tuple, recipes=recipes)
    forbidden_for_restock = forbidden_cache.for_restock()

    # 2 & 3. 备货水位级联需求（keep_stock == 0 时不触发普通备货水位，仅保留模块需求表与淡水）
    eff_keep = max(0, int(keep_stock))
    eff_fw = max(0, int(fresh_water_stock))
    targets: dict[str, int] = {}
    restock_cascade: dict[str, tuple[int, int, int]] = {}
    restock_tier_weights: dict[str, Fraction] = {}
    if eff_keep > 0:
        targets = resolve_regular_factory_targets(
            recipes,
            unlocked_items_by_building=unlocked_items_by_building,
            disabled_factories=disabled_factories,
            keep_stock=eff_keep,
            fresh_water_stock=eff_fw,
            stock_cap=stock_cap,
        )
        restock_cascade = _compute_restock_cascade_demands(
            recipes,
            targets=targets,
            raw_inventory=raw_inv,
            in_progress_by_item=in_prog,
            permanent_instant_items=instant_set,
            depths=depths,
            forbidden_for_restock=forbidden_for_restock,
        )
        restock_tier_weights = compute_building_restock_tier_weights(
            building_items, permanent_instant_items=instant_set
        )

    best_entry: tuple[tuple[object, ...], NextItemDecision] | None = None

    for item, node in building_items:
        # 已知秒产不在非秒产/未知项选品范围内
        if item in instant_set:
            continue

        item_cap = _item_effective_cap(node, stock_cap)
        owned = raw_inv.get(item, 0)
        in_p = in_prog.get(item, 0)
        current_total = owned + in_p
        if current_total >= item_cap:
            continue

        # 使用物理总库存判定原料是否足够造 1 件
        if not _has_enough_ingredients(node, raw_inv):
            continue

        depth = depths.get(item, 0)
        slot_key = _slot_sort_key(node)
        order_gap = int(eff_order_gaps.get(item, 0))
        self_gap, ds_need, total_restock_need = restock_cascade.get(item, (0, 0, 0))
        fw_target = min(eff_fw, item_cap) if (item == FRESH_WATER_ITEM and eff_fw > 0) else 0
        fw_gap = max(0, fw_target - current_total)

        tier: PriorityTier | None = None
        sort_key: tuple[object, ...] | None = None
        order_prio_out: int | None = None
        restock_gap_out = total_restock_need

        if order_gap > 0:
            target_rank = int(eff_order_prios.get(item, 999_999))
            if rows_tuple:
                forbidden = forbidden_cache.for_rank(target_rank)
                if has_forbidden_ingredient(node, forbidden):
                    continue
            tier = "order"
            order_prio_out = target_rank
            sort_key = (0, order_prio_out, depth, -order_gap, slot_key, item)
        elif fw_gap > 0:
            if has_forbidden_ingredient(node, forbidden_for_restock):
                continue
            tier = "fresh_water"
            restock_gap_out = max(fw_gap, total_restock_need)
            sort_key = (1, 0, depth, -fw_gap, slot_key, item)
        elif eff_keep > 0 and total_restock_need > 0:
            if has_forbidden_ingredient(node, forbidden_for_restock):
                continue
            tier = "restock"
            known_dur_check = known_durations.get(item)
            if (
                prioritize_unprobed
                and known_dur_check is None
                and non_instant_set is not None
                and item not in non_instant_set
            ):
                base_dur_key = (
                    node.duration_seconds if node.duration_seconds is not None else 999_999
                )
                sort_key = (2, 0, depth, base_dur_key, slot_key, item)
            else:
                tier_weight = restock_tier_weights.get(item, Fraction(1, 1))
                weighted_denom = Fraction(targets.get(item, 0)) * tier_weight + Fraction(ds_need)
                relative_level = Fraction(current_total) / max(Fraction(1, 1), weighted_denom)
                sort_key = (
                    2, 1, relative_level, 0 if ds_need > 0 else 1, current_total,
                    depth, -total_restock_need, -ds_need, -self_gap, slot_key, item,
                )

        if tier is None or sort_key is None:
            continue

        known_dur = known_durations.get(item)
        if require_known_duration and known_dur is None:
            continue
        if max_known_duration_s is not None:
            if known_dur is None or known_dur > float(max_known_duration_s) + 1e-9:
                continue
        if strict_max_known_duration_s is not None:
            if known_dur is None or known_dur >= float(strict_max_known_duration_s):
                continue
        decision = NextItemDecision(
            item=item,
            building=norm_bldg,
            priority_tier=tier,
            is_order_demand=(tier == "order"),
            is_known_duration=(known_dur is not None),
            known_duration_s=known_dur,
            order_priority_rank=order_prio_out,
            order_gap=order_gap,
            restock_gap=restock_gap_out,
            downstream_need=ds_need,
            depth=depth,
            slot=node.slot,
            unit_ingredients=tuple(
                (ing, int(qty)) for ing, qty in node.ingredients if qty > 0
            ),
        )
        if best_entry is None or sort_key < best_entry[0]:
            best_entry = (sort_key, decision)

    return best_entry[1] if best_entry is not None else None


def plan_empty_building_cycle(
    building: str,
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    keep_stock: int = 0,
    fresh_water_stock: int = 0,
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    demand_produce_enabled: bool = True,
    raw_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    permanent_instant_items: Collection[str] = (),
    daily_known_durations_s: Mapping[str, float] | None = None,
    daily_non_instant_items: Collection[str] | None = None,
    empty_buildings: Collection[str] = (),
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY,
    initial_occupied_slots: int = 0,
    initial_accumulated_s: float = 0.0,
    initial_has_unknown_slot: bool = False,
) -> EmptyBuildingCyclePlan:
    """完整规划/模拟单座常规厂排产循环及跨厂空队列秒产回补（ADR-0024 / ADR-0027）。

    空厂第 1 槽无时长上限；第 2~6 槽及短剩余非空厂：有下游多品厂严守 `<= min_batch_seconds`，
    单品厂或已解锁无下游厂允许排至刚好覆盖 `min_batch_seconds` 即停（混有秒产且非空有缺口时不续杯）。
    """
    norm_bldg = normalize_factory_to_official(building)
    work_raw = _normalize_item_int_map(raw_inventory)
    work_in_prog = _normalize_item_int_map(in_progress_by_item)
    rows_tuple = tuple(demand_rows or ())
    disabled_set = _normalize_building_set(disabled_factories)

    cap_slots = max(0, int(queue_capacity))
    occupied_slots = max(0, int(initial_occupied_slots))
    accumulated_s = max(0.0, float(initial_accumulated_s))
    threshold_s = max(0.0, float(min_batch_seconds))
    has_initial_unknown = bool(initial_has_unknown_slot) and occupied_slots > 0

    if not norm_bldg or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS or norm_bldg in disabled_set:
        return EmptyBuildingCyclePlan(
            building=norm_bldg or str(building), steps=(), probe_slot1_item=None,
            probe_slot1_decision=None, stopped_on_unknown_slot=False,
            stop_reason="no_more_candidates", estimated_claim_duration_s=accumulated_s,
            occupied_slots_before_instant_fill=occupied_slots, consumed_ingredients={},
            same_building_instant_fills=(), other_empty_buildings_to_refill={},
            projected_raw_inventory=dict(work_raw), projected_in_progress=dict(work_in_prog),
        )

    steps: list[PlannedQueueStep] = []
    consumed_ingredients: dict[str, int] = {}
    probe_slot1_item: str | None = None
    probe_slot1_decision: NextItemDecision | None = None
    stopped_on_unknown_slot = has_initial_unknown
    stop_reason: CycleStopReason = "no_more_candidates"

    if occupied_slots >= cap_slots:
        stop_reason = "queue_full"
    elif has_initial_unknown:
        stop_reason = "stopped_on_unknown_slot"
    elif occupied_slots > 0 and accumulated_s >= threshold_s - 1e-9:
        stop_reason = "duration_threshold_reached"

    targets = resolve_regular_factory_targets(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
        keep_stock=keep_stock,
        fresh_water_stock=fresh_water_stock,
        stock_cap=stock_cap,
    )

    allow_overshoot_cycle, yield_for_instant = resolve_cycle_overshoot_policy(
        norm_bldg,
        occupied_slots=occupied_slots,
        recipes=recipes,
        targets=targets,
        raw_inventory=work_raw,
        in_progress_by_item=work_in_prog,
        permanent_instant_items=permanent_instant_items,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
        stock_cap=stock_cap,
        demand_rows=rows_tuple,
        demand_produce_enabled=demand_produce_enabled,
    )

    while occupied_slots < cap_slots and not stopped_on_unknown_slot and not yield_for_instant:
        if occupied_slots > 0 and accumulated_s >= threshold_s - 1e-9:
            stop_reason = "duration_threshold_reached"
            break
        slot_budget_s = (
            None
            if (occupied_slots == 0 or allow_overshoot_cycle)
            else max(0.0, threshold_s - accumulated_s)
        )
        req_known_dur = occupied_slots > 0 and allow_overshoot_cycle
        decision = select_next_item_for_empty_building(
            norm_bldg,
            recipes=recipes,
            unlocked_items_by_building=unlocked_items_by_building,
            disabled_factories=disabled_factories,
            keep_stock=keep_stock,
            fresh_water_stock=fresh_water_stock,
            stock_cap=stock_cap,
            demand_produce_enabled=demand_produce_enabled,
            raw_inventory=work_raw,
            in_progress_by_item=work_in_prog,
            demand_rows=rows_tuple,
            permanent_instant_items=permanent_instant_items,
            daily_known_durations_s=daily_known_durations_s,
            daily_non_instant_items=daily_non_instant_items,
            max_known_duration_s=slot_budget_s,
            require_known_duration=req_known_dur,
        )
        if decision is None:
            stop_reason = "no_more_candidates"
            break

        # 第 1 槽遇未知耗时：交由执行层探测 5 秒，本轮不排入队列也不扣库存
        if occupied_slots == 0 and not decision.is_known_duration:
            probe_slot1_item = decision.item
            probe_slot1_decision = decision
            stop_reason = "probe_slot1"
            break

        # 排入 1 件并扣减物理工作库存、递增在产数（下轮自动按总需量抵扣）
        for ing_name, qty in decision.unit_ingredients:
            work_raw[ing_name] = max(0, work_raw.get(ing_name, 0) - qty)
            consumed_ingredients[ing_name] = consumed_ingredients.get(ing_name, 0) + qty

        work_in_prog[decision.item] = work_in_prog.get(decision.item, 0) + 1

        occupied_slots += 1
        steps.append(
            PlannedQueueStep(
                slot_index=occupied_slots,
                item=decision.item,
                building=norm_bldg,
                priority_tier=decision.priority_tier,
                is_order_demand=decision.is_order_demand,
                is_known_duration=decision.is_known_duration,
                known_duration_s=decision.known_duration_s,
                unit_ingredients=decision.unit_ingredients,
            )
        )

        if decision.is_known_duration and decision.known_duration_s is not None:
            accumulated_s += decision.known_duration_s
            if occupied_slots >= cap_slots:
                stop_reason = "queue_full"
                break
            if accumulated_s >= threshold_s - 1e-9:
                stop_reason = "duration_threshold_reached"
                break
        else:
            stopped_on_unknown_slot = True
            stop_reason = "stopped_on_unknown_slot"
            break

    occupied_before_instant = occupied_slots

    # 非空厂队尾不再补本厂秒产；仅保留按实际消耗精准触发其他空厂秒产定向回补
    refill_plan = collect_consumed_instant_refills(
        consumed_ingredients,
        current_building=norm_bldg,
        current_inventory=work_raw,
        in_progress_by_item=work_in_prog,
        targets=targets,
        permanent_instant_items=permanent_instant_items,
        empty_buildings=empty_buildings,
        recipes=recipes,
        disabled_factories=disabled_factories,
    )

    return EmptyBuildingCyclePlan(
        building=norm_bldg,
        steps=tuple(steps),
        probe_slot1_item=probe_slot1_item,
        probe_slot1_decision=probe_slot1_decision,
        stopped_on_unknown_slot=stopped_on_unknown_slot,
        stop_reason=stop_reason,
        estimated_claim_duration_s=accumulated_s,
        occupied_slots_before_instant_fill=occupied_before_instant,
        consumed_ingredients=consumed_ingredients,
        same_building_instant_fills=(),
        other_empty_buildings_to_refill=refill_plan.other_empty_buildings_to_refill,
        projected_raw_inventory=work_raw,
        projected_in_progress=work_in_prog,
    )
