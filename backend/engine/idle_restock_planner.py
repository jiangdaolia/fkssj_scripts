"""纯领域闲时全厂拓扑多轮补库规划器（ADR-0015）。

职责边界：
- 零视觉、零 IO、零调度器耦合；全部对外接口为纯函数与不可变 dataclass。
- 严格限定作用域为未禁用且已解锁常规生产建筑的 crafted 制作材料；选种厂与兵工厂绝不纳入全厂盲补 50。
- 次级资源仅指上游 crafted 制作材料；对基础原料、农作物与绿洲原种只读不驱，绝不输出外发资源请求或建立库存预留。
- 支持每圈自顶向下级联次级需求展开、50 库存上限下的自底向上双轨（秒产无 10 件节流 / 非秒产严格受空槽约束）规划、
  单次进厂顺路批量切分与集成态只读礼让，以及多轮有界收敛推演。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Literal, Mapping, Sequence

from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)
from backend.engine.scheduling_projector import SchedulingProjection

EXCLUDED_IDLE_RESTOCK_BUILDINGS: frozenset[str] = frozenset({"选种厂", "兵工厂"})
DEFAULT_IDLE_RESTOCK_MAX_ROUNDS: int = 6
DEFAULT_QUEUE_SLOTS_PER_BUILDING: int = 6
DEFAULT_IDLE_RESTOCK_RESERVE_SLOTS: int = 1
FRESH_WATER_ITEM: str = "淡水"

SimulationStopReason = Literal[
    "all_targets_satisfied",
    "zero_progress",
    "max_rounds_reached",
    "disabled",
]


@dataclass(frozen=True)
class ItemCascadeDemand:
    """单个可补库制作材料的自顶向下级联需求与容量快照。"""

    item: str
    building: str
    depth: int
    target: int
    stock_cap: int
    owned: int
    in_progress: int
    self_gap: int
    downstream_need: int
    total_need: int
    headroom: int


@dataclass(frozen=True)
class IdleRestockAction:
    """单圈闲时补库计划中的单个排产/秒产动作。"""

    item: str
    building: str
    depth: int
    quantity: int
    is_instant: bool
    slot: int | None
    self_gap: int
    downstream_need: int
    consumed_ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class BuildingRestockBatch:
    """按建筑聚合且保持拓扑依赖安全顺序的单次进厂批量动作。"""

    building: str
    min_depth: int
    max_depth: int
    actions: tuple[IdleRestockAction, ...]

    @property
    def total_quantity(self) -> int:
        return sum(action.quantity for action in self.actions)

    @property
    def instant_quantity(self) -> int:
        return sum(action.quantity for action in self.actions if action.is_instant)

    @property
    def queued_quantity(self) -> int:
        return sum(action.quantity for action in self.actions if not action.is_instant)


@dataclass(frozen=True)
class IdleRestockRoundPlan:
    """单圈闲时补库规划输出（不含任何外部资源请求或账本写回）。"""

    actions: tuple[IdleRestockAction, ...]
    building_batches: tuple[BuildingRestockBatch, ...]
    demands: dict[str, ItemCascadeDemand]
    skipped_reasons: dict[str, str]
    projected_inventory: dict[str, int]
    projected_in_progress: dict[str, int]
    projected_free_queue_slots: dict[str, int]
    eligible_targets: dict[str, int]

    @property
    def has_progress(self) -> bool:
        return len(self.actions) > 0

    @property
    def total_crafted_quantity(self) -> int:
        return sum(action.quantity for action in self.actions)

    @property
    def total_instant_quantity(self) -> int:
        return sum(action.quantity for action in self.actions if action.is_instant)

    @property
    def total_queued_quantity(self) -> int:
        return sum(action.quantity for action in self.actions if not action.is_instant)


@dataclass(frozen=True)
class IdleRestockSimulationResult:
    """纯内存多轮有界推演结果。"""

    rounds: tuple[IdleRestockRoundPlan, ...]
    stop_reason: SimulationStopReason
    final_inventory: dict[str, int]
    final_in_progress: dict[str, int]
    final_free_queue_slots: dict[str, int]
    total_crafted_by_item: dict[str, int]
    remaining_unmet_targets: dict[str, int]
    last_skipped_reasons: dict[str, str]

    @property
    def rounds_executed(self) -> int:
        return len(self.rounds)

    @property
    def total_crafted_quantity(self) -> int:
        return sum(self.total_crafted_by_item.values())


def _normalize_building_int_map(
    raw: Mapping[str, int] | None,
) -> dict[str, int]:
    out: dict[str, int] = {}
    if not raw:
        return out
    for key, value in raw.items():
        official = normalize_factory_to_official(str(key))
        if not official:
            continue
        out[official] = max(0, int(value))
    return out


def _normalize_building_item_sets(
    raw: Mapping[str, Collection[str]] | None,
) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    if not raw:
        return out
    for key, items in raw.items():
        official = normalize_factory_to_official(str(key))
        if not official:
            continue
        out[official] = frozenset(
            str(item).strip() for item in items if str(item).strip()
        )
    return out


def _normalize_building_set(raw: Collection[str] | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    result: set[str] = set()
    for name in raw:
        official = normalize_factory_to_official(str(name))
        if official:
            result.add(official)
    return frozenset(result)


def _normalize_item_int_map(raw: Mapping[str, int] | None) -> dict[str, int]:
    if not raw:
        return {}
    return {
        str(k).strip(): max(0, int(v))
        for k, v in raw.items()
        if str(k).strip()
    }


def _normalize_item_set(raw: Collection[str] | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(str(x).strip() for x in raw if str(x).strip())


def compute_crafted_depths(
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
) -> dict[str, int]:
    """预计算所有 crafted 制作材料的拓扑深度（仅沿 crafted -> crafted 依赖边递增）。"""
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
        crafted_children = [
            child for child, _ in node.ingredients if child in crafted_nodes
        ]
        depth = 0 if not crafted_children else 1 + max(_dfs(c) for c in crafted_children)
        visiting.remove(item)
        memo[item] = depth
        return depth

    for item_name in crafted_nodes:
        _dfs(item_name)
    return memo


def _transitive_depends_on(
    item: str,
    target: str,
    recipes: Mapping[str, RecipeNode],
    memo: dict[tuple[str, str], bool],
) -> bool:
    """判断 crafted 制作材料 `item` 是否直接或间接依赖 `target`。"""
    key = (item, target)
    if key in memo:
        return memo[key]
    node = recipes.get(item)
    if node is None:
        memo[key] = False
        return False
    result = False
    for ing_name, _ in node.ingredients:
        if ing_name == target or _transitive_depends_on(ing_name, target, recipes, memo):
            result = True
            break
    memo[key] = result
    return result


def find_active_instant_downstream_consumers(
    instant_item: str,
    *,
    demands: Mapping[str, ItemCascadeDemand],
    recipes: Mapping[str, RecipeNode],
    free_queue_slots_by_building: Mapping[str, int],
    pending_gap_buildings: Collection[str] = (),
    free_inventory: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """返回此刻仍可立即消耗 `instant_item` 的下游目标品（直接或间接依赖、未满目标、有空槽、未被其他原料阻塞）。"""
    pending_set = _normalize_building_set(pending_gap_buildings)
    memo: dict[tuple[str, str], bool] = {}
    consumers: list[str] = []
    for item, demand in demands.items():
        if item == instant_item or demand.total_need <= 0:
            continue
        node = recipes.get(item)
        if node is None or node.category != "crafted":
            continue
        if not _transitive_depends_on(item, instant_item, recipes, memo):
            continue
        building = normalize_factory_to_official(node.building_official)
        raw_free = max(
            0, int(free_queue_slots_by_building.get(building, DEFAULT_QUEUE_SLOTS_PER_BUILDING))
        )
        reserved_slot = max(
            DEFAULT_IDLE_RESTOCK_RESERVE_SLOTS,
            1 if building in pending_set else 0,
        )
        effective_free = max(0, raw_free - reserved_slot)
        if effective_free <= 0:
            continue
        if free_inventory is not None:
            blocked = False
            for ing_name, per_unit in node.ingredients:
                if per_unit <= 0 or ing_name == instant_item:
                    continue
                if int(free_inventory.get(ing_name, 0)) < int(per_unit):
                    blocked = True
                    break
            if blocked:
                continue
        consumers.append(item)
    return tuple(sorted(consumers, key=lambda it: (demands[it].depth, it)))


def resolve_idle_restock_targets(
    projection: SchedulingProjection,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    *,
    building_levels: Mapping[str, int] | None = None,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    strict_buildings_only: bool = False,
) -> dict[str, int]:
    """解析当前投影下参与闲时补库的常规制作材料及其目标库存水位。

    `strict_buildings_only=True` 时，仅纳入在 `unlocked_items_by_building` 中出现过的建筑，
    未在岛上巡检到的建筑（如未建造的「饰品厂」）绝不纳入目标；默认 `False` 保持旧行为。
    """
    factory = projection.factory
    if not factory.enabled or not factory.produce_enabled:
        return {}

    norm_levels = _normalize_building_int_map(building_levels)
    norm_unlocked = _normalize_building_item_sets(unlocked_items_by_building)
    fresh_water = factory.fresh_water
    native_cap = max(1, int(factory.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP))

    targets: dict[str, int] = {}
    for item_name, node in recipes.items():
        if node.category != "crafted":
            continue
        building = normalize_factory_to_official(node.building_official)
        if not building or building in EXCLUDED_IDLE_RESTOCK_BUILDINGS:
            continue
        if strict_buildings_only and building not in norm_unlocked:
            continue

        policy = factory.get_building(building)
        if (
            policy is None
            or policy.special_mode != "regular"
            or policy.is_disabled_for_regular_restock
            or not policy.produce_enabled
        ):
            continue

        if building in norm_levels and node.unlock_level is not None:
            if node.unlock_level > norm_levels[building]:
                continue
        if building in norm_unlocked and item_name not in norm_unlocked[building]:
            continue

        stock_cap = min(
            node.stock_cap or DEFAULT_NATIVE_STOCK_CAP,
            native_cap,
        )
        base_target = min(max(0, int(policy.effective_keep_stock)), stock_cap)
        if (
            item_name == FRESH_WATER_ITEM
            and fresh_water.enabled
            and fresh_water.effective_stock > 0
        ):
            target = min(max(int(fresh_water.effective_stock), base_target), stock_cap)
        else:
            target = base_target

        if target > 0:
            targets[item_name] = target

    return targets


def compute_cascade_demands(
    recipes: Mapping[str, RecipeNode],
    *,
    targets: Mapping[str, int],
    inventory: Mapping[str, int] | None = None,
    in_progress: Mapping[str, int] | None = None,
    blocked_items: Collection[str] | None = None,
    reserved_inventory: Mapping[str, int] | None = None,
    external_available: Mapping[str, int] | None = None,
    depths: Mapping[str, int] | None = None,
    instant_items: Collection[str] = (),
    physical_available: Mapping[str, int] | None = None,
) -> dict[str, ItemCascadeDemand]:
    """自顶向下计算所有可达目标制作材料的自身缺口、下游级联需求、总需求与剩余原生上限容量。"""
    depth_map = dict(depths) if depths is not None else compute_crafted_depths(recipes)
    inv_map = _normalize_item_int_map(inventory)
    in_prog_map = _normalize_item_int_map(in_progress)
    res_map = _normalize_item_int_map(reserved_inventory)
    ext_map = (
        _normalize_item_int_map(external_available)
        if external_available is not None
        else None
    )
    phys_avail_map = (
        _normalize_item_int_map(physical_available)
        if physical_available is not None
        else None
    )
    instant_set = _normalize_item_set(instant_items)
    blocked_set = _normalize_item_set(blocked_items)

    eligible_targets: dict[str, int] = {
        str(item).strip(): max(0, int(target))
        for item, target in targets.items()
        if str(item).strip() in recipes
        and recipes[str(item).strip()].category == "crafted"
        and int(target) > 0
    }
    producible_items = frozenset(
        item for item in eligible_targets if item not in blocked_set
    )

    ordered_top_down = sorted(
        eligible_targets.keys(),
        key=lambda it: (-depth_map.get(it, 0), it),
    )

    downstream_acc: dict[str, int] = {}
    demands: dict[str, ItemCascadeDemand] = {}

    for item in ordered_top_down:
        if item in blocked_set:
            continue
        node = recipes[item]
        target = eligible_targets[item]
        stock_cap = node.stock_cap or DEFAULT_NATIVE_STOCK_CAP
        owned = inv_map.get(item, 0)
        in_prog = in_prog_map.get(item, 0)
        reserved = res_map.get(item, 0)
        current_total = owned + in_prog
        free_effective = max(0, owned - reserved) + in_prog

        self_gap = max(0, target - current_total)
        downstream_need = downstream_acc.get(item, 0)
        total_need = max(
            0,
            target + downstream_need - current_total,
            downstream_need - free_effective,
        )
        headroom = max(0, stock_cap - current_total)

        if self_gap > 0 or downstream_need > 0 or total_need > 0:
            demands[item] = ItemCascadeDemand(
                item=item,
                building=normalize_factory_to_official(node.building_official),
                depth=depth_map.get(item, 0),
                target=target,
                stock_cap=stock_cap,
                owned=owned,
                in_progress=in_prog,
                self_gap=self_gap,
                downstream_need=downstream_need,
                total_need=total_need,
                headroom=headroom,
            )

        if total_need <= 0:
            continue

        expandable_need = total_need
        eff_ext_map = (
            phys_avail_map
            if (item in instant_set and phys_avail_map is not None)
            else ext_map
        )
        if eff_ext_map is not None:
            for ing_name, per_unit in node.ingredients:
                if per_unit <= 0:
                    continue
                ing_node = recipes.get(ing_name)
                is_producible_crafted = (
                    ing_node is not None
                    and ing_node.category == "crafted"
                    and ing_name in producible_items
                )
                if not is_producible_crafted:
                    avail = eff_ext_map.get(ing_name, 0)
                    expandable_need = min(expandable_need, avail // per_unit)
                    if expandable_need <= 0:
                        break

        if expandable_need <= 0:
            continue

        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            ing_node = recipes.get(ing_name)
            if (
                ing_node is not None
                and ing_node.category == "crafted"
                and ing_name in producible_items
            ):
                downstream_acc[ing_name] = (
                    downstream_acc.get(ing_name, 0) + expandable_need * per_unit
                )

    return demands


def _build_building_batches(
    actions: Sequence[IdleRestockAction],
    recipes: Mapping[str, RecipeNode],
    *,
    building_visit_order: Sequence[str] | None = None,
    action_batch_depths: Sequence[int] | None = None,
) -> tuple[BuildingRestockBatch, ...]:
    """将全局拓扑动作按建筑切分为依赖安全且尽量减少切厂次数的进厂批次。"""
    if not actions:
        return ()

    visit_rank: dict[str, int] = {}
    if building_visit_order:
        for idx, raw_bldg in enumerate(building_visit_order):
            official = normalize_factory_to_official(str(raw_bldg))
            if official and official not in visit_rank:
                visit_rank[official] = idx

    unbatched_indices: list[int] = list(range(len(actions)))
    unbatched_set: set[int] = set(unbatched_indices)
    batch_depths: tuple[int, ...] = (
        tuple(action_batch_depths)
        if action_batch_depths is not None and len(action_batch_depths) == len(actions)
        else tuple(action.depth for action in actions)
    )

    # 仅需跟踪尚未排入批次的秒产产物：只有秒产产出会被本圈内更高层动作消费
    remaining_instant_items: dict[str, int] = {}
    for action in actions:
        if action.is_instant:
            remaining_instant_items[action.item] = (
                remaining_instant_items.get(action.item, 0) + 1
            )

    def _mark_batched(idx: int) -> None:
        unbatched_set.remove(idx)
        act = actions[idx]
        if act.is_instant:
            left = remaining_instant_items.get(act.item, 0) - 1
            if left > 0:
                remaining_instant_items[act.item] = left
            else:
                remaining_instant_items.pop(act.item, None)

    def _is_dependency_ready(idx: int) -> bool:
        node = recipes.get(actions[idx].item)
        if node is None:
            return True
        for ing_name, _ in node.ingredients:
            if ing_name in remaining_instant_items:
                return False
        return True

    raw_batches: list[tuple[str, list[IdleRestockAction]]] = []
    all_depths = sorted(set(batch_depths))

    for depth in all_depths:
        depth_indices = [
            idx
            for idx in unbatched_indices
            if idx in unbatched_set and batch_depths[idx] == depth
        ]
        if not depth_indices:
            continue

        by_building: dict[str, list[int]] = {}
        for idx in depth_indices:
            by_building.setdefault(actions[idx].building, []).append(idx)

        def _building_sort_key(
            bldg: str,
            by_building: dict[str, list[int]] = by_building,
        ) -> tuple[int, int, str]:
            first_idx = min(by_building[bldg])
            if visit_rank:
                return (visit_rank.get(bldg, 999_999), first_idx, bldg)
            return (0, first_idx, bldg)

        for bldg in sorted(by_building.keys(), key=_building_sort_key):
            batch_indices: list[int] = []
            for idx in by_building[bldg]:
                if idx in unbatched_set:
                    _mark_batched(idx)
                    batch_indices.append(idx)

            # 顺路批量处理同厂已满足全部本圈前置依赖的高层动作，减少重复进出厂
            while True:
                progressed = False
                for idx in unbatched_indices:
                    if idx not in unbatched_set:
                        continue
                    act = actions[idx]
                    if act.building != bldg:
                        continue
                    if _is_dependency_ready(idx):
                        _mark_batched(idx)
                        batch_indices.append(idx)
                        progressed = True
                if not progressed:
                    break

            if not batch_indices:
                continue

            # 同厂批内保持 actions 原始优先级顺序（如阻塞厂高深度秒产优先于低深度长耗时）
            batch_indices.sort()
            batch_actions = [actions[idx] for idx in batch_indices]

            if raw_batches and raw_batches[-1][0] == bldg:
                raw_batches[-1][1].extend(batch_actions)
            else:
                raw_batches.append((bldg, batch_actions))

    # 兜底收集（理论上不会剩余）
    if unbatched_set:
        for idx in unbatched_indices:
            if idx not in unbatched_set:
                continue
            act = actions[idx]
            _mark_batched(idx)
            if raw_batches and raw_batches[-1][0] == act.building:
                raw_batches[-1][1].append(act)
            else:
                raw_batches.append((act.building, [act]))

    batches: list[BuildingRestockBatch] = []
    for bldg, b_actions in raw_batches:
        # 保留依赖与优先级顺序
        b_actions_tuple = tuple(b_actions)
        batches.append(
            BuildingRestockBatch(
                building=bldg,
                min_depth=min(a.depth for a in b_actions_tuple),
                max_depth=max(a.depth for a in b_actions_tuple),
                actions=b_actions_tuple,
            )
        )
    return tuple(batches)


def plan_idle_restock_round(
    projection: SchedulingProjection,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    *,
    inventory: Mapping[str, int] | None = None,
    in_progress: Mapping[str, int] | None = None,
    free_queue_slots_by_building: Mapping[str, int] | None = None,
    instant_items: Collection[str] = (),
    building_levels: Mapping[str, int] | None = None,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    reserved_inventory: Mapping[str, int] | None = None,
    pending_gap_buildings: Collection[str] | None = None,
    pending_ingredient_reservations: Mapping[str, int] | None = None,
    blocked_items: Collection[str] | None = None,
    building_visit_order: Sequence[str] | None = None,
    slot1_blocked_buildings: Collection[str] | None = None,
) -> IdleRestockRoundPlan:
    """规划单圈全厂闲时拓扑补库动作（纯只读礼让，零外部资源请求）。"""
    phys_inv = _normalize_item_int_map(inventory)
    in_prog = _normalize_item_int_map(in_progress)
    res_inv = _normalize_item_int_map(reserved_inventory)
    pend_ing_res = _normalize_item_int_map(pending_ingredient_reservations)
    instant_set = _normalize_item_set(instant_items)
    blocked_set = _normalize_item_set(blocked_items)
    pending_gap_bldg_set = _normalize_building_set(pending_gap_buildings)
    blocked_slot1_bldg_set = _normalize_building_set(slot1_blocked_buildings)

    eligible_targets = resolve_idle_restock_targets(
        projection,
        recipes,
        building_levels=building_levels,
        unlocked_items_by_building=unlocked_items_by_building,
    )

    norm_slots = _normalize_building_int_map(free_queue_slots_by_building)
    for item_name in eligible_targets:
        bldg = normalize_factory_to_official(recipes[item_name].building_official)
        if bldg and bldg not in norm_slots:
            norm_slots[bldg] = DEFAULT_QUEUE_SLOTS_PER_BUILDING

    if not eligible_targets:
        return IdleRestockRoundPlan(
            actions=(),
            building_batches=(),
            demands={},
            skipped_reasons={},
            projected_inventory=dict(phys_inv),
            projected_in_progress=dict(in_prog),
            projected_free_queue_slots=dict(norm_slots),
            eligible_targets={},
        )

    total_locked: dict[str, int] = {}
    for key in set(res_inv.keys()) | set(pend_ing_res.keys()):
        total_locked[key] = res_inv.get(key, 0) + pend_ing_res.get(key, 0)

    free_inv: dict[str, int] = {}
    for key in set(phys_inv.keys()) | set(total_locked.keys()):
        free_inv[key] = max(0, phys_inv.get(key, 0) - total_locked.get(key, 0))

    depths = compute_crafted_depths(recipes)
    unblocked_instant_set = frozenset(
        it
        for it in instant_set
        if it in recipes
        and normalize_factory_to_official(recipes[it].building_official)
        not in blocked_slot1_bldg_set
    )
    demands = compute_cascade_demands(
        recipes,
        targets=eligible_targets,
        inventory=phys_inv,
        in_progress=in_prog,
        blocked_items=blocked_set,
        reserved_inventory=total_locked,
        external_available=free_inv,
        depths=depths,
        instant_items=unblocked_instant_set,
        physical_available=phys_inv,
    )

    skipped_reasons: dict[str, str] = {}
    for item_name, target in eligible_targets.items():
        if item_name in blocked_set:
            owned = phys_inv.get(item_name, 0)
            in_p = in_prog.get(item_name, 0)
            if owned + in_p < target:
                skipped_reasons[item_name] = "blocked"

    fresh_water_priority = (
        projection.factory.fresh_water.enabled
        and projection.factory.fresh_water.effective_stock > 0
    )

    # 秒产瓶颈料活跃下游保护：若 X 仍存在可立即消耗它的下游消费者，则暂缓在 X 所在建筑排非秒产，
    # 保持该厂可随时回补 X；待下游全部满槽生产中/满目标后自动放行该厂排本厂其他长耗时缺口。
    # 若该建筑处于队首阻塞状态，本轮本就无法秒产回补，不纳入暂缓保护，允许剩余到 5/6 的槽正常排长耗时。
    deferred_buildings: dict[str, str] = {}
    for item_name, demand in demands.items():
        if item_name not in instant_set or demand.downstream_need <= 0:
            continue
        if demand.building in blocked_slot1_bldg_set:
            continue
        consumers = find_active_instant_downstream_consumers(
            item_name,
            demands=demands,
            recipes=recipes,
            free_queue_slots_by_building=norm_slots,
            pending_gap_buildings=pending_gap_bldg_set,
            free_inventory=free_inv,
        )
        if consumers:
            deferred_buildings[demand.building] = item_name

    # 队首阻塞建筑内，若同时存在秒产与长耗时，保证该厂未满秒产无论深度均优先排在同厂长耗时前面。
    blocked_bldg_max_instant_depth: dict[str, int] = {}
    if blocked_slot1_bldg_set:
        for item_name, d in demands.items():
            if (
                d.total_need > 0
                and d.building in blocked_slot1_bldg_set
                and item_name in instant_set
            ):
                prev_d = blocked_bldg_max_instant_depth.get(d.building, -1)
                if d.depth > prev_d:
                    blocked_bldg_max_instant_depth[d.building] = d.depth

    def _action_sort_key(
        item_name: str,
    ) -> tuple[int, int, int, int, int, int, int, int, str]:
        d = demands[item_name]
        node = recipes[item_name]
        fw_rank = (
            0
            if (item_name == FRESH_WATER_ITEM and fresh_water_priority)
            else 1
        )
        bottleneck_rank = 0 if d.downstream_need > 0 else 1
        effective_stock = d.owned + d.in_progress
        slot_rank = node.slot if node.slot is not None else 999_999
        # 同深度内秒产优先于长耗时项，避免长耗时项先占满空槽饿死当页秒产（ADR-0016 当页秒产 10s 循环）
        instant_rank = 0 if item_name in instant_set else 1
        eff_depth = d.depth
        if (
            d.building in blocked_bldg_max_instant_depth
            and item_name not in instant_set
        ):
            eff_depth = max(eff_depth, blocked_bldg_max_instant_depth[d.building])
        return (
            eff_depth,
            instant_rank,
            fw_rank,
            bottleneck_rank,
            -d.downstream_need,
            effective_stock,
            d.owned,
            slot_rank,
            item_name,
        )

    ordered_candidates = sorted(demands.keys(), key=_action_sort_key)

    actions: list[IdleRestockAction] = []
    for item_name in ordered_candidates:
        demand = demands[item_name]
        if demand.total_need <= 0:
            continue

        node = recipes[item_name]
        building = demand.building
        is_instant = (item_name in instant_set) and (
            building not in blocked_slot1_bldg_set
        )

        # 秒产瓶颈料活跃下游保护：非秒产长耗时项在同厂存在活跃待消耗秒产下游时暂缓，
        # 避免长耗时项占满该厂 6 槽导致秒产回补被饿死。
        if not is_instant:
            defer_reason = deferred_buildings.get(building)
            if defer_reason is not None:
                skipped_reasons[item_name] = (
                    f"deferred_for_active_instant_downstream:{defer_reason}"
                )
                continue

        # 动态读取当前物理库存与在产（支持同圈内低层秒产后库存实时变化）
        current_owned = phys_inv.get(item_name, 0)
        current_in_prog = in_prog.get(item_name, 0)
        current_headroom = max(0, demand.stock_cap - current_owned - current_in_prog)
        if current_headroom <= 0:
            skipped_reasons[item_name] = "at_stock_cap"
            continue

        raw_free_slots = norm_slots.get(building, DEFAULT_QUEUE_SLOTS_PER_BUILDING)
        if is_instant:
            if raw_free_slots <= 0:
                skipped_reasons[item_name] = "no_free_slots"
                continue
            slot_budget = current_headroom
        else:
            reserved_slot = max(
                DEFAULT_IDLE_RESTOCK_RESERVE_SLOTS,
                1 if building in pending_gap_bldg_set else 0,
            )
            effective_free_slots = max(0, raw_free_slots - reserved_slot)
            if effective_free_slots <= 0:
                skipped_reasons[item_name] = (
                    "reserved_slot_for_pending_gap"
                    if (raw_free_slots > 0 and building in pending_gap_bldg_set)
                    else (
                        "reserved_empty_slot"
                        if (raw_free_slots > 0 and reserved_slot > 0)
                        else "no_free_slots"
                    )
                )
                continue
            slot_budget = effective_free_slots

        desired_qty = min(current_headroom, demand.total_need, slot_budget)
        if desired_qty <= 0:
            continue

        max_by_ingredients = desired_qty
        missing_ingredient: str | None = None
        # 秒产补充优先于其他订单需求（除非队首被非秒产堵塞导致 is_instant=False）：
        # 畅通秒产直接按物理库存 phys_inv 计算可用原料，不受订单预留 total_locked 节流；
        # 非秒产与队首阻塞厂仍严格遵守 free_inv（扣除订单预留）单向礼让。
        ing_source_inv = phys_inv if is_instant else free_inv
        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            avail = ing_source_inv.get(ing_name, 0)
            possible = avail // per_unit
            if possible < max_by_ingredients:
                max_by_ingredients = possible
                if possible == 0 and missing_ingredient is None:
                    missing_ingredient = ing_name

        if max_by_ingredients <= 0:
            skipped_reasons[item_name] = (
                f"insufficient_ingredient:{missing_ingredient}"
                if missing_ingredient
                else "insufficient_ingredient"
            )
            continue

        qty = max_by_ingredients
        consumed: list[tuple[str, int]] = []
        for ing_name, per_unit in node.ingredients:
            if per_unit <= 0:
                continue
            used = qty * per_unit
            phys_inv[ing_name] = max(0, phys_inv.get(ing_name, 0) - used)
            free_inv[ing_name] = max(
                0, phys_inv[ing_name] - total_locked.get(ing_name, 0)
            )
            consumed.append((ing_name, used))

        if is_instant:
            phys_inv[item_name] = phys_inv.get(item_name, 0) + qty
            free_inv[item_name] = max(
                0, phys_inv[item_name] - total_locked.get(item_name, 0)
            )
        else:
            in_prog[item_name] = in_prog.get(item_name, 0) + qty
            norm_slots[building] = max(0, raw_free_slots - qty)

        actions.append(
            IdleRestockAction(
                item=item_name,
                building=building,
                depth=demand.depth,
                quantity=qty,
                is_instant=is_instant,
                slot=node.slot,
                self_gap=demand.self_gap,
                downstream_need=demand.downstream_need,
                consumed_ingredients=tuple(consumed),
            )
        )

    actions_tuple = tuple(actions)
    action_batch_depths = tuple(
        max(act.depth, blocked_bldg_max_instant_depth[act.building])
        if (
            act.building in blocked_bldg_max_instant_depth
            and act.item not in instant_set
        )
        else act.depth
        for act in actions_tuple
    )
    building_batches = _build_building_batches(
        actions_tuple,
        recipes,
        building_visit_order=building_visit_order,
        action_batch_depths=action_batch_depths,
    )

    return IdleRestockRoundPlan(
        actions=actions_tuple,
        building_batches=building_batches,
        demands=demands,
        skipped_reasons=skipped_reasons,
        projected_inventory=dict(phys_inv),
        projected_in_progress=dict(in_prog),
        projected_free_queue_slots=dict(norm_slots),
        eligible_targets=eligible_targets,
    )


def _compute_remaining_unmet_targets(
    eligible_targets: Mapping[str, int],
    inventory: Mapping[str, int],
    in_progress: Mapping[str, int],
    blocked_set: frozenset[str],
) -> dict[str, int]:
    unmet: dict[str, int] = {}
    for item_name, target in eligible_targets.items():
        if item_name in blocked_set:
            continue
        gap = max(0, target - (inventory.get(item_name, 0) + in_progress.get(item_name, 0)))
        if gap > 0:
            unmet[item_name] = gap
    return unmet


def simulate_idle_restock_plan(
    projection: SchedulingProjection,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    *,
    inventory: Mapping[str, int] | None = None,
    in_progress: Mapping[str, int] | None = None,
    free_queue_slots_by_building: Mapping[str, int] | None = None,
    instant_items: Collection[str] = (),
    building_levels: Mapping[str, int] | None = None,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    reserved_inventory: Mapping[str, int] | None = None,
    pending_gap_buildings: Collection[str] | None = None,
    pending_ingredient_reservations: Mapping[str, int] | None = None,
    blocked_items: Collection[str] | None = None,
    building_visit_order: Sequence[str] | None = None,
    slot1_blocked_buildings: Collection[str] | None = None,
    max_rounds: int = DEFAULT_IDLE_RESTOCK_MAX_ROUNDS,
) -> IdleRestockSimulationResult:
    """多轮有界内存推演：验证 stockCap=50 反复补产消耗、整圈零增量即停与 max_rounds 封顶收敛。"""
    cur_inv = _normalize_item_int_map(inventory)
    cur_in_prog = _normalize_item_int_map(in_progress)
    cur_slots = _normalize_building_int_map(free_queue_slots_by_building)
    blocked_set = _normalize_item_set(blocked_items)

    eligible_targets = resolve_idle_restock_targets(
        projection,
        recipes,
        building_levels=building_levels,
        unlocked_items_by_building=unlocked_items_by_building,
    )
    for item_name in eligible_targets:
        bldg = normalize_factory_to_official(recipes[item_name].building_official)
        if bldg and bldg not in cur_slots:
            cur_slots[bldg] = DEFAULT_QUEUE_SLOTS_PER_BUILDING

    if not eligible_targets or max_rounds <= 0:
        return IdleRestockSimulationResult(
            rounds=(),
            stop_reason="disabled",
            final_inventory=dict(cur_inv),
            final_in_progress=dict(cur_in_prog),
            final_free_queue_slots=dict(cur_slots),
            total_crafted_by_item={},
            remaining_unmet_targets=_compute_remaining_unmet_targets(
                eligible_targets, cur_inv, cur_in_prog, blocked_set
            ),
            last_skipped_reasons={},
        )

    rounds: list[IdleRestockRoundPlan] = []
    total_crafted: dict[str, int] = {}
    last_skipped: dict[str, str] = {}
    stop_reason: SimulationStopReason = "max_rounds_reached"

    for _round_idx in range(max_rounds):
        round_plan = plan_idle_restock_round(
            projection,
            recipes,
            inventory=cur_inv,
            in_progress=cur_in_prog,
            free_queue_slots_by_building=cur_slots,
            instant_items=instant_items,
            building_levels=building_levels,
            unlocked_items_by_building=unlocked_items_by_building,
            reserved_inventory=reserved_inventory,
            pending_gap_buildings=pending_gap_buildings,
            pending_ingredient_reservations=pending_ingredient_reservations,
            blocked_items=blocked_set,
            building_visit_order=building_visit_order,
            slot1_blocked_buildings=slot1_blocked_buildings,
        )
        last_skipped = dict(round_plan.skipped_reasons)
        if not round_plan.has_progress:
            unmet_now = _compute_remaining_unmet_targets(
                eligible_targets, cur_inv, cur_in_prog, blocked_set
            )
            stop_reason = (
                "all_targets_satisfied" if not unmet_now else "zero_progress"
            )
            break

        rounds.append(round_plan)
        for action in round_plan.actions:
            total_crafted[action.item] = (
                total_crafted.get(action.item, 0) + action.quantity
            )
        cur_inv = dict(round_plan.projected_inventory)
        cur_in_prog = dict(round_plan.projected_in_progress)
        cur_slots = dict(round_plan.projected_free_queue_slots)
    else:
        unmet_after = _compute_remaining_unmet_targets(
            eligible_targets, cur_inv, cur_in_prog, blocked_set
        )
        stop_reason = (
            "all_targets_satisfied" if not unmet_after else "max_rounds_reached"
        )

    remaining_unmet = _compute_remaining_unmet_targets(
        eligible_targets, cur_inv, cur_in_prog, blocked_set
    )
    return IdleRestockSimulationResult(
        rounds=tuple(rounds),
        stop_reason=stop_reason,
        final_inventory=dict(cur_inv),
        final_in_progress=dict(cur_in_prog),
        final_free_queue_slots=dict(cur_slots),
        total_crafted_by_item=total_crafted,
        remaining_unmet_targets=remaining_unmet,
        last_skipped_reasons=last_skipped,
    )


__all__ = [
    "BuildingRestockBatch",
    "DEFAULT_IDLE_RESTOCK_MAX_ROUNDS",
    "DEFAULT_IDLE_RESTOCK_RESERVE_SLOTS",
    "DEFAULT_QUEUE_SLOTS_PER_BUILDING",
    "EXCLUDED_IDLE_RESTOCK_BUILDINGS",
    "FRESH_WATER_ITEM",
    "IdleRestockAction",
    "IdleRestockRoundPlan",
    "IdleRestockSimulationResult",
    "ItemCascadeDemand",
    "SimulationStopReason",
    "compute_cascade_demands",
    "compute_crafted_depths",
    "find_active_instant_downstream_consumers",
    "plan_idle_restock_round",
    "resolve_idle_restock_targets",
    "simulate_idle_restock_plan",
]
