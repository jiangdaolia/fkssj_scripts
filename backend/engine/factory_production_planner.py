"""纯领域统一工厂生产规划器（ADR-0020 / ADR-0024 / ADR-0026 / ADR-0027 / ADR-0039 / Issue #155 / #157 / #181 / #188 / #204）。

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
- 单向依赖 `factory_planner_common` 公共规划原语与 `factory_progress_ledger` 进厂判空原语，
  与 `factory_wave2_planner`（第 2 波多厂离线规划器）零互相导入、零跨文件私有符号引用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Mapping, Sequence

from backend.engine.core.demand_table import (
    OrderedDemandRow as OrderedDemandRow,
)
from backend.engine.demand_deduction_planner import (
    HigherPriorityForbiddenCache as HigherPriorityForbiddenCache,
    PriorityDeductedDemandPlan as PriorityDeductedDemandPlan,
    compute_factory_deducted_demands as compute_factory_deducted_demands,
    compute_higher_priority_forbidden_items as compute_higher_priority_forbidden_items,
    compute_priority_deducted_demands as compute_priority_deducted_demands,
)
from backend.engine.factory_planner_common import (
    DEFAULT_QUEUE_CAPACITY as DEFAULT_QUEUE_CAPACITY,
    DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT as DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT,
    DEFAULT_RESTOCK_TOP_TIER_WEIGHT as DEFAULT_RESTOCK_TOP_TIER_WEIGHT,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS as EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    FRESH_WATER_ITEM as FRESH_WATER_ITEM,
    ConsumedInstantRefillPlan as ConsumedInstantRefillPlan,
    CycleStopReason as CycleStopReason,
    EmptyBuildingCyclePlan as EmptyBuildingCyclePlan,
    NextItemDecision as NextItemDecision,
    PlannedQueueStep as PlannedQueueStep,
    PriorityTier as PriorityTier,
    QueuedInstantSlotAction as QueuedInstantSlotAction,
    collect_consumed_instant_refills as collect_consumed_instant_refills,
    compute_building_restock_tier_weights as compute_building_restock_tier_weights,
    compute_crafted_depths as compute_crafted_depths,
    compute_factory_demand_plan as compute_factory_demand_plan,
    compute_restock_cascade_demands,
    compute_restock_forbidden_items as compute_restock_forbidden_items,
    has_enough_ingredients,
    has_forbidden_ingredient as has_forbidden_ingredient,
    is_non_instant_yielded_by_demand_table as is_non_instant_yielded_by_demand_table,
    item_consumes_instant_via_chain,
    item_effective_cap,
    list_unfulfilled_building_instant_items as list_unfulfilled_building_instant_items,
    normalize_building_item_sets,
    normalize_building_set,
    normalize_item_int_map,
    normalize_item_set,
    plan_empty_building_cycle as plan_empty_building_cycle,
    resolve_cycle_overshoot_policy as resolve_cycle_overshoot_policy,
    resolve_eligible_regular_nodes,
    resolve_regular_factory_targets as resolve_regular_factory_targets,
    select_next_item_for_empty_building as select_next_item_for_empty_building,
    slot_sort_key,
)
from backend.engine.factory_progress_ledger import (
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S as DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S as DEFAULT_MIN_BATCH_DURATION_S,
    EntryQueueClassification as EntryQueueClassification,
    classify_entry_queue_snapshot as classify_entry_queue_snapshot,
    is_single_unlocked_item_building as is_single_unlocked_item_building,
    is_terminal_factory_building as is_terminal_factory_building,
)
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)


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
    disabled_set = normalize_building_set(disabled_factories)
    if (
        not norm_bldg
        or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
        or norm_bldg in disabled_set
    ):
        return ()

    eligible = resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    instant_set = normalize_item_set(permanent_instant_items)
    work_raw = normalize_item_int_map(raw_inventory)
    in_prog = normalize_item_int_map(in_progress_by_item)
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
            slot_sort_key(pair[1]),
            pair[0],
        )
    )

    actions: list[InstantTopUpAction] = []
    for item, node in building_instants:
        item_cap = item_effective_cap(node, stock_cap)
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
    disabled_set = normalize_building_set(disabled_factories)
    if (
        not norm_bldg
        or norm_bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
        or norm_bldg in disabled_set
    ):
        return ()

    eligible = resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    instant_set = normalize_item_set(permanent_instant_items)
    work_raw = normalize_item_int_map(raw_inventory)
    work_in_prog = normalize_item_int_map(in_progress_by_item)
    depths = compute_crafted_depths(recipes)
    rows_tuple = tuple(demand_rows or ())
    forbidden_cache = HigherPriorityForbiddenCache(rows_tuple, recipes=recipes)
    forbidden_for_restock = forbidden_cache.for_restock()

    allowed_set = normalize_item_set(allowed_items) if allowed_items is not None else None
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
        ds_map = normalize_item_int_map(downstream_needs)
    else:
        cascade = compute_restock_cascade_demands(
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
            item_cap = item_effective_cap(node, stock_cap)
            target = min(max(0, int(targets.get(item, 0))), item_cap)
            if target <= 0:
                continue
            current_total = work_raw.get(item, 0) + work_in_prog.get(item, 0)
            gap = target - current_total
            if gap <= 0 or current_total >= item_cap:
                continue
            if not has_enough_ingredients(node, work_raw):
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
                slot_sort_key(node),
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
    disabled_set = normalize_building_set(disabled_factories)
    instant_set = normalize_item_set(permanent_instant_items)
    inv_map = normalize_item_int_map(raw_inventory)
    in_prog = normalize_item_int_map(in_progress_by_item)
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

    eligible = resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    norm_potentials = (
        normalize_building_item_sets(potential_items_by_building)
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
                if item_consumes_instant_via_chain(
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
