"""纯领域第 2 波多厂离线规划与从短到长排序模块（ADR-0024 / Issue #181）。

职责边界：
- 零视觉、零 IO、零 asyncio、零调度器耦合；全部对外接口为纯函数与不可变 dataclass。
- 基于 Wave 1 收敛后的全厂快照在内存中模拟第 2 波多厂分配：
  - 区分固定消耗原料（基础原料/农作物/非秒产/非空厂产物，跨厂真实扣减）与
    可原地自补的空厂已知秒产（不跨厂永久扣光，也不凭空捏造 0 库存）；
  - 严守「非满库存必在产」底线：当共享固定原料被更短建筑耗尽后，仍存在未耗尽原料且未满库存
    替代候选项的空厂会自动回退选中替代项并纳入第 2 波访问，绝不整座丢弃；
  - 自动跳过 0 计划工作的建筑；
  - 按补完货后预计总队列时长从短到长排序：
    已知/估算 `<= 5 分钟` 升序 -> 无配方参考耗时的未知第 1 槽 -> 已知/估算 `> 5 分钟` 升序；
    同档且时长相等时按双向环上最短步数离当前建筑更近优先（再按建筑名稳定破平）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from fractions import Fraction
from typing import TYPE_CHECKING, Collection, Mapping, Sequence

from backend.engine.core.demand_table import OrderedDemandRow
from backend.engine.factory_progress_ledger import (
    DEFAULT_MIN_BATCH_DURATION_S,
    FactoryDailyCalibration,
)
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
    normalize_factory_to_official,
)

if TYPE_CHECKING:
    from backend.engine.factory_production_planner import EmptyBuildingCyclePlan

_DEFAULT_RING_FALLBACK_DISTANCE: int = 999_999
_DURATION_EPSILON_S: float = 1e-9
DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT: Fraction = Fraction(3, 1)
DEFAULT_RESTOCK_TOP_TIER_WEIGHT: Fraction = Fraction(1, 1)


def compute_building_restock_tier_weights(
    building_items: Sequence[tuple[str, RecipeNode]],
    *,
    permanent_instant_items: Collection[str] = (),
    bottom_weight: Fraction = DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT,
    top_weight: Fraction = DEFAULT_RESTOCK_TOP_TIER_WEIGHT,
) -> dict[str, Fraction]:
    """计算单座常规厂内已解锁非秒产的底层倾斜权重（默认 3:1 线性递减）。

    规则：
    - 先剥离已知永久秒产（秒产在空厂原地补满，不参与非秒产闲时排队）；
    - 对剩余非秒产按解锁阶位（`unlock_level` 升序 -> `slot` 升序 -> 物品名）排序；
    - 仅剩 `<= 1` 个非秒产时权重为 `1`；否则从第 0 位 `bottom_weight`（默认 `3`）
      线性递减至末位 `top_weight`（默认 `1`），全程使用精确 `Fraction`。
    """
    instant_set = frozenset(
        str(x).strip() for x in permanent_instant_items if str(x).strip()
    )
    non_instants = sorted(
        (
            (item, node)
            for item, node in building_items
            if item not in instant_set
        ),
        key=lambda pair: (
            pair[1].unlock_level if pair[1].unlock_level is not None else 999_999,
            pair[1].slot if pair[1].slot is not None else 999_999,
            pair[0],
        ),
    )
    count = len(non_instants)
    if count == 0:
        return {}
    if count == 1:
        return {non_instants[0][0]: Fraction(1, 1)}

    span = Fraction(bottom_weight) - Fraction(top_weight)
    denom = count - 1
    return {
        item: Fraction(top_weight) + span * Fraction(denom - idx, denom)
        for idx, (item, _) in enumerate(non_instants)
    }


class Wave2SortBucket(IntEnum):
    """第 2 波离线排序分档（按补完货后预计总时长从短到长）。"""

    KNOWN_WITHIN_CAP = 0
    UNKNOWN_NO_REFERENCE = 1
    KNOWN_OVER_CAP = 2


@dataclass(frozen=True)
class Wave2BuildingSnapshot:
    """Wave 1 收敛后冻结的单座常规生产建筑队列状态快照。"""

    building: str
    is_empty: bool
    occupied_slots: int = 0
    known_remaining_s: float = 0.0
    has_unknown_slot: bool = False


@dataclass(frozen=True)
class Wave2BuildingPlan:
    """第 2 波单座待访问常规生产建筑的离线规划与排序键。"""

    building: str
    is_empty: bool
    cycle_plan: EmptyBuildingCyclePlan
    planned_total_s: float | None
    sort_bucket: Wave2SortBucket
    sort_duration_s: float
    ring_distance: int
    dependency_rank: int = 0


def compute_ring_shortest_distance(
    ring_order: Sequence[str],
    current_building: str | None,
    target_building: str,
) -> int:
    """计算双向环上从 `current_building` 到 `target_building` 的最短步数。"""
    norm_cur = (
        normalize_factory_to_official(str(current_building))
        if current_building is not None and str(current_building).strip()
        else ""
    )
    norm_tgt = normalize_factory_to_official(str(target_building))
    if norm_cur and norm_tgt and norm_cur == norm_tgt:
        return 0

    index_map: dict[str, int] = {}
    ordered_unique: list[str] = []
    for raw_name in ring_order:
        official = normalize_factory_to_official(str(raw_name))
        if official and official not in index_map:
            index_map[official] = len(ordered_unique)
            ordered_unique.append(official)

    n = len(ordered_unique)
    if (
        n <= 0
        or not norm_cur
        or not norm_tgt
        or norm_cur not in index_map
        or norm_tgt not in index_map
    ):
        return _DEFAULT_RING_FALLBACK_DISTANCE

    cur_idx = index_map[norm_cur]
    tgt_idx = index_map[norm_tgt]
    return min((tgt_idx - cur_idx) % n, (cur_idx - tgt_idx) % n)


def _estimate_unknown_slot1_duration_s(
    item: str,
    *,
    recipes: Mapping[str, RecipeNode],
    daily_calibration: FactoryDailyCalibration | None,
) -> float | None:
    """为第 1 槽耗时未知项估算排序参考耗时（基于配方原始耗时与减时/加速校准，无参考返回 None）。"""
    node = recipes.get(item)
    base_s: float | None = None
    if node is not None and node.duration_seconds is not None:
        base_s = float(node.duration_seconds)
    elif daily_calibration is not None:
        raw_base = daily_calibration.base_durations_s.get(item)
        if raw_base is not None:
            base_s = float(raw_base)
    if base_s is None:
        return None
    if daily_calibration is None:
        return max(0.0, base_s)
    speed = max(0.0, float(daily_calibration.speed_bonus_ratio))
    reduction = max(0.0, float(daily_calibration.fixed_reduction_secs))
    return max(0.0, base_s / (1.0 + speed) - reduction)


def _resolve_wave2_sort_metrics(
    cycle_plan: EmptyBuildingCyclePlan,
    *,
    recipes: Mapping[str, RecipeNode],
    daily_calibration: FactoryDailyCalibration | None,
    max_batch_seconds: float,
) -> tuple[float | None, Wave2SortBucket, float]:
    """计算 `(planned_total_s, sort_bucket, sort_duration_s)`。

    分档规则：
    - `Wave2SortBucket.KNOWN_WITHIN_CAP` (`0`)：已知总时长或未知第 1 槽参考估算 `<= max_batch_seconds`；
    - `Wave2SortBucket.UNKNOWN_NO_REFERENCE` (`1`)：无配方参考耗时的未知第 1 槽（排在 `<= 5 分钟` 与 `> 5 分钟` 之间）；
    - `Wave2SortBucket.KNOWN_OVER_CAP` (`2`)：已知总时长或未知第 1 槽参考估算 `> max_batch_seconds`。
    """
    cap_s = max(0.0, float(max_batch_seconds))
    if cycle_plan.steps:
        total_s = max(0.0, float(cycle_plan.estimated_claim_duration_s))
        bucket = (
            Wave2SortBucket.KNOWN_WITHIN_CAP
            if total_s <= cap_s + _DURATION_EPSILON_S
            else Wave2SortBucket.KNOWN_OVER_CAP
        )
        return total_s, bucket, total_s

    probe_item = cycle_plan.probe_slot1_item
    if probe_item is not None:
        est_s = _estimate_unknown_slot1_duration_s(
            probe_item,
            recipes=recipes,
            daily_calibration=daily_calibration,
        )
        if est_s is None:
            return None, Wave2SortBucket.UNKNOWN_NO_REFERENCE, cap_s
        bucket = (
            Wave2SortBucket.KNOWN_WITHIN_CAP
            if est_s <= cap_s + _DURATION_EPSILON_S
            else Wave2SortBucket.KNOWN_OVER_CAP
        )
        return est_s, bucket, est_s

    return 0.0, Wave2SortBucket.KNOWN_WITHIN_CAP, 0.0


def _wave2_plan_sort_key(plan: Wave2BuildingPlan) -> tuple[int, int, float, int, str]:
    return (
        plan.dependency_rank,
        plan.sort_bucket,
        plan.sort_duration_s,
        plan.ring_distance,
        plan.building,
    )


def list_unfulfilled_building_instant_items(
    building: str,
    *,
    recipes: Mapping[str, RecipeNode] = DEFAULT_RECIPE_CATALOG,
    targets: Mapping[str, int],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int] | None = None,
    permanent_instant_items: Collection[str] = (),
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    disabled_factories: Collection[str] = (),
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    demand_rows: Sequence[OrderedDemandRow] | None = None,
    demand_produce_enabled: bool = True,
) -> tuple[str, ...]:
    """列出常规生产建筑中当前库存+在产低于生效目标水位的全部已知秒产（不按内存原料预过滤，供详情卡校真）。"""
    from backend.engine.factory_production_planner import (
        EXCLUDED_REGULAR_FACTORY_BUILDINGS,
        _item_effective_cap,
        _normalize_building_set,
        _normalize_item_int_map,
        _normalize_item_set,
        _resolve_eligible_regular_nodes,
        _slot_sort_key,
        compute_crafted_depths,
        compute_factory_demand_plan,
    )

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

    unfulfilled: list[str] = []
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
        if current_total < eff_target:
            unfulfilled.append(item)
    return tuple(unfulfilled)


def _compute_potential_instant_consumers(
    normalized_snaps: Sequence[Wave2BuildingSnapshot],
    *,
    recipes: Mapping[str, RecipeNode],
    unlocked_items_by_building: Mapping[str, Collection[str]] | None,
    disabled_factories: Collection[str],
    keep_stock: int,
    fresh_water_stock: int,
    stock_cap: int,
    demand_produce_enabled: bool,
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int],
    demand_net_map: Mapping[str, int],
    instant_set: frozenset[str],
) -> dict[str, set[str]]:
    """计算潜在依赖安全图：`directed_consumers[u]` = 未满目标水位的非秒产可能消费空厂 `u` 秒产的其余厂。"""
    from backend.engine.factory_production_planner import (
        FRESH_WATER_ITEM,
        _item_consumes_instant_via_chain,
        _resolve_eligible_regular_nodes,
        resolve_regular_factory_targets,
    )

    if not instant_set or len(normalized_snaps) <= 1:
        return {}

    eligible = _resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
    )
    targets = resolve_regular_factory_targets(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
        keep_stock=keep_stock,
        fresh_water_stock=fresh_water_stock,
        stock_cap=stock_cap,
    )

    empty_bldgs = [s.building for s in normalized_snaps if s.is_empty]
    all_bldgs = [s.building for s in normalized_snaps]
    instants_by_empty_bldg: dict[str, frozenset[str]] = {}
    for bldg in empty_bldgs:
        b_inst = frozenset(
            item
            for item, node in eligible.items()
            if normalize_factory_to_official(node.building_official) == bldg
            and item in instant_set
        )
        if b_inst:
            instants_by_empty_bldg[bldg] = b_inst

    if not instants_by_empty_bldg:
        return {}

    potentials_by_bldg: dict[str, tuple[str, ...]] = {}
    for bldg in all_bldgs:
        cands: list[str] = []
        for item, node in eligible.items():
            if normalize_factory_to_official(node.building_official) != bldg:
                continue
            if item in instant_set:
                continue
            cur_total = raw_inventory.get(item, 0) + in_progress_by_item.get(item, 0)
            has_order = demand_produce_enabled and demand_net_map.get(item, 0) > 0
            target = targets.get(item, 0)
            has_fw = item == FRESH_WATER_ITEM and fresh_water_stock > cur_total
            if has_order or has_fw or (keep_stock > 0 and cur_total < target):
                cands.append(item)
        potentials_by_bldg[bldg] = tuple(cands)

    directed_consumers: dict[str, set[str]] = {b: set() for b in all_bldgs}
    for u, u_instants in instants_by_empty_bldg.items():
        memo: dict[str, bool] = {}
        for v in all_bldgs:
            if v == u:
                continue
            for item in potentials_by_bldg.get(v, ()):
                if _item_consumes_instant_via_chain(
                    item, u_instants, recipes, instant_set, memo
                ):
                    directed_consumers[u].add(v)
                    break

    return directed_consumers


def _compute_dependency_layers(
    active_buildings: Collection[str],
    directed_consumers: Mapping[str, set[str]],
) -> dict[str, int]:
    """基于消费关系计算每座活跃厂的依赖层级（0=无活跃下游消费厂，层级越大越靠后排）。"""
    active_set = set(active_buildings)
    if not active_set:
        return {}
    layers: dict[str, int] = {}
    remaining = set(active_set)
    layer_idx = 0
    while remaining:
        unconstrained = [
            b
            for b in remaining
            if not (directed_consumers.get(b, set()) & remaining)
        ]
        if not unconstrained:
            # 极端自定义有环配方兜底：按剩余活跃消费者数最少破环
            min_deg = min(
                len(directed_consumers.get(b, set()) & remaining) for b in remaining
            )
            unconstrained = [
                b
                for b in remaining
                if len(directed_consumers.get(b, set()) & remaining) == min_deg
            ]
        for b in unconstrained:
            layers[b] = layer_idx
            remaining.remove(b)
        layer_idx += 1
    return layers


def plan_wave2_buildings(
    buildings: Sequence[Wave2BuildingSnapshot],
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
    daily_calibration: FactoryDailyCalibration | None = None,
    ring_order: Sequence[str] = (),
    current_building: str | None = None,
    max_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    queue_capacity: int = 6,
) -> tuple[Wave2BuildingPlan, ...]:
    """纯内存第 2 波多厂离线规划与按预计总队列时长从短到长排序。"""
    from backend.engine.factory_production_planner import (
        EXCLUDED_REGULAR_FACTORY_BUILDINGS,
        compute_factory_demand_plan,
        plan_empty_building_cycle,
    )

    disabled_set = {
        official
        for name in disabled_factories
        if (official := normalize_factory_to_official(str(name)))
    }
    instant_set = frozenset(
        str(item).strip() for item in permanent_instant_items if str(item).strip()
    )

    normalized_snaps: list[Wave2BuildingSnapshot] = []
    seen_buildings: set[str] = set()
    for snap in buildings:
        official = normalize_factory_to_official(str(snap.building))
        if (
            not official
            or official in seen_buildings
            or official in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or official in disabled_set
        ):
            continue
        seen_buildings.add(official)
        normalized_snaps.append(
            Wave2BuildingSnapshot(
                building=official,
                is_empty=bool(snap.is_empty),
                occupied_slots=0 if snap.is_empty else max(1, int(snap.occupied_slots)),
                known_remaining_s=(
                    0.0 if snap.is_empty else max(0.0, float(snap.known_remaining_s))
                ),
                has_unknown_slot=(False if snap.is_empty else bool(snap.has_unknown_slot)),
            )
        )

    if not normalized_snaps:
        return ()

    empty_regular_buildings = frozenset(
        snap.building for snap in normalized_snaps if snap.is_empty
    )
    regenerable_instants: set[str] = set()
    for item_name in instant_set:
        node = recipes.get(item_name)
        if node is None or node.category != "crafted":
            continue
        src_bldg = normalize_factory_to_official(node.building_official)
        if src_bldg and src_bldg in empty_regular_buildings:
            regenerable_instants.add(item_name)

    ring_distances = {
        snap.building: compute_ring_shortest_distance(
            ring_order, current_building, snap.building
        )
        for snap in normalized_snaps
    }

    sim_raw: dict[str, int] = {
        str(k).strip(): max(0, int(v))
        for k, v in (raw_inventory or {}).items()
        if str(k).strip()
    }
    sim_in_prog: dict[str, int] = {
        str(k).strip(): max(0, int(v))
        for k, v in (in_progress_by_item or {}).items()
        if str(k).strip()
    }
    rows_tuple = tuple(demand_rows or ())

    effective_known_durations: Mapping[str, float] | None = daily_known_durations_s
    if effective_known_durations is None and daily_calibration is not None:
        effective_known_durations = {
            k: float(v)
            for k, v in daily_calibration.observed_effective_durations_s.items()
            if v is not None and float(v) > 0.0
        }

    initial_demand_net_map: Mapping[str, int] = (
        compute_factory_demand_plan(
            rows_tuple,
            raw_inventory=sim_raw,
            in_progress_by_item=sim_in_prog,
            recipes=recipes,
        ).crafted_net_demands
        if (demand_produce_enabled and rows_tuple)
        else {}
    )
    directed_consumers = _compute_potential_instant_consumers(
        normalized_snaps,
        recipes=recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled_factories,
        keep_stock=keep_stock,
        fresh_water_stock=fresh_water_stock,
        stock_cap=stock_cap,
        demand_produce_enabled=demand_produce_enabled,
        raw_inventory=sim_raw,
        in_progress_by_item=sim_in_prog,
        demand_net_map=initial_demand_net_map,
        instant_set=instant_set,
    )

    pending_snaps: list[Wave2BuildingSnapshot] = list(normalized_snaps)
    planned_results: list[Wave2BuildingPlan] = []
    cap_seconds = max(0.0, float(max_batch_seconds))
    cap_slots = max(0, int(queue_capacity))

    while pending_snaps:
        raw_candidates: list[
            tuple[Wave2BuildingSnapshot, EmptyBuildingCyclePlan, float | None, Wave2SortBucket, float]
        ] = []
        for snap in pending_snaps:
            cycle_plan = plan_empty_building_cycle(
                snap.building,
                recipes=recipes,
                unlocked_items_by_building=unlocked_items_by_building,
                disabled_factories=disabled_factories,
                keep_stock=keep_stock,
                fresh_water_stock=fresh_water_stock,
                stock_cap=stock_cap,
                demand_produce_enabled=demand_produce_enabled,
                raw_inventory=sim_raw,
                in_progress_by_item=sim_in_prog,
                demand_rows=rows_tuple,
                permanent_instant_items=instant_set,
                daily_known_durations_s=effective_known_durations,
                daily_non_instant_items=daily_non_instant_items,
                empty_buildings=empty_regular_buildings,
                min_batch_seconds=cap_seconds,
                queue_capacity=cap_slots,
                initial_occupied_slots=snap.occupied_slots,
                initial_accumulated_s=snap.known_remaining_s,
                initial_has_unknown_slot=snap.has_unknown_slot,
            )
            if not cycle_plan.steps and cycle_plan.probe_slot1_item is None:
                continue

            planned_total_s, sort_bucket, sort_duration_s = _resolve_wave2_sort_metrics(
                cycle_plan,
                recipes=recipes,
                daily_calibration=daily_calibration,
                max_batch_seconds=cap_seconds,
            )
            raw_candidates.append(
                (snap, cycle_plan, planned_total_s, sort_bucket, sort_duration_s)
            )

        if not raw_candidates:
            break

        active_buildings = [item[0].building for item in raw_candidates]
        dep_layers = _compute_dependency_layers(active_buildings, directed_consumers)
        round_candidates = [
            Wave2BuildingPlan(
                building=snap.building,
                is_empty=snap.is_empty,
                cycle_plan=cycle_plan,
                planned_total_s=planned_total_s,
                sort_bucket=sort_bucket,
                sort_duration_s=sort_duration_s,
                ring_distance=ring_distances[snap.building],
                dependency_rank=dep_layers.get(snap.building, 0),
            )
            for snap, cycle_plan, planned_total_s, sort_bucket, sort_duration_s in raw_candidates
        ]

        best = min(round_candidates, key=_wave2_plan_sort_key)
        planned_results.append(best)
        pending_snaps = [s for s in pending_snaps if s.building != best.building]

        # 仅跨厂扣减固定消耗原料（基础原料/农作物/非秒产/非空厂产物）；
        # 空厂已知秒产可原地自补，不跨厂永久扣光，避免误杀仍有可造替代项的空厂。
        for ing_name, qty in best.cycle_plan.consumed_ingredients.items():
            if qty > 0 and ing_name not in regenerable_instants:
                sim_raw[ing_name] = max(0, sim_raw.get(ing_name, 0) - qty)

        for step in best.cycle_plan.steps:
            sim_in_prog[step.item] = sim_in_prog.get(step.item, 0) + 1

    # 用最终入选建筑集合重算稳定依赖层级，确保执行期平局破平绝不越过上游依赖边
    final_layers = _compute_dependency_layers(
        [p.building for p in planned_results], directed_consumers
    )
    return tuple(
        replace(p, dependency_rank=final_layers.get(p.building, 0))
        for p in planned_results
    )


def resolve_cycle_overshoot_policy(
    building: str,
    *,
    occupied_slots: int,
    recipes: Mapping[str, RecipeNode],
    targets: Mapping[str, int],
    raw_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int] | None,
    permanent_instant_items: Collection[str],
    unlocked_items_by_building: Mapping[str, Collection[str]] | None,
    disabled_factories: Collection[str],
    stock_cap: int,
    demand_rows: Sequence[OrderedDemandRow] | None,
    demand_produce_enabled: bool,
) -> tuple[bool, bool]:
    """返回 `(allow_overshoot_cycle, yield_for_same_building_instant)`。

    - 单解锁品厂或当前已解锁 DAG 无下游终端厂允许排至恰好覆盖周期即停；
    - 混有秒产的无下游多品厂在非空续排时若同厂存在秒产缺口，本轮不续杯以便跑空原地刷秒产。
    """
    from backend.engine.factory_progress_ledger import (
        is_single_unlocked_item_building,
        is_terminal_factory_building,
    )

    is_single = is_single_unlocked_item_building(
        building,
        unlocked_items_by_building=unlocked_items_by_building,
        recipes=recipes,
    )
    is_terminal = is_terminal_factory_building(
        building,
        unlocked_items_by_building=unlocked_items_by_building,
        recipes=recipes,
    )
    yield_for_instant = (
        occupied_slots > 0
        and is_terminal
        and not is_single
        and bool(
            list_unfulfilled_building_instant_items(
                building,
                recipes=recipes,
                targets=targets,
                raw_inventory=raw_inventory,
                in_progress_by_item=in_progress_by_item,
                permanent_instant_items=permanent_instant_items,
                unlocked_items_by_building=unlocked_items_by_building,
                disabled_factories=disabled_factories,
                stock_cap=stock_cap,
                demand_rows=demand_rows,
                demand_produce_enabled=demand_produce_enabled,
            )
        )
    )
    return (is_single or is_terminal), yield_for_instant
