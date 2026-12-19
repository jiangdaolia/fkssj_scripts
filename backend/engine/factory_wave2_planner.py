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

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Collection, Mapping, Sequence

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


def _wave2_plan_sort_key(plan: Wave2BuildingPlan) -> tuple[int, float, int, str]:
    return (
        plan.sort_bucket,
        plan.sort_duration_s,
        plan.ring_distance,
        plan.building,
    )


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
    reserved_inventory: Mapping[str, int] | None = None,
    in_progress_by_item: Mapping[str, int] | None = None,
    order_demands: Mapping[str, int] | None = None,
    order_item_priority: Mapping[str, int] | None = None,
    permanent_instant_items: Collection[str] = (),
    daily_known_durations_s: Mapping[str, float] | None = None,
    daily_calibration: FactoryDailyCalibration | None = None,
    ring_order: Sequence[str] = (),
    current_building: str | None = None,
    max_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    queue_capacity: int = 6,
) -> tuple[Wave2BuildingPlan, ...]:
    """纯内存第 2 波多厂离线规划与按预计总队列时长从短到长排序。"""
    from backend.engine.factory_production_planner import (
        EXCLUDED_REGULAR_FACTORY_BUILDINGS,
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
    sim_reserved: dict[str, int] = {
        str(k).strip(): max(0, int(v))
        for k, v in (reserved_inventory or {}).items()
        if str(k).strip()
    }
    sim_in_prog: dict[str, int] = {
        str(k).strip(): max(0, int(v))
        for k, v in (in_progress_by_item or {}).items()
        if str(k).strip()
    }
    sim_order_demands: dict[str, int] = {
        str(k).strip(): max(0, int(v))
        for k, v in (order_demands or {}).items()
        if str(k).strip()
    }

    effective_known_durations: Mapping[str, float] | None = daily_known_durations_s
    if effective_known_durations is None and daily_calibration is not None:
        effective_known_durations = {
            k: float(v)
            for k, v in daily_calibration.observed_effective_durations_s.items()
            if v is not None and float(v) > 0.0
        }

    pending_snaps: list[Wave2BuildingSnapshot] = list(normalized_snaps)
    planned_results: list[Wave2BuildingPlan] = []
    cap_seconds = max(0.0, float(max_batch_seconds))
    cap_slots = max(0, int(queue_capacity))

    while pending_snaps:
        round_candidates: list[Wave2BuildingPlan] = []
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
                reserved_inventory=sim_reserved,
                in_progress_by_item=sim_in_prog,
                order_demands=sim_order_demands,
                order_item_priority=order_item_priority,
                permanent_instant_items=instant_set,
                daily_known_durations_s=effective_known_durations,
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
            round_candidates.append(
                Wave2BuildingPlan(
                    building=snap.building,
                    is_empty=snap.is_empty,
                    cycle_plan=cycle_plan,
                    planned_total_s=planned_total_s,
                    sort_bucket=sort_bucket,
                    sort_duration_s=sort_duration_s,
                    ring_distance=ring_distances[snap.building],
                )
            )

        if not round_candidates:
            break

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
            if sim_order_demands.get(step.item, 0) > 0:
                sim_order_demands[step.item] = max(
                    0, sim_order_demands[step.item] - 1
                )

    # 直接返回贪心迭代选定顺序，确保返回序与共享固定原料扣料因果顺序严格一致，
    # 避免事后按 planned_total_s 重排将因余料不足被截短的后选厂翻到前面导致因果倒挂。
    return tuple(planned_results)
