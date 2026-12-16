"""纯领域工厂进度账本与按账号原子存储。"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping

from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
    RecipeNode,
)


@dataclass
class FactoryDailyCalibration:
    day_key: str
    fixed_reduction_secs: float = 0.0
    speed_bonus_ratio: float = 0.0
    reduction_calibrated: bool = False
    base_durations_s: dict[str, float] = field(default_factory=dict)
    observed_effective_durations_s: dict[str, float] = field(default_factory=dict)
    unlocked_items_by_building: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass
class BuildingQueueState:
    official_name: str
    queue_slots: tuple[str, ...]
    slot1_remaining_s: float | None = None
    recorded_at_ms: int = 0
    queue_capacity: int = 6
    level: int | None = None


@dataclass
class FactoryDynamicProgress:
    calibrated: bool = False
    stock: dict[str, int] = field(default_factory=dict)
    buildings: dict[str, BuildingQueueState] = field(default_factory=dict)
    last_full_calibration_ms: int = 0
    dirty_reason: str | None = None


@dataclass
class AccountFactoryProgressState:
    account_id: int
    daily: FactoryDailyCalibration
    dynamic: FactoryDynamicProgress
    schema_version: int = 1


@dataclass(frozen=True)
class BuildingProgressProjection:
    official_name: str
    predicted_completed: dict[str, int]
    predicted_remaining_slots: tuple[str, ...]
    predicted_free_slots: int
    next_completion_ms: int | None
    slot1_is_instant: bool
    has_pending_completion: bool
    # 是否有预期完工可收、存在空槽可继续排产，或第 1 槽为秒产（对标 Issue #134 契约）
    has_actionable_work: bool = False


@dataclass(frozen=True)
class FactoryVisitSkipDecision:
    should_skip: bool
    reason: str
    next_wakeup_ms: int | None
    buildings_needing_visit: tuple[str, ...]
    projections: dict[str, BuildingProgressProjection]


@dataclass(frozen=True)
class QueueDeltaReconciliation:
    building: str
    completed_counts: dict[str, int]
    credited_counts: dict[str, int]
    drift_detected: bool
    drift_reason: str | None


@dataclass(frozen=True)
class DetailTruthSyncResult:
    item: str
    previous_stock: int | None
    observed_stock: int
    drift_detected: bool
    drift_delta: int


def compute_effective_item_duration_s(
    item: str,
    daily: FactoryDailyCalibration,
    *,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> float | None:
    observed = daily.observed_effective_durations_s.get(item)
    if observed is not None and observed >= 0:
        return float(observed)
    node = (recipes if recipes is not None else DEFAULT_RECIPE_CATALOG).get(item)
    base = (
        node.duration_seconds
        if node and node.duration_seconds is not None
        else daily.base_durations_s.get(item)
    )
    if base is None:
        return None
    return max(
        0.0,
        float(base) / (1 + max(0.0, daily.speed_bonus_ratio))
        - max(0.0, daily.fixed_reduction_secs),
    )


def is_item_instant_under_daily(
    item: str,
    daily: FactoryDailyCalibration,
    *,
    observed_instant_items=None,
    recipes=None,
    threshold_s: float = DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
) -> bool:
    if observed_instant_items and item in observed_instant_items:
        return True
    duration = compute_effective_item_duration_s(item, daily, recipes=recipes)
    return duration is not None and duration <= threshold_s


def project_building_progress(
    bldg_state: BuildingQueueState,
    daily: FactoryDailyCalibration,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
) -> BuildingProgressProjection:
    slots = bldg_state.queue_slots
    elapsed = max(0.0, (now_ms - bldg_state.recorded_at_ms) / 1000)
    completed: dict[str, int] = {}
    remaining: list[str] = []
    next_ms = None
    for index, item in enumerate(slots):
        duration = (
            bldg_state.slot1_remaining_s
            if index == 0 and bldg_state.slot1_remaining_s is not None
            else compute_effective_item_duration_s(item, daily, recipes=recipes)
        )
        if duration is None:
            remaining.extend(slots[index:])
            break
        duration = max(0.0, duration)
        if duration <= elapsed:
            completed[item] = completed.get(item, 0) + 1
            elapsed -= duration
        else:
            remaining.extend(slots[index:])
            next_ms = now_ms + int((duration - elapsed) * 1000)
            break
    remaining = tuple(remaining)
    free = max(0, bldg_state.queue_capacity - len(remaining))
    return BuildingProgressProjection(
        bldg_state.official_name,
        completed,
        remaining,
        free,
        next_ms,
        bool(
            slots
            and is_item_instant_under_daily(
                slots[0],
                daily,
                observed_instant_items=observed_instant_items,
                recipes=recipes,
            )
        ),
        bool(completed),
        bool(completed) or bool(remaining) or free > 0,
    )


def project_all_factories(
    state,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
) -> dict[str, BuildingProgressProjection]:
    """为全部已记录建筑推导进度投影（对标 Issue #134 契约 `project_all_factories`）。"""
    return {
        building: project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
        )
        for building, bldg in state.dynamic.buildings.items()
    }


def should_skip_factory_visit(
    state: AccountFactoryProgressState,
    *,
    now_ms: int,
    target_items_by_building,
    stock_targets,
    available_inventory=None,
    recipes=None,
    observed_instant_items=None,
    reserved_free_slot_buildings=None,
) -> FactoryVisitSkipDecision:
    if not state.dynamic.calibrated or state.dynamic.dirty_reason:
        return FactoryVisitSkipDecision(
            False, "calibration_required", None, tuple(target_items_by_building), {}
        )
    inventory = dict(state.dynamic.stock)
    inventory.update(available_inventory or {})
    reserved = set(reserved_free_slot_buildings or ())
    projections = {}
    needed = []
    wakeups = []
    for building, items in target_items_by_building.items():
        bldg = state.dynamic.buildings.get(building)
        if bldg is None:
            needed.append(building)
            continue
        p = project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
        )
        projections[building] = p
        if p.next_completion_ms is not None:
            wakeups.append(p.next_completion_ms)
        if p.has_pending_completion or p.slot1_is_instant:
            needed.append(building)
            continue
        in_progress = dict(p.predicted_completed)
        for item in p.predicted_remaining_slots:
            in_progress[item] = in_progress.get(item, 0) + 1
        free = p.predicted_free_slots - (1 if building in reserved else 0)
        can_make = any(
            inventory.get(item, 0) + in_progress.get(item, 0)
            < stock_targets.get(item, 0)
            for item in items
        )
        if free > 0 and can_make:
            # Ingredient sufficiency is unknown at this abstraction; conservatively visit.
            needed.append(building)
    return FactoryVisitSkipDecision(
        not needed,
        "no_work_due" if not needed else "work_required",
        min(wakeups) if wakeups else None,
        tuple(needed),
        projections,
    )


def reconcile_building_visit_queue_delta(
    state,
    *,
    building,
    observed_queue_slots,
    slot1_remaining_s,
    now_ms,
    claimed_finished=False,
    recipes=None,
):
    prev = state.dynamic.buildings.get(building)
    old, cur = {}, {}
    for item in prev.queue_slots if prev else ():
        old[item] = old.get(item, 0) + 1
    for item in observed_queue_slots:
        cur[item] = cur.get(item, 0) + 1
    done = {i: n - cur.get(i, 0) for i, n in old.items() if n > cur.get(i, 0)}
    credited = {}
    # `done` 已天然只包含「队列自然出队推进」的减少量；当 `claimed_finished` 为 True
    # 时同样按减少量结算（首遍显式收取的完工件数由调用方经详情卡真值同步入库）。
    # 这里不再依赖 `claimed_finished or prev` 的恒真短路：只要存在减少量即入账。
    for item, count in done.items():
        before = state.dynamic.stock.get(item, 0)
        cap = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
        state.dynamic.stock[item] = min(
            cap.stock_cap if cap else DEFAULT_NATIVE_STOCK_CAP, before + count
        )
        credited[item] = state.dynamic.stock[item] - before
    drift = any(n > old.get(i, 0) for i, n in cur.items())
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        tuple(observed_queue_slots),
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
    )
    return QueueDeltaReconciliation(
        building, done, credited, drift, "unexpected_queue_growth" if drift else None
    )


def apply_detail_card_truth_sync(
    state, *, item, observed_stock, observed_ingredients=None, drift_threshold=3
):
    previous = state.dynamic.stock.get(item)
    observed = max(0, int(observed_stock))
    state.dynamic.stock[item] = observed
    if observed_ingredients:
        state.dynamic.stock.update(
            {k: max(0, int(v)) for k, v in observed_ingredients.items()}
        )
    delta = observed - previous if previous is not None else 0
    return DetailTruthSyncResult(
        item,
        previous,
        observed,
        previous is not None and abs(delta) > drift_threshold,
        delta,
    )


def apply_external_consumption(state, consumed_items):
    for item, count in consumed_items.items():
        state.dynamic.stock[item] = max(
            0, state.dynamic.stock.get(item, 0) - max(0, int(count))
        )


def record_building_action_mutation(
    state,
    *,
    building,
    item,
    is_instant,
    now_ms,
    observed_queue_slots=None,
    slot1_remaining_s=None,
    recipes=None,
    ingredients: Mapping[str, int] | None = None,
    yield_qty: int = 1,
    deduct_ingredients: bool = True,
):
    cap = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
    stock_cap = cap.stock_cap if cap else DEFAULT_NATIVE_STOCK_CAP

    if deduct_ingredients:
        node = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
        source = ingredients
        if source is None and node is not None:
            source = dict(node.ingredients)
        if source:
            for ing_name, req_qty in source.items():
                tracked = state.dynamic.stock.get(ing_name)
                if tracked is None or int(req_qty) <= 0:
                    # 只扣已追踪的库存键，绝不凭空制造负数
                    continue
                state.dynamic.stock[ing_name] = max(0, tracked - int(req_qty))

    if is_instant:
        produced = max(1, int(yield_qty))
        state.dynamic.stock[item] = min(stock_cap, state.dynamic.stock.get(item, 0) + produced)
    prev = state.dynamic.buildings.get(building)
    slots = list(
        observed_queue_slots
        if observed_queue_slots is not None
        else (prev.queue_slots if prev else ())
    )
    if not is_instant and observed_queue_slots is None:
        slots.append(item)
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        tuple(slots),
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
    )


def update_daily_calibration(
    state,
    *,
    day_key,
    fixed_reduction_secs=None,
    speed_bonus_ratio=None,
    base_durations_s=None,
    observed_effective_durations_s=None,
    unlocked_items_by_building=None,
):
    rollover_if_new_day(state, day_key)
    d = state.daily
    if fixed_reduction_secs is not None:
        d.fixed_reduction_secs = fixed_reduction_secs
        d.reduction_calibrated = True
    if speed_bonus_ratio is not None:
        d.speed_bonus_ratio = speed_bonus_ratio
    d.base_durations_s.update(base_durations_s or {})
    d.observed_effective_durations_s.update(observed_effective_durations_s or {})
    d.unlocked_items_by_building.update(
        {k: tuple(v) for k, v in (unlocked_items_by_building or {}).items()}
    )


def invalidate_on_human_yield(state, *, reason="human_yield"):
    state.dynamic = FactoryDynamicProgress(dirty_reason=reason)


def rollover_if_new_day(state, current_day_key):
    if state.daily.day_key != current_day_key:
        state.daily = FactoryDailyCalibration(current_day_key)
        state.dynamic = FactoryDynamicProgress()


class FactoryProgressStore:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)

    def _path(self, account_id):
        return self.state_dir / f"factory_progress_account_{account_id}.json"

    def load(self, account_id, *, current_day_key):
        try:
            raw = json.loads(self._path(account_id).read_text(encoding="utf-8"))
            if raw.get("schema_version") != 1 or int(raw["account_id"]) != int(
                account_id
            ):
                raise ValueError("incompatible state")
            d = FactoryDailyCalibration(**raw["daily"])
            d.unlocked_items_by_building = {
                k: tuple(v) for k, v in d.unlocked_items_by_building.items()
            }
            dyn = raw["dynamic"]
            dyn["buildings"] = {
                k: BuildingQueueState(
                    official_name=str(v.get("official_name") or k),
                    queue_slots=tuple(v.get("queue_slots") or ()),
                    slot1_remaining_s=v.get("slot1_remaining_s"),
                    recorded_at_ms=int(v.get("recorded_at_ms") or 0),
                    queue_capacity=int(v.get("queue_capacity") or 6),
                    level=v.get("level"),
                )
                for k, v in dyn["buildings"].items()
            }
            state = AccountFactoryProgressState(
                int(account_id), d, FactoryDynamicProgress(**dyn)
            )
        except Exception:
            return AccountFactoryProgressState(
                int(account_id),
                FactoryDailyCalibration(current_day_key),
                FactoryDynamicProgress(),
            )
        rollover_if_new_day(state, current_day_key)
        return state

    def save(self, state):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(state.account_id)
        payload = json.dumps(asdict(state), ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.state_dir, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    def clear_dynamic(self, account_id, *, current_day_key, reason="human_yield"):
        state = self.load(account_id, current_day_key=current_day_key)
        invalidate_on_human_yield(state, reason=reason)
        self.save(state)
        return state
