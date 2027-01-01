"""工厂队列进度投影、队首阻塞推导与进厂队列耗时估算（L2，依赖 `models` 与 `calibration`）。"""

from __future__ import annotations

from typing import Any, Collection, Mapping, Sequence

from backend.engine.factory_progress_ledger.calibration import (
    compute_effective_item_duration_s,
    is_item_instant_under_daily,
    resolve_base_duration_s,
)
from backend.engine.factory_progress_ledger.models import (
    AccountFactoryProgressState,
    BuildingProgressProjection,
    BuildingQueueState,
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    EntryQueueClassification,
    FactoryDailyCalibration,
)
from backend.engine.recipe_dag import RecipeNode


def project_building_progress(
    bldg_state: BuildingQueueState,
    daily: FactoryDailyCalibration,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
    permanent_instant_items=None,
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
    remaining_tuple = tuple(remaining)
    free = max(0, bldg_state.queue_capacity - len(remaining_tuple))
    return BuildingProgressProjection(
        bldg_state.official_name,
        completed,
        remaining_tuple,
        free,
        next_ms,
        bool(
            slots
            and is_item_instant_under_daily(
                slots[0],
                daily,
                permanent_instant_items=permanent_instant_items,
                observed_instant_items=observed_instant_items,
                recipes=recipes,
            )
        ),
        bool(completed),
        bool(completed) or bool(remaining_tuple) or free > 0,
    )


def project_all_factories(
    state,
    *,
    now_ms: int,
    recipes=None,
    observed_instant_items=None,
) -> dict[str, BuildingProgressProjection]:
    """为全部已记录建筑推导进度投影（对标 Issue #134 契约 `project_all_factories`）。"""
    permanent = set(
        getattr(getattr(state, "permanent", None), "permanent_instant_items", ())
    )
    return {
        building: project_building_progress(
            bldg,
            state.daily,
            now_ms=now_ms,
            recipes=recipes,
            observed_instant_items=observed_instant_items,
            permanent_instant_items=permanent,
        )
        for building, bldg in state.dynamic.buildings.items()
    }


def is_slot1_blocked_by_non_instant(
    queue_slots: Sequence[str] | None,
    *,
    slot1_is_instant: bool,
) -> bool:
    """统一队首阻塞判定口径：队列非空且当前第 1 槽非秒产即为队首阻塞。"""
    return bool(queue_slots) and not slot1_is_instant


def derive_slot1_blocked_buildings(
    state: AccountFactoryProgressState | None,
    *,
    factories: Mapping[str, Any] | None = None,
    effective_instant_items: Collection[str] = (),
) -> set[str]:
    """根据动态进度账本与建筑快照统一推导当前处于队首阻塞状态的生产建筑集合。"""
    instant_all: set[str] = set(effective_instant_items)
    if state is not None and getattr(state, "permanent", None) is not None:
        instant_all.update(state.permanent.permanent_instant_items)
    dyn_buildings = (
        state.dynamic.buildings
        if state is not None and getattr(state, "dynamic", None) is not None
        else {}
    )
    fac_map = factories or {}
    blocked: set[str] = set()
    for bldg_name in set(fac_map.keys()) | set(dyn_buildings.keys()):
        bq = dyn_buildings.get(bldg_name)
        if bq is not None and bq.queue_slots:
            if is_slot1_blocked_by_non_instant(
                bq.queue_slots,
                slot1_is_instant=(bq.queue_slots[0] in instant_all),
            ):
                blocked.add(bldg_name)
            continue
        snap = fac_map.get(bldg_name)
        if snap is not None and getattr(snap, "queue_occupied", 0) > 0:
            in_prog = getattr(snap, "in_progress", None) or {}
            first_item = next(iter(in_prog.keys()), "")
            if is_slot1_blocked_by_non_instant(
                (first_item or "__occupied__",),
                slot1_is_instant=(bool(first_item) and first_item in instant_all),
            ):
                blocked.add(bldg_name)
    return blocked


def decay_slot1_remaining_s(
    bldg_state: BuildingQueueState | None,
    now_ms: int,
) -> float | None:
    """按当前时间戳扣减记录时刻以来的流逝秒数，返回第 1 槽剩余秒数下界（>= 0）。"""
    if bldg_state is None or bldg_state.slot1_remaining_s is None:
        return None
    elapsed_s = max(0.0, (int(now_ms) - int(bldg_state.recorded_at_ms)) / 1000.0)
    return max(0.0, float(bldg_state.slot1_remaining_s) - elapsed_s)


def _is_known_zero_second_instant_slot(
    item: str | None,
    *,
    daily: FactoryDailyCalibration,
    permanent_set: set[str],
) -> bool:
    if not item:
        return False
    if item in permanent_set:
        return True
    observed = daily.observed_effective_durations_s.get(item)
    return observed is not None and float(observed) == 0.0


def classify_entry_queue_snapshot(
    *,
    queue_occupied: int,
    queue_slots: Sequence[str | None],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    empty_threshold_s: float = DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
) -> EntryQueueClassification:
    """进厂首帧截图 `< 5 秒` 判空纯函数原语。"""
    threshold_s = max(0.0, float(empty_threshold_s))
    occ = max(0, int(queue_occupied))
    permanent_set = {
        str(name).strip() for name in permanent_instant_items if str(name).strip()
    }
    normalized_slots: list[str | None] = [
        (str(slot).strip() if slot is not None and str(slot).strip() else None)
        for slot in queue_slots
    ]
    non_empty_indices = [
        idx for idx, name in enumerate(normalized_slots) if name is not None
    ]
    if occ <= 0 and not non_empty_indices:
        return EntryQueueClassification(
            classification="empty",
            known_total_remaining_s=0.0,
            has_unknown_slot=False,
            reason="zero_occupied",
        )

    eff_occ = max(occ, (non_empty_indices[-1] + 1) if non_empty_indices else 0)
    active_slots: list[str | None] = [
        normalized_slots[idx] if idx < len(normalized_slots) else None
        for idx in range(eff_occ)
    ]

    if slot1_remaining_s is None or float(slot1_remaining_s) < 0.0:
        all_known_instant = bool(active_slots) and all(
            _is_known_zero_second_instant_slot(
                slot_name, daily=daily, permanent_set=permanent_set
            )
            for slot_name in active_slots
        )
        if all_known_instant and 0.0 < threshold_s:
            return EntryQueueClassification(
                classification="empty",
                known_total_remaining_s=0.0,
                has_unknown_slot=False,
                reason="all_known_instant_slots",
            )
        known_tail_s = 0.0
        for slot_name in active_slots[1:]:
            if slot_name is None:
                continue
            observed = daily.observed_effective_durations_s.get(slot_name)
            if observed is not None and float(observed) > 0.0:
                known_tail_s += float(observed)
        if known_tail_s >= threshold_s:
            return EntryQueueClassification(
                classification="non_empty",
                known_total_remaining_s=known_tail_s,
                has_unknown_slot=True,
                reason="known_tail_at_or_over_5s",
            )
        return EntryQueueClassification(
            classification="fallback_probe_5s",
            known_total_remaining_s=max(0.0, known_tail_s),
            has_unknown_slot=True,
            reason="unreadable_slot1_countdown",
        )

    known_total_s = max(0.0, float(slot1_remaining_s))
    has_unknown_slot = False
    for slot_name in active_slots[1:]:
        if _is_known_zero_second_instant_slot(
            slot_name, daily=daily, permanent_set=permanent_set
        ):
            continue
        if slot_name is not None:
            observed = daily.observed_effective_durations_s.get(slot_name)
            if observed is not None and float(observed) > 0.0:
                known_total_s += float(observed)
                continue
        has_unknown_slot = True

    if known_total_s >= threshold_s:
        return EntryQueueClassification(
            classification="non_empty",
            known_total_remaining_s=known_total_s,
            has_unknown_slot=has_unknown_slot,
            reason="total_at_or_over_5s",
        )
    if not has_unknown_slot:
        return EntryQueueClassification(
            classification="empty",
            known_total_remaining_s=known_total_s,
            has_unknown_slot=False,
            reason="total_under_5s",
        )
    return EntryQueueClassification(
        classification="fallback_probe_5s",
        known_total_remaining_s=known_total_s,
        has_unknown_slot=True,
        reason="unknown_trailing_slot_under_5s",
    )


def estimate_queue_known_remaining_s(
    *,
    queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    recipes: Mapping[str, RecipeNode] | None = None,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    missing_countdown_fallback_s: float = DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
) -> tuple[float, bool]:
    """估算整个队列所有已知槽的剩余总耗时（秒）及是否包含耗时未知槽。"""
    _ = min_batch_seconds
    if not queue_slots:
        return 0.0, False

    permanent_set = set(permanent_instant_items)
    first_item = queue_slots[0]
    has_unknown_slot = False
    if slot1_remaining_s is not None and slot1_remaining_s >= 0:
        acc_s = float(slot1_remaining_s)
    elif first_item in permanent_set:
        acc_s = 0.0
    else:
        obs_first = daily.observed_effective_durations_s.get(first_item)
        if obs_first is not None and obs_first >= 0:
            acc_s = float(obs_first)
        else:
            eff_s = compute_effective_item_duration_s(
                first_item, daily, recipes=recipes
            )
            if eff_s is not None and eff_s >= 0:
                acc_s = float(eff_s)
            else:
                base_s = resolve_base_duration_s(first_item, daily, recipes)
                if base_s is not None and base_s >= 0:
                    acc_s = float(base_s)
                else:
                    acc_s = max(0.0, float(missing_countdown_fallback_s))
                    has_unknown_slot = True

    for item in queue_slots[1:]:
        observed = daily.observed_effective_durations_s.get(item)
        if item in permanent_set or (observed is not None and observed == 0.0):
            continue
        if observed is not None and observed > 0.0:
            acc_s += float(observed)
            continue
        has_unknown_slot = True

    return max(0.0, acc_s), has_unknown_slot


def compute_queue_next_claim_at_ms(
    *,
    now_ms: int,
    queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    daily: FactoryDailyCalibration,
    permanent_instant_items: Collection[str] = (),
    recipes: Mapping[str, RecipeNode] | None = None,
    min_batch_seconds: float = DEFAULT_MIN_BATCH_DURATION_S,
    missing_countdown_fallback_s: float = DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
) -> int | None:
    """根据当前队列槽位、第 1 槽倒计时与当日已知单件耗时推算下次领取时间戳（毫秒）。"""
    if not queue_slots:
        return None
    acc_s, _ = estimate_queue_known_remaining_s(
        queue_slots=queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        daily=daily,
        permanent_instant_items=permanent_instant_items,
        recipes=recipes,
        min_batch_seconds=min_batch_seconds,
        missing_countdown_fallback_s=missing_countdown_fallback_s,
    )
    return int(now_ms) + int(round(acc_s * 1000))


__all__ = [
    "classify_entry_queue_snapshot",
    "compute_queue_next_claim_at_ms",
    "decay_slot1_remaining_s",
    "derive_slot1_blocked_buildings",
    "estimate_queue_known_remaining_s",
    "is_slot1_blocked_by_non_instant",
    "project_all_factories",
    "project_building_progress",
]
