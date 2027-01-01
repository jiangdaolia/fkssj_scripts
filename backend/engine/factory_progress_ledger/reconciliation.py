"""工厂进度账本差量对账、详情卡真值同步、动作回写与跨日结转（L2，依赖 `models`、`calibration` 与 `recipe_dag`）。"""

from __future__ import annotations

from datetime import date
from typing import Mapping

from backend.engine.factory_progress_ledger.projection import (
    compute_queue_next_claim_at_ms,
)
from backend.engine.factory_progress_ledger.models import (
    AccountFactoryProgressState,
    BuildingQueueState,
    DEFAULT_NON_INSTANT_REFRESH_DAYS,
    DetailTruthSyncResult,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    QueueDeltaReconciliation,
    _UNSET,
    _UnsetType,
)
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPE_CATALOG,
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
    next_claim_at_ms: int | None | _UnsetType = _UNSET,
):
    _ = claimed_finished
    prev = state.dynamic.buildings.get(building)
    old: dict[str, int] = {}
    cur: dict[str, int] = {}
    for item in prev.queue_slots if prev else ():
        old[item] = old.get(item, 0) + 1
    for item in observed_queue_slots:
        cur[item] = cur.get(item, 0) + 1
    done = {i: n - cur.get(i, 0) for i, n in old.items() if n > cur.get(i, 0)}
    credited: dict[str, int] = {}
    # `done` 已天然只包含「队列自然出队推进」的减少量；只要存在减少量即按物理上限入账。
    for item, count in done.items():
        before = state.dynamic.stock.get(item, 0)
        cap = (recipes or DEFAULT_RECIPE_CATALOG).get(item)
        state.dynamic.stock[item] = min(
            cap.stock_cap if cap else DEFAULT_NATIVE_STOCK_CAP, before + count
        )
        credited[item] = state.dynamic.stock[item] - before
    drift = any(n > old.get(i, 0) for i, n in cur.items())
    resolved_slots = tuple(observed_queue_slots)
    if not resolved_slots:
        resolved_next_claim: int | None = None
    elif not isinstance(next_claim_at_ms, _UnsetType):
        resolved_next_claim = (
            int(next_claim_at_ms) if next_claim_at_ms is not None else None
        )
    else:
        preserve_prev = False
        if (
            prev is not None
            and prev.queue_slots == resolved_slots
            and prev.next_claim_at_ms is not None
            and int(now_ms) < int(prev.next_claim_at_ms)
        ):
            preserve_prev = True
            if slot1_remaining_s is not None and prev.slot1_remaining_s is not None:
                elapsed_s = max(0.0, (int(now_ms) - int(prev.recorded_at_ms)) / 1000.0)
                expected_rem_s = max(0.0, float(prev.slot1_remaining_s) - elapsed_s)
                if abs(float(slot1_remaining_s) - expected_rem_s) > 30.0:
                    preserve_prev = False
        if preserve_prev and prev is not None and prev.next_claim_at_ms is not None:
            resolved_next_claim = int(prev.next_claim_at_ms)
        else:
            resolved_next_claim = compute_queue_next_claim_at_ms(
                now_ms=int(now_ms),
                queue_slots=resolved_slots,
                slot1_remaining_s=slot1_remaining_s,
                daily=state.daily,
                permanent_instant_items=state.permanent.permanent_instant_items,
                recipes=recipes,
            )
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        resolved_slots,
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
        next_claim_at_ms=resolved_next_claim,
    )
    return QueueDeltaReconciliation(
        building, done, credited, drift, "unexpected_queue_growth" if drift else None
    )


def apply_detail_card_truth_sync(
    state, *, item, observed_stock, observed_ingredients=None, drift_threshold=3
):
    """实机详情卡真值同步（统一物理总库存口径，严禁叠加任何旧式数字预留扣减）。"""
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
    next_claim_at_ms: int | None | _UnsetType = _UNSET,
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
        state.dynamic.stock[item] = min(
            stock_cap, state.dynamic.stock.get(item, 0) + produced
        )
    prev = state.dynamic.buildings.get(building)
    slots = list(
        observed_queue_slots
        if observed_queue_slots is not None
        else (prev.queue_slots if prev else ())
    )
    if not is_instant and observed_queue_slots is None:
        slots.append(item)
    resolved_slots = tuple(slots)
    if isinstance(next_claim_at_ms, _UnsetType):
        resolved_next_claim = (
            prev.next_claim_at_ms
            if (
                resolved_slots
                and prev is not None
                and prev.queue_slots
                and resolved_slots[0] == prev.queue_slots[0]
            )
            else None
        )
    else:
        resolved_next_claim = (
            int(next_claim_at_ms)
            if next_claim_at_ms is not None and resolved_slots
            else None
        )
    state.dynamic.buildings[building] = BuildingQueueState(
        building,
        resolved_slots,
        slot1_remaining_s,
        now_ms,
        prev.queue_capacity if prev else 6,
        prev.level if prev else None,
        next_claim_at_ms=resolved_next_claim,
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
    """人工退让：完整保留 `state.permanent` 与 `state.daily`，仅清空 `state.dynamic`。"""
    state.dynamic = FactoryDynamicProgress(dirty_reason=reason)


def invalidate_non_instant_calibration(
    state: AccountFactoryProgressState,
    *,
    current_day_key: str | None = None,
    reason: str = "manual_non_instant_refresh",
) -> None:
    """主动手动刷新非秒产清单与实测有效耗时。"""
    resolved_day = (
        str(current_day_key).strip()
        if current_day_key is not None and str(current_day_key).strip()
        else state.daily.day_key
    )
    state.daily = FactoryDailyCalibration(
        day_key=resolved_day,
        base_durations_s=dict(state.daily.base_durations_s),
        unlocked_items_by_building=dict(state.daily.unlocked_items_by_building),
        non_instant_calibrated_day_key=resolved_day,
    )
    state.dynamic = FactoryDynamicProgress(dirty_reason=reason)


def _parse_iso_day(day_key: str) -> date | None:
    """严格解析 `YYYY-MM-DD` 格式的自然日键；非法或测试占位符返回 `None`。"""
    text = str(day_key or "").strip()
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def rollover_if_new_day(
    state: AccountFactoryProgressState,
    current_day_key: str,
    *,
    non_instant_refresh_days: int = DEFAULT_NON_INSTANT_REFRESH_DAYS,
) -> None:
    """跨自然日结转：始终保留 `state.permanent` 并清空 `state.dynamic`；非秒产与实测耗时每 N 天（默认 7 天）自动刷新。"""
    if state.daily.day_key == current_day_key:
        return

    state.dynamic = FactoryDynamicProgress()

    anchor_day = state.daily.non_instant_calibrated_day_key or state.daily.day_key
    anchor_date = _parse_iso_day(anchor_day)
    current_date = _parse_iso_day(current_day_key)
    refresh_days = max(1, int(non_instant_refresh_days))
    if (
        anchor_date is not None
        and current_date is not None
        and 0 <= (current_date - anchor_date).days < refresh_days
    ):
        state.daily.day_key = current_day_key
        state.daily.non_instant_calibrated_day_key = anchor_day
        # 跨自然日后清空「今日已探测」标记：7 天内仍保留旧实测耗时供离线规划参考，
        # 但新的一天首次在空厂第 1 槽排到各非秒产时会实测刷新一次。
        state.daily.duration_refreshed_day_by_item.clear()
        return

    state.daily = FactoryDailyCalibration(
        current_day_key,
        non_instant_calibrated_day_key=current_day_key,
    )


__all__ = [
    "apply_detail_card_truth_sync",
    "apply_external_consumption",
    "invalidate_non_instant_calibration",
    "invalidate_on_human_yield",
    "reconcile_building_visit_queue_delta",
    "record_building_action_mutation",
    "rollover_if_new_day",
    "update_daily_calibration",
]
