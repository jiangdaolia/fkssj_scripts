"""Tests for the persistent factory progress ledger."""


from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryProgressStore,
    apply_detail_card_truth_sync,
    apply_external_consumption,
    compute_effective_item_duration_s,
    invalidate_on_human_yield,
    is_item_instant_under_daily,
    project_building_progress,
    reconcile_building_visit_queue_delta,
    record_building_action_mutation,
    rollover_if_new_day,
    should_skip_factory_visit,
    update_daily_calibration,
)


def test_duration_precedence_and_instant_conservative_unknown():
    daily = FactoryDailyCalibration("day", base_durations_s={"x": 20})
    assert compute_effective_item_duration_s("x", daily, recipes={}) == 20
    daily.speed_bonus_ratio = 1
    daily.fixed_reduction_secs = 2
    assert compute_effective_item_duration_s("x", daily, recipes={}) == 8
    daily.observed_effective_durations_s["x"] = 4
    assert compute_effective_item_duration_s("x", daily, recipes={}) == 4
    assert is_item_instant_under_daily("unknown", daily, recipes={}) is False
    assert is_item_instant_under_daily(
        "unknown", daily, observed_instant_items={"unknown"}
    )


def test_projection_advances_queue_and_marks_due_items():
    daily = FactoryDailyCalibration("day", base_durations_s={"a": 10, "b": 20})
    state = BuildingQueueState(
        "厂", ("a", "b"), slot1_remaining_s=3, recorded_at_ms=1000
    )
    p = project_building_progress(state, daily, now_ms=4000, recipes={})
    assert p.predicted_completed == {"a": 1}
    assert p.predicted_remaining_slots == ("b",)
    assert p.next_completion_ms == 24000
    assert p.has_pending_completion


def test_skip_gate_and_missing_or_due_building_requires_visit():
    state = AccountFactoryProgressState(
        7, FactoryDailyCalibration("day"), FactoryDynamicProgress()
    )
    args = dict(
        now_ms=1000,
        target_items_by_building={"厂": ("x",)},
        stock_targets={"x": 1},
        recipes={},
    )
    assert not should_skip_factory_visit(state, **args).should_skip
    state.dynamic.calibrated = True
    assert not should_skip_factory_visit(state, **args).should_skip
    state.dynamic.buildings["厂"] = BuildingQueueState("厂", (), recorded_at_ms=0)
    assert not should_skip_factory_visit(state, **args).should_skip


def test_reconcile_credits_decrease_and_detects_queue_drift():
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"a": 2},
            buildings={"厂": BuildingQueueState("厂", ("a", "a"))},
        ),
    )
    result = reconcile_building_visit_queue_delta(
        state, building="厂", observed_queue_slots=("a",), slot1_remaining_s=5, now_ms=9
    )
    assert result.completed_counts == {"a": 1}
    assert result.credited_counts == {"a": 1}
    result = reconcile_building_visit_queue_delta(
        state,
        building="厂",
        observed_queue_slots=("a", "b"),
        slot1_remaining_s=4,
        now_ms=10,
    )
    assert result.drift_detected


def test_truth_consumption_mutation_and_lifecycles():
    state = AccountFactoryProgressState(
        1, FactoryDailyCalibration("day"), FactoryDynamicProgress(stock={"a": 8})
    )
    assert apply_detail_card_truth_sync(
        state, item="a", observed_stock=2
    ).drift_detected
    apply_external_consumption(state, {"a": 9})
    assert state.dynamic.stock["a"] == 0
    record_building_action_mutation(
        state, building="厂", item="a", is_instant=False, now_ms=5, recipes={}
    )
    assert state.dynamic.buildings["厂"].queue_slots == ("a",)
    update_daily_calibration(state, day_key="day", speed_bonus_ratio=0.2)
    invalidate_on_human_yield(state)
    assert state.daily.speed_bonus_ratio == 0.2 and not state.dynamic.stock
    state.dynamic.stock["x"] = 2
    rollover_if_new_day(state, "next")
    assert state.daily.day_key == "next" and not state.dynamic.stock


def test_store_roundtrip_corruption_and_clear_dynamic(tmp_path):
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        42,
        FactoryDailyCalibration("today", base_durations_s={"a": 12}),
        FactoryDynamicProgress(calibrated=True, stock={"a": 3}),
    )
    path = store.save(state)
    assert path == tmp_path / "factory_progress_account_42.json"
    loaded = store.load(42, current_day_key="today")
    assert loaded == state
    cleared = store.clear_dynamic(42, current_day_key="today")
    assert cleared.daily.base_durations_s == {"a": 12} and not cleared.dynamic.stock
    path.write_text("{broken", encoding="utf-8")
    assert store.load(42, current_day_key="today").dynamic.calibrated is False
