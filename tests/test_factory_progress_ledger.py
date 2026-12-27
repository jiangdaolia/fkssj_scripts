"""Tests for the persistent factory progress ledger."""


import json

from backend.engine.factory_progress_ledger import (
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    DEFAULT_NON_INSTANT_REFRESH_DAYS,
    AccountFactoryProgressState,
    BuildingProgressProjection,
    BuildingQueueState,
    EntryQueueClassification,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
    FactoryProgressStore,
    apply_detail_card_truth_sync,
    apply_external_consumption,
    classify_entry_queue_snapshot,
    compute_effective_item_duration_s,
    compute_queue_next_claim_at_ms,
    decay_slot1_remaining_s,
    demote_permanent_instant_item,
    estimate_queue_known_remaining_s,
    invalidate_non_instant_calibration,
    invalidate_on_human_yield,
    is_item_instant_under_daily,
    mark_item_daily_non_instant,
    mark_item_permanent_instant,
    mark_item_slot1_duration_refreshed,
    needs_daily_slot1_duration_refresh,
    needs_instant_probe,
    project_all_factories,
    project_building_progress,
    reconcile_building_visit_queue_delta,
    record_building_action_mutation,
    rollover_if_new_day,
    should_skip_factory_visit,
    update_daily_calibration,
)
from backend.engine.recipe_dag import RecipeNode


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


def test_store_roundtrip_preserves_tuple_queue_slots(tmp_path):
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        7,
        FactoryDailyCalibration("today"),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"布匹": 2},
            buildings={
                "材料厂": BuildingQueueState(
                    "材料厂", ("布匹", "塑料"), slot1_remaining_s=3.0, recorded_at_ms=9
                )
            },
        ),
    )
    store.save(state)
    loaded = store.load(7, current_day_key="today")
    assert loaded == state
    assert isinstance(loaded.dynamic.buildings["材料厂"].queue_slots, tuple)
    assert loaded.dynamic.buildings["材料厂"].queue_slots == ("布匹", "塑料")


def test_record_building_action_mutation_deducts_ingredients_and_yield_qty():
    recipes = {
        "布匹": RecipeNode(
            "布匹",
            "crafted",
            building_official="材料厂",
            stock_cap=20,
            yield_per_batch=3,
            ingredients=(("碎布", 5), ("塑料", 1)),
        )
    }
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(stock={"碎布": 10, "塑料": 4, "布匹": 0}),
    )
    # 秒产瞬时入账：扣已追踪原料、按 yield_qty 增量并受 stock_cap 封顶
    record_building_action_mutation(
        state,
        building="材料厂",
        item="布匹",
        is_instant=True,
        now_ms=5,
        recipes=recipes,
        yield_qty=3,
    )
    assert state.dynamic.stock["碎布"] == 5
    assert state.dynamic.stock["塑料"] == 3
    assert state.dynamic.stock["布匹"] == 3

    # 未显式提供 ingredients 时按 recipes 自动扣减；不追踪的原料键绝不制造负数
    state.dynamic.stock["碎布"] = 0
    state.dynamic.stock["塑料"] = 2
    state.dynamic.stock["未追踪原料"] = 0
    record_building_action_mutation(
        state,
        building="材料厂",
        item="布匹",
        is_instant=True,
        now_ms=6,
        recipes=recipes,
        yield_qty=3,
    )
    assert state.dynamic.stock["碎布"] == 0
    assert state.dynamic.stock["塑料"] == 1
    assert state.dynamic.stock["布匹"] == 6
    assert state.dynamic.stock["未追踪原料"] == 0

    # deduct_ingredients=False 时保留原料，仅入账成品
    record_building_action_mutation(
        state,
        building="材料厂",
        item="布匹",
        is_instant=True,
        now_ms=7,
        recipes=recipes,
        yield_qty=1,
        deduct_ingredients=False,
    )
    assert state.dynamic.stock["布匹"] == 7
    assert state.dynamic.stock["塑料"] == 1


def test_project_all_factories_and_has_actionable_work():
    daily = FactoryDailyCalibration("day", base_durations_s={"a": 10})
    state = AccountFactoryProgressState(
        1,
        daily,
        FactoryDynamicProgress(
            calibrated=True,
            buildings={
                "材料厂": BuildingQueueState(
                    "材料厂", ("a",), slot1_remaining_s=3, recorded_at_ms=1000
                ),
                "海水提取厂": BuildingQueueState(
                    "海水提取厂", (), recorded_at_ms=1000
                ),
            },
        ),
    )
    projections = project_all_factories(state, now_ms=4000, recipes={})
    assert set(projections) == {"材料厂", "海水提取厂"}
    mat = projections["材料厂"]
    assert isinstance(mat, BuildingProgressProjection)
    assert mat.has_pending_completion is True
    assert mat.has_actionable_work is True
    assert projections["海水提取厂"].predicted_free_slots == 6
    assert projections["海水提取厂"].has_actionable_work is True


def _monotonic_recipes() -> dict[str, RecipeNode]:
    return {
        "淡水": RecipeNode(
            "淡水", "crafted", building_official="海水提取厂", duration_seconds=90
        ),
        "海藻泥": RecipeNode(
            "海藻泥", "crafted", building_official="海水提取厂", duration_seconds=780
        ),
        "食盐": RecipeNode("食盐", "crafted", building_official="海水提取厂"),
        "粗铁": RecipeNode(
            "粗铁", "crafted", building_official="金属厂", duration_seconds=1200
        ),
    }


def _monotonic_state() -> AccountFactoryProgressState:
    return AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day", base_durations_s={"食盐": 1800}),
        FactoryDynamicProgress(),
    )


def test_mark_item_permanent_instant_promotes_shorter_and_survives_rollover_and_yield():
    recipes = _monotonic_recipes()
    state = _monotonic_state()

    newly = mark_item_permanent_instant(state, "海藻泥", recipes=recipes)
    assert set(newly) == {"淡水", "海藻泥"}
    assert state.permanent.permanent_instant_items == {"淡水", "海藻泥"}
    assert "海藻泥" not in state.daily.daily_non_instant_items
    assert state.daily.observed_effective_durations_s["海藻泥"] == 0.0
    assert state.daily.observed_effective_durations_s["淡水"] == 0.0

    # 跨日：永久秒产表完整保留，当日表清空
    rollover_if_new_day(state, "next")
    assert state.permanent.permanent_instant_items == {"淡水", "海藻泥"}
    assert state.daily.day_key == "next"
    assert not state.daily.daily_non_instant_items

    # 人工退让：永久表与当日表均完整保留，仅动态层清空
    state.daily.daily_non_instant_items.add("食盐")
    invalidate_on_human_yield(state)
    assert state.permanent.permanent_instant_items == {"淡水", "海藻泥"}
    assert state.daily.daily_non_instant_items == {"食盐"}
    assert not state.dynamic.stock


def test_mark_item_daily_non_instant_promotes_longer_and_probe_guard():
    recipes = _monotonic_recipes()
    state = _monotonic_state()

    newly = mark_item_daily_non_instant(
        state, "淡水", observed_duration_s=20.0, recipes=recipes
    )
    assert set(newly) == {"淡水", "海藻泥", "食盐"}
    assert state.daily.daily_non_instant_items == {"淡水", "海藻泥", "食盐"}
    assert state.daily.observed_effective_durations_s["淡水"] == 20.0
    assert needs_instant_probe(state, "淡水") is False
    assert needs_instant_probe(state, "海藻泥") is False
    assert needs_instant_probe(state, "食盐") is False
    assert needs_instant_probe(state, "粗铁") is True

    # 同厂更长耗时自动收录不得覆盖永久秒产表
    state2 = _monotonic_state()
    state2.permanent.permanent_instant_items.add("海藻泥")
    mark_item_daily_non_instant(state2, "淡水", observed_duration_s=20.0, recipes=recipes)
    assert "海藻泥" not in state2.daily.daily_non_instant_items
    assert "海藻泥" in state2.permanent.permanent_instant_items

    # 跨日清空当日非秒产表，永久表保留
    rollover_if_new_day(state, "next")
    assert not state.daily.daily_non_instant_items


def test_demote_permanent_instant_item_is_single_point_only():
    recipes = _monotonic_recipes()
    state = _monotonic_state()
    mark_item_permanent_instant(state, "海藻泥", recipes=recipes)
    assert state.permanent.permanent_instant_items == {"淡水", "海藻泥"}

    demote_permanent_instant_item(state, "海藻泥", observed_duration_s=30.0)
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert "海藻泥" in state.daily.daily_non_instant_items
    assert state.daily.observed_effective_durations_s["海藻泥"] == 30.0


def test_is_item_instant_under_daily_supports_state_permanent_and_monotonic():
    recipes = _monotonic_recipes()
    state = _monotonic_state()
    state.permanent.permanent_instant_items.add("海藻泥")

    # 永久秒产表直判 True
    assert is_item_instant_under_daily("海藻泥", state, recipes=recipes) is True
    # 同厂原始耗时单调推导：淡水(90) 短于永久秒产海藻泥(780) -> 必秒产；食盐(1800) 长于海藻泥 -> 绝不误推秒产
    assert is_item_instant_under_daily("淡水", state, recipes=recipes) is True
    assert is_item_instant_under_daily("食盐", state, recipes=recipes) is False
    # 当日非秒产表直判 False，且更长项同厂单调推导 False
    state.daily.daily_non_instant_items.add("粗铁")
    assert is_item_instant_under_daily("粗铁", state, recipes=recipes) is False
    # 兼容传入 daily + permanent_instant_items 关键字的旧签名
    assert (
        is_item_instant_under_daily(
            "淡水",
            state.daily,
            permanent_instant_items={"海藻泥"},
            recipes=recipes,
        )
        is True
    )


def test_store_roundtrip_permanent_and_daily_non_instant_and_backward_compat(tmp_path):
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
        permanent=FactoryPermanentCalibration({"淡水", "海藻泥"}),
    )
    state.daily.daily_non_instant_items = {"食盐", "黏土"}
    store.save(state)

    loaded = store.load(1, current_day_key="day")
    assert loaded.permanent.permanent_instant_items == {"淡水", "海藻泥"}
    assert loaded.daily.daily_non_instant_items == {"食盐", "黏土"}
    assert loaded == state

    # 向后兼容：缺少 permanent 字段与 daily_non_instant_items 字段的旧 JSON 恢复为空集
    path = tmp_path / "factory_progress_account_1.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "account_id": 1,
                "daily": {"day_key": "day"},
                "dynamic": {"calibrated": False, "stock": {}, "buildings": {}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    old = store.load(1, current_day_key="day")
    assert old.permanent.permanent_instant_items == set()
    assert old.daily.daily_non_instant_items == set()


def test_mark_item_permanent_instant_propagates_upstream_crafted_and_excludes_crops():
    """对称向上传播：确认粗铁秒产自动收录上游淡水并继续同厂向短传播；绝不卷入农作物。"""
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
    )
    state.daily.daily_non_instant_items.update({"粗铁", "淡水"})

    newly = mark_item_permanent_instant(state, "粗铁")
    assert "粗铁" in newly
    assert "淡水" in newly
    assert "粗铁" in state.permanent.permanent_instant_items
    assert "淡水" in state.permanent.permanent_instant_items
    assert "粗铁" not in state.daily.daily_non_instant_items
    assert "淡水" not in state.daily.daily_non_instant_items
    assert state.daily.observed_effective_durations_s["粗铁"] == 0.0
    assert state.daily.observed_effective_durations_s["淡水"] == 0.0
    # 农作物绝不被卷入
    assert "小麦" not in state.permanent.permanent_instant_items

    # 依赖农作物的 crafted（海鲜披萨依赖小麦/番茄）不向农作物传播；直接传农作物为空操作
    state2 = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
    )
    mark_item_permanent_instant(state2, "海鲜披萨")
    assert "海鲜披萨" in state2.permanent.permanent_instant_items
    assert "小麦" not in state2.permanent.permanent_instant_items
    assert "番茄" not in state2.permanent.permanent_instant_items
    assert mark_item_permanent_instant(state2, "小麦") == ()
    assert "小麦" not in state2.permanent.permanent_instant_items


def test_mark_item_daily_non_instant_propagates_downstream_crafted_and_excludes_crops():
    """对称向下传播：确认木板非秒产自动收录下游桌子/躺椅/晾衣架；跳过永久秒产且绝不卷入农作物。"""
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
    )
    # 预先把躺椅放进永久秒产，验证向下传播不会覆盖永久秒产表
    state.permanent.permanent_instant_items.add("躺椅")

    newly = mark_item_daily_non_instant(state, "木板", observed_duration_s=120.0)
    assert "木板" in newly
    assert "桌子" in state.daily.daily_non_instant_items
    assert "晾衣架" in state.daily.daily_non_instant_items
    assert "躺椅" not in state.daily.daily_non_instant_items
    assert "躺椅" in state.permanent.permanent_instant_items
    assert state.daily.observed_effective_durations_s["木板"] == 120.0

    # 农作物既不作为传播起点也不作为传播节点
    state2 = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
    )
    assert mark_item_daily_non_instant(state2, "小麦", observed_duration_s=60.0) == ()
    assert "小麦" not in state2.daily.daily_non_instant_items
    assert "海鲜披萨" not in state2.daily.daily_non_instant_items
    # 正常无永久秒产阻挡时，躺椅也被向下收录
    mark_item_daily_non_instant(state2, "木板", observed_duration_s=120.0)
    assert {"木板", "桌子", "躺椅", "晾衣架"}.issubset(
        state2.daily.daily_non_instant_items
    )


def test_should_skip_factory_visit_when_slot1_blocked_at_6_of_6_default_and_5_of_6_reserved():
    """默认 6/6 无预留：队首阻塞 6/6 时即便有秒产缺口也 0 点击跳过，5/6 仍可补满；
    显式传入 reserve_free_slots=1 时兼容旧 5/6 跳过语义。"""
    now_ms = 1_000_000
    recipes = _monotonic_recipes()

    def _make_state(queue_slots: tuple[str, ...]) -> AccountFactoryProgressState:
        return AccountFactoryProgressState(
            account_id=1,
            daily=FactoryDailyCalibration(
                day_key="2026-12-17",
                base_durations_s={"食盐": 1800.0},
                observed_effective_durations_s={"淡水": 0.0, "食盐": 1800.0},
                daily_non_instant_items={"食盐"},
            ),
            dynamic=FactoryDynamicProgress(
                calibrated=True,
                stock={"淡水": 10, "食盐": 10},  # 永久秒产淡水 < 50，存在秒产缺口
                buildings={
                    "海水提取厂": BuildingQueueState(
                        official_name="海水提取厂",
                        queue_slots=queue_slots,
                        slot1_remaining_s=1200.0 if queue_slots else None,
                        recorded_at_ms=now_ms,
                        queue_capacity=6,
                        level=3,
                    )
                },
            ),
            permanent=FactoryPermanentCalibration({"淡水"}),
        )

    # 1) 默认 6/6 无预留：6/6 满槽且第 1 槽为非秒产（食盐）-> 即便有秒产缺口也 0 点击跳过
    state_6_of_6 = _make_state(("食盐",) * 6)
    dec_6 = should_skip_factory_visit(
        state_6_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
    )
    assert dec_6.should_skip is True
    assert dec_6.reason == "no_work_due"
    assert dec_6.buildings_needing_visit == ()

    # 2) 默认 6/6 无预留：5/6 且未设置 next_claim_at_ms -> 仍有 1 个空槽可补满 -> 需要进厂
    state_5_of_6 = _make_state(("食盐",) * 5)
    dec_5_default = should_skip_factory_visit(
        state_5_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
    )
    assert dec_5_default.should_skip is False
    assert "海水提取厂" in dec_5_default.buildings_needing_visit

    # 3) 显式 reserve_free_slots=1：5/6 队首阻塞时即便有永久秒产缺口也 0 点击跳过；4/6 需进厂
    dec_5_reserved = should_skip_factory_visit(
        state_5_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
        reserve_free_slots=1,
    )
    assert dec_5_reserved.should_skip is True
    assert dec_5_reserved.reason == "no_work_due"
    assert dec_5_reserved.buildings_needing_visit == ()

    state_4_of_6 = _make_state(("食盐",) * 4)
    dec_4_reserved = should_skip_factory_visit(
        state_4_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
        reserve_free_slots=1,
    )
    assert dec_4_reserved.should_skip is False
    assert "海水提取厂" in dec_4_reserved.buildings_needing_visit

    # 4) 空队列且有永久秒产（淡水 < 50）缺口 -> 需要进厂
    state_empty = _make_state(())
    dec_empty = should_skip_factory_visit(
        state_empty,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
    )
    assert dec_empty.should_skip is False
    assert "海水提取厂" in dec_empty.buildings_needing_visit


def test_derive_slot1_blocked_buildings_matches_ledger_contract():
    """纯领域 derive_slot1_blocked_buildings 与 should_skip_factory_visit 队首阻塞口径完全一致。"""
    from types import SimpleNamespace

    from backend.engine.factory_progress_ledger import derive_slot1_blocked_buildings

    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration("2026-12-17", daily_non_instant_items={"食盐"}),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            buildings={
                "海水提取厂": BuildingQueueState("海水提取厂", ("食盐", "淡水")),
                "材料厂": BuildingQueueState("材料厂", ("布匹",)),
                "建材厂": BuildingQueueState("建材厂", ()),
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水", "布匹"}),
    )
    factories = {
        "金属厂": SimpleNamespace(queue_occupied=2, in_progress={"粗铁": 2}),
        "玩具厂": SimpleNamespace(queue_occupied=1, in_progress={}),
    }
    blocked = derive_slot1_blocked_buildings(
        state,
        factories=factories,
        effective_instant_items={"淡水", "布匹"},
    )
    assert blocked == {"海水提取厂", "金属厂", "玩具厂"}


def test_store_roundtrip_next_claim_at_ms_and_legacy_json_compat(tmp_path):
    """BuildingQueueState.next_claim_at_ms 持久化往返一致，且兼容缺失该字段的旧 JSON。"""
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        9,
        FactoryDailyCalibration(
            "2026-12-18",
            observed_effective_durations_s={"食盐": 600.0},
            daily_non_instant_items={"食盐"},
        ),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"食盐": 4},
            buildings={
                "海水提取厂": BuildingQueueState(
                    official_name="海水提取厂",
                    queue_slots=("食盐", "淡水"),
                    slot1_remaining_s=540.0,
                    recorded_at_ms=1_000_000,
                    queue_capacity=6,
                    level=3,
                    next_claim_at_ms=1_540_000,
                )
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水"}),
    )
    path = store.save(state)
    loaded = store.load(9, current_day_key="2026-12-18")
    assert loaded == state
    assert loaded.dynamic.buildings["海水提取厂"].next_claim_at_ms == 1_540_000

    # 人工退让清空动态层（含 next_claim_at_ms），完整保留永久秒产表与当日实测耗时表
    cleared = store.clear_dynamic(9, current_day_key="2026-12-18")
    assert cleared.dynamic.buildings == {}
    assert cleared.dynamic.calibrated is False
    assert cleared.permanent.permanent_instant_items == {"淡水"}
    assert cleared.daily.observed_effective_durations_s == {"食盐": 600.0}
    assert cleared.daily.daily_non_instant_items == {"食盐"}

    # 旧版本 JSON 缺少 next_claim_at_ms 字段时安全恢复为 None
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "account_id": 9,
                "daily": {"day_key": "2026-12-18"},
                "permanent": {"permanent_instant_items": ["淡水"]},
                "dynamic": {
                    "calibrated": True,
                    "stock": {"食盐": 4},
                    "buildings": {
                        "海水提取厂": {
                            "official_name": "海水提取厂",
                            "queue_slots": ["食盐"],
                            "slot1_remaining_s": 500.0,
                            "recorded_at_ms": 1_000_000,
                            "queue_capacity": 6,
                            "level": 3,
                        }
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    legacy = store.load(9, current_day_key="2026-12-18")
    assert legacy.dynamic.buildings["海水提取厂"].next_claim_at_ms is None
    assert legacy.dynamic.buildings["海水提取厂"].queue_slots == ("食盐",)


def test_reconcile_and_mutation_passthrough_and_update_next_claim_at_ms():
    """reconcile 与 record_building_action_mutation 支持 next_claim_at_ms 透传、保留与显式清空。"""
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("2026-12-18"),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"食盐": 2},
            buildings={
                "海水提取厂": BuildingQueueState(
                    "海水提取厂",
                    ("食盐", "食盐"),
                    slot1_remaining_s=100.0,
                    recorded_at_ms=1000,
                    next_claim_at_ms=101_000,
                )
            },
        ),
    )

    # 1) reconcile 显式传入 next_claim_at_ms -> 更新为新值
    reconcile_building_visit_queue_delta(
        state,
        building="海水提取厂",
        observed_queue_slots=("食盐",),
        slot1_remaining_s=600.0,
        now_ms=200_000,
        next_claim_at_ms=800_000,
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms == 800_000

    # 2) mutation 未传入 next_claim_at_ms 且队首未变 -> 保留既有 next_claim_at_ms
    record_building_action_mutation(
        state,
        building="海水提取厂",
        item="淡水",
        is_instant=False,
        now_ms=201_000,
        observed_queue_slots=("食盐", "淡水"),
        recipes={},
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms == 800_000

    # 3) mutation 显式更新 next_claim_at_ms
    record_building_action_mutation(
        state,
        building="海水提取厂",
        item="食盐",
        is_instant=False,
        now_ms=202_000,
        observed_queue_slots=("食盐", "淡水", "食盐"),
        next_claim_at_ms=950_000,
        recipes={},
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms == 950_000

    # 4) mutation 显式传 None 清空 next_claim_at_ms
    record_building_action_mutation(
        state,
        building="海水提取厂",
        item="食盐",
        is_instant=False,
        now_ms=203_000,
        observed_queue_slots=("食盐",),
        next_claim_at_ms=None,
        recipes={},
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms is None

    # 5) reconcile 变为空队列时自动置 None，不残留过期时间戳
    reconcile_building_visit_queue_delta(
        state,
        building="海水提取厂",
        observed_queue_slots=(),
        slot1_remaining_s=None,
        now_ms=999_000,
        next_claim_at_ms=1_100_000,
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms is None


def test_compute_queue_next_claim_at_ms_all_cases():
    """覆盖空队列、整队全槽累加（不截断）、含未知槽时跳过未知槽累加其余已知槽、队尾/中间秒产与 OCR 缺失兜底。"""
    assert DEFAULT_MIN_BATCH_DURATION_S == 900.0
    assert DEFAULT_MISSING_COUNTDOWN_FALLBACK_S == 300.0

    now_ms = 1_000_000
    recipes = {
        "长品": RecipeNode("长品", "crafted", building_official="金属厂", duration_seconds=900),
        "短品": RecipeNode("短品", "crafted", building_official="建材厂", duration_seconds=180),
        "未知品": RecipeNode("未知品", "crafted", building_official="建材厂", duration_seconds=240),
        "纯未知": RecipeNode("纯未知", "crafted", building_official="建材厂"),
        "淡水": RecipeNode("淡水", "crafted", building_official="海水提取厂", duration_seconds=90),
    }
    daily = FactoryDailyCalibration(
        day_key="2026-12-18",
        observed_effective_durations_s={"短品": 120.0, "长品": 600.0, "零秒品": 0.0},
    )

    # 1) 空队列 -> None
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=(),
            slot1_remaining_s=None,
            daily=daily,
            recipes=recipes,
        )
        is None
    )

    # 2) 单件 > 5m：整队全槽累加，不再在 > 5m 处截断（420 + 120 + 120 = 660s）
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("长品", "短品", "短品"),
            slot1_remaining_s=420.0,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 660_000
    )

    # 3) 短耗时多槽：整队 4 槽全部累加（120 * 4 = 480s）
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品", "短品", "短品", "短品"),
            slot1_remaining_s=120.0,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 480_000
    )

    # 4) 边界 acc_s == 300.0 同样继续累加后续所有已知槽（300 + 120 = 420s）
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品", "短品"),
            slot1_remaining_s=300.0,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 420_000
    )

    # 5) 含未知耗时槽：跳过未知槽并累加未知槽以外的所有已知槽（120 + 120 = 240s），且标记 has_unknown_slot=True
    assert estimate_queue_known_remaining_s(
        queue_slots=("短品", "未知品", "短品"),
        slot1_remaining_s=120.0,
        daily=daily,
        recipes=recipes,
    ) == (240.0, True)
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品", "未知品", "短品"),
            slot1_remaining_s=120.0,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 240_000
    )
    assert estimate_queue_known_remaining_s(
        queue_slots=("短品", "未知品", "长品", "短品"),
        slot1_remaining_s=90.0,
        daily=daily,
        recipes=recipes,
    ) == (810.0, True)

    # 6) 队尾/中间秒产（永久秒产 & 当日已测 0s）按 0s 计且不中断后续全槽扫描
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品", "淡水", "零秒品"),
            slot1_remaining_s=110.0,
            daily=daily,
            permanent_instant_items={"淡水"},
            recipes=recipes,
        )
        == now_ms + 110_000
    )
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品", "淡水", "短品", "零秒品", "短品", "短品"),
            slot1_remaining_s=100.0,
            daily=daily,
            permanent_instant_items={"淡水"},
            recipes=recipes,
        )
        == now_ms + 460_000  # 100 + 0 + 120 + 0 + 120 + 120 = 460s
    )

    # 7) 第 1 槽倒计时 OCR 缺失：依次回退 永久秒产(0) -> 当日实测耗时 -> 配方原始耗时 -> fallback 300s
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("短品",),
            slot1_remaining_s=None,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 120_000
    )
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("未知品",),
            slot1_remaining_s=None,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 240_000
    )
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("纯未知",),
            slot1_remaining_s=None,
            daily=daily,
            recipes=recipes,
        )
        == now_ms + 300_000
    )
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("纯未知",),
            slot1_remaining_s=-5.0,
            daily=daily,
            recipes=recipes,
            missing_countdown_fallback_s=180.0,
        )
        == now_ms + 180_000
    )
    assert (
        compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=("淡水",),
            slot1_remaining_s=None,
            daily=daily,
            permanent_instant_items={"淡水"},
            recipes=recipes,
        )
        == now_ms
    )


def test_should_skip_factory_visit_next_claim_at_min_wakeup_and_fill_non_empty_instant():
    """验证 next_claim_at_ms 到期唤醒、短耗时多槽未到期跳过、多厂 min(...) 唤醒与空位补秒产。"""
    now_ms = 1_000_000
    recipes = _monotonic_recipes()

    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(
            day_key="2026-12-18",
            observed_effective_durations_s={"淡水": 0.0, "食盐": 120.0, "粗铁": 1200.0},
            daily_non_instant_items={"食盐", "粗铁"},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"淡水": 50, "食盐": 10, "粗铁": 10},
            buildings={
                # 短耗时 3 槽合并批次（总 360s）：仅过 150s 时第 1 槽已过 120s，但整体未到 next_claim_at_ms
                "海水提取厂": BuildingQueueState(
                    official_name="海水提取厂",
                    queue_slots=("食盐", "食盐", "食盐"),
                    slot1_remaining_s=120.0,
                    recorded_at_ms=now_ms,
                    queue_capacity=6,
                    level=3,
                    next_claim_at_ms=now_ms + 360_000,
                ),
                # 金属厂单件长耗时，next_claim_at_ms 更晚
                "金属厂": BuildingQueueState(
                    official_name="金属厂",
                    queue_slots=("粗铁",),
                    slot1_remaining_s=1200.0,
                    recorded_at_ms=now_ms,
                    queue_capacity=6,
                    level=2,
                    next_claim_at_ms=now_ms + 1_200_000,
                ),
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水"}),
    )

    # 1) 第 1 槽已过 120s 但整体未到 next_claim_at_ms(360s)，且无秒产缺口 -> 0 点击跳过，唤醒点取多厂 min
    dec_mid = should_skip_factory_visit(
        state,
        now_ms=now_ms + 150_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐"), "金属厂": ("粗铁",)},
        stock_targets={"淡水": 50, "食盐": 50, "粗铁": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
    )
    assert dec_mid.should_skip is True
    assert dec_mid.reason == "no_work_due"
    assert dec_mid.next_wakeup_ms == now_ms + 360_000

    # 2) 海水提取厂到点（now >= next_claim_at_ms）-> 必进海水提取厂；另一厂未到期保留其 wakeup
    dec_due = should_skip_factory_visit(
        state,
        now_ms=now_ms + 360_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐"), "金属厂": ("粗铁",)},
        stock_targets={"淡水": 50, "食盐": 50, "粗铁": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
    )
    assert dec_due.should_skip is False
    assert dec_due.buildings_needing_visit == ("海水提取厂",)
    assert dec_due.next_wakeup_ms == now_ms + 1_200_000

    # 3) 未到期但淡水跌破水位（存在秒产缺口）且海水提取厂有空位（3/6）：
    #    fill_non_empty_instant_slots=True -> 进厂做空位补秒产；False -> 仍 0 点击跳过
    state.dynamic.stock["淡水"] = 20
    dec_fill_on = should_skip_factory_visit(
        state,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐"), "金属厂": ("粗铁",)},
        stock_targets={"淡水": 50, "食盐": 50, "粗铁": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
    )
    assert dec_fill_on.should_skip is False
    assert dec_fill_on.buildings_needing_visit == ("海水提取厂",)

    dec_fill_off = should_skip_factory_visit(
        state,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐"), "金属厂": ("粗铁",)},
        stock_targets={"淡水": 50, "食盐": 50, "粗铁": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
    )
    assert dec_fill_off.should_skip is True
    assert dec_fill_off.next_wakeup_ms == now_ms + 360_000

    # 4) 6/6 满槽且未到期：即便启用 fill_non_empty_instant_slots 且有秒产缺口，无空位 -> 0 点击跳过
    state.dynamic.buildings["海水提取厂"] = BuildingQueueState(
        official_name="海水提取厂",
        queue_slots=("食盐",) * 6,
        slot1_remaining_s=600.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 600_000,
    )
    dec_full_6 = should_skip_factory_visit(
        state,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐"), "金属厂": ("粗铁",)},
        stock_targets={"淡水": 50, "食盐": 50, "粗铁": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
    )
    assert dec_full_6.should_skip is True
    assert dec_full_6.next_wakeup_ms == now_ms + 600_000

    # 5) respect_next_claim_at=False 时忽略显式 next_claim_at_ms，回退投影推导
    state.dynamic.buildings["海水提取厂"] = BuildingQueueState(
        official_name="海水提取厂",
        queue_slots=("食盐", "食盐", "食盐"),
        slot1_remaining_s=120.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 360_000,
    )
    state.dynamic.stock["淡水"] = 50
    dec_ignore = should_skip_factory_visit(
        state,
        now_ms=now_ms + 150_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
        respect_next_claim_at=False,
    )
    assert dec_ignore.should_skip is False
    assert dec_ignore.buildings_needing_visit == ("海水提取厂",)


def test_estimate_queue_known_remaining_s_and_top_up_short_non_empty_skip_gate():
    """验证 estimate_queue_known_remaining_s 与 top_up_short_non_empty 的 0 点击预判边界。"""
    now_ms = 2_000_000
    recipes = {
        "短品": RecipeNode("短品", "crafted", building_official="材料厂", duration_seconds=120),
        "长品": RecipeNode("长品", "crafted", building_official="材料厂", duration_seconds=600),
        "未知品": RecipeNode("未知品", "crafted", building_official="材料厂"),
        "淡水": RecipeNode("淡水", "crafted", building_official="材料厂", duration_seconds=0),
        "下游成品": RecipeNode(
            "下游成品",
            "crafted",
            building_official="家具作坊",
            duration_seconds=600,
            ingredients=(("短品", 1),),
        ),
    }
    daily = FactoryDailyCalibration(
        day_key="2026-12-18",
        observed_effective_durations_s={"短品": 120.0, "长品": 600.0},
        daily_non_instant_items={"短品", "长品", "未知品"},
    )

    assert estimate_queue_known_remaining_s(
        queue_slots=(), slot1_remaining_s=None, daily=daily, recipes=recipes
    ) == (0.0, False)
    assert estimate_queue_known_remaining_s(
        queue_slots=("短品", "淡水"),
        slot1_remaining_s=90.0,
        daily=daily,
        permanent_instant_items={"淡水"},
        recipes=recipes,
    ) == (90.0, False)
    assert estimate_queue_known_remaining_s(
        queue_slots=("短品", "未知品"),
        slot1_remaining_s=90.0,
        daily=daily,
        recipes=recipes,
    ) == (90.0, True)

    state = AccountFactoryProgressState(
        account_id=1,
        daily=daily,
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"淡水": 50, "短品": 10, "长品": 10, "未知品": 10},
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=("短品",),
                    slot1_remaining_s=90.0,
                    recorded_at_ms=now_ms,
                    queue_capacity=6,
                    level=3,
                    next_claim_at_ms=now_ms + 90_000,
                )
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水"}),
    )

    # 1) 剩余 90s < 300s，开启 top_up_short_non_empty -> 必须放行进厂
    dec_short = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
        top_up_short_non_empty=True,
    )
    assert dec_short.should_skip is False
    assert dec_short.buildings_needing_visit == ("材料厂",)

    # 1b) 剩余 180s + 短品 120s 恰好等于 300s（<= 5 分钟含等号）-> 必须放行续排
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品",),
        slot1_remaining_s=180.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 180_000,
    )
    dec_exact_fit_300 = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
    )
    assert dec_exact_fit_300.should_skip is False
    assert dec_exact_fit_300.buildings_needing_visit == ("材料厂",)

    # 2) 恰好剩余 300s（不严格小于 300s）-> 0 点击跳过
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品",),
        slot1_remaining_s=300.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 300_000,
    )
    dec_eq = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
        top_up_short_non_empty=True,
        min_batch_seconds=300.0,
    )
    assert dec_eq.should_skip is True

    # 3) 第 2 槽含未知耗时项 -> 不得盲目放行续排，0 点击跳过
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品", "未知品"),
        slot1_remaining_s=90.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 90_000,
    )
    dec_unknown = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
        top_up_short_non_empty=True,
    )
    assert dec_unknown.should_skip is True

    # 4) 多槽队列中第 1 槽已在投影中完工，第 2 槽仍剩 590s -> 不得误判为 < 300s，0 点击跳过
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品", "长品"),
        slot1_remaining_s=120.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 720_000,
    )
    dec_advanced = should_skip_factory_visit(
        state,
        now_ms=now_ms + 130_000,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=True,
        top_up_short_non_empty=True,
        min_batch_seconds=300.0,
    )
    assert dec_advanced.should_skip is True

    # 5) 仅在 observed_instant_items 中（尚未写入 permanent）的秒产在第 2 槽时不得被误判为未知槽
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品", "未知品"),
        slot1_remaining_s=90.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 90_000,
    )
    dec_obs_instant = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        observed_instant_items={"未知品"},
        fill_non_empty_instant_slots=True,
        top_up_short_non_empty=True,
    )
    assert dec_obs_instant.should_skip is False
    assert dec_obs_instant.buildings_needing_visit == ("材料厂",)

    # 6) 剩余 90s 但仅剩长品(600s)或未知项，没有任何已知短耗时可塞入 < 300s 预算 -> 0 点击跳过
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品",),
        slot1_remaining_s=90.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 90_000,
    )
    dec_no_fit = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("淡水", "长品", "未知品")},
        stock_targets={"淡水": 50, "长品": 50, "未知品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
        min_batch_seconds=300.0,
    )
    assert dec_no_fit.should_skip is True

    # 6b) 若建筑仅解锁 1 个产品（如仅解锁长品 480s），当前剩 500s < 900s（剩余预算 400s < 480s），
    #     允许进厂续排 1 件刚好覆盖 900s 周期；一旦 >= 900s 或解锁 >= 2 品则 0 点击跳过
    state.daily.observed_effective_durations_s["长品"] = 480.0
    state.daily.unlocked_items_by_building["材料厂"] = ("长品",)
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("长品",),
        slot1_remaining_s=500.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=1,
        next_claim_at_ms=now_ms + 500_000,
    )
    dec_single_cover = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("长品",)},
        stock_targets={"长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
        min_batch_seconds=900.0,
    )
    assert dec_single_cover.should_skip is False
    assert dec_single_cover.buildings_needing_visit == ("材料厂",)

    state.daily.unlocked_items_by_building["材料厂"] = ("短品", "长品")
    dec_multi_still_skip = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"材料厂": ("长品",)},
        stock_targets={"长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
        min_batch_seconds=900.0,
    )
    assert dec_multi_still_skip.should_skip is True
    state.daily.observed_effective_durations_s["长品"] = 600.0
    state.daily.unlocked_items_by_building.pop("材料厂", None)
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品",),
        slot1_remaining_s=90.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=now_ms + 90_000,
    )

    # 7) 工厂最低 5 分钟循环下界 min_next_visit_at_ms 未到期 -> 即使某厂 next_claim_at_ms < 5 分钟也 0 点击跳过
    state.dynamic.min_next_visit_at_ms = now_ms + 300_000
    dec_min_cd = should_skip_factory_visit(
        state,
        now_ms=now_ms + 180_000,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
    )
    assert dec_min_cd.should_skip is True
    assert dec_min_cd.reason == "min_visit_cooldown"
    assert dec_min_cd.next_wakeup_ms == now_ms + 300_000
    # 5 分钟一到 -> 放行进厂（此时 90s 队列已自然完工变空）
    dec_after_5m = should_skip_factory_visit(
        state,
        now_ms=now_ms + 300_000,
        target_items_by_building={"材料厂": ("淡水", "短品", "长品")},
        stock_targets={"淡水": 50, "短品": 50, "长品": 50},
        recipes=recipes,
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
    )
    assert dec_after_5m.should_skip is False
    state.dynamic.min_next_visit_at_ms = None

    # 8) decay_slot1_remaining_s 扣减流逝且下界为 0.0
    b_sample = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("短品",),
        slot1_remaining_s=45.0,
        recorded_at_ms=now_ms,
    )
    assert decay_slot1_remaining_s(None, now_ms) is None
    assert decay_slot1_remaining_s(b_sample, now_ms + 15_000) == 30.0
    assert decay_slot1_remaining_s(b_sample, now_ms + 90_000) == 0.0


def test_rollover_preserves_non_instant_within_7_days_and_resets_at_7_days():
    """跨 1~6 天仅清动态层并保留非秒产/实测耗时与原锚点；满 7 天重置静态校准，永久秒产始终保留。"""
    assert DEFAULT_NON_INSTANT_REFRESH_DAYS == 7

    daily = FactoryDailyCalibration(
        day_key="2026-12-01",
        fixed_reduction_secs=180.0,
        speed_bonus_ratio=0.25,
        reduction_calibrated=True,
        base_durations_s={"食盐": 1800.0},
        observed_effective_durations_s={"食盐": 420.0},
        unlocked_items_by_building={"海水提取厂": ("淡水", "食盐")},
        daily_non_instant_items={"食盐"},
    )
    assert daily.non_instant_calibrated_day_key == "2026-12-01"

    state = AccountFactoryProgressState(
        account_id=1,
        daily=daily,
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"淡水": 20, "食盐": 5},
            buildings={
                "海水提取厂": BuildingQueueState(
                    "海水提取厂", ("食盐",), slot1_remaining_s=300.0, recorded_at_ms=1000
                )
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水"}),
    )

    # 1) 跨 1 天（2026-12-02）：动态层清空，非秒产/实测耗时/减时/已解锁完整保留，锚点不漂移
    rollover_if_new_day(state, "2026-12-02")
    assert state.daily.day_key == "2026-12-02"
    assert state.daily.non_instant_calibrated_day_key == "2026-12-01"
    assert state.daily.daily_non_instant_items == {"食盐"}
    assert state.daily.observed_effective_durations_s == {"食盐": 420.0}
    assert state.daily.base_durations_s == {"食盐": 1800.0}
    assert state.daily.unlocked_items_by_building == {"海水提取厂": ("淡水", "食盐")}
    assert state.daily.fixed_reduction_secs == 180.0
    assert state.daily.speed_bonus_ratio == 0.25
    assert state.daily.reduction_calibrated is True
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}
    assert state.dynamic.buildings == {}

    # 2) 跨 6 天（2026-12-07，距锚点 6 天 < 7）：仍完整保留静态非秒产校准与原锚点
    state.dynamic.calibrated = True
    state.dynamic.stock["食盐"] = 9
    rollover_if_new_day(state, "2026-12-07")
    assert state.daily.day_key == "2026-12-07"
    assert state.daily.non_instant_calibrated_day_key == "2026-12-01"
    assert state.daily.daily_non_instant_items == {"食盐"}
    assert state.daily.observed_effective_durations_s == {"食盐": 420.0}
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}

    # 3) 跨 7 天（2026-12-08，距锚点 7 天 >= 7）：清空非秒产表、实测耗时与动态层，新锚点重置，永久秒产保留
    state.dynamic.calibrated = True
    state.dynamic.stock["淡水"] = 12
    rollover_if_new_day(state, "2026-12-08")
    assert state.daily.day_key == "2026-12-08"
    assert state.daily.non_instant_calibrated_day_key == "2026-12-08"
    assert state.daily.daily_non_instant_items == set()
    assert state.daily.observed_effective_durations_s == {}
    assert state.daily.base_durations_s == {}
    assert state.daily.unlocked_items_by_building == {}
    assert state.daily.fixed_reduction_secs == 0.0
    assert state.daily.speed_bonus_ratio == 0.0
    assert state.daily.reduction_calibrated is False
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}

    # 4) 日期倒退（< 0）时安全重置静态校准与锚点
    state.daily.daily_non_instant_items.add("粗铁")
    state.daily.observed_effective_durations_s["粗铁"] = 500.0
    rollover_if_new_day(state, "2026-12-07")
    assert state.daily.day_key == "2026-12-07"
    assert state.daily.non_instant_calibrated_day_key == "2026-12-07"
    assert state.daily.daily_non_instant_items == set()
    assert state.daily.observed_effective_durations_s == {}
    assert state.permanent.permanent_instant_items == {"淡水"}


def test_store_load_backward_compat_missing_non_instant_calibrated_day_key(tmp_path):
    """旧持久化 JSON 缺失 non_instant_calibrated_day_key 时自动用 day_key 回填并遵循 7 天周期。"""
    store = FactoryProgressStore(tmp_path)
    path = tmp_path / "factory_progress_account_5.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "account_id": 5,
                "daily": {
                    "day_key": "2026-12-01",
                    "fixed_reduction_secs": 120.0,
                    "speed_bonus_ratio": 0.1,
                    "reduction_calibrated": True,
                    "base_durations_s": {"食盐": 1800.0},
                    "observed_effective_durations_s": {"食盐": 450.0},
                    "unlocked_items_by_building": {"海水提取厂": ["淡水", "食盐"]},
                    "daily_non_instant_items": ["食盐"],
                },
                "permanent": {"permanent_instant_items": ["淡水"]},
                "dynamic": {
                    "calibrated": True,
                    "stock": {"食盐": 4},
                    "buildings": {},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 跨 3 天加载：自动回填锚点 2026-12-01，保留非秒产表与实测耗时，仅清动态层
    loaded_d4 = store.load(5, current_day_key="2026-12-04")
    assert loaded_d4.daily.day_key == "2026-12-04"
    assert loaded_d4.daily.non_instant_calibrated_day_key == "2026-12-01"
    assert loaded_d4.daily.daily_non_instant_items == {"食盐"}
    assert loaded_d4.daily.observed_effective_durations_s == {"食盐": 450.0}
    assert loaded_d4.permanent.permanent_instant_items == {"淡水"}
    assert loaded_d4.dynamic.calibrated is False
    assert loaded_d4.dynamic.stock == {}

    # 跨 7 天加载：自动清空非秒产表与实测耗时，保留永久秒产表
    loaded_d8 = store.load(5, current_day_key="2026-12-08")
    assert loaded_d8.daily.day_key == "2026-12-08"
    assert loaded_d8.daily.non_instant_calibrated_day_key == "2026-12-08"
    assert loaded_d8.daily.daily_non_instant_items == set()
    assert loaded_d8.daily.observed_effective_durations_s == {}
    assert loaded_d8.permanent.permanent_instant_items == {"淡水"}


def test_invalidate_non_instant_calibration_and_store_clear(tmp_path):
    """主动手动刷新立即清空非秒产表、实测耗时、减时校准与动态层，同时保留永久秒产表、原始耗时与已解锁清单。"""
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        account_id=12,
        daily=FactoryDailyCalibration(
            day_key="2026-12-03",
            non_instant_calibrated_day_key="2026-12-01",
            fixed_reduction_secs=240.0,
            speed_bonus_ratio=0.15,
            reduction_calibrated=True,
            base_durations_s={"食盐": 1800.0, "粗铁": 1200.0},
            observed_effective_durations_s={"食盐": 360.0, "粗铁": 600.0},
            unlocked_items_by_building={"海水提取厂": ("淡水", "食盐")},
            daily_non_instant_items={"食盐", "粗铁"},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"淡水": 30, "食盐": 8},
            buildings={
                "海水提取厂": BuildingQueueState(
                    "海水提取厂",
                    ("食盐",),
                    slot1_remaining_s=200.0,
                    recorded_at_ms=10_000,
                    next_claim_at_ms=210_000,
                )
            },
        ),
        permanent=FactoryPermanentCalibration({"淡水"}),
    )

    # 1) 纯函数主动刷新（不传 current_day_key 时沿用当前 day_key 并同步锚点）
    invalidate_non_instant_calibration(state, reason="player_upgraded_tech")
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert state.daily.day_key == "2026-12-03"
    assert state.daily.non_instant_calibrated_day_key == "2026-12-03"
    assert state.daily.daily_non_instant_items == set()
    assert state.daily.observed_effective_durations_s == {}
    assert state.daily.fixed_reduction_secs == 0.0
    assert state.daily.speed_bonus_ratio == 0.0
    assert state.daily.reduction_calibrated is False
    assert state.daily.base_durations_s == {"食盐": 1800.0, "粗铁": 1200.0}
    assert state.daily.unlocked_items_by_building == {"海水提取厂": ("淡水", "食盐")}
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}
    assert state.dynamic.buildings == {}
    assert state.dynamic.dirty_reason == "player_upgraded_tech"

    # 2) Store 持久化路径：重新填充后调 clear_non_instant_calibration 原子落盘并可重载验证
    state.daily.daily_non_instant_items.add("食盐")
    state.daily.observed_effective_durations_s["食盐"] = 300.0
    state.daily.fixed_reduction_secs = 180.0
    state.daily.reduction_calibrated = True
    state.dynamic.calibrated = True
    state.dynamic.stock["食盐"] = 4
    store.save(state)

    cleared = store.clear_non_instant_calibration(
        12,
        current_day_key="2026-12-05",
        reason="manual_non_instant_refresh",
    )
    assert cleared.permanent.permanent_instant_items == {"淡水"}
    assert cleared.daily.day_key == "2026-12-05"
    assert cleared.daily.non_instant_calibrated_day_key == "2026-12-05"
    assert cleared.daily.daily_non_instant_items == set()
    assert cleared.daily.observed_effective_durations_s == {}
    assert cleared.daily.base_durations_s == {"食盐": 1800.0, "粗铁": 1200.0}
    assert cleared.daily.unlocked_items_by_building == {"海水提取厂": ("淡水", "食盐")}
    assert cleared.dynamic.calibrated is False
    assert cleared.dynamic.dirty_reason == "manual_non_instant_refresh"

    reloaded = store.load(12, current_day_key="2026-12-05")
    assert reloaded == cleared


def test_classify_entry_queue_snapshot_empty_non_empty_and_fallback_probe():
    """进厂截图 < 5s 判空原语完整覆盖 empty / non_empty / fallback_probe_5s 三态。"""
    assert DEFAULT_ENTRY_EMPTY_THRESHOLD_S == 5.0

    daily = FactoryDailyCalibration(
        day_key="2026-12-19",
        observed_effective_durations_s={
            "零秒产": 0.0,
            "微短品": 4.0,
            "短品": 120.0,
        },
    )
    permanent = {"淡水"}

    # 1. 空队列（0 槽）-> empty
    res_zero = classify_entry_queue_snapshot(
        queue_occupied=0,
        queue_slots=(),
        slot1_remaining_s=None,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert isinstance(res_zero, EntryQueueClassification)
    assert res_zero.classification == "empty"
    assert res_zero.known_total_remaining_s == 0.0
    assert res_zero.has_unknown_slot is False

    # 2. 单槽剩余 4.9s < 5s 且无未知后槽 -> empty
    res_single_under = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=("短品",),
        slot1_remaining_s=4.9,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_single_under.classification == "empty"
    assert res_single_under.known_total_remaining_s == 4.9
    assert res_single_under.has_unknown_slot is False

    # 3. 多槽：第 1 槽 3.0s + 后续均为已知秒产（永久秒产 & 0s 实测秒产）-> 总计 3.0s < 5s -> empty
    res_instant_tail = classify_entry_queue_snapshot(
        queue_occupied=3,
        queue_slots=("短品", "淡水", "零秒产"),
        slot1_remaining_s=3.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_instant_tail.classification == "empty"
    assert res_instant_tail.known_total_remaining_s == 3.0
    assert res_instant_tail.has_unknown_slot is False

    # 4. 第 1 槽倒计时不可读，但全部占用槽均已知为永久/0s 秒产 -> empty
    res_all_instants = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("淡水", "零秒产"),
        slot1_remaining_s=None,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_all_instants.classification == "empty"
    assert res_all_instants.known_total_remaining_s == 0.0
    assert res_all_instants.has_unknown_slot is False

    # 5. 单槽恰好 5.0s (>= 5.0s) -> non_empty（0 等待）
    res_eq_5 = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=("短品",),
        slot1_remaining_s=5.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_eq_5.classification == "non_empty"
    assert res_eq_5.known_total_remaining_s == 5.0
    assert res_eq_5.has_unknown_slot is False

    # 6. 第 1 槽 2.0s < 5s，但第 2 槽已知 4.0s，累加 6.0s >= 5s -> non_empty（0 等待）
    res_sum_over_5 = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品", "微短品"),
        slot1_remaining_s=2.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_sum_over_5.classification == "non_empty"
    assert res_sum_over_5.known_total_remaining_s == 6.0
    assert res_sum_over_5.has_unknown_slot is False

    # 7. 第 1 槽 2.0s + 第 2 槽 4.0s + 第 3 槽未知 -> 已知下界 6.0s >= 5s 仍直接判 non_empty（0 等待）
    res_lower_bound_over_5 = classify_entry_queue_snapshot(
        queue_occupied=3,
        queue_slots=("短品", "微短品", "未知品"),
        slot1_remaining_s=2.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_lower_bound_over_5.classification == "non_empty"
    assert res_lower_bound_over_5.known_total_remaining_s == 6.0
    assert res_lower_bound_over_5.has_unknown_slot is True

    # 8. 队列非空且第 1 槽倒计时不可读（None 或负数），且非全已知秒产 -> fallback_probe_5s
    res_unreadable_none = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=("短品",),
        slot1_remaining_s=None,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_unreadable_none.classification == "fallback_probe_5s"
    assert res_unreadable_none.has_unknown_slot is True

    res_unreadable_neg = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("淡水", "未知品"),
        slot1_remaining_s=-1.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_unreadable_neg.classification == "fallback_probe_5s"
    assert res_unreadable_neg.has_unknown_slot is True

    # 9. 已知总计 < 5s 但存在未知后槽（未实测品名 或 占位 None 或 识别槽数少于占用槽数）-> fallback_probe_5s
    res_unknown_item = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品", "未知品"),
        slot1_remaining_s=2.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_unknown_item.classification == "fallback_probe_5s"
    assert res_unknown_item.known_total_remaining_s == 2.0
    assert res_unknown_item.has_unknown_slot is True

    res_missing_slot_name = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品",),
        slot1_remaining_s=2.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_missing_slot_name.classification == "fallback_probe_5s"
    assert res_missing_slot_name.known_total_remaining_s == 2.0
    assert res_missing_slot_name.has_unknown_slot is True

    res_none_slot = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品", None),
        slot1_remaining_s=2.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_none_slot.classification == "fallback_probe_5s"
    assert res_none_slot.has_unknown_slot is True

    # 10. 单槽无名但倒计时已读出 < 5s（无后槽），以及尾部固定长度 None 填充槽 -> empty
    res_single_unnamed = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=(),
        slot1_remaining_s=3.5,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_single_unnamed.classification == "empty"
    assert res_single_unnamed.known_total_remaining_s == 3.5
    assert res_single_unnamed.has_unknown_slot is False

    res_padded_none = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=("短品", None, None),
        slot1_remaining_s=2.5,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_padded_none.classification == "empty"
    assert res_padded_none.has_unknown_slot is False

    # 11. 视觉占用数漏读为 0 但槽名列表非空且倒计时 >= 5s -> 不得误判为空厂
    res_mismatch_occ = classify_entry_queue_snapshot(
        queue_occupied=0,
        queue_slots=("短品",),
        slot1_remaining_s=10.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_mismatch_occ.classification == "non_empty"
    assert res_mismatch_occ.known_total_remaining_s == 10.0

    # 12. 倒计时不可读（None 或 < 0），但后续已知槽耗时之和 >= 5.0s -> 下界已达阈值，直接判 non_empty（0 等待）
    res_unreadable_tail_ge_5 = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品", "短品"),
        slot1_remaining_s=None,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_unreadable_tail_ge_5.classification == "non_empty"
    assert res_unreadable_tail_ge_5.known_total_remaining_s == 120.0
    assert res_unreadable_tail_ge_5.has_unknown_slot is True

    res_unreadable_tail_exact_5 = classify_entry_queue_snapshot(
        queue_occupied=3,
        queue_slots=("未知第1槽", "微短品", "微短品"),
        slot1_remaining_s=None,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_unreadable_tail_exact_5.classification == "non_empty"
    assert res_unreadable_tail_exact_5.known_total_remaining_s == 8.0

    # 13. 倒计时可读且恰好为 0.0s（如 00:00）-> 单槽直接判 empty，若后槽 >= 5s 则判 non_empty
    res_zero_cd_single = classify_entry_queue_snapshot(
        queue_occupied=1,
        queue_slots=("短品",),
        slot1_remaining_s=0.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_zero_cd_single.classification == "empty"
    assert res_zero_cd_single.known_total_remaining_s == 0.0
    assert res_zero_cd_single.has_unknown_slot is False

    res_zero_cd_with_long_tail = classify_entry_queue_snapshot(
        queue_occupied=2,
        queue_slots=("短品", "短品"),
        slot1_remaining_s=0.0,
        daily=daily,
        permanent_instant_items=permanent,
    )
    assert res_zero_cd_with_long_tail.classification == "non_empty"
    assert res_zero_cd_with_long_tail.known_total_remaining_s == 120.0


def test_daily_slot1_duration_refresh_once_per_day_and_persistence(tmp_path):
    """空厂第 1 槽非秒产耗时每日仅实测刷新一次，跨日重置但保留 7 天内旧耗时参考，且支持向后兼容持久化。"""
    store = FactoryProgressStore(tmp_path)
    state = AccountFactoryProgressState(
        account_id=21,
        daily=FactoryDailyCalibration(
            day_key="2026-12-01",
            non_instant_calibrated_day_key="2026-12-01",
            observed_effective_durations_s={"长绳": 600.0},
            daily_non_instant_items={"长绳"},
        ),
        dynamic=FactoryDynamicProgress(calibrated=True),
        permanent=FactoryPermanentCalibration({"布匹"}),
    )

    # 1) 永久秒产不走非秒产刷新；已知非秒产当日尚未实测刷新 -> 返回 True
    assert needs_daily_slot1_duration_refresh(state, "布匹") is False
    assert needs_daily_slot1_duration_refresh(state, "长绳") is True
    assert needs_daily_slot1_duration_refresh(state, "粗纸") is True

    # 2) 当日实测刷新「长绳」：仅记录长绳本身，绝不把传播出来的同厂/下游品误标为今日已刷新
    mark_item_daily_non_instant(
        state,
        "长绳",
        observed_duration_s=120.0,
        mark_refreshed_today=True,
    )
    assert state.daily.observed_effective_durations_s["长绳"] == 120.0
    assert state.daily.duration_refreshed_day_by_item == {"长绳": "2026-12-01"}
    assert needs_daily_slot1_duration_refresh(state, "长绳") is False
    assert needs_daily_slot1_duration_refresh(state, "粗纸") is True

    # 3) 持久化落盘与同日重载完整保留刷新记录；人工退让亦保留当日刷新记录
    store.save(state)
    reloaded_same_day = store.load(21, current_day_key="2026-12-01")
    assert reloaded_same_day.daily.duration_refreshed_day_by_item == {"长绳": "2026-12-01"}
    assert needs_daily_slot1_duration_refresh(reloaded_same_day, "长绳") is False
    invalidate_on_human_yield(reloaded_same_day)
    assert needs_daily_slot1_duration_refresh(reloaded_same_day, "长绳") is False

    # 4) 跨自然日（7 天内）：保留 7 天内旧耗时参考，但清空当日刷新标记 -> 次日首次空厂第 1 槽重新刷新一次
    reloaded_next_day = store.load(21, current_day_key="2026-12-02")
    assert reloaded_next_day.daily.observed_effective_durations_s == {"长绳": 120.0}
    assert reloaded_next_day.daily.duration_refreshed_day_by_item == {}
    assert needs_daily_slot1_duration_refresh(reloaded_next_day, "长绳") is True

    # 5) 显式标记今日已刷新后当日不再重复；晋升永久秒产后自动清理刷新记录
    mark_item_slot1_duration_refreshed(reloaded_next_day, "长绳")
    assert needs_daily_slot1_duration_refresh(reloaded_next_day, "长绳") is False
    mark_item_permanent_instant(reloaded_next_day, "长绳")
    assert "长绳" not in reloaded_next_day.daily.duration_refreshed_day_by_item
    assert needs_daily_slot1_duration_refresh(reloaded_next_day, "长绳") is False

    # 6) 手动刷新非秒产校准时清空当日刷新标记
    mark_item_slot1_duration_refreshed(state, "长绳")
    invalidate_non_instant_calibration(state)
    assert state.daily.duration_refreshed_day_by_item == {}
    assert needs_daily_slot1_duration_refresh(state, "长绳") is True

    # 7) 旧 JSON 缺失 duration_refreshed_day_by_item 时安全向后兼容（默认空字典 -> 当日触发一次刷新）
    legacy_path = tmp_path / "factory_progress_account_22.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "account_id": 22,
                "daily": {
                    "day_key": "2026-12-01",
                    "observed_effective_durations_s": {"食盐": 420.0},
                    "daily_non_instant_items": ["食盐"],
                },
                "permanent": {"permanent_instant_items": ["淡水"]},
                "dynamic": {"calibrated": True, "stock": {}, "buildings": {}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded_legacy = store.load(22, current_day_key="2026-12-01")
    assert loaded_legacy.daily.duration_refreshed_day_by_item == {}
    assert needs_daily_slot1_duration_refresh(loaded_legacy, "食盐") is True


def test_is_terminal_factory_building_and_skip_gate_overshoot_with_instant_guard():
    """验证动态无下游厂识别、残余 < 周期续排至跨周期，以及混有秒产缺口时不续杯护栏。"""
    from backend.engine.factory_progress_ledger import is_terminal_factory_building

    unlocked_snapshot = {
        "农作物厨房": ("仰望星空", "爆米花", "酒精", "面包"),
        "切鱼厂": ("生鱼片", "鱼油", "鱼皮", "鱼肠线", "鱼胶", "鱼骨"),
        "家具作坊": ("吊床", "吊灯", "桌子", "橱柜", "躺椅"),
        "建材厂": ("墙纸", "木板", "电线", "防风门窗"),
        "日用品厂": ("卷纸", "日用品", "晾衣架", "煎锅", "马克杯"),
        "服装作坊": ("救生衣", "渔夫帽", "睡袋", "衣服", "鱼皮鞋", "鱼皮风衣"),
        "材料厂": ("布匹", "粗纸", "螺丝", "长绳", "隔热棉", "预制板"),
        "海产厨房": ("刺身拼盘", "海藻汁", "海藻酒", "烤鱼", "香煎鱼排"),
        "海水提取厂": ("海藻泥", "淡水", "珍珠", "食盐", "黏土"),
        "玩具厂": ("冲浪板", "彩陶黏土", "漂流瓶", "鱼皮风筝", "鱼骨象棋"),
        "药品厂": ("急救包", "钙片", "鱼油胶囊"),
        "选种厂": ("小麦种子", "玉米种子", "土豆种子"),
        "金属厂": ("粗铁", "铜锭"),
        "饰品厂": ("珍珠手环",),
    }

    # 1) 当前已解锁快照下：6 座无下游厂返回 True，其余有下游厂返回 False
    for b in ("服装作坊", "家具作坊", "药品厂", "饰品厂", "日用品厂", "玩具厂"):
        assert is_terminal_factory_building(b, unlocked_items_by_building=unlocked_snapshot) is True
    for b in ("海产厨房", "农作物厨房", "选种厂", "海水提取厂", "切鱼厂", "材料厂", "金属厂", "建材厂"):
        assert is_terminal_factory_building(b, unlocked_items_by_building=unlocked_snapshot) is False

    # 2) 一旦解锁对应下游配方（豆浆 / 琉璃瓦），日用品厂与玩具厂自动转为有下游
    with_doujiang = dict(unlocked_snapshot, 农作物厨房=(*unlocked_snapshot["农作物厨房"], "豆浆"))
    assert is_terminal_factory_building("日用品厂", unlocked_items_by_building=with_doujiang) is False
    with_liuliwa = dict(unlocked_snapshot, 建材厂=(*unlocked_snapshot["建材厂"], "琉璃瓦"))
    assert is_terminal_factory_building("玩具厂", unlocked_items_by_building=with_liuliwa) is False

    # 3) 下游建筑未收录或为空集时保守返回 False
    missing_dst = {k: v for k, v in unlocked_snapshot.items() if k != "农作物厨房"}
    assert is_terminal_factory_building("日用品厂", unlocked_items_by_building=missing_dst) is False
    empty_dst = dict(unlocked_snapshot, 建材厂=())
    assert is_terminal_factory_building("玩具厂", unlocked_items_by_building=empty_dst) is False

    # 4) skip_gate：无下游厂剩余 < 900s 且同厂无秒产缺口 -> 即使剩余预算塞不下单件也放行进厂续排
    now_ms = 5_000_000
    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(
            day_key="2026-12-27",
            observed_effective_durations_s={"鱼皮鞋": 3071.0, "渔夫帽": 195.0, "鱼油胶囊": 1740.0},
            daily_non_instant_items={"鱼皮鞋", "渔夫帽", "鱼油胶囊"},
            unlocked_items_by_building=dict(unlocked_snapshot),
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"救生衣": 50, "衣服": 50, "鱼皮鞋": 10, "渔夫帽": 50, "鱼油胶囊": 10},
            buildings={
                "服装作坊": BuildingQueueState(
                    official_name="服装作坊",
                    queue_slots=("鱼皮鞋",),
                    slot1_remaining_s=500.0,
                    recorded_at_ms=now_ms,
                    queue_capacity=6,
                    level=6,
                    next_claim_at_ms=now_ms + 500_000,
                )
            },
        ),
        permanent=FactoryPermanentCalibration({"救生衣", "衣服"}),
    )
    dec_topup = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"服装作坊": ("救生衣", "衣服", "鱼皮鞋")},
        stock_targets={"救生衣": 50, "衣服": 50, "鱼皮鞋": 50},
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
        min_batch_seconds=900.0,
    )
    assert dec_topup.should_skip is False
    assert dec_topup.buildings_needing_visit == ("服装作坊",)

    # 5) 混有秒产的无下游厂若同厂秒产（衣服）有缺口 -> 0 点击跳过不续杯，等跑空原地刷秒产
    state.dynamic.stock["衣服"] = 10
    dec_yield_instant = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"服装作坊": ("救生衣", "衣服", "鱼皮鞋")},
        stock_targets={"救生衣": 50, "衣服": 50, "鱼皮鞋": 50},
        fill_non_empty_instant_slots=False,
        top_up_short_non_empty=True,
        min_batch_seconds=900.0,
    )
    assert dec_yield_instant.should_skip is True










