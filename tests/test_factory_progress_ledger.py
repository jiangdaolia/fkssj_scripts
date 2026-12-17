"""Tests for the persistent factory progress ledger."""


import json

from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingProgressProjection,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
    FactoryProgressStore,
    apply_detail_card_truth_sync,
    apply_external_consumption,
    compute_effective_item_duration_s,
    demote_permanent_instant_item,
    invalidate_on_human_yield,
    is_item_instant_under_daily,
    mark_item_daily_non_instant,
    mark_item_permanent_instant,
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


def test_should_skip_factory_visit_when_slot1_blocked_at_5_of_6_even_with_instant_gap():
    """队首阻塞且已达 5/6 时，即便存在永久秒产缺口也 0 点击跳过；4/6 或空队列则需进厂。"""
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

    # 1) 5/6 且第 1 槽为非秒产（食盐）：即便有永久秒产（淡水 < 50）缺口，仍 0 点击跳过
    state_5_of_6 = _make_state(("食盐", "食盐", "食盐", "食盐", "食盐"))
    dec_5 = should_skip_factory_visit(
        state_5_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
    )
    assert dec_5.should_skip is True
    assert dec_5.reason == "no_work_due"
    assert dec_5.buildings_needing_visit == ()

    # 2) 4/6 且第 1 槽为非秒产（食盐）：仍有 1 个可用非保留槽 -> 需要进厂
    state_4_of_6 = _make_state(("食盐", "食盐", "食盐", "食盐"))
    dec_4 = should_skip_factory_visit(
        state_4_of_6,
        now_ms=now_ms + 60_000,
        target_items_by_building={"海水提取厂": ("淡水", "食盐")},
        stock_targets={"淡水": 50, "食盐": 50},
        recipes=recipes,
    )
    assert dec_4.should_skip is False
    assert "海水提取厂" in dec_4.buildings_needing_visit

    # 3) 空队列且有永久秒产（淡水 < 50）缺口 -> 需要进厂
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



