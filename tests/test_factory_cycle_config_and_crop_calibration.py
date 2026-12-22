"""工厂循环周期可配置项（默认 15 分钟）与空厂未观测农作物原料详情卡校真测试。"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    DEFAULT_FACTORY_CYCLE_MINUTES,
    DEFAULT_MIN_BATCH_DURATION_S,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    MAX_FACTORY_CYCLE_MINUTES,
    MIN_FACTORY_CYCLE_MINUTES,
    clamp_factory_cycle_minutes,
    should_skip_factory_visit,
)
from backend.engine.modules.island.factory import ordered_recipes_for_building
from backend.engine.modules.island.factory_unified.wave1 import (
    calibrate_missing_crop_ingredients_for_empty_building,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle


def test_factory_cycle_minutes_schema_and_projection_defaults_and_clamping() -> None:
    bundle = load_static_asset_bundle()
    defaults = copy.deepcopy(bundle.schema["defaults"])
    assert defaults["island"]["factory"]["cycleMinutes"] == 15
    assert DEFAULT_FACTORY_CYCLE_MINUTES == 15
    assert DEFAULT_MIN_BATCH_DURATION_S == 900.0

    # 字段存在于 schema.json 与 share-schema.json
    all_fields = [
        f
        for tab in bundle.schema["tabs"]
        for group in tab["groups"]
        for f in group["fields"]
    ]
    cycle_fields = [f for f in all_fields if f["path"] == "island.factory.cycleMinutes"]
    assert len(cycle_fields) == 1
    cf = cycle_fields[0]
    assert cf["kind"] == "number"
    assert cf["min"] == MIN_FACTORY_CYCLE_MINUTES == 5
    assert cf["max"] == MAX_FACTORY_CYCLE_MINUTES == 60
    assert cf["default"] == 15

    # clamp 边界与非法值容错
    assert clamp_factory_cycle_minutes(None) == 15
    assert clamp_factory_cycle_minutes(True) == 15
    assert clamp_factory_cycle_minutes("abc") == 15
    assert clamp_factory_cycle_minutes(1) == 5
    assert clamp_factory_cycle_minutes(18) == 18
    assert clamp_factory_cycle_minutes(120) == 60

    # SchedulingProjection 正确投影默认与自定义周期
    defaults["island"]["factory"]["enabled"] = True
    proj_default = project_scheduling_config(defaults)
    assert proj_default.factory.cycle_minutes == 15
    assert proj_default.factory.cycle_seconds == 900.0

    custom_cfg = copy.deepcopy(defaults)
    custom_cfg["island"]["factory"]["cycleMinutes"] = 18
    proj_custom = project_scheduling_config(custom_cfg)
    assert proj_custom.factory.cycle_minutes == 18
    assert proj_custom.factory.cycle_seconds == 1080.0

    legacy_cfg = copy.deepcopy(defaults)
    legacy_cfg["island"]["factory"].pop("cycleMinutes", None)
    proj_legacy = project_scheduling_config(legacy_cfg)
    assert proj_legacy.factory.cycle_minutes == 15
    assert proj_legacy.factory.cycle_seconds == 900.0


def test_should_skip_factory_visit_respects_custom_min_batch_seconds() -> None:
    now_ms = 1_000_000
    state = AccountFactoryProgressState(
        account_id=2,
        daily=FactoryDailyCalibration(day_key="2026-12-22"),
        dynamic=FactoryDynamicProgress(),
    )
    state.dynamic.calibrated = True
    state.daily.observed_effective_durations_s["鱼皮"] = 400.0
    state.dynamic.buildings["切鱼厂"] = BuildingQueueState(
        official_name="切鱼厂",
        queue_slots=("鱼皮",),
        slot1_remaining_s=400.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        next_claim_at_ms=now_ms + 400_000,
    )

    # 5 分钟周期（300s）：400s >= 300s -> 不可续排，0 点击跳过
    dec_5m = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"切鱼厂": ("鱼皮",)},
        stock_targets={"鱼皮": 50},
        available_inventory={"鱼皮": 0, "鱼": 100},
        recipes=DEFAULT_RECIPE_CATALOG,
        top_up_short_non_empty=True,
        respect_min_next_visit=False,
        min_batch_seconds=300.0,
    )
    assert dec_5m.should_skip is True

    # 15 分钟周期（900s）：400s + 400s = 800s <= 900s -> 需要进厂续排
    dec_15m = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"切鱼厂": ("鱼皮",)},
        stock_targets={"鱼皮": 50},
        available_inventory={"鱼皮": 0, "鱼": 100},
        recipes=DEFAULT_RECIPE_CATALOG,
        top_up_short_non_empty=True,
        respect_min_next_visit=False,
        min_batch_seconds=900.0,
    )
    assert dec_15m.should_skip is False
    assert "切鱼厂" in dec_15m.buildings_needing_visit


def _make_crop_kitchen_runtime(
    raw_inventory: dict[str, int],
    *,
    keep_stock: int = 80,
) -> tuple[Any, Any, list[Any]]:
    state = AccountFactoryProgressState(
        account_id=2,
        daily=FactoryDailyCalibration(day_key="2026-12-22"),
        dynamic=FactoryDynamicProgress(),
    )
    ctx = SimpleNamespace(
        ports=SimpleNamespace(),
        recipes=DEFAULT_RECIPE_CATALOG,
        should_preempt=lambda: False,
        is_interrupted=lambda: False,
        safety=None,
        ledger=None,
    )
    fac_proj = SimpleNamespace(
        demand_produce_enabled=False,
        effective_keep_stock=keep_stock,
    )
    proj = SimpleNamespace(native_stock_cap=50, factory=fac_proj)
    bldg_ordered = ordered_recipes_for_building(DEFAULT_RECIPE_CATALOG, "农作物厨房")

    unlocked_4 = frozenset({"酒精", "面包", "爆米花", "仰望星空"})
    runtime = SimpleNamespace(
        ctx=ctx,
        proj=proj,
        fac_proj=fac_proj,
        state=state,
        preempted_now=False,
        no_change_limit_hit=False,
        raw_inventory=raw_inventory,
        in_progress_by_item={},
        demand_rows=(),
        current_regular_targets=lambda: {r.item: keep_stock for r in bldg_ordered},
        current_unlocked_map=lambda: {"农作物厨房": unlocked_4},
        current_order_demands=lambda: {},
        record_building_stock_snapshot=lambda *_args, **_kwargs: None,
    )
    navigator = SimpleNamespace(frame="init_frame")
    return runtime, navigator, list(bldg_ordered)


def test_calibrate_missing_crop_ingredients_syncs_once_per_crop_and_dedups_wheat() -> None:
    # 模拟农田关闭：raw_inventory 缺失小麦/玉米/土豆，但仓库实际都有库存
    raw_inv: dict[str, int] = {"玻璃": 100, "木材": 100, "粗纸": 50, "烤鱼": 50, "鱼油": 50}
    runtime, navigator, bldg_ordered = _make_crop_kitchen_runtime(raw_inv)

    selected_items: list[str] = []

    def fake_select(_ctx: Any, *, node: Any, **_kwargs: Any) -> None:
        selected_items.append(node.item)

    detail_by_item: dict[str, tuple[int, dict[str, int], int]] = {
        "酒精": (10, {"小麦": 180, "玻璃": 100, "木材": 100}, 50),
        "面包": (12, {"小麦": 180}, 50),
        "爆米花": (5, {"玉米": 150, "粗纸": 50}, 50),
        "仰望星空": (3, {"土豆": 120, "烤鱼": 50, "鱼油": 50}, 50),
    }

    def fake_read_detail(_ctx: Any, _frame: Any, node: Any) -> tuple[int, dict[str, int], int]:
        return detail_by_item[node.item]

    with (
        patch(
            "backend.engine.modules.island.factory._select_recipe_slot_fac",
            side_effect=fake_select,
        ),
        patch(
            "backend.engine.modules.island.factory_unified.wave1.capture_frame",
            return_value="detail_frame",
        ),
        patch(
            "backend.engine.modules.island.factory_unified.wave1.read_detail_card_snapshot",
            side_effect=fake_read_detail,
        ),
    ):
        synced = calibrate_missing_crop_ingredients_for_empty_building(
            runtime, "农作物厨房", bldg_ordered, navigator
        )

    assert synced == {"小麦", "玉米", "土豆"}
    assert raw_inv["小麦"] == 180
    assert raw_inv["玉米"] == 150
    assert raw_inv["土豆"] == 120
    # 酒精已同步出小麦，面包同样只依赖小麦 -> 绝不重复点击面包
    assert "酒精" in selected_items
    assert "面包" not in selected_items
    assert len(selected_items) == 3

    # 再次调用时农作物 key 均已存在 -> 0 点击跳过
    selected_items.clear()
    with (
        patch(
            "backend.engine.modules.island.factory._select_recipe_slot_fac",
            side_effect=fake_select,
        ),
        patch(
            "backend.engine.modules.island.factory_unified.wave1.capture_frame",
            return_value="detail_frame",
        ),
        patch(
            "backend.engine.modules.island.factory_unified.wave1.read_detail_card_snapshot",
            side_effect=fake_read_detail,
        ),
    ):
        synced_again = calibrate_missing_crop_ingredients_for_empty_building(
            runtime, "农作物厨房", bldg_ordered, navigator
        )

    assert synced_again == set()
    assert selected_items == []
