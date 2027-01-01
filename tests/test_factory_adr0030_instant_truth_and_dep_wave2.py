"""ADR-0030 TDD 测试：HUD 满仓基础原料解析、空厂秒产详情卡实测校真、第 2 波潜在依赖安全序与波尾空厂补回、未探测新品顺位。"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.demand_table import OrderedDemandRow
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FactStore
from backend.engine.factory_production_planner import (
    list_unfulfilled_building_instant_items,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_wave2_planner import (
    Wave2BuildingSnapshot,
    plan_wave2_buildings,
)
from backend.engine.modules.island import factory as fac
from backend.engine.modules.island.factory import instant_ops as fac_instant_ops
from backend.engine.modules.island.gather import (
    LIVE_BASIC_MATERIAL_ORDER,
    parse_basic_material_bar,
)
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.ports import OcrLine
from tests.test_factory_atomic_loop import (
    _build_atomic_factory_sim,
    _run_produce_unit,
)


def test_adr0030_hud_full_basic_material_bar_and_inventory_merge() -> None:
    """HUD 无名 7 行栏出现「已满仓」（如满仓木材）及命名满仓行均可解析 owned=cap 并合并进工厂工作库存。"""
    caps = {m: 4200 for m in LIVE_BASIC_MATERIAL_ORDER}

    # 1. 实机 7 行无名栏：第 2 行（木材）显示「已满仓」而非纯数字
    lines_with_full_wood = [
        OcrLine("2952", 0.99, bbox=(14, 18, 60, 34)),   # row 0: 鱼
        OcrLine("4108", 0.99, bbox=(14, 58, 60, 74)),   # row 1: 塑料
        OcrLine("已满仓", 0.99, bbox=(14, 98, 68, 114)),  # row 2: 木材
        OcrLine("3812", 0.99, bbox=(14, 138, 60, 154)),  # row 3: 碎布
        OcrLine("3661", 0.99, bbox=(14, 178, 60, 194)),  # row 4: 废金属
        OcrLine("3918", 0.99, bbox=(14, 218, 60, 234)),  # row 5: 玻璃
        OcrLine("4177", 0.99, bbox=(14, 258, 60, 274)),  # row 6: 海藻
    ]
    parsed = parse_basic_material_bar(lines_with_full_wood, cached_caps=caps)
    assert parsed["木材"].is_full is True
    assert parsed["木材"].owned == 4200
    assert parsed["木材"].cap == 4200
    assert parsed["木材"].ratio == 1.0
    assert parsed["塑料"].owned == 4108
    assert parsed["碎布"].owned == 3812
    assert parsed["海藻"].owned == 4177

    # 2. 命名行「木材 已满仓」叠加 cached_caps 时 owned 回填为 cap
    parsed_named = parse_basic_material_bar(
        [OcrLine("木材 已满仓", 0.99, bbox=(14, 98, 88, 114))],
        cached_caps={"木材": 4200},
    )
    assert parsed_named["木材"].is_full is True
    assert parsed_named["木材"].owned == 4200

    # 3. _merge_hud_basic_materials_into_inventory_fac：is_full + cap 兜底写入，不覆写已有值，无 cap 不伪造魔数
    fs = FactStore()
    fs.set_fact(
        FACT_HUD_BASIC_MATERIALS,
        {
            "木材": BasicMaterialStatus(
                material="木材",
                scene="拾荒",
                owned=None,
                cap=4200,
                ratio=1.0,
                is_full=True,
            ),
            "玻璃": BasicMaterialStatus(
                material="玻璃",
                scene="潜水",
                owned=None,
                cap=None,
                ratio=1.0,
                is_full=True,
            ),
            "塑料": BasicMaterialStatus(
                material="塑料",
                scene="拾荒",
                owned=4108,
                cap=4200,
                ratio=4108 / 4200,
                is_full=False,
            ),
        },
        day_key="2026-12-20",
        epoch="test-adr0030",
    )
    fake_ctx = SimpleNamespace(fact_store=fs)
    working_inv: dict[str, int] = {"塑料": 3000}
    fac._merge_hud_basic_materials_into_inventory_fac(fake_ctx, working_inv)  # type: ignore[arg-type]
    assert working_inv["木材"] == 4200
    assert working_inv["塑料"] == 3000  # 不覆盖已有精确账本值
    assert "玻璃" not in working_inv  # 无 cap 时绝不写入魔数


def test_adr0030_empty_building_detail_card_truth_unlocks_suspected_short_instant_before_non_instant() -> None:
    """复现 evt-895：内存缺失木材(当 0)时，排非秒产珍珠前先点淡水读详情卡真值(木材=4200)，补满淡水后再排珍珠。"""
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("海水提取厂", 5)],
        initial_stock={
            "鱼": 3000,
            "碎布": 3000,
            "塑料": 4100,
            "玻璃": 3900,
            "海藻": 4100,
            # 故意不写入「木材」到初始内存，但实机详情卡真实显示木材=4200！
            "淡水": 45,
            "海藻泥": 50,
            "黏土": 50,
            "珍珠": 12,
        },
        item_real_durations_s={"淡水": 0.0, "海藻泥": 0.0, "黏土": 0.0, "珍珠": 2263.0},
        live_detail_overrides={"淡水": {"木材": 4200, "塑料": 4100}},
    )
    # 同步给模拟器真实库存补充木材，模拟「游戏里其实满仓，只是内存账本漏读」
    sim["stock"]["木材"] = 4200

    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "海藻泥", "黏土"})
    fp.daily.unlocked_items_by_building = {"海水提取厂": ("淡水", "海藻泥", "黏土", "珍珠")}
    fp.daily.daily_non_instant_items.add("珍珠")
    fp.daily.observed_effective_durations_s["珍珠"] = 2263.0

    # 刻意注入缺失木材的内存库存，验证详情卡校真把淡水补满 50 后才排珍珠
    injected_without_wood = {k: v for k, v in sim["stock"].items() if k != "木材"}
    rep = _run_produce_unit(harness, unit, inject_stock=injected_without_wood)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED

    events = [it for b, it, _ in sim["produce_events"] if b == "海水提取厂"]
    assert events == ["淡水"] * 5 + ["珍珠"]
    assert sim["stock"]["淡水"] == 50
    assert [it for it, _ in sim["queues"]["海水提取厂"]] == ["珍珠"]


def test_adr0030_confirmed_true_shortage_instant_dedups_and_still_queues_highest_priority_non_instant() -> None:
    """详情卡实测确认秒产真实缺料时：同轮去重不再反复盲点，且本厂仍按统一优先级排入可造非秒产。"""
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("海水提取厂", 5)],
        initial_stock={
            "木材": 0,
            "塑料": 4100,
            "鱼": 3000,
            "碎布": 3000,
            "玻璃": 3900,
            "海藻": 4100,
            "淡水": 10,
            "海藻泥": 50,
            "黏土": 50,
            "珍珠": 12,
        },
        item_real_durations_s={"淡水": 0.0, "海藻泥": 0.0, "黏土": 0.0, "珍珠": 2263.0},
        live_detail_overrides={"淡水": {"木材": 0, "塑料": 4100}},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "海藻泥", "黏土"})
    fp.daily.unlocked_items_by_building = {"海水提取厂": ("淡水", "海藻泥", "黏土", "珍珠")}
    fp.daily.daily_non_instant_items.add("珍珠")
    fp.daily.observed_effective_durations_s["珍珠"] = 2263.0

    rep = _run_produce_unit(harness, unit, inject_stock=dict(sim["stock"]))
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED

    # 淡水仅在 Wave 1 点选过 1 次读详情卡确认真实缺料，Wave 2 不重复盲点；
    # 本厂照常按统一优先级排入珍珠（保留「非满库存必在产」）
    water_selects = [
        c for c in harness.bundle.raw_input.clicks if c.label == "stage4:select_recipe:海水提取厂:淡水"
    ]
    assert len(water_selects) == 1
    assert [it for it, _ in sim["queues"]["海水提取厂"]] == ["珍珠"]


def test_adr0030_wave2_dependency_safe_order_puts_consumers_before_upstream_instant_producers() -> None:
    """第 2 波外层按潜在依赖安全序：下游消费厂先于上游秒产母厂，同无依赖层内按预计时长从短到长破平。"""
    unlocked = {
        "材料厂": ("布匹", "粗纸", "长绳", "螺丝"),
        "玩具厂": ("漂流瓶",),
        "药品厂": ("急救包",),
        "海水提取厂": ("淡水", "黏土", "海藻泥", "珍珠"),
        "日用品厂": ("马克杯",),
        "金属厂": ("粗铁", "铜锭"),
    }
    instants = {"布匹", "粗纸", "长绳", "淡水", "黏土", "海藻泥", "粗铁"}
    durations = {
        "螺丝": 301.0,    # 材料厂：最短，但被玩具厂/药品厂消费布匹与粗纸！
        "铜锭": 686.0,    # 金属厂：被材料厂螺丝消费粗铁！
        "漂流瓶": 700.0,  # 玩具厂：叶消费厂，耗粗纸
        "急救包": 1510.0,  # 药品厂：叶消费厂，耗布匹+粗纸
        "珍珠": 2263.0,   # 海水提取厂：比日用品厂马克杯短，但被日用品厂(黏土)和金属厂(淡水)消费！
        "马克杯": 3009.0,  # 日用品厂：叶消费厂，耗黏土
    }
    raw_inv = {
        "鱼": 3000,
        "塑料": 4000,
        "木材": 4000,
        "碎布": 4000,
        "废金属": 4000,
        "玻璃": 4000,
        "海藻": 4000,
        "酒精": 20,
        "布匹": 50,
        "粗纸": 50,
        "长绳": 50,
        "淡水": 50,
        "黏土": 50,
        "海藻泥": 50,
        "粗铁": 50,
        "螺丝": 10,
        "铜锭": 10,
        "漂流瓶": 10,
        "急救包": 10,
        "珍珠": 10,
        "马克杯": 10,
    }
    plans = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("金属厂", is_empty=True),
            Wave2BuildingSnapshot("海水提取厂", is_empty=True),
            Wave2BuildingSnapshot("日用品厂", is_empty=True),
            Wave2BuildingSnapshot("药品厂", is_empty=True),
            Wave2BuildingSnapshot("玩具厂", is_empty=True),
        ],
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=raw_inv,
        permanent_instant_items=instants,
        daily_known_durations_s=durations,
        daily_non_instant_items=set(durations.keys()),
    )
    order = [p.building for p in plans]
    by_bldg = {p.building: p for p in plans}

    # 动态无约束贪心序：
    # 1) 玩具厂(700s) -> 药品厂(1510s) 排完后，材料厂(301s)的下游已全部清零，立刻解锁先于无关长厂日用品厂(3009s)开工；
    # 2) 材料厂排完后金属厂(686s)立刻解锁开工；
    # 3) 日用品厂(3009s)排完后，终极上游海水提取厂(2263s)最后开工。
    assert order == ["玩具厂", "药品厂", "材料厂", "金属厂", "日用品厂", "海水提取厂"]
    assert order.index("玩具厂") < order.index("材料厂")
    assert order.index("药品厂") < order.index("材料厂")
    assert order.index("材料厂") < order.index("金属厂")
    assert order.index("金属厂") < order.index("海水提取厂")
    assert order.index("日用品厂") < order.index("海水提取厂")
    assert by_bldg["玩具厂"].dependency_rank < by_bldg["材料厂"].dependency_rank
    assert by_bldg["材料厂"].dependency_rank < by_bldg["金属厂"].dependency_rank
    assert by_bldg["金属厂"].dependency_rank < by_bldg["海水提取厂"].dependency_rank


def test_adr0030_wave2_end_to_end_keeps_all_upstream_instants_full_and_queues_non_instants() -> None:
    """端到端复现 evt-895 跨厂顺序：药品厂/日用品厂先排消费，随后材料厂/海水提取厂补满秒产再排非秒产。"""
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("材料厂", 5), ("药品厂", 2), ("海水提取厂", 5), ("日用品厂", 5)],
        initial_stock={
            "鱼": 3000,
            "塑料": 4000,
            "木材": 4000,
            "碎布": 4000,
            "废金属": 4000,
            "玻璃": 4000,
            "海藻": 4000,
            "酒精": 20,
            "粗铁": 50,
            "布匹": 50,
            "粗纸": 50,
            "长绳": 50,
            "螺丝": 10,
            "急救包": 10,
            "淡水": 50,
            "海藻泥": 50,
            "黏土": 50,
            "珍珠": 10,
            "马克杯": 10,
        },
        item_real_durations_s={
            "布匹": 0.0,
            "粗纸": 0.0,
            "长绳": 0.0,
            "淡水": 0.0,
            "海藻泥": 0.0,
            "黏土": 0.0,
            "螺丝": 301.0,
            "急救包": 1510.0,
            "珍珠": 2263.0,
            "马克杯": 3009.0,
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"布匹", "粗纸", "长绳", "淡水", "海藻泥", "黏土"})
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "粗纸", "长绳", "螺丝"),
        "药品厂": ("急救包",),
        "海水提取厂": ("淡水", "海藻泥", "黏土", "珍珠"),
        "日用品厂": ("马克杯",),
    }
    fp.daily.daily_non_instant_items.update({"螺丝", "急救包", "珍珠", "马克杯"})
    fp.daily.observed_effective_durations_s.update(
        {"螺丝": 301.0, "急救包": 1510.0, "珍珠": 2263.0, "马克杯": 3009.0}
    )

    rep = _run_produce_unit(harness, unit, inject_stock=dict(sim["stock"]))
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED

    # 所有上游秒产最终均保持满目标水位 50，同时四座厂全部有非秒产在产！
    assert sim["stock"]["布匹"] == 50
    assert sim["stock"]["粗纸"] == 50
    assert sim["stock"]["黏土"] == 50
    assert sim["stock"]["淡水"] == 50
    assert [it for it, _ in sim["queues"]["药品厂"]] == ["急救包"]
    assert [it for it, _ in sim["queues"]["材料厂"]] == ["螺丝"]
    assert [it for it, _ in sim["queues"]["日用品厂"]] == ["马克杯"]
    assert [it for it, _ in sim["queues"]["海水提取厂"]] == ["珍珠"]


def test_adr0030_unprobed_item_prioritized_over_restock_only_never_over_order_or_fresh_water() -> None:
    """空厂未探测新品仅优先于第 3 档闲时补库，绝不插队第 1 档订单刚性需求与第 2 档淡水优先水位。"""
    raw_inv = {
        "木材": 5000,
        "塑料": 5000,
        "碎布": 5000,
        "海藻": 5000,
        "玻璃": 5000,
        "鱼": 5000,
        "淡水": 2,
        "海藻泥": 40,  # 未探测新品（库存较高，按相对水位原本排在食盐后面）
        "食盐": 1,     # 已知非秒产（相对水位极低）
    }
    unlocked = {"海水提取厂": ("淡水", "海藻泥", "食盐")}

    # 1. 第 3 档闲时补库：未探测新品「海藻泥」优先于相对水位更低的已知非秒产「食盐」
    dec_restock = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=0,
        raw_inventory=raw_inv,
        permanent_instant_items={"淡水"},
        daily_known_durations_s={"食盐": 1042.0},
        daily_non_instant_items={"食盐"},
    )
    assert dec_restock is not None
    assert dec_restock.item == "海藻泥"

    # 2. 第 1 档订单刚性需求：已知非秒产「食盐」有订单需求时，未探测新品绝不插队
    dec_order = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=0,
        raw_inventory=raw_inv,
        demand_rows=(
            OrderedDemandRow(
                source_id="trade",
                demand_source="trade",
                module_id="island.cargo",
                priority_rank=0,
                demands={"食盐": 4},
            ),
        ),
        permanent_instant_items={"淡水"},
        daily_known_durations_s={"食盐": 1042.0},
        daily_non_instant_items={"食盐"},
    )
    assert dec_order is not None
    assert dec_order.item == "食盐"
    assert dec_order.priority_tier == "order"

    # 3. 第 2 档淡水优先水位：已知非秒产「淡水」低于淡水优先水位时，未探测新品绝不插队
    dec_fw = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=20,
        raw_inventory=raw_inv,
        permanent_instant_items=(),
        daily_known_durations_s={"淡水": 60.0, "食盐": 1042.0},
        daily_non_instant_items={"淡水", "食盐"},
    )
    assert dec_fw is not None
    assert dec_fw.item == "淡水"
    assert dec_fw.priority_tier == "fresh_water"

    # 4. 已列入 daily_non_instant_items 但未测精确耗时的项不算未探测新品，不抢占闲时补库
    dec_known_non_instant = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=0,
        raw_inventory=raw_inv,
        permanent_instant_items={"淡水"},
        daily_known_durations_s={"食盐": 1042.0},
        daily_non_instant_items={"食盐", "海藻泥"},
    )
    assert dec_known_non_instant is not None
    assert dec_known_non_instant.item == "食盐"


def test_adr0030_list_unfulfilled_instant_items_ignores_memory_ingredient_shortage() -> None:
    """list_unfulfilled_building_instant_items 仅按目标水位筛选未满已知秒产，不因内存缺料预过滤。"""
    unfulfilled = list_unfulfilled_building_instant_items(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"淡水": 50, "海藻泥": 50, "黏土": 50},
        raw_inventory={"淡水": 1, "海藻泥": 50, "黏土": 48},  # 刻意缺木材/海藻/玻璃
        permanent_instant_items={"淡水", "海藻泥", "黏土"},
        unlocked_items_by_building={"海水提取厂": ("淡水", "海藻泥", "黏土", "珍珠")},
    )
    assert unfulfilled == ("淡水", "黏土")


def test_adr0030_verify_bound_logs_warning_and_proceeds_to_non_instant_without_deadlock(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR 复核 0 增长触发防呆上限时记录告警并继续排本厂非秒产，防止 OCR 误读导致整厂死锁。"""
    unit, _reg, harness, sim = _build_atomic_factory_sim(
        ring=[("海水提取厂", 5)],
        initial_stock={
            "木材": 4200,
            "塑料": 4100,
            "鱼": 3000,
            "碎布": 3000,
            "淡水": 48,
            "珍珠": 10,
        },
        item_real_durations_s={"淡水": 0.0, "珍珠": 2263.0},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.daily.unlocked_items_by_building = {"海水提取厂": ("淡水", "珍珠")}
    fp.daily.daily_non_instant_items.add("珍珠")
    fp.daily.observed_effective_durations_s["珍珠"] = 2263.0

    # 模拟连点返回 0 增长且 OCR 仍读为 48（复核熔断）
    monkeypatch.setattr(
        fac_instant_ops,
        "_batch_instant_craft_in_place_fac",
        lambda *args, **kwargs: (0, "ok", None, False),
    )

    with caplog.at_level(logging.WARNING):
        rep = _run_produce_unit(harness, unit, inject_stock=dict(sim["stock"]))
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert [it for it, _ in sim["queues"]["海水提取厂"]] == ["珍珠"]
    assert any(
        "factory.instant_topup_verify_bound_reached" in rec.message
        for rec in caplog.records
    )
