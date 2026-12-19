"""子工单 #157 公开接缝测试：纯领域统一工厂生产规划器（ADR-0020 / Issue #155）。"""

from __future__ import annotations

import ast
from pathlib import Path

from backend.engine.factory_production_planner import (
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    FRESH_WATER_ITEM,
    collect_consumed_instant_refills,
    compute_crafted_depths,
    order_empty_buildings_for_production,
    plan_empty_building_cycle,
    plan_empty_building_instant_topups,
    plan_non_empty_building_instant_slot_fill,
    resolve_regular_factory_targets,
    select_next_item_for_empty_building,
)
from backend.engine.recipe_dag import (
    CANONICAL_ARSENAL_ITEMS,
    CANONICAL_CROP_ORDER,
    CANONICAL_SEED_ITEMS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RecipeNode,
)


def _abundant_external_inventory(amount: int = 100_000) -> dict[str, int]:
    inv: dict[str, int] = {raw: amount for raw in GATHERABLE_RAW_MATERIALS}
    for crop in CANONICAL_CROP_ORDER:
        inv[crop] = amount
    inv["绿洲原种"] = amount
    return inv


# ==================== 1. 常量与纯领域模块边界 ====================


def test_constants_and_pure_domain_import_boundaries() -> None:
    assert EXCLUDED_REGULAR_FACTORY_BUILDINGS == frozenset({"选种厂", "兵工厂"})
    assert DEFAULT_QUEUE_CAPACITY == 6
    assert DEFAULT_MIN_BATCH_DURATION_S == 300.0
    assert FRESH_WATER_ITEM == "淡水"

    planner_path = (
        Path(__file__).resolve().parents[1]
        / "backend"
        / "engine"
        / "factory_production_planner.py"
    )
    tree = ast.parse(planner_path.read_text(encoding="utf-8"))
    forbidden_prefixes = (
        "asyncio",
        "cv2",
        "numpy",
        "PIL",
        "pyautogui",
        "backend.engine.scheduler",
        "backend.engine.modules",
        "backend.engine.idle_restock_planner",
        "backend.vision",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), node.module


# ==================== 2. resolve_regular_factory_targets ====================


def test_resolve_targets_excludes_seed_and_arsenal_and_disabled_buildings() -> None:
    unlocked = {
        "选种厂": list(CANONICAL_SEED_ITEMS[:3]),
        "兵工厂": list(CANONICAL_ARSENAL_ITEMS[:3]),
        "海水厂": ["淡水", "海藻泥"],
        "材料厂": ["布匹", "长绳"],
        "建材厂": ["木板"],
    }
    targets = resolve_regular_factory_targets(
        DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        disabled_factories=["材料厂"],
        keep_stock=30,
        fresh_water_stock=45,
        stock_cap=50,
    )

    for seed in CANONICAL_SEED_ITEMS:
        assert seed not in targets
    for arsenal in CANONICAL_ARSENAL_ITEMS:
        assert arsenal not in targets
    assert "布匹" not in targets
    assert "长绳" not in targets
    assert targets == {
        "淡水": 45,
        "海藻泥": 30,
        "木板": 30,
    }


def test_resolve_targets_caps_at_stock_cap_and_handles_zero_keep_stock() -> None:
    unlocked = {
        "海水提取厂": ["淡水", "海藻泥"],
        "建材厂": ["木板"],
    }
    # keep_stock=0 且 fresh_water_stock=0 -> 无备货水位目标
    assert (
        resolve_regular_factory_targets(
            DEFAULT_RECIPE_CATALOG,
            unlocked_items_by_building=unlocked,
            keep_stock=0,
            fresh_water_stock=0,
            stock_cap=50,
        )
        == {}
    )
    # keep_stock=0 且 fresh_water_stock=60 -> 仅淡水，受 stock_cap=40 封顶
    assert resolve_regular_factory_targets(
        DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=0,
        fresh_water_stock=60,
        stock_cap=40,
    ) == {"淡水": 40}


# ==================== 3. plan_empty_building_instant_topups ====================


def test_plan_empty_building_instant_topups_no_slot_limit_and_uses_raw_inventory() -> None:
    inv = _abundant_external_inventory()
    # 淡水每次耗 木材 5 + 塑料 5，补满 50 件仅需 250；无 6 槽限制，一次产出 50 件
    inv["阻燃剂"] = 10
    inv["淡水"] = 0
    inv["溴素"] = 0
    unlocked = {"海水提取厂": ["淡水", "溴素"]}
    targets = {"淡水": 50, "溴素": 3}

    # 非空厂直接返回空
    assert (
        plan_empty_building_instant_topups(
            "海水提取厂",
            recipes=DEFAULT_RECIPE_CATALOG,
            targets=targets,
            raw_inventory=inv,
            permanent_instant_items={"淡水", "溴素"},
            unlocked_items_by_building=unlocked,
            is_building_empty=False,
        )
        == ()
    )

    # 空厂：按拓扑升序先补 50 件淡水，再立即可供同厂溴素（需淡水 15/件，3 件需 45）使用
    actions = plan_empty_building_instant_topups(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        targets=targets,
        raw_inventory=inv,
        permanent_instant_items={"淡水", "溴素"},
        unlocked_items_by_building=unlocked,
        is_building_empty=True,
    )
    assert [a.item for a in actions] == ["淡水", "溴素"]
    assert actions[0].quantity == 50
    assert actions[1].quantity == 3
    assert dict(actions[1].consumed_ingredients)["淡水"] == 45

    # 原料有限时按 raw_inventory 计算最大件数（木材 17 -> 最多造 3 件淡水）
    tight_inv = {"木材": 17, "塑料": 100}
    tight_actions = plan_empty_building_instant_topups(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"淡水": 50},
        raw_inventory=tight_inv,
        permanent_instant_items={"淡水"},
        unlocked_items_by_building={"海水提取厂": ["淡水"]},
    )
    assert len(tight_actions) == 1
    assert tight_actions[0].quantity == 3

    # 选种厂/兵工厂即使为空也不纳入常规秒产补满
    assert (
        plan_empty_building_instant_topups(
            "选种厂",
            recipes=DEFAULT_RECIPE_CATALOG,
            targets={"小麦种子": 20},
            raw_inventory=inv,
            permanent_instant_items={"小麦种子"},
        )
        == ()
    )


# ==================== 4. collect_consumed_instant_refills ====================


def test_collect_consumed_instant_refills_is_strictly_consumption_driven() -> None:
    targets = {
        "淡水": 50,
        "木板": 50,
        "防水漆": 50,
        "鱼油": 50,
        "粗纸": 50,
    }
    permanent_instants = {"淡水", "木板", "防水漆", "鱼油"}

    # 1. 只消耗基础原料、农作物或非秒产（粗纸） -> 两者皆空
    only_non_instant = collect_consumed_instant_refills(
        {"木材": 100, "小麦": 6, "粗纸": 4},
        current_building="建材厂",
        current_inventory={"淡水": 10, "木板": 10, "防水漆": 10, "鱼油": 10, "粗纸": 0},
        in_progress_by_item={},
        targets=targets,
        permanent_instant_items=permanent_instants,
        empty_buildings=["海水提取厂", "材料厂", "切鱼厂"],
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    assert only_non_instant.same_building_items == ()
    assert only_non_instant.other_empty_buildings_to_refill == {}
    assert not only_non_instant.has_refills

    # 2. 消耗本厂秒产(木板) + 其他空厂秒产(防水漆) + 其他非空厂秒产(鱼油) + 未低于水位的其他空厂秒产(淡水)
    # 绝不额外扫描无关空厂，也不把非空厂或未低于水位的厂加入回补
    mixed = collect_consumed_instant_refills(
        {"木板": 20, "防水漆": 3, "鱼油": 4, "淡水": 5, "橡胶": 3},
        current_building="建材厂",
        current_inventory={"木板": 30, "防水漆": 47, "鱼油": 10, "淡水": 48},
        in_progress_by_item={"淡水": 2},  # 48 + 2 == 50，不低于水位
        targets=targets,
        permanent_instant_items=permanent_instants,
        empty_buildings=["材料厂", "海水提取厂"],  # 切鱼厂非空，不在 empty_buildings 中
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    assert mixed.same_building_items == ("木板",)
    assert mixed.other_empty_buildings_to_refill == {"材料厂": ("防水漆",)}
    assert mixed.other_building_item_pairs == (("材料厂", "防水漆"),)
    assert mixed.has_refills


# ==================== 5. plan_non_empty_building_instant_slot_fill ====================


def test_non_empty_building_instant_slot_fill_respects_player_queue_and_free_slots() -> None:
    inv = _abundant_external_inventory()
    unlocked = {
        "切鱼厂": ["生鱼片", "鱼肠线", "鱼油"],
        "材料厂": ["防水漆"],
    }
    targets = {"生鱼片": 50, "鱼肠线": 50, "鱼油": 50, "防水漆": 10}
    inv["生鱼片"] = 45  # 缺口 5，无下游需求
    inv["鱼肠线"] = 48  # 缺口 2，无下游需求
    inv["鱼油"] = 48  # 缺口 2，但防水漆需要 10 * 4 = 40 个鱼油 -> 级联下游需求最高！
    inv["防水漆"] = 0

    # 玩家手排已占 6/6 槽 -> 直接跳过，绝不取消既有队列
    assert (
        plan_non_empty_building_instant_slot_fill(
            "切鱼厂",
            occupied_slots=6,
            recipes=DEFAULT_RECIPE_CATALOG,
            targets=targets,
            raw_inventory=inv,
            permanent_instant_items={"生鱼片", "鱼肠线", "鱼油"},
            unlocked_items_by_building=unlocked,
        )
        == ()
    )

    # 玩家手排占了 3 槽 -> 剩余 3 个空位补至 6/6：先补下游需求最高的鱼油(2槽)，再补缺口最大的生鱼片(1槽)
    fills = plan_non_empty_building_instant_slot_fill(
        "切鱼厂",
        occupied_slots=3,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets=targets,
        raw_inventory=inv,
        permanent_instant_items={"生鱼片", "鱼肠线", "鱼油"},
        unlocked_items_by_building=unlocked,
    )
    assert sum(a.quantity for a in fills) == 3
    assert [(a.item, a.quantity) for a in fills] == [("鱼油", 2), ("生鱼片", 1)]
    assert fills[0].downstream_need > 0

    # 玩家手排占了 1 槽且计入 in_progress -> 仅补未达水位的数量，不超 6/6
    fills_with_in_prog = plan_non_empty_building_instant_slot_fill(
        "切鱼厂",
        occupied_slots=1,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"生鱼片": 50},
        raw_inventory=inv,
        in_progress_by_item={"生鱼片": 3},  # 45 + 3 = 48，缺口仅 2
        permanent_instant_items={"生鱼片"},
        unlocked_items_by_building={"切鱼厂": ["生鱼片"]},
    )
    assert [(a.item, a.quantity) for a in fills_with_in_prog] == [("生鱼片", 2)]


def test_non_empty_building_instant_slot_fill_respects_reserved_inventory() -> None:
    # 生鱼片消耗 6 鱼；原始库存 20 鱼，高优预留 10 鱼 -> 自由库存仅 10 鱼 -> 仅够排 1 槽（而非 3 槽）
    fills = plan_non_empty_building_instant_slot_fill(
        "切鱼厂",
        occupied_slots=2,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"生鱼片": 50},
        raw_inventory={"鱼": 20, "生鱼片": 40},
        reserved_inventory={"鱼": 10},
        permanent_instant_items={"生鱼片"},
        unlocked_items_by_building={"切鱼厂": ["生鱼片"]},
    )
    assert [(a.item, a.quantity) for a in fills] == [("生鱼片", 1)]


# ==================== 6. order_empty_buildings_for_production ====================


def test_order_empty_buildings_places_non_instant_consumers_before_upstream_instant_providers() -> None:
    # 链路：海水提取厂(淡水秒产) <- 金属厂(铜锭秒产，消费淡水) <- 建材厂(电线非秒产，消费铜锭)
    # 加上一个独立无秒产的厂（家具作坊）
    unlocked = {
        "海水提取厂": ["淡水", "海藻泥"],
        "金属厂": ["铜锭", "银锭"],
        "建材厂": ["电线"],
        "家具作坊": ["木凳"],
    }
    ordered = order_empty_buildings_for_production(
        ["海水厂", "金属厂", "建材厂", "家具厂", "选种厂", "兵工厂"],
        recipes=DEFAULT_RECIPE_CATALOG,
        permanent_instant_items={"淡水", "铜锭"},
        unlocked_items_by_building=unlocked,
        building_visit_order=["海水提取厂", "金属厂", "建材厂", "家具作坊"],
    )

    assert "选种厂" not in ordered
    assert "兵工厂" not in ordered
    # 建材厂和家具作坊不产秒产且无被消费约束，必须排在金属厂与海水提取厂之前；
    # 金属厂（被建材厂消费）必须排在海水提取厂（被金属厂消费且经铜锭被建材厂消费）之前
    assert ordered.index("建材厂") < ordered.index("金属厂") < ordered.index("海水提取厂")
    assert ordered.index("家具作坊") < ordered.index("金属厂")


def test_order_empty_buildings_handles_unused_instant_provider_and_mutual_cycle() -> None:
    # 自定义互依赖环：A 产秒产 a_inst 被 B 非秒产消费；B 产秒产 b_inst 被 A 非秒产消费；C 无秒产
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        "a_inst": RecipeNode(
            item="a_inst",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
        ),
        "a_slow": RecipeNode(
            item="a_slow",
            category="crafted",
            building_official="材料厂",
            ingredients=(("b_inst", 1),),
        ),
        "b_inst": RecipeNode(
            item="b_inst",
            category="crafted",
            building_official="建材厂",
            ingredients=(("木材", 1),),
        ),
        "b_slow": RecipeNode(
            item="b_slow",
            category="crafted",
            building_official="建材厂",
            ingredients=(("a_inst", 1),),
        ),
        "c_slow": RecipeNode(
            item="c_slow",
            category="crafted",
            building_official="金属厂",
            ingredients=(("木材", 1),),
        ),
    }
    ordered = order_empty_buildings_for_production(
        ["材料厂", "建材厂", "金属厂"],
        recipes=custom_recipes,
        permanent_instant_items={"a_inst", "b_inst"},
    )
    assert ordered[0] == "金属厂"
    assert set(ordered) == {"金属厂", "材料厂", "建材厂"}


# ==================== 7. select_next_item_for_empty_building ====================


def test_select_next_item_priority_order_fresh_water_and_restock() -> None:
    inv = _abundant_external_inventory()
    unlocked = {
        "海水提取厂": ["淡水", "海藻泥", "黏土"],
        "材料厂": ["预制板"],  # 预制板依赖 黏土 -> 黏土有级联下游需求
    }
    inv["淡水"] = 10
    inv["海藻泥"] = 0
    inv["黏土"] = 5
    inv["预制板"] = 0

    # 1. 订单刚性（海藻泥）优先于淡水优先水位与备货水位
    dec_order = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        demand_produce_enabled=True,
        raw_inventory=inv,
        order_demands={"海藻泥": 2},
        order_item_priority={"海藻泥": 0},
        daily_known_durations_s={"淡水": 60.0, "海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_order is not None
    assert dec_order.item == "海藻泥"
    assert dec_order.priority_tier == "order"
    assert dec_order.is_order_demand is True
    assert dec_order.is_known_duration is True
    assert dec_order.known_duration_s == 400.0

    # 2. 关闭 demand_produce_enabled -> 忽略订单，命中优先级 2（淡水优先补仓水位）
    dec_fw = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        demand_produce_enabled=False,
        raw_inventory=inv,
        order_demands={"海藻泥": 2},
        daily_known_durations_s={"淡水": 60.0, "海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_fw is not None
    assert dec_fw.item == "淡水"
    assert dec_fw.priority_tier == "fresh_water"
    assert dec_fw.is_order_demand is False

    # 3. 淡水达标后命中优先级 3：黏土有下游预制板级联需求 (downstream_need > 0)，优先于库存更低的海藻泥
    inv_fw_ok = dict(inv, 淡水=40)
    dec_restock = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        raw_inventory=inv_fw_ok,
        daily_known_durations_s={"海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_restock is not None
    assert dec_restock.item == "黏土"
    assert dec_restock.priority_tier == "restock"
    assert dec_restock.downstream_need > 0

    # 4. keep_stock == 0 且淡水达标、无订单 -> 不做普通备货补库
    assert (
        select_next_item_for_empty_building(
            "海水提取厂",
            recipes=DEFAULT_RECIPE_CATALOG,
            unlocked_items_by_building=unlocked,
            keep_stock=0,
            fresh_water_stock=40,
            raw_inventory=inv_fw_ok,
        )
        is None
    )


def test_select_next_item_order_priority_rank_and_same_building_order_cascade() -> None:
    inv = _abundant_external_inventory()
    inv["木板"] = 0
    inv["防水漆"] = 10
    inv["防水地板"] = 0
    inv["墙纸"] = 0
    inv["粗纸"] = 10

    unlocked = {"建材厂": ["木板", "墙纸", "防水地板"]}

    # 1. 两个直接订单：按 order_item_priority 升序选（墙纸 rank=0 优先于 木板 rank=1）
    dec = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=0,
        raw_inventory=inv,
        order_demands={"木板": 5, "墙纸": 1},
        order_item_priority={"墙纸": 0, "木板": 1},
    )
    assert dec is not None
    assert dec.item == "墙纸"
    assert dec.order_priority_rank == 0

    # 2. 同厂订单级联：订单要 防水地板(rank=0)，但缺本厂上游 木板 -> 自动以 rank=0 选中 木板
    dec_cascade = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=0,
        raw_inventory=inv,
        order_demands={"防水地板": 1, "墙纸": 1},
        order_item_priority={"防水地板": 0, "墙纸": 1},
    )
    assert dec_cascade is not None
    assert dec_cascade.item == "木板"
    assert dec_cascade.is_order_demand is True
    assert dec_cascade.order_priority_rank == 0


# ==================== 8. plan_empty_building_cycle 核心场景 ====================


def test_cycle_order_single_item_over_5min_stops_after_one_item() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳"]}

    # 订单缺口 3 件长绳，单件已知耗时 420s (>300s) -> 仅排 1 个即停手，订单优先于水位(布匹)
    plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        raw_inventory=inv,
        order_demands={"长绳": 3},
        daily_known_durations_s={"布匹": 120.0, "长绳": 420.0},
    )
    assert [s.item for s in plan.steps] == ["长绳"]
    assert plan.steps[0].is_order_demand is True
    assert plan.estimated_claim_duration_s == 420.0
    assert plan.stop_reason == "duration_threshold_reached"
    assert plan.probe_slot1_item is None
    assert plan.stopped_on_unknown_slot is False


def test_cycle_short_durations_recompute_each_step_mixed_and_same_item() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳"]}

    # 场景 A：不同品混排（2min + 3min + 2min = 7min > 5min）
    # 初始 布匹=0, 长绳=0：
    # - 第 1 步选布匹 (120s, acc=120s)，布匹 in_prog=1
    # - 第 2 步重算：长绳持有 0 < 布匹持有 1 -> 切去排长绳 (180s, acc=300s 恰好不超 300s)
    # - 第 3 步重算：两者持有均 1，slot 更小的布匹胜出 (120s, acc=420s > 300s -> 停手)
    mixed_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        daily_known_durations_s={"布匹": 120.0, "长绳": 180.0},
    )
    assert [s.item for s in mixed_plan.steps] == ["布匹", "长绳", "布匹"]
    assert [s.slot_index for s in mixed_plan.steps] == [1, 2, 3]
    assert mixed_plan.estimated_claim_duration_s == 420.0
    assert mixed_plan.stop_reason == "duration_threshold_reached"
    assert mixed_plan.projected_in_progress["布匹"] == 2
    assert mixed_plan.projected_in_progress["长绳"] == 1

    # 场景 B：同品连排（订单缺口 5 件布匹，单件 120s -> 连排 3 件 = 360s > 300s 停手）
    same_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        order_demands={"布匹": 5},
        daily_known_durations_s={"布匹": 120.0, "长绳": 180.0},
    )
    assert [s.item for s in same_plan.steps] == ["布匹", "布匹", "布匹"]
    assert all(s.is_order_demand for s in same_plan.steps)
    assert same_plan.estimated_claim_duration_s == 360.0
    assert same_plan.stop_reason == "duration_threshold_reached"


def test_cycle_caps_at_6_of_6_slots_for_ultra_short_non_instants() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳"]}

    # 每件 30s，6 件共 180s <= 300s -> 填满 6/6 后因队满停手，且无多余空位补秒产
    plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        permanent_instant_items={"长绳"},
        daily_known_durations_s={"布匹": 30.0},
    )
    assert len(plan.steps) == 6
    assert plan.stop_reason == "queue_full"
    assert plan.estimated_claim_duration_s == 180.0
    assert plan.occupied_slots_before_instant_fill == 6
    assert plan.same_building_instant_fills == ()
    assert plan.total_occupied_slots == 6


def test_cycle_unknown_duration_at_slot1_returns_probe_and_at_slot2_stops_immediately() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳", "粗纸"]}

    # 1. 第 1 槽遇未知（布匹不在 permanent_instant_items 且不在 daily_known_durations_s）
    #    -> 返回 probe_slot1，不排入也不扣库存
    probe_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        daily_known_durations_s={"长绳": 120.0},
    )
    assert probe_plan.probe_slot1_item == "布匹"
    assert probe_plan.probe_slot1_decision is not None
    assert probe_plan.probe_slot1_decision.item == "布匹"
    assert probe_plan.steps == ()
    assert probe_plan.estimated_claim_duration_s == 0.0
    assert probe_plan.consumed_ingredients == {}
    assert probe_plan.stop_reason == "probe_slot1"
    assert probe_plan.stopped_on_unknown_slot is False

    # 2. 第 1 槽已知(布匹 120s)，第 2 槽遇未知(长绳无耗时) -> 排入 1 个长绳后立即停手，
    #    且 estimated_claim_duration_s 停在前面已知部分 120.0s（不等待长绳）
    slot2_unknown_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        daily_known_durations_s={"布匹": 120.0, "粗纸": 120.0},
    )
    assert [s.item for s in slot2_unknown_plan.steps] == ["布匹", "长绳"]
    assert slot2_unknown_plan.steps[0].is_known_duration is True
    assert slot2_unknown_plan.steps[1].is_known_duration is False
    assert slot2_unknown_plan.steps[1].known_duration_s is None
    assert slot2_unknown_plan.stopped_on_unknown_slot is True
    assert slot2_unknown_plan.stop_reason == "stopped_on_unknown_slot"
    assert slot2_unknown_plan.estimated_claim_duration_s == 120.0
    assert slot2_unknown_plan.occupied_slots_before_instant_fill == 2


def test_cycle_end_fills_same_building_instants_and_triggers_exact_other_empty_refills() -> None:
    inv = _abundant_external_inventory()
    # 建材厂排「防水地板」（非秒产，400s），消耗：橡胶 3（农作物）+ 木板 20（建材厂秒产）+ 防水漆 3（材料厂秒产）
    inv["木板"] = 50
    inv["防水漆"] = 50
    inv["淡水"] = 10  # 海水提取厂虽然缺水且为空厂，但本次未消耗淡水，绝不触发回补！
    unlocked = {
        "建材厂": ["木板", "防水地板"],
        "材料厂": ["防水漆"],
        "海水提取厂": ["淡水"],
    }
    plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"木板", "防水漆", "淡水"},
        daily_known_durations_s={"防水地板": 400.0},
        empty_buildings=["建材厂", "材料厂", "海水提取厂"],
    )

    assert [s.item for s in plan.steps] == ["防水地板"]
    assert plan.occupied_slots_before_instant_fill == 1
    assert plan.estimated_claim_duration_s == 400.0
    # 新契约：非空厂队尾不再补本厂秒产（避免白占槽位/破坏 0 点击跳过），
    # 但仍精准触发其他仍为空队列的秒产厂（材料厂防水漆）定向回补；
    # 海水提取厂未消耗淡水 -> 绝不出现在 other_empty_buildings_to_refill 中；
    # 建材厂自身也不出现在 other_empty_buildings_to_refill 中
    assert plan.same_building_instant_fills == ()
    assert plan.total_occupied_slots == 1
    assert plan.other_empty_buildings_to_refill == {"材料厂": ("防水漆",)}
    assert plan.consumed_ingredients["木板"] == 20
    assert plan.consumed_ingredients["防水漆"] == 3
    assert plan.consumed_ingredients["橡胶"] == 3


def test_non_empty_under_5min_cycle_strictly_caps_below_5min_and_skips_long_or_unknown() -> None:
    """非空厂续排（cap_total_under_min_batch=True）跳过超时长件与未知耗时项，严格补到总耗时 < 5 分钟。"""
    inv = _abundant_external_inventory()
    # 材料厂：长绳（600s 超预算）、粗纸（未知耗时）、隔热棉（90s 可塞入）
    # 订单高优要长绳，但因非空厂剩余 120s 预算仅剩 180s，必须跳过长绳与未知粗纸，仅排 1 件隔热棉（120+90=210 < 300），
    # 再加 1 件隔热棉为 300s（不严格小于 300s）立即停手！
    inv.update({"布匹": 50, "长绳": 0, "粗纸": 0, "隔热棉": 0})
    unlocked = {"材料厂": ["布匹", "长绳", "粗纸", "隔热棉"]}
    plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        order_demands={"长绳": 5},
        order_item_priority={"长绳": 1},
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"长绳": 600.0, "隔热棉": 90.0},
        initial_occupied_slots=1,
        initial_accumulated_s=120.0,
        cap_total_under_min_batch=True,
    )
    assert [s.item for s in plan.steps] == ["隔热棉"]
    assert plan.estimated_claim_duration_s == 210.0
    assert plan.stopped_on_unknown_slot is False
    assert plan.same_building_instant_fills == ()


def test_cycle_isolates_raw_and_reserved_inventory_without_double_deduction() -> None:
    # 粗铁每次消耗 废金属 40 + 淡水 4；原始淡水 16，高优预留 8 -> 自由淡水恰好 8 -> 只能排 2 件粗铁！
    # 若错误二次扣减预留，排完第 1 件 (raw=12) 后会误算 free=12-8-8=-4 导致第 2 件排不出。
    raw_inv = {"废金属": 1_000, "淡水": 16}
    reserved_inv = {"淡水": 8}
    raw_snapshot = dict(raw_inv)
    reserved_snapshot = dict(reserved_inv)

    plan = plan_empty_building_cycle(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"金属厂": ["粗铁"]},
        keep_stock=10,
        raw_inventory=raw_inv,
        reserved_inventory=reserved_inv,
        daily_known_durations_s={"粗铁": 100.0},  # 2 件共 200s <= 300s，受自由库存精确截断在 2 件
    )

    # 输入字典未被原地篡改
    assert raw_inv == raw_snapshot
    assert reserved_inv == reserved_snapshot

    assert [s.item for s in plan.steps] == ["粗铁", "粗铁"]
    assert plan.stop_reason == "no_more_candidates"
    assert plan.estimated_claim_duration_s == 200.0
    assert plan.consumed_ingredients["淡水"] == 8
    # 原始库存 16 扣去消耗 8 后恰好剩余 8，完整守住高优预留额度 8
    assert plan.projected_raw_inventory["淡水"] == 8


def test_compute_crafted_depths_matches_dag_layers() -> None:
    depths = compute_crafted_depths(DEFAULT_RECIPE_CATALOG)
    assert depths["淡水"] == 0
    assert depths["铜锭"] == 1
    assert depths["电线"] == 2
    assert depths["酸液"] == 3
    assert depths["电路板"] == 4
    assert depths["木板"] < depths["防水地板"]
    assert "木材" not in depths
    assert "小麦" not in depths


def test_cycle_resumes_after_slot1_probe_and_handles_same_building_order_cascade() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳"]}

    # 第 1 步测出布匹耗时 120s 后，以 initial_occupied_slots=1, initial_accumulated_s=120.0 续跑
    resumed = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        in_progress_by_item={"布匹": 1},
        daily_known_durations_s={"布匹": 120.0, "长绳": 180.0},
        initial_occupied_slots=1,
        initial_accumulated_s=120.0,
    )
    # 第 2 槽切去排长绳(180s -> 300s)，第 3 槽再排布匹(120s -> 420s > 300s 停手)
    assert [(s.slot_index, s.item) for s in resumed.steps] == [(2, "长绳"), (3, "布匹")]
    assert resumed.estimated_claim_duration_s == 420.0
    assert resumed.occupied_slots_before_instant_fill == 3
    assert resumed.stop_reason == "duration_threshold_reached"

    # 同厂订单级联：订单要 防水地板 1 件(需木板 20)，现有木板 18 -> 仅排 2 件木板即满足级联缺口，
    # 且绝不把在产木板误当成现货去强排防水地板
    inv_cascade = _abundant_external_inventory()
    inv_cascade["木板"] = 18
    inv_cascade["防水漆"] = 10
    cascade_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板", "防水地板"]},
        keep_stock=0,
        raw_inventory=inv_cascade,
        order_demands={"防水地板": 1},
        daily_known_durations_s={"木板": 120.0, "防水地板": 400.0},
    )
    assert [s.item for s in cascade_plan.steps] == ["木板", "木板"]
    assert all(s.is_order_demand for s in cascade_plan.steps)
    assert cascade_plan.estimated_claim_duration_s == 240.0
    assert cascade_plan.stop_reason == "no_more_candidates"
    assert cascade_plan.other_empty_buildings_to_refill == {}


def test_cycle_respects_stock_cap_and_excluded_or_disabled_buildings() -> None:
    inv = _abundant_external_inventory()
    inv["布匹"] = 49

    # 已有 49 件布匹、上限 50，订单缺口 5 件 -> 仅排 1 件达到 50 上限后停止
    cap_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"材料厂": ["布匹"]},
        keep_stock=50,
        stock_cap=50,
        raw_inventory=inv,
        order_demands={"布匹": 5},
        daily_known_durations_s={"布匹": 60.0},
    )
    assert [s.item for s in cap_plan.steps] == ["布匹"]
    assert cap_plan.stop_reason == "no_more_candidates"

    # 选种厂、兵工厂与禁用厂绝不进入常规规划
    for excluded_bldg in ("选种厂", "兵工厂", "材料厂"):
        plan = plan_empty_building_cycle(
            excluded_bldg,
            recipes=DEFAULT_RECIPE_CATALOG,
            disabled_factories=["材料厂"],
            keep_stock=20,
            raw_inventory=inv,
        )
        assert plan.steps == ()
        assert plan.probe_slot1_item is None
        assert plan.stop_reason == "no_more_candidates"

