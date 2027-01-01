"""子工单 #157 公开接缝测试：纯领域统一工厂生产规划器（ADR-0020 / Issue #155）。"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path

from backend.engine.core.demand_table import (
    ModuleDemandTable,
    OrderedDemandRow,
)
from backend.engine.factory_production_planner import (
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_QUEUE_CAPACITY,
    DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT,
    DEFAULT_RESTOCK_TOP_TIER_WEIGHT,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    FRESH_WATER_ITEM,
    EntryQueueClassification,
    classify_entry_queue_snapshot,
    collect_consumed_instant_refills,
    compute_building_restock_tier_weights,
    compute_crafted_depths,
    compute_factory_demand_plan,
    compute_restock_forbidden_items,
    order_empty_buildings_for_production,
    plan_empty_building_cycle,
    plan_empty_building_instant_topups,
    plan_non_empty_building_instant_slot_fill,
    resolve_regular_factory_targets,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_ledger import FactoryDailyCalibration
from backend.engine.factory_wave2_planner import (
    Wave2BuildingPlan,
    Wave2BuildingSnapshot,
    compute_ring_shortest_distance,
    plan_wave2_buildings,
)
from backend.engine.recipe_dag import (
    CANONICAL_ARSENAL_ITEMS,
    CANONICAL_CROP_ORDER,
    CANONICAL_SEED_ITEMS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RecipeNode,
)


def _demand_row(
    source_id: str,
    demands: dict[str, int],
    *,
    rank: int = 0,
    demand_source: str | None = None,
) -> OrderedDemandRow:
    ds = demand_source or source_id.split(":", 1)[0]
    mod_id = source_id.split(":", 1)[0]
    return OrderedDemandRow(
        source_id=source_id,
        demand_source=ds,
        module_id=mod_id,
        priority_rank=rank,
        demands=demands,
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
    assert DEFAULT_MIN_BATCH_DURATION_S == 900.0
    assert DEFAULT_ENTRY_EMPTY_THRESHOLD_S == 5.0
    assert FRESH_WATER_ITEM == "淡水"
    assert EntryQueueClassification is not None
    assert callable(classify_entry_queue_snapshot)

    repo_root = Path(__file__).resolve().parents[1]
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
    for rel_path in (
        "backend/engine/factory_planner_common.py",
        "backend/engine/factory_production_planner.py",
        "backend/engine/factory_wave2_planner.py",
    ):
        mod_path = repo_root / rel_path
        assert mod_path.is_file(), f"缺少纯领域模块: {rel_path}"
        source = mod_path.read_text(encoding="utf-8")
        assert len(source.splitlines()) < 1500, f"{rel_path} 超出 1500 行规范"
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{rel_path}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{rel_path}: {node.module}"
                )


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


def test_non_empty_building_instant_slot_fill_respects_demand_table_yielding() -> None:
    # 1. 基础原料（鱼）严格排除在按表礼让禁耗品之外：即使高优需求表登记了鱼，切鱼厂非空队列仍按物理库存正常补满 3 槽生鱼片 (20 // 6 = 3)
    fills_raw = plan_non_empty_building_instant_slot_fill(
        "切鱼厂",
        occupied_slots=2,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"生鱼片": 50},
        raw_inventory={"鱼": 20, "生鱼片": 40},
        demand_rows=(_demand_row("island.cargo:berth_1", {"鱼": 10}, rank=0),),
        permanent_instant_items={"生鱼片"},
        unlocked_items_by_building={"切鱼厂": ["生鱼片"]},
    )
    assert [(a.item, a.quantity) for a in fills_raw] == [("生鱼片", 3)]

    # 2. 高优需求表需要次级制作材料（淡水）：金属厂非空队列（队首阻塞，不享有空厂秒产豁免）闲时排队补粗铁（消耗淡水）须按表礼让跳过！
    fills_yielded = plan_non_empty_building_instant_slot_fill(
        "金属厂",
        occupied_slots=2,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"粗铁": 50},
        raw_inventory={"废金属": 500, "淡水": 40, "粗铁": 0},
        demand_rows=(_demand_row("island.cargo:berth_1", {"淡水": 10}, rank=0),),
        permanent_instant_items={"粗铁"},
        unlocked_items_by_building={"金属厂": ["粗铁"]},
    )
    assert fills_yielded == ()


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

    # 1. 模块需求表（海藻泥）优先于淡水优先水位与备货水位
    dec_order = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        demand_produce_enabled=True,
        raw_inventory=inv,
        demand_rows=(_demand_row("island.cargo:berth_1", {"海藻泥": 2}, rank=0),),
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
        demand_rows=(_demand_row("island.cargo:berth_1", {"海藻泥": 2}, rank=0),),
        daily_known_durations_s={"淡水": 60.0, "海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_fw is not None
    assert dec_fw.item == "淡水"
    assert dec_fw.priority_tier == "fresh_water"
    assert dec_fw.is_order_demand is False

    # 3a. 淡水达标后命中优先级 3（ADR-0026 相对水位升序）：
    # 海藻泥=0 (0/20=0%) 低于 黏土=5 (target=20, 预制板 ds_need=40 -> 5/60≈8.33%) -> 优先补 0 库存海藻泥，不再饿死
    inv_fw_ok = dict(inv, 淡水=40)
    dec_restock_zero = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        raw_inventory=inv_fw_ok,
        daily_known_durations_s={"海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_restock_zero is not None
    assert dec_restock_zero.item == "海藻泥"
    assert dec_restock_zero.priority_tier == "restock"

    # 3b. 海水提取厂 3 个非秒产权重：淡水=3、海藻泥=2、黏土=1
    # 当海藻泥=4 (4/(20*2)=10%) 高于黏土相对水位 (5/(20*1+40)=5/60≈8.33%) 时，自然倾斜选中有下游需求的黏土
    inv_tilt = dict(inv_fw_ok, 海藻泥=4)
    dec_restock = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=20,
        fresh_water_stock=40,
        raw_inventory=inv_tilt,
        daily_known_durations_s={"海藻泥": 400.0, "黏土": 600.0},
    )
    assert dec_restock is not None
    assert dec_restock.item == "黏土"
    assert dec_restock.priority_tier == "restock"
    assert dec_restock.downstream_need == 40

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

    # 1. 两个直接需求行：按 priority_rank 升序选（墙纸 rank=0 优先于 木板 rank=1）
    dec = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=0,
        raw_inventory=inv,
        demand_rows=(
            _demand_row("island.cargo:berth_1", {"墙纸": 1}, rank=0),
            _demand_row("guild.order:recruit", {"木板": 5}, rank=1),
        ),
    )
    assert dec is not None
    assert dec.item == "墙纸"
    assert dec.order_priority_rank == 0

    # 2. 同厂订单级联：高优行要 防水地板(rank=0)，缺本厂上游 木板 -> 自动以 rank=0 选中 木板
    dec_cascade = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=0,
        raw_inventory=inv,
        demand_rows=(
            _demand_row("island.cargo:berth_1", {"防水地板": 1}, rank=0),
            _demand_row("guild.order:recruit", {"墙纸": 1}, rank=1),
        ),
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
        demand_rows=(_demand_row("island.cargo:berth_1", {"长绳": 3}, rank=0),),
        daily_known_durations_s={"布匹": 120.0, "长绳": 420.0},
        min_batch_seconds=300.0,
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

    # 场景 A：统一 <= 5 分钟封顶（不同品混排：120s + 180s = 300s <= 300s 恰好封顶，第 3 件会超 300s 停手）
    # 初始 布匹=0, 长绳=0：
    # - 第 1 步选布匹 (120s, acc=120s)，布匹 in_prog=1
    # - 第 2 步重算：长绳持有 0 < 布匹持有 1，且 120 + 180 = 300 <= 300 -> 排长绳 (acc=300s 达封顶停手)
    mixed_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        daily_known_durations_s={"布匹": 120.0, "长绳": 180.0},
        min_batch_seconds=300.0,
    )
    assert [s.item for s in mixed_plan.steps] == ["布匹", "长绳"]
    assert [s.slot_index for s in mixed_plan.steps] == [1, 2]
    assert mixed_plan.estimated_claim_duration_s == 300.0
    assert mixed_plan.stop_reason == "duration_threshold_reached"
    assert mixed_plan.projected_in_progress["布匹"] == 1
    assert mixed_plan.projected_in_progress["长绳"] == 1

    # 场景 B：同品连排（订单缺口 5 件布匹，单件 120s -> 连排 2 件 = 240s <= 300s；
    # 第 3 件布匹 360s > 300s 被跳过，且长绳 180s -> 420s > 300s 亦超预算，停在 240s）
    same_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        demand_rows=(_demand_row("island.cargo:berth_1", {"布匹": 5}, rank=0),),
        daily_known_durations_s={"布匹": 120.0, "长绳": 180.0},
        min_batch_seconds=300.0,
    )
    assert [s.item for s in same_plan.steps] == ["布匹", "布匹"]
    assert all(s.is_order_demand for s in same_plan.steps)
    assert same_plan.estimated_claim_duration_s == 240.0
    assert same_plan.stop_reason == "no_more_candidates"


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


def test_cycle_unknown_duration_at_slot1_returns_probe_and_slot2_skips_unknown_or_over_budget() -> None:
    inv = _abundant_external_inventory()
    unlocked = {"材料厂": ["布匹", "长绳", "粗纸", "隔热棉"]}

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

    # 2. 第 1 槽已知(布匹 180s)，第 2 槽开始跳过未知耗时(长绳)与超预算长耗时(粗纸 200s -> 380s > 300s)，
    #    挑取放得下的最高优已知短耗时货(隔热棉 100s -> 280s <= 300s)！
    slot2_pack_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        demand_rows=(_demand_row("island.cargo:berth_1", {"粗纸": 3}, rank=0),),
        daily_known_durations_s={"布匹": 180.0, "粗纸": 200.0, "隔热棉": 100.0},
        initial_occupied_slots=1,
        initial_accumulated_s=180.0,
        min_batch_seconds=300.0,
    )
    assert [s.item for s in slot2_pack_plan.steps] == ["隔热棉"]
    assert slot2_pack_plan.steps[0].is_known_duration is True
    assert slot2_pack_plan.steps[0].known_duration_s == 100.0
    assert slot2_pack_plan.stopped_on_unknown_slot is False
    assert slot2_pack_plan.estimated_claim_duration_s == 280.0
    assert slot2_pack_plan.occupied_slots_before_instant_fill == 2

    # 3. 从空厂第 1 槽起：第 1 槽布匹(120s)，第 2 槽跳过未知(长绳)，选中已知短耗时粗纸(120s -> 240s <= 300s)，
    #    第 3 槽隔热棉(60s -> 300s == 300s 恰好凑满 5 分钟停手)
    full_pack = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=10,
        raw_inventory=inv,
        daily_known_durations_s={"布匹": 120.0, "粗纸": 120.0, "隔热棉": 60.0},
        min_batch_seconds=300.0,
    )
    assert [s.item for s in full_pack.steps] == ["布匹", "粗纸", "隔热棉"]
    assert full_pack.estimated_claim_duration_s == 300.0
    assert full_pack.stop_reason == "duration_threshold_reached"
    assert full_pack.stopped_on_unknown_slot is False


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
        min_batch_seconds=300.0,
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


def test_non_empty_under_5min_cycle_caps_at_or_under_5min_and_blocks_unknown_or_over_5min() -> None:
    """非空厂续排统一遵循 <= 5 分钟（含等号），跳过超预算件与未知耗时项；已有 >= 5 分钟或含未知槽不补。"""
    inv = _abundant_external_inventory()
    # 材料厂：长绳（600s 超预算）、粗纸（未知耗时）、隔热棉（90s 可塞入）
    # 剩余 120s，预算 180s -> 跳过长绳与未知粗纸，连排 2 件隔热棉恰好凑满 120 + 90 + 90 = 300.0s <= 300.0s！
    inv.update({"布匹": 50, "长绳": 0, "粗纸": 0, "隔热棉": 0})
    unlocked = {"材料厂": ["布匹", "长绳", "粗纸", "隔热棉"]}
    plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        demand_rows=(_demand_row("guild.order:recruit", {"长绳": 5}, rank=1),),
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"长绳": 600.0, "隔热棉": 90.0},
        initial_occupied_slots=1,
        initial_accumulated_s=120.0,
        min_batch_seconds=300.0,
    )
    assert [s.item for s in plan.steps] == ["隔热棉", "隔热棉"]
    assert plan.estimated_claim_duration_s == 300.0
    assert plan.stop_reason == "duration_threshold_reached"
    assert plan.stopped_on_unknown_slot is False
    assert plan.same_building_instant_fills == ()

    # 非空厂已有队列 >= 5 分钟 -> 不补
    plan_ge_5m = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"隔热棉": 60.0},
        initial_occupied_slots=1,
        initial_accumulated_s=300.0,
        min_batch_seconds=300.0,
    )
    assert plan_ge_5m.steps == ()
    assert plan_ge_5m.stop_reason == "duration_threshold_reached"

    # 非空厂队列含未知耗时槽 -> 不补
    plan_with_unk = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"隔热棉": 60.0},
        initial_occupied_slots=2,
        initial_accumulated_s=120.0,
        initial_has_unknown_slot=True,
    )
    assert plan_with_unk.steps == ()
    assert plan_with_unk.stopped_on_unknown_slot is True
    assert plan_with_unk.stop_reason == "stopped_on_unknown_slot"

    # select_next_item_for_empty_building: max_known_duration_s 含等号，strict_max_known_duration_s 保持严格小于
    dec_inclusive = select_next_item_for_empty_building(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"隔热棉": 90.0},
        max_known_duration_s=90.0,
    )
    assert dec_inclusive is not None
    assert dec_inclusive.item == "隔热棉"

    dec_strict = select_next_item_for_empty_building(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"隔热棉": 90.0},
        strict_max_known_duration_s=90.0,
    )
    assert dec_strict is None


def test_single_unlocked_item_building_covers_cycle_with_one_overshoot_slot() -> None:
    """仅解锁 1 个产品的工厂允许刚好覆盖周期（多排 1 件跨过 min_batch_seconds 即停），多品/未知解锁仍严守 <= 周期。"""
    inv = _abundant_external_inventory()
    inv.update({"木板": 0, "墙纸": 50})

    # 1. 空厂单解锁品（木板 480s，周期 900s）：排 2 件 = 960s >= 900s 刚好覆盖周期即停
    single_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"木板": 480.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in single_plan.steps] == ["木板", "木板"]
    assert single_plan.estimated_claim_duration_s == 960.0
    assert single_plan.stop_reason == "duration_threshold_reached"

    # 2. 短剩余非空厂（已剩 500s < 900s）：允许续排 1 件（980s >= 900s）刚好覆盖周期
    short_non_empty = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"木板": 480.0},
        initial_occupied_slots=1,
        initial_accumulated_s=500.0,
        min_batch_seconds=900.0,
    )
    assert [s.item for s in short_non_empty.steps] == ["木板"]
    assert short_non_empty.estimated_claim_duration_s == 980.0
    assert short_non_empty.stop_reason == "duration_threshold_reached"

    # 3. 单件本身已超过周期（1200s > 900s）：仍只排 1 件即停
    over_cap_unit = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"木板": 1200.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in over_cap_unit.steps] == ["木板"]
    assert over_cap_unit.stop_reason == "duration_threshold_reached"

    # 4. 库存只缺 1 件（49/50）：绝不超目标水位/库存上限
    near_cap_inv = dict(inv, 木板=49)
    near_cap_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=50,
        raw_inventory=near_cap_inv,
        daily_known_durations_s={"木板": 480.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in near_cap_plan.steps] == ["木板"]

    # 5. 解锁了 2 个产品（即使第 2 品墙纸已 50/50 满仓）：仍严格 <= 900s 只排 1 件木板
    two_unlocked_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板", "墙纸"]},
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"木板": 480.0, "墙纸": 480.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in two_unlocked_plan.steps] == ["木板"]
    assert two_unlocked_plan.estimated_claim_duration_s == 480.0

    # 6. 未提供该厂解锁表（未知是否单品）：仍严格 <= 900s 不盲目放开
    unknown_unlock_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=None,
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"木板": 480.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in unknown_unlock_plan.steps] == ["木板"]

    # 7. 单解锁品但耗时未知且非空（initial_occupied_slots=1）：仍拒绝在非第 1 槽盲排未知耗时项
    unknown_dur_non_empty = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={},
        initial_occupied_slots=1,
        initial_accumulated_s=300.0,
        min_batch_seconds=900.0,
    )
    assert unknown_dur_non_empty.steps == ()

    # 8. 局部不完整单品子集（unlock_level > 1，例如仅写 2 级「墙纸」）：不误判为单解锁品厂
    partial_high_level = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["墙纸"]},
        keep_stock=50,
        raw_inventory=dict(inv, 墙纸=0, 粗纸=50),
        daily_known_durations_s={"墙纸": 480.0},
        min_batch_seconds=900.0,
    )
    assert [s.item for s in partial_high_level.steps] == ["墙纸"]


def test_terminal_factory_overshoots_cycle_with_order_first_weight_second_and_instant_guard() -> None:
    """无下游厂先订单后权重排至恰好跨过 15m（满 6 槽即停）；混有秒产且非空有缺口时不续杯；有下游厂严守 <= 15m。"""
    inv = _abundant_external_inventory()
    inv.update(
        {
            "布匹": 500,
            "鱼肠线": 500,
            "鱼皮": 500,
            "鱼油": 500,
            "粗纸": 500,
            "黏土": 500,
            "海藻泥": 500,
            "救生衣": 50,
            "衣服": 50,
            "渔夫帽": 10,
            "鱼皮鞋": 10,
            "漂流瓶": 10,
            "鱼皮风筝": 10,
            "烤鱼": 50,
            "海藻汁": 10,
            "刺身拼盘": 10,
        }
    )
    unlocked = {
        "服装作坊": ("救生衣", "衣服", "渔夫帽", "鱼皮鞋"),
        "玩具厂": ("漂流瓶", "彩陶黏土", "鱼皮风筝"),
        "建材厂": ("木板", "墙纸"),
        "海产厨房": ("烤鱼", "海藻汁", "刺身拼盘"),
        "农作物厨房": ("仰望星空", "爆米花"),
    }

    # 1) 无下游厂（玩具厂）：先满足订单（彩陶黏土需 11 现有 10 -> 净缺 1，耗时 300s），
    #    再按闲时权重排漂流瓶（250s x 3 = 750s）至总计 1050s >= 900s 恰好跨过周期即停
    inv["彩陶黏土"] = 10
    order_row = OrderedDemandRow(
        source_id="trade_port_1",
        demand_source="trade",
        module_id="island.cargo",
        priority_rank=0,
        demands={"彩陶黏土": 11},
    )
    plan_toy = plan_empty_building_cycle(
        "玩具厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        demand_rows=(order_row,),
        daily_known_durations_s={"彩陶黏土": 300.0, "漂流瓶": 250.0, "鱼皮风筝": 600.0},
        daily_non_instant_items={"彩陶黏土", "漂流瓶", "鱼皮风筝"},
        min_batch_seconds=900.0,
    )
    assert plan_toy.steps[0].item == "彩陶黏土"
    assert plan_toy.steps[0].is_order_demand is True
    assert all(s.is_order_demand is False for s in plan_toy.steps[1:])
    assert plan_toy.estimated_claim_duration_s >= 900.0
    assert plan_toy.estimated_claim_duration_s - (plan_toy.steps[-1].known_duration_s or 0.0) < 900.0
    assert plan_toy.stop_reason == "duration_threshold_reached"

    # 2) 无下游厂单件极短（120s）：6 槽塞满 = 720s < 900s，满 6 槽即停
    plan_full6 = plan_empty_building_cycle(
        "玩具厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        daily_known_durations_s={"漂流瓶": 120.0, "彩陶黏土": 120.0, "鱼皮风筝": 120.0},
        daily_non_instant_items={"漂流瓶", "彩陶黏土", "鱼皮风筝"},
        min_batch_seconds=900.0,
    )
    assert len(plan_full6.steps) == 6
    assert plan_full6.estimated_claim_duration_s == 720.0
    assert plan_full6.stop_reason == "queue_full"

    # 3) 混有秒产的无下游厂非空续排：秒产满仓 -> 续排 1 件刚好覆盖 900s；秒产有缺口 -> 本轮不续杯
    non_empty_ok = plan_empty_building_cycle(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"救生衣", "衣服"},
        daily_known_durations_s={"渔夫帽": 600.0, "鱼皮鞋": 3071.0},
        daily_non_instant_items={"渔夫帽", "鱼皮鞋"},
        initial_occupied_slots=1,
        initial_accumulated_s=500.0,
        min_batch_seconds=900.0,
    )
    assert [s.item for s in non_empty_ok.steps] == ["渔夫帽"]
    assert non_empty_ok.estimated_claim_duration_s == 1100.0
    assert non_empty_ok.stop_reason == "duration_threshold_reached"

    non_empty_instant_gap = plan_empty_building_cycle(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=dict(inv, 衣服=10),
        permanent_instant_items={"救生衣", "衣服"},
        daily_known_durations_s={"渔夫帽": 600.0, "鱼皮鞋": 3071.0},
        daily_non_instant_items={"渔夫帽", "鱼皮鞋"},
        initial_occupied_slots=1,
        initial_accumulated_s=500.0,
        min_batch_seconds=900.0,
    )
    assert non_empty_instant_gap.steps == ()

    # 4) 有下游厂（海产厨房，烤鱼被农作物厨房「仰望星空」消耗）：仍严格 <= 900s 不跨周期
    plan_upstream = plan_empty_building_cycle(
        "海产厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"烤鱼"},
        daily_known_durations_s={"海藻汁": 500.0, "刺身拼盘": 500.0},
        daily_non_instant_items={"海藻汁", "刺身拼盘"},
        min_batch_seconds=900.0,
    )
    assert len(plan_upstream.steps) == 1
    assert plan_upstream.estimated_claim_duration_s == 500.0



def test_cycle_multi_priority_deduction_math_and_no_reserved_inventory_parameter() -> None:
    """核心数学边界（Issue #204）：实有木板 3、在产 0，高优需 5、低优需 3 -> 需造 5；合计达 8 停产，且无数字预留参数。"""
    import inspect

    for fn in (
        plan_empty_building_instant_topups,
        plan_non_empty_building_instant_slot_fill,
        select_next_item_for_empty_building,
        plan_empty_building_cycle,
        plan_wave2_buildings,
    ):
        assert "reserved_inventory" not in inspect.signature(fn).parameters

    rows = (
        _demand_row("island.cargo:berth_1", {"木板": 5}, rank=0, demand_source="trade"),
        _demand_row("island.resident:orders", {"木板": 3}, rank=1, demand_source="resident"),
    )
    raw_inv = _abundant_external_inventory()
    raw_inv["木板"] = 3
    raw_snapshot = dict(raw_inv)

    # 1. 纯需求抵扣数学：高优净需 2、低优净需 3、总计需造 5
    dplan = compute_factory_demand_plan(rows, raw_inventory=raw_inv, in_progress_by_item={})
    assert dplan.row_results[0].crafted_net_demands == {"木板": 2}
    assert dplan.row_results[1].crafted_net_demands == {"木板": 3}
    assert dplan.crafted_net_demands == {"木板": 5}
    assert dplan.item_best_priority_rank["木板"] == 0

    # 2. 单厂循环按 50s/件连排 5 件恰好覆盖全部 5 件净需后停止（第 6 件不再重复造）
    plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=0,
        raw_inventory=raw_inv,
        demand_rows=rows,
        daily_known_durations_s={"木板": 50.0},
    )
    assert raw_inv == raw_snapshot
    assert [s.item for s in plan.steps] == ["木板"] * 5
    assert all(s.is_order_demand for s in plan.steps)
    assert plan.stop_reason == "no_more_candidates"
    assert plan.projected_in_progress["木板"] == 5

    # 3. 当库存 + 在产合计达 8 块时，需造量为 0
    done_plan = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板"]},
        keep_stock=0,
        raw_inventory=raw_inv,
        in_progress_by_item={"木板": 5},
        demand_rows=rows,
        daily_known_durations_s={"木板": 50.0},
    )
    assert done_plan.steps == ()
    assert done_plan.stop_reason == "no_more_candidates"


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
        min_batch_seconds=300.0,
    )
    # 第 2 槽切去排长绳(180s -> 300s <= 300s 恰好封顶停手，不再排会超 5 分钟的第 3 槽)
    assert [(s.slot_index, s.item) for s in resumed.steps] == [(2, "长绳")]
    assert resumed.estimated_claim_duration_s == 300.0
    assert resumed.occupied_slots_before_instant_fill == 2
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
        demand_rows=(_demand_row("island.cargo:berth_1", {"防水地板": 1}, rank=0),),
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

    # 已有 49 件布匹、上限 50，需求总需 54 件（净需 5 件）-> 仅排 1 件达到 50 上限后停止
    cap_plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"材料厂": ["布匹"]},
        keep_stock=50,
        stock_cap=50,
        raw_inventory=inv,
        demand_rows=(_demand_row("island.cargo:berth_1", {"布匹": 54}, rank=0),),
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


# ==================== 9. 第 2 波多厂离线规划、排序与非空底线 ====================


def test_compute_ring_shortest_distance_handles_bidirectional_wrap_and_aliases() -> None:
    ring = ["海水提取厂", "材料厂", "建材厂", "金属厂", "家具作坊"]
    assert compute_ring_shortest_distance(ring, "海水厂", "海水提取厂") == 0
    assert compute_ring_shortest_distance(ring, "海水提取厂", "材料厂") == 1
    assert compute_ring_shortest_distance(ring, "海水提取厂", "家具厂") == 1
    assert compute_ring_shortest_distance(ring, "海水提取厂", "建材厂") == 2
    assert compute_ring_shortest_distance(ring, "海水提取厂", "金属厂") == 2
    assert compute_ring_shortest_distance(ring, "材料厂", "家具作坊") == 2
    # 未在环中或当前建筑未知时不抛异常
    assert compute_ring_shortest_distance(ring, None, "材料厂") > len(ring)
    assert compute_ring_shortest_distance(ring, "材料厂", "未知厂") > len(ring)


def test_plan_wave2_buildings_sorts_shortest_to_longest_with_unknown_buckets_and_ring_tiebreak() -> None:
    """按预计总时长升序排序：<=5m（含减时估算）-> 无参考未知第 1 槽 -> >5m（含减时估算），同档按环距近优先。"""
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        # 1. 短已知空厂：单件 140s -> 2 件 = 280s <= 300s
        "品A": RecipeNode(
            item="品A",
            category="crafted",
            building_official="海水提取厂",
            duration_seconds=140,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 2. 短已知空厂（与品F同为 120s，用于测试环距破平）
        "品B": RecipeNode(
            item="品B",
            category="crafted",
            building_official="材料厂",
            duration_seconds=120,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 3. 未知第 1 槽，配方 360s 经 180s 固定减时 -> 估算 180s <= 300s (bucket 0)
        "品C": RecipeNode(
            item="品C",
            category="crafted",
            building_official="建材厂",
            duration_seconds=360,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 4. 未知第 1 槽，无配方参考耗时 -> bucket 1（位于 <=300s 与 >300s 之间）
        "品D": RecipeNode(
            item="品D",
            category="crafted",
            building_official="金属厂",
            duration_seconds=None,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 5. 未知第 1 槽，配方 600s 经 180s 固定减时 -> 估算 420s > 300s (bucket 2)
        "品E": RecipeNode(
            item="品E",
            category="crafted",
            building_official="切鱼厂",
            duration_seconds=600,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 6. 已知长耗时空厂：单件 500s > 300s -> 排 1 件即停 (bucket 2)
        "品F": RecipeNode(
            item="品F",
            category="crafted",
            building_official="家具作坊",
            duration_seconds=500,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 7. 非空短剩余厂：原有 100s + 新增 1 件 120s = 220s <= 300s (bucket 0)
        "品G": RecipeNode(
            item="品G",
            category="crafted",
            building_official="海产厨房",
            duration_seconds=120,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 8. 满库存或不可排建筑：应被跳过
        "品H": RecipeNode(
            item="品H",
            category="crafted",
            building_official="纺织厂",
            duration_seconds=100,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        "品I": RecipeNode(
            item="品I",
            category="crafted",
            building_official="化工厂",
            duration_seconds=120,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 与材料厂同为 240s（2x120s），但距当前建筑更近（环距 1 vs 2）
        "品J": RecipeNode(
            item="品J",
            category="crafted",
            building_official="精炼厂",
            duration_seconds=240,
            ingredients=(("木材", 1),),
            slot=1,
        ),
    }

    ring_order = [
        "海水提取厂",  # idx 0 (dist 0)
        "精炼厂",      # idx 1 (dist 1)
        "材料厂",      # idx 2 (dist 2)
        "建材厂",      # idx 3 (dist 3)
        "金属厂",      # idx 4 (dist 4)
        "切鱼厂",      # idx 5 (dist 5)
        "家具作坊",    # idx 6 (dist 4)
        "海产厨房",    # idx 7 (dist 3)
        "纺织厂",      # idx 8 (dist 2)
        "化工厂",      # idx 9 (dist 1)
    ]
    daily_cal = FactoryDailyCalibration(
        day_key="2026-12-19",
        fixed_reduction_secs=180.0,
        speed_bonus_ratio=0.0,
    )
    snapshots = [
        Wave2BuildingSnapshot("家具作坊", is_empty=True),
        Wave2BuildingSnapshot("切鱼厂", is_empty=True),
        Wave2BuildingSnapshot("金属厂", is_empty=True),
        Wave2BuildingSnapshot("建材厂", is_empty=True),
        Wave2BuildingSnapshot("材料厂", is_empty=True),
        Wave2BuildingSnapshot("精炼厂", is_empty=True),
        Wave2BuildingSnapshot("海水提取厂", is_empty=True),
        Wave2BuildingSnapshot("海产厨房", is_empty=False, occupied_slots=1, known_remaining_s=100.0),
        # 应自动跳过的厂：满库存空厂、已有 >=300s 非空厂、含未知槽非空厂、禁用/专属厂
        Wave2BuildingSnapshot("纺织厂", is_empty=True),
        Wave2BuildingSnapshot("化工厂", is_empty=False, occupied_slots=2, known_remaining_s=120.0, has_unknown_slot=True),
        Wave2BuildingSnapshot("选种厂", is_empty=True),
    ]
    plans = plan_wave2_buildings(
        snapshots,
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"木材": 1_000, "品H": 10},
        daily_known_durations_s={
            "品A": 140.0,
            "品B": 120.0,
            "品F": 500.0,
            "品G": 120.0,
            "品H": 100.0,
            "品I": 120.0,
            "品J": 240.0,
        },
        daily_calibration=daily_cal,
        ring_order=ring_order,
        current_building="海水提取厂",
        max_batch_seconds=300.0,
    )

    assert all(isinstance(p, Wave2BuildingPlan) for p in plans)
    ordered_buildings = [p.building for p in plans]
    # 预期顺序：
    # 1. 建材厂: 未知第 1 槽减时估算 180s (bucket 0)
    # 2. 食品厂: 非空原有 100s + 1 件 120s = 220s (bucket 0)
    # 3. 精炼厂: 240s, dist=1 (bucket 0) —— 同为 240s，环距 1 < 材料厂环距 2，必须更靠前！
    # 4. 材料厂: 2*120s = 240s, dist=2 (bucket 0)
    # 5. 海水提取厂: 2*140s = 280s (bucket 0)
    # 6. 金属厂: 无配方参考耗时未知第 1 槽 (bucket 1)
    # 7. 切鱼厂: 未知第 1 槽减时估算 420s (bucket 2)
    # 8. 家具作坊: 已知单件 500s (bucket 2)
    # 跳过: 纺织厂(满库)、化工厂(含未知槽)、选种厂(专属)
    assert ordered_buildings == [
        "建材厂",
        "海产厨房",
        "精炼厂",
        "材料厂",
        "海水提取厂",
        "金属厂",
        "切鱼厂",
        "家具作坊",
    ]
    by_bldg = {p.building: p for p in plans}
    assert by_bldg["建材厂"].planned_total_s == 180.0
    assert by_bldg["建材厂"].sort_bucket == 0
    assert by_bldg["海产厨房"].planned_total_s == 220.0
    assert by_bldg["精炼厂"].planned_total_s == 240.0
    assert by_bldg["精炼厂"].ring_distance == 1
    assert by_bldg["材料厂"].planned_total_s == 240.0
    assert by_bldg["材料厂"].ring_distance == 2
    assert by_bldg["金属厂"].planned_total_s is None
    assert by_bldg["金属厂"].sort_bucket == 1
    assert by_bldg["切鱼厂"].planned_total_s == 420.0
    assert by_bldg["切鱼厂"].sort_bucket == 2
    assert by_bldg["家具作坊"].planned_total_s == 500.0
    assert by_bldg["家具作坊"].sort_bucket == 2


def test_plan_wave2_separates_fixed_raw_from_regenerable_empty_instants_and_never_drops_fallback_empty_factory() -> None:
    """区分固定消耗原料与空厂可原地再生秒产，并严守「非满库存必在产」规划底线。"""
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        "玻璃": RecipeNode(item="玻璃", category="gatherable", gather_method="潜水"),
        # 海水提取厂（空厂）：淡水为永久秒产，海藻泥为长耗时非秒产（600s）
        "淡水": RecipeNode(
            item="淡水",
            category="crafted",
            building_official="海水提取厂",
            duration_seconds=0,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        "海藻泥": RecipeNode(
            item="海藻泥",
            category="crafted",
            building_official="海水提取厂",
            duration_seconds=600,
            ingredients=(("木材", 1),),
            slot=2,
        ),
        # 材料厂（空厂）：布匹消耗 10 淡水（空厂已知秒产）+ 10 木材（固定原料），单件 120s
        "布匹": RecipeNode(
            item="布匹",
            category="crafted",
            building_official="材料厂",
            duration_seconds=120,
            ingredients=(("淡水", 10), ("木材", 10)),
            slot=1,
        ),
        # 建材厂（空厂）：高优订单要「木板」(耗木材 10, 260s > 材料厂 240s)，另有备货替代品「玻璃窗」(耗玻璃 5, 450s > 5m)
        "木板": RecipeNode(
            item="木板",
            category="crafted",
            building_official="建材厂",
            duration_seconds=260,
            ingredients=(("淡水", 10), ("木材", 10)),
            slot=1,
        ),
        "玻璃窗": RecipeNode(
            item="玻璃窗",
            category="crafted",
            building_official="建材厂",
            duration_seconds=450,
            ingredients=(("淡水", 10), ("玻璃", 5)),
            slot=2,
        ),
    }
    # 共享固定原料：木材 21（高优预留 0）-> 材料厂先排 2 件布匹(240s <= 300s) 耗掉 20 木材，仅剩 1 木材！
    # 淡水（空厂已知秒产）在 Wave 1 补满为 20：
    # - 材料厂单厂耗 20 淡水，但淡水是空厂海水提取厂的可原地再生秒产 -> 跨厂不永久扣光淡水！
    # - 轮到建材厂时：木材仅剩 1 不够造木板(需 10)，但淡水未扣光且玻璃=50 充足 ->
    #   建材厂自动回退挑选替代品「玻璃窗」(450s > 5m 排 1 件)，绝不把建材厂整座丢弃！
    # - 海水提取厂剩 1 木材刚好够造 1 件「海藻泥」(600s > 5m 排 1 件)，同样纳入第 2 波！
    raw_inv = {"木材": 21, "玻璃": 50, "淡水": 20}
    raw_copy = dict(raw_inv)

    plans = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("建材厂", is_empty=True),
            Wave2BuildingSnapshot("海水提取厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory=raw_inv,
        permanent_instant_items={"淡水"},
        daily_known_durations_s={
            "布匹": 120.0,
            "木板": 260.0,
            "玻璃窗": 450.0,
            "海藻泥": 600.0,
        },
        ring_order=["材料厂", "建材厂", "海水提取厂"],
        current_building="材料厂",
        max_batch_seconds=300.0,
    )

    # 输入字典未被修改
    assert raw_inv == raw_copy

    by_bldg = {p.building: p for p in plans}
    assert set(by_bldg.keys()) == {"材料厂", "建材厂", "海水提取厂"}
    assert [s.item for s in by_bldg["材料厂"].cycle_plan.steps] == ["布匹", "布匹"]
    # 建材厂不因共享木材被耗尽或淡水保守扣减而被整座丢弃，自动回退选中「玻璃窗」保证在产！
    assert [s.item for s in by_bldg["建材厂"].cycle_plan.steps] == ["玻璃窗"]
    assert [s.item for s in by_bldg["海水提取厂"].cycle_plan.steps] == ["海藻泥"]
    # 从短到长排序：材料厂(240s) -> 建材厂(450s) -> 海水提取厂(600s)
    assert [p.building for p in plans] == ["材料厂", "建材厂", "海水提取厂"]


def test_plan_wave2_deducts_non_empty_building_instants_as_fixed_and_never_fabricates_zero_stock_instants() -> None:
    """非空厂所产已知秒产不能原地再生（按固定原料扣减）；初始 0 库存空厂秒产绝不凭空无中生有。"""
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        "淡水": RecipeNode(
            item="淡水",
            category="crafted",
            building_official="海水提取厂",
            duration_seconds=0,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        "品1": RecipeNode(
            item="品1",
            category="crafted",
            building_official="材料厂",
            duration_seconds=120,
            ingredients=(("淡水", 10),),
            slot=1,
        ),
        "品2": RecipeNode(
            item="品2",
            category="crafted",
            building_official="建材厂",
            duration_seconds=200,
            ingredients=(("淡水", 10),),
            slot=1,
        ),
    }

    # 场景 1：海水提取厂是非空厂（队首阻塞，不能原地补淡水），淡水仅 10 -> 材料厂用完后建材厂无可用淡水而被跳过
    plans_non_empty_src = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("海水提取厂", is_empty=False, occupied_slots=2, known_remaining_s=500.0),
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("建材厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"淡水": 10},
        permanent_instant_items={"淡水"},
        daily_known_durations_s={"品1": 120.0, "品2": 200.0},
    )
    assert [p.building for p in plans_non_empty_src] == ["材料厂"]

    # 场景 2：海水提取厂为空厂，但 Wave 1 结束时淡水物理库存为 0（缺外部原料）-> 绝不无中生有
    plans_zero_stock = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("海水提取厂", is_empty=True),
            Wave2BuildingSnapshot("材料厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"淡水": 0, "木材": 0},
        permanent_instant_items={"淡水"},
        daily_known_durations_s={"品1": 120.0},
    )
    assert plans_zero_stock == ()


def test_plan_wave2_edge_cases_daily_calibration_dedup_and_non_empty_skip() -> None:
    """仅传 daily_calibration 时自动复用实测耗时、支持加速+减时估算、建筑别名去重、短剩余塞不下时自动跳过。"""
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        # 已知实测 100s（仅写入 daily_calibration.observed_effective_durations_s）
        "短货": RecipeNode(
            item="短货",
            category="crafted",
            building_official="海水提取厂",
            duration_seconds=300,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 未知第 1 槽：原始 600s / (1 + 0.5) - 250 = 150s <= 300s (bucket 0)
        "加速未知货": RecipeNode(
            item="加速未知货",
            category="crafted",
            building_official="材料厂",
            duration_seconds=600,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 仅剩 220s 货的非空短剩余厂（剩余 120s -> 120 + 220 = 340 > 300 塞不下）-> 必须跳过
        "中长货": RecipeNode(
            item="中长货",
            category="crafted",
            building_official="建材厂",
            duration_seconds=220,
            ingredients=(("木材", 1),),
            slot=1,
        ),
        # 空厂仅剩单件 1800s（> 5 分钟）的未满库存品 -> 严守「非满库存必在产」底线，必须纳入第 2 波
        "超长货": RecipeNode(
            item="超长货",
            category="crafted",
            building_official="金属厂",
            duration_seconds=1800,
            ingredients=(("木材", 1),),
            slot=1,
        ),
    }
    daily_cal = FactoryDailyCalibration(
        day_key="2026-12-19",
        speed_bonus_ratio=0.5,
        fixed_reduction_secs=250.0,
        observed_effective_durations_s={"短货": 100.0, "中长货": 220.0, "超长货": 1800.0},
    )
    plans = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("海水厂", is_empty=True),
            Wave2BuildingSnapshot("海水提取厂", is_empty=True),  # 别名重复，应自动去重
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("建材厂", is_empty=False, occupied_slots=1, known_remaining_s=120.0),
            Wave2BuildingSnapshot("金属厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"木材": 100},
        daily_calibration=daily_cal,
        max_batch_seconds=300.0,
    )
    # 顺序：材料厂(未知第 1 槽估算 150s) -> 海水提取厂(3*100s = 300s) -> 金属厂(单件 1800s)
    # 建材厂(120 + 220 > 300) 自动跳过
    assert [p.building for p in plans] == ["材料厂", "海水提取厂", "金属厂"]
    assert plans[0].cycle_plan.probe_slot1_item == "加速未知货"
    assert plans[0].planned_total_s == 150.0
    assert plans[0].sort_bucket == 0
    assert len(plans[1].cycle_plan.steps) == 3
    assert plans[1].planned_total_s == 300.0
    assert [s.item for s in plans[2].cycle_plan.steps] == ["超长货"]
    assert plans[2].planned_total_s == 1800.0
    assert plans[2].sort_bucket == 2


def test_wave2_sort_bucket_enum_and_no_noop_cap_param() -> None:
    """PR #184 Standards #4 & #5: Wave2SortBucket IntEnum 导出与清理无操作参数 cap_total_under_min_batch。"""
    import inspect
    from enum import IntEnum

    from backend.engine.factory_wave2_planner import Wave2SortBucket

    assert issubclass(Wave2SortBucket, IntEnum)
    assert Wave2SortBucket.KNOWN_WITHIN_CAP == 0
    assert Wave2SortBucket.UNKNOWN_NO_REFERENCE == 1
    assert Wave2SortBucket.KNOWN_OVER_CAP == 2
    assert "cap_total_under_min_batch" not in inspect.signature(
        plan_empty_building_cycle
    ).parameters

    custom_recipes = {
        "原木": RecipeNode(item="原木", category="gatherable", gather_method="拾荒"),
        "短件": RecipeNode(
            item="短件",
            category="crafted",
            building_official="材料厂",
            duration_seconds=120,
            ingredients=(("原木", 1),),
            slot=1,
        ),
        "未知无参": RecipeNode(
            item="未知无参",
            category="crafted",
            building_official="金属厂",
            duration_seconds=None,
            ingredients=(("原木", 1),),
            slot=1,
        ),
        "长件": RecipeNode(
            item="长件",
            category="crafted",
            building_official="建材厂",
            duration_seconds=600,
            ingredients=(("原木", 1),),
            slot=1,
        ),
    }
    plans = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("金属厂", is_empty=True),
            Wave2BuildingSnapshot("建材厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"原木": 100},
        daily_known_durations_s={"短件": 120.0, "长件": 600.0},
        max_batch_seconds=300.0,
    )
    by_bldg = {p.building: p for p in plans}
    assert by_bldg["材料厂"].sort_bucket is Wave2SortBucket.KNOWN_WITHIN_CAP
    assert by_bldg["金属厂"].sort_bucket is Wave2SortBucket.UNKNOWN_NO_REFERENCE
    assert by_bldg["建材厂"].sort_bucket is Wave2SortBucket.KNOWN_OVER_CAP


def test_plan_wave2_preserves_greedy_deduction_causal_order_when_shared_raw_truncates_later_factory() -> None:
    """PR #184 Spec #6: 共享固定原料耗尽截短后选厂时，返回顺序必须与贪心扣料因果顺序完全一致（绝不事后重排倒挂）。"""
    # 反例：共享固定原料 原木=10
    # - 厂 A（材料厂）：每件 60s、耗 原木=2、缺口 4 件 -> 轮1 排 4 件（240s，耗 8 原木，剩 2 原木），环距 0
    # - 厂 B（建材厂）：每件 120s、耗 原木=2、缺口 5 件 -> 轮1 若先排会排 2 件（240s），环距 1 > 0
    # 贪心轮1 必先选厂 A（240s, dist=0），扣掉 8 原木后仅剩 2 原木；
    # 贪心轮2 厂 B 因余料仅剩 2 原木被截短为 1 件（120s）。
    # 若事后按 planned_total_s 重排，会把 120s 的厂 B 翻到 240s 的厂 A 之前，造成实机因果倒挂！
    custom_recipes = {
        "原木": RecipeNode(item="原木", category="gatherable", gather_method="拾荒"),
        "品A": RecipeNode(
            item="品A",
            category="crafted",
            building_official="材料厂",
            duration_seconds=60,
            ingredients=(("原木", 2),),
            slot=1,
        ),
        "品B": RecipeNode(
            item="品B",
            category="crafted",
            building_official="建材厂",
            duration_seconds=120,
            ingredients=(("原木", 2),),
            slot=1,
        ),
    }
    plans = plan_wave2_buildings(
        [
            Wave2BuildingSnapshot("材料厂", is_empty=True),
            Wave2BuildingSnapshot("建材厂", is_empty=True),
        ],
        recipes=custom_recipes,
        keep_stock=10,
        raw_inventory={"原木": 10, "品A": 6, "品B": 5},
        daily_known_durations_s={"品A": 60.0, "品B": 120.0},
        ring_order=["材料厂", "建材厂"],
        current_building="材料厂",
    )
    assert [p.building for p in plans] == ["材料厂", "建材厂"]
    assert len(plans[0].cycle_plan.steps) == 4
    assert plans[0].planned_total_s == 240.0
    assert len(plans[1].cycle_plan.steps) == 1
    assert plans[1].planned_total_s == 120.0


# ==================== 10. 第 3 档闲时补库精确有理数相对水位排序（ADR-0026 / Issue #188） ====================


def test_restock_relative_level_low_stock_tilt_and_tiebreak_at_equal_ratio() -> None:
    """低库存倾斜（含 3:1 底层阶位权重 + 下游 ds_need）：
    农作物厨房解锁 ["酒精", "面包"] -> 酒精权重 3、面包权重 1：
    - 酒精 target=50, w=3, ds_need=150（分母 50*3+150=300）
    - 面包 target=50, w=1, ds_need=0（分母 50*1=50）
    - 酒精=9/10/11 (3.0%/3.33%/3.67%) < 面包=2 (4.0%) -> 优先补酒精；
    - 酒精=12 (12/300=4.0%) == 面包=2 (2/50=4.0%) -> 同相对水位按 `ds_need > 0` 破平，酒精胜出补至 13；
    - 酒精=13 (13/300=4.33%) > 面包=2 (2/50=4.0%) -> 转选面包。
    """
    inv = _abundant_external_inventory()
    # 可可香氛需 鱼油x20 + 可可豆x4 + 酒精x4（25 件缺口 -> 100 酒精）；
    # 海藻酒需 海藻x6 + 酒精x1（50 件缺口 -> 50 酒精）；合计酒精 ds_need = 150
    inv["鱼油"] = 10_000
    inv["可可香氛"] = 25
    inv["海藻酒"] = 0
    inv["面包"] = 2

    unlocked = {
        "农作物厨房": ["酒精", "面包"],
        "日用品厂": ["可可香氛"],
        "海产厨房": ["海藻酒"],
    }

    for alcohol_stock in (9, 10, 11):
        step_inv = dict(inv, 酒精=alcohol_stock)
        dec = select_next_item_for_empty_building(
            "农作物厨房",
            recipes=DEFAULT_RECIPE_CATALOG,
            unlocked_items_by_building=unlocked,
            keep_stock=50,
            raw_inventory=step_inv,
        )
        assert dec is not None
        assert dec.item == "酒精"
        assert dec.priority_tier == "restock"
        assert dec.downstream_need == 150

    # 酒精=12 (12/300=4%) 与 面包=2 (2/50=4%) 精确有理数相对水位相等 -> ds_need > 0 破平，仍选酒精
    dec_tie = select_next_item_for_empty_building(
        "农作物厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=dict(inv, 酒精=12),
    )
    assert dec_tie is not None
    assert dec_tie.item == "酒精"
    assert dec_tie.downstream_need == 150

    # 酒精=13 (13/300=4.33%) > 面包=2 (2/50=4.0%) -> 严格转选面包
    dec_switch = select_next_item_for_empty_building(
        "农作物厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=dict(inv, 酒精=13),
    )
    assert dec_switch is not None
    assert dec_switch.item == "面包"
    assert dec_switch.priority_tier == "restock"
    assert dec_switch.downstream_need == 0

    # 单次多槽排产闭环：5 槽（每件 60s 共 300s）精准先补 4 件酒精 (9->13) 再第 5 槽切换面包
    cycle = plan_empty_building_cycle(
        "农作物厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=dict(inv, 酒精=9),
        daily_known_durations_s={"酒精": 60.0, "面包": 60.0},
        min_batch_seconds=300.0,
    )
    assert [s.item for s in cycle.steps] == ["酒精", "酒精", "酒精", "酒精", "面包"]


def test_restock_relative_level_high_stock_upstream_never_starves_low_stock_items() -> None:
    """高库存不饿死：农作物厨房酒精=45 (target=50, ds_need=62) 时，优先补 0 库存爆米花/仰望星空与 1 库存面包。"""
    inv = _abundant_external_inventory()
    # 海藻酒缺 50 -> 50 酒精；可可香氛缺 3 (47/50) -> 12 酒精；合计酒精 ds_need = 62 (分母 112)
    inv["鱼油"] = 10_000
    inv["粗纸"] = 10_000
    inv["烤鱼"] = 10_000
    inv["海藻酒"] = 0
    inv["可可香氛"] = 47
    inv["酒精"] = 45
    inv["面包"] = 1
    inv["爆米花"] = 0
    inv["仰望星空"] = 0

    unlocked = {
        "农作物厨房": ["酒精", "面包", "爆米花", "仰望星空"],
        "海产厨房": ["海藻酒"],
        "日用品厂": ["可可香氛"],
    }

    in_prog: dict[str, int] = {}
    picked: list[str] = []
    for _ in range(3):
        dec = select_next_item_for_empty_building(
            "农作物厨房",
            recipes=DEFAULT_RECIPE_CATALOG,
            unlocked_items_by_building=unlocked,
            keep_stock=50,
            raw_inventory=inv,
            in_progress_by_item=in_prog,
        )
        assert dec is not None
        assert dec.priority_tier == "restock"
        picked.append(dec.item)
        in_prog[dec.item] = in_prog.get(dec.item, 0) + 1

    # 前 2 步必先补完 0 库存的 仰望星空 与 爆米花，第 3 步选 1 库存且 depth=0 的 面包，绝不死磕 45 件酒精
    assert set(picked[:2]) == {"爆米花", "仰望星空"}
    assert picked[2] == "面包"
    assert "酒精" not in picked


def test_restock_relative_level_low_depth_never_starves_high_depth() -> None:
    """低 depth 不饿死高 depth：家具作坊吊床/桌子/躺椅 (depth=1, 20/50) 与 橱柜 (depth=3, 1/50) -> 优先选橱柜。"""
    depths = compute_crafted_depths(DEFAULT_RECIPE_CATALOG)
    assert depths["吊床"] == 1
    assert depths["桌子"] == 1
    assert depths["躺椅"] == 1
    assert depths["橱柜"] == 3

    inv = _abundant_external_inventory()
    inv.update(
        {
            "布匹": 500,
            "长绳": 500,
            "木板": 500,
            "鱼油": 500,
            "螺丝": 500,
            "吊床": 20,
            "桌子": 20,
            "躺椅": 20,
            "橱柜": 1,
        }
    )
    unlocked = {"家具作坊": ["吊床", "桌子", "躺椅", "橱柜"]}

    dec = select_next_item_for_empty_building(
        "家具作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        raw_inventory=inv,
    )
    assert dec is not None
    assert dec.item == "橱柜"
    assert dec.priority_tier == "restock"
    assert dec.depth == 3


def test_restock_equal_relative_level_tiebreak_order() -> None:
    """同加权相对水位破平顺序：ds_need > 0 -> current_total 升序 -> depth 升序 -> 槽位顺序。"""
    base_raw = RecipeNode(item="木材", category="gatherable", gather_method="拾荒")
    ext_mid = RecipeNode(
        item="上游件",
        category="crafted",
        building_official="金属厂",
        ingredients=(("木材", 1),),
        slot=0,
    )

    # 1) ds_need > 0 优先于 current_total / depth / slot
    # 品B (slot=0, w=3): cur=3, target=50, ds_need=0   -> 3/150 = 1/50 (depth=0, slot=0, ds_need==0)
    # 品A (slot=2, w=1): cur=4, target=50, ds_need=150 -> 4/200 = 1/50 (depth=1, slot=2, ds_need>0)
    recipes_ds = {
        "木材": base_raw,
        "上游件": ext_mid,
        "品A": RecipeNode(
            item="品A",
            category="crafted",
            building_official="材料厂",
            ingredients=(("上游件", 1),),
            slot=2,
            stock_cap=50,
        ),
        "品B": RecipeNode(
            item="品B",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
            slot=0,
            stock_cap=50,
        ),
        "下游消耗A": RecipeNode(
            item="下游消耗A",
            category="crafted",
            building_official="建材厂",
            ingredients=(("品A", 3),),
            slot=0,
            stock_cap=50,
        ),
    }
    dec1 = select_next_item_for_empty_building(
        "材料厂",
        recipes=recipes_ds,
        unlocked_items_by_building={"材料厂": ["品A", "品B"], "建材厂": ["下游消耗A"]},
        keep_stock=50,
        raw_inventory={"木材": 500, "上游件": 500, "品A": 4, "品B": 3, "下游消耗A": 0},
    )
    assert dec1 is not None
    assert dec1.item == "品A"
    assert dec1.downstream_need == 150

    # 2) 同相对水位且同 ds_need > 0 标志时：current_total 升序优先于 depth / slot
    # (a) 双方均 ds_need == 0：
    # 品D (slot=0, w=3, target=25 -> 分母 75): cur=3 -> 3/75 = 1/25 (depth=0, slot=0)
    # 品C (slot=3, w=1, target=25 -> 分母 25): cur=1 -> 1/25        (depth=1, slot=3)
    recipes_cur = {
        "木材": base_raw,
        "上游件": ext_mid,
        "品C": RecipeNode(
            item="品C",
            category="crafted",
            building_official="材料厂",
            ingredients=(("上游件", 1),),
            slot=3,
            stock_cap=25,
        ),
        "品D": RecipeNode(
            item="品D",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
            slot=0,
            stock_cap=25,
        ),
    }
    dec2a = select_next_item_for_empty_building(
        "材料厂",
        recipes=recipes_cur,
        unlocked_items_by_building={"材料厂": ["品C", "品D"]},
        keep_stock=50,
        raw_inventory={"木材": 500, "上游件": 500, "品C": 1, "品D": 3},
    )
    assert dec2a is not None
    assert dec2a.item == "品C"

    # (b) 双方均 ds_need > 0：
    # 品D (slot=0, w=3, target=25, ds_need=25 -> 分母 100): cur=2 -> 2/100 = 1/50
    # 品C (slot=3, w=1, target=25, ds_need=25 -> 分母 50):  cur=1 -> 1/50
    recipes_cur_ds = dict(
        recipes_cur,
        下游消耗C=RecipeNode(
            item="下游消耗C",
            category="crafted",
            building_official="建材厂",
            ingredients=(("品C", 1),),
            slot=0,
            stock_cap=25,
        ),
        下游消耗D=RecipeNode(
            item="下游消耗D",
            category="crafted",
            building_official="建材厂",
            ingredients=(("品D", 1),),
            slot=1,
            stock_cap=25,
        ),
    )
    dec2b = select_next_item_for_empty_building(
        "材料厂",
        recipes=recipes_cur_ds,
        unlocked_items_by_building={
            "材料厂": ["品C", "品D"],
            "建材厂": ["下游消耗C", "下游消耗D"],
        },
        keep_stock=50,
        raw_inventory={
            "木材": 500,
            "上游件": 500,
            "品C": 1,
            "品D": 2,
            "下游消耗C": 0,
            "下游消耗D": 0,
        },
    )
    assert dec2b is not None
    assert dec2b.item == "品C"
    assert dec2b.downstream_need == 25

    # 3) 同相对水位、同 ds_need 标志、同 current_total 时：depth 升序优先于 slot
    # 品F (slot=0, w=3, target=15 -> 分母 45, cur=5, depth=1)
    # 品E (slot=5, w=1, target=45 -> 分母 45, cur=5, depth=0) -> depth 升序，品E 胜出
    recipes_depth = {
        "木材": base_raw,
        "上游件": ext_mid,
        "品E": RecipeNode(
            item="品E",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
            slot=5,
            stock_cap=45,
        ),
        "品F": RecipeNode(
            item="品F",
            category="crafted",
            building_official="材料厂",
            ingredients=(("上游件", 1),),
            slot=0,
            stock_cap=15,
        ),
    }
    dec3 = select_next_item_for_empty_building(
        "材料厂",
        recipes=recipes_depth,
        unlocked_items_by_building={"材料厂": ["品E", "品F"]},
        keep_stock=50,
        raw_inventory={"木材": 500, "上游件": 500, "品E": 5, "品F": 5},
    )
    assert dec3 is not None
    assert dec3.item == "品E"
    assert dec3.depth == 0

    # 4) 同相对水位、同 ds_need 标志、同 current_total、同 depth、同缺口时：槽位 slot 升序优先
    # 双方均 cur=0 (relative_level 均为 0), target=50, depth=0 -> slot=1 (品Z) 胜过 slot=2 (品A)
    recipes_slot = {
        "木材": base_raw,
        "品Z": RecipeNode(
            item="品Z",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
            slot=1,
            stock_cap=50,
        ),
        "品A": RecipeNode(
            item="品A",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
            slot=2,
            stock_cap=50,
        ),
    }
    dec4 = select_next_item_for_empty_building(
        "材料厂",
        recipes=recipes_slot,
        unlocked_items_by_building={"材料厂": ["品Z", "品A"]},
        keep_stock=50,
        raw_inventory={"木材": 500, "品Z": 0, "品A": 0},
    )
    assert dec4 is not None
    assert dec4.item == "品Z"
    assert dec4.slot == 1


def test_restock_tier_weights_linear_3_to_1_and_instant_exclusion() -> None:
    """3:1 底层阶位权重：线性递减、单品返回 1、已知秒产剥离后权重自动顺延给下一批非秒产。"""
    assert DEFAULT_RESTOCK_BOTTOM_TIER_WEIGHT == Fraction(3, 1)
    assert DEFAULT_RESTOCK_TOP_TIER_WEIGHT == Fraction(1, 1)

    bldg_items = [
        (name, DEFAULT_RECIPE_CATALOG[name])
        for name in ("琉璃瓦", "木板", "墙纸", "电线", "防风门窗")
    ]
    # 无秒产时 5 项按 unlock_level 顺序：木板(1)->3, 墙纸(2)->5/2, 电线(3)->2, 防风门窗(4)->3/2, 琉璃瓦(9)->1
    w_all = compute_building_restock_tier_weights(bldg_items)
    assert w_all == {
        "木板": Fraction(3, 1),
        "墙纸": Fraction(5, 2),
        "电线": Fraction(2, 1),
        "防风门窗": Fraction(3, 2),
        "琉璃瓦": Fraction(1, 1),
    }

    # 木板与墙纸变秒产后：剥离秒产，剩余 3 项自动顺延 -> 电线=3, 防风门窗=2, 琉璃瓦=1
    w_after_instant = compute_building_restock_tier_weights(
        bldg_items,
        permanent_instant_items={"木板", "墙纸"},
    )
    assert w_after_instant == {
        "电线": Fraction(3, 1),
        "防风门窗": Fraction(2, 1),
        "琉璃瓦": Fraction(1, 1),
    }

    # 仅剩 1 个非秒产时权重为 1
    w_single = compute_building_restock_tier_weights(
        bldg_items,
        permanent_instant_items={"木板", "墙纸", "电线", "防风门窗"},
    )
    assert w_single == {"琉璃瓦": Fraction(1, 1)}


def test_restock_bottom_tier_tilt_for_terminal_building_and_never_starves_top() -> None:
    """无下游终极成品厂（服装作坊）：底层 3:1 倾斜优先拉厚、高库存底层绝不饿死顶层、底层满仓后切顶层。"""
    inv = _abundant_external_inventory()
    inv.update(
        {
            "布匹": 500,
            "长绳": 500,
            "鱼皮": 500,
            "鱼肠线": 500,
            "胶水": 500,
            "防水漆": 500,
            "橡胶圈": 500,
            "阻燃剂": 500,
            "救生衣": 5,
            "鱼皮风衣": 5,
            "防化服": 5,
        }
    )
    unlocked = {"服装作坊": ["救生衣", "鱼皮风衣", "防化服"]}

    # 3 项非秒产权重：救生衣=3 (分母 90), 鱼皮风衣=2 (分母 60), 防化服=1 (分母 30)
    # 1) 均为 5 件时：救生衣 5/90 < 鱼皮风衣 5/60 < 防化服 5/30 -> 优先救生衣
    dec1 = select_next_item_for_empty_building(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=inv,
    )
    assert dec1 is not None
    assert dec1.item == "救生衣"

    # 2) 救生衣拉到 16 (16/90=0.178) > 鱼皮风衣 10 (10/60=0.167) -> 轮到中层鱼皮风衣
    dec2 = select_next_item_for_empty_building(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=dict(inv, 救生衣=16, 鱼皮风衣=10, 防化服=6),
    )
    assert dec2 is not None
    assert dec2.item == "鱼皮风衣"

    # 3) 救生衣=24 (24/90=0.267), 鱼皮风衣=16 (16/60=0.267), 防化服=5 (5/30=0.167) -> 绝不饿死顶层防化服
    dec3 = select_next_item_for_empty_building(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=dict(inv, 救生衣=24, 鱼皮风衣=16, 防化服=5),
    )
    assert dec3 is not None
    assert dec3.item == "防化服"

    # 4) 底层救生衣满 30 封顶后，继续补齐鱼皮风衣与防化服（统一上限仍为 30）
    dec4 = select_next_item_for_empty_building(
        "服装作坊",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=dict(inv, 救生衣=30, 鱼皮风衣=30, 防化服=29),
    )
    assert dec4 is not None
    assert dec4.item == "防化服"


def test_restock_tier_weight_combined_with_downstream_need_and_instant_rollover() -> None:
    """建材厂实景：木板与墙纸已为秒产，电线顺延拿满 3 倍权重并叠加下游 ds_need，优先于防风门窗与琉璃瓦。"""
    inv = _abundant_external_inventory()
    inv.update(
        {
            "木板": 30,
            "墙纸": 30,
            "粗铁": 500,
            "铜锭": 500,
            "银锭": 500,
            "黏土": 500,
            "防水漆": 500,
            "颜料": 500,
            "螺丝": 500,
            "胶水": 500,
            "电线": 11,
            "防风门窗": 6,
            "琉璃瓦": 6,
            "吊灯": 0,  # 家具作坊吊灯缺 30 件，依赖电线 -> 为电线产生 ds_need = 30
        }
    )
    unlocked = {
        "建材厂": ["木板", "墙纸", "电线", "防风门窗", "琉璃瓦"],
        "家具作坊": ["吊灯"],
    }
    instants = {"木板", "墙纸"}

    # 电线顺延为第 1 非秒产 (w=3)，叠加吊灯 ds_need=30 -> 分母 30*3+30=120，11/120=9.17% < 防风门窗 6/60=10%
    dec = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=inv,
        permanent_instant_items=instants,
    )
    assert dec is not None
    assert dec.item == "电线"
    assert dec.downstream_need > 0

    # 当下游吊灯满仓 (ds_need=0) 且电线囤到 15 (15/90=1/6) vs 防风门窗=6 (6/60=1/10) -> 切回防风门窗
    dec_after_ds_full = select_next_item_for_empty_building(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=30,
        raw_inventory=dict(inv, 吊灯=30, 电线=15, 防风门窗=6, 琉璃瓦=6),
        permanent_instant_items=instants,
    )
    assert dec_after_ds_full is not None
    assert dec_after_ds_full.item == "防风门窗"


def test_order_and_fresh_water_tiers_unaffected_by_lower_relative_restock_level() -> None:
    """第 1 档订单刚性缺口与第 2 档淡水优先水位严格高于第 3 档 0% 相对水位闲时补库。"""
    inv = _abundant_external_inventory()
    inv.update({"淡水": 35, "海藻泥": 0, "黏土": 40})
    unlocked = {"海水提取厂": ["淡水", "海藻泥", "黏土"]}

    # 1. 第 1 档模块需求表（黏土=40/50=80%，需求 41 -> 净需 1）严格压过第 2 档淡水 (35/40) 与第 3 档海藻泥 (0/50=0%)
    dec_order = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=40,
        demand_produce_enabled=True,
        raw_inventory=inv,
        demand_rows=(_demand_row("island.cargo:berth_1", {"黏土": 41}, rank=0),),
    )
    assert dec_order is not None
    assert dec_order.item == "黏土"
    assert dec_order.priority_tier == "order"

    # 2. 无订单时，第 2 档淡水优先水位 (35/40) 严格压过第 3 档 0% 相对水位海藻泥 (0/50)
    dec_fw = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=40,
        demand_produce_enabled=True,
        raw_inventory=inv,
    )
    assert dec_fw is not None
    assert dec_fw.item == "淡水"
    assert dec_fw.priority_tier == "fresh_water"

    # 3. 淡水达标 (40 >= 40) 后落入第 3 档，严格选中 0% 相对水位的海藻泥
    dec_restock = select_next_item_for_empty_building(
        "海水提取厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        keep_stock=50,
        fresh_water_stock=40,
        demand_produce_enabled=True,
        raw_inventory=dict(inv, 淡水=40),
    )
    assert dec_restock is not None
    assert dec_restock.item == "海藻泥"
    assert dec_restock.priority_tier == "restock"


# ==================== 11. ADR-0027 / Issue #204 按表礼让与空厂秒产豁免 ====================


def test_demand_table_priority_yielding_for_low_priority_and_restock_excludes_raw_materials() -> None:
    """非秒产低优排产与闲时补库命中更高优禁耗品（制作材料与农作物）时主动礼让；基础原料与同/更高优正常放行。"""
    inv = _abundant_external_inventory()
    inv.update({"淡水": 50, "木板": 50, "防水漆": 50, "橡胶": 50, "小麦": 50, "小麦种子": 50})

    # 1. 高优（trade, rank=0）需要 粗铁（上游制作材料含 淡水，基础原料含 废金属）
    #    低优（resident, rank=1）需要 铜锭（消耗 淡水 + 废金属 + 玻璃）
    table = ModuleDemandTable()
    table.set_demands("island.cargo:berth_1", {"粗铁": 2}, demand_source="trade")
    table.set_demands("island.resident:orders", {"铜锭": 2}, demand_source="resident")
    rows = table.active_rows(demand_priority=["trade", "resident"])

    # 金属厂：库存 粗铁=2（高优已凑齐，但高优仍在表内未清表），仅剩低优 铜锭 净需 2 ->
    # 铜锭消耗高优上游制作材料「淡水」-> 命中禁耗品礼让跳过！
    dec_yield_low = select_next_item_for_empty_building(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"金属厂": ["铜锭"]},
        keep_stock=50,
        raw_inventory=dict(inv, 粗铁=2, 铜锭=0),
        demand_rows=rows,
    )
    assert dec_yield_low is None

    # 若高优（rank=0）直接也需要 铜锭（或同优 rank=0）-> 允许正常消耗淡水排产铜锭！
    rows_same_prio = (
        _demand_row("island.cargo:berth_1", {"淡水": 10}, rank=0, demand_source="trade"),
        _demand_row("island.cargo:berth_2", {"铜锭": 2}, rank=0, demand_source="trade"),
    )
    dec_same_prio = select_next_item_for_empty_building(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"金属厂": ["铜锭"]},
        keep_stock=0,
        raw_inventory=dict(inv, 铜锭=0),
        demand_rows=rows_same_prio,
    )
    assert dec_same_prio is not None
    assert dec_same_prio.item == "铜锭"
    assert dec_same_prio.order_priority_rank == 0

    # 2. 闲时补库命中高优农作物（高优需要 面包 -> 递归展开禁耗农作物 小麦），
    #    低优或闲时补库若消耗 小麦 则礼让跳过；仅消耗 7 类基础原料（如 碎布/木材）的闲时补库不受阻断！
    rows_crop = (_demand_row("island.cargo:berth_1", {"面包": 2}, rank=0, demand_source="trade"),)
    assert "小麦" in compute_restock_forbidden_items(rows_crop)
    assert "木材" not in compute_restock_forbidden_items(rows_crop)
    assert "碎布" not in compute_restock_forbidden_items(rows_crop)

    dec_crop_yield = select_next_item_for_empty_building(
        "农作物厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"农作物厨房": ["面包"]},
        keep_stock=50,
        raw_inventory=dict(inv, 面包=2),  # 高优 2 件已满足，仅剩闲时补库缺口
        demand_rows=rows_crop,
    )
    # 闲时补库造面包需要消耗高优禁耗农作物 小麦 -> 主动礼让跳过！
    assert dec_crop_yield is None

    # 高优直接登记基础原料 碎布/木材：非秒产低优与闲时补库消耗 碎布/木材 仍正常放行（严格排除 7 类基础原料）
    rows_raw_only = (
        _demand_row("island.cargo:berth_1", {"碎布": 500, "木材": 500}, rank=0, demand_source="trade"),
    )
    dec_raw_ok = select_next_item_for_empty_building(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"材料厂": ["布匹"]},
        keep_stock=20,
        raw_inventory=dict(inv, 布匹=0),
        demand_rows=rows_raw_only,
    )
    assert dec_raw_ok is not None
    assert dec_raw_ok.item == "布匹"
    assert dec_raw_ok.priority_tier == "restock"


def test_empty_building_instant_topup_strictly_exempt_from_demand_table_yielding() -> None:
    """空厂秒产原地补满水位严格豁免按表礼让，即使高优需求表正需要其上游制作材料或农作物也直接补满。"""
    inv = _abundant_external_inventory()
    inv.update({"淡水": 40, "粗铁": 2, "小麦": 50, "面包": 1})

    # 高优需求表需要 淡水（粗铁的制作原料）与 小麦（面包的农作物原料）
    high_rows = (
        _demand_row("island.cargo:berth_1", {"淡水": 20, "小麦": 20}, rank=0, demand_source="trade"),
    )

    # 1. 金属厂为空厂，粗铁为已知秒产 -> 严格豁免礼让，直接消耗淡水将粗铁原地补满至水位 10（净补 8 件）！
    metal_actions = plan_empty_building_instant_topups(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"粗铁": 10},
        raw_inventory=inv,
        permanent_instant_items={"粗铁"},
        unlocked_items_by_building={"金属厂": ["粗铁"]},
        is_building_empty=True,
        demand_rows=high_rows,
    )
    assert [(a.item, a.quantity) for a in metal_actions] == [("粗铁", 8)]

    # 2. 农作物厨房为空厂，面包为已知秒产 -> 严格豁免礼让，直接消耗小麦将面包原地补满至水位 5（净补 4 件）！
    kitchen_actions = plan_empty_building_instant_topups(
        "农作物厨房",
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"面包": 5},
        raw_inventory=inv,
        permanent_instant_items={"面包"},
        unlocked_items_by_building={"农作物厨房": ["面包"]},
        is_building_empty=True,
        demand_rows=high_rows,
    )
    assert [(a.item, a.quantity) for a in kitchen_actions] == [("面包", 4)]

    # 3. 对照：若金属厂非秒产（粗铁不在 permanent_instant_items），闲时补库严格受按表礼让阻断！
    dec_non_instant = select_next_item_for_empty_building(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"金属厂": ["粗铁"]},
        keep_stock=10,
        raw_inventory=inv,
        demand_rows=high_rows,
    )
    assert dec_non_instant is None


def test_cycle_stepwise_priority_demotion_yields_once_high_priority_satisfied() -> None:
    """逐步排产同品多优先级降级：高优 2 件铜锭先允许消耗淡水入队，高优覆盖后低优剩余 3 件自动礼让淡水！"""
    inv = _abundant_external_inventory()
    inv.update({"淡水": 100, "铜锭": 0})
    # 高优(rank=0) 同时需要 铜锭×2 与 淡水×10；低优(rank=1) 也需要 铜锭×3
    rows = (
        _demand_row("island.cargo:berth_1", {"铜锭": 2, "淡水": 10}, rank=0, demand_source="trade"),
        _demand_row("island.resident:orders", {"铜锭": 3}, rank=1, demand_source="resident"),
    )
    plan = plan_empty_building_cycle(
        "金属厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"金属厂": ["铜锭"]},
        keep_stock=0,
        raw_inventory=inv,
        demand_rows=rows,
        daily_known_durations_s={"铜锭": 50.0},
    )
    # 前 2 件归属高优(rank=0) 允许消耗淡水正常入队；第 3 件起归属低优(rank=1) 命中高优禁耗品「淡水」自动礼让停手！
    assert [s.item for s in plan.steps] == ["铜锭", "铜锭"]
    assert plan.projected_in_progress["铜锭"] == 2
    assert plan.stop_reason == "no_more_candidates"





