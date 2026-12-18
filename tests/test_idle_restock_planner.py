"""子工单 #117 公开接缝测试：纯领域闲时全厂拓扑多轮补库规划器（ADR-0015）。"""

from __future__ import annotations

from typing import Any

from backend.engine.idle_restock_planner import (
    DEFAULT_IDLE_RESTOCK_MAX_ROUNDS,
    EXCLUDED_IDLE_RESTOCK_BUILDINGS,
    IdleRestockAction,
    compute_cascade_demands,
    compute_crafted_depths,
    find_active_instant_downstream_consumers,
    plan_idle_restock_round,
    resolve_idle_restock_targets,
    simulate_idle_restock_plan,
)
from backend.engine.recipe_dag import (
    CANONICAL_ARSENAL_ITEMS,
    CANONICAL_CROP_ORDER,
    CANONICAL_SEED_ITEMS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    normalize_factory_to_official,
)
from backend.engine.scheduling_projector import SchedulingProjection, project_scheduling_config
from backend.schema.assets import load_static_asset_bundle


def _make_projection(**factory_overrides: Any) -> SchedulingProjection:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]
    for key, val in factory_overrides.items():
        cfg["island"]["factory"][key] = val
    return project_scheduling_config(cfg)


def _abundant_external_inventory(amount: int = 1_000_000) -> dict[str, int]:
    inv: dict[str, int] = {raw: amount for raw in GATHERABLE_RAW_MATERIALS}
    for crop in CANONICAL_CROP_ORDER:
        inv[crop] = amount
    inv["绿洲原种"] = amount
    return inv


def _flatten_batch_actions(plan_batches: tuple[Any, ...]) -> list[IdleRestockAction]:
    return [action for batch in plan_batches for action in batch.actions]


def test_crafted_depths_cover_six_layers_and_respect_three_same_building_dependencies() -> None:
    depths = compute_crafted_depths(DEFAULT_RECIPE_CATALOG)

    # 仅统计 crafted 节点，不纳入基础原料、农作物与绿洲原种
    assert "木材" not in depths
    assert "小麦" not in depths
    assert "绿洲原种" not in depths
    assert set(depths.values()) == {0, 1, 2, 3, 4, 5}

    # 代表性 0 -> 5 依赖链：淡水(0) -> 铜锭(1) -> 电线(2) -> 酸液(3) -> 电路板(4) -> 收音机(5)
    assert depths["淡水"] == 0
    assert depths["铜锭"] == 1
    assert depths["电线"] == 2
    assert depths["酸液"] == 3
    assert depths["电路板"] == 4
    assert depths["收音机"] == 5

    # 酒精仅依赖农作物小麦 + 基础原料，因此 crafted 深度为 0
    assert depths["酒精"] == 0
    assert depths["木板"] == 0

    # 3 组同厂依赖均满足上游深度严格小于下游深度
    assert depths["淡水"] < depths["溴素"]
    assert depths["酒精"] < depths["蔬菜鸡尾酒"]
    assert depths["木板"] < depths["防水地板"]
    assert depths["溴素"] == 4
    assert depths["蔬菜鸡尾酒"] == 1
    assert depths["防水地板"] == 2


def test_same_building_dependencies_order_in_actions_and_minimize_revisits_in_batches() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "金属厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "家具作坊",
            "药品厂",
            "玩具厂",
            "饰品厂",
        ],
        keepStock=10,
    )
    inv = _abundant_external_inventory()
    # 预置阻燃剂，让溴素可在海水提取厂单次进厂顺路完成；防水漆未预置，需材料厂先产出后再回建材厂
    inv["阻燃剂"] = 10
    unlocked = {
        "海水提取厂": {"淡水", "溴素"},
        "农作物厨房": {"酒精", "蔬菜鸡尾酒"},
        "建材厂": {"木板", "防水地板"},
        "切鱼厂": {"鱼油"},
        "材料厂": {"防水漆"},
    }
    instant = {"淡水", "溴素", "酒精", "蔬菜鸡尾酒", "木板", "防水地板", "鱼油", "防水漆"}

    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={},
        instant_items=instant,
        unlocked_items_by_building=unlocked,
        building_visit_order=["农作物厨房", "切鱼厂", "建材厂", "海水提取厂", "材料厂"],
    )

    action_pos = {a.item: i for i, a in enumerate(plan.actions)}
    assert action_pos["酒精"] < action_pos["蔬菜鸡尾酒"]
    assert action_pos["木板"] < action_pos["防水地板"]
    assert action_pos["鱼油"] < action_pos["防水漆"] < action_pos["防水地板"]
    assert action_pos["淡水"] < action_pos["溴素"]

    batch_flat = _flatten_batch_actions(plan.building_batches)
    assert len(batch_flat) == len(plan.actions)
    batch_pos = {a.item: i for i, a in enumerate(batch_flat)}
    assert batch_pos["酒精"] < batch_pos["蔬菜鸡尾酒"]
    assert batch_pos["木板"] < batch_pos["防水地板"]
    assert batch_pos["鱼油"] < batch_pos["防水漆"] < batch_pos["防水地板"]
    assert batch_pos["淡水"] < batch_pos["溴素"]

    # 农作物厨房（酒精 -> 蔬菜鸡尾酒）与海水提取厂（淡水 -> 溴素，阻燃剂已在库）均一次进厂顺路完成
    crop_kitchen_batches = [b for b in plan.building_batches if b.building == "农作物厨房"]
    assert len(crop_kitchen_batches) == 1
    assert [a.item for a in crop_kitchen_batches[0].actions] == ["酒精", "蔬菜鸡尾酒"]

    seawater_batches = [b for b in plan.building_batches if b.building == "海水提取厂"]
    assert len(seawater_batches) == 1
    assert [a.item for a in seawater_batches[0].actions] == ["淡水", "溴素"]


def test_seed_and_arsenal_factories_are_excluded_even_when_removed_from_disabled_factories() -> None:
    assert EXCLUDED_IDLE_RESTOCK_BUILDINGS == frozenset({"选种厂", "兵工厂"})

    projection = _make_projection(disabledFactories=[], keepStock=50)
    targets = resolve_idle_restock_targets(projection, DEFAULT_RECIPE_CATALOG)

    for seed in CANONICAL_SEED_ITEMS:
        assert seed not in targets
    for arsenal in CANONICAL_ARSENAL_ITEMS:
        assert arsenal not in targets

    assert "淡水" in targets
    assert "粗铁" in targets
    assert "珍珠手环" in targets

    sim = simulate_idle_restock_plan(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items=set(DEFAULT_RECIPE_CATALOG.keys()),
        max_rounds=2,
    )
    for seed in CANONICAL_SEED_ITEMS:
        assert seed not in sim.total_crafted_by_item
    for arsenal in CANONICAL_ARSENAL_ITEMS:
        assert arsenal not in sim.total_crafted_by_item


def test_disabled_buildings_building_levels_and_observed_unlocked_items_filter_targets() -> None:
    projection = _make_projection(disabledFactories=["种子厂", "军工厂", "金属厂"], keepStock=40)

    targets = resolve_idle_restock_targets(
        projection,
        DEFAULT_RECIPE_CATALOG,
        building_levels={"海水厂": 2, "建材厂": 1},
        unlocked_items_by_building={"材料厂": {"布匹", "长绳"}},
    )

    assert "粗铁" not in targets
    assert "铜锭" not in targets

    assert targets["淡水"] == 40
    assert targets["海藻泥"] == 40
    assert "黏土" not in targets
    assert "溴素" not in targets

    assert targets["木板"] == 40
    assert "墙纸" not in targets

    assert targets["布匹"] == 40
    assert targets["长绳"] == 40
    assert "粗纸" not in targets


def test_cascade_demands_accumulate_upstream_needs_and_allow_prestock_within_stock_cap() -> None:
    targets_50 = {"淡水": 50, "粗铁": 50, "铜锭": 50}
    demands_a = compute_cascade_demands(
        DEFAULT_RECIPE_CATALOG,
        targets=targets_50,
        inventory={"淡水": 50, "粗铁": 40, "铜锭": 45},
        in_progress={"粗铁": 5},
    )
    assert demands_a["粗铁"].self_gap == 5
    assert demands_a["铜锭"].self_gap == 5
    assert demands_a["淡水"].self_gap == 0
    assert demands_a["淡水"].downstream_need == 55
    assert demands_a["淡水"].total_need == 55
    assert demands_a["淡水"].headroom == 0

    # keepStock=30 且木板当前库存恰好 30（self_gap=0），但 stockCap=50 且下游桌子需要 60 木板 -> 允许在 30..50 备料
    targets_30 = {"木板": 30, "桌子": 30}
    demands_b = compute_cascade_demands(
        DEFAULT_RECIPE_CATALOG,
        targets=targets_30,
        inventory={"木板": 30, "桌子": 0},
        in_progress={},
    )
    assert demands_b["木板"].self_gap == 0
    assert demands_b["木板"].downstream_need == 60
    assert demands_b["木板"].total_need == 60
    assert demands_b["木板"].headroom == 20


def test_multi_round_interleaving_fills_secondary_and_downstream_to_50_under_stock_cap_50() -> None:
    # 躺椅(木板*2 + 布匹*2) 与 桌子(木板*2 + 鱼油*2) 共需 200 木板（远超 stockCap=50）+ 最终留存 50 = 250 木板
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "金属厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "海水厂",
            "食品厂B",
            "药品厂",
            "玩具厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    unlocked = {
        "建材厂": {"木板"},
        "材料厂": {"布匹"},
        "切鱼厂": {"鱼油"},
        "家具作坊": {"躺椅", "桌子"},
    }
    instant = {"木板", "布匹", "鱼油", "躺椅", "桌子"}

    sim = simulate_idle_restock_plan(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items=instant,
        unlocked_items_by_building=unlocked,
        max_rounds=DEFAULT_IDLE_RESTOCK_MAX_ROUNDS,
    )

    assert sim.stop_reason == "all_targets_satisfied"
    assert sim.rounds_executed == 5
    assert sim.remaining_unmet_targets == {}
    assert sim.total_crafted_by_item["木板"] == 250
    assert sim.total_crafted_by_item["躺椅"] == 50
    assert sim.total_crafted_by_item["桌子"] == 50

    for item in ("木板", "布匹", "鱼油", "躺椅", "桌子"):
        assert sim.final_inventory[item] == 50

    # 每圈结束后任何制作材料库存绝不超过原生上限 50
    for round_plan in sim.rounds:
        for item in ("木板", "布匹", "鱼油", "躺椅", "桌子"):
            assert round_plan.projected_inventory.get(item, 0) <= 50


def test_prestock_within_stock_cap_converges_cleanly_back_to_keep_stock_30() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=30,
    )
    inv = _abundant_external_inventory()
    inv["淡水"] = 30  # self_gap == 0，但 stock_cap == 50 有 20 备料空间
    inv["粗铁"] = 0

    sim = simulate_idle_restock_plan(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={},
        instant_items={"淡水", "粗铁"},
        unlocked_items_by_building={"海水提取厂": {"淡水"}, "金属厂": {"粗铁"}},
        max_rounds=6,
    )

    # 第 1 圈淡水应利用 30 -> 50 的 headroom 先补 20 件供粗铁消费
    first_round_actions = {a.item: a.quantity for a in sim.rounds[0].actions}
    assert first_round_actions["淡水"] == 20
    assert first_round_actions["粗铁"] == 12  # 50 // 4 = 12

    assert sim.stop_reason == "all_targets_satisfied"
    assert sim.final_inventory["淡水"] == 30
    assert sim.final_inventory["粗铁"] == 30


def test_non_instant_slot_contention_prioritizes_downstream_bottlenecks_then_low_stock_leaves() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "金属厂",
            "海产厨房",
            "服装作坊",
            "海水厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    # 材料厂 5 个深度 0 物品全部非秒产，争夺 6 个空槽；日用品厂的晾衣架(需长绳)与卷纸(需粗纸)构成下游需求
    unlocked = {
        "材料厂": {"布匹", "长绳", "粗纸", "隔热棉", "颜料"},
        "日用品厂": {"晾衣架", "卷纸"},
    }
    inv = _abundant_external_inventory()
    inv.update(
        {
            "长绳": 48,  # self_gap=2，下游晾衣架缺 30 -> downstream=30（第一瓶颈）
            "粗纸": 49,  # self_gap=1，下游卷纸缺 10 -> downstream=10（第二瓶颈）
            "隔热棉": 5,  # 无下游，低库存末端品（次优先）
            "颜料": 15,  # 无下游，库存较高
            "布匹": 25,  # 无下游，库存最高
            "晾衣架": 20,  # 缺 30，同时需要木板（木板在库满足，避免被剪枝）
            "木板": 50,
            "卷纸": 40,  # 缺 10
        }
    )

    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "日用品厂": 6},
        instant_items=(),
        unlocked_items_by_building=unlocked,
    )

    material_actions = [a for a in plan.actions if a.building == "材料厂"]
    # 常驻留 1 空槽（5/6 满槽）预期槽位分配：长绳(2) -> 粗纸(1) -> 隔热棉(2)，合计恰好 5 槽留 1 空槽
    assert [(a.item, a.quantity) for a in material_actions] == [
        ("长绳", 2),
        ("粗纸", 1),
        ("隔热棉", 2),
    ]
    assert plan.projected_free_queue_slots["材料厂"] == 1
    assert plan.skipped_reasons["颜料"] == "reserved_empty_slot"
    assert plan.skipped_reasons["布匹"] == "reserved_empty_slot"


def test_instant_breaks_old_10_item_cap_while_non_instant_respects_slots_and_never_yields_immediately() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv["淡水"] = 5
    inv["粗铁"] = 0

    # 1) 秒产淡水：单圈直接补 45 件（突破旧 10 件硬限），且不消耗空闲队列槽
    instant_plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items={"淡水"},
        unlocked_items_by_building={"海水提取厂": {"淡水"}, "金属厂": {"粗铁"}},
    )
    by_item = {a.item: a for a in instant_plan.actions}
    assert by_item["淡水"].quantity == 45
    assert by_item["淡水"].is_instant is True
    assert instant_plan.projected_free_queue_slots["海水提取厂"] == 6
    # 粗铁非秒产：淡水即时到库 50 件后，粗铁严格止于 5/6 可用长耗时槽（常驻留 1 空槽）
    assert by_item["粗铁"].quantity == 5
    assert by_item["粗铁"].is_instant is False
    assert instant_plan.projected_in_progress["粗铁"] == 5
    assert instant_plan.projected_inventory["粗铁"] == 0
    assert instant_plan.projected_free_queue_slots["金属厂"] == 1

    # 2) 非秒产淡水：淡水库存为 0 时入队 5 件（留 1 空槽 5/6），且绝不当成本圈立即可用原料给粗铁消耗
    inv_zero_water = _abundant_external_inventory()
    inv_zero_water["淡水"] = 0
    inv_zero_water["粗铁"] = 0
    non_instant_plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv_zero_water,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items=(),
        unlocked_items_by_building={"海水提取厂": {"淡水"}, "金属厂": {"粗铁"}},
    )
    non_instant_by_item = {a.item: a for a in non_instant_plan.actions}
    assert non_instant_by_item["淡水"].quantity == 5
    assert non_instant_plan.projected_in_progress["淡水"] == 5
    assert non_instant_plan.projected_inventory["淡水"] == 0
    assert "粗铁" not in non_instant_by_item
    assert non_instant_plan.skipped_reasons["粗铁"] == "insufficient_ingredient:淡水"


def test_missing_raw_materials_or_crops_skip_only_affected_branches_and_emit_no_external_requests() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "服装作坊",
            "日用品厂",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=20,
    )
    inv = _abundant_external_inventory()
    inv["鱼"] = 0  # 缺基础原料鱼 -> 烤鱼不可达
    inv["小麦"] = 0  # 缺农作物小麦 -> 酒精/面包不可达
    unlocked = {
        "海水提取厂": {"淡水"},
        "金属厂": {"粗铁"},
        "海产厨房": {"烤鱼", "海藻汁"},
        "农作物厨房": {"酒精", "面包"},
    }

    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={},
        instant_items={"淡水", "粗铁", "烤鱼", "海藻汁", "酒精", "面包"},
        unlocked_items_by_building=unlocked,
    )

    planned_items = {a.item for a in plan.actions}
    # 可达分支照常推进
    assert {"淡水", "粗铁", "海藻汁"} <= planned_items
    # 缺底料/缺农作物分支仅跳过并记录诊断原因
    assert "烤鱼" not in planned_items
    assert "酒精" not in planned_items
    assert "面包" not in planned_items
    assert plan.skipped_reasons["烤鱼"] == "insufficient_ingredient:鱼"
    assert plan.skipped_reasons["酒精"] == "insufficient_ingredient:小麦"
    assert plan.skipped_reasons["面包"] == "insufficient_ingredient:小麦"

    # 返回结构不含任何外部资源请求或预留字段，且所有动作严格限定在 crafted 制作材料
    for forbidden_attr in (
        "gatherable_net_gaps",
        "farm_crop_gaps",
        "restricted_raw_needs",
        "resource_requests",
        "reservations",
    ):
        assert not hasattr(plan, forbidden_attr)
    for action in plan.actions:
        assert DEFAULT_RECIPE_CATALOG[action.item].category == "crafted"


def test_fresh_water_priority_and_fresh_water_stock_compatibility() -> None:
    # 场景 1：keepStock=30, freshWaterStock=50 -> 淡水目标提至 50，且在深度 0 强制排最前
    proj_high_fw = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "金属厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=30,
        freshWaterStock=50,
    )
    inv = _abundant_external_inventory()
    inv["淡水"] = 46  # 缺 4 件（库存远高于海藻泥）
    inv["海藻泥"] = 0  # 缺 30 件

    plan = plan_idle_restock_round(
        proj_high_fw,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6},
        instant_items=(),
        unlocked_items_by_building={"海水提取厂": {"淡水", "海藻泥"}},
    )
    assert plan.eligible_targets["淡水"] == 50
    assert plan.eligible_targets["海藻泥"] == 30
    # 淡水虽库存 46 高于海藻泥 0，仍必须占先排在深度 0 最前；6 槽常驻留 1 空槽 -> 淡水(4) + 海藻泥(1)
    assert [(a.item, a.quantity) for a in plan.actions] == [("淡水", 4), ("海藻泥", 1)]

    # 场景 2：keepStock=50, freshWaterStock=20 -> 淡水目标保持 50（不被拉低）
    proj_lower_fw = _make_projection(keepStock=50, freshWaterStock=20)
    targets_lower = resolve_idle_restock_targets(
        proj_lower_fw,
        DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"海水提取厂": {"淡水"}},
    )
    assert targets_lower["淡水"] == 50

    # 场景 3：keepStock=0, freshWaterStock=35 -> 仅淡水按 35 补仓，其余常规材料不盲补
    proj_zero_keep = _make_projection(keepStock=0, freshWaterStock=35)
    targets_zero_keep = resolve_idle_restock_targets(proj_zero_keep, DEFAULT_RECIPE_CATALOG)
    assert targets_zero_keep == {"淡水": 35}


def test_integrated_readonly_yielding_vs_standalone_full_capacity() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "金属厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "海水厂",
            "食品厂B",
            "切鱼厂",
            "药品厂",
            "玩具厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    unlocked = {
        "材料厂": {"布匹"},
        "建材厂": {"木板"},
        "家具作坊": {"躺椅"},  # 需木板 2 + 布匹 2
    }
    base_inv = {
        "碎布": 200,  # 够 10 件布匹
        "木材": 200,  # 够 10 件木板
        "废金属": 200,
        "塑料": 200,
        "木板": 20,
        "布匹": 20,
        "躺椅": 0,
    }

    # 集成态：高优库存预留 + 挂起刚性缺口原料预留 + 挂起刚性缺口工厂留最后 1 空槽
    integrated = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=base_inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "建材厂": 1, "家具作坊": 6},
        instant_items={"躺椅"},
        unlocked_items_by_building=unlocked,
        reserved_inventory={"木板": 16, "布匹": 14},
        pending_ingredient_reservations={"碎布": 120},
        pending_gap_buildings=["材料厂", "建材厂"],
    )
    integrated_by_item = {a.item: a.quantity for a in integrated.actions}
    # 碎布可用 200 - 120 = 80 -> 最多做 4 件布匹（且材料厂 6-1=5 槽够用）
    assert integrated_by_item["布匹"] == 4
    assert integrated.projected_inventory["碎布"] == 120
    assert integrated.projected_free_queue_slots["材料厂"] == 2  # >= 1 礼让保留槽

    # 建材厂仅 1 空槽且属于 pending_gap_buildings -> 严禁占用最后 1 槽
    assert "木板" not in integrated_by_item
    assert integrated.projected_free_queue_slots["建材厂"] == 1
    assert integrated.skipped_reasons["木板"] == "reserved_slot_for_pending_gap"

    # 畅通秒产（躺椅，家具作坊未队首阻塞）优先于其他订单需求，直接动用物理木板(20)+布匹(20) -> 造满 10 件
    assert integrated_by_item["躺椅"] == 10
    assert integrated.projected_inventory["木板"] == 0
    assert integrated.projected_inventory["布匹"] == 0

    # 除非秒产被堵塞了：当家具作坊处于队首阻塞（slot1_blocked）时，躺椅降级为普通排队项并严格礼让订单预留
    blocked_integrated = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=base_inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "建材厂": 1, "家具作坊": 5},
        instant_items={"躺椅"},
        slot1_blocked_buildings={"家具作坊"},
        unlocked_items_by_building=unlocked,
        reserved_inventory={"木板": 16, "布匹": 14},
        pending_ingredient_reservations={"碎布": 120},
        pending_gap_buildings=["材料厂", "建材厂"],
    )
    blocked_by_item = {a.item: a.quantity for a in blocked_integrated.actions}
    # 阻塞厂躺椅仅可动用扣除预留后的自由木板(20-16=4)与自由布匹(20-14=6) -> 最多做 2 件
    assert blocked_by_item["躺椅"] == 2
    assert blocked_integrated.projected_inventory["木板"] == 16  # 预留零抽干
    assert blocked_integrated.projected_inventory["布匹"] == 16  # >= 14 预留零抽干

    # 单跑态：无库存/原料预留，但全厂长耗时依然常驻留 1 空槽（5/6 满槽）
    standalone = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=base_inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "建材厂": 1, "家具作坊": 6},
        instant_items={"躺椅"},
        unlocked_items_by_building=unlocked,
    )
    standalone_by_item = {a.item: a.quantity for a in standalone.actions}
    assert standalone_by_item["布匹"] == 5  # 常驻留 1 空槽 -> 最多排 5 槽
    assert "木板" not in standalone_by_item  # 建材厂仅剩 1 空槽 -> 常驻留空不排长耗时
    assert standalone.skipped_reasons["木板"] == "reserved_empty_slot"
    assert standalone_by_item["躺椅"] == 10  # 20 木板 + 20 布匹全量转化 10 件躺椅（秒产不受 5/6 限制）
    assert standalone.projected_free_queue_slots["材料厂"] == 1
    assert standalone.projected_free_queue_slots["建材厂"] == 1


def test_blocked_item_pruning_zero_progress_early_stop_and_max_rounds_6_cap() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    unlocked = {"海水提取厂": {"淡水"}, "金属厂": {"粗铁", "铜锭", "银锭"}}

    # 1) 单品阻塞剪枝：粗铁被标记阻塞 -> 不入队、不拉高淡水 downstream_need、不阻断铜锭
    pruned = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items={"淡水"},
        unlocked_items_by_building={"海水提取厂": {"淡水"}, "金属厂": {"粗铁", "铜锭"}},
        blocked_items={"粗铁"},
    )
    assert "粗铁" not in {a.item for a in pruned.actions}
    assert pruned.skipped_reasons["粗铁"] == "blocked"
    # 淡水下游仅剩铜锭 50*7=350（不含被剪枝的粗铁 50*4=200）
    assert pruned.demands["淡水"].downstream_need == 350
    assert "铜锭" in {a.item for a in pruned.actions}

    # 2) 整圈零增量提前停止：全部非秒产在第 1 圈填满空槽后，第 2 圈零增量即停，不空转 6 圈
    non_instant_sim = simulate_idle_restock_plan(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items=(),
        unlocked_items_by_building={"海水提取厂": {"淡水"}, "金属厂": set()},
        max_rounds=6,
    )
    assert non_instant_sim.stop_reason == "zero_progress"
    assert non_instant_sim.rounds_executed == 1
    assert non_instant_sim.final_in_progress["淡水"] == 5
    assert non_instant_sim.remaining_unmet_targets == {"淡水": 45}

    # 3) max_rounds = 6 封顶收敛：粗铁+铜锭+银锭共需 50*(4+7+15)=1300 淡水，6 圈封顶有序退出
    bounded_sim = simulate_idle_restock_plan(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items={"淡水", "粗铁", "铜锭", "银锭"},
        unlocked_items_by_building=unlocked,
    )
    assert bounded_sim.rounds_executed == DEFAULT_IDLE_RESTOCK_MAX_ROUNDS == 6
    assert bounded_sim.stop_reason == "max_rounds_reached"
    # 同深度按当前库存升序均衡抬升：粗铁(15)、铜锭(14)、银锭(9)，且每滴淡水守恒 (15*4 + 14*7 + 9*15 + 1 = 294)
    assert bounded_sim.total_crafted_by_item["淡水"] == 294
    assert bounded_sim.final_inventory["粗铁"] == 15
    assert bounded_sim.final_inventory["铜锭"] == 14
    assert bounded_sim.final_inventory["银锭"] == 9
    assert bounded_sim.final_inventory["淡水"] == 1
    assert bounded_sim.remaining_unmet_targets == {
        "粗铁": 35,
        "铜锭": 36,
        "银锭": 41,
        "淡水": 49,
    }


def test_factory_disabled_returns_empty_plan_and_full_catalog_batches_preserve_dependency_invariants() -> None:
    disabled_proj = _make_projection(enabled=False)
    disabled_sim = simulate_idle_restock_plan(
        disabled_proj,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items=set(DEFAULT_RECIPE_CATALOG.keys()),
    )
    assert disabled_sim.stop_reason == "disabled"
    assert disabled_sim.rounds == ()

    # 全 13 座常规厂全开 + 全秒产推演：校验批内/跨批拓扑依赖不变量与 50 上限守恒
    full_proj = _make_projection(disabledFactories=[], keepStock=50)
    full_plan = plan_idle_restock_round(
        full_proj,
        DEFAULT_RECIPE_CATALOG,
        inventory=_abundant_external_inventory(),
        in_progress={},
        free_queue_slots_by_building={},
        instant_items=set(DEFAULT_RECIPE_CATALOG.keys()),
    )
    assert full_plan.has_progress
    assert len(full_plan.eligible_targets) == 139  # 158 - 13(选种厂) - 6(兵工厂)

    flat_actions = _flatten_batch_actions(full_plan.building_batches)
    assert len(flat_actions) == len(full_plan.actions)
    seen_instant_pos = {
        act.item: idx for idx, act in enumerate(flat_actions) if act.is_instant
    }
    for idx, act in enumerate(flat_actions):
        assert act.building not in EXCLUDED_IDLE_RESTOCK_BUILDINGS
        for ing_name, _ in DEFAULT_RECIPE_CATALOG[act.item].ingredients:
            if ing_name in seen_instant_pos:
                assert seen_instant_pos[ing_name] < idx
        assert full_plan.projected_inventory.get(act.item, 0) <= 50


def test_strict_buildings_only_excludes_unbuilt_ghost_buildings() -> None:
    projection = _make_projection(
        disabledFactories=["种子厂", "军工厂"], keepStock=50
    )
    unlocked = {"海水提取厂": {"淡水", "食盐"}, "金属厂": {"粗铁"}}

    strict = resolve_idle_restock_targets(
        projection,
        DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building=unlocked,
        strict_buildings_only=True,
    )
    for item_name in strict:
        building = normalize_factory_to_official(
            DEFAULT_RECIPE_CATALOG[item_name].building_official
        )
        assert building in unlocked
    # 未在岛上巡检到的「饰品厂」绝不纳入目标
    assert "珍珠手环" not in strict

    # 默认 False 不破坏只传部分建筑的旧单测行为
    default = resolve_idle_restock_targets(projection, DEFAULT_RECIPE_CATALOG)
    assert "珍珠手环" in default


def test_active_instant_downstream_defers_long_item_then_releases_when_downstream_full() -> None:
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    unlocked = {"海水提取厂": {"淡水", "食盐"}, "金属厂": {"粗铁", "铜锭"}}
    inv = _abundant_external_inventory()
    inv.update({"淡水": 0, "粗铁": 0, "铜锭": 0, "食盐": 0})

    # 金属厂仍有 6 空槽 -> 淡水存在活跃待消耗下游 -> 海水厂非秒产食盐暂缓
    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items={"淡水"},
        unlocked_items_by_building=unlocked,
    )
    planned = {a.item for a in plan.actions}
    assert "淡水" in planned
    assert "食盐" not in planned
    assert plan.skipped_reasons["食盐"] == "deferred_for_active_instant_downstream:淡水"

    # 下游全部满槽生产中（金属厂 0 空槽）-> 淡水无活跃下游 -> 放行海水厂补满淡水后正常排食盐
    release = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 0},
        instant_items={"淡水"},
        unlocked_items_by_building=unlocked,
    )
    release_items = {a.item: a for a in release.actions}
    assert release_items["淡水"].quantity == 50
    assert "食盐" in release_items
    assert "deferred_for_active_instant_downstream" not in " ".join(
        release.skipped_reasons.values()
    )


def test_find_active_instant_downstream_consumers_requires_free_slot_and_ingredients() -> None:
    demands = compute_cascade_demands(
        DEFAULT_RECIPE_CATALOG,
        targets={"淡水": 50, "粗铁": 50},
        inventory={"淡水": 0, "粗铁": 0},
        in_progress={},
    )
    recipes = DEFAULT_RECIPE_CATALOG
    # 有空槽 + 原料充足 -> 粗铁为活跃下游
    assert "粗铁" in find_active_instant_downstream_consumers(
        "淡水",
        demands=demands,
        recipes=recipes,
        free_queue_slots_by_building={"金属厂": 6},
        free_inventory=_abundant_external_inventory(),
    )
    # 0 空槽 -> 无活跃下游
    assert find_active_instant_downstream_consumers(
        "淡水",
        demands=demands,
        recipes=recipes,
        free_queue_slots_by_building={"金属厂": 0},
        free_inventory=_abundant_external_inventory(),
    ) == ()
    # 缺废金属 -> 因其他原料阻塞不视为活跃下游
    starved = _abundant_external_inventory()
    starved["废金属"] = 0
    assert find_active_instant_downstream_consumers(
        "淡水",
        demands=demands,
        recipes=recipes,
        free_queue_slots_by_building={"金属厂": 6},
        free_inventory=starved,
    ) == ()


def test_slot1_blocked_building_treats_instant_as_queued_prioritizes_over_long_and_never_credits_inventory() -> None:
    """队首阻塞且 1/6（4 可用槽）：同厂秒产优先于长耗时、停在 5/6、仅计 in_progress 不供下游消费、且不被 deferred 卡死。"""
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    unlocked = {"海水提取厂": {"淡水", "食盐"}, "金属厂": {"粗铁"}}

    # 场景 A：淡水缺 2 件（库存 48 -> 2 槽，仍需 0 下游阻断不加库存），食盐缺 49 件 -> 先塞 2 淡水再塞 2 食盐，停在 5/6！
    # 注意：下游金属厂（6 空槽）依赖淡水；若未豁免 deferred_buildings，食盐会被错误暂缓！
    inv_a = _abundant_external_inventory()
    inv_a.update({"淡水": 48, "食盐": 0, "粗铁": 0})
    plan_a = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv_a,
        in_progress={"食盐": 1},
        free_queue_slots_by_building={"海水提取厂": 5, "金属厂": 6},
        instant_items={"淡水"},
        unlocked_items_by_building=unlocked,
        slot1_blocked_buildings={"海水提取厂"},
    )
    sea_acts_a = [a for a in plan_a.actions if a.building == "海水提取厂"]
    assert [a.item for a in sea_acts_a] == ["淡水", "食盐"]
    assert sea_acts_a[0].is_instant is False
    assert sea_acts_a[0].quantity == 2
    assert sea_acts_a[1].is_instant is False
    assert sea_acts_a[1].quantity == 2
    assert plan_a.projected_free_queue_slots["海水提取厂"] == 1  # 停在 5/6
    assert plan_a.projected_in_progress["淡水"] == 2
    assert plan_a.projected_in_progress["食盐"] == 3  # 原 1 + 新 2
    assert "deferred_for_active_instant_downstream" not in " ".join(
        plan_a.skipped_reasons.values()
    )

    # 场景 B：淡水库存 0（下游金属厂无法立即消费在产淡水），海水提取厂 1/6（4 可用槽）：
    # 淡水先占满全部 4 个可用槽、绝不加进 projected_inventory，金属厂不得误以为有淡水可消费！
    inv_b = _abundant_external_inventory()
    inv_b.update({"淡水": 0, "食盐": 0, "粗铁": 0})
    plan_b = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv_b,
        in_progress={"食盐": 1},
        free_queue_slots_by_building={"海水提取厂": 5, "金属厂": 6},
        instant_items={"淡水"},
        unlocked_items_by_building=unlocked,
        slot1_blocked_buildings={"海水提取厂"},
    )
    sea_acts_b = [a for a in plan_b.actions if a.building == "海水提取厂"]
    assert len(sea_acts_b) == 1
    assert sea_acts_b[0].item == "淡水"
    assert sea_acts_b[0].is_instant is False
    assert sea_acts_b[0].quantity == 4
    assert plan_b.projected_free_queue_slots["海水提取厂"] == 1
    assert plan_b.projected_inventory.get("淡水", 0) == 0
    assert plan_b.projected_in_progress.get("淡水", 0) == 4
    assert plan_b.skipped_reasons.get("食盐") == "reserved_empty_slot"
    assert [a for a in plan_b.actions if a.item == "粗铁"] == []
    assert plan_b.skipped_reasons.get("粗铁") == "insufficient_ingredient:淡水"


def test_slot1_blocked_building_at_5_of_6_reserves_last_slot_for_both_instant_and_long() -> None:
    """队首阻塞且 5/6（仅剩 1 保留空槽）：同厂秒产与长耗时均不占第 6 格。"""
    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "金属厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"淡水": 0, "食盐": 0})

    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={"食盐": 5},
        free_queue_slots_by_building={"海水提取厂": 1},
        instant_items={"淡水"},
        unlocked_items_by_building={"海水提取厂": {"淡水", "食盐"}},
        slot1_blocked_buildings={"海水提取厂"},
    )
    assert plan.actions == ()
    assert plan.projected_free_queue_slots["海水提取厂"] == 1
    assert plan.skipped_reasons["淡水"] == "reserved_empty_slot"
    assert plan.skipped_reasons["食盐"] == "reserved_empty_slot"

    plan_pending = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={"食盐": 5},
        free_queue_slots_by_building={"海水提取厂": 1},
        instant_items={"淡水"},
        unlocked_items_by_building={"海水提取厂": {"淡水", "食盐"}},
        pending_gap_buildings={"海水提取厂"},
        slot1_blocked_buildings={"海水提取厂"},
    )
    assert plan_pending.actions == ()
    assert plan_pending.skipped_reasons["淡水"] == "reserved_slot_for_pending_gap"
    assert plan_pending.skipped_reasons["食盐"] == "reserved_slot_for_pending_gap"


def test_slot1_blocked_building_batches_keep_higher_depth_instant_before_lower_depth_long() -> None:
    """队首阻塞厂内若秒产拓扑深度高于同厂长耗时（depth(秒产) > depth(长耗时)），
    building_batches 中该阻塞厂批次内仍必须保持秒产排在长耗时之前。
    """
    from backend.engine.recipe_dag import RecipeNode

    # 构造自定义小图：
    # - 海水提取厂: 淡水 (depth=0, 秒产, 畅通)
    # - 金属厂(队首阻塞): 原始长料 (depth=0, 非秒产) + 粗铁 (depth=1, 依赖淡水, 永久秒产)
    custom_recipes = {
        "淡水": RecipeNode(
            "淡水",
            "crafted",
            building_official="海水提取厂",
            slot=0,
            stock_cap=50,
            duration_seconds=90,
            ingredients=(("木材", 5), ("塑料", 5)),
        ),
        "原始长料": RecipeNode(
            "原始长料",
            "crafted",
            building_official="金属厂",
            slot=0,
            stock_cap=50,
            duration_seconds=1800,
            ingredients=(("废金属", 10),),
        ),
        "粗铁": RecipeNode(
            "粗铁",
            "crafted",
            building_official="金属厂",
            slot=1,
            stock_cap=50,
            duration_seconds=60,
            ingredients=(("废金属", 10), ("淡水", 1)),
        ),
    }
    projection = _make_projection(disabledFactories=["种子厂", "军工厂"], keepStock=50)
    inv = {"木材": 500, "塑料": 500, "废金属": 500, "淡水": 45, "原始长料": 10, "粗铁": 48}
    plan = plan_idle_restock_round(
        projection,
        custom_recipes,
        inventory=inv,
        in_progress={"原始长料": 1},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 5},
        instant_items={"淡水", "粗铁"},
        unlocked_items_by_building={
            "海水提取厂": ("淡水",),
            "金属厂": ("原始长料", "粗铁"),
        },
        slot1_blocked_buildings={"金属厂"},
    )
    metal_actions = [a for a in plan.actions if a.building == "金属厂"]
    assert [a.item for a in metal_actions] == ["粗铁", "原始长料"]
    assert metal_actions[0].depth == 1 and metal_actions[1].depth == 0

    metal_batches = [b for b in plan.building_batches if b.building == "金属厂"]
    assert len(metal_batches) == 1
    assert [a.item for a in metal_batches[0].actions] == ["粗铁", "原始长料"]
    assert [a.quantity for a in metal_batches[0].actions] == [2, 2]


# ===========================================================================
# ADR-0019：消费秒产优先、上游统一保护、同厂自依赖排除、互锁破环、冷启动与预留礼让
# ===========================================================================


def test_same_building_self_dependency_does_not_defer_own_factory() -> None:
    """同厂自依赖（溴素→淡水、蔬菜鸡尾酒→酒精、防水地板→木板）绝不触发自己保护自己。"""
    demands = compute_cascade_demands(
        DEFAULT_RECIPE_CATALOG,
        targets={"酒精": 50, "蔬菜鸡尾酒": 50, "木板": 50, "防水地板": 50},
        inventory={"酒精": 50, "蔬菜鸡尾酒": 0, "木板": 50, "防水地板": 0},
        in_progress={},
    )
    abundant = _abundant_external_inventory()
    abundant.update({"酒精": 50, "木板": 50, "防水漆": 50})
    assert (
        find_active_instant_downstream_consumers(
            "酒精",
            demands=demands,
            recipes=DEFAULT_RECIPE_CATALOG,
            free_queue_slots_by_building={"农作物厨房": 6},
            free_inventory=abundant,
        )
        == ()
    )
    assert (
        find_active_instant_downstream_consumers(
            "木板",
            demands=demands,
            recipes=DEFAULT_RECIPE_CATALOG,
            free_queue_slots_by_building={"建材厂": 6},
            free_inventory=abundant,
        )
        == ()
    )

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "金属厂",
            "海水提取厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"酒精": 50, "蔬菜鸡尾酒": 0})
    plan = plan_idle_restock_round(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"农作物厨房": 6},
        instant_items={"酒精"},
        unlocked_items_by_building={"农作物厨房": {"酒精", "蔬菜鸡尾酒"}},
    )
    assert any(a.item == "蔬菜鸡尾酒" for a in plan.actions)
    assert "deferred_for_active_instant_downstream" not in " ".join(
        plan.skipped_reasons.values()
    )


def test_select_next_step_tops_up_unblocked_instants_before_probe_or_fill() -> None:
    """存在未阻塞已知秒产缺口时，优先返回 instant_top_up，绝不提前探测或填槽。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"淡水": 30, "食盐": 0, "粗铁": 0})
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items={"淡水"},
        unknown_probe_items={"食盐", "粗铁"},
        unlocked_items_by_building={
            "海水提取厂": {"淡水", "食盐"},
            "金属厂": {"粗铁"},
        },
        strict_buildings_only=True,
    )
    assert decision.kind == "instant_top_up"
    assert decision.phase == "instant_top_up"
    assert [a.item for a in decision.actions] == ["淡水"]


def test_select_next_step_protects_upstream_from_probe_and_prioritizes_instant_consumer() -> None:
    """已知秒产已满时：上游秒产厂受保护禁探，先挑消费秒产的空厂测未知项；下游满槽后才放行上游。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"淡水": 50, "食盐": 0, "粗铁": 0})
    unlocked = {"海水提取厂": {"淡水", "食盐"}, "金属厂": {"粗铁"}}

    # 即使食盐原始耗时比粗铁更短，海水提取厂因淡水被金属厂活跃依赖而受保护，绝不能先探食盐
    step1 = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items={"淡水"},
        unknown_probe_items={"食盐", "粗铁"},
        base_durations_s={"食盐": 60.0, "粗铁": 300.0},
        unlocked_items_by_building=unlocked,
        strict_buildings_only=True,
    )
    assert "海水提取厂" in step1.protected_buildings
    assert step1.kind == "probe_unknown"
    assert step1.phase == "instant_consumer"
    assert step1.building == "金属厂"
    assert step1.probe_item == "粗铁"

    # 金属厂满 5/6（剩 1 保留空槽）且淡水已回补满 50 -> 放行海水提取厂进入 tail 探测食盐
    step2 = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={"粗铁": 5},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 1},
        instant_items={"淡水"},
        unknown_probe_items={"食盐"},
        base_durations_s={"食盐": 60.0},
        unlocked_items_by_building=unlocked,
        slot1_blocked_buildings={"金属厂"},
        strict_buildings_only=True,
    )
    assert "海水提取厂" not in step2.protected_buildings
    assert step2.kind == "probe_unknown"
    assert step2.phase == "tail"
    assert step2.building == "海水提取厂"
    assert step2.probe_item == "食盐"


def test_select_next_step_breaks_mutual_cycle_by_smallest_downstream_consumption() -> None:
    """切鱼厂↔海水提取厂互锁（切鱼厂鱼丸耗食盐，海水提取厂海藻霉菌耗鱼油；且海水厂淡水被金属厂耗更多）时，优先释放消耗总量更小的切鱼厂。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "金属厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    # 鱼丸(切鱼厂) 每件耗 2 食盐 (5槽=10)；海藻霉菌(海水提取厂) 每件耗 1 鱼油 (5槽=5)
    # 另把切鱼厂的鱼丸库存设为 49 (仅缺 1 件 -> 耗食盐 2)，海藻霉菌缺 50 件 (5槽 -> 耗鱼油 5)
    # 先测试对称场景 1：海水提取厂还供应多件食盐(鱼丸缺50->耗食盐10)，切鱼厂鱼油只被海藻霉菌缺1件消耗(耗鱼油1) -> 应先放行切鱼厂！
    inv.update({"鱼油": 50, "食盐": 50, "鱼丸": 0, "海藻霉菌": 49})
    unlocked = {
        "切鱼厂": {"鱼油", "鱼丸"},
        "海水提取厂": {"食盐", "海藻霉菌"},
    }
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"切鱼厂": 6, "海水提取厂": 6},
        instant_items={"鱼油", "食盐"},
        unknown_probe_items=set(),
        unlocked_items_by_building=unlocked,
        strict_buildings_only=True,
    )
    assert decision.kind == "fill_building"
    assert decision.phase == "cycle_break"
    assert decision.building == "切鱼厂"
    assert decision.cycle_broken_building == "切鱼厂"
    assert [a.item for a in decision.actions] == ["鱼丸"]


def test_select_next_step_cold_start_unprotected_empty_building_probes_shortest_unknown() -> None:
    """未受保护的空厂（如冷启动建材厂尚无已知秒产）同时有 depth 0 短未知木板和消耗粗纸的长未知墙纸时，先探更短的木板。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "药品厂",
            "玩具厂",
            "饰品厂",
            "金属厂",
            "海水提取厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"粗纸": 50, "木板": 0, "墙纸": 0})
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "建材厂": 6},
        instant_items={"粗纸"},
        unknown_probe_items={"木板", "墙纸"},
        base_durations_s={"木板": 10.0, "墙纸": 300.0},
        unlocked_items_by_building={
            "材料厂": {"粗纸"},
            "建材厂": {"木板", "墙纸"},
        },
        strict_buildings_only=True,
    )
    assert decision.kind == "probe_unknown"
    assert decision.phase == "instant_consumer"
    assert decision.building == "建材厂"
    assert decision.probe_item == "木板"


def test_select_next_step_slot1_blocked_partial_building_runs_in_instant_consumer_phase() -> None:
    """已队首阻塞但未满 5/6 的下游厂（如家具作坊已占 2 槽，待排消耗木板）归入第一优先组，抢在建材厂封槽前填完。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "材料厂",
            "药品厂",
            "玩具厂",
            "饰品厂",
            "金属厂",
            "海水提取厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"木板": 50, "鱼油": 50, "彩玻璃": 0, "桌子": 0})
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={"桌子": 2},
        free_queue_slots_by_building={"建材厂": 6, "家具作坊": 4},
        instant_items={"木板"},
        unknown_probe_items={"彩玻璃"},
        unlocked_items_by_building={
            "建材厂": {"木板", "彩玻璃"},
            "家具作坊": {"桌子"},
        },
        slot1_blocked_buildings={"家具作坊"},
        strict_buildings_only=True,
    )
    assert "建材厂" in decision.protected_buildings
    assert decision.kind == "fill_building"
    assert decision.phase == "instant_consumer"
    assert decision.building == "家具作坊"
    assert [a.item for a in decision.actions] == ["桌子"]
    assert decision.actions[0].quantity == 3  # 4 空槽 - 1 保留空槽 = 3


def test_select_next_step_unknown_probe_respects_order_reservations() -> None:
    """尚未证实为秒产的未知项，探测开工前必须按扣除高优订单预留后的 free_inv 校验原料。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "海水提取厂",
        ],
        keepStock=50,
    )
    # 粗铁每件需 废金属 40 + 淡水 4；物理废金属 50，但订单锁定 30 -> free_inv 仅 20，不够测 1 件粗铁
    inv = _abundant_external_inventory()
    inv.update({"废金属": 50, "淡水": 50, "粗铁": 0})
    blocked_by_res = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"金属厂": 6},
        instant_items={"淡水"},
        unknown_probe_items={"粗铁"},
        unlocked_items_by_building={"金属厂": {"粗铁"}},
        reserved_inventory={"废金属": 30},
        strict_buildings_only=True,
    )
    assert blocked_by_res.kind == "done"

    # 释放订单预留后，free_inv 废金属=50 >= 40 -> 正常选中粗铁探测
    unblocked = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"金属厂": 6},
        instant_items={"淡水"},
        unknown_probe_items={"粗铁"},
        unlocked_items_by_building={"金属厂": {"粗铁"}},
        reserved_inventory={},
        strict_buildings_only=True,
    )
    assert unblocked.kind == "probe_unknown"
    assert unblocked.building == "金属厂"
    assert unblocked.probe_item == "粗铁"


def test_select_next_step_instant_consumer_not_starved_by_same_building_lower_depth_pure_long() -> None:
    """同厂同时缺 depth 0 纯非秒产（服装作坊救生衣）与 depth 1 耗秒产项（衣服耗布匹）时，
    优先组不得被救生衣抢占 5 槽导致衣服被过滤为空，必须先排衣服再回补布匹。
    """
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "金属厂",
            "海水提取厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"布匹": 50, "鱼肠线": 50, "救生衣": 0, "衣服": 0})
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"材料厂": 6, "服装作坊": 6},
        instant_items={"布匹"},
        unknown_probe_items=set(),
        unlocked_items_by_building={
            "材料厂": {"布匹"},
            "服装作坊": {"救生衣", "衣服"},
        },
        strict_buildings_only=True,
    )
    assert decision.kind == "fill_building"
    assert decision.phase == "instant_consumer"
    assert decision.building == "服装作坊"
    assert [a.item for a in decision.actions] == ["衣服"]
    assert decision.actions[0].quantity == 5


def test_select_next_step_aligned_protection_when_instant_locked_by_order_reservation() -> None:
    """秒产库存被高优订单预留锁空（free_inv 不足以供下游开工）时，保护表与收尾填槽口径完全一致，放行上游厂填槽。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "切鱼厂",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    inv.update({"淡水": 50, "海藻泥": 0, "粗铁": 0})
    decision = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"海水提取厂": 6, "金属厂": 6},
        instant_items={"淡水"},
        unknown_probe_items=set(),
        unlocked_items_by_building={
            "海水提取厂": {"淡水", "海藻泥"},
            "金属厂": {"粗铁"},
        },
        reserved_inventory={"淡水": 48},  # free_inv 仅 2 < 4，金属厂无法开工粗铁
        strict_buildings_only=True,
    )
    assert "海水提取厂" not in decision.protected_buildings
    assert decision.kind == "fill_building"
    assert decision.phase == "tail"
    assert decision.building == "海水提取厂"
    assert [a.item for a in decision.actions] == ["海藻泥"]


def test_select_next_step_cycle_break_uses_building_visit_order_as_tie_breaker() -> None:
    """互锁环内双方剩余活跃下游消耗总量与厂数完全相同时，按 building_visit_order（相对当前厂 < 距离）破环。"""
    from backend.engine.idle_restock_planner import select_next_idle_restock_step

    projection = _make_projection(
        disabledFactories=[
            "种子厂",
            "军工厂",
            "海产厨房",
            "服装作坊",
            "日用品厂",
            "食品厂B",
            "家具作坊",
            "材料厂",
            "药品厂",
            "玩具厂",
            "建材厂",
            "饰品厂",
            "金属厂",
        ],
        keepStock=50,
    )
    inv = _abundant_external_inventory()
    # 鱼丸缺 4 件耗食盐 4*5=20，海藻霉菌缺 5 件耗鱼油 5*4=20 -> 双方消耗总量均为 20、厂数均为 1
    inv.update({"鱼油": 50, "食盐": 50, "鱼丸": 46, "海藻霉菌": 45})
    unlocked = {"切鱼厂": {"鱼油", "鱼丸"}, "海水提取厂": {"食盐", "海藻霉菌"}}

    d1 = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"切鱼厂": 6, "海水提取厂": 6},
        instant_items={"鱼油", "食盐"},
        unknown_probe_items=set(),
        unlocked_items_by_building=unlocked,
        building_visit_order=("海水提取厂", "切鱼厂"),
        strict_buildings_only=True,
    )
    d2 = select_next_idle_restock_step(
        projection,
        DEFAULT_RECIPE_CATALOG,
        inventory=inv,
        in_progress={},
        free_queue_slots_by_building={"切鱼厂": 6, "海水提取厂": 6},
        instant_items={"鱼油", "食盐"},
        unknown_probe_items=set(),
        unlocked_items_by_building=unlocked,
        building_visit_order=("切鱼厂", "海水提取厂"),
        strict_buildings_only=True,
    )
    assert d1.phase == "cycle_break" and d1.building == "海水提取厂"
    assert d2.phase == "cycle_break" and d2.building == "切鱼厂"




