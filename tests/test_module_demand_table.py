"""纯被动模块需求表（ModuleDemandTable）与按表礼让/优先级抵扣纯函数 TDD 测试套件（Spec #202 / Issue #203）。

测试缝（Seams）：
1. `ModuleDemandTable` 公共读写、排序、过滤与只读快照接口（零 SQLite、零 IO）。
2. `compute_higher_priority_forbidden_items` 与 `compute_priority_deducted_demands` 纯领域函数。
3. `SharedResourceLedger` 过渡期单向镜像桥接（尊重直接写表方、不互相覆盖）。
"""

from __future__ import annotations

import pytest

from backend.engine.core.demand_table import (
    DemandTableEntry,
    ModuleDemandTable,
    OrderedDemandRow,
    PriorityDeductedDemandPlan,
    compute_higher_priority_forbidden_items,
    compute_priority_deducted_demands,
    resolve_demand_source_rank,
    resolve_effective_demand_priority,
)
from backend.engine.recipe_dag import (
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RESTRICTED_RAW_MATERIALS,
    RecipeNode,
)
from backend.engine.safety_runtime import EpochDegradationRegistry
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle


def _base_cfg() -> dict:
    return load_static_asset_bundle().clone_default_desired_config()


# ===========================================================================
# 1. ModuleDemandTable 基础读写、空行自动删除与优先级顺位（含 farm 规则）
# ===========================================================================


def test_demand_table_set_overwrite_and_auto_delete_empty_or_non_positive() -> None:
    table = ModuleDemandTable()
    assert len(table) == 0
    assert not table

    # 仅保留正整数，0 与负数自动过滤
    assert table.set_demands(
        "island.cargo:berth_1",
        {"木板": 5, "淡水": 0, "生鱼片": -3},
        demand_source="trade",
    )
    assert len(table) == 1
    assert table.has_source("island.cargo:berth_1")
    assert table.get_demands("island.cargo:berth_1") == {"木板": 5}

    entry = table.get_entry("island.cargo:berth_1")
    assert isinstance(entry, DemandTableEntry)
    assert entry.source_id == "island.cargo:berth_1"
    assert entry.demand_source == "trade"
    assert entry.module_id == "island.cargo"

    # 覆盖写语义（旧物资被替换为新总需量）
    table.set_demands("island.cargo:berth_1", {"面包": 3}, demand_source="trade")
    assert table.get_demands("island.cargo:berth_1") == {"面包": 3}

    # 写空或全 <= 0 自动删行
    assert table.set_demands("island.cargo:berth_1", {"面包": 0, "木板": -1})
    assert len(table) == 0
    assert not table.has_source("island.cargo:berth_1")

    # clear_source / clear_module / clear_all
    table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
    table.set_demands("island.cargo:berth_2", {"淡水": 2}, demand_source="trade")
    table.set_demands("guild.order:recruit", {"烤鱼": 4}, demand_source="guild")
    assert table.clear_source("guild.order:recruit") is True
    assert table.clear_source("guild.order:recruit") is False
    removed = table.clear_module("island.cargo")
    assert set(removed) == {"island.cargo:berth_1", "island.cargo:berth_2"}
    assert len(table) == 0

    table.set_demands("island.resident:deliver", {"木板": 3}, demand_source="resident")
    assert table.clear_all() == 1
    assert len(table) == 0


def test_demand_priority_ordering_and_farm_implicit_placement() -> None:
    # 1. 标准列表含 factory 但未显式含 farm -> farm 自动插入 factory 之前
    assert resolve_effective_demand_priority(("trade", "guild", "resident", "factory")) == (
        "trade",
        "guild",
        "resident",
        "farm",
        "factory",
    )
    assert resolve_demand_source_rank("trade", ("trade", "guild", "resident", "factory")) == 0
    assert resolve_demand_source_rank("farm", ("trade", "guild", "resident", "factory")) == 3
    assert resolve_demand_source_rank("factory", ("trade", "guild", "resident", "factory")) == 4
    # 未在列表中的来源落入末尾
    assert resolve_demand_source_rank("museum", ("trade", "guild", "resident", "factory")) == 5

    # 2. 列表不含 factory 也不含 farm -> farm 排在常规消费源之后、未列来源之前
    assert resolve_effective_demand_priority(("trade", "guild", "resident")) == (
        "trade",
        "guild",
        "resident",
        "farm",
    )
    assert resolve_demand_source_rank("farm", ("trade", "guild", "resident")) == 3
    assert resolve_demand_source_rank("factory", ("trade", "guild", "resident")) == 4

    # 3. 列表显式指定 farm 顺位 -> 严格尊重显式顺位
    assert resolve_effective_demand_priority(("trade", "farm", "guild", "factory")) == (
        "trade",
        "farm",
        "guild",
        "factory",
    )
    assert resolve_demand_source_rank("farm", ("trade", "farm", "guild", "factory")) == 1

    # 4. active_rows 按优先级顺序输出，同 demand_source 共享相同 priority_rank
    table = ModuleDemandTable()
    table.set_demands("island.resident:deliver", {"木板": 3}, demand_source="resident")
    table.set_demands("island.farm:replant", {"小麦种子": 4}, demand_source="farm")
    table.set_demands("island.cargo:berth_2", {"淡水": 6}, demand_source="trade")
    table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
    table.set_demands("custom.mod:task", {"面包": 1}, demand_source="custom_extra")

    rows = table.active_rows(demand_priority=("trade", "guild", "resident", "factory"))
    assert [r.source_id for r in rows] == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.resident:deliver",
        "island.farm:replant",
        "custom.mod:task",
    ]
    assert [r.priority_rank for r in rows] == [0, 0, 2, 3, 5]
    assert all(isinstance(r, OrderedDemandRow) for r in rows)


def test_active_rows_filters_disabled_paused_and_degraded_and_exports_snapshot() -> None:
    cfg = _base_cfg()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = False  # 禁用联盟募兵
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    proj = project_scheduling_config(cfg)

    degradation = EpochDegradationRegistry("ep-1")
    degradation.mark_task_degraded(
        "island.cargo:berth_2",
        module_id="island.cargo",
        reason="泊位 2 异常降级",
    )
    degradation.mark_module_degraded(
        "island.farm",
        reason="农田模块降级",
    )

    table = ModuleDemandTable()
    table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
    table.set_demands("island.cargo:berth_2", {"淡水": 3}, demand_source="trade")
    table.set_demands("guild.order:recruit", {"烤鱼": 4}, demand_source="guild")
    table.set_demands("island.resident:deliver", {"面包": 2}, demand_source="resident")
    table.set_demands("island.farm:replant", {"小麦种子": 3}, demand_source="farm")

    rows = table.active_rows(
        projection=proj,
        paused_task_ids=("island.resident:deliver",),
        degradation=degradation,
    )
    # 仅剩 berth_1：guild 已禁用、berth_2 任务降级、farm 模块降级、resident 已暂停
    assert [r.source_id for r in rows] == ["island.cargo:berth_1"]

    snap = table.to_snapshot(
        projection=proj,
        paused_task_ids=("island.resident:deliver",),
        degradation=degradation,
    )
    assert snap == [
        {
            "sourceId": "island.cargo:berth_1",
            "demandSource": "trade",
            "moduleId": "island.cargo",
            "priorityRank": 0,
            "demands": {"木板": 5},
        }
    ]


def test_demand_table_epoch_and_day_key_auto_clear() -> None:
    table = ModuleDemandTable(epoch="ep-1", day_key="2026-12-20")
    table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")

    # 同 epoch / 同自然日不清空
    assert table.ensure_epoch("ep-1") is False
    assert table.ensure_day_key("2026-12-20") is False
    assert len(table) == 1

    # 跨 Asia/Shanghai 00:00 整表清零
    assert table.ensure_day_key("2026-12-21") is True
    assert len(table) == 0

    table.set_demands("guild.order:recruit", {"烤鱼": 4}, demand_source="guild")
    # epoch 切换整表清零
    assert table.ensure_epoch("ep-2") is True
    assert len(table) == 0


def test_demand_table_rejects_empty_source_id_and_bool_qty() -> None:
    table = ModuleDemandTable()
    with pytest.raises(ValueError):
        table.set_demands("   ", {"木板": 1})
    with pytest.raises(ValueError):
        table.set_demands("island.cargo:berth_1", {"木板": True})  # type: ignore[dict-item]


# ===========================================================================
# 2. 纯函数按表礼让（compute_higher_priority_forbidden_items）
# ===========================================================================


def test_forbidden_items_recursively_expands_crafted_and_crop_and_excludes_gatherables() -> None:
    table = ModuleDemandTable()
    table.set_demands(
        "island.cargo:berth_1",
        {"电机": 1, "海鲜披萨": 1},
        demand_source="trade",
    )
    table.set_demands("guild.order:recruit", {"烤鱼": 3}, demand_source="guild")
    table.set_demands("island.resident:deliver", {"面包": 2}, demand_source="resident")

    rows = table.active_rows(demand_priority=("trade", "guild", "resident", "factory"))

    # rank=0（trade 自身或同级泊位）无严格更高优先级行 -> 空集
    assert compute_higher_priority_forbidden_items(rows, caller_rank=0) == frozenset()

    # rank=1（guild）仅受 rank=0（trade）约束
    forbidden_for_guild = compute_higher_priority_forbidden_items(
        rows,
        caller_rank=1,
        caller_source_id="guild.order:recruit",
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    # 电机 -> 木板, 电线 -> 铜锭 -> 淡水
    # 海鲜披萨 -> 小麦 -> 小麦种子, 番茄 -> 番茄种子, 生鱼片
    expected_from_trade = {
        "电机",
        "木板",
        "电线",
        "铜锭",
        "淡水",
        "海鲜披萨",
        "小麦",
        "小麦种子",
        "番茄",
        "番茄种子",
        "生鱼片",
    }
    assert forbidden_for_guild == expected_from_trade
    # 严格排除全部 7 类基础原料与赛季受限原种
    assert forbidden_for_guild.isdisjoint(GATHERABLE_RAW_MATERIALS.keys())
    assert forbidden_for_guild.isdisjoint(RESTRICTED_RAW_MATERIALS)
    # 不包含同级或更低优先级行（guild 的烤鱼、resident 的面包）
    assert "烤鱼" not in forbidden_for_guild
    assert "面包" not in forbidden_for_guild

    # rank=2（resident）同时受 trade(0) 与 guild(1) 约束
    forbidden_for_resident = compute_higher_priority_forbidden_items(
        rows,
        caller_rank=2,
        caller_source_id="island.resident:deliver",
    )
    assert expected_from_trade | {"烤鱼"} == forbidden_for_resident
    assert forbidden_for_resident.isdisjoint(GATHERABLE_RAW_MATERIALS.keys())


def test_forbidden_items_never_includes_direct_gatherable_or_restricted_raw_and_handles_custom_seed() -> None:
    custom_recipes = {
        "木材": RecipeNode(item="木材", category="gatherable", gather_method="拾荒"),
        "绿洲原种": RecipeNode(item="绿洲原种", category="restricted_raw"),
        "营养剂": RecipeNode(
            item="营养剂",
            category="crafted",
            building_official="药品厂",
            ingredients=(("木材", 2),),
        ),
        "特选麦种": RecipeNode(
            item="特选麦种",
            category="crafted",
            building_official="选种厂",
            ingredients=(("绿洲原种", 500), ("营养剂", 1)),
        ),
        "特选小麦": RecipeNode(
            item="特选小麦",
            category="crop",
            building_official="农田",
            yield_per_batch=5,
            ingredients=(("特选麦种", 1),),
        ),
    }
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"木材": 50, "鱼": 20, "绿洲原种": 1000, "特选小麦": 5, "未知活动礼盒": 1},
        ),
    )

    forbidden = compute_higher_priority_forbidden_items(
        rows,
        caller_rank=1,
        recipes=custom_recipes,
    )
    # 7 类基础原料与受限原种即使被直接登记也绝不进入禁耗集合
    assert "木材" not in forbidden
    assert "鱼" not in forbidden
    assert "绿洲原种" not in forbidden
    # 农作物 -> 选种厂种子 -> 上游制作材料 全部准确包含，且未映射物品自身保留
    assert forbidden == frozenset({"特选小麦", "特选麦种", "营养剂", "未知活动礼盒"})


def test_forbidden_items_excludes_caller_source_id_even_if_rank_is_lower() -> None:
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"木板": 5},
        ),
    )
    assert (
        compute_higher_priority_forbidden_items(
            rows,
            caller_rank=2,
            caller_source_id="island.cargo:berth_1",
        )
        == frozenset()
    )


# ===========================================================================
# 3. 纯函数按优先级逐行抵扣与多级配方展开（compute_priority_deducted_demands）
# ===========================================================================


def test_priority_deducted_demands_worked_example_and_stop_when_satisfied() -> None:
    """验收核心算例：实有木板 3、高优需 5、低优需 3 -> 净需造 5；库存+在产达 8 -> 净需造 0。"""
    table = ModuleDemandTable()
    table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
    table.set_demands("island.resident:deliver", {"木板": 3}, demand_source="resident")
    rows = table.active_rows(demand_priority=("trade", "guild", "resident", "factory"))

    plan = compute_priority_deducted_demands(
        rows,
        stock={"木板": 3},
        in_progress={},
    )
    assert isinstance(plan, PriorityDeductedDemandPlan)
    assert plan.direct_net_demands == {"木板": 5}
    assert plan.crafted_net_demands == {"木板": 5}
    assert plan.crafted_by_building == {"建材厂": {"木板": 5}}
    assert plan.item_best_priority_rank["木板"] == 0
    assert plan.item_sources["木板"] == ("island.cargo:berth_1", "island.resident:deliver")
    assert len(plan.row_results) == 2
    assert dict(plan.row_results[0].direct_net_demands) == {"木板": 2}
    assert dict(plan.row_results[1].direct_net_demands) == {"木板": 3}

    # 库存 3 + 在产 5 = 8 -> 高低优净需造量全部归零
    plan_satisfied = compute_priority_deducted_demands(
        rows,
        stock={"木板": 3},
        in_progress={"木板": 5},
    )
    assert dict(plan_satisfied.direct_net_demands) == {}
    assert dict(plan_satisfied.crafted_net_demands) == {}
    assert dict(plan_satisfied.row_results[0].direct_net_demands) == {}
    assert dict(plan_satisfied.row_results[1].direct_net_demands) == {}


def test_priority_deducted_demands_top_down_multi_level_without_double_deduction() -> None:
    """多级配方展开不重复扣减已在产父配方原料，并正确折算农作物地块与选种厂种子。"""
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"海鲜披萨": 2},
        ),
    )
    # 1 份海鲜披萨已在产 -> 仅展开剩余 1 份净需（需小麦 6、番茄 6、生鱼片 6）
    plan = compute_priority_deducted_demands(
        rows,
        stock={"生鱼片": 2, "小麦": 1, "小麦种子": 1},
        in_progress={"海鲜披萨": 1},
    )
    assert dict(plan.direct_net_demands) == {"海鲜披萨": 1}
    # 生鱼片：6 - 2 = 4；小麦：6 - 1 = 5（1 块地 -> 1 颗小麦种子，已有 1 颗 -> 0 净需）；
    # 番茄：6（2 块地 -> 2 颗番茄种子）
    assert dict(plan.crop_net_demands) == {"小麦": 5, "番茄": 6}
    assert dict(plan.crop_plots_needed) == {"小麦": 1, "番茄": 2}
    assert dict(plan.crafted_net_demands) == {
        "海鲜披萨": 1,
        "生鱼片": 4,
        "番茄种子": 2,
    }
    assert "小麦种子" not in plan.crafted_net_demands
    assert dict(plan.crafted_by_building["海产厨房"]) == {"海鲜披萨": 1}
    assert dict(plan.crafted_by_building["切鱼厂"]) == {"生鱼片": 4}
    assert dict(plan.crafted_by_building["选种厂"]) == {"番茄种子": 2}

    # 关闭 expand_crop_to_seed 时，不从农作物自动派生种子需求（留给 farm 独立行登记）
    plan_no_seed_expand = compute_priority_deducted_demands(
        rows,
        stock={"生鱼片": 2, "小麦": 1},
        in_progress={"海鲜披萨": 1},
        expand_crop_to_seed=False,
    )
    assert dict(plan_no_seed_expand.crop_net_demands) == {"小麦": 5, "番茄": 6}
    assert dict(plan_no_seed_expand.crafted_net_demands) == {
        "海鲜披萨": 1,
        "生鱼片": 4,
    }


def test_priority_deducted_demands_cross_row_intermediate_and_crop_plot_batching() -> None:
    """跨优先级行消耗共享中间制作材料，且跨行农作物按单块地产出 5 份无重复计数地块。"""
    table = ModuleDemandTable()
    # 电机需 10 木板 + 1 电线(1 铜锭 -> 7 淡水)；小麦 3 份
    table.set_demands("island.cargo:berth_1", {"电机": 1, "小麦": 3}, demand_source="trade")
    table.set_demands("island.resident:deliver", {"木板": 4, "小麦": 2}, demand_source="resident")
    rows = table.active_rows(demand_priority=("trade", "guild", "resident", "factory"))

    plan = compute_priority_deducted_demands(
        rows,
        stock={"木板": 6, "淡水": 2},
        in_progress={},
    )
    # 木板：高优 10 扣完 6 剩净需 4（rank 0），低优 4 剩净需 4（rank 2） -> 总 8、最佳顺位 0
    assert plan.crafted_net_demands["木板"] == 8
    assert plan.item_best_priority_rank["木板"] == 0
    assert plan.item_sources["木板"] == ("island.cargo:berth_1", "island.resident:deliver")
    assert plan.crafted_net_demands["电线"] == 1
    assert plan.crafted_net_demands["铜锭"] == 1
    assert plan.crafted_net_demands["淡水"] == 5

    # 小麦：高优 3 + 低优 2 = 5 份 -> 总共仅需 1 块地、1 颗小麦种子（不误算成 2 颗）
    assert plan.crop_net_demands["小麦"] == 5
    assert plan.crop_plots_needed["小麦"] == 1
    assert plan.crafted_net_demands["小麦种子"] == 1
    assert plan.item_best_priority_rank["小麦种子"] == 0


# ===========================================================================
# 4. 过渡期 SharedResourceLedger 单向镜像桥接与上下文挂载
# ===========================================================================


def test_ledger_one_way_mirror_bridge_respects_direct_writers() -> None:
    from backend.engine.core import (
        CycleContext,
        ModuleDemandTable as ExportedDemandTable,
        SharedResourceLedger,
        TaskExecutionContext,
        build_default_module_registry,
    )

    assert ExportedDemandTable is ModuleDemandTable

    cfg = _base_cfg()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    registry = build_default_module_registry()
    proj = project_scheduling_config(cfg, module_registry=registry)

    demand_table = ModuleDemandTable(registry=registry)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=proj,
        desired_config=cfg,
        demand_table=demand_table,
    )
    assert ledger.demand_table is demand_table

    # 1. 旧调用方通过 set_task_demands 写入 -> 自动单向镜像至 demand_table
    ledger.set_task_demands("guild.order:recruit", {"烤鱼": 4})
    assert demand_table.get_demands("guild.order:recruit") == {"烤鱼": 4}
    assert demand_table.get_entry("guild.order:recruit") is not None
    assert demand_table.get_entry("guild.order:recruit").demand_source == "guild"  # type: ignore[union-attr]

    # 2. 旧调用方通过 set_task_net_deficits 写入 + 实测库存基线校准 -> 镜像同步更新
    ledger.set_task_net_deficits("island.cargo:berth_1", {"木板": 5})
    assert demand_table.get_demands("island.cargo:berth_1") == {"木板": 5}
    ledger.observe_live_stock("木板", 3)
    assert demand_table.get_demands("island.cargo:berth_1") == {"木板": 8}

    # 3. 新调用方直接写入 demand_table -> 覆盖镜像并升级为 direct 归属，后续旧账本写/撤/清均不覆盖
    demand_table.set_demands("island.resident:deliver", {"面包": 6}, demand_source="resident")
    ledger.set_task_demands("island.resident:deliver", {"面包": 1})
    assert demand_table.get_demands("island.resident:deliver") == {"面包": 6}
    ledger.revoke_task_demands("island.resident:deliver")
    assert demand_table.get_demands("island.resident:deliver") == {"面包": 6}

    # 4. 旧调用方撤销自身镜像行 -> 镜像行被删除
    ledger.revoke_task_demands("guild.order:recruit")
    assert not demand_table.has_source("guild.order:recruit")

    # 5. mark_stale(clear_demands=True) 仅清理镜像行，保留 direct 写入行
    ledger.mark_stale(clear_demands=True)
    assert not demand_table.has_source("island.cargo:berth_1")
    assert demand_table.get_demands("island.resident:deliver") == {"面包": 6}

    # 6. TaskExecutionContext / CycleContext 透传共享 demand_table 引用
    tctx = TaskExecutionContext.standalone(demand_table=demand_table)
    assert tctx.demand_table is demand_table
    cctx = CycleContext(
        account_id=1,
        epoch="ep-mirror",
        day_key="2026-12-20",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        demand_table=demand_table,
    )
    assert cctx.demand_table is demand_table
    assert cctx.to_task_context().demand_table is demand_table
