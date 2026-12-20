"""工单 #126 回归测试：农田 P3 默认档、共享账本双轨拆账、P1 优先级继承/回落与解除 automatic 压制。"""

from __future__ import annotations

from typing import Any

from backend.engine.core import build_default_module_registry
from backend.engine.core.contracts import PriorityTier, TaskRole
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.scheduling_projector import (
    compute_topological_net_gaps,
    project_scheduling_config,
)
from backend.schema.assets import load_static_asset_bundle


def _farm_config(plant_mode: str) -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = plant_mode
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["demandPriority"] = ["trade"]
    return cfg


def test_farm_replant_defaults_to_p3_tail_while_harvest_stays_bootstrap() -> None:
    """island.farm:replant 默认档位下沉 P3 末尾，island.farm:harvest 保持 bootstrap 前置建账。"""
    reg = build_default_module_registry()

    replant = reg.get_task("island.farm:replant")
    assert replant is not None
    assert replant.role is TaskRole.PRODUCER
    assert replant.default_tier is PriorityTier.P3
    assert replant.default_order == 100

    harvest = reg.get_task("island.farm:harvest")
    assert harvest is not None
    assert harvest.role is TaskRole.BOOTSTRAP

    # 未自定义 basic.taskPriorities 时，默认档位视图将农田补种排在 P3 末尾（三大补采之后）
    from backend.schema.task_priorities import (
        load_task_priorities_spec,
        resolve_effective_task_priority_tiers,
    )

    spec = load_task_priorities_spec()
    tiers = resolve_effective_task_priority_tiers({}, spec)
    assert "island.farm:replant" not in tiers["P2"]
    assert "island.farm:replant" in tiers["P3"]
    # 农田补种仍排在三大补采之后（后续仅紧接 5 项 P3 末尾激励广告任务）
    assert tiers["P3"].index("island.farm:replant") > tiers["P3"].index("island.gather.diving:collect")


def test_dual_track_crop_gap_split_rigid_external_vs_idle_watermark() -> None:
    """custom/automatic 空闲水位缺口在外部请求结算后进入 idle_farm_crop_gaps，绝不混入刚性 farm_crop_gaps。"""
    # custom：外部订单小麦进入刚性层，玉米水位进入空闲层
    cfg_custom = _farm_config("custom")
    cfg_custom["island"]["farm"]["cropSettings"] = [
        {"itemId": "玉米", "priority": 1, "stock": 25},
        {"itemId": "大豆", "priority": 2, "stock": 0},
    ]
    plan_custom = compute_topological_net_gaps(
        project_scheduling_config(cfg_custom),
        demands_by_source={"trade": {"小麦": 12}},
        inventory={"玉米": 10},
        in_production={"玉米": 5},
    )
    assert plan_custom.farm_crop_gaps["小麦"].net_gap == 12
    assert plan_custom.farm_crop_gaps["小麦"].plots_needed == 3
    assert "玉米" not in plan_custom.farm_crop_gaps
    assert plan_custom.idle_farm_crop_gaps["玉米"].net_gap == 10
    assert plan_custom.idle_farm_crop_gaps["玉米"].plots_needed == 2
    # 空闲水位不传播来源顺位（绝不触发优先级继承）
    assert "玉米" not in plan_custom.item_sources
    assert "玉米" not in plan_custom.item_best_source_rank

    # automatic：外部订单小麦进入刚性层，全部已解锁农作物满仓进入空闲层（cap = 50 × 5 = 250）
    cfg_auto = _farm_config("automatic")
    plan_auto = compute_topological_net_gaps(
        project_scheduling_config(cfg_auto),
        demands_by_source={"trade": {"小麦": 12}},
        inventory={"小麦": 2},
    )
    assert plan_auto.farm_crop_gaps["小麦"].net_gap == 10
    assert plan_auto.farm_crop_gaps["小麦"].plots_needed == 2
    assert plan_auto.idle_farm_crop_gaps["小麦"].net_gap == 250
    assert plan_auto.idle_farm_crop_gaps["玉米"].net_gap == 250
    # 刚性缺口传播来源顺位；空闲满仓缺口不传播来源顺位
    assert plan_auto.item_sources["小麦"] == ("trade",)
    assert "玉米" not in plan_auto.item_sources


def test_farm_replant_keeps_static_tier_without_priority_inheritance() -> None:
    """ADR-0027 退役跨模块优先级继承后：外部农作物需求写入 ModuleDemandTable，农田补种始终保持静态配置档位。"""
    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.core.scheduler import TaskScheduler

    reg = build_default_module_registry()
    replant = reg.get_task("island.farm:replant")
    assert replant is not None

    cfg = _farm_config("demand")
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"玉米种子": 1}, in_progress={})
    demand_table = ModuleDemandTable(registry=reg)
    demand_table.set_demands("island.cargo:berth_1", {"玉米": 5}, demand_source="trade")

    assert not hasattr(ledger, "derive_supply_inheritance")
    assert not hasattr(ledger, "gap_plan")

    sched = TaskScheduler(registry=reg, ledger=ledger, demand_table=demand_table)
    from backend.engine.core.context import CycleContext
    import asyncio

    ctx = CycleContext(
        account_id=1,
        epoch="ep-farm-static",
        day_key="2026-12-20",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        ledger=ledger,
        demand_table=demand_table,
    )
    asyncio.run(sched.hydrate(ctx))
    view = sched.get_task_view("island.farm:replant")
    assert view.configured_tier is replant.default_tier
    assert view.effective_tier is view.configured_tier


def test_automatic_mode_no_longer_suppresses_seed_factory_and_schema_zero_new_fields() -> None:
    """automatic 模式不再压制选种厂逐种备货与缺种借用；配置 Schema 零新增字段。"""
    cfg = _farm_config("automatic")
    cfg["island"]["factory"]["seedRestock"] = True
    proj = project_scheduling_config(cfg)

    assert proj.farm.use_seed_factory_on_shortage is True
    assert proj.factory.seed_factory.farm_on_demand_seed_enabled is True
    assert proj.factory.seed_factory.per_seed_restock_enabled is True
    assert proj.factory.seed_factory.suppressed_by_farm_automatic is False

    # 静态 Schema 当前基线为 681 字段（农田本身零新增字段）
    assets = load_static_asset_bundle()
    assert assets.schema.get("fieldCount") == 681
