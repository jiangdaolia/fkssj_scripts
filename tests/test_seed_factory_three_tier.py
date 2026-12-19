"""工单 #127 与农田/选种厂解耦回归测试：选种厂三层产能分配规划器、island.factory:produce 统一接管与进度账本 0 点击跳检。

覆盖范围（ADR-0017）：
1. 三层排产顺序（刚性请求 -> 农田喂田 -> 全品类满仓）与低库存均衡轮流排产；
2. 移出/留禁 disabledFactories 双态（满仓 vs 保护绿洲原种的逐种水位/缺种借用）；
3. 未解锁灰格/满仓跳过、动态库存上限截断、至多 6 槽有界；
4. island.factory:produce 选种厂排产分支（三层顺序、双态、满槽/绿洲原种不足静默收敛、灰格跳过）；
5. 选种厂纳入 factory_progress_ledger 动态层与 next_claim_at_ms 0 点击跳检（满槽跳过、到期唤醒、缺原种不误阻断）；
6. 「工厂」卡片运行快照投射选种厂模式与三层排产明细。
"""

from __future__ import annotations

import asyncio
from typing import Any


from backend.engine.core.context import CycleContext
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import BuildingQueueState
from backend.engine.modules.island.factory import (
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
)
from backend.engine.modules.island.factory_unified.skip_gate import (
    evaluate_produce_skip_decision,
)
from backend.engine.modules.island.farm import IslandFarmModule
from backend.engine.pipeline_types import FactoryBuildingSnapshot
from backend.engine.recipe_dag import CropNetGap
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.seed_factory_planner import (
    plan_seed_factory_three_tier,
)
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _cfg() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _enable_factory(cfg: dict[str, Any], *, produce: bool = True) -> dict[str, Any]:
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = produce
    return cfg


def _make_factory_panel_frame(store: VisionTemplateStore) -> Any:
    return synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(64, 76, 96))


# ===========================================================================
# 1. 纯领域规划器
# ===========================================================================


def test_planner_three_tier_order_and_balanced_round_robin() -> None:
    """刚性请求按最高来源顺位排最前，农田喂田次之，全品类满仓按总存量从低到高轮流排产。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 10, "玉米种子": 5, "番茄种子": 0},
        seed_in_production={},
        rigid_farm_seed_demands={"番茄种子": 1},
        idle_farm_crop_gaps={
            "玉米": CropNetGap(crop="玉米", net_gap=10, plots_needed=6, seed_item="玉米种子"),
        },
        crop_stock_total={"玉米": 5},
        unlocked_seeds=["小麦种子", "玉米种子", "番茄种子"],
        item_best_source_rank={"番茄种子": 0, "番茄": 0},
        max_queue_slots=6,
    )

    # 第一层刚性请求永远最前；第二层农田喂田次之；第三层全品类满仓最后
    tiers = [e.tier for e in plan.entries]
    assert tiers[0] == "rigid"
    assert plan.entries[0].quantity == 1
    assert tiers.index("farm_feed") < tiers.index("full_restock")
    assert plan.total_quantity == 6


def test_planner_regular_restock_fills_unlocked_to_keep_stock_balanced() -> None:
    """移出 disabledFactories：第三层按 min(keepStock, stockCap) 均衡补满已解锁种子。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 10, "玉米种子": 12, "土豆种子": 14},
        unlocked_seeds=["小麦种子", "玉米种子", "土豆种子"],
        max_queue_slots=6,
    )
    assert plan.mode == "regular_restock"
    assert plan.target_cap == 50
    assert plan.quantities_by_seed() == {"小麦种子": 2, "玉米种子": 2, "土豆种子": 2}


def test_planner_dual_track_protects_oasis_per_seed_and_demand_min() -> None:
    """留禁 disabledFactories：仅按逐种 seedStock 水位与缺种借用 seedStockMin 排产，绝不盲补 50。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStockMin"] = 2
    cfg["island"]["factory"]["seedStock"] = {
        "小麦种子": 5,
        "玉米种子": 0,
        "土豆种子": 8,
    }
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 玉米种子缺种借用：需求 2 颗 + seedStockMin 2 -> 目标 4；其余只按逐种水位
    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 4, "玉米种子": 0, "土豆种子": 6},
        seed_in_production={},
        rigid_farm_seed_demands={"玉米种子": 2},
        unlocked_seeds=["小麦种子", "玉米种子", "土豆种子"],
        max_queue_slots=6,
    )
    assert plan.mode == "dual_track_protected"
    qty = plan.quantities_by_seed()
    assert qty["玉米种子"] == 4  # 刚性 2 + 缺种借用下限 2
    assert qty["小麦种子"] == 1  # 5 - 4
    assert qty["土豆种子"] == 1  # 8 - 6（剩余 1 槽均衡轮补）
    assert plan.total_quantity == 6


def test_planner_skips_locked_gray_cells_and_full_seeds() -> None:
    """未解锁灰格与已达库存上限的种子绝不入队。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 50, "玉米种子": 0, "土豆种子": 5},
        unlocked_seeds=["小麦种子", "土豆种子"],  # 玉米种子未解锁灰格
        max_queue_slots=6,
    )
    qty = plan.quantities_by_seed()
    assert "玉米种子" not in qty  # 未解锁灰格
    assert "小麦种子" not in qty  # 已满 50
    assert qty == {"土豆种子": 6}  # 仅剩土豆种子未满，至多 6 槽连续轮补


def test_planner_dynamic_stock_cap_clamps_target_and_queue() -> None:
    """实机动态 stock_cap 约束目标水位与入队数量。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 80
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 6},
        unlocked_seeds=["小麦种子"],
        stock_cap=8,
        max_queue_slots=6,
    )
    assert plan.target_cap == 8
    assert plan.quantities_by_seed() == {"小麦种子": 2}  # 8 - 6


# ===========================================================================
# 2. island.factory:produce 选种厂排产分支
# ===========================================================================


def _produce_harness(
    cfg: dict[str, Any],
    *,
    factories: dict[str, FactoryBuildingSnapshot],
    unlocked_by_building: dict[str, list[str]] | None = None,
    init_stock: dict[str, int] | None = None,
) -> Any:
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)

    mod = IslandFactoryModule()
    farm_mod = IslandFarmModule()
    reg = ModuleRegistry([mod, farm_mod])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    ring = list(factories.keys())
    ui = {"screen": "hud", "idx": 0, "last_item": ""}
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{ui['idx']}" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["idx"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["idx"] = (ui["idx"] + 1) % len(ring)
            ui["last_item"] = ""
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine(f"{ring[ui['idx']]} 3级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    snap = {
        "factories": dict(factories),
        "visited_buildings": tuple(factories.keys()),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {k: v.free_slots for k, v in factories.items()},
        "unlocked_items_by_building": unlocked_by_building or {},
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    return harness, produce_unit, runner, snap, (init_stock or {})


def test_produce_seed_factory_three_tier_dual_state_and_order() -> None:
    """produce 选种厂排产分支与纯规划器同源：刚性种子入 long_mandatory，喂田/满仓入 long_idle。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True

    factories = {
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=3,
            stock={"小麦种子": 0, "番茄种子": 0},
            free_slots=6,
        ),
    }
    harness, unit, runner, snap, init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["小麦种子", "番茄种子"]},
        init_stock={
            "小麦种子": 0,
            "番茄种子": 0,
            "绿洲原种": 100_000,
        },
    )
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_demands={"番茄": 10},  # 刚性外部番茄缺口 -> 番茄种子 plots_needed=2
            inject_facts={
                FACT_FACTORY_SNAPSHOT: snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 0,
                        "predicted_instant_items": [],
                    },
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    bmap = out["buildings"]
    seed_b = bmap["选种厂"]
    # 第一层刚性请求番茄种子×2 优先入 long_mandatory_queued
    assert seed_b.long_mandatory_queued.get("番茄种子", 0) == 2
    # 第三层剩余空槽均衡补满已解锁小麦/番茄种子（小麦库存 0 最低优先）
    assert seed_b.long_idle_queued.get("小麦种子", 0) >= 1
    assert out["seed_factory_plan"]["mode"] == "regular_restock"


def test_produce_seed_factory_full_slots_silent_converge() -> None:
    """选种厂 6 槽全满时静默收敛，不触发降级/熔断。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    factories = {
        "材料厂": FactoryBuildingSnapshot(
            official_name="材料厂",
            short_name="材料厂",
            level=3,
            stock={"布匹": 0},
            free_slots=6,
        ),
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=3,
            stock={"小麦种子": 0},
            free_slots=0,
        ),
    }
    harness, unit, runner, snap, init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["小麦种子"]},
        init_stock={"小麦种子": 0, "绿洲原种": 100_000, "碎布": 2000},
    )
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: snap},
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["buildings"]["选种厂"].free_slots_after == 0
    # 满槽静默收敛：无排产
    assert out["seed_factory_queued"] == {}
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_produce_seed_factory_oasis_shortage_silent_converge() -> None:
    """绿洲原种不足时静默收敛退出，不误触发降级。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    factories = {
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=3,
            stock={"小麦种子": 0},
            free_slots=6,
        ),
    }
    harness, unit, runner, snap, init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["小麦种子"]},
        init_stock={"小麦种子": 0, "绿洲原种": 100},  # 不足 1700
    )
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: snap},
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["seed_factory_queued"] == {}
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_factory_card_projects_seed_factory_mode_and_plan() -> None:
    """「工厂」卡片运行快照准确投射选种厂模式与三层排产明细。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg)
    mod = IslandFactoryModule()
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-seed-card-127",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={},
        now_ms=1_765_800_000_000,
    )
    ctx.executed_tasks.append("island.factory:produce")
    ctx.set_module_output(
        "island.factory:produce",
        {
            "seed_factory_plan": {
                "mode": "regular_restock",
                "targetCap": 50,
                "totalQuantity": 3,
                "entries": [
                    {
                        "seed": "番茄种子",
                        "quantity": 2,
                        "tier": "rigid",
                        "tierLabel": "刚性请求",
                        "reason": "外部消费请求刚性缺口种子",
                    },
                    {
                        "seed": "小麦种子",
                        "quantity": 1,
                        "tier": "full_restock",
                        "tierLabel": "全品类满仓",
                        "reason": "全品类种子均衡囤满",
                    },
                ],
            },
            "seed_factory_queued": {"番茄种子": 2, "小麦种子": 1},
        },
    )
    card = mod.build_card(ctx)
    assert card.card_name == "工厂"
    table_ids = [t["id"] for t in card.tables]
    assert "seed_factory_plan" in table_ids
    assert any(kv["label"] == "选种厂模式" for kv in card.kv_list)
    assert any(kv["label"] == "选种厂排产" for kv in card.kv_list)
    seed_table = next(t for t in card.tables if t["id"] == "seed_factory_plan")
    assert [r["seed"] for r in seed_table["rows"]] == ["番茄种子", "小麦种子"]


# ===========================================================================
# 3. 选种厂归口工厂进度账本动态层与 0 点击跳检（next_claim_at_ms）
# ===========================================================================


def test_seed_factory_records_dynamic_progress_and_enables_zero_click_skip_until_due() -> None:
    """选种厂在 island.factory:produce 排满 6/6 后写入进度账本动态层与 next_claim_at_ms；
    未到期时第 0 步 0 点击跳过并返回选种厂到期时间，到期后自动放行进厂收种。
    """
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {"小麦种子": 6}
    # 其余工厂全部禁用，仅保留选种厂参与检验
    cfg["island"]["factory"]["disabledFactories"] = [
        "金属厂", "材料厂", "建材厂", "切鱼厂", "海水厂", "海产厨房",
        "服装作坊", "家具作坊", "玩具厂", "日用品厂", "饰品厂", "药品厂",
        "军工厂", "农作物厨房", "种子厂",
    ]
    factories = {
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=5,
            stock={"小麦种子": 0},
            in_progress={},
            queue_occupied=0,
            queue_capacity=6,
            free_slots=6,
            stock_cap=50,
        )
    }
    harness, unit, runner, snap, init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["小麦种子"]},
        init_stock={"绿洲原种": 100_000, "小麦种子": 0},
    )
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: snap,
                FACT_BASIC_FIXED_REDUCTION: {"fixedReductionSeconds": 0, "calibrated": True},
            },
        )
    )
    assert rep.ok is True

    state = resolve_factory_progress_state(harness.ctx)
    assert state.dynamic.calibrated is True
    sf_dyn = state.dynamic.buildings.get("选种厂")
    assert sf_dyn is not None
    assert len(sf_dyn.queue_slots) == 6
    assert all(s == "小麦种子" for s in sf_dyn.queue_slots)
    assert sf_dyn.next_claim_at_ms is not None
    assert sf_dyn.next_claim_at_ms > harness.ctx.now_ms()

    # 未到期：第 0 步 0 点击跳过，且唤醒时间对齐选种厂 next_claim_at_ms
    proj = project_scheduling_config(cfg)
    skip_before = evaluate_produce_skip_decision(harness.ctx, state, proj=proj)
    assert skip_before.should_skip is True
    assert skip_before.short_circuit_kind == "progress_skip"
    assert skip_before.next_wakeup_ms == sf_dyn.next_claim_at_ms

    # 时间推进到到期后：不再跳过，触发进厂收种
    harness.ctx.now_ms = lambda: int(sf_dyn.next_claim_at_ms) + 1000  # type: ignore[assignment]
    skip_after = evaluate_produce_skip_decision(harness.ctx, state, proj=proj)
    assert skip_after.should_skip is False


def test_seed_factory_oasis_shortage_does_not_block_zero_click_skip() -> None:
    """已观测到绿洲原种不足以生产计划中任何一颗种子时，选种厂不误阻断第 0 步 0 点击跳过。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = [
        "金属厂", "材料厂", "建材厂", "切鱼厂", "海水厂", "海产厨房",
        "服装作坊", "家具作坊", "玩具厂", "日用品厂", "饰品厂", "药品厂",
        "军工厂", "农作物厨房", "种子厂",
    ]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {"番茄种子": 10}
    factories = {
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=5,
            stock={"番茄种子": 0},
            in_progress={"番茄种子": 2},
            queue_occupied=2,
            queue_capacity=6,
            free_slots=4,
            stock_cap=50,
        )
    }
    harness, _unit, _runner, _snap, _init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["番茄种子"]},
        init_stock={"绿洲原种": 500, "番茄种子": 0},
    )
    harness.ledger.set_inventory_snapshot(stock={"绿洲原种": 500, "番茄种子": 0})
    state = resolve_factory_progress_state(harness.ctx)
    now_ms = harness.ctx.now_ms()
    state.dynamic.calibrated = True
    state.dynamic.dirty_reason = None
    state.dynamic.stock["绿洲原种"] = 500
    state.dynamic.stock["番茄种子"] = 0
    state.daily.unlocked_items_by_building["选种厂"] = ("番茄种子",)
    state.dynamic.buildings["选种厂"] = BuildingQueueState(
        official_name="选种厂",
        queue_slots=("番茄种子", "番茄种子"),
        slot1_remaining_s=1800.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=5,
        next_claim_at_ms=now_ms + 1_800_000,
    )
    proj = project_scheduling_config(cfg)
    decision = evaluate_produce_skip_decision(harness.ctx, state, proj=proj)
    assert decision.should_skip is True
    assert decision.short_circuit_kind == "progress_skip"
    assert decision.next_wakeup_ms == now_ms + 1_800_000


def test_farm_seed_factory_flag_requires_factory_enabled_and_never_deadlocks_waiting() -> None:
    """island.farm.seedFactory 语义收归工厂模块：关闭工厂总开关时，选种厂不启用排产且农田不死等 waiting_resource。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.modules.island.farm import FACT_FARM_PLOTS
    from backend.engine.pipeline_types import FarmHarvestSnapshot

    cfg = _cfg()
    cfg["island"]["factory"]["enabled"] = False
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True

    proj = project_scheduling_config(cfg)
    assert proj.farm.use_seed_factory_on_shortage is True
    assert proj.factory.seed_factory.farm_on_demand_seed_enabled is False
    sf_policy = proj.factory.get_building("选种厂")
    assert sf_policy is not None and sf_policy.produce_enabled is False

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    unit = reg.get_task_unit("island.farm:replant")
    assert unit is not None
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=2,
        crop_stock={"玉米": 0},
        seed_stock={"玉米种子": 0},
    )
    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"玉米": 0, "玉米种子": 0, "绿洲原种": 10_000},
            inject_demands={"玉米": 10},
            inject_facts={FACT_FARM_PLOTS: snap},
        )
    )
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert not harness.bundle.raw_input.clicks


def test_real_engine_earliest_claim_includes_seed_factory_when_borrowed_despite_disabled_list() -> None:
    """种子厂位于 disabledFactories 但开启按需借用/逐种补种时，其 next_claim_at_ms 正常参与最短唤醒计算。"""
    from types import SimpleNamespace
    from backend.engine.real_engine import RealExecutionEngine

    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "材料厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {"小麦种子": 10}

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    state = resolve_factory_progress_state(harness.ctx)
    now_ms = 1_765_800_000_000
    state.dynamic.calibrated = True
    state.dynamic.dirty_reason = None
    state.dynamic.buildings["选种厂"] = BuildingQueueState(
        official_name="选种厂",
        queue_slots=("小麦种子",),
        slot1_remaining_s=1200.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=5,
        next_claim_at_ms=now_ms + 1_200_000,
    )
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("绳子",),
        slot1_remaining_s=300.0,
        recorded_at_ms=now_ms,
        queue_capacity=6,
        level=5,
        next_claim_at_ms=now_ms + 300_000,
    )
    session = SimpleNamespace(
        modular_ctx=harness.ctx,
        desired_config=cfg,
        scheduler=None,
    )
    engine = RealExecutionEngine.__new__(RealExecutionEngine)
    # 材料厂真禁用被过滤，选种厂因 seedRestock=True 实际可排产，应返回选种厂到期时间
    earliest = engine._resolve_factory_earliest_claim_ms(session, now_ms=now_ms)
    assert earliest == now_ms + 1_200_000
