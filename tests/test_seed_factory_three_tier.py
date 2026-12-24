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
    """移出 disabledFactories：第三层按 min(keepStock, stockCap) 及相对水位升序拉齐已解锁种子。"""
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
    # 相对水位动态拉齐：10/50 补 4 至 14/50、12/50 补 2 至 14/50，与 14/50 拉齐
    assert plan.quantities_by_seed() == {"小麦种子": 4, "玉米种子": 2}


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
    # 第一层刚性请求番茄种子（40 分钟 > 5 分钟）优先入 long_mandatory_queued，
    # 且遵循 ADR-0024 <= 5 分钟封顶：单件 > 5 分钟空厂仅排 1 槽即停，不再塞满 6/6 槽
    assert seed_b.long_mandatory_queued == {"番茄种子": 1}
    assert seed_b.long_idle_queued == {}
    assert seed_b.free_slots_after == 5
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
    # 小麦种子单件 30 分钟 (> 5 分钟) 遵循 ADR-0024 封顶：空厂仅排 1 槽即停
    assert len(sf_dyn.queue_slots) == 1
    assert sf_dyn.queue_slots == ("小麦种子",)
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
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.persistent_schedule is True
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


# ===========================================================================
# 4. 工单 #191（ADR-0026）：秒产不受 6 槽截断、<= 5 分钟封顶、相对水位与 < 5s 判空
# ===========================================================================


def test_191_planner_empty_queue_instant_seed_fills_full_deficit_past_6_slots() -> None:
    """空队列时已知秒产种子不受 6 槽截断，缺 20/40 颗一次全补满，且不挤占长耗时 6 槽容量。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 30, "玉米种子": 10, "番茄种子": 5},
        unlocked_seeds=["小麦种子", "玉米种子", "番茄种子"],
        max_queue_slots=6,
        instant_seeds={"小麦种子", "玉米种子"},
        is_queue_empty=True,
        available_oasis=200_000,
        daily_known_durations_s={"番茄种子": 2400.0},
        max_batch_seconds=300.0,
    )
    qty = plan.quantities_by_seed()
    assert qty["小麦种子"] == 20  # 50 - 30，不受 6 槽截断
    assert qty["玉米种子"] == 40  # 50 - 10，不受 6 槽截断
    assert qty["番茄种子"] == 1  # 长耗时 > 5 分钟空厂仅排 1 槽即停
    assert all(e.is_instant for e in plan.instant_entries)
    assert [e.seed for e in plan.queued_entries] == ["番茄种子"]


def test_191_planner_instant_seed_respects_disabled_vs_enabled_oasis_protection() -> None:
    """留禁种子厂时已知秒产种子仍严格受 seedStock 限流；移出禁用时一次补满 50/50。"""
    cfg_disabled = _enable_factory(_cfg())
    cfg_disabled["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg_disabled["island"]["factory"]["seedRestock"] = True
    cfg_disabled["island"]["factory"]["seedStock"] = {"小麦种子": 18, "玉米种子": 0}
    proj_dis = project_scheduling_config(cfg_disabled, native_stock_cap=50)

    plan_dis = plan_seed_factory_three_tier(
        proj_dis,
        seed_inventory={"小麦种子": 2, "玉米种子": 0},
        unlocked_seeds=["小麦种子", "玉米种子"],
        instant_seeds={"小麦种子", "玉米种子"},
        is_queue_empty=True,
        available_oasis=200_000,
    )
    assert plan_dis.mode == "dual_track_protected"
    # 小麦种子仅补至 seedStock=18（缺 16 颗 > 6 槽也一次补足），玉米种子水位为 0 不盲补
    assert plan_dis.quantities_by_seed() == {"小麦种子": 16}

    cfg_open = _enable_factory(_cfg())
    cfg_open["island"]["factory"]["disabledFactories"] = []
    cfg_open["island"]["factory"]["keepStock"] = 50
    proj_open = project_scheduling_config(cfg_open, native_stock_cap=50)
    plan_open = plan_seed_factory_three_tier(
        proj_open,
        seed_inventory={"小麦种子": 2, "玉米种子": 10},
        unlocked_seeds=["小麦种子", "玉米种子"],
        instant_seeds={"小麦种子", "玉米种子"},
        is_queue_empty=True,
        available_oasis=300_000,
    )
    assert plan_open.mode == "regular_restock"
    assert plan_open.quantities_by_seed() == {"小麦种子": 48, "玉米种子": 40}


def test_191_planner_instant_seed_never_starves_rigid_long_seed_oasis_budget() -> None:
    """手头绿洲原种不足以同时满足刚性长耗时种子与空闲秒产时，先预留刚性长耗时预算再补秒产。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 番茄种子刚性需求 1 颗（耗 2700 绿洲原种，2400s > 5m -> 仅排 1 槽）；
    # 小麦种子空闲秒产缺 20 颗（每颗 1700，共需 34000）；
    # 情况 A：手头绿洲原种仅 3000 -> 预留 2700 后剩 300 < 1700 -> 小麦秒产 0 颗，番茄刚性正常排 1 颗
    plan_tight = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 30, "番茄种子": 0},
        rigid_farm_seed_demands={"番茄种子": 1},
        unlocked_seeds=["小麦种子", "番茄种子"],
        instant_seeds={"小麦种子"},
        is_queue_empty=True,
        available_oasis=3_000,
        daily_known_durations_s={"番茄种子": 2400.0},
        max_batch_seconds=300.0,
    )
    assert plan_tight.quantities_by_seed() == {"番茄种子": 1}
    assert plan_tight.instant_entries == ()

    # 情况 B：手头绿洲原种 8000 -> 预留 2700 后剩 5300 -> 小麦秒产可安全补 5300 // 1700 = 3 颗
    plan_partial = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 30, "番茄种子": 0},
        rigid_farm_seed_demands={"番茄种子": 1},
        unlocked_seeds=["小麦种子", "番茄种子"],
        instant_seeds={"小麦种子"},
        is_queue_empty=True,
        available_oasis=8_000,
        daily_known_durations_s={"番茄种子": 2400.0},
        max_batch_seconds=300.0,
    )
    assert plan_partial.quantities_by_seed() == {"小麦种子": 3, "番茄种子": 1}


def test_191_planner_long_seed_5min_cap_rules() -> None:
    """长耗时种子 <= 5 分钟封顶：单件 > 5m 仅排 1 槽；短耗时凑 <= 5m；非空 >= 5m 或未知槽不续排。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 1. 空厂单件 > 5 分钟仅排 1 槽即停
    plan_gt5m = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "玉米种子": 0},
        unlocked_seeds=["小麦种子", "玉米种子"],
        daily_known_durations_s={"小麦种子": 1800.0, "玉米种子": 1800.0},
        max_batch_seconds=300.0,
    )
    assert plan_gt5m.total_quantity == 1
    assert plan_gt5m.quantities_by_seed() == {"小麦种子": 1}

    # 2. 空厂短耗时多件凑至 <= 5 分钟封顶，并自动跳过超预算长耗时项
    plan_short = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "玉米种子": 0, "番茄种子": 0},
        unlocked_seeds=["小麦种子", "玉米种子", "番茄种子"],
        daily_known_durations_s={
            "小麦种子": 120.0,
            "玉米种子": 100.0,
            "番茄种子": 600.0,
        },
        max_batch_seconds=300.0,
    )
    # 槽 1 小麦 120s (acc=120) -> 槽 2 玉米 100s (acc=220, 番茄 600s > 180s 跳过) -> 剩 80s 放不下任何种
    assert plan_short.quantities_by_seed() == {"小麦种子": 1, "玉米种子": 1}
    assert plan_short.total_quantity == 2

    # 3. 恰好凑满 == 300s 停止
    plan_exact = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "玉米种子": 0},
        unlocked_seeds=["小麦种子", "玉米种子"],
        daily_known_durations_s={"小麦种子": 150.0, "玉米种子": 150.0},
        max_batch_seconds=300.0,
    )
    assert plan_exact.quantities_by_seed() == {"小麦种子": 1, "玉米种子": 1}

    # 4. 短剩余 (< 5m) 非空厂在剩余预算内续排短耗时，跳过超预算项
    plan_non_empty_short = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "番茄种子": 0},
        unlocked_seeds=["小麦种子", "番茄种子"],
        max_queue_slots=5,
        daily_known_durations_s={"小麦种子": 100.0, "番茄种子": 600.0},
        max_batch_seconds=300.0,
        initial_occupied_slots=1,
        initial_accumulated_s=120.0,
    )
    # 剩余预算 180s -> 放得下 1 颗 100s 小麦（acc=220s），再放不下
    assert plan_non_empty_short.quantities_by_seed() == {"小麦种子": 1}

    # 5. 已有队列 >= 5 分钟不续排
    plan_non_empty_ge5m = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0},
        unlocked_seeds=["小麦种子"],
        max_queue_slots=5,
        daily_known_durations_s={"小麦种子": 60.0},
        max_batch_seconds=300.0,
        initial_occupied_slots=1,
        initial_accumulated_s=300.0,
    )
    assert plan_non_empty_ge5m.entries == ()

    # 6. 已有队列含未知耗时槽时不续排
    plan_non_empty_unknown = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0},
        unlocked_seeds=["小麦种子"],
        max_queue_slots=5,
        daily_known_durations_s={"小麦种子": 60.0},
        max_batch_seconds=300.0,
        initial_occupied_slots=1,
        initial_accumulated_s=60.0,
        initial_has_unknown_slot=True,
    )
    assert plan_non_empty_unknown.entries == ()

    # 7. 选种厂仅解锁 1 种种子（单件 480s，周期 900s）：允许排 2 颗（960s >= 900s）刚好覆盖周期；
    #    若解锁 2 种种子则仍严守 <= 900s 仅排 1 颗
    plan_single_seed_cover = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0},
        unlocked_seeds=["小麦种子"],
        daily_known_durations_s={"小麦种子": 480.0},
        max_batch_seconds=900.0,
        available_oasis=100_000,
    )
    assert plan_single_seed_cover.quantities_by_seed() == {"小麦种子": 2}

    plan_two_seeds_strict = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "玉米种子": 50},
        unlocked_seeds=["小麦种子", "玉米种子"],
        daily_known_durations_s={"小麦种子": 480.0, "玉米种子": 480.0},
        max_batch_seconds=900.0,
        available_oasis=100_000,
    )
    assert plan_two_seeds_strict.quantities_by_seed() == {"小麦种子": 1}


def test_191_planner_tier3_relative_level_exact_fraction_ordering() -> None:
    """第 3 层不同目标水位种子按精确有理数 Fraction(current_total, target) 升序拉齐。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {
        "小麦种子": 50,
        "玉米种子": 10,
        "土豆种子": 20,
    }
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 小麦 10/50 = 1/5 (0.20, cur=10)
    # 玉米  2/10 = 1/5 (0.20, cur=2)  -> 同相对水位 1/5，cur=2 更低排第一！
    # 土豆  3/20 = 3/20 (0.15, cur=3) -> 相对水位 0.15 最低排最先！
    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 10, "玉米种子": 2, "土豆种子": 3},
        unlocked_seeds=["小麦种子", "玉米种子", "土豆种子"],
        max_queue_slots=4,
    )
    # 逐槽演化：
    # 槽 1：土豆 3/20 (0.15) 最低 -> 土豆 4/20 (0.20, cur=4)
    # 槽 2：三者均为 0.20，cur 升序为 玉米(2) < 土豆(4) < 小麦(10) -> 玉米 3/10 (0.30)
    # 槽 3：土豆 4/20 (0.20, cur=4) vs 小麦 10/50 (0.20, cur=10) -> 土豆 5/20 (0.25)
    # 槽 4：小麦 10/50 (0.20) 最低 -> 小麦 11/50 (0.22)
    assert [e.seed for e in plan.entries] == ["土豆种子", "玉米种子", "小麦种子"]
    assert plan.quantities_by_seed() == {"土豆种子": 2, "玉米种子": 1, "小麦种子": 1}


def test_191_execute_seed_factory_batch_instant_fills_20_and_protects_rigid_oasis() -> None:
    """执行层：空队列已知秒产走详情卡批量定拍稳点一次补满 20 颗（0 途中气泡点击），且保护刚性长耗时原种预算。"""
    from backend.engine.modules.island.factory import (
        execute_seed_factory_three_tier_plan,
    )
    from backend.engine.seed_factory_planner import SeedFactoryPlan, SeedFactoryPlanEntry

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    sim = {
        "wheat_stock": 30,
        "oasis": 100_000,
        "selected": "小麦种子",
        "claim_clicks": 0,
        "produce_clicks": 0,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"sf_{sim['wheat_stock']}_{sim['produce_clicks']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "claim" in label:
            sim["claim_clicks"] += 1
        elif ":produce:" in label and "小麦种子" in label:
            sim["produce_clicks"] += 1
            if sim["wheat_stock"] < 50 and sim["oasis"] >= 1700:
                sim["wheat_stock"] += 1
                sim["oasis"] -= 1700

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            return [
                OcrLine(f"小麦种子 库存: {sim['wheat_stock']}/50", 0.99),
                OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99)]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    plan = SeedFactoryPlan(
        entries=(
            SeedFactoryPlanEntry(
                seed="小麦种子", quantity=20, tier="full_restock", is_instant=True
            ),
        ),
        mode="regular_restock",
        target_cap=50,
    )
    raw_inv = {"小麦种子": 30, "绿洲原种": 100_000}
    free_inv = dict(raw_inv)
    wip: dict[str, int] = {}
    evs: list[Any] = []
    res = execute_seed_factory_three_tier_plan(
        harness.ctx,
        plan=plan,
        free_slots=6,
        working_stock=free_inv,
        working_in_progress=wip,
        action_evidences=evs,
        effective_instant_items={"小麦种子"},
        initial_selected_item="小麦种子",
        claim_bubble_on_instant=False,
        raw_inventory=raw_inv,
        reserved_inventory={},
    )
    assert res.instant_idle_crafted == {"小麦种子": 20}
    assert res.free_slots_after == 6
    assert raw_inv["小麦种子"] == 50
    assert sim["produce_clicks"] == 20
    # 0 途中气泡点击（离厂才由 navigator 收唯一 1 次气泡）
    assert sim["claim_clicks"] == 0

    # 子场景 2：手头绿洲原种仅够刚性长耗时番茄(2700) + 2 颗秒产小麦(3400) = 6100，绝不挤占番茄预算
    sim["wheat_stock"] = 30
    sim["oasis"] = 6_200
    sim["produce_clicks"] = 0
    raw_inv2 = {"小麦种子": 30, "番茄种子": 0, "绿洲原种": 6_200}
    free_inv2 = dict(raw_inv2)
    wip2: dict[str, int] = {}
    plan2 = SeedFactoryPlan(
        entries=(
            SeedFactoryPlanEntry(
                seed="小麦种子", quantity=20, tier="full_restock", is_instant=True
            ),
            SeedFactoryPlanEntry(
                seed="番茄种子", quantity=1, tier="rigid", is_instant=False
            ),
        ),
        mode="regular_restock",
        target_cap=50,
    )

    def _ocr2(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            if sim["selected"] == "番茄种子":
                return [
                    OcrLine("番茄种子 库存: 0/50", 0.99),
                    OcrLine(f"绿洲原种 {sim['oasis']}/2700", 0.99),
                ]
            return [
                OcrLine(f"小麦种子 库存: {sim['wheat_stock']}/50", 0.99),
                OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            req = 2700 if sim["selected"] == "番茄种子" else 1700
            return [OcrLine(f"绿洲原种 {sim['oasis']}/{req}", 0.99)]
        if roi_name == "factory_slot1_countdown" and sim["selected"] == "番茄种子":
            return [OcrLine("00:40:00", 0.99)]
        return []

    def _click2(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "select_recipe" in label:
            if "番茄种子" in label:
                sim["selected"] = "番茄种子"
            elif "小麦种子" in label:
                sim["selected"] = "小麦种子"
        elif ":produce:" in label:
            if "小麦种子" in label and sim["oasis"] >= 1700:
                sim["wheat_stock"] += 1
                sim["oasis"] -= 1700
            elif "番茄种子" in label and sim["oasis"] >= 2700:
                sim["oasis"] -= 2700

    harness.bundle.raw_input.click = _click2  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr2

    res2 = execute_seed_factory_three_tier_plan(
        harness.ctx,
        plan=plan2,
        free_slots=6,
        working_stock=free_inv2,
        working_in_progress=wip2,
        action_evidences=[],
        effective_instant_items={"小麦种子"},
        initial_selected_item="小麦种子",
        claim_bubble_on_instant=False,
        raw_inventory=raw_inv2,
        reserved_inventory={},
    )
    # 6200 扣除刚性番茄 2700 后仅剩 3500 -> 空闲秒产小麦最多补 2 颗（耗 3400），番茄刚性正常入队 1 颗！
    assert res2.instant_idle_crafted == {"小麦种子": 2}
    assert res2.long_mandatory_queued == {"番茄种子": 1}
    assert res2.free_slots_after == 5
    assert sim["oasis"] == 100


def test_191_wave1_seed_factory_under_5s_empty_triggers_full_instant_topup() -> None:
    """Wave 1 选种厂进厂队列剩余 < 5 秒判空等待清空后，已知秒产种子不受 6 槽截断一次补满 20 颗。"""
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = [
        "金属厂", "材料厂", "建材厂", "切鱼厂", "海水厂", "海产厨房",
        "服装作坊", "家具作坊", "玩具厂", "日用品厂", "饰品厂", "药品厂",
        "军工厂", "农作物厨房",
    ]
    cfg["island"]["factory"]["keepStock"] = 50

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    state = resolve_factory_progress_state(harness.ctx)
    state.permanent.permanent_instant_items.add("小麦种子")
    state.daily.unlocked_items_by_building["选种厂"] = ("小麦种子",)

    ui = {
        "screen": "hud",
        "queue_polls": 0,
        "wheat_stock": 30,
        "oasis": 100_000,
        "claim_clicks": 0,
        "has_claimable": True,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        if ui["screen"] == "factory":
            ui["queue_polls"] += 1
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"sf_{ui['queue_polls']}_{ui['wheat_stock']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "claim" in label:
            ui["claim_clicks"] += 1
            ui["has_claimable"] = False
        elif ":produce:" in label and "小麦种子" in label:
            if ui["wheat_stock"] < 50 and ui["oasis"] >= 1700:
                ui["wheat_stock"] += 1
                ui["oasis"] -= 1700
                ui["has_claimable"] = True

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 5级", 0.99)]
        # 首帧（poll <= 2）队列占 1 槽且倒计时仅剩 00:00:03 (< 5 秒)；随后自然出队清空
        if roi_name == "factory_queue":
            return [OcrLine("番茄种子 x1", 0.99)] if ui["queue_polls"] <= 2 else []
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:00:03", 0.99)] if ui["queue_polls"] <= 2 else []
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            return [
                OcrLine(f"小麦种子 库存: {ui['wheat_stock']}/50", 0.99),
                OcrLine(f"绿洲原种 {ui['oasis']}/1700", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine(f"绿洲原种 {ui['oasis']}/1700", 0.99)]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["has_claimable"] else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            produce_unit,
            harness.ctx,
            inject_stock={"小麦种子": 30, "绿洲原种": 100_000},
            inject_facts={
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1800,
                        "predicted_instant_items": ["小麦种子"],
                    },
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    seed_b = out["buildings"]["选种厂"]
    # < 5s 判空清空后，已知秒产小麦种子一次全补满 20 颗至 50/50（不受 6 槽截断）
    assert seed_b.instant_idle_crafted == {"小麦种子": 20}
    assert ui["wheat_stock"] == 50
    # 离厂唯一 1 次收气泡（全程 0 途中气泡点击）
    assert ui["claim_clicks"] == 1
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    produce_indices = [i for i, lbl in enumerate(labels) if ":produce:选种厂:小麦种子" in lbl]
    claim_indices = [i for i, lbl in enumerate(labels) if "claim" in lbl]
    assert len(produce_indices) == 20
    assert all(ci > max(produce_indices) for ci in claim_indices)


def test_191_execute_seed_factory_batch_instant_recovers_dropped_clicks_via_bounded_ocr() -> None:
    """选种厂批量秒产遇到吞点时，依赖常规厂同源有界 OCR 复核闭环自动补齐且 0 途中气泡点击。"""
    from backend.engine.modules.island.factory import (
        execute_seed_factory_three_tier_plan,
    )
    from backend.engine.seed_factory_planner import SeedFactoryPlan, SeedFactoryPlanEntry

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    # 模拟第 1 轮前 2 下吞点（共需补 10 颗，第 1 轮点 10 下只涨 8 颗，第 2 轮复核自动补齐剩余 2 颗）
    sim = {"wheat_stock": 40, "oasis": 100_000, "raw_clicks": 0, "claim_clicks": 0}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"sf_drop_{sim['raw_clicks']}_{sim['wheat_stock']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "claim" in label:
            sim["claim_clicks"] += 1
        elif ":produce:" in label and "小麦种子" in label:
            sim["raw_clicks"] += 1
            if sim["raw_clicks"] <= 2:
                return  # 模拟吞点
            if sim["wheat_stock"] < 50 and sim["oasis"] >= 1700:
                sim["wheat_stock"] += 1
                sim["oasis"] -= 1700

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            return [
                OcrLine(f"小麦种子 库存: {sim['wheat_stock']}/50", 0.99),
                OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    raw_inv = {"小麦种子": 40, "绿洲原种": 100_000}
    free_inv = dict(raw_inv)
    plan = SeedFactoryPlan(
        entries=(
            SeedFactoryPlanEntry(
                seed="小麦种子", quantity=10, tier="full_restock", is_instant=True
            ),
        ),
        mode="regular_restock",
        target_cap=50,
    )
    res = execute_seed_factory_three_tier_plan(
        harness.ctx,
        plan=plan,
        free_slots=6,
        working_stock=free_inv,
        working_in_progress={},
        action_evidences=[],
        effective_instant_items={"小麦种子"},
        initial_selected_item="小麦种子",
        claim_bubble_on_instant=False,
        raw_inventory=raw_inv,
        reserved_inventory={},
    )
    assert res.instant_idle_crafted == {"小麦种子": 10}
    assert raw_inv["小麦种子"] == 50
    assert sim["raw_clicks"] == 12  # 第 1 轮 10 下（吞 2 下涨 8）+ 第 2 轮复核补 2 下涨满
    assert sim["claim_clicks"] == 0


def test_191_execute_seed_factory_batch_instant_respects_target_stock_when_ledger_lags() -> None:
    """账本库存滞后于面板实测库存时，批量秒产严格以生效目标水位（含留禁 seedStock）封顶，绝不超额补满。"""
    from backend.engine.modules.island.factory import (
        build_seed_factory_three_tier_plan,
        execute_seed_factory_three_tier_plan,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    cfg = _enable_factory(_cfg())
    # 留禁种子厂，小麦种子 seedStock=20，面板上限 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {"小麦种子": 20}
    cfg["island"]["factory"]["keepStock"] = 50
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    # 账本误记小麦种子=0，但面板实测已有 18 颗（仅差 2 颗即达 seedStock=20）
    sim = {"wheat_stock": 18, "oasis": 100_000, "raw_clicks": 0}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"sf_lag_{sim['raw_clicks']}_{sim['wheat_stock']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and "小麦种子" in label:
            sim["raw_clicks"] += 1
            if sim["wheat_stock"] < 50 and sim["oasis"] >= 1700:
                sim["wheat_stock"] += 1
                sim["oasis"] -= 1700

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            return [
                OcrLine(f"小麦种子 库存: {sim['wheat_stock']}/50", 0.99),
                OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine(f"绿洲原种 {sim['oasis']}/1700", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    raw_inv = {"小麦种子": 0, "绿洲原种": 100_000}
    free_inv = dict(raw_inv)
    plan = build_seed_factory_three_tier_plan(
        harness.ctx,
        seed_stock=free_inv,
        seed_in_production={},
        farm_seed_demands={},
        factory_seed_gaps={},
        unlocked_seeds=("小麦种子",),
        stock_cap=50,
        max_queue_slots=6,
        instant_seeds={"小麦种子"},
        is_queue_empty=True,
        available_oasis=100_000,
    )
    assert len(plan.entries) == 1
    assert plan.entries[0].quantity == 20
    assert plan.entries[0].target_stock == 20

    res = execute_seed_factory_three_tier_plan(
        harness.ctx,
        plan=plan,
        free_slots=6,
        working_stock=free_inv,
        working_in_progress={},
        action_evidences=[],
        effective_instant_items={"小麦种子"},
        initial_selected_item="小麦种子",
        claim_bubble_on_instant=False,
        raw_inventory=raw_inv,
        reserved_inventory={},
    )
    # 严守 seedStock=20 限流：仅补 2 颗至 20，绝不按 18+20=38 超额消耗绿洲原种
    assert res.instant_idle_crafted == {"小麦种子": 2}
    assert sim["raw_clicks"] == 2
    assert sim["wheat_stock"] == 20
    assert raw_inv["小麦种子"] == 20

    # 若面板实测已超 seedStock=20（如 22 颗），0 点击直接同步真值
    sim["wheat_stock"] = 22
    sim["raw_clicks"] = 0
    raw_inv["小麦种子"] = 0
    free_inv["小麦种子"] = 0
    res2 = execute_seed_factory_three_tier_plan(
        harness.ctx,
        plan=plan,
        free_slots=6,
        working_stock=free_inv,
        working_in_progress={},
        action_evidences=[],
        effective_instant_items={"小麦种子"},
        initial_selected_item="小麦种子",
        claim_bubble_on_instant=False,
        raw_inventory=raw_inv,
        reserved_inventory={},
    )
    assert res2.instant_idle_crafted == {}
    assert sim["raw_clicks"] == 0
    assert raw_inv["小麦种子"] == 22
    assert free_inv["小麦种子"] == 22


def test_191_skip_gate_treats_seed_factory_under_5s_as_empty_for_instant_work() -> None:
    """第 0 步跳过门禁与 Wave 1 `< 5s` 判空对齐：选种厂剩余 `< 5s` 且仅缺已知秒产时放行进厂。"""
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.factory_progress_ledger import BuildingQueueState
    from backend.engine.modules.island.factory_unified.skip_gate import (
        _has_special_building_pending_work,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    cfg = _enable_factory(_cfg())
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"] = {"小麦种子": 20}
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    now_ms = 1_000_000
    state = resolve_factory_progress_state(harness.ctx)
    state.permanent.permanent_instant_items.add("小麦种子")
    state.daily.unlocked_items_by_building["选种厂"] = ("小麦种子", "玉米种子")
    state.daily.observed_effective_durations_s["玉米种子"] = 600.0
    # 选种厂仅 1 槽玉米种子且仅剩 3.0s（未到 next_claim_at_ms，但 < 5s 判空阈值）
    state.dynamic.buildings["选种厂"] = BuildingQueueState(
        official_name="选种厂",
        queue_capacity=6,
        queue_slots=("玉米种子",),
        slot1_remaining_s=3.0,
        recorded_at_ms=now_ms,
        next_claim_at_ms=now_ms + 3_000,
    )

    has_work = _has_special_building_pending_work(
        harness.ctx,
        state,
        proj=harness.ctx.projection,
        stage1_factories={},
        raw_inventory={"小麦种子": 0, "玉米种子": 20, "绿洲原种": 100_000},
        in_progress_by_item={"玉米种子": 1},
        demand_rows=(),
        order_demands={},
        order_item_priority={},
        farm_seed_demands={},
        now_ms=now_ms,
    )
    assert has_work is True

    # 对照组：剩余 60s（>= 5s）且只有已知秒产缺口（非空队列绝不排秒产）时应返回 False
    state.dynamic.buildings["选种厂"] = BuildingQueueState(
        official_name="选种厂",
        queue_capacity=6,
        queue_slots=("玉米种子",),
        slot1_remaining_s=60.0,
        recorded_at_ms=now_ms,
        next_claim_at_ms=now_ms + 60_000,
    )
    has_work_60s = _has_special_building_pending_work(
        harness.ctx,
        state,
        proj=harness.ctx.projection,
        stage1_factories={},
        raw_inventory={"小麦种子": 0, "玉米种子": 20, "绿洲原种": 100_000},
        in_progress_by_item={"玉米种子": 1},
        demand_rows=(),
        order_demands={},
        order_item_priority={},
        farm_seed_demands={},
        now_ms=now_ms,
    )
    assert has_work_60s is False


def test_seed_factory_prioritizes_demand_table_high_order_and_farm_seed_rows() -> None:
    """Issue #204：选种厂直接消费 ModuleDemandTable 中的高优订单展开种子与 farm 种子行，按 demandPriority 排序。"""
    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.modules.island.cargo import IslandCargoModule
    from backend.engine.modules.island.farm import IslandFarmModule
    from backend.engine.scheduling_projector import project_scheduling_config

    cfg = _enable_factory(_cfg())
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]  # 留禁护原种模式，仅靠 farm_on_demand_seed 触发
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True

    factories = {
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂",
            short_name="种子厂",
            level=4,
            stock={"小麦种子": 0, "番茄种子": 0},
            free_slots=6,
        ),
    }
    harness, unit, runner, snap, init_stock = _produce_harness(
        cfg,
        factories=factories,
        unlocked_by_building={"选种厂": ["小麦种子", "番茄种子"]},
        init_stock={"小麦种子": 0, "番茄种子": 0, "绿洲原种": 100_000},
    )
    # 注入包含贸易与农田模块的配置投影，使 active_demand_priority = ("trade",)，
    # 从而 trade 为 rank=0、farm 自动排在 trade 之后（rank=1）且开启缺种按需制种通道
    full_reg = ModuleRegistry(
        [IslandFactoryModule(), IslandCargoModule(), IslandFarmModule()]
    )
    harness.ctx.projection = project_scheduling_config(cfg, module_registry=full_reg)

    dt = ModuleDemandTable()
    # 高优 trade 需要 番茄×5（自动展开为 番茄种子×1，priority_rank=0）
    dt.set_demands("island.cargo:berth_1", {"番茄": 5}, demand_source="trade", module_id="island.cargo")
    # 独立 farm 行直接登记 小麦种子×2（自动排在 trade 之后、factory 之前，priority_rank=1）
    dt.set_demands("island.farm:replant", {"小麦种子": 2}, demand_source="farm", module_id="island.farm")
    harness.ctx.demand_table = dt

    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 0, "predicted_instant_items": []},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce") or {}
    seed_b = out["buildings"]["选种厂"]
    # 高优 trade 展开的 番茄种子(rank=0) 严格优先于 farm 行的 小麦种子(rank=1)，单件 >5m 仅排 1 槽即停
    assert seed_b.long_mandatory_queued == {"番茄种子": 1}
    assert out["pending_unmet_gaps"].get("小麦种子") == 2
    assert not hasattr(harness.ledger, "has_active_declaration")
