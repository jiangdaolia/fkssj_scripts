"""PR #132 双轴代码审查（Standards + Spec）闭环 TDD 回归测试套件。

覆盖项：
- Spec #4: 动态满仓上限（seed_stock_cap × yield_per_plot）全链路闭合至 idle_farm_crop_gaps 与选种厂第二层喂田；
- Spec #5: 选种厂第一层刚性需求扣减手头已有种子与在产队列（inv + in_prod），绝不挤占第二层喂田；
- Spec #6: 农田空地耗尽绝不误报 missing_seeds，且空闲缺种绝不升格塞入第一层 rigid；
- Spec #7: 选种厂第三层排序键计入前两层已排产 planned；
- Standards #1 (ADR-0010): _seed_factory 默认单座进选种厂走左侧 < 箭头 (42, 395)，严禁硬编码右侧 > 箭头；
- Standards #2 (规则 3): 选种厂三层规划入参构造与入队循环单源统一（高耗原种不足跳过不 break、no_change_limit_hit 防空转、扣减 remaining_long_gaps 使 pending_unmet_gaps 准确）；
- Standards #3: 绿洲原种 OCR 校准经 observe_live_stock + 扣预留得出自由库存、TaskExecutionContext.dry_run 显式属性、统一 strip_seed_suffix 与农田播种证据 helper。
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

from backend.engine.core import (
    ModuleRegistry,
    SharedResourceLedger,
    build_default_module_registry,
)
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.farm_replant_planner import plan_farm_replant
from backend.engine.modules.island._seed_factory import (
    collect_and_scan_seed_factory_only,
    produce_seed_factory_only,
)
from backend.engine.modules.island.factory import (
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    FACTORY_NEXT_ARROW_PT,
    FACTORY_PREV_ARROW_PT,
    IslandFactoryModule,
)
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    IslandFarmModule,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
)
from backend.engine.recipe_dag import (
    CropNetGap,
    compute_topological_net_gaps,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.seed_factory_planner import plan_seed_factory_three_tier
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _base_cfg() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _make_factory_panel_frame(store: VisionTemplateStore) -> Any:
    return synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(64, 76, 96))


# ===========================================================================
# Spec #4: 动态满仓上限全链路闭合至 idle_farm_crop_gaps 与选种厂第二层喂田
# ===========================================================================


def test_spec4_dynamic_seed_stock_cap_propagates_to_idle_farm_crop_gaps() -> None:
    """升级上限 60 -> 动态 300 覆盖 250->300 区间；低上限 40 -> 动态 200 绝不超喂。"""
    # 1. automatic 模式
    cfg_auto = _base_cfg()
    cfg_auto["island"]["farm"]["enabled"] = True
    cfg_auto["island"]["farm"]["plantingEnabled"] = True
    cfg_auto["island"]["farm"]["plantMode"] = "automatic"
    proj_auto = project_scheduling_config(cfg_auto, native_stock_cap=50)

    # 升级至 seed_stock_cap=60 -> 满仓 300，库存 250 仍有 50（10 块）空闲缺口
    plan_up = compute_topological_net_gaps(
        proj_auto,
        demands_by_source={},
        inventory={"小麦": 250, "玉米": 300},
        seed_stock_cap=60,
    )
    assert "小麦" in plan_up.idle_farm_crop_gaps
    assert plan_up.idle_farm_crop_gaps["小麦"].net_gap == 50
    assert plan_up.idle_farm_crop_gaps["小麦"].plots_needed == 10
    assert "玉米" not in plan_up.idle_farm_crop_gaps

    # 低上限 seed_stock_cap=40 -> 满仓 200，库存 205 绝不超喂
    plan_down = compute_topological_net_gaps(
        proj_auto,
        demands_by_source={},
        inventory={"小麦": 205},
        seed_stock_cap=40,
    )
    assert "小麦" not in plan_down.idle_farm_crop_gaps

    # 2. custom 模式：留空水位按动态上限，显式高水位在低上限下被夹紧至动态上限
    cfg_custom = _base_cfg()
    cfg_custom["island"]["farm"]["enabled"] = True
    cfg_custom["island"]["farm"]["plantingEnabled"] = True
    cfg_custom["island"]["farm"]["plantMode"] = "custom"
    cfg_custom["island"]["farm"]["cropSettings"] = [
        {"itemId": "小麦", "priority": 1, "stock": None},  # 留空 -> 动态满仓
        {"itemId": "玉米", "priority": 2, "stock": 280},   # 显式 280
    ]
    proj_custom = project_scheduling_config(cfg_custom, native_stock_cap=50)

    plan_custom_up = compute_topological_net_gaps(
        proj_custom,
        demands_by_source={},
        inventory={"小麦": 250, "玉米": 250},
        seed_stock_cap=60,
    )
    assert plan_custom_up.idle_farm_crop_gaps["小麦"].net_gap == 50
    assert plan_custom_up.idle_farm_crop_gaps["小麦"].plots_needed == 10
    assert plan_custom_up.idle_farm_crop_gaps["玉米"].net_gap == 30
    assert plan_custom_up.idle_farm_crop_gaps["玉米"].plots_needed == 6

    plan_custom_down = compute_topological_net_gaps(
        proj_custom,
        demands_by_source={},
        inventory={"小麦": 200, "玉米": 200},
        seed_stock_cap=40,
    )
    assert "小麦" not in plan_custom_down.idle_farm_crop_gaps
    assert "玉米" not in plan_custom_down.idle_farm_crop_gaps

    # 3. SharedResourceLedger 同步动态 seed_stock_cap 后立即刷新 idle_farm_crop_gaps
    reg = build_default_module_registry()
    ledger = SharedResourceLedger(registry=reg, projection=proj_auto, desired_config=cfg_auto)
    ledger.set_inventory_snapshot(stock={"小麦": 250}, seed_stock_cap=60)
    assert ledger.gap_plan is not None
    assert ledger.gap_plan.idle_farm_crop_gaps["小麦"].net_gap == 50


def test_spec4_produce_seed_factory_tier2_uses_live_seed_stock_cap_60() -> None:
    """选种厂实测 seed_stock_cap=60 时，island.factory:produce 第二层喂田覆盖 250->300 区间。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/60", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    sf_snap = FactoryBuildingSnapshot(
        official_name="选种厂",
        short_name="种子厂",
        level=4,
        stock={"小麦种子": 0, "玉米种子": 0},
        free_slots=6,
        stock_cap=60,
    )
    snap_fact = {
        "factories": {"选种厂": sf_snap},
        "visited_buildings": ("选种厂",),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {"选种厂": 6},
        "unlocked_items_by_building": {"选种厂": ["小麦种子", "玉米种子"]},
        "stock_cap_by_building": {"选种厂": 60},
        "seed_stock_cap": 60,
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            produce_unit,
            harness.ctx,
            inject_stock={
                "小麦": 250,  # 静态 250 已满，但动态 60×5=300 尚缺 50(10 块)
                "玉米": 300,  # 已达动态满仓 300，不应喂田
                "小麦种子": 0,
                "玉米种子": 0,
                "绿洲原种": 100_000,
            },
            inject_facts={
                FACT_FACTORY_SNAPSHOT: snap_fact,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 0, "predicted_instant_items": []},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["seed_factory_plan"]["targetCap"] == 60
    assert out["seed_factory_queued"].get("小麦种子", 0) == 6
    assert out["seed_factory_queued"].get("玉米种子", 0) == 0


# ===========================================================================
# Spec #5: 第一层刚性需求扣减手头已有种子与在产队列
# ===========================================================================


def test_spec5_tier1_rigid_deducts_existing_and_in_prod_seeds_letting_tier2_feed() -> None:
    """外部请求需 2 颗小麦种子但手头已有 10 颗（未满 50）时，第一层绝不重复排小麦种子，空槽让给第二层缺种喂田。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["farm"]["seedFactory"] = True
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 10, "玉米种子": 0},
        seed_in_production={},
        rigid_farm_seed_demands={"小麦种子": 2},
        idle_farm_crop_gaps={
            "玉米": CropNetGap(crop="玉米", net_gap=15, plots_needed=3, seed_item="玉米种子"),
        },
        crop_stock_total={"小麦": 100, "玉米": 0},
        unlocked_seeds=["小麦种子", "玉米种子"],
        item_best_source_rank={"小麦": 0, "小麦种子": 0},
        max_queue_slots=3,
    )
    assert all(e.tier != "rigid" for e in plan.entries)
    assert plan.quantities_by_seed() == {"玉米种子": 3}
    assert plan.entries[0].tier == "farm_feed"

    # 在产队列同样计入 cur 扣减：需 5 颗、库存 2 + 在产 2 = 4 -> 第一层仅排净缺 1 颗
    plan_in_prod = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 2, "玉米种子": 0},
        seed_in_production={"小麦种子": 2},
        rigid_farm_seed_demands={"小麦种子": 5},
        idle_farm_crop_gaps={
            "玉米": CropNetGap(crop="玉米", net_gap=15, plots_needed=3, seed_item="玉米种子"),
        },
        crop_stock_total={"小麦": 0, "玉米": 0},
        unlocked_seeds=["小麦种子", "玉米种子"],
        item_best_source_rank={"小麦": 0},
        max_queue_slots=4,
    )
    rigid_entries = [e for e in plan_in_prod.entries if e.tier == "rigid"]
    assert len(rigid_entries) == 1
    assert rigid_entries[0].seed == "小麦种子"
    assert rigid_entries[0].quantity == 1
    assert plan_in_prod.quantities_by_seed() == {"小麦种子": 1, "玉米种子": 3}


# ===========================================================================
# Spec #6: 空地耗尽零误报 missing_seeds，且绝不把空闲缺种升格进第一层 rigid
# ===========================================================================


def test_spec6_no_false_missing_seeds_when_empty_plots_exhausted() -> None:
    """前序作物占满空地（remaining_empty==0）后，手头有种的后续作物绝不误报 missing_seeds。"""
    cfg_custom = _base_cfg()
    cfg_custom["island"]["farm"]["enabled"] = True
    cfg_custom["island"]["farm"]["plantingEnabled"] = True
    cfg_custom["island"]["farm"]["plantMode"] = "custom"
    cfg_custom["island"]["farm"]["cropSettings"] = [
        {"itemId": "番茄", "priority": 1, "stock": 50},
        {"itemId": "小麦", "priority": 2, "stock": 50},
    ]
    proj_custom = project_scheduling_config(cfg_custom)

    # 4 块空地全被番茄占满，小麦手头有 10 颗种子，绝不能误报缺小麦种子！
    plan = plan_farm_replant(
        proj_custom,
        available_empty_plots=4,
        crop_stock={"番茄": 0, "小麦": 0},
        seed_stock={"番茄种子": 5, "小麦种子": 10},
    )
    assert plan.planned_by_crop == {"番茄": 4}
    assert plan.missing_seeds == {}
    assert plan.rigid_missing_seeds == {}
    assert plan.idle_missing_seeds == {}

    # 仅 1 块空地，小麦想播 3 块且手头有 10 颗种子 -> 播 1 块后绝不报缺种
    plan_partial = plan_farm_replant(
        proj_custom,
        available_empty_plots=1,
        crop_stock={"番茄": 50, "小麦": 0},
        seed_stock={"番茄种子": 0, "小麦种子": 10},
    )
    assert plan_partial.planned_by_crop == {"小麦": 1}
    assert plan_partial.missing_seeds == {}

    # 同时存在刚性缺种与空闲缺种时，严格分轨记录
    plan_split = plan_farm_replant(
        proj_custom,
        available_empty_plots=4,
        crop_stock={"胡萝卜": 0, "番茄": 0, "小麦": 50},
        seed_stock={"胡萝卜种子": 0, "番茄种子": 0, "小麦种子": 10},
        rigid_farm_crop_gaps={
            "胡萝卜": CropNetGap(crop="胡萝卜", net_gap=10, plots_needed=2, seed_item="胡萝卜种子"),
        },
        item_best_source_rank={"胡萝卜": 0},
    )
    assert plan_split.rigid_missing_seeds == {"胡萝卜种子": 2}
    assert plan_split.idle_missing_seeds == {"番茄种子": 4}
    assert plan_split.missing_seeds == {"胡萝卜种子": 2, "番茄种子": 4}


def test_spec6_idle_missing_seeds_never_promoted_to_rigid_in_farm_replant() -> None:
    """集成模式下仅空闲缺种时，island.farm:replant 绝不向账本提交刚性资源请求升格进第一层。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    replant_unit = reg.get_task_unit("island.farm:replant")
    assert replant_unit is not None

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    sf_snap = FactoryBuildingSnapshot(
        official_name="选种厂",
        short_name="种子厂",
        level=3,
        stock={"小麦种子": 0, "玉米种子": 0},
        free_slots=6,
        stock_cap=50,
    )
    farm_snap = FarmHarvestSnapshot(
        enabled=True,
        empty_plots=4,
        harvested_plots=0,
        crop_stock={"小麦": 100, "玉米": 0},
        seed_stock={"小麦种子": 0, "玉米种子": 0},
    )
    rep = asyncio.run(
        runner.run_task_unit(
            replant_unit,
            harness.ctx,
            inject_stock={"小麦": 100, "玉米": 0, "小麦种子": 0, "玉米种子": 0, "绿洲原种": 100_000},
            inject_facts={
                FACT_FARM_PLOTS: farm_snap,
                FACT_FACTORY_SNAPSHOT: {
                    "factories": {"选种厂": sf_snap},
                    "visited_buildings": ("选种厂",),
                    "free_slots_by_building": {"选种厂": 6},
                    "unlocked_items_by_building": {"选种厂": ["小麦种子", "玉米种子"]},
                    "seed_stock_cap": 50,
                },
            },
        )
    )
    assert rep.ok is True
    # 绝不向共享账本提交空闲缺种为刚性请求，避免升格至第一层 rigid
    assert harness.ledger.has_active_declaration("island.farm:replant") is False
    assert harness.ledger.gap_plan is not None
    assert harness.ledger.gap_plan.factory_gaps_by_building.get("选种厂", {}) == {}


# ===========================================================================
# Spec #7: 第三层排序键计入前两层已排产 planned
# ===========================================================================


def test_spec7_tier3_sort_key_includes_planned_from_earlier_tiers() -> None:
    """前两层已排产多槽的种子在第三层按 inv + in_prod + planned 排序，不误当作低库存继续排产。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["seedFactory"] = True
    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 小麦种子原库存 0，但在第一层已排 4 槽（总存量 4）；玉米种子原库存 1（总存量 1）
    # 仅剩 1 槽进第三层 -> 必须排给总存量更低的玉米种子，而非继续给小麦种子！
    plan = plan_seed_factory_three_tier(
        proj,
        seed_inventory={"小麦种子": 0, "玉米种子": 1},
        seed_in_production={},
        rigid_farm_seed_demands={"小麦种子": 4},
        unlocked_seeds=["小麦种子", "玉米种子"],
        item_best_source_rank={"小麦": 0},
        max_queue_slots=5,
    )
    tier3_entries = [e for e in plan.entries if e.tier == "full_restock"]
    assert len(tier3_entries) == 1
    assert tier3_entries[0].seed == "玉米种子"
    assert tier3_entries[0].quantity == 1


# ===========================================================================
# Standards #1 (ADR-0010): _seed_factory 严禁硬编码右侧 > 箭头，默认走左侧 < 箭头
# ===========================================================================


def test_standards1_seed_factory_entry_uses_prev_left_arrow_and_zero_forbidden_clicks() -> None:
    """默认单座进选种厂走 _factory_loop_direction(ctx)（默认 prev 左侧 < (42, 395)），零触碰右侧 > 与硬黑名单。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    ring = ["金属厂", "材料厂", "选种厂"]
    ui = {"screen": "hud", "idx": 0}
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
        elif "close_factory_panel" in label or "recover_shortage" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label:
            ui["idx"] = (ui["idx"] - 1) % len(ring)
        elif "factory_next_arrow" in label:
            ui["idx"] = (ui["idx"] + 1) % len(ring)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine(f"{ring[ui['idx']]} 4级", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    result = asyncio.run(collect_and_scan_seed_factory_only(harness.ctx))
    assert result.visited_buildings == ("选种厂",)
    assert result.skipped_reason == ""

    prev_clicks = [c for c in harness.bundle.raw_input.clicks if "factory_prev_arrow" in c.label]
    next_clicks = [c for c in harness.bundle.raw_input.clicks if "factory_next_arrow" in c.label]
    assert len(prev_clicks) >= 1
    assert len(next_clicks) == 0
    for click in prev_clicks:
        assert abs(click.x - FACTORY_PREV_ARROW_PT[0]) <= 6.0
        assert abs(click.y - FACTORY_PREV_ARROW_PT[1]) <= 6.0
    for click in harness.bundle.raw_input.clicks:
        # 绝不点击右侧 > 箭头坐标 (852, 395)
        assert not (
            abs(click.x - FACTORY_NEXT_ARROW_PT[0]) <= 10.0
            and abs(click.y - FACTORY_NEXT_ARROW_PT[1]) <= 10.0
        )
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


# ===========================================================================
# Standards #2 (CODING_STANDARDS.md 规则 3): 单源规划与入队核心统一行为
# ===========================================================================


def test_standards2_seed_factory_skips_high_cost_oasis_shortage_and_queues_low_cost_seed() -> None:
    """高耗番茄种子(2700)绿洲原种不足(余量 2000)时跳过不 break，继续排低耗小麦种子(1700)。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    sf_snap = FactoryBuildingSnapshot(
        official_name="选种厂",
        short_name="种子厂",
        level=4,
        stock={"小麦种子": 0, "番茄种子": 0},
        free_slots=6,
        stock_cap=50,
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            produce_unit,
            harness.ctx,
            inject_stock={"小麦种子": 0, "番茄种子": 0, "绿洲原种": 2000},
            inject_demands={"番茄": 5},  # 番茄种子(2700) 在第一层最前，但绿洲原种仅 2000 -> 跳过番茄种子，继续排第三层小麦种子(1700)！
            inject_facts={
                FACT_FACTORY_SNAPSHOT: {
                    "factories": {"选种厂": sf_snap},
                    "visited_buildings": ("选种厂",),
                    "observed_instant_items": frozenset(),
                    "free_slots_by_building": {"选种厂": 6},
                    "unlocked_items_by_building": {"选种厂": ["小麦种子", "番茄种子"]},
                    "seed_stock_cap": 50,
                },
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 0, "predicted_instant_items": []},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["seed_factory_queued"].get("番茄种子", 0) == 0
    assert out["seed_factory_queued"].get("小麦种子", 0) == 1


def test_standards2_factory_produce_deducts_remaining_long_gaps_for_seed_factory() -> None:
    """选种厂入队刚性种子后同步扣减 remaining_long_gaps['选种厂']，使 pending_unmet_gaps 准确归零。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None

    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    sf_snap = FactoryBuildingSnapshot(
        official_name="选种厂",
        short_name="种子厂",
        level=4,
        stock={"番茄种子": 0},
        free_slots=6,
        stock_cap=50,
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            produce_unit,
            harness.ctx,
            inject_stock={"番茄种子": 0, "绿洲原种": 100_000},
            inject_demands={"番茄": 10},  # 需 2 颗番茄种子
            inject_facts={
                FACT_FACTORY_SNAPSHOT: {
                    "factories": {"选种厂": sf_snap},
                    "visited_buildings": ("选种厂",),
                    "observed_instant_items": frozenset(),
                    "free_slots_by_building": {"选种厂": 6},
                    "unlocked_items_by_building": {"选种厂": ["番茄种子"]},
                    "seed_stock_cap": 50,
                },
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"total_fixed_reduction_secs": 0, "predicted_instant_items": []},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["seed_factory_queued"].get("番茄种子", 0) == 2
    assert out["pending_unmet_gaps"].get("番茄种子", 0) == 0


def test_standards2_seed_factory_primitive_honors_no_change_limit_hit() -> None:
    """单座直连 produce_seed_factory_only 遇连续 no_change 时命中防空转上限及时退出。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    ui = {"screen": "hud"}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label or "recover_shortage" in label:
            ui["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        # 故意不返回倒计时/详情变化，触发连续 no_change
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    harness.ledger.set_inventory_snapshot(stock={"绿洲原种": 100_000, "小麦种子": 0})

    res = asyncio.run(produce_seed_factory_only(harness.ctx))
    assert res.queued == {}
    assert res.no_change_limit_hit is True
    produce_clicks = [c for c in harness.bundle.raw_input.clicks if ":produce:" in c.label]
    assert len(produce_clicks) == DEFAULT_MAX_CONSECUTIVE_NO_CHANGE


def test_standards2_seed_factory_has_no_private_imports_from_factory() -> None:
    """_seed_factory.py 不再反向散乱导入 factory.py 的私有 _xxx helper。"""
    src_path = Path("backend/engine/modules/island/_seed_factory.py")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    private_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "backend.engine.modules.island.factory":
            for alias in node.names:
                if alias.name.startswith("_"):
                    private_imports.append(alias.name)
    assert private_imports == [], f"检测到对 factory.py 的私有反向导入: {private_imports}"


# ===========================================================================
# Standards #3: 绿洲原种自由库存预留防卫、显式 dry_run 与单源 strip_seed_suffix
# ===========================================================================


def test_standards3_oasis_ocr_preserves_high_priority_reservation() -> None:
    """OCR 原始绿洲原种值通过 observe_live_stock + 扣除高优预留得出自由库存，绝不覆写挪用预留。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = build_default_module_registry()
    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label or "recover_shortage" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine("3000/1700", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    # 高优贸易泊位预留 2000 绿洲原种；物理总库存 3000 -> 自由库存仅 1000（不足小麦种子 1700）
    harness.ledger.set_inventory_snapshot(stock={"绿洲原种": 3000, "小麦种子": 0})
    harness.ledger.set_task_demands(
        "island.cargo:berth_1",
        {"绿洲原种": 2000},
        establishes_reservation=True,
    )
    assert harness.ledger.gap_plan is not None
    assert harness.ledger.gap_plan.total_reserved.get("绿洲原种") == 2000

    res = asyncio.run(produce_seed_factory_only(harness.ctx))
    assert res.oasis_seed_owned == 3000
    # 绝不能因 OCR 读到原始 3000 而覆盖自由库存 1000 挪用预留！
    assert res.queued == {}


def test_standards3_explicit_dry_run_attribute_and_single_strip_seed_suffix() -> None:
    """TaskExecutionContext 显式携带 dry_run 字段；strip_seed_suffix 仅单源定义于 recipe_dag。"""
    ctx = TaskExecutionContext.standalone(dry_run=True)
    assert ctx.dry_run is True
    assert ctx.get_output("_pipeline_dry_run") is None

    from backend.engine import farm_replant_planner, recipe_dag, seed_factory_planner

    assert recipe_dag.strip_seed_suffix("小麦种子") == "小麦"
    assert not hasattr(farm_replant_planner, "_strip_seed_suffix")
    assert not hasattr(seed_factory_planner, "_strip_seed_suffix")


def test_standards2_seed_factory_primitive_skips_high_cost_oasis_and_queues_low_cost() -> None:
    """单座直连 produce_seed_factory_only 同样遵循高耗原种不足跳过不 break，继续排低耗品种。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label or "recover_shortage" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    harness.ledger.set_inventory_snapshot(
        stock={"绿洲原种": 2000, "番茄种子": 0, "小麦种子": 0}
    )
    # 番茄种子(2700) 在第一层刚性最前，但绿洲原种仅 2000 -> 跳过番茄种子，继续排第三层小麦种子(1700)
    res = asyncio.run(
        produce_seed_factory_only(
            harness.ctx,
            extra_farm_seed_demands={"番茄种子": 1},
        )
    )
    assert res.queued.get("番茄种子", 0) == 0
    assert res.queued.get("小麦种子", 0) == 1


def test_spec6_standalone_farm_replant_idle_shortage_feeds_tier2_not_tier1_rigid() -> None:
    """独立单跑农田遇空闲缺种时，单座选种厂回填绝不把空闲缺种升格进第一层 rigid，而是按第二层低存量均衡喂田。"""
    cfg = _base_cfg()
    cfg["island"]["factory"]["enabled"] = False
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["farm"]["seedFactory"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule(), IslandFarmModule()])
    replant_unit = reg.get_task_unit("island.farm:replant")
    assert replant_unit is not None

    ui = {"screen": "hud", "last_item": ""}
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
            frame_id="fac_sf" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label or "recover_shortage" in label:
            ui["screen"] = "hud"
        elif ":produce:" in label:
            ui["last_item"] = label.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("选种厂 2级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail") and ui["last_item"]:
            return [OcrLine(f"{ui['last_item']} 库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown" and ui["last_item"]:
            return [OcrLine("00:30:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    farm_snap = FarmHarvestSnapshot(
        enabled=True,
        empty_plots=2,
        harvested_plots=0,
        crop_stock={"小麦": 200, "玉米": 5},
        seed_stock={"小麦种子": 0, "玉米种子": 0},
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            replant_unit,
            harness.ctx,
            inject_stock={"小麦": 200, "玉米": 5, "小麦种子": 0, "玉米种子": 0, "绿洲原种": 100_000},
            inject_facts={FACT_FARM_PLOTS: farm_snap},
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.farm:replant")
    # 第二层喂田应优先补齐低存量玉米种子（5 < 200），且第一层 rigid 零排产
    assert out.seed_factory_queued.get("玉米种子", 0) >= 1
    assert harness.ledger.has_active_declaration("island.farm:replant") is False


def test_farm_live_camera_reset_waits_1_2s_retries_back_and_pan_settles() -> None:
    """同步主线 #131：真机模式下农田装备厂视口复位须等 >=1.2s、回城复检未净补点红返且农田居中拖拽稳态等 >=0.45s。"""
    from types import SimpleNamespace

    from backend.engine.modules.island.farm import (
        _ensure_farm_camera_pan,
        _ensure_stage1_camera_reset_farm,
    )

    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    equip_panel_img = synthesize_non_hud_frame(tpl_store, with_red_back=True)
    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_base_cfg(),
    )
    harness.ctx.post_click_settle_s = 0.2

    hud_frame = harness.bundle.window.capture_frame()
    equip_frame = type(hud_frame)(
        frame_bgr=equip_panel_img,
        timestamp_s=hud_frame.timestamp_s,
        frame_id="still_in_equip",
        geometry=hud_frame.geometry,
        sidebar_expanded=False,
    )

    # 模拟无 `_frames` 的真实窗口对象：点快捷栏后打开装备厂，首次点红返仍在装备厂，二次补点后回到干净 HUD
    cap_calls = 0

    def _live_capture():
        nonlocal cap_calls
        cap_calls += 1
        return equip_frame if cap_calls <= 2 else hud_frame

    live_window = SimpleNamespace(
        capture_frame=_live_capture,
        locate_window=harness.bundle.window.locate_window,
        last_geometry=hud_frame.geometry,
    )
    sleep_records: list[float] = []
    orig_sleep = harness.bundle.clock.sleep_interruptible

    def _rec_sleep(duration_s: float, **kwargs: Any) -> None:
        sleep_records.append(float(duration_s))
        orig_sleep(duration_s, **kwargs)

    harness.bundle.clock.sleep_interruptible = _rec_sleep  # type: ignore[method-assign]
    harness.ctx.ports = type(harness.bundle.ports)(
        window=live_window,  # type: ignore[arg-type]
        input_driver=harness.bundle.ports.input_driver,
        activity_monitor=harness.bundle.ports.activity_monitor,
        overlay_bar=harness.bundle.ports.overlay_bar,
        vision=harness.bundle.ports.vision,
        clock=harness.bundle.clock,
        notifier=harness.bundle.ports.notifier,
    )

    _ensure_stage1_camera_reset_farm(harness.ctx)
    _ensure_farm_camera_pan(harness.ctx)

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert "stage1:equip_camera_reset" in labels
    assert "stage1:equip_reset_back" in labels
    assert "stage1:equip_reset_back_retry" in labels
    assert cap_calls == 3
    assert any(d >= 1.2 for d in sleep_records)
    assert any(d >= 0.5 for d in sleep_records)
    assert any(d >= 0.45 for d in sleep_records)



