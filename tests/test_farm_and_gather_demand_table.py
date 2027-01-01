"""Spec #202 / 工单 #205 回归测试：农田直读模块需求表与独立 farm 行、主动采补彻底脱离需求表与旧预留。"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    FactRecord,
    FactScope,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.demand_table import (
    FACTORY_DEMAND_SOURCE,
    FARM_DEMAND_SOURCE,
    ModuleDemandTable,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FactStore
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    IslandFarmModule,
    _compute_farm_crop_demands_from_table,
)
from backend.engine.modules.island.gather import (
    IslandDivingModule,
    IslandFishingModule,
    IslandSalvageModule,
    ensure_basic_material_statuses,
)
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    FarmHarvestSnapshot,
    FarmReplantResult,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _base_cfg() -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident"]
    cfg["gather"]["salvage"] = True
    cfg["gather"]["fishing"] = True
    cfg["gather"]["diving"] = True
    return cfg


def _make_farm_panel_frame(store: VisionTemplateStore) -> np.ndarray:
    return synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 100, 68))


# ===========================================================================
# 1. 农田直读 ModuleDemandTable：直接农作物 + 成品多级配方展开 + demandPriority 排序
# ===========================================================================


def test_farm_reads_demand_table_directly_expanding_multilevel_crafted_recipes_and_priority() -> None:
    """农田内部经 compute_priority_deducted_demands 合并直接农作物与多级成品上游农作物，按 demandPriority 抵扣库存与在田生长。"""
    cfg = _base_cfg()
    cfg["island"]["farm"]["demandPriority"] = ["trade", "resident"]
    reg = build_default_module_registry()
    proj = project_scheduling_config(cfg, module_registry=reg)
    demand_table = ModuleDemandTable(registry=reg, epoch="ep-205-expand")

    # 高优 trade 需要多级成品：鱼饼汉堡×1（需面包×2 + 卷心菜×4，面包×1 需小麦×5）
    # 低优 resident 直接需要农作物：番茄×10（2 块）+ 小麦×5（1 块）
    demand_table.set_demands(
        "island.cargo:berth_1",
        {"鱼饼汉堡": 1},
        demand_source="trade",
        module_id="island.cargo",
    )
    demand_table.set_demands(
        "island.resident:deliver",
        {"番茄": 10, "小麦": 5},
        demand_source="resident",
        module_id="island.resident",
    )
    # 同时农田自身 farm 行存在旧种子需求时，读表算作物需求必须忽略自身 farm 行
    demand_table.set_demands(
        "island.farm:replant",
        {"土豆种子": 3},
        demand_source=FARM_DEMAND_SOURCE,
        module_id="island.farm",
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.demand_table = demand_table
    # 已有 1 个成品面包（仅需再造 1 个面包 -> 展开小麦×5），在田已有 1 块番茄（5 份）
    harness.ledger.set_inventory_snapshot(stock={"面包": 1}, in_progress={})

    rigid_gaps, item_rank = _compute_farm_crop_demands_from_table(
        harness.ctx,
        proj,
        crop_stock={"小麦": 0, "卷心菜": 0, "番茄": 0},
        growing_yield={"番茄": 5},
        yield_per_plot=5,
    )

    # 鱼饼汉堡×1 展开：面包净需 1 -> 小麦 5（trade 排名 0），卷心菜 4（trade 排名 0）
    # resident 叠加：小麦 +5（总净需 10 = 2 块，最高排名仍为 trade=0）；番茄 10 扣在田 5 = 净需 5 = 1 块（resident 排名 1）
    assert set(rigid_gaps.keys()) == {"小麦", "卷心菜", "番茄"}
    assert rigid_gaps["小麦"].net_gap == 10
    assert rigid_gaps["小麦"].plots_needed == 2
    assert rigid_gaps["卷心菜"].net_gap == 4
    assert rigid_gaps["卷心菜"].plots_needed == 1
    assert rigid_gaps["番茄"].net_gap == 5
    assert rigid_gaps["番茄"].plots_needed == 1
    assert item_rank["小麦"] < item_rank["番茄"]
    assert item_rank["卷心菜"] < item_rank["番茄"]


def test_farm_replant_executes_priority_planting_from_demand_table_ignoring_legacy_ledger() -> None:
    """即使旧 ledger.gap_plan 为空（零旧 ResourceRequest），农田仍直读 demand_table 按 demandPriority 优先种高优成品上游作物。"""
    cfg = _base_cfg()
    cfg["island"]["farm"]["demandPriority"] = ["trade", "resident"]
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = _make_farm_panel_frame(tpl_store)

    reg = build_default_module_registry()
    unit = reg.get_task_unit("island.farm:replant")
    assert unit is not None

    ui = {"screen": "hud", "empty": 1, "wheat_seed": 2, "tomato_seed": 2}
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _cap():
        base = orig_cap()
        if ui["screen"] == "farm":
            return type(base)(
                frame_bgr=farm_frame,
                timestamp_s=base.timestamp_s,
                frame_id=f"farm_e{ui['empty']}_w{ui['wheat_seed']}_t{ui['tomato_seed']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "farm:open" in label:
            ui["screen"] = "farm"
        elif "farm:close" in label:
            ui["screen"] = "hud"

    def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        lbl = str(kwargs.get("label") or "")
        if "小麦" in lbl and ui["wheat_seed"] > 0 and ui["empty"] > 0:
            ui["wheat_seed"] -= 1
            ui["empty"] -= 1
        elif "番茄" in lbl and ui["tomato_seed"] > 0 and ui["empty"] > 0:
            ui["tomato_seed"] -= 1
            ui["empty"] -= 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] == "farm":
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui['empty']} 成熟:0", 0.99)]
            if roi_name == "farm_stock":
                return [OcrLine("小麦: 0 番茄: 0", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"小麦种子: {ui['wheat_seed']} 番茄种子: {ui['tomato_seed']}", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    # 直接写入 ModuleDemandTable（完全不经过旧 ledger.submit_resource_request）
    assert harness.demand_table is not None
    harness.demand_table.set_demands(
        "island.cargo:berth_1",
        {"面包": 1},  # 高优 trade：多级展开 -> 小麦×5（1 块）
        demand_source="trade",
        module_id="island.cargo",
    )
    harness.demand_table.set_demands(
        "island.resident:deliver",
        {"番茄": 5},  # 低优 resident：直接农作物 -> 番茄×5（1 块）
        demand_source="resident",
        module_id="island.resident",
    )
    assert not hasattr(harness.ledger, "active_resource_requests")

    farm_snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=1,  # 仅 1 块空地 -> 必须优先种高优 trade 展开出的小麦！
        crop_stock={"小麦": 0, "番茄": 0},
        seed_stock={"小麦种子": 2, "番茄种子": 2},
    )
    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"小麦": 0, "番茄": 0, "小麦种子": 2, "番茄种子": 2},
            inject_facts={FACT_FARM_PLOTS: farm_snap},
        )
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.persistent_schedule is True
    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.planted_by_crop == {"小麦": 1}
    # 全部空地已种完，farm 行自动清空
    assert harness.demand_table.has_source("island.farm:replant") is False


# ===========================================================================
# 2. 农田缺种写入独立 farm 行、默认排在 factory 之前、seedFactory=False 时不写表
# ===========================================================================


def test_farm_seed_shortage_writes_independent_farm_row_and_clears_when_seed_factory_disabled() -> None:
    """农田缺种写入独立 farm 行（不阻塞、不发旧 ResourceRequest）；关闭 seedFactory 时自动清空 farm 行。"""
    cfg = _base_cfg()
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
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
    assert harness.demand_table is not None
    # 成品爆米花×2 展开 -> 玉米×6 -> 需 2 块地（2 颗玉米种子）
    harness.demand_table.set_demands(
        "guild.order:recruit",
        {"爆米花": 2},
        demand_source="guild",
        module_id="guild.order",
    )
    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=3,
        crop_stock={"玉米": 0},
        seed_stock={"玉米种子": 0},
    )
    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"玉米": 0, "玉米种子": 0},
            inject_facts={FACT_FARM_PLOTS: snap},
        )
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.persistent_schedule is True
    assert not hasattr(harness.ledger, "has_active_declaration")

    entry = harness.demand_table.get_entry("island.farm:replant")
    assert entry is not None
    assert entry.demand_source == FARM_DEMAND_SOURCE
    assert entry.demands == {"玉米种子": 2}

    # 验证 farm 行默认顺位排在消费源之后、factory 之前
    harness.demand_table.set_demands(
        "island.factory:produce",
        {"木板": 10},
        demand_source=FACTORY_DEMAND_SOURCE,
        module_id="island.factory",
    )
    rows = harness.demand_table.active_rows(
        demand_priority=["trade", "guild", "resident", "factory"],
        projection=harness.ctx.projection,
    )
    ranks = {r.demand_source: r.priority_rank for r in rows}
    assert ranks["guild"] < ranks[FARM_DEMAND_SOURCE] < ranks[FACTORY_DEMAND_SOURCE]

    # 关闭 island.farm.seedFactory 后再跑 -> 主动清空 farm 行且仍正常 COMPLETED
    cfg_no_sf = _base_cfg()
    cfg_no_sf["island"]["farm"]["plantMode"] = "demand"
    cfg_no_sf["island"]["farm"]["seedFactory"] = False
    harness.ctx.desired_config = cfg_no_sf
    harness.ctx.projection = project_scheduling_config(cfg_no_sf, module_registry=reg)
    rep_no_sf = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_facts={FACT_FARM_PLOTS: snap},
        )
    )
    assert rep_no_sf.ok is True
    assert rep_no_sf.pipeline_report is not None
    assert rep_no_sf.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_no_sf.pipeline_report.outcome.persistent_schedule is True
    assert harness.demand_table.has_source("island.farm:replant") is False


# ===========================================================================
# 3. 主动采补（拾荒/钓鱼/潜水）彻底脱离模块需求表与旧预留，严格仅走 80% 低水位补采
# ===========================================================================


@pytest.mark.parametrize(
    ("mod_cls", "task_id", "target_mats"),
    [
        (IslandSalvageModule, "island.gather.salvage:collect", ("木材", "塑料", "碎布")),
        (IslandFishingModule, "island.gather.fishing:collect", ("鱼",)),
        (IslandDivingModule, "island.gather.diving:collect", ("废金属", "玻璃", "海藻")),
    ],
)
def test_active_gather_ignores_high_priority_demand_table_and_follows_80pct_threshold_only(
    mod_cls: type[Any],
    task_id: str,
    target_mats: tuple[str, ...],
) -> None:
    """高优模块在 ModuleDemandTable 登记任意物资需求，均不会额外触发或阻塞拾荒/钓鱼/潜水，仅由 80% 水位驱动。"""
    cfg = _base_cfg()
    mod = mod_cls()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(task_id)
    assert unit is not None

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    assert harness.demand_table is not None
    # 在 ModuleDemandTable 中登记高优海量基础原料与成品需求
    harness.demand_table.set_demands(
        "island.cargo:berth_1",
        {"木材": 500, "塑料": 500, "碎布": 500, "鱼": 500, "废金属": 500, "玻璃": 500, "海藻": 500, "烤鱼": 50},
        demand_source="trade",
        module_id="island.cargo",
    )

    def _make_statuses(owned_val: int) -> dict[str, BasicMaterialStatus]:
        return {
            m: BasicMaterialStatus(
                material=m,
                scene="测试",
                owned=owned_val,
                cap=500,
                ratio=owned_val / 500.0,
                is_full=owned_val >= 500,
                gap_demand=0,
            )
            for m in ("鱼", "塑料", "木材", "碎布", "废金属", "玻璃", "海藻")
        }

    # Case A: 所有基础原料均 >= 80%（400/500），即使高优需求表有海量需求也必须跳过（above_threshold）
    fs_above = FactStore()
    fs_above.set_fact(
        FACT_HUD_BASIC_MATERIALS,
        _make_statuses(400),
        scope=FactScope.WAVE,
        producer_task_id="test",
    )
    view_above = EligibilityView(
        account_id=1,
        epoch="ep-205-gather",
        now_ms=1_765_598_400_000,
        day_key="2025-12-13",
        desired_config=cfg,
        projection=harness.ctx.projection,
        daily_ledger={},
        runtime_state={},
        facts={
            FACT_HUD_BASIC_MATERIALS: FactRecord(
                fact_key=FACT_HUD_BASIC_MATERIALS,
                value=_make_statuses(400),
                scope=FactScope.WAVE,
                producer_task_id="test",
            )
        },
        module_params={"island.gather.trigger_ratio_threshold": 0.80},
    )
    elig_above = unit.evaluate_eligibility(view_above)
    assert elig_above.status is TaskEligibilityStatus.FINISHED_CYCLE
    assert elig_above.reason == "above_threshold"

    ctx_above = TaskExecutionContext.standalone(
        desired_config=cfg,
        projection=harness.ctx.projection,
        fact_store=fs_above,
        demand_table=harness.demand_table,
    )
    ctx_above.set_module_param("island.gather.trigger_ratio_threshold", 0.80)
    assert unit.has_idle_work(ctx_above) is False

    # Case B: 任一负责原料 < 80%（399/500），正常触发低水位补采
    statuses_below = _make_statuses(450)
    low_mat = target_mats[0]
    statuses_below[low_mat] = BasicMaterialStatus(
        material=low_mat,
        scene="测试",
        owned=399,
        cap=500,
        ratio=399 / 500.0,
        is_full=False,
        gap_demand=0,
    )
    view_below = EligibilityView(
        account_id=1,
        epoch="ep-205-gather",
        now_ms=1_765_598_400_000,
        day_key="2025-12-13",
        desired_config=cfg,
        projection=harness.ctx.projection,
        daily_ledger={},
        runtime_state={},
        facts={
            FACT_HUD_BASIC_MATERIALS: FactRecord(
                fact_key=FACT_HUD_BASIC_MATERIALS,
                value=statuses_below,
                scope=FactScope.WAVE,
                producer_task_id="test",
            )
        },
        module_params={"island.gather.trigger_ratio_threshold": 0.80},
    )
    elig_below = unit.evaluate_eligibility(view_below)
    assert elig_below.status is TaskEligibilityStatus.RUNNABLE

    fs_below = FactStore()
    fs_below.set_fact(
        FACT_HUD_BASIC_MATERIALS,
        statuses_below,
        scope=FactScope.WAVE,
        producer_task_id="test",
    )
    ctx_below = TaskExecutionContext.standalone(
        desired_config=cfg,
        projection=harness.ctx.projection,
        fact_store=fs_below,
        demand_table=harness.demand_table,
    )
    ctx_below.set_module_param("island.gather.trigger_ratio_threshold", 0.80)
    assert unit.has_idle_work(ctx_below) is True


def test_gather_materials_observation_never_populates_gap_demand_or_reads_reservations() -> None:
    """ensure_basic_material_statuses 仅记录物理库存水位（gap_demand 恒为 0），不读取旧预留或需求表。"""
    cfg = _base_cfg()
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandSalvageModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        ocr_entries={
            (
                "hud",
                "basic_materials_bar",
            ): [
                "鱼: 410/500",
                "塑料: 420/500",
                "木材: 430/500",
                "碎布: 440/500",
                "废金属: 450/500",
                "玻璃: 460/500",
                "海藻: 470/500",
            ]
        },
    )
    assert harness.demand_table is not None
    harness.demand_table.set_demands(
        "island.cargo:berth_1",
        {"木材": 300, "鱼": 200},
        demand_source="trade",
        module_id="island.cargo",
    )
    statuses = ensure_basic_material_statuses(harness.ctx, force=True)
    assert statuses["木材"].owned == 430
    assert statuses["木材"].cap == 500
    assert statuses["木材"].gap_demand == 0
    assert statuses["鱼"].owned == 410
    assert statuses["鱼"].gap_demand == 0
    # 物理库存如实同步至 ledger.stock，绝不做预留扣减或双加
    assert harness.ledger.stock["木材"] == 430
    assert harness.ledger.stock["鱼"] == 410


# ===========================================================================
# 4. AST 静态架构边界守护：farm 与 gather 彻底清除旧账本请求/预留/缺口耦合
# ===========================================================================


def test_ast_guard_farm_and_gather_decoupled_from_legacy_ledger_requests_and_reservations() -> None:
    """静态 AST 守护：确保 farm.py 与 gather/* 不再出现旧资源请求、waiting_resource、预留与缺口读写。"""
    repo_root = Path(__file__).resolve().parents[1]

    farm_dir = repo_root / "backend/engine/modules/island/farm"
    farm_forbidden_attrs = {
        "submit_resource_request",
        "revoke_resource_request",
        "mark_no_progress",
        "waiting_resource",
        "gap_plan",
        "total_reserved",
        "farm_crop_gaps",
    }
    farm_hits: list[str] = []
    for farm_py in sorted(farm_dir.rglob("*.py")):
        farm_tree = ast.parse(farm_py.read_text(encoding="utf-8"))
        farm_hits.extend(
            f"{farm_py.name}:{node.attr}"
            for node in ast.walk(farm_tree)
            if isinstance(node, ast.Attribute) and node.attr in farm_forbidden_attrs
        )
    assert farm_hits == [], f"farm/ 残留旧账本/阻塞调用: {farm_hits}"

    gather_dir = repo_root / "backend/engine/modules/island/gather"
    gather_forbidden_names = {
        "get_reserved_inventory_map",
        "get_gatherable_net_gaps",
        "sync_working_stock_to_context",
    }
    gather_forbidden_attrs = {
        "gap_plan",
        "total_reserved",
        "gatherable_net_gaps",
        "demand_table",
    }
    for py_file in sorted(gather_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        name_hits = [
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id in gather_forbidden_names
        ]
        attr_hits = [
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in gather_forbidden_attrs
        ]
        def_hits = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in gather_forbidden_names
        ]
        assert not (name_hits or attr_hits or def_hits), (
            f"{py_file.name} 残留旧预留/需求表耦合: names={name_hits}, attrs={attr_hits}, defs={def_hits}"
        )
