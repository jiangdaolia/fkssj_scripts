"""公共接缝测试（Ticket #38 Slice 1 -> #65 三模块新契约迁移）：阶段 3 拾荒/钓鱼/潜水主动自动补采、氧气耗尽与全满仓跳过。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskScheduler,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.island.gather import (
    GATHER_AUTO_GEAR_ROI,
    IslandDivingModule,
    IslandFishingModule,
    IslandSalvageModule,
)
from backend.engine.modules.island.gather.materials import get_basic_material_statuses
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import DemandSeedModule


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_subscene_frame(
    store: VisionTemplateStore,
    color: tuple[int, int, int],
    *,
    gear_luma: int = 100,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    frame[gy1:gy2, gx1:gx2] = (gear_luma, gear_luma, gear_luma)
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage3.db")
    acc = store.create_account(
        nickname="采集测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s3",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


async def _run_modular_stage3(
    *,
    bundle,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict,
    stock: dict[str, int] | None = None,
    gatherable_net_gaps: dict[str, int] | None = None,
) -> CycleContext:
    seed_mod = DemandSeedModule(default_tier=PriorityTier.P3)
    registry = ModuleRegistry(
        [
            IslandSalvageModule(exit_settle_s=0.0),
            IslandFishingModule(exit_settle_s=0.0),
            IslandDivingModule(exit_settle_s=0.0),
            seed_mod,
        ]
    )
    projection = project_scheduling_config(desired_config, module_registry=registry)
    from backend.engine.core.demand_table import ModuleDemandTable

    ledger = SharedResourceLedger()
    demand_table = ModuleDemandTable(registry=registry, epoch=safety.epoch)
    scheduler = TaskScheduler(registry=registry, ledger=ledger, demand_table=demand_table)
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        post_click_settle_s=0.0,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    ctx.demand_table = demand_table
    await ctx.hydrate_persisted_state()
    stock_map = dict(stock or {})
    if stock_map:
        ledger.set_inventory_snapshot(stock=stock_map)
    if gatherable_net_gaps:
        seed_demands = {
            mat: int(stock_map.get(mat, 0)) + int(gap)
            for mat, gap in gatherable_net_gaps.items()
            if int(gap) > 0
        }
        if seed_demands:
            seed_mod.seed(demand_table, seed_demands)
    await scheduler.hydrate(ctx)
    await scheduler.drain_until_quiescent(ctx)
    return ctx


@pytest.mark.asyncio
async def test_stage3_all_full_warehouse_skips_all_gather_scenes_with_zero_clicks(
    tmp_path: Path,
) -> None:
    """全 7 类基础原料均显示已满仓时，即使存在需求缺口也不切入任何采集子场景，零无效点击。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    bundle = build_offline_platform_ports(
        frames=[("hud_full", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "hud_full",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    desired_config = {
        "gather": {"salvage": True, "fishing": True, "diving": True, "floater": False}
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-full", sink=sink)
    ctx = await _run_modular_stage3(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=desired_config,
        stock={"木材": 500, "鱼": 500},
        gatherable_net_gaps={"木材": 20, "鱼": 30},
    )

    statuses = get_basic_material_statuses(ctx)
    assert bool(statuses) and all(st.is_full for st in statuses.values())
    assert tuple(ctx.get_output("island.gather:_scenes_entered") or ()) == ()
    assert dict(ctx.get_output("island.gather:_gained_materials") or {}) == {}
    assert len(bundle.raw_input.clicks) == 0
    assert ctx.ledger is not None
    assert ctx.ledger.stock["木材"] == 500
    assert ctx.ledger.stock["鱼"] == 500
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage3_triggers_salvage_below_80pct_and_fishing_on_gap_and_skips_healthy_diving(
    tmp_path: Path,
) -> None:
    """木材 < 80% 触发拾荒内置自动补采至达标、鱼存在 gatherable 缺口触发钓鱼至满仓、潜水原料 >= 80% 且无缺口不切场。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 58), dtype=np.uint8)
    f_salvage_static = _make_subscene_frame(tpl_store, (70, 95, 120), gear_luma=60)
    f_salvage_spin = _make_subscene_frame(tpl_store, (70, 95, 120), gear_luma=210)
    f_fish_static = _make_subscene_frame(tpl_store, (65, 110, 130), gear_luma=60)
    f_fish_spin = _make_subscene_frame(tpl_store, (65, 110, 130), gear_luma=210)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            # 拾荒 4 步导航 -> 静态进场 -> 点击自动后旋转 -> 轮询达标 -> 规范撤退 + exit_gate 复采真实差额
            ("salvage_storage", f_modal),
            ("salvage_go_get", f_modal),
            ("salvage_centered", f_hud),
            ("salvage_entry", f_salvage_static),
            ("salvage_mad1", f_salvage_static),
            ("salvage_mad2_a", f_salvage_static),
            ("salvage_mad2_b", f_salvage_spin),
            ("salvage_poll_1", f_salvage_spin),
            ("salvage_before_wd", f_salvage_spin),
            ("salvage_wd_cur", f_salvage_spin),
            ("hud_after_salvage_back", f_hud),
            ("hud_after_salvage_gate", f_hud),
            # 钓鱼 entry_gate -> 4 步导航 -> 静态进场 -> 点击自动后旋转 -> 轮询满仓 -> 规范撤退 + exit_gate 复采真实差额
            ("hud_fish_entry", f_hud),
            ("fish_storage", f_modal),
            ("fish_go_get", f_modal),
            ("fish_centered", f_hud),
            ("fish_entry", f_fish_static),
            ("fish_mad1", f_fish_static),
            ("fish_mad2_a", f_fish_static),
            ("fish_mad2_b", f_fish_spin),
            ("fish_poll_1", f_fish_spin),
            ("fish_before_wd", f_fish_spin),
            ("fish_wd_cur", f_fish_spin),
            ("hud_after_fish_back", f_hud),
            ("hud_after_fish_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 420/500", 0.99),
            OcrLine("木材: 300/500", 0.99),
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("碎布: 460/500", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )
    for fid in ("salvage_storage", "fish_storage"):
        bundle.ocr.register(fid, "resource_storage_title", [OcrLine("资源储量", 0.99)])
    for fid in ("salvage_go_get", "fish_go_get"):
        bundle.ocr.register(fid, "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("salvage_entry", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    bundle.ocr.register(
        "salvage_poll_1",
        "salvage_capsules",
        [
            OcrLine("200", 0.99, bbox=(270, 355, 340, 385)),  # 木材 (cx=305 < 395) -> 500/500 满仓
            OcrLine("50", 0.99, bbox=(455, 355, 515, 385)),   # 塑料 (cx=485) -> 500/500 满仓
            OcrLine("40", 0.99, bbox=(620, 355, 680, 385)),   # 碎布 (cx=650) -> 500/500 满仓
        ],
    )
    bundle.ocr.register(
        "hud_after_salvage_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 420/500", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )
    bundle.ocr.register(
        "fish_entry",
        "fishing_bottom",
        [OcrLine("图鉴", 0.99), OcrLine("自动", 0.99)],
    )
    bundle.ocr.register("fish_poll_1", "fishing_fish_count", [OcrLine("80", 0.99)])
    bundle.ocr.register(
        "hud_after_fish_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    desired_config = {
        "gather": {"salvage": True, "fishing": True, "diving": True, "floater": False}
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-run", sink=sink)
    ctx = await _run_modular_stage3(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=desired_config,
        stock={"鱼": 420, "木材": 300, "塑料": 450, "碎布": 460, "废金属": 500, "玻璃": 500, "海藻": 500},
        gatherable_net_gaps={"鱼": 40},
    )

    statuses = get_basic_material_statuses(ctx)
    assert bool(statuses) and all(st.is_full for st in statuses.values())
    assert tuple(ctx.get_output("island.gather:_scenes_entered") or ()) == ("拾荒", "钓鱼")
    scene_runs = tuple(ctx.get_output("island.gather:_scene_runs") or ())
    by_scene = {run.scene: run for run in scene_runs}
    assert by_scene["拾荒"].entered is True
    assert by_scene["拾荒"].auto_enabled is True
    assert by_scene["拾荒"].stop_reason == "full"
    assert by_scene["拾荒"].gained["木材"] == 200
    assert by_scene["钓鱼"].entered is True
    assert by_scene["钓鱼"].auto_enabled is True
    assert by_scene["钓鱼"].stop_reason == "full"
    assert by_scene["钓鱼"].gained["鱼"] == 80
    assert "潜水" not in by_scene or by_scene["潜水"].entered is False

    # 返基地干净 HUD 零点击真实差额同步更新库存（木材 300+200=500, 塑料 450+50=500, 鱼 420+80=500）
    assert ctx.ledger is not None
    assert ctx.ledger.stock["木材"] == 500
    assert ctx.ledger.stock["塑料"] == 500
    assert ctx.ledger.stock["鱼"] == 500
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage3_diving_stops_safely_on_oxygen_depleted_and_respects_config_switches(
    tmp_path: Path,
) -> None:
    """潜水子场景在氧气耗尽时立即安全撤回并按返基地干净 HUD 真实差额保留增量；关闭开关的子场景严格跳过。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 58), dtype=np.uint8)
    f_dive_a = _make_subscene_frame(tpl_store, (55, 85, 115), gear_luma=60)
    f_dive_b = _make_subscene_frame(tpl_store, (55, 85, 115), gear_luma=210)

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("dive_storage", f_modal),
            ("dive_go_get", f_modal),
            ("dive_centered", f_hud),
            ("dive_entry", f_dive_a),
            ("dive_mad_spin", f_dive_b),
            ("dive_o2_zero", f_dive_a),
            ("hud_after_dive_back", f_hud),
            ("hud_after_dive_gate", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 450/500", 0.99),
            OcrLine("木材: 100/500", 0.99),  # < 80%，但 gather.salvage=False -> 跳过
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("碎布: 450/500", 0.99),
            OcrLine("废金属: 200/500", 0.99),  # 40% < 80% -> 触发潜水
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 100/500", 0.99),
        ],
    )
    bundle.ocr.register("dive_storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("dive_go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register(
        "dive_entry",
        "diving_top_anchor",
        [OcrLine("氧气剩余", 0.99), OcrLine("00:08:00", 0.99)],
    )
    bundle.ocr.register(
        "dive_o2_zero",
        "diving_top_anchor",
        [OcrLine("氧气剩余 00:00:00", 0.99)],
    )
    bundle.ocr.register(
        "hud_after_dive_gate",
        "basic_materials_bar",
        [
            OcrLine("鱼: 450/500", 0.99),
            OcrLine("木材: 100/500", 0.99),
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("碎布: 450/500", 0.99),
            OcrLine("废金属: 265/500", 0.99),
            OcrLine("玻璃: 450/500", 0.99),
            OcrLine("海藻: 140/500", 0.99),
        ],
    )

    desired_config = {
        "gather": {"salvage": False, "fishing": False, "diving": True, "floater": False}
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-dive", sink=sink)
    ctx = await _run_modular_stage3(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=desired_config,
        stock={"废金属": 200, "海藻": 100, "木材": 100},
        gatherable_net_gaps={"海藻": 20},
    )

    assert tuple(ctx.get_output("island.gather:_scenes_entered") or ()) == ("潜水",)
    scene_runs = tuple(ctx.get_output("island.gather:_scene_runs") or ())
    by_scene = {run.scene: run for run in scene_runs}
    assert "拾荒" not in by_scene
    assert "钓鱼" not in by_scene
    assert by_scene["潜水"].entered is True
    assert by_scene["潜水"].stop_reason == "oxygen_depleted"
    assert by_scene["潜水"].hud_gate_passed_on_return is True
    assert ctx.ledger is not None
    assert ctx.ledger.stock["废金属"] == 265
    assert ctx.ledger.stock["海藻"] == 140
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
