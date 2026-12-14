"""公共接缝测试（Ticket #38 Slice 1）：阶段 3 基础原料 < 80% / gatherable 缺口主动自动补采、氧气耗尽与全满仓跳过。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.engine.pipeline_types import (
    CollectorSnapshot,
    FarmHarvestSnapshot,
    GuildFulfillmentResult,
    ResidentFulfillmentResult,
    Stage1Result,
    Stage2Result,
    TradeFulfillmentResult,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import TopologicalGapPlan, project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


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


def _make_subscene_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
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


def _make_stage1_and_stage2(
    *,
    stock: dict[str, int] | None = None,
    gatherable_net_gaps: dict[str, int] | None = None,
) -> tuple[Stage1Result, Stage2Result]:
    base_stock = dict(stock or {})
    gaps = dict(gatherable_net_gaps or {})
    stage1 = Stage1Result(
        camera_reset=True,
        farm=FarmHarvestSnapshot(enabled=False),
        factories={},
        visited_buildings=(),
        loop_closed=True,
        degraded_buildings=(),
        collector=CollectorSnapshot(attempted=True, claimed=False),
        stock=base_stock,
        in_progress={},
        free_slots_by_building={},
    )
    gap_plan = TopologicalGapPlan(
        evaluated_sources=(),
        skipped_sources={},
        reservations_by_source={},
        total_reserved={},
        remaining_free_inventory=dict(base_stock),
        factory_net_gaps={},
        factory_gaps_by_building={},
        farm_crop_gaps={},
        gatherable_net_gaps=gaps,
        restricted_raw_needs={},
        resident_consumed_inventory={},
    )
    stage2 = Stage2Result(
        executed_priority=(),
        skipped_sources={},
        trade=TradeFulfillmentResult(enabled=False),
        guild=GuildFulfillmentResult(enabled=False),
        resident=ResidentFulfillmentResult(enabled=False),
        reservations_by_source={},
        total_reserved={},
        remaining_free_inventory=dict(base_stock),
        gap_plan=gap_plan,
        instant_craft_gaps={},
        instant_craft_gaps_by_building={},
        long_craft_gaps={},
        long_craft_gaps_by_building={},
        farm_crop_gaps={},
        gatherable_net_gaps=gaps,
        restricted_raw_needs={},
    )
    return stage1, stage2


@pytest.mark.asyncio
async def test_stage3_all_full_warehouse_skips_all_gather_scenes_with_zero_clicks(
    tmp_path: Path,
) -> None:
    """全 7 类基础原料均显示已满仓时，即使存在需求缺口也不切入任何采集子场景，零无效点击。"""
    from backend.engine.stage3_6_pipeline import Stage3To6Pipeline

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
    projection = project_scheduling_config(desired_config)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-full", sink=sink)
    pipeline = Stage3To6Pipeline(
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    stage1, stage2 = _make_stage1_and_stage2(
        stock={"木材": 500, "鱼": 500},
        gatherable_net_gaps={"木材": 20, "鱼": 30},
    )

    res = await pipeline.run_stage3(stage1, stage2, desired_config=desired_config)

    assert res.all_full_skipped is True
    assert res.scenes_entered == ()
    assert res.gained_materials == {}
    assert len(bundle.raw_input.clicks) == 0
    assert res.updated_stock["木材"] == 500
    assert res.updated_stock["鱼"] == 500
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage3_triggers_salvage_below_80pct_and_fishing_on_gap_and_skips_healthy_diving(
    tmp_path: Path,
) -> None:
    """木材 < 80% 触发拾荒内置自动补采至达标、鱼存在 gatherable 缺口触发钓鱼至满仓、潜水原料 >= 80% 且无缺口不切场。"""
    from backend.engine.stage3_6_pipeline import Stage3To6Pipeline

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_salvage_init = _make_subscene_frame(tpl_store, (70, 95, 120))
    f_salvage_done = _make_subscene_frame(tpl_store, (72, 98, 122))
    f_fish_init = _make_subscene_frame(tpl_store, (65, 110, 130))
    f_fish_full = _make_subscene_frame(tpl_store, (68, 112, 132))

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            # 拾荒：初始未开自动 -> 开启自动后轮询达标 -> 返回过干净 HUD 门禁
            ("salvage_init", f_salvage_init),
            ("salvage_poll_1", f_salvage_done),
            ("hud_after_salvage", f_hud),
            # 钓鱼：初始未开自动 -> 开启自动后轮询满仓 -> 返回过干净 HUD 门禁
            ("fish_init", f_fish_init),
            ("fish_poll_1", f_fish_full),
            ("hud_after_fish", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "hud_init",
        "basic_materials_bar",
        [
            OcrLine("鱼: 420/500", 0.99),      # 84% >= 80%，但阶段 2 有 gatherable 缺口 40 -> 仍须进入钓鱼
            OcrLine("木材: 300/500", 0.99),    # 60% < 80% -> 触发拾荒
            OcrLine("塑料: 450/500", 0.99),
            OcrLine("碎布: 460/500", 0.99),
            OcrLine("废金属: 450/500", 0.99),  # >= 80% 且无缺口 -> 不切入潜水
            OcrLine("玻璃: 460/500", 0.99),
            OcrLine("海藻: 450/500", 0.99),
        ],
    )
    bundle.ocr.register("salvage_init", "gather_auto_btn", [OcrLine("自动", 0.99)])
    bundle.ocr.register(
        "salvage_poll_1",
        "gather_salvage_status",
        [OcrLine("木材 +150", 0.99), OcrLine("塑料 +30", 0.99)],
    )
    bundle.ocr.register("fish_init", "gather_auto_btn", [OcrLine("自动", 0.99)])
    bundle.ocr.register(
        "fish_poll_1",
        "gather_fishing_status",
        [OcrLine("鱼 +80 已满仓", 0.99)],
    )

    desired_config = {
        "gather": {"salvage": True, "fishing": True, "diving": True, "floater": False}
    }
    projection = project_scheduling_config(desired_config)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-run", sink=sink)
    pipeline = Stage3To6Pipeline(
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    stage1, stage2 = _make_stage1_and_stage2(
        stock={"鱼": 420, "木材": 300, "塑料": 450, "碎布": 460, "废金属": 450, "玻璃": 460, "海藻": 450},
        gatherable_net_gaps={"鱼": 40},
    )

    res = await pipeline.run_stage3(stage1, stage2, desired_config=desired_config)

    assert res.all_full_skipped is False
    assert res.scenes_entered == ("拾荒", "钓鱼")
    by_scene = {run.scene: run for run in res.scene_runs}
    assert by_scene["拾荒"].entered is True
    assert by_scene["拾荒"].auto_enabled is True
    assert by_scene["拾荒"].stop_reason == "target_met"
    assert by_scene["拾荒"].gained["木材"] == 150
    assert by_scene["钓鱼"].entered is True
    assert by_scene["钓鱼"].auto_enabled is True
    assert by_scene["钓鱼"].stop_reason == "full"
    assert by_scene["钓鱼"].gained["鱼"] == 80
    assert by_scene["潜水"].entered is False
    assert by_scene["潜水"].skipped_reason == "above_threshold_and_no_gap"

    # 内存库存同步更新（木材 300+150=450, 鱼 420+80=500）
    assert res.updated_stock["木材"] == 450
    assert res.updated_stock["塑料"] == 480
    assert res.updated_stock["鱼"] == 500
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage3_diving_stops_safely_on_oxygen_depleted_and_respects_config_switches(
    tmp_path: Path,
) -> None:
    """潜水子场景在氧气耗尽时立即安全撤回并保留已采集增量；关闭开关的子场景严格跳过。"""
    from backend.engine.stage3_6_pipeline import Stage3To6Pipeline

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_dive_init = _make_subscene_frame(tpl_store, (55, 85, 115))
    f_dive_o2_zero = _make_subscene_frame(tpl_store, (55, 85, 115))

    bundle = build_offline_platform_ports(
        frames=[
            ("hud_init", f_hud),
            ("dive_init", f_dive_init),
            ("dive_o2_zero", f_dive_o2_zero),
            ("hud_after_dive", f_hud),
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
    bundle.ocr.register("dive_init", "gather_auto_btn", [OcrLine("自动", 0.99)])
    bundle.ocr.register(
        "dive_o2_zero",
        "gather_diving_status",
        [
            OcrLine("氧气剩余 00:00:00", 0.99),
            OcrLine("废金属 +65", 0.99),
            OcrLine("海藻 +40", 0.99),
        ],
    )

    desired_config = {
        "gather": {"salvage": False, "fishing": False, "diving": True, "floater": False}
    }
    projection = project_scheduling_config(desired_config)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s3-dive", sink=sink)
    pipeline = Stage3To6Pipeline(
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
    )
    stage1, stage2 = _make_stage1_and_stage2(
        stock={"废金属": 200, "海藻": 100, "木材": 100},
        gatherable_net_gaps={"海藻": 20},
    )

    res = await pipeline.run_stage3(stage1, stage2, desired_config=desired_config)

    assert res.scenes_entered == ("潜水",)
    by_scene = {run.scene: run for run in res.scene_runs}
    assert by_scene["拾荒"].entered is False
    assert by_scene["拾荒"].skipped_reason == "switch_disabled"
    assert by_scene["潜水"].entered is True
    assert by_scene["潜水"].stop_reason == "oxygen_depleted"
    assert by_scene["潜水"].hud_gate_passed_on_return is True
    assert res.updated_stock["废金属"] == 265
    assert res.updated_stock["海藻"] == 140
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
