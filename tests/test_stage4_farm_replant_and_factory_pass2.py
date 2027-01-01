"""公共接缝测试（Ticket #38 Slice 2）：阶段 4 农田三模式贝塞尔补种落盘 + 工厂二趟短路、秒产连搓/10件封顶、<=5s自校准与挂起缺口留槽防抢料。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.engine.assembly import build_default_fact_store
from backend.engine.core import (
    CycleContext,
    FactScope,
    ModuleRegistry,
    SharedResourceLedger,
)
from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT, IslandFactoryModule
from backend.engine.modules.island.farm import FACT_FARM_PLOTS, IslandFarmModule
from backend.engine.pipeline_types import (
    CollectorSnapshot,
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
    FixedReductionCalibration,
    GuildFulfillmentResult,
    ResidentFulfillmentResult,
    Stage0Result,
    Stage0To2Result,
    Stage1Result,
    Stage2Result,
    Stage3Result,
    TopBarObservation,
    TradeFulfillmentResult,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import (
    CropNetGap,
    TopologicalGapPlan,
    project_scheduling_config,
)
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import DemandSeedModule, run_module_task_unit


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage4.db")
    acc = store.create_account(
        nickname="排产测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s4",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


def _build_stage0_to_3(
    *,
    farm: FarmHarvestSnapshot,
    factories: dict[str, FactoryBuildingSnapshot],
    stock: dict[str, int],
    in_progress: dict[str, int] | None = None,
    instant_gaps_by_building: dict[str, dict[str, int]] | None = None,
    long_gaps_by_building: dict[str, dict[str, int]] | None = None,
    farm_crop_gaps: dict[str, CropNetGap] | None = None,
    predicted_instant_items: frozenset[str] = frozenset(),
    observed_instant_items: frozenset[str] = frozenset(),
) -> tuple[Stage0To2Result, Stage3Result]:
    in_prog = dict(in_progress or {})
    inst_by_b = {b: dict(m) for b, m in (instant_gaps_by_building or {}).items()}
    long_by_b = {b: dict(m) for b, m in (long_gaps_by_building or {}).items()}
    inst_flat: dict[str, int] = {}
    for m in inst_by_b.values():
        for k, v in m.items():
            inst_flat[k] = inst_flat.get(k, 0) + v
    long_flat: dict[str, int] = {}
    for m in long_by_b.values():
        for k, v in m.items():
            long_flat[k] = long_flat.get(k, 0) + v

    cal = FixedReductionCalibration(
        day_key="2025-12-13",
        calibrated=True,
        from_cache=True,
        command_center_secs=600,
        collection_secs=600,
        total_fixed_reduction_secs=1200,
        predicted_instant_items=predicted_instant_items,
        observed_instant_items=observed_instant_items,
    )
    stage0 = Stage0Result(
        hud_gate_passed=True,
        window_raised=True,
        top_bar=TopBarObservation(level=24),
        calibration=cal,
    )
    stage1 = Stage1Result(
        camera_reset=True,
        farm=farm,
        factories=factories,
        visited_buildings=tuple(factories.keys()),
        loop_closed=True,
        degraded_buildings=(),
        collector=CollectorSnapshot(attempted=True, claimed=False),
        stock=dict(stock),
        in_progress=in_prog,
        free_slots_by_building={k: v.free_slots for k, v in factories.items()},
        observed_instant_items=observed_instant_items,
    )
    gap_plan = TopologicalGapPlan(
        evaluated_sources=(),
        skipped_sources={},
        reservations_by_source={},
        total_reserved={},
        remaining_free_inventory=dict(stock),
        factory_net_gaps={**inst_flat, **long_flat},
        factory_gaps_by_building={
            b: {**inst_by_b.get(b, {}), **long_by_b.get(b, {})}
            for b in set(inst_by_b) | set(long_by_b)
        },
        farm_crop_gaps=dict(farm_crop_gaps or {}),
        gatherable_net_gaps={},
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
        remaining_free_inventory=dict(stock),
        gap_plan=gap_plan,
        instant_craft_gaps=inst_flat,
        instant_craft_gaps_by_building=inst_by_b,
        long_craft_gaps=long_flat,
        long_craft_gaps_by_building=long_by_b,
        farm_crop_gaps=dict(farm_crop_gaps or {}),
        gatherable_net_gaps={},
        restricted_raw_needs={},
    )
    s02 = Stage0To2Result(
        day_key="2025-12-13",
        stage0=stage0,
        stage1=stage1,
        stage2=stage2,
        predicted_instant_items=predicted_instant_items,
        observed_instant_items=observed_instant_items,
    )
    s3 = Stage3Result(
        material_statuses={},
        scene_runs=(),
        scenes_entered=(),
        gained_materials={},
        updated_stock=dict(stock),
        all_full_skipped=False,
    )
    return s02, s3


async def _run_modular_stage4(
    *,
    bundle,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    cfg: dict,
    s02: Stage0To2Result,
    s3: Stage3Result,
) -> CycleContext:
    from backend.engine.core.demand_table import ModuleDemandTable

    farm_mod = IslandFarmModule()
    factory_mod = IslandFactoryModule()
    seed_mod = DemandSeedModule()
    registry = ModuleRegistry([farm_mod, factory_mod, seed_mod])
    projection = project_scheduling_config(cfg, module_registry=registry)
    demand_table = ModuleDemandTable(
        registry=registry,
        epoch=safety.epoch,
        day_key=s02.day_key,
    )
    ledger = SharedResourceLedger()
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=s02.day_key,
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    ctx.demand_table = demand_table
    fact_store = build_default_fact_store(
        day_key=s02.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    fact_store.set_fact(
        "island.basic:fixed_reduction",
        s02.stage0.calibration,
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=s02.day_key,
    )
    fact_store.set_fact(
        FACT_FARM_PLOTS,
        s02.stage1.farm,
        scope=FactScope.WAVE,
        producer_task_id="island.farm:harvest",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=s02.day_key,
    )
    fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": dict(s02.stage1.factories),
            "visited_buildings": s02.stage1.visited_buildings,
            "observed_instant_items": frozenset(s02.observed_instant_items),
            "free_slots_by_building": dict(s02.stage1.free_slots_by_building),
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=s02.day_key,
    )
    ctx.fact_store = fact_store
    await ctx.hydrate_persisted_state()
    if s02.observed_instant_items:
        existing_obs = set(ctx.daily_ledger.get("observedInstantItems") or ())
        ctx.daily_ledger["observedInstantItems"] = sorted(
            existing_obs | set(s02.observed_instant_items)
        )
    stock_map = dict(s3.updated_stock)
    in_prog_map = dict(s02.stage1.in_progress)
    eff_instant = set(s02.predicted_instant_items) | set(s02.observed_instant_items)
    from backend.engine.core.demand_table import ModuleDemandTable

    demand_table = ModuleDemandTable(registry=registry, epoch=safety.epoch)
    ctx.demand_table = demand_table
    ledger.set_inventory_snapshot(
        stock=stock_map,
        in_progress=in_prog_map,
        free_slots_by_building=dict(s02.stage1.free_slots_by_building),
        effective_instant_items=eff_instant,
    )
    seed_demands: dict[str, int] = {}
    for item, gap in s02.stage2.instant_craft_gaps.items():
        if gap > 0:
            seed_demands[item] = (
                int(stock_map.get(item, 0)) + int(in_prog_map.get(item, 0)) + int(gap)
            )
    for item, gap in s02.stage2.long_craft_gaps.items():
        if gap > 0:
            seed_demands[item] = (
                int(stock_map.get(item, 0)) + int(in_prog_map.get(item, 0)) + int(gap)
            )
    for crop, crop_gap in s02.stage2.farm_crop_gaps.items():
        if crop_gap.net_gap > 0:
            seed_demands[crop] = (
                int(stock_map.get(crop, 0))
                + int(in_prog_map.get(crop, 0))
                + int(crop_gap.net_gap)
            )
    if seed_demands:
        seed_mod.seed(demand_table, seed_demands)
    if projection.farm.enabled and projection.farm.planting_enabled:
        await run_module_task_unit(farm_mod, "island.farm:replant", ctx)
    if projection.factory.enabled and projection.factory.produce_enabled:
        await run_module_task_unit(factory_mod, "island.factory:produce", ctx)
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("plant_mode", ["demand", "custom", "automatic"])
async def test_stage4_farm_replant_supports_all_three_modes_bezier_drag_and_persists_plot_ledger(
    tmp_path: Path,
    plant_mode: str,
) -> None:
    """阶段 4 农田严格支持 demand / custom / automatic 三模式贝塞尔拖拽补种，持久化地块台账且零触碰 farm_auto_plant_vip。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_farm = _make_panel_frame(tpl_store, (80, 95, 65))

    bundle = build_offline_platform_ports(
        frames=[("farm", f_farm)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    farm_ui = {
        "empty": 3,
        "seeds": {"小麦种子": 5, "玉米种子": 4, "土豆种子": 3},
    }
    orig_drag = bundle.ports.input_driver.drag

    def _track_plant_drag(sx: float, sy: float, ex: float, ey: float, **kwargs) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        lbl = str(kwargs.get("label") or "")
        if "farm_plant:" in lbl and farm_ui["empty"] > 0:
            crop_name = lbl.split("farm_plant:", 1)[-1].split(":", 1)[0]
            seed_key = f"{crop_name}种子"
            if farm_ui["seeds"].get(seed_key, 0) > 0:
                farm_ui["seeds"][seed_key] -= 1
                farm_ui["empty"] -= 1

    def _farm_ocr(_roi, _fid, roi_name, _bbox) -> list[OcrLine]:
        if roi_name == "farm_header":
            return [OcrLine(f"农田 空地:{farm_ui['empty']} 成熟:0", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 10", 0.99), OcrLine("玉米: 0", 0.99), OcrLine("土豆: 20", 0.99)]
        if roi_name == "farm_seed_stock":
            return [
                OcrLine(f"{k}: {v}", 0.99) for k, v in farm_ui["seeds"].items()
            ]
        return []

    bundle.ports.input_driver.drag = _track_plant_drag  # type: ignore[method-assign]
    bundle.ocr._resolver = _farm_ocr

    # 预先写入 1 块已收割旧地块与 1 块仍在田地块
    await sink.upsert_farm_plots(
        account_id,
        {
            0: {"plotIndex": 0, "crop": "小麦", "plantedAt": 1_765_590_000_000},
            1: {"plotIndex": 1, "crop": "土豆", "plantedAt": 1_765_598_000_000},
        },
        now_ms=1_765_598_000_000,
    )

    cfg = {
        "island": {
            "factory": {"enabled": False, "produce": False},
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": plant_mode,
                "seedFactory": True,
                "cropSettings": [
                    {"itemId": "小麦", "priority": 1, "stock": 10},
                    {"itemId": "玉米", "priority": 2, "stock": 15},
                    {"itemId": "土豆", "priority": 3, "stock": 0},
                ],
            },
        }
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-farm", sink=sink)

    farm_gaps = (
        {"玉米": CropNetGap(crop="玉米", net_gap=10, plots_needed=2, seed_item="玉米种子")}
        if plant_mode == "demand"
        else {}
    )
    farm_snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=1,
        empty_plots=2,
        crop_stock={"小麦": 10, "玉米": 0, "土豆": 20},
        seed_stock={"小麦种子": 5, "玉米种子": 4, "土豆种子": 3},
        growing_crop_yield_from_ledger={"土豆": 5},
    )
    s02, s3 = _build_stage0_to_3(
        farm=farm_snap,
        factories={},
        stock={"小麦": 10, "玉米": 0, "土豆": 20, "小麦种子": 5, "玉米种子": 4, "土豆种子": 3},
        farm_crop_gaps=farm_gaps,
    )

    ctx = await _run_modular_stage4(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        s02=s02,
        s3=s3,
    )
    farm_res = ctx.get_module_output("island.farm:replant")
    assert farm_res is not None
    assert farm_res.enabled is True
    assert farm_res.plant_mode == plant_mode
    assert farm_res.available_empty_plots == 3
    if plant_mode == "demand":
        assert farm_res.planted_by_crop == {"玉米": 2}
    elif plant_mode == "custom":
        # 小麦已达 stock=10；玉米 stock=15 缺 15 -> 需 3 块地，全种玉米
        assert farm_res.planted_by_crop == {"玉米": 3}
    else:
        # automatic 模式优先补库存最低的玉米，绝不点 VIP 自动种植
        assert sum(farm_res.planted_by_crop.values()) == 3
        assert farm_res.planted_by_crop.get("玉米", 0) >= 1

    # 验证通过 HumanizedInputDriver.drag 执行贝塞尔鼠标按下/移动/抬起，且 mouse 已完全释放
    assert any(a.kind == "mouse_down" for a in bundle.raw_input.actions)
    assert any(a.kind == "mouse_move" for a in bundle.raw_input.actions)
    assert any(a.kind == "mouse_up" for a in bundle.raw_input.actions)
    assert bundle.raw_input.is_mouse_pressed is False

    # 验证持久化落盘到 real_engine_runtime_state.farmPlots
    persisted = store.get_real_engine_runtime_state(account_id)["farmPlots"]
    assert len(persisted) == 1 + len(farm_res.planted_records)  # 1 块仍在田土豆 + 本轮新种地块
    assert "1" in persisted and persisted["1"]["crop"] == "土豆"
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage4_short_circuits_factory_pass2_when_all_factories_full_and_no_instant_gaps(
    tmp_path: Path,
) -> None:
    """全厂满 6/6 槽、阶段 1 未收货释槽且无待搓秒产缺口时，阶段 4 直接短路跳过二趟工厂遍历。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(frames=[], template_store=tpl_store, jitter_scale=0.0)

    cfg = {
        "island": {
            "factory": {"enabled": True, "gain": True, "produce": True, "keepStock": 50},
            "farm": {"enabled": False},
        }
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-sc", sink=sink)

    factories = {
        "材料厂": FactoryBuildingSnapshot(
            official_name="材料厂",
            short_name="材料厂",
            claimed_finished=False,
            stock={"布匹": 2},
            in_progress={"布匹": 6},
            queue_occupied=6,
            queue_capacity=6,
            free_slots=0,
        ),
        "金属厂": FactoryBuildingSnapshot(
            official_name="金属厂",
            short_name="金属厂",
            claimed_finished=False,
            stock={"粗铁": 1},
            in_progress={"粗铁": 6},
            queue_occupied=6,
            queue_capacity=6,
            free_slots=0,
        ),
    }
    s02, s3 = _build_stage0_to_3(
        farm=FarmHarvestSnapshot(enabled=False),
        factories=factories,
        stock={"布匹": 2, "粗铁": 1, "碎布": 200, "木材": 200, "塑料": 200, "废金属": 200},
        in_progress={"布匹": 6, "粗铁": 6},
        instant_gaps_by_building={},
        long_gaps_by_building={"金属厂": {"粗铁": 2}},
    )

    ctx = await _run_modular_stage4(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        s02=s02,
        s3=s3,
    )

    produce_out = ctx.get_module_output("island.factory:produce") or {}
    assert produce_out.get("pass2_short_circuited") is True
    assert dict(produce_out.get("buildings") or {}) == {}
    assert len(bundle.raw_input.clicks) == 0
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage4_instant_craft_mandatory_gap_idle_cap_10_and_dynamic_5s_self_calibration(
    tmp_path: Path,
) -> None:
    """验证工厂二趟顺手收货、秒产刚性缺口原地连搓、空闲秒产单厂单轮 <= 10 件封顶，以及首槽 <= 5s 动态自校准落盘。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_fac = _make_panel_frame(tpl_store, (64, 72, 92))

    # 帧序列回调：根据动态状态返回对应面板 OCR
    # 材料厂：首次进入有 可领取；布匹在 predicted_instant_items（刚性缺口 3 件 + 空闲秒产封顶 10 件）
    # 金属厂：粗铁未在 predicted_instant_items，首次排产后 slot1_countdown 返回 00:00:04 -> 动态自校准并原地连搓
    call_state = {
        "factory_idx": 0,
        "freed_claimed": False,
        "produced_ready": False,
    }
    factory_sequence = ["材料厂 3级", "金属厂 1级", "材料厂 3级"]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "factory_title":
            idx = min(call_state["factory_idx"], len(factory_sequence) - 1)
            return [OcrLine(factory_sequence[idx], 0.99)]
        if roi_name == "factory_claimable":
            if (call_state["factory_idx"] == 0 and not call_state["freed_claimed"]) or call_state["produced_ready"]:
                return [OcrLine("可领取", 0.99)]
            return []
        if roi_name == "factory_slot1_countdown":
            if call_state["factory_idx"] == 1:
                return [OcrLine("00:00:04", 0.99)]
            return [OcrLine("00:00:02", 0.99)] if call_state["produced_ready"] else []
        return []

    bundle = build_offline_platform_ports(
        frames=[("fac", f_fac)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr._resolver = _ocr_resolver

    # 每次点击切厂/收货/排产推进真实界面状态跃迁
    orig_click = bundle.raw_input.click

    def _tracking_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "factory_prev_arrow" in label or "factory_next_arrow" in label:
            call_state["factory_idx"] += 1
            call_state["produced_ready"] = False
        elif "claim_freed:" in label or "claim_before_leave:" in label:
            call_state["freed_claimed"] = True
            call_state["produced_ready"] = False
        elif "stage4:produce:" in label:
            call_state["produced_ready"] = True
        elif "stage4:instant_claim:" in label:
            call_state["produced_ready"] = False

    bundle.raw_input.click = _tracking_click  # type: ignore[method-assign]

    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "keepStock": 40,
                "disabledFactories": ["种子厂", "军工厂"],
            },
            "farm": {"enabled": False},
        }
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-inst", sink=sink)

    factories = {
        "材料厂": FactoryBuildingSnapshot(
            official_name="材料厂",
            short_name="材料厂",
            level=3,
            claimed_finished=True,
            stock={"布匹": 0, "长绳": 50, "粗纸": 50, "预制板": 50},
            in_progress={},
            queue_occupied=0,
            queue_capacity=6,
            free_slots=6,
        ),
        "金属厂": FactoryBuildingSnapshot(
            official_name="金属厂",
            short_name="金属厂",
            level=1,
            claimed_finished=False,
            stock={"粗铁": 0},
            in_progress={},
            queue_occupied=0,
            queue_capacity=6,
            free_slots=6,
        ),
    }
    stock = {
        **factories["材料厂"].stock,
        **factories["金属厂"].stock,
        "碎布": 500,
        "塑料": 500,
        "木材": 500,
        "废金属": 500,
        "玻璃": 500,
        "淡水": 500,
    }
    s02, s3 = _build_stage0_to_3(
        farm=FarmHarvestSnapshot(enabled=False),
        factories=factories,
        stock=stock,
        instant_gaps_by_building={"材料厂": {"布匹": 3}},
        long_gaps_by_building={"金属厂": {"粗铁": 2}},  # 初始未预判为秒产，但首槽实测 00:00:04 <= 5s
        predicted_instant_items=frozenset({"布匹"}),
    )

    ctx = await _run_modular_stage4(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        s02=s02,
        s3=s3,
    )

    produce_out = ctx.get_module_output("island.factory:produce") or {}
    factory_pass2_buildings = produce_out.get("buildings") or {}
    assert produce_out.get("pass2_short_circuited") is False
    assert tuple(factory_pass2_buildings.keys()) == ("材料厂", "金属厂")

    # 材料厂（Issue #158 统一闭环）：produce 顺手收货 + 刚性缺口布匹 3 件 + 原地补满备货水位
    mat_res = factory_pass2_buildings["材料厂"]
    assert mat_res.claimed_freed_storage is True
    assert mat_res.instant_mandatory_crafted == {"布匹": 3}
    assert mat_res.instant_idle_crafted == {"布匹": 22}
    assert ctx.ledger is not None and ctx.ledger.stock["布匹"] == 25

    # 金属厂：粗铁首槽实测 4s <= 5s -> 动态追加至当日实测秒产台账并原地搓齐刚性缺口 2 件 + 顺手补满备货水位
    metal_res = factory_pass2_buildings["金属厂"]
    fac_fact = ctx.fact_store.get_fact(FACT_FACTORY_SNAPSHOT) if ctx.fact_store is not None else None
    obs_instant = set((fac_fact.value or {}).get("observed_instant_items") or ()) if fac_fact is not None else set()
    assert "粗铁" in obs_instant
    assert "粗铁" in metal_res.newly_observed_instant_items
    assert metal_res.instant_mandatory_crafted.get("粗铁", 0) == 2

    ledger = store.get_real_engine_daily_ledger(account_id, day_key="2025-12-13")
    assert "粗铁" in ledger["observedInstantItems"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage4_pending_blocked_gap_reserves_one_free_slot_and_protects_shared_scarce_material(
    tmp_path: Path,
) -> None:
    """前置挂起缺口存在时，空闲长耗时排产至少预留 1 个空槽，且严禁抢占挂起缺口所需的共享紧缺基础原料。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_fac = _make_panel_frame(tpl_store, (64, 72, 92))

    call_state = {"factory_idx": 0}
    factory_sequence = ["海产厨房 3级", "海产厨房 3级"]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "factory_title":
            idx = min(call_state["factory_idx"], len(factory_sequence) - 1)
            return [OcrLine(factory_sequence[idx], 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:45:00", 0.99)]
        return []

    bundle = build_offline_platform_ports(
        frames=[("fac", f_fac)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr._resolver = _ocr_resolver
    orig_click = bundle.raw_input.click

    def _tracking_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "factory_prev_arrow" in label or "factory_next_arrow" in label:
            call_state["factory_idx"] += 1

    bundle.raw_input.click = _tracking_click  # type: ignore[method-assign]

    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "keepStock": 30,
                "disabledFactories": ["种子厂", "军工厂"],
            },
            "farm": {"enabled": False},
        }
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-rsv", sink=sink)

    # 海产厨房：挂起刚性缺口 海藻酒 x2（需 酒精 x2 + 海藻 x12，当前酒精=0 被阻塞！）
    # 烤鱼（仅需鱼）可空闲排产，但海藻汤/海藻类空闲品需共享紧缺海藻（当前海藻恰好=12，全部应留给挂起的海藻酒）
    # 且当前有 4 个空槽，因存在挂起缺口，空闲排产最多占用 3 槽，至少预留 1 个空槽！
    factories = {
        "海产厨房": FactoryBuildingSnapshot(
            official_name="海产厨房",
            short_name="食品厂",
            claimed_finished=False,
            stock={"海藻酒": 0, "烤鱼": 0},
            in_progress={"海藻酒": 2},
            queue_occupied=2,
            queue_capacity=6,
            free_slots=4,
        ),
    }
    stock = {
        "海藻酒": 0,
        "烤鱼": 0,
        "海藻汁": 0,
        "酒精": 0,     # 导致海藻酒刚性缺口阻塞挂起
        "海藻": 25,    # 海藻酒 x2 需预留 12，仅余 13 < 海藻汁所需 20，空闲排产严禁抢走！
        "玻璃": 100,   # 若不防抢料，海藻汁(20海藻+10玻璃)本会直接吃掉 20 海藻！
        "鱼": 500,     # 烤鱼使用充足的鱼与木材，不受海藻限制，但受预留 1 空槽限制
        "木材": 500,
        "淡水": 500,
    }
    s02, s3 = _build_stage0_to_3(
        farm=FarmHarvestSnapshot(enabled=False),
        factories=factories,
        stock=stock,
        in_progress={"海藻酒": 2},
        long_gaps_by_building={"海产厨房": {"海藻酒": 2}},
    )

    ctx = await _run_modular_stage4(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        s02=s02,
        s3=s3,
    )

    produce_out = ctx.get_module_output("island.factory:produce") or {}
    bldg_res = produce_out["buildings"]["海产厨房"]
    # 新契约：非空厂（占 2 槽余 4 槽）不再往队尾补排秒产，保留 4 空位与挂起刚性缺口且绝不抢走预留海藻
    assert bldg_res.free_slots_after == 4
    assert sum(bldg_res.long_idle_queued.values()) == 0
    assert (produce_out.get("pending_unmet_gaps") or {}).get("海藻酒", 0) == 2
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage4_special_buildings_fresh_water_priority_seed_dual_track_and_arsenal_watermarks(
    tmp_path: Path,
) -> None:
    """验证海水提取厂淡水优先、选种厂双轨护绿洲原种（不冲常规上限）、兵工厂按 6 项军工品水位排产。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_fac = _make_panel_frame(tpl_store, (64, 72, 92))

    call_state = {"factory_idx": 0}
    factory_sequence = ["海水提取厂 3级", "选种厂 2级", "兵工厂 2级", "海水提取厂 3级"]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "factory_title":
            idx = min(call_state["factory_idx"], len(factory_sequence) - 1)
            return [OcrLine(factory_sequence[idx], 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:30:00", 0.99)]
        return []

    bundle = build_offline_platform_ports(
        frames=[("fac", f_fac)],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr._resolver = _ocr_resolver
    orig_click = bundle.raw_input.click

    def _tracking_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "factory_prev_arrow" in label or "factory_next_arrow" in label:
            call_state["factory_idx"] += 1

    bundle.raw_input.click = _tracking_click  # type: ignore[method-assign]

    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "keepStock": 50,
                "disabledFactories": ["种子厂", "军工厂"],
                "freshWaterStock": 4,
                "seedRestock": True,
                "seedStockMin": 2,
                "seedStock": {"小麦种子": 3, "玉米种子": 0},
                "arsenalStock": {"耐火砖": 2, "高温合金": 0, "炮弹": 0, "压电陶瓷": 0, "碳纤维": 0, "液态金属": 0},
            },
            "farm": {"enabled": True, "plantingEnabled": False, "plantMode": "custom", "seedFactory": True},
        }
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s4-spec", sink=sink)

    factories = {
        "海水提取厂": FactoryBuildingSnapshot(
            official_name="海水提取厂", short_name="海水厂", free_slots=6, stock={"淡水": 0}
        ),
        "选种厂": FactoryBuildingSnapshot(
            official_name="选种厂", short_name="种子厂", free_slots=6, stock={"小麦种子": 1, "玉米种子": 0}
        ),
        "兵工厂": FactoryBuildingSnapshot(
            official_name="兵工厂", short_name="军工厂", free_slots=6, stock={"耐火砖": 0}
        ),
    }
    stock = {
        "淡水": 0,
        "小麦种子": 1,
        "玉米种子": 0,
        "耐火砖": 0,
        "绿洲原种": 100_000,
        "木材": 500,
        "塑料": 500,
        "碎布": 500,
        "鱼": 500,
        "废金属": 500,
        "玻璃": 500,
        "海藻": 500,
        "粗铁": 50,
        "铁钉": 50,
        "红砖": 50,
        "水泥": 50,
    }
    s02, s3 = _build_stage0_to_3(
        farm=FarmHarvestSnapshot(enabled=False),
        factories=factories,
        stock=stock,
    )

    ctx = await _run_modular_stage4(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        s02=s02,
        s3=s3,
    )

    produce_out = ctx.get_module_output("island.factory:produce") or {}
    pass2_buildings = produce_out["buildings"]
    # 1. 海水提取厂（常规厂）：Issue #158 合并后由统一 produce 闭环按淡水优先水位排产
    assert pass2_buildings["海水提取厂"].long_idle_queued.get("淡水", 0) >= 1
    # 2. 选种厂：保留专属双轨护绿洲原种，遵循 ADR-0024 <= 5 分钟封顶（小麦种子 30 分钟 > 5 分钟仅排 1 槽即停），
    #    绝不冲常规 50 上限，也不乱造玉米种子
    assert pass2_buildings["选种厂"].long_idle_queued == {"小麦种子": 1}
    # 3. 兵工厂：保留专属 arsenalStock 水位，仅补耐火砖 2 个
    assert pass2_buildings["兵工厂"].long_idle_queued.get("耐火砖", 0) <= 2
    assert set(pass2_buildings["兵工厂"].long_idle_queued.keys()) <= {"耐火砖"}
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

