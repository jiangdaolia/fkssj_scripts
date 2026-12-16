"""公共接缝测试（Ticket #36 Slice 4）：拓扑净缺口（在产/在田扣减、秒产/长耗时分账）、居民过滤/货轮日限与 SafetyRuntime 退让重开闭环。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    FactScope,
    FactStore,
    ModuleRegistry,
    SharedResourceLedger,
    TaskScheduler,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.basic import IslandBasicModule
from backend.engine.modules.island.building import IslandBuildingModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import IslandFarmModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.pipeline_types import (
    CollectorSnapshot,
    FarmHarvestSnapshot,
    FixedReductionCalibration,
    Stage1Result,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.engine.scheduling_projector import (
    predict_instant_craft_items,
    project_scheduling_config,
)
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import run_module_task_unit

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 22, 12), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _paint_green_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _paste_scaled_item(
    frame: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    center: tuple[int, int],
    *,
    panel: str,
) -> None:
    tmpl = store.get_item_template(item_name)
    scale = store.calibration.get_panel_scale(panel) / store.calibration.get_panel_scale(
        tmpl.reference_panel
    )
    th, tw = tmpl.image_bgr.shape[:2]
    rtw = max(8, int(round(tw * scale)))
    rth = max(8, int(round(th * scale)))
    resized = cv2.resize(tmpl.image_bgr, (rtw, rth), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x1 = cx - rtw // 2
    y1 = cy - rth // 2
    frame[y1 : y1 + rth, x1 : x1 + rtw] = resized


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: dict[int, list[str]],
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 55, 45), dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    berth_y = {1: (412, 455, 492), 2: (823, 866, 903), 3: (1234, 1277, 1314)}
    crate_xs = (240, 378, 515, 653)
    for b_idx, states in berth_crates.items():
        cy, ny1, ny2 = berth_y[b_idx]
        for c_idx, st in enumerate(states):
            cx = crate_xs[c_idx]
            if st == "loaded":
                _paint_green_rect(frame, cx - 28, cy - 28, cx + 28, cy + 28)
            elif st == "ready":
                _paint_green_rect(frame, cx - 18, ny1 + 8, cx + 18, ny2 - 8)
    return frame


def _make_resident_panel_frame(
    store: VisionTemplateStore,
    items: list[tuple[str, bool]],
    *,
    green_submit_btn: bool = True,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 72), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    xs_by_count = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_by_count[len(items)]
    for idx, (item_name, _is_red) in enumerate(items):
        sx = xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1320), panel="resident")
    if green_submit_btn:
        _paint_green_rect(frame, 355, 1525, 535, 1595)
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "e2e.db")
    acc = store.create_account(
        nickname="端到端测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-e2e",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("with_farm_ledger_wheat", [True, False])
async def test_stage2_topological_net_gap_deducts_in_progress_and_farm_ledger_and_splits_instant_vs_long(
    tmp_path: Path,
    with_farm_ledger_wheat: bool,
) -> None:
    """拓扑净缺口正确扣减在产父配方与农田台账在种产额（冷启动未知云朵保守按 0），并精准拆出秒产/长耗时/农田/基础原料账本。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    # Trade Berth 1 缺 2 箱：海藻酒 需要 4（库 1 -> 预留 1，未满足 3），衣服 需要 2（库 0 -> 未满足 2）
    f_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
    )
    f_card = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(f_card, tpl_store, "trade_close_x")

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_in", f_hud),
            ("port", f_port),
            ("card_0", f_card),
            ("card_1", f_card),
            ("port_wd0", f_port),
            ("hud_wd", f_hud),
            ("hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port", "trade_berth_2_btn", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("port", "trade_berth_3_btn", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register(
        "card_0", "trade_crate_detail", [OcrLine("海藻酒", 0.99), OcrLine("需要: 1/4", 0.99)]
    )
    bundle.ocr.register(
        "card_1", "trade_crate_detail", [OcrLine("衣服", 0.99), OcrLine("需要: 0/2", 0.99)]
    )

    cfg = {
        "island": {
            "cargo": True,
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
                "disabledFactories": ["种子厂", "军工厂"],
            },
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": "demand",
                "seedFactory": True,
                "demandPriority": ["trade"],
            },
            "resident": {"enabled": False},
        },
        "guild": {"enabled": False, "order": False},
    }
    registry = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
        ]
    )
    from backend.engine.modules.island._supply_helpers import sync_context_from_shared_ledger

    projection = project_scheduling_config(cfg, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-gap", sink=sink)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
    )

    # 在产队列：海藻酒 x1, 酒精 x1；农田台账：有 1 块小麦 (yield=5) vs 冷启动 0
    in_prog = {"海藻酒": 1, "酒精": 1}
    if with_farm_ledger_wheat:
        in_prog["小麦"] = 5

    # 固定减时 1320s (22分钟)：布匹(300s) & 鱼肠线(300s) 入选秒产；海藻酒(3600s) & 酒精(3600s) & 衣服(1800s) 为长耗时
    predicted_instant = predict_instant_craft_items(fixed_reduction_seconds=1320)
    cal = FixedReductionCalibration(
        day_key="2025-12-13",
        calibrated=True,
        from_cache=True,
        command_center_secs=720,
        collection_secs=600,
        total_fixed_reduction_secs=1320,
        predicted_instant_items=predicted_instant,
    )

    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key="2025-12-13",
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    fact_store = FactStore.with_builtin_providers(
        day_key=ctx.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    fact_store.set_fact(
        "island.basic:fixed_reduction",
        cal,
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    fact_store.set_fact(
        "island.farm:plots",
        FarmHarvestSnapshot(
            enabled=True,
            growing_crop_yield_from_ledger={"小麦": 5} if with_farm_ledger_wheat else {},
        ),
        scope=FactScope.WAVE,
        producer_task_id="island.farm:harvest",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"海藻酒": 1, "衣服": 0}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    ctx.fact_store = fact_store
    await ctx.hydrate_persisted_state()
    ledger.set_inventory_snapshot(
        stock={"海藻酒": 1, "衣服": 0},
        in_progress=in_prog,
        free_slots_by_building={"海产厨房": 5, "农作物厨房": 5},
        effective_instant_items=predicted_instant,
    )
    ledger.mark_fresh()
    ledger.recompute()
    sync_context_from_shared_ledger(ctx)
    cargo_mod = registry.get("island.cargo")
    assert cargo_mod is not None
    await run_module_task_unit(
        cargo_mod, "island.cargo:berth_1", ctx, enforce_hud_gates=True
    )
    ledger.recompute()
    sync_context_from_shared_ledger(ctx)
    assert ledger.gap_plan is not None
    plan = ledger.gap_plan
    instant_craft_gaps = {
        k: v for k, v in plan.factory_net_gaps.items() if k in predicted_instant
    }
    long_craft_gaps = {
        k: v for k, v in plan.factory_net_gaps.items() if k not in predicted_instant
    }
    instant_craft_gaps_by_building = {
        b: {k: v for k, v in m.items() if k in predicted_instant}
        for b, m in plan.factory_gaps_by_building.items()
    }
    instant_craft_gaps_by_building = {
        b: m for b, m in instant_craft_gaps_by_building.items() if m
    }

    # 海藻酒：未满足 3 - 在产 1 = 净缺口 2；酒精：2*1 - 在产 1 = 净缺口 1；衣服：未满足 2 = 净缺口 2
    assert long_craft_gaps["海藻酒"] == 2
    assert long_craft_gaps["酒精"] == 1
    assert long_craft_gaps["衣服"] == 2

    # 衣服净缺口 2 -> 展开 布匹 x2 与 鱼肠线 x2 -> 均命中当日秒产清单，必须分流到 instant_craft_gaps！
    assert instant_craft_gaps == {"布匹": 2, "鱼肠线": 2}
    assert instant_craft_gaps_by_building == {
        "材料厂": {"布匹": 2},
        "切鱼厂": {"鱼肠线": 2},
    }

    # 基础原料净缺口：海藻(2*6=12), 玻璃(1*20=20), 木材(1*20=20), 塑料(2*10=20), 碎布(2*20=40), 鱼(2*20=40)
    assert plan.gatherable_net_gaps == {
        "海藻": 12,
        "玻璃": 20,
        "木材": 20,
        "塑料": 20,
        "碎布": 40,
        "鱼": 40,
    }

    if with_farm_ledger_wheat:
        # 农田台账 1 块小麦产额 5 覆盖酒精所需 3 小麦 -> 农田净缺口为 0，不触发小麦种子/绿洲原种需求
        assert plan.farm_crop_gaps == {}
        assert "小麦种子" not in long_craft_gaps
        assert plan.restricted_raw_needs == {}
    else:
        # 冷启动未知云朵保守按 0 -> 小麦净缺口 3 -> 需 1 块地 -> 触发 1 个小麦种子 -> 需 1700 绿洲原种
        assert plan.farm_crop_gaps["小麦"].net_gap == 3
        assert plan.farm_crop_gaps["小麦"].plots_needed == 1
        assert long_craft_gaps["小麦种子"] == 1
        assert plan.restricted_raw_needs == {"绿洲原种": 1700}

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage2_resident_filters_and_trade_daily_load_limit(tmp_path: Path) -> None:
    """验证贸易每日装货上限截断并建立预留，以及居民订单 blockedMaterials / stockThreshold 过滤生效。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    # 贸易港口：Berth 1 有 2 个 ready 箱，但 cargoDailyLoadLimit=1 -> 仅装 1 箱，第 2 箱停装并建预留
    f_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "ready", "ready"]},
    )
    f_card = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(f_card, tpl_store, "trade_close_x")

    # 居民槽位：0=衣服(在 blockedMaterials 中 -> 跳过)；1=海藻酒(库 5，stockThreshold=4 -> 仅可动用 1 < 2 -> 跳过)
    f_res_blocked = _make_resident_panel_frame(tpl_store, [("衣服", False)], green_submit_btn=True)
    f_res_thresh = _make_resident_panel_frame(tpl_store, [("海藻酒", False)], green_submit_btn=True)

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            ("trade_hud_in", f_hud),
            ("port", f_port),
            ("card_0", f_card),
            ("after_load_0", f_port),
            ("card_1", f_card),
            ("port_wd0", f_port),
            ("trade_hud_wd", f_hud),
            ("trade_hud_exit", f_hud),
            ("res_hud_in", f_hud),
            ("res_0", f_res_blocked),
            ("res_1", f_res_thresh),
            ("res_2", f_res_blocked),
            ("res_3", f_res_blocked),
            ("res_wd0", f_res_blocked),
            ("res_hud_wd", f_hud),
            ("res_hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port", "trade_berth_2_btn", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("port", "trade_berth_3_btn", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register(
        "card_0", "trade_crate_detail", [OcrLine("酒精", 0.99), OcrLine("需要: 5/2", 0.99)]
    )
    bundle.ocr.register(
        "card_1", "trade_crate_detail", [OcrLine("小麦种子", 0.99), OcrLine("需要: 6/2", 0.99)]
    )
    for rid, frac_txt in (("res_0", "5/1"), ("res_1", "5/2"), ("res_2", "5/1"), ("res_3", "5/1")):
        bundle.ocr.register(rid, "resident_slot_count", [OcrLine("1", 0.99)])
        bundle.ocr.register(rid, "resident_slot_0", [OcrLine(frac_txt, 0.99)])

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 1,
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade", "resident"],
            },
            "farm": {"enabled": False},
            "resident": {
                "enabled": True,
                "dailyCap": 40,
                "stockThreshold": 4,
                "blockedMaterials": ["衣服"],
                "skipProductionRequiredOrders": True,
            },
        },
        "guild": {"enabled": False, "order": False},
    }
    registry = ModuleRegistry(
        [
            IslandFactoryModule(),
            IslandCargoModule(),
            IslandResidentModule(),
        ]
    )
    from backend.engine.modules.island._supply_helpers import sync_context_from_shared_ledger

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-flt", sink=sink)
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
    )
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    fact_store_flt = FactStore.with_builtin_providers(
        day_key=ctx.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    fact_store_flt.set_fact(
        "island.factory:snapshot",
        {"stock": {"酒精": 5, "小麦种子": 6, "衣服": 5, "海藻酒": 5}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=bundle.clock.now_ms(),
    )
    ctx.fact_store = fact_store_flt
    await ctx.hydrate_persisted_state()
    ledger.set_inventory_snapshot(stock={"酒精": 5, "小麦种子": 6, "衣服": 5, "海藻酒": 5})
    ledger.mark_fresh()
    ledger.recompute()
    sync_context_from_shared_ledger(ctx)
    cargo_mod = registry.get("island.cargo")
    res_mod = registry.get("island.resident")
    assert cargo_mod is not None and res_mod is not None
    await run_module_task_unit(
        cargo_mod, "island.cargo:berth_1", ctx, enforce_hud_gates=True
    )
    await run_module_task_unit(
        res_mod, "island.resident:deliver", ctx, enforce_hud_gates=True
    )
    ledger.recompute()
    sync_context_from_shared_ledger(ctx)
    trade_res = ctx.get_module_output("island.cargo")
    resident_res = ctx.get_module_output("island.resident")

    assert trade_res.crates_loaded_now == 1
    assert trade_res.daily_loads_used == 1
    assert resident_res.submitted_count == 0
    reasons = {r.skipped_reason for r in resident_res.records}
    assert "blocked_material" in reasons
    assert "below_stock_threshold" in reasons
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stages_0_to_2_guarded_cycle_restarts_from_clean_hud_after_human_yield(
    tmp_path: Path,
) -> None:
    """全流程受 SafetyRuntime 约束：阶段 1 中途遇人工键鼠活动原地退让，空闲恢复后强制重过干净 HUD 门禁重开新轮并完整跑通阶段 0–2。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    clean_hud = _make_clean_hud_frame(tpl_store)
    cmd_panel = _make_panel_frame(tpl_store, (60, 75, 110))
    coll_panel = _make_panel_frame(tpl_store, (75, 65, 115))
    fac_panel = _make_panel_frame(tpl_store, (65, 75, 110))
    trade_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "loaded"]},
    )

    day_ms = int(datetime(2025, 12, 13, 14, 0, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    bundle = build_offline_platform_ports(
        frames=[
            # Round 1: safety HUD -> factory:collect (强前置 island.factory:snapshot 提权优先)
            # -> basic:calibration (落盘 900s 校准台账) -> building:collector -> cargo:berth_1 (被人工输入打断!)
            ("r1_hud", clean_hud),
            ("r1_fac_entry", clean_hud),
            ("r1_fac_0", fac_panel),
            ("r1_fac_close", fac_panel),
            ("r1_fac_after", fac_panel),
            ("r1_fac_withdraw", fac_panel),
            ("r1_fac_exit", clean_hud),
            ("r1_basic_entry", clean_hud),
            ("r1_cmd", cmd_panel),
            ("r1_coll", coll_panel),
            ("r1_basic_after", clean_hud),
            ("r1_basic_exit", clean_hud),
            ("r1_collector_entry", clean_hud),
            ("r1_collector", clean_hud),
            ("r1_collector_exit", clean_hud),
            ("r1_trade_entry", clean_hud),
            ("r1_trade_interrupted", trade_port),
            # Round 2 (退让空闲恢复): safety HUD (命中校准台账缓存!)
            # -> factory:collect -> collector -> 贸易港口 (entry -> port -> withdraw -> exit)
            ("r2_hud", clean_hud),
            ("r2_fac_entry", clean_hud),
            ("r2_fac_0", fac_panel),
            ("r2_fac_close", fac_panel),
            ("r2_fac_after", fac_panel),
            ("r2_fac_withdraw", fac_panel),
            ("r2_fac_exit", clean_hud),
            ("r2_collector_entry", clean_hud),
            ("r2_collector", clean_hud),
            ("r2_collector_exit", clean_hud),
            ("r2_trade_entry", clean_hud),
            ("r2_trade", trade_port),
            ("r2_trade_wd0", trade_port),
            ("r2_trade_hud_wd", clean_hud),
            ("r2_trade_exit", clean_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=day_ms,
    )

    bundle.ocr.register("r1_hud", "top_bar", [OcrLine("23级", 0.99)])
    bundle.ocr.register("r1_fac_0", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register(
        "r1_fac_0", "factory_detail", [OcrLine("粗铁", 0.99), OcrLine("库存: 12/50", 0.99)]
    )
    bundle.ocr.register("r1_fac_close", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register("r1_cmd", "command_center_appoint", [OcrLine("生产时间减少 10分钟", 0.99)])
    bundle.ocr.register("r1_coll", "collection_bonus_info", [OcrLine("全工厂生产时间减少 5分钟", 0.99)])
    bundle.ocr.register("r2_hud", "top_bar", [OcrLine("23级", 0.99)])
    bundle.ocr.register("r2_fac_0", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register(
        "r2_fac_0", "factory_detail", [OcrLine("粗铁", 0.99), OcrLine("库存: 12/50", 0.99)]
    )
    bundle.ocr.register("r2_fac_close", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register("r2_trade", "trade_berth_1_btn", [OcrLine("返回时间: 00:30:00", 0.99)])
    bundle.ocr.register("r2_trade", "trade_berth_2_btn", [OcrLine("返回时间: 00:30:00", 0.99)])
    bundle.ocr.register("r2_trade", "trade_berth_3_btn", [OcrLine("返回时间: 00:30:00", 0.99)])

    # 在第 1 轮阶段 2 点击进入贸易港口（捕获 r1_trade_interrupted）后注入一次人工键鼠活动
    orig_capture = bundle.window.capture_frame
    injected = {"done": False}

    def _capture_with_yield():
        frame = orig_capture()
        if frame.frame_id == "r1_trade_interrupted" and not injected["done"]:
            injected["done"] = True
            bundle.activity_monitor.trigger_human_input("user_moved_mouse")
        return frame

    bundle.window.capture_frame = _capture_with_yield  # type: ignore[method-assign]

    cfg = {
        "island": {
            "cargo": True,
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": False,
                "demandProduce": True,
                "demandPriority": ["trade"],
            },
            "farm": {"enabled": False},
            "resident": {"enabled": False},
        },
        "guild": {"enabled": False, "order": False},
    }
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-e2e-yield",
        sink=sink,
        config=SafetyRuntimeConfig(foreground_idle_resume_s=1.0, wait_poll_step_s=0.25),
    )
    registry = ModuleRegistry(
        [
            IslandBasicModule(),
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandBuildingModule(),
            IslandCargoModule(),
        ]
    )

    projection = project_scheduling_config(cfg, module_registry=registry)

    async def _run_s0_to_s2(_round_idx: int) -> CycleContext:
        ledger_r = SharedResourceLedger(
            registry=registry,
            projection=projection,
            desired_config=cfg,
            degradation=safety.degradation,
        )
        sched_r = TaskScheduler(
            registry=registry,
            ledger=ledger_r,
            clock_fn=bundle.ports.clock.now_ms,
        )
        ctx_r = CycleContext(
            account_id=account_id,
            epoch=safety.epoch,
            day_key=format_shanghai_day(bundle.clock.now_ms()),
            desired_config=cfg,
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            registered_module_ids=frozenset(registry.module_ids),
        )
        ctx_r.ledger = ledger_r
        await ctx_r.hydrate_persisted_state()
        await sched_r.hydrate(ctx_r)
        await sched_r.drain_until_quiescent(ctx_r)
        return ctx_r

    outcome = await safety.run_guarded_cycle(_run_s0_to_s2, desired_config=cfg)

    assert outcome.status == "restarted_and_completed"
    assert outcome.yield_count == 1
    assert outcome.rounds_started == 2
    assert outcome.hud_gate_runs == 2
    assert outcome.result is not None
    # 第 2 轮已命中第 1 轮落盘的当日台账（900s），不再重复访问指挥中心与藏品
    assert "island.basic:calibration" not in outcome.result.executed_tasks
    assert outcome.result.daily_ledger["fixedReductionCalibrated"] is True
    assert outcome.result.daily_ledger["fixedReductionSecs"] == 900
    assert outcome.result.ledger is not None
    assert outcome.result.ledger.stock["粗铁"] == 12
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
