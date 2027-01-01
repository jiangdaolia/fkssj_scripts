"""公共接缝测试（Ticket #36 Slice 2）：阶段 1 视口复位、农田收割、动态 < / > 13/15 座生产建筑闭环建账、位移降级与资源收集器。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.artifacts import SanitizedSnapshotStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import run_module_task_unit


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore, *, with_collector_bubble: bool = False) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 22, 12), dtype=np.uint8)
    if with_collector_bubble:
        from backend.engine.modules.island.building import RESOURCE_COLLECTOR_ROI

        x1, y1, x2, y2 = RESOURCE_COLLECTOR_ROI
        frame[y1:y2, x1:x2] = (40, 200, 230)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage1.db")
    acc = store.create_account(
        nickname="阶段1测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s1",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


def _base_stage1_config() -> dict:
    return {
        "island": {
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True, "plantMode": "demand"},
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "disabledFactories": ["军工厂"],
            },
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "building_ring",
    [
        # 13 座常规已解锁生产建筑（对应 23 级实机闭环）
        [
            "金属厂 1级",
            "海产厨房 4级",
            "服装作坊 3级",
            "日用品厂 3级",
            "选种厂 2级",
            "海水提取厂 3级",
            "农作物厨房 2级",
            "切鱼厂 4级",
            "家具作坊 2级",
            "材料厂 4级",
            "药品厂 1级",
            "玩具厂 1级",
            "建材厂 2级",
        ],
        # 解锁新增第 14/15 座（含饰品厂与简称 军工厂 -> 兵工厂 归一）
        [
            "金属厂 2级",
            "海产厨房 4级",
            "服装作坊 3级",
            "日用品厂 3级",
            "选种厂 2级",
            "海水提取厂 3级",
            "农作物厨房 2级",
            "切鱼厂 4级",
            "家具作坊 2级",
            "材料厂 4级",
            "药品厂 1级",
            "玩具厂 1级",
            "建材厂 2级",
            "饰品厂 1级",
            "军工厂 1级",
        ],
    ],
)
async def test_stage1_dynamic_factory_loop_closes_on_start_building_for_13_and_15_buildings(
    tmp_path: Path,
    building_ring: list[str],
) -> None:
    """阶段 1 经装备厂复位视口，完成农田收割建账、按起点建筑名动态闭合 13/15 座工厂遍历并收取成品与资源收集器。"""
    from backend.engine.assembly import build_default_fact_store
    from backend.engine.core import CycleContext, ModuleRegistry, SharedResourceLedger
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.building import IslandBuildingModule
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT, IslandFactoryModule
    from backend.engine.modules.island.farm import FACT_FARM_PLOTS, IslandFarmModule

    db, sink, account_id = _create_account_and_sink(tmp_path)
    # 预先写入 2 块已知在种玉米地块（单块产额 5 => 在田预估 10）
    await sink.upsert_farm_plots(
        account_id,
        {
            "1": {"plotIndex": 1, "crop": "玉米", "plantedAt": 1_765_598_000_000},
            "2": {"plotIndex": 2, "crop": "玉米", "plantedAt": 1_765_598_000_000},
        },
    )

    tpl_store = VisionTemplateStore()
    frames: list[tuple[str, np.ndarray]] = []
    # 1. Farm panel frame + post-harvest orthogonal transition (withdraw reuses _FARM_LAST_FRAME_KEY)
    frames.append(("farm_panel", _make_panel_frame(tpl_store, (55, 95, 65))))
    frames.append(("farm_panel_post", _make_panel_frame(tpl_store, (55, 95, 65))))
    # 2. HUD frame for basic materials fact + Factory ring frames + post-claim frame for fac_0 + closing + withdraw
    frames.append(("hud_basic", _make_clean_hud_frame(tpl_store)))
    ring_with_close = [*building_ring, building_ring[0]]
    for idx, _title in enumerate(ring_with_close):
        frames.append((f"fac_{idx}", _make_panel_frame(tpl_store, (60 + idx % 10, 70, 110))))
        if idx == 0:
            frames.append(("fac_0_claimed", _make_panel_frame(tpl_store, (60, 70, 110))))
    frames.append(("fac_wd", _make_panel_frame(tpl_store, (60, 70, 110))))
    # 3. Base HUD frames for resource collector (entry_gate + before_claim + post_claim_cleared + exit_gate)
    frames.append(("collector_hud_entry", _make_clean_hud_frame(tpl_store, with_collector_bubble=True)))
    frames.append(("collector_hud", _make_clean_hud_frame(tpl_store, with_collector_bubble=True)))
    frames.append(("collector_hud_post", _make_clean_hud_frame(tpl_store, with_collector_bubble=False)))
    frames.append(("collector_hud_exit", _make_clean_hud_frame(tpl_store, with_collector_bubble=False)))

    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=tpl_store,
        jitter_scale=0.0,
    )

    # Farm OCR（拖拽收割后成熟 2->0、空地 3->5 正交跃迁）
    bundle.ocr.register("farm_panel", "farm_header", [OcrLine("农田 空地:3 成熟:2", 0.99)])
    bundle.ocr.register("farm_panel_post", "farm_header", [OcrLine("农田 空地:5 成熟:0", 0.99)])
    bundle.ocr.register(
        "farm_panel",
        "farm_stock",
        [OcrLine("小麦: 12", 0.99), OcrLine("玉米: 4", 0.98)],
    )
    bundle.ocr.register(
        "farm_panel_post",
        "farm_stock",
        [OcrLine("小麦: 12", 0.99), OcrLine("玉米: 4", 0.98)],
    )
    bundle.ocr.register(
        "farm_panel",
        "farm_seed_stock",
        [OcrLine("小麦种子: 8", 0.99), OcrLine("玉米种子: 6", 0.98)],
    )

    # Factory OCR for each building in the ring
    for idx, title in enumerate(ring_with_close):
        fid = f"fac_{idx}"
        bundle.ocr.register(fid, "factory_title", [OcrLine(title, 0.99)])
        if idx == 0:
            # 起点 金属厂：ADR-0024 离厂单次收气泡铁律——先在 fac_0 观测库存/非空队列（粗铁 x2，剩余 15秒 >=5s 0等待判非空），
            # 切离金属厂前唯一 1 次点击可领取气泡进入 fac_0_claimed 刷出 粗铁 14/50，且绝不误判秒产
            bundle.ocr.register(fid, "factory_claimable", [OcrLine("可领取", 0.99)])
            bundle.ocr.register(
                fid,
                "factory_detail",
                [OcrLine("粗铁", 0.99), OcrLine("库存: 13/50", 0.99)],
            )
            bundle.ocr.register(fid, "factory_queue", [OcrLine("粗铁 x2", 0.98)])
            bundle.ocr.register(fid, "factory_slot1_countdown", [OcrLine("15秒", 0.99)])
            bundle.ocr.register("fac_0_claimed", "factory_title", [OcrLine(title, 0.99)])
            bundle.ocr.register("fac_0_claimed", "factory_claimable", [])
            bundle.ocr.register(
                "fac_0_claimed",
                "factory_detail",
                [OcrLine("粗铁", 0.99), OcrLine("库存: 14/50", 0.99)],
            )
            bundle.ocr.register("fac_0_claimed", "factory_queue", [OcrLine("粗铁 x2", 0.98)])
            bundle.ocr.register("fac_0_claimed", "factory_slot1_countdown", [OcrLine("15秒", 0.99)])
        elif "饰品厂" in title:
            bundle.ocr.register(
                fid,
                "factory_detail",
                [OcrLine("珍珠手环", 0.99), OcrLine("库存: 3/50", 0.99)],
            )
            bundle.ocr.register(fid, "factory_queue", [])
        elif "军工厂" in title:
            bundle.ocr.register(
                fid,
                "factory_detail",
                [OcrLine("耐火砖", 0.99), OcrLine("库存: 6/50", 0.99)],
            )
            bundle.ocr.register(fid, "factory_queue", [OcrLine("耐火砖 x1", 0.98)])
        elif "农作物厨房" in title:
            bundle.ocr.register(
                fid,
                "factory_detail",
                [OcrLine("酒精", 0.99), OcrLine("库存: 2/50", 0.99)],
            )
            bundle.ocr.register(fid, "factory_queue", [OcrLine("酒精 x3", 0.98)])
        else:
            bundle.ocr.register(
                fid,
                "factory_detail",
                [OcrLine("淡水", 0.99), OcrLine("库存: 20/50", 0.99)],
            )
            bundle.ocr.register(fid, "factory_queue", [])

    # Collector bubble OCR（点击收取后 collector_hud_post 气泡消退）
    bundle.ocr.register("collector_hud", "resource_collector_bubble", [OcrLine("可领取", 0.98)])
    bundle.ocr.register("collector_hud_post", "resource_collector_bubble", [])

    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-stage1-1",
        sink=sink,
    )
    cfg = _base_stage1_config()
    farm_mod = IslandFarmModule()
    factory_mod = IslandFactoryModule()
    bldg_mod = IslandBuildingModule()
    registry = ModuleRegistry([farm_mod, factory_mod, bldg_mod])
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger()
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
    ctx.fact_store = build_default_fact_store(
        day_key=ctx.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    await ctx.hydrate_persisted_state()
    from backend.engine.modules.island.farm import FarmHarvestTask
    from tests.helpers.autonomous_stubs import run_task_unit_direct

    await run_task_unit_direct(FarmHarvestTask(), ctx)
    await run_module_task_unit(factory_mod, "island.factory:produce", ctx)
    await run_module_task_unit(
        bldg_mod, "island.building:collector", ctx, enforce_hud_gates=True
    )

    fac_fact = ctx.fact_store.get_fact(FACT_FACTORY_SNAPSHOT)
    assert fac_fact is not None and isinstance(fac_fact.value, dict)
    visited_buildings = fac_fact.value["visited_buildings"]
    factories = fac_fact.value["factories"]
    observed_instant_items = set(fac_fact.value.get("observed_instant_items") or ())
    farm_fact = ctx.fact_store.get_fact(FACT_FARM_PLOTS)
    farm_harvest = farm_fact.value if farm_fact is not None else ctx.get_module_output("island.farm:harvest")
    collector = ctx.get_module_output("island.building:collector")

    assert any(c.label == "stage1:equip_camera_reset" for c in bundle.raw_input.clicks)
    assert len(visited_buildings) == len(building_ring)
    assert visited_buildings[0] == "金属厂"
    if len(building_ring) == 15:
        assert "饰品厂" in factories
        assert "兵工厂" in factories
        assert factories["兵工厂"].short_name == "军工厂"
        assert ledger.stock["耐火砖"] == 6
        assert ledger.in_progress["耐火砖"] == 1
        assert ledger.free_slots_by_building["兵工厂"] == 5

    # 金属厂：已点可领取、记录 Stock / InProgress / 空闲槽位；
    # 队列非空（粗铁 x2）巡检看到最后 3 秒绝不误判秒产，严禁落盘 observedInstantItems
    metal = factories["金属厂"]
    assert metal.claimed_finished is True
    assert metal.stock["粗铁"] == 14
    assert metal.in_progress["粗铁"] == 2
    assert metal.free_slots == 4
    assert "粗铁" not in observed_instant_items

    daily_ledger = db.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert "粗铁" not in daily_ledger["observedInstantItems"]

    # 农田收割 + 台账在田玉米产额（2 块 * 5 = 10）合并进 in_progress
    assert farm_harvest is not None
    assert farm_harvest.harvested_plots == 2
    assert farm_harvest.empty_plots == 3
    assert ledger.stock["小麦"] == 12
    assert ledger.stock["小麦种子"] == 8
    assert ledger.in_progress["玉米"] == 10
    assert ledger.in_progress["酒精"] == 3

    # 资源收集器已收取，且全程零付费黑名单命中
    assert collector is not None and collector.claimed is True
    assert safety.degradation.list_degraded_buildings() == ()
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage1_degrades_displaced_building_locally_and_continues_remaining_factories_and_collector(
    tmp_path: Path,
) -> None:
    """阶段 1 遇单建筑位移或标题识别失败时，仅当前 epoch 局部降级跳过并落盘脱敏截图，不中断其余工厂与资源收集器。"""
    from backend.engine.assembly import build_default_fact_store
    from backend.engine.core import CycleContext, ModuleRegistry, SharedResourceLedger
    from backend.engine.mock_engine import format_shanghai_day
    from backend.engine.modules.island.building import IslandBuildingModule
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT, IslandFactoryModule
    from backend.engine.modules.island.farm import IslandFarmModule

    db, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    snap_store = SanitizedSnapshotStore(artifacts_root=tmp_path / "snapshots")

    frames = [
        ("farm_panel", _make_panel_frame(tpl_store, (55, 95, 65))),
        ("hud_basic", _make_clean_hud_frame(tpl_store)),
        ("fac_0", _make_panel_frame(tpl_store, (60, 70, 110))),  # 金属厂
        ("fac_bad", _make_panel_frame(tpl_store, (62, 72, 112))),  # 位移/未知标题建筑
        ("fac_2", _make_panel_frame(tpl_store, (64, 74, 114))),  # 材料厂
        ("fac_close", _make_panel_frame(tpl_store, (60, 70, 110))),  # 回到金属厂闭环
        ("fac_wd", _make_panel_frame(tpl_store, (60, 70, 110))),
        ("collector_hud_entry", _make_clean_hud_frame(tpl_store, with_collector_bubble=True)),
        ("collector_hud", _make_clean_hud_frame(tpl_store, with_collector_bubble=True)),
        ("collector_hud_post", _make_clean_hud_frame(tpl_store, with_collector_bubble=False)),
        ("collector_hud_exit", _make_clean_hud_frame(tpl_store, with_collector_bubble=False)),
    ]

    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("farm_panel", "farm_header", [OcrLine("农田 空地:1 成熟:0", 0.99)])
    bundle.ocr.register("fac_0", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register("fac_0", "factory_detail", [OcrLine("粗铁", 0.99), OcrLine("库存: 10/50", 0.99)])
    # fac_bad 无法识别合法常驻生产建筑标题
    bundle.ocr.register("fac_bad", "factory_title", [OcrLine("??未知弹窗??", 0.40)])
    bundle.ocr.register("fac_2", "factory_title", [OcrLine("材料厂 4级", 0.99)])
    bundle.ocr.register("fac_2", "factory_detail", [OcrLine("布匹", 0.99), OcrLine("库存: 18/50", 0.99)])
    bundle.ocr.register("fac_close", "factory_title", [OcrLine("金属厂 1级", 0.99)])
    bundle.ocr.register("collector_hud", "resource_collector_bubble", [OcrLine("可领取", 0.99)])
    bundle.ocr.register("collector_hud_post", "resource_collector_bubble", [])

    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch="ep-stage1-degrade",
        sink=sink,
        snapshot_store=snap_store,
    )
    cfg = _base_stage1_config()
    farm_mod = IslandFarmModule()
    factory_mod = IslandFactoryModule()
    bldg_mod = IslandBuildingModule()
    registry = ModuleRegistry([farm_mod, factory_mod, bldg_mod])
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger()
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
    ctx.fact_store = build_default_fact_store(
        day_key=ctx.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    await ctx.hydrate_persisted_state()
    from backend.engine.modules.island.farm import FarmHarvestTask
    from tests.helpers.autonomous_stubs import run_task_unit_direct

    await run_task_unit_direct(FarmHarvestTask(), ctx)
    await run_module_task_unit(factory_mod, "island.factory:produce", ctx)
    await run_module_task_unit(
        bldg_mod, "island.building:collector", ctx, enforce_hud_gates=True
    )

    fac_fact = ctx.fact_store.get_fact(FACT_FACTORY_SNAPSHOT)
    assert fac_fact is not None and isinstance(fac_fact.value, dict)
    factories = fac_fact.value["factories"]
    collector = ctx.get_module_output("island.building:collector")

    assert "金属厂" in factories
    assert "材料厂" in factories
    assert ledger.stock["布匹"] == 18
    assert len(safety.degradation.list_degraded_buildings()) == 0
    assert safety.run_status != "error"
    assert safety.degradation.build_module_alert("工厂") is None
    assert collector is not None and collector.claimed is True
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
