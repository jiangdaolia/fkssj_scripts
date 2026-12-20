"""公共接缝测试（Ticket #36 Slice 3）：阶段 2 动态 demandPriority 履约、跨优先级库存预留、零点击中心核匹配与三层防误触。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    FactScope,
    FactStore,
    ModuleRegistry,
    SharedResourceLedger,
    TaskPipelineExecutor,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import IslandFarmModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.pipeline_types import (
    CollectorSnapshot,
    FarmHarvestSnapshot,
    Stage1Result,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.trade_port_fixtures import make_trade_port_frame as _make_trade_port_frame_tpl
from backend.vision.testing import build_offline_platform_ports


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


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


def _paint_green_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    # HSV 亮绿 (H=60, S=220, V=220) -> BGR 约 (30, 220, 30)
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _paint_red_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    # HSV 鲜红 (H=0, S=220, V=220) -> BGR (30, 30, 220)
    frame[y1:y2, x1:x2] = (30, 30, 220)


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: dict[int, list[str]],
    with_shortage_modal: bool = False,
) -> np.ndarray:
    """合成贸易港口 3 泊位帧：berth_crates[1..3] 为长度 4 的 ['loaded'|'ready'|'shortage'] 列表。"""
    return _make_trade_port_frame_tpl(
        store,
        berth_crates=berth_crates,
        with_shortage_modal=with_shortage_modal,
    )


def _make_trade_crate_card_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    return frame


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_alliance_cities_frame(
    store: VisionTemplateStore, *, has_recommended_city: bool
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (55, 60, 75), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    if has_recommended_city:
        # 首行第 1 张卡片左缘亮绿 👍 徽标 [83, 600]
        _paint_green_rect(frame, 63, 580, 103, 620)
    return frame


def _make_guild_recruit_frame(
    store: VisionTemplateStore,
    slots: list[tuple[str, bool]],  # [(item_name, is_red_shortage), ...] len=3
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (58, 52, 68), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    slot_xs = (256, 447, 634)
    for idx, (item_name, is_red) in enumerate(slots):
        sx = slot_xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1020), panel="guild")
        if is_red:
            _paint_red_rect(frame, sx - 50, 1085, sx - 10, 1120)
    # 推荐功勋 +25% 绿胶囊
    _paint_green_rect(frame, 380, 1290, 540, 1325)
    return frame


def _make_resident_panel_frame(
    store: VisionTemplateStore,
    items: list[tuple[str, bool]],  # [(item_name, is_red_shortage), ...] len 1..3
    *,
    green_submit_btn: bool = True,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 72), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    xs_by_count = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_by_count[len(items)]
    for idx, (item_name, is_red) in enumerate(items):
        sx = xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1320), panel="resident")
        if is_red:
            _paint_red_rect(frame, sx - 50, 1388, sx - 10, 1418)
    if green_submit_btn:
        # 底部亮绿 满足TA 按钮 [342..542, 1515..1600]
        _paint_green_rect(frame, 355, 1525, 535, 1595)
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage2.db")
    acc = store.create_account(
        nickname="阶段2测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s2",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


def _make_stage1_ledger(
    stock: dict[str, int],
    in_progress: dict[str, int] | None = None,
) -> Stage1Result:
    return Stage1Result(
        camera_reset=True,
        farm=FarmHarvestSnapshot(enabled=True),
        factories={},
        visited_buildings=("金属厂",),
        loop_closed=True,
        degraded_buildings=(),
        collector=CollectorSnapshot(attempted=True, claimed=False),
        stock=dict(stock),
        in_progress=dict(in_progress or {}),
        free_slots_by_building={"金属厂": 6},
    )


def _full_stage2_config(
    demand_priority: list[str],
    *,
    cargo_daily_limit: int = 0,
    guild_daily_limit: int = 0,
    guild_shortage_mode: str = "produce",
    resident_blocked: list[str] | None = None,
    resident_skip_crops: bool = False,
    resident_skip_metal: bool = False,
    resident_stock_threshold: int = 0,
) -> dict:
    return {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": cargo_daily_limit,
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": demand_priority,
            },
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": "demand",
                "seedFactory": True,
                "demandPriority": demand_priority,
            },
            "resident": {
                "enabled": True,
                "dailyCap": 40,
                "stockThreshold": resident_stock_threshold,
                "skipCropOrders": resident_skip_crops,
                "skipMetalOrders": resident_skip_metal,
                "skipProductionRequiredOrders": False,
                "blockedMaterials": resident_blocked or [],
            },
            "museum": {"enabled": True},  # unimplemented，测试必须零幽灵预留
        },
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": guild_daily_limit,
            "orderShortage": guild_shortage_mode,
        },
    }


async def _run_modular_stage2(
    *,
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    cfg: dict,
    stage1: Stage1Result,
) -> CycleContext:
    registry = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
        ]
    )
    projection = project_scheduling_config(cfg, module_registry=registry)
    from backend.engine.core.demand_table import ModuleDemandTable

    demand_table = ModuleDemandTable(
        registry=registry,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
    )
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
        demand_table=demand_table,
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
        demand_table=demand_table,
    )
    ctx.ledger = ledger
    fact_store = FactStore.with_builtin_providers(
        day_key=ctx.day_key,
        epoch=safety.epoch,
        clock_fn=bundle.clock.now_ms,
    )
    fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": dict(stage1.stock)},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    ctx.fact_store = fact_store
    await ctx.hydrate_persisted_state()
    ledger.set_inventory_snapshot(
        stock=stage1.stock,
        in_progress=stage1.in_progress,
        free_slots_by_building=stage1.free_slots_by_building,
    )
    ledger.mark_fresh()
    ledger.recompute()

    executor = TaskPipelineExecutor()
    # 按有效需求优先级顺序通过六阶段强制门禁执行器运行已启用的消费任务（贸易经 PanelBatchSession 合并进港 -> 联盟 -> 居民）
    for src in projection.factory.active_demand_priority:
        if src == "trade":
            cargo_mod = registry.get("island.cargo")
            assert cargo_mod is not None
            cargo_units = cargo_mod.task_units()
            await executor.run_task_unit(
                cargo_units[0],
                ctx,
                allow_panel_batch=True,
                peer_units=cargo_units[1:],
                module_card=cargo_mod.descriptor.target_card,
            )
            ctx.executed_modules.append("island.cargo")
        elif src == "guild":
            guild_mod = registry.get("guild.order")
            assert guild_mod is not None
            rep = await executor.run_task_unit(
                guild_mod.task_units()[0],
                ctx,
                module_card=guild_mod.descriptor.target_card,
            )
            if rep.stage_timings and rep.stage_timings[0].status == "skipped":
                from backend.engine.pipeline_types import GuildFulfillmentResult

                gr = projection.guild_recruitment
                ctx.set_module_output(
                    "guild.order",
                    GuildFulfillmentResult(
                        enabled=True,
                        skipped_reason="guild_daily_limit_reached",
                        orders_completed_today=int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0),
                        effective_daily_limit=gr.effective_daily_limit,
                    ),
                )
            ctx.executed_modules.append("guild.order")
        elif src == "resident":
            res_mod = registry.get("island.resident")
            assert res_mod is not None
            await executor.run_task_unit(
                res_mod.task_units()[0],
                ctx,
                module_card=res_mod.descriptor.target_card,
            )
            ctx.executed_modules.append("island.resident")
    ledger.recompute()
    return ctx


@pytest.mark.asyncio
async def test_stage2_trade_guild_resident_priority_reserves_stock_and_zero_item_icon_clicks(
    tmp_path: Path,
) -> None:
    """trade > guild > resident：少缺箱泊位优先装货，高优未完结严锁库存预留，低优居民绝不侵占预留库存，且居民/募兵零点击需求图标。"""

    db, sink, account_id = _create_account_and_sink(tmp_path)
    override_items = tmp_path / "vision_overrides" / "items"
    override_items.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202699)
    kaoyu_img = rng.integers(30, 235, size=(64, 64, 3), dtype=np.uint8)
    cv2.circle(kaoyu_img, (24, 24), 10, (250, 240, 40), -1)
    ok_enc, buf_enc = cv2.imencode(".png", kaoyu_img)
    assert ok_enc
    (override_items / "烤鱼.png").write_bytes(buf_enc.tobytes())
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "vision_overrides")

    # 1. Trade frames:
    #    Berth 1 缺 2 箱 (衣服 ready, 酒精 shortage)；Berth 2 缺 1 箱 (海藻酒 ready -> 优先装船!)；Berth 3 returning
    f_trade_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    f_after_load_b2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_after_load_b1 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_b1_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
        with_shortage_modal=True,
    )

    # 2. Guild frames: recommended city -> 3 slots (海藻酒 3, 衣服 2, 酒精 1)
    #    注意 酒精 物理库存=1 但已被更高优 Trade 预留，因此募兵自由库存不足不得提交，但应为 海藻酒/衣服 建预留！
    f_alliance_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_panel = _make_guild_recruit_frame(
        tpl_store,
        [("海藻酒", False), ("衣服", False), ("酒精", False)],
    )

    # 3. Resident frames:
    #    槽位 0 要 海藻酒 x2（虽物理库存=3、游戏亮绿 满足TA，但已被 Guild 全部预留 -> 必须拒交！）
    #    槽位 1 要 小麦种子 x2（自由库存=10，无预留 -> 允许提交！）
    #    提交后重扫：槽位 1 刷新为 酒精 x2（缺货红字 -> 不交）
    #    槽位 2, 3 空/无单
    f_res_slot0 = _make_resident_panel_frame(tpl_store, [("海藻酒", False)], green_submit_btn=True)
    f_res_slot1_ready = _make_resident_panel_frame(
        tpl_store, [("烤鱼", False)], green_submit_btn=True
    )
    f_res_slot1_after = _make_resident_panel_frame(
        tpl_store, [("酒精", True)], green_submit_btn=False
    )
    f_res_empty = _make_resident_panel_frame(tpl_store, [("酒精", True)], green_submit_btn=False)

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            # Trade: entry_gate -> enter -> b2 load_all(depart) -> b1 load_all(1 crate) -> b1 probe_shortage -> close -> withdraw -> exit_gate
            ("hud_t_in", f_hud),
            ("trade_port", f_trade_port),
            ("after_load_b2", f_after_load_b2),
            ("after_depart_b2", f_after_load_b2),
            ("after_load_b1", f_after_load_b1),
            ("b1_shortage_modal", f_b1_shortage_modal),
            ("after_close_shortage_b1", f_after_load_b1),
            ("after_load_b1_wd0", f_after_load_b1),
            ("hud_t_wd_done", f_hud),
            ("hud_t_exit", f_hud),
            # Guild: entry_gate -> enter(cities + recruit) -> withdraw -> exit_gate
            ("hud_g_in", f_hud),
            ("alliance_cities", f_alliance_cities),
            ("guild_panel", f_guild_panel),
            ("guild_panel_wd0", f_guild_panel),
            ("guild_panel_wd1", f_guild_panel),
            ("hud_g_wd_done", f_hud),
            ("hud_g_exit", f_hud),
            # Resident: entry_gate -> enter(s0) -> s1_ready -> s1_after -> s2 -> s3 -> withdraw -> exit_gate
            ("hud_r_in", f_hud),
            ("res_s0", f_res_slot0),
            ("res_s1_ready", f_res_slot1_ready),
            ("res_s1_after", f_res_slot1_after),
            ("res_s2", f_res_empty),
            ("res_s3", f_res_empty),
            ("res_wd0", f_res_empty),
            ("res_wd1", f_res_empty),
            ("hud_r_wd_done", f_hud),
            ("hud_r_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )

    # Trade OCR
    bundle.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_2_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_3_band", [OcrLine("返回时间: 01:20:00", 0.99)])
    bundle.ocr.register("after_load_b2", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("after_depart_b2", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("after_load_b1", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("b1_shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "b1_shortage_modal", "trade_shortage_list_b1_p2", [OcrLine("酒精还需: 2", 0.99)]
    )

    # Guild OCR
    bundle.ocr.register("guild_panel", "guild_slot_0", [OcrLine("3/3", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_2", [OcrLine("1/1", 0.99)])

    # Resident OCR (1-slot orders -> slot_0 at x=431)
    bundle.ocr.register("res_s0", "resident_slot_count", [OcrLine("1", 0.99)])
    bundle.ocr.register("res_s0", "resident_slot_0", [OcrLine("3/2", 0.99)])
    bundle.ocr.register("res_s1_ready", "resident_slot_count", [OcrLine("1", 0.99)])
    bundle.ocr.register("res_s1_ready", "resident_slot_0", [OcrLine("10/2", 0.99)])
    bundle.ocr.register("res_s1_after", "resident_slot_count", [OcrLine("1", 0.99)])
    bundle.ocr.register("res_s1_after", "resident_slot_0", [OcrLine("1/2", 0.99)])
    bundle.ocr.register("res_s2", "resident_slot_count", [OcrLine("1", 0.99)])
    bundle.ocr.register("res_s2", "resident_slot_0", [OcrLine("1/2", 0.99)])
    bundle.ocr.register("res_s3", "resident_slot_count", [OcrLine("1", 0.99)])
    bundle.ocr.register("res_s3", "resident_slot_0", [OcrLine("1/2", 0.99)])

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s2-1", sink=sink)
    cfg = _full_stage2_config(["museum", "trade", "guild", "resident"])
    stage1 = _make_stage1_ledger({"海藻酒": 3, "衣服": 2, "酒精": 1, "小麦种子": 10})

    ctx = await _run_modular_stage2(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        stage1=stage1,
    )
    trade_res = ctx.get_module_output("island.cargo")
    guild_res = ctx.get_module_output("guild.order")
    resident_res = ctx.get_module_output("island.resident")

    # 1. 严格遵循裁剪后的 demandPriority（unimplemented museum 零幽灵需求行）
    assert tuple(ctx.executed_modules) == ("island.cargo", "guild.order", "island.resident")
    assert ctx.demand_table is not None
    assert not ctx.demand_table.has_source("museum")

    # 2. Trade: Berth 2（缺 1 箱）先装海藻酒(2)并起航，Berth 1 装衣服(4)，酒精(现 1 + 缺 2 = 总需 3) 写入模块需求表
    assert trade_res.crates_loaded_now == 2
    assert trade_res.reserved_inventory == {}
    assert ctx.demand_table.get_demands("island.cargo:berth_1") == {"酒精": 3}

    # 3. Guild: 因酒精命中高优 Trade 按表禁耗品，礼让不提交，并将自身完整总需量写入模块需求表
    assert guild_res.has_recommended_city is True
    assert guild_res.submitted_now is False
    assert guild_res.reserved_inventory == {}
    assert ctx.demand_table.get_demands("guild.order:recruit") == {
        "海藻酒": 3,
        "衣服": 2,
        "酒精": 1,
    }

    # 4. Resident: 槽位 0（海藻酒 2）因命中高优 Guild 按表礼让不提交；槽位 1（烤鱼 2，与高优配方树无关）顺利交付
    assert resident_res.submitted_count == 1
    assert resident_res.consumed_inventory == {"烤鱼": 2}
    assert "海藻酒" not in resident_res.consumed_inventory
    assert any(r.skipped_reason == "priority_yield" for r in resident_res.records)
    assert ctx.demand_table.get_demands("island.resident:deliver") == {"海藻酒": 2, "酒精": 6}

    # 5. 严格零点击居民与募兵需求物品图标 + 100% 零命中 9 类付费硬黑名单
    for act in bundle.raw_input.clicks:
        assert act.x is not None and act.y is not None
        # 居民订单物品图标区 (y ∈ [1250..1390]) 与募兵物品图标区 (y ∈ [960..1080])
        if "resident" in act.label:
            assert not (1250 <= act.y <= 1390), f"Clicked resident item icon: {act}"
        if "guild" in act.label:
            assert not (960 <= act.y <= 1080), f"Clicked guild item icon: {act}"
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage2_reordered_guild_before_trade_submits_guild_first_and_persists_ledger(
    tmp_path: Path,
) -> None:
    """动态调整 demandPriority 为 guild > trade > resident 时，联盟募兵抢先使用库存整单提交并更新 SQLite 每日计数。"""

    db, sink, account_id = _create_account_and_sink(tmp_path)
    override_items = tmp_path / "vision_overrides" / "items"
    override_items.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202699)
    kaoyu_img = rng.integers(30, 235, size=(64, 64, 3), dtype=np.uint8)
    cv2.circle(kaoyu_img, (24, 24), 10, (250, 240, 40), -1)
    ok_enc, buf_enc = cv2.imencode(".png", kaoyu_img)
    assert ok_enc
    (override_items / "烤鱼.png").write_bytes(buf_enc.tobytes())
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "vision_overrides")

    f_alliance_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_panel = _make_guild_recruit_frame(
        tpl_store,
        [("海藻酒", False), ("衣服", False), ("酒精", False)],
    )
    f_after_guild = _make_guild_recruit_frame(
        tpl_store,
        [("海藻酒", True), ("衣服", True), ("酒精", True)],
    )
    # Trade Berth 1 需要 衣服 x3，但 Guild 已消耗衣服 2，仅余自由库存 2 -> 点全部交货弹所需产品不足(还需 1)，自动预留 2
    f_trade_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_trade_shortage = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )
    f_res_short = _make_resident_panel_frame(tpl_store, [("衣服", False)], green_submit_btn=True)

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            # Guild: entry_gate -> cities -> guild_panel -> after_guild -> withdraw -> exit_gate
            ("hud_g_in", f_hud),
            ("alliance_cities", f_alliance_cities),
            ("guild_panel", f_guild_panel),
            ("after_guild", f_after_guild),
            ("after_guild_wd0", f_after_guild),
            ("after_guild_wd1", f_after_guild),
            ("hud_g_wd_done", f_hud),
            ("hud_g_exit", f_hud),
            # Trade: entry_gate -> trade_port -> shortage_modal -> after_close -> withdraw -> exit_gate
            ("hud_t_in", f_hud),
            ("trade_port", f_trade_port),
            ("trade_shortage", f_trade_shortage),
            ("trade_after_close", f_trade_port),
            ("trade_port_wd0", f_trade_port),
            ("hud_t_wd_done", f_hud),
            ("hud_t_exit", f_hud),
            # Resident: entry_gate -> s0..s3 -> withdraw -> exit_gate
            ("hud_r_in", f_hud),
            ("res_s0", f_res_short),
            ("res_s1", f_res_short),
            ("res_s2", f_res_short),
            ("res_s3", f_res_short),
            ("res_wd0", f_res_short),
            ("res_wd1", f_res_short),
            ("hud_r_wd_done", f_hud),
            ("hud_r_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("guild_panel", "guild_slot_0", [OcrLine("3/3", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_1", [OcrLine("4/2", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_2", [OcrLine("2/1", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("trade_shortage", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register("trade_shortage", "trade_shortage_list_b1_p1", [OcrLine("衣服还需: 1", 0.99)])
    for rid in ("res_s0", "res_s1", "res_s2", "res_s3"):
        bundle.ocr.register(rid, "resident_slot_count", [OcrLine("1", 0.99)])
        bundle.ocr.register(rid, "resident_slot_0", [OcrLine("2/2", 0.99)])

    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s2-2", sink=sink)
    cfg = _full_stage2_config(["guild", "trade", "resident"])
    stage1 = _make_stage1_ledger({"海藻酒": 3, "衣服": 4, "酒精": 2})

    ctx = await _run_modular_stage2(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        stage1=stage1,
    )
    trade_res = ctx.get_module_output("island.cargo")
    guild_res = ctx.get_module_output("guild.order")
    resident_res = ctx.get_module_output("island.resident")

    assert tuple(ctx.executed_modules) == ("guild.order", "island.cargo", "island.resident")
    assert guild_res.submitted_now is True
    assert guild_res.orders_completed_today == 1
    assert trade_res.crates_loaded_now == 0
    assert trade_res.reserved_inventory == {}
    assert ctx.demand_table is not None
    # Guild 提交后清空自身行；Trade 缺衣服 1（剩余物理库存 2 -> 折算总需 3）写表
    assert not ctx.demand_table.has_source("guild.order:recruit")
    assert ctx.demand_table.get_demands("island.cargo:berth_1") == {"衣服": 3}
    # 居民要衣服 2，因命中高优 Trade 按表礼让必须拒交
    assert resident_res.submitted_count == 0
    assert any(r.skipped_reason == "priority_yield" for r in resident_res.records)

    ledger = db.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert ledger["guildOrdersCompleted"] == 1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage2_guild_guards_no_recommended_city_daily_cap_slot_gt_10_and_aid_no_decompose(
    tmp_path: Path,
) -> None:
    """联盟募兵四大护栏：无推荐城跳过、达每日 5 次熔断、单槽 > 10 熔断、aid 缺货不向下拆解排产。"""

    db, sink, account_id = _create_account_and_sink(tmp_path)
    override_items = tmp_path / "vision_overrides" / "items"
    override_items.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202699)
    kaoyu_img = rng.integers(30, 235, size=(64, 64, 3), dtype=np.uint8)
    cv2.circle(kaoyu_img, (24, 24), 10, (250, 240, 40), -1)
    ok_enc, buf_enc = cv2.imencode(".png", kaoyu_img)
    assert ok_enc
    (override_items / "烤鱼.png").write_bytes(buf_enc.tobytes())
    tpl_store = VisionTemplateStore(override_dir=tmp_path / "vision_overrides")
    stage1 = _make_stage1_ledger({"海藻酒": 0, "衣服": 5, "酒精": 5})

    f_hud = _make_clean_hud_frame(tpl_store)
    f_cities_no_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=False)
    f_cities_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)

    # A. 无推荐城自动跳过
    bundle_a = build_offline_platform_ports(
        frames=[
            ("hud_in", f_hud),
            ("cities_no_rec", f_cities_no_rec),
            ("cities_wd0", f_cities_no_rec),
            ("cities_wd1", f_cities_no_rec),
            ("hud_wd_done", f_hud),
            ("hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    cfg_a = _full_stage2_config(["guild"])
    cfg_a["island"]["cargo"] = False
    cfg_a["island"]["resident"]["enabled"] = False
    ctx_a = await _run_modular_stage2(
        bundle=bundle_a,
        safety=SafetyRuntime(ports=bundle_a.ports, account_id=account_id, epoch="ep-a", sink=sink),
        sink=sink,
        account_id=account_id,
        cfg=cfg_a,
        stage1=stage1,
    )
    guild_a = ctx_a.get_module_output("guild.order")
    assert guild_a.has_recommended_city is False
    assert guild_a.skipped_reason == "guild_no_recommended_city"
    assert guild_a.submitted_now is False
    assert ctx_a.ledger is not None and ctx_a.ledger.gap_plan is not None and ctx_a.ledger.gap_plan.factory_net_gaps == {}
    bundle_a.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # B. 单槽需求 > 10（12 > 10）自动熔断停手且不拆解
    f_gt10 = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", True), ("衣服", False), ("酒精", False)]
    )
    bundle_b = build_offline_platform_ports(
        frames=[
            ("hud_in", f_hud),
            ("cities_rec", f_cities_rec),
            ("guild_gt10", f_gt10),
            ("guild_wd0", f_gt10),
            ("guild_wd1", f_gt10),
            ("hud_wd_done", f_hud),
            ("hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle_b.ocr.register("guild_gt10", "guild_slot_0", [OcrLine("0/12", 0.99)])
    bundle_b.ocr.register("guild_gt10", "guild_slot_1", [OcrLine("5/2", 0.99)])
    bundle_b.ocr.register("guild_gt10", "guild_slot_2", [OcrLine("5/2", 0.99)])
    ctx_b = await _run_modular_stage2(
        bundle=bundle_b,
        safety=SafetyRuntime(ports=bundle_b.ports, account_id=account_id, epoch="ep-b", sink=sink),
        sink=sink,
        account_id=account_id,
        cfg=cfg_a,
        stage1=stage1,
    )
    guild_b = ctx_b.get_module_output("guild.order")
    assert guild_b.skipped_reason == "guild_slot_quantity_circuit_breaker"
    assert guild_b.submitted_now is False
    assert ctx_b.ledger is not None and ctx_b.ledger.gap_plan is not None and ctx_b.ledger.gap_plan.factory_net_gaps == {}
    bundle_b.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # C. guild.orderShortage == "aid" 缺货不向下拆解排产
    cfg_aid = _full_stage2_config(["guild"], guild_shortage_mode="aid")
    cfg_aid["island"]["cargo"] = False
    cfg_aid["island"]["resident"]["enabled"] = False
    f_aid = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", True), ("衣服", False), ("酒精", False)]
    )
    bundle_c = build_offline_platform_ports(
        frames=[
            ("hud_in", f_hud),
            ("cities_rec", f_cities_rec),
            ("guild_aid", f_aid),
            ("guild_wd0", f_aid),
            ("guild_wd1", f_aid),
            ("hud_wd_done", f_hud),
            ("hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle_c.ocr.register("guild_aid", "guild_slot_0", [OcrLine("0/3", 0.99)])
    bundle_c.ocr.register("guild_aid", "guild_slot_1", [OcrLine("5/2", 0.99)])
    bundle_c.ocr.register("guild_aid", "guild_slot_2", [OcrLine("5/2", 0.99)])
    ctx_c = await _run_modular_stage2(
        bundle=bundle_c,
        safety=SafetyRuntime(ports=bundle_c.ports, account_id=account_id, epoch="ep-c", sink=sink),
        sink=sink,
        account_id=account_id,
        cfg=cfg_aid,
        stage1=stage1,
    )
    guild_c = ctx_c.get_module_output("guild.order")
    assert guild_c.shortage_blocked_by_aid is True
    assert ctx_c.ledger is not None and ctx_c.ledger.gap_plan is not None and ctx_c.ledger.gap_plan.factory_net_gaps == {}
    bundle_c.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # D. 达到默认每日 5 次上限自动熔断，连联盟面板都零点击
    await sink.update_daily_ledger(
        account_id,
        guild_orders_completed=5,
        now_ms=bundle_c.clock.now_ms(),
    )
    bundle_d = build_offline_platform_ports(
        frames=[],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=bundle_c.clock.now_ms(),
    )
    ctx_d = await _run_modular_stage2(
        bundle=bundle_d,
        safety=SafetyRuntime(ports=bundle_d.ports, account_id=account_id, epoch="ep-d", sink=sink),
        sink=sink,
        account_id=account_id,
        cfg=cfg_a,
        stage1=stage1,
    )
    guild_d = ctx_d.get_module_output("guild.order")
    assert guild_d.skipped_reason == "guild_daily_limit_reached"
    assert bundle_d.raw_input.clicks == ()


@pytest.mark.asyncio
async def test_stage2_unexpected_shortage_modal_dismisses_immediately_with_zero_diamond_clicks(
    tmp_path: Path,
) -> None:
    """第三层防误触：若装货后意外弹出 所需产品不足 弹窗，必须立即点右上角安全 ✕ 关闭，绝不触碰底部购买钻石按钮。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    f_trade_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_in", f_hud),
            ("trade_port", f_trade_port),
            ("shortage_modal", f_shortage_modal),
            ("after_close_shortage", f_trade_port),
            ("trade_port_wd0", f_trade_port),
            ("hud_wd_done", f_hud),
            ("hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register(
        "shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)]
    )
    bundle.ocr.register(
        "shortage_modal", "trade_shortage_list_b1_p1", [OcrLine("衣服还需: 2", 0.99)]
    )

    cfg = _full_stage2_config(["trade"])
    cfg["guild"]["enabled"] = False
    cfg["island"]["resident"]["enabled"] = False
    ctx = await _run_modular_stage2(
        bundle=bundle,
        safety=SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-short", sink=sink),
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        stage1=_make_stage1_ledger({"衣服": 5}),
    )
    trade_res = ctx.get_module_output("island.cargo")

    assert trade_res.shortage_modal_dismissed == 1
    assert trade_res.crates_loaded_now == 0
    # 确认没有点击购买钻石区域且通过全部 9 类硬黑名单审计
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
