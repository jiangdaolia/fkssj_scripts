"""公共接缝测试（扁平调度整船/整单二次唤醒）：秒产凑齐整船或整单募兵唤醒交单，未凑齐零点击跳过。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    FactScope,
    ModuleRegistry,
    SharedResourceLedger,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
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
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _paint_red_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 30, 220)


def _make_trade_port_frame(
    store: VisionTemplateStore,
    berth_crates: dict[int, list[str]],
    *,
    with_shortage_modal: bool = False,
) -> np.ndarray:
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
        _paint_green_rect(frame, 63, 580, 103, 620)
    return frame


def _make_guild_recruit_frame(
    store: VisionTemplateStore,
    slots: list[tuple[str, bool]],
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (58, 52, 68), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    slot_xs = (256, 447, 634)
    for idx, (item_name, is_red) in enumerate(slots):
        sx = slot_xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1020), panel="guild")
        if is_red:
            _paint_red_rect(frame, sx - 50, 1085, sx - 10, 1120)
    _paint_green_rect(frame, 380, 1290, 540, 1325)
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage5_wakeup.db")
    acc = store.create_account(
        nickname="二次唤醒测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s5",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


@pytest.mark.asyncio
async def test_instant_craft_completion_wakes_whole_trade_ship_and_guild_order_once(
    tmp_path: Path,
) -> None:
    """首波缺料阻塞于 waiting_resource，秒产补齐贸易整船与联盟整单后，共享账本二次唤醒两任务交单并更新台账。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    f_port_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_port_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )
    f_port_ready = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "ready"]},
    )
    f_port_loaded = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "loaded"]},
    )
    f_alliance_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_panel = _make_guild_recruit_frame(
        tpl_store, [("衣服", False), ("酒精", False), ("海藻酒", False)]
    )

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            # Wave 1: 贸易进港点全部交货 -> 弹所需产品不足读缺口并关窗 -> 退回 HUD -> 联盟扫描缺料
            ("w1_trade_hud_in", f_hud),
            ("w1_port", f_port_short),
            ("w1_shortage", f_port_shortage_modal),
            ("w1_port_after_close", f_port_short),
            ("w1_port_wd0", f_port_short),
            ("w1_trade_hud_wd", f_hud),
            ("w1_trade_hud_exit", f_hud),
            ("w1_guild_hud_in", f_hud),
            ("w1_cities", f_alliance_cities),
            ("w1_guild", f_guild_panel),
            ("w1_guild_wd0", f_guild_panel),
            ("w1_guild_hud_wd", f_hud),
            ("w1_guild_hud_exit", f_hud),
            # Wave 2 (秒产补齐后二次唤醒): 贸易 1 键全部交货发船 -> 退回 HUD -> 联盟提交 1 单后刷新为缺货
            ("w2_trade_hud_in", f_hud),
            ("w2_port", f_port_ready),
            ("w2_port_after", f_port_loaded),
            ("w2_port_departed", f_port_loaded),
            ("w2_port_wd0", f_port_loaded),
            ("w2_trade_hud_wd", f_hud),
            ("w2_trade_hud_exit", f_hud),
            ("w2_guild_hud_in", f_hud),
            ("w2_cities", f_alliance_cities),
            ("w2_guild", f_guild_panel),
            ("w2_guild_after", f_guild_panel),
            ("w2_guild_wd0", f_guild_panel),
            ("w2_guild_hud_wd", f_hud),
            ("w2_guild_hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    for pid in ("w1_port", "w2_port"):
        bundle.ocr.register(pid, "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
        bundle.ocr.register(pid, "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
        bundle.ocr.register(pid, "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("w1_shortage", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register("w1_shortage", "trade_shortage_list_b1_p1", [OcrLine("衣服还需: 2", 0.99)])
    bundle.ocr.register("w2_port_after", "trade_berth_1_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("w2_port_departed", "trade_berth_1_band", [OcrLine("返回中", 0.99)])

    bundle.ocr.register("w1_guild", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("w1_guild", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("w1_guild", "guild_slot_2", [OcrLine("3/2", 0.99)])
    bundle.ocr.register("w2_guild", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("w2_guild", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("w2_guild", "guild_slot_2", [OcrLine("3/2", 0.99)])
    bundle.ocr.register("w2_guild_after", "guild_slot_0", [OcrLine("0/1", 0.99)])
    bundle.ocr.register("w2_guild_after", "guild_slot_1", [OcrLine("0/2", 0.99)])
    bundle.ocr.register("w2_guild_after", "guild_slot_2", [OcrLine("0/2", 0.99)])

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["trade", "guild"]},
        },
        "guild": {"enabled": True, "order": True, "orderDailyLimit": 5},
    }
    registry = ModuleRegistry([IslandCargoModule(), GuildOrderModule()])
    projection = project_scheduling_config(cfg, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s5-ok", sink=sink)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
    )
    scheduler = TaskScheduler(registry=registry, ledger=ledger, clock_fn=bundle.ports.clock.now_ms)

    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        ship_depart_settle_s=0.0,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    await ctx.hydrate_persisted_state()

    # Wave 1：库存衣服=1 -> 贸易泊位 1 与联盟募兵写模块需求表并双双挂入非持久化 waiting_schedule（复用 basic.reconnectInterval）
    ledger.set_inventory_snapshot(stock={"衣服": 1, "酒精": 2, "海藻酒": 3})
    ledger.mark_fresh()
    ledger.recompute()
    await scheduler.hydrate(ctx)
    scheduler.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"衣服": 1, "酒精": 2, "海藻酒": 3}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle.clock.now_ms(),
    )
    await scheduler.drain_until_quiescent(ctx)

    v_b1 = scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms())
    v_guild = scheduler.get_task_view("guild.order:recruit", now_ms=bundle.clock.now_ms())
    assert v_b1.state is TaskState.WAITING
    assert v_b1.reason == WaitingReason.WAITING_SCHEDULE.value
    assert v_guild.state is TaskState.WAITING
    assert v_guild.reason == WaitingReason.WAITING_SCHEDULE.value
    assert ctx.demand_table is not None
    assert ctx.demand_table.get_demands("island.cargo:berth_1") == {"衣服": 3}
    assert ctx.demand_table.get_demands("guild.order:recruit") == {
        "衣服": 1,
        "酒精": 2,
        "海藻酒": 2,
    }

    # Wave 2：模拟工厂秒产补齐衣服 +3 -> 总库存衣服=4，且独立冷却 5 分钟到期后唤醒交货并清空表行
    ledger.observe_live_stock("衣服", 4)
    bundle.clock.advance(300.0)
    scheduler.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=False, ctx=ctx)
    await scheduler.drain_until_quiescent(ctx)

    trade_out = ctx.get_module_output("island.cargo")
    guild_out = ctx.get_module_output("guild.order")
    assert trade_out is not None and trade_out.crates_loaded_now == 1
    assert guild_out is not None and guild_out.submitted_now is True
    assert not ctx.demand_table.has_source("island.cargo:berth_1")
    # 联盟募兵交完第 1 单后原地刷出第 2 单缺货，覆写新单总需量到模块需求表
    assert ctx.demand_table.get_demands("guild.order:recruit") == {
        "衣服": 1,
        "酒精": 2,
        "海藻酒": 2,
    }

    daily = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert daily["cargoLoadsCompleted"] == 1
    assert daily["guildOrdersCompleted"] == 1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_partial_instant_craft_never_wakes_incomplete_trade_ship_or_guild_order(
    tmp_path: Path,
) -> None:
    """秒产仅凑齐部分箱（贸易船仍缺长耗时海藻酒、募兵仍缺海藻酒）时，严禁唤醒交单，零二次点击。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()

    f_port_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
    )
    f_port_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
        with_shortage_modal=True,
    )
    f_alliance_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_panel = _make_guild_recruit_frame(
        tpl_store, [("衣服", True), ("海藻酒", True), ("酒精", False)]
    )

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            ("w1_trade_hud_in", f_hud),
            ("w1_port", f_port_short),
            ("w1_shortage", f_port_shortage_modal),
            ("w1_port_after_close", f_port_short),
            ("w1_port_wd0", f_port_short),
            ("w1_trade_hud_wd", f_hud),
            ("w1_trade_hud_exit", f_hud),
            ("w1_guild_hud_in", f_hud),
            ("w1_cities", f_alliance_cities),
            ("w1_guild", f_guild_panel),
            ("w1_guild_wd0", f_guild_panel),
            ("w1_guild_hud_wd", f_hud),
            ("w1_guild_hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register("w1_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("w1_port", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("w1_port", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("w1_shortage", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "w1_shortage",
        "trade_shortage_list_b1_p1",
        [OcrLine("衣服还需: 2", 0.99), OcrLine("海藻酒还需: 2", 0.99)],
    )
    bundle.ocr.register("w1_guild", "guild_slot_0", [OcrLine("0/2", 0.99)])
    bundle.ocr.register("w1_guild", "guild_slot_1", [OcrLine("0/1", 0.99)])
    bundle.ocr.register("w1_guild", "guild_slot_2", [OcrLine("2/2", 0.99)])

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["trade", "guild"]},
        },
        "guild": {"enabled": True, "order": True, "orderDailyLimit": 5},
    }
    registry = ModuleRegistry([IslandCargoModule(), GuildOrderModule()])
    projection = project_scheduling_config(cfg, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s5-skip", sink=sink)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
    )
    scheduler = TaskScheduler(registry=registry, ledger=ledger, clock_fn=bundle.ports.clock.now_ms)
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
    await ctx.hydrate_persisted_state()

    ledger.set_inventory_snapshot(stock={"衣服": 0, "海藻酒": 0, "酒精": 2}, in_progress={"海藻酒": 2})
    ledger.mark_fresh()
    ledger.recompute()
    await scheduler.hydrate(ctx)
    scheduler.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"衣服": 0, "海藻酒": 0, "酒精": 2}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle.clock.now_ms(),
    )
    await scheduler.drain_until_quiescent(ctx)

    clicks_after_w1 = len(bundle.raw_input.clicks)

    # 仅衣服补齐（4 个），海藻酒仍为 0 -> 整船与整单均未凑齐，绝不唤醒，零二次点击
    ledger.observe_live_stock("衣服", 4)
    ledger.recompute()
    steps_w2 = await scheduler.drain_until_quiescent(ctx)
    assert steps_w2 == []
    assert len(bundle.raw_input.clicks) == clicks_after_w1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
