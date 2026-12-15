"""公共接缝端到端回归测试（Ticket #38 Slice 5）：全 7 阶段（阶段 0–6）串联离线确定性闭环 + SafetyRuntime 退让重开 + 9 类付费硬黑名单零命中。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    CycleOrchestrator,
    build_default_module_registry,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_with_floater(store: VisionTemplateStore) -> np.ndarray:
    """合成同时具备干净 HUD 四锚点与外海安全带真实漂浮物的标准 894×1674 帧。"""
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    # 在 open_sea 安全多边形内 (470, 960) 绘制漂浮物（白波纹 + 黑描边 + 暖橙色本体）
    cx, cy = 470, 960
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


def _paint_green_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _make_trade_port_frame_b1_missing_1(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 55, 45), dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    # 泊位 1：前 3 箱已装（绿色图标），第 4 箱缺货（无绿色）
    for cx in (240, 378, 515):
        _paint_green_rect(frame, cx - 28, 412 - 28, cx + 28, 412 + 28)
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "full7.db")
    acc = store.create_account(
        nickname="七阶段全流程号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-full-7",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={"welfare": {"redeemCode": True}},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


@pytest.mark.asyncio
async def test_full_7_stage_offline_deterministic_cycle_and_zero_forbidden_clicks(
    tmp_path: Path,
) -> None:
    """全 7 阶段（阶段 0 校准 -> 阶段 1 收货 -> 阶段 2 订单缺口 -> 阶段 3 补采 -> 阶段 4 农田+秒产 -> 阶段 5 单次回头发船 -> 阶段 6 低频收尾+兑码）端到端回归通过且零命中 9 类付费黑名单。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    epoch = "ep-full7-e2e"
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, epoch)
    store.batch_register_redeem_codes(["VIP2026FULL"], note="端到端测试码")

    from backend.engine.modules.island.gather import GATHER_AUTO_GEAR_ROI

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)
    f_trade_port = _make_trade_port_frame_b1_missing_1(tpl_store)
    f_factory = np.full((REF_WIN_H, REF_WIN_W, 3), (72, 66, 60), dtype=np.uint8)
    _paste_anchor(f_factory, tpl_store, "red_back_btn")
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 48, 56), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 52, 60), dtype=np.uint8)
    f_salvage_a = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 95, 120), dtype=np.uint8)
    _paste_anchor(f_salvage_a, tpl_store, "red_back_btn")
    f_salvage_b = f_salvage_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_salvage_a[gy1:gy2, gx1:gx2] = (50, 50, 50)
    f_salvage_b[gy1:gy2, gx1:gx2] = (210, 210, 210)

    # 动态状态驱动当前截帧：进入贸易港口/工厂面板/挂机弹窗/拾荒子场景时返回对应子面板帧，其余返回干净 HUD
    state = {
        "in_trade": False,
        "in_factory": False,
        "in_hangup": False,
        "gather_phase": "hud",
        "salvage_tick": 0,
        "salvage_done": False,
        "stage1_fac_step": 0,
        "stage4_fac_step": 0,
        "trade_crate_loaded_in_s5": False,
    }

    t_2015_ms = _shanghai_ms(2025, 12, 13, 20, 15)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2015_ms,
        repeat_last=True,
    )

    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        if state["in_trade"]:
            return type(base)(
                frame_bgr=f_trade_port,
                timestamp_s=base.timestamp_s,
                frame_id="trade_port",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_factory"]:
            return type(base)(
                frame_bgr=f_factory,
                timestamp_s=base.timestamp_s,
                frame_id="factory_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_hangup"]:
            return type(base)(
                frame_bgr=f_hangup,
                timestamp_s=base.timestamp_s,
                frame_id="hangup_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["gather_phase"] == "storage":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="storage_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["gather_phase"] == "go_get":
            return type(base)(
                frame_bgr=f_modal,
                timestamp_s=base.timestamp_s,
                frame_id="go_get_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["gather_phase"] == "salvage":
            state["salvage_tick"] += 1
            img = f_salvage_a if (state["salvage_tick"] % 2 == 1) else f_salvage_b
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"salvage_{state['salvage_tick']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]

    orig_click = bundle.raw_input.click

    def _track_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "trade:open_port" in label:
            state["in_trade"] = True
        elif "trade:close_port" in label:
            state["in_trade"] = False
        elif "open_start_factory" in label:
            state["in_factory"] = True
        elif "close_factory_panel" in label:
            state["in_factory"] = False
        elif "idle_chest:open_modal" in label:
            state["in_hangup"] = True
        elif "idle_chest:close_modal" in label:
            state["in_hangup"] = False
        elif "open_resource_storage" in label:
            state["gather_phase"] = "storage"
        elif "click_storage_get" in label:
            state["gather_phase"] = "go_get"
        elif "click_go_get" in label:
            state["gather_phase"] = "hud"
        elif "enter_subscene_right_btn" in label:
            state["gather_phase"] = "salvage"
        elif "exit_red_back" in label:
            state["gather_phase"] = "hud"
            state["salvage_done"] = True
        elif "stage1:factory_prev_arrow" in label or "stage1:factory_next_arrow" in label:
            state["stage1_fac_step"] += 1
        elif "stage4:factory_prev_arrow" in label or "stage4:factory_next_arrow" in label:
            state["stage4_fac_step"] += 1
        elif "stage5:trade:load_crate" in label:
            state["trade_crate_loaded_in_s5"] = True

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    trial_hero_calls = {"n": 0}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "top_bar":
            return [OcrLine("LV.24 战力: 185万 金币: 500万", 0.99)]
        if roi_name == "command_center_appoint":
            return [OcrLine("生产时间减少 10分钟", 0.99)]
        if roi_name == "collection_bonus_info":
            return [OcrLine("全局生产时间减少 10分钟", 0.99)]  # 合计 1200s -> 布匹(300s) 命中秒产！
        if roi_name == "farm_header":
            return [OcrLine("成熟: 1 空地: 1", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 5", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("小麦种子: 4", 0.99)]
        if roi_name == "factory_title":
            # 单座材料厂闭环：第 0 步 材料厂 -> 点 > 后第 1 步回到材料厂闭合
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("布匹: 0", 0.99), OcrLine("长绳: 50", 0.99), OcrLine("粗纸: 50", 0.99)]
        if roi_name == "factory_queue":
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)]
        if roi_name == "resource_collector_bubble":
            return [OcrLine("可领取", 0.99)]
        if roi_name == "trade_berth_1_btn":
            return [OcrLine("全部交货", 0.99)]
        if roi_name in ("trade_berth_2_btn", "trade_berth_3_btn"):
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name == "trade_crate_detail":
            if state["stage4_fac_step"] > 0:
                return [OcrLine("布匹", 0.99), OcrLine("需要: 2/2", 0.99)]
            return [OcrLine("布匹", 0.99), OcrLine("需要: 0/2", 0.99)]
        if roi_name == "basic_materials_bar":
            cloth_owned = 450 if state["salvage_done"] else 200
            return [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine("木材: 450/500", 0.99),
                OcrLine("塑料: 450/500", 0.99),
                OcrLine(f"碎布: {cloth_owned}/500", 0.99),  # 初始 40% < 80% + 布匹需要碎布 -> 触发拾荒；返基地复采 450 (+250)
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ]
        if roi_name == "resource_storage_title":
            return [OcrLine("资源储量", 0.99)]
        if roi_name == "go_get_modal_title":
            return [OcrLine("获取途径", 0.99)]
        if roi_name == "salvage_header":
            return [OcrLine("拾荒收获", 0.99)]
        if roi_name == "salvage_capsules":
            if state["salvage_tick"] >= 3:
                return [OcrLine("250", 0.99, bbox=(610, 355, 680, 385))]  # 碎布 (cx=645 > 565)
            return []
        if roi_name == "idle_chest_modal":
            return [OcrLine("挂机时间: 05:10:00", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            trial_hero_calls["n"] += 1
            if trial_hero_calls["n"] == 1:
                return [OcrLine("免费扫荡", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name in ("trial_forge_sweep_btn", "trial_petExp_sweep_btn"):
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            return [OcrLine("每日1 领取", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 领取", 0.99)]
        if roi_name == "redeem_feedback":
            return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    desired_config = {
        "gather": {
            "salvage": True,
            "fishing": False,
            "diving": False,
            "floater": True,
            "floaterCollectWhenFull": False,
        },
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "building": {"enabled": True, "collect": True},
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["trade"],
                "keepStock": 5,
                "disabledFactories": ["种子厂", "军工厂"],
            },
            "farm": {
                "enabled": True,
                "harvest": True,
                "plantingEnabled": True,
                "plantMode": "custom",
                "seedFactory": True,
                "cropSettings": [{"itemId": "小麦", "priority": 1, "stock": 15}],
            },
            "resident": {"enabled": False},
        },
        "guild": {"enabled": False, "order": False},
        "battle": {
            "stage": {"afk": {"enabled": True}},
            "trial": {"enabled": True},
        },
        "welfare": {
            "otherRewards": True,
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
            "redeemCode": True,
        },
    }
    registry = build_default_module_registry()
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch=epoch, sink=sink)
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
        ship_depart_settle_s=0.0,
        floater_scan_frames=3,
    )

    checkpoints_hit: list[str] = []

    async def _on_s1(_ctx: CycleContext):
        checkpoints_hit.append("stage1_done")

    async def _on_s5(_ctx: CycleContext):
        checkpoints_hit.append("stage5_done")

    outcome = await orch.run_guarded_cycle(
        desired_config=desired_config,
        on_stage1_completed=_on_s1,
        on_stage5_completed=_on_s5,
    )

    assert outcome.status == "completed"
    assert checkpoints_hit == ["stage1_done", "stage5_done"]
    ctx: CycleContext = outcome.result
    assert isinstance(ctx, CycleContext)

    # 阶段 0：完成每日固定减时 1200s 校准，布匹入选预判秒产
    assert ctx.calibration is not None
    assert ctx.calibration.total_fixed_reduction_secs == 1200
    assert "布匹" in ctx.predicted_instant_items
    # 阶段 1：农田收割 + 工厂闭环 + 资源收集器
    assert ctx.farm_harvest is not None and ctx.farm_harvest.harvested_plots == 1
    assert ctx.collector is not None and ctx.collector.claimed is True
    # 阶段 2：贸易泊位 1 缺布匹 2 -> 计入秒产缺口
    assert ctx.instant_craft_gaps.get("布匹") == 2
    # 阶段 3：碎布 < 80% 触发拾荒自动补采
    assert ctx.gather_scenes_entered == ("拾荒",)
    assert ctx.gained_materials["碎布"] == 250
    # 阶段 4：农田按 custom 补种小麦 2 块并落盘 + 工厂秒产原地搓齐布匹
    assert ctx.farm_replant is not None and ctx.farm_replant.planted_by_crop == {"小麦": 2}
    assert ctx.instant_crafted_totals["布匹"] >= 2
    # 阶段 5：阶段 4 秒产凑齐泊位 1 整船，恰好触发 1 次轻量回头装船发船
    assert ctx.backtrack_triggered is True
    trade_bt = ctx.backtrack_results.get("island.cargo") or {}
    assert tuple(trade_bt.get("berths_completed") or ()) == (1,)
    # 阶段 6：外海漂浮物 + 挂机宝箱 + 设施气泡 + 试炼纯免费 1 次 + 20:00 任务 + 兑换码核销成功
    welfare_out = ctx.get_module_output("welfare.daily")
    trials_out = ctx.get_module_output("battle.trial")
    assert ctx.floater_result is not None
    assert ctx.floater_result.scanned is True and ctx.floater_result.floaters_clicked >= 1
    assert welfare_out.idle_chest.claimed is True
    assert ctx.facility_bubbles is not None and ctx.facility_bubbles.claimed is True
    assert trials_out.total_sweeps_done == 1
    assert welfare_out.evening_tasks.claimed is True
    assert welfare_out.redeem_codes.attempted_count == 1
    assert welfare_out.redeem_codes.attempts[0].status == "redeemed"
    assert ctx.compute_has_active_work_for_busy_cooldown() is True

    # 全程 100% 零命中 9 类付费硬黑名单，且流/按键完全释放
    assert bundle.window.is_streaming() is False
    assert bundle.raw_input.is_mouse_pressed is False
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_full_7_stage_human_yield_interrupt_mid_stage6_stream_restarts_cleanly_without_leak(
    tmp_path: Path,
) -> None:
    """阶段 6 外海 6 FPS SCStream 扫描期间触发人类键鼠人工退让，立即停流零额外点击退让，空闲后重过干净 HUD 门禁重开新轮并顺利完结。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    epoch = "ep-full7-yield"
    store.begin_account_start(account_id)
    await sink.activate_epoch(account_id, epoch)

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_with_floater(tpl_store)

    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register("hud", "basic_materials_bar", [
        OcrLine("鱼: 450/500", 0.99),
        OcrLine("木材: 450/500", 0.99),
        OcrLine("塑料: 450/500", 0.99),
        OcrLine("碎布: 450/500", 0.99),
        OcrLine("废金属: 450/500", 0.99),
        OcrLine("玻璃: 450/500", 0.99),
        OcrLine("海藻: 450/500", 0.99),
    ])

    # 在首次进入 Stage 6 6 FPS 漂浮物扫描流时注入一次人工键鼠退让中断
    injected = {"done": False}
    orig_next_stream = bundle.window.next_stream_frame

    def _interrupting_stream_frame(timeout_s: float = 1.0):
        frame = orig_next_stream(timeout_s=timeout_s)
        if not injected["done"]:
            injected["done"] = True
            bundle.activity_monitor.trigger_human_input("user_moved_mouse_during_floater_scan")
        return frame

    bundle.window.next_stream_frame = _interrupting_stream_frame  # type: ignore[method-assign]

    desired_config = {
        "gather": {"salvage": False, "fishing": False, "diving": False, "floater": True},
        "island": {
            "cargo": False,
            "building": {"enabled": False, "collect": False},
            "factory": {"enabled": False, "produce": False},
            "farm": {"enabled": False},
            "resident": {"enabled": False},
        },
        "guild": {"enabled": False, "order": False},
        "battle": {"stage": {"afk": {"enabled": False}}, "trial": {"enabled": False}},
        "welfare": {"otherRewards": False, "dailyTask": False, "mainTask": False, "redeemCode": False},
    }
    registry = build_default_module_registry()
    projection = project_scheduling_config(desired_config, module_registry=registry)
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch=epoch,
        sink=sink,
        config=SafetyRuntimeConfig(foreground_idle_resume_s=1.0, wait_poll_step_s=0.25),
    )
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
        floater_scan_frames=3,
    )

    outcome = await orch.run_guarded_cycle(desired_config=desired_config)

    assert outcome.status == "restarted_and_completed"
    assert outcome.yield_count == 1
    assert outcome.rounds_started == 2
    assert outcome.hud_gate_runs >= 2
    assert bundle.window.is_streaming() is False
    assert bundle.raw_input.is_mouse_pressed is False
    assert isinstance(outcome.result, CycleContext)
    assert outcome.result.floater_result is not None
    assert outcome.result.floater_result.scanned is True
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
