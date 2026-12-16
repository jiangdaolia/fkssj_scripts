"""独立低频玩法模块化与扁平化调度器离线回放测试（Ticket #49 / #83）。

覆盖三个独立低频模块在 `TaskScheduler` + `ModuleRegistry` + `CardAssembler` 公共接缝下的：
1. `battle.trial`：三大免费试炼零钻石扫荡、日清落盘跳过、跨日重置、自包含坐标零黑名单与「试炼副本」卡片投影；
2. `welfare.daily`：主界面挂机宝箱（5h±20% 冷却）、每日 21:00 晚间任务与四态兑换码核销及「福利」卡片投影；
3. `island.floater`：独立一等能力键、7 行满仓短路协同、15 分钟冷却 6 FPS 短扫与「资源」卡片投影；
4. 三模块联合编排、单任务可恢复视觉异常局部降级隔离（不触发全局安全熔断）与中断流清理穿透。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CardAssembler,
    CycleContext,
    FactScope,
    FinishScope,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
    TaskState,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FACT_HUD_TOP_BAR
from backend.engine.modules.island.gather.materials import get_basic_material_statuses
from tests.helpers.autonomous_stubs import FunctionTaskUnit
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, check_forbidden_click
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


def _make_clean_hud_frame(
    tpl_store: VisionTemplateStore,
    *,
    extra_anchors: tuple[str, ...] = (),
) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(frame, tpl_store, anchor_name)
    for anchor_name in extra_anchors:
        _paste_anchor(frame, tpl_store, anchor_name)
    return frame


def _create_test_accounts(
    tmp_path: Path,
    *,
    default_config: dict[str, Any] | None = None,
) -> tuple[StateStore, EngineSink, int, int, int]:
    store = StateStore(tmp_path / "stage6_modules.db")
    cfg = default_config if default_config is not None else {"welfare": {"redeemCode": True}}
    acc_real_1 = store.create_account(
        nickname="真实低频一号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-mod-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_real_2 = store.create_account(
        nickname="真实低频二号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-mod-2",
        sort_order=2,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_mock = store.create_account(
        nickname="模拟低频一号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="mock-mod-1",
        sort_order=3,
        engine_binding={"engineType": "mock"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    return (
        store,
        EngineSink(store),
        int(acc_real_1["id"]),
        int(acc_real_2["id"]),
        int(acc_mock["id"]),
    )


async def _run_flat_guarded_round(
    *,
    registry: ModuleRegistry,
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict[str, Any],
    floater_scan_frames: int = 3,
    scheduler: TaskScheduler | None = None,
):
    """通过 `SafetyRuntime.run_guarded_cycle` + `TaskScheduler.drain_until_quiescent` 驱动一轮完整平铺调度。"""
    projection = project_scheduling_config(desired_config, module_registry=registry)
    ledger = (
        scheduler.ledger
        if scheduler is not None
        else SharedResourceLedger(
            registry=registry,
            projection=projection,
            desired_config=desired_config,
            degradation=safety.degradation,
        )
    )
    sched = scheduler or TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )

    async def _round_body(_attempt: int):
        now_ms = int(bundle.clock.now_ms())
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety.epoch,
            desired_config=desired_config,
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            now_ms=now_ms,
            pending_redeem_codes=sink.store.list_pending_active_redeem_codes_for_account(
                account_id,
                include_failed=True,
            ),
            registered_module_ids=registry.module_ids,
        )
        ctx.floater_scan_frames = floater_scan_frames
        ctx.ledger = ledger
        await sched.hydrate(ctx)
        steps = await sched.drain_until_quiescent(ctx)
        return ctx, steps

    outcome = await safety.run_guarded_cycle(_round_body, desired_config=desired_config)
    return outcome, sched


@pytest.mark.asyncio
async def test_battle_trial_module_zero_diamond_sweep_daily_exhaust_skip_and_card_projection(
    tmp_path: Path,
) -> None:
    """Slice 1: battle.trial 模块消费配置切片、执行零钻石免费扫荡、同日耗尽门控跳过、跨日重置并产出「试炼副本」卡片与 stage6 事件。"""
    from backend.engine.modules.battle.trial import (
        CHALLENGE_BOTTOM_TAB_PT,
        CONGRATS_DISMISS_PT,
        RED_BACK_PT,
        TRIAL_DRAWER_ENTRY_PT,
        TRIAL_FREE_SWEEP_BTN_PT,
        TRIAL_TAB_SPECS,
        BattleTrialModule,
    )

    # 1. 自包含静态点击坐标全部零命中 9 类付费硬黑名单
    static_points = [
        RED_BACK_PT,
        CHALLENGE_BOTTOM_TAB_PT,
        TRIAL_DRAWER_ENTRY_PT,
        TRIAL_FREE_SWEEP_BTN_PT,
        CONGRATS_DISMISS_PT,
        *(pt for _, _, pt in TRIAL_TAB_SPECS),
    ]
    for px, py in static_points:
        assert check_forbidden_click(px, py) is None, f"坐标 ({px}, {py}) 误命中付费黑名单"

    store, sink, acc_id, _, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-trial-1")

    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    f_trial_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 56, 78), dtype=np.uint8)
    _paste_anchor(f_trial_panel, tpl_store, "red_back_btn")
    f_trial_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (96, 82, 52), dtype=np.uint8)
    t0_ms = _shanghai_ms(2025, 12, 13, 19, 30)

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    trial_ui: dict[str, Any] = {"screen": "hud", "hero_sweeps": 0}
    orig_cap_t = bundle.window.capture_frame
    orig_clk_t = bundle.raw_input.click

    def _cap_t():
        base = orig_cap_t()
        sc = trial_ui["screen"]
        if sc == "trial_panel":
            return type(base)(
                frame_bgr=f_trial_panel,
                timestamp_s=base.timestamp_s,
                frame_id=f"trial_panel_{trial_ui['hero_sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "trial_congrats":
            return type(base)(
                frame_bgr=f_trial_congrats,
                timestamp_s=base.timestamp_s,
                frame_id=f"trial_congrats_{trial_ui['hero_sweeps']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _clk_t(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_t(x, y, safe_radius_px=safe_radius_px, label=label)
        if label == "stage6:trials:open_trial_drawer":
            trial_ui["screen"] = "trial_panel"
        elif "stage6:trials:free_sweep_" in label:
            trial_ui["hero_sweeps"] += 1
            trial_ui["screen"] = "trial_congrats"
        elif "stage6:trials:dismiss_congrats_" in label:
            trial_ui["screen"] = "trial_panel"
        elif "stage6:trials:exit" in label:
            trial_ui["screen"] = "hud"

    bundle.window.capture_frame = _cap_t  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_t  # type: ignore[method-assign]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name == "trial_congrats_overlay" and trial_ui["screen"] == "trial_congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            if trial_ui["hero_sweeps"] == 0:
                return [OcrLine("免费扫荡 剩余免费: 1", 0.99)]
            return [OcrLine("扫荡 💎 50 剩余次数: 2", 0.99)]
        if roi_name == "trial_forge_sweep_btn":
            return [OcrLine("扫荡 💎 50 剩余次数: 2", 0.99)]
        if roi_name == "trial_petExp_sweep_btn":
            return [OcrLine("📺 免费 广告扫荡", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    trial_mod = BattleTrialModule()
    assert trial_mod.descriptor.module_id == "battle.trial"
    assert trial_mod.descriptor.target_card == "试炼副本"
    assert [t.task_id for t in trial_mod.task_descriptors()] == ["battle.trial:sweep"]

    registry = ModuleRegistry([trial_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-trial-1", sink=sink)

    # Round 0: 配置关闭时通过 eligibility 门控跳过、零点击
    cfg_off = {"battle": {"trial": {"enabled": False}}}
    out_off, sched_off = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_off,
    )
    assert out_off.status == "completed"
    ctx_off, steps_off = out_off.result
    assert "battle.trial:sweep" not in ctx_off.executed_tasks
    assert not any(
        t["taskId"] == "battle.trial:sweep"
        for t in sched_off.build_scheduler_snapshot(now_ms=bundle.clock.now_ms())["tasks"]
    )
    assert len(bundle.raw_input.clicks) == 0
    cards_off = assembler.assemble_cards(ctx_off)
    assert set(cards_off.keys()) == {"试炼副本"}
    assert not any(st.emitted_event for st in steps_off)

    # Round 1: 配置开启 -> heroExp 纯免费扫 1 次后遇钻石陷阱停手；forge/petExp 立即停手落盘
    cfg_on = {
        "battle": {
            "trial": {
                "enabled": True,
                "heroExp": {"challenge": True, "rubySweep": False},
                "forge": {"challenge": True, "rubySweep": False},
                "petExp": {"challenge": True, "rubySweep": False},
            }
        }
    }
    out_r1, sched_on = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
    )
    assert out_r1.status == "completed"
    ctx_r1, steps_r1 = out_r1.result
    assert "battle.trial" in ctx_r1.executed_modules
    assert "battle.trial:sweep" in ctx_r1.executed_tasks
    trial_res_r1 = ctx_r1.get_module_output("battle.trial")
    assert trial_res_r1 is not None
    assert trial_res_r1.total_sweeps_done == 1
    assert trial_res_r1.all_exhausted is True
    by_key = {e.trial_key: e for e in trial_res_r1.entries}
    assert by_key["heroExp"].sweeps_done == 1 and by_key["heroExp"].diamond_trap_detected is True
    assert by_key["forge"].sweeps_done == 0 and by_key["forge"].diamond_trap_detected is True
    assert by_key["petExp"].sweeps_done == 0 and by_key["petExp"].exhausted is True

    # 验证「试炼副本」卡片与任务级事件
    cards_r1 = assembler.assemble_cards(ctx_r1)
    trial_card = cards_r1["试炼副本"]
    assert "metrics" not in trial_card["layout"]
    assert trial_card["layout"]["headerStats"][0]["value"] == "1 次"
    assert trial_card["layout"]["headerStats"][1]["value"] == "今日已清"
    assert len(trial_card["layout"]["grid"]["items"]) == 3
    events_r1 = [st.emitted_event for st in steps_r1 if st.emitted_event is not None]
    assert len(events_r1) == 1
    assert events_r1[0]["module"] == "试炼副本"
    assert "免费试炼扫荡 1 次" in events_r1[0]["desc"]

    # Round 2: 同日再跑 -> 台账已全部耗尽，eligibility 门控直接跳过（零新增点击）
    clicks_after_r1 = len(bundle.raw_input.clicks)
    bundle.clock.advance(30 * 60.0)
    out_r2, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
        scheduler=sched_on,
    )
    assert out_r2.status == "completed"
    ctx_r2, steps_r2 = out_r2.result
    assert "battle.trial:sweep" not in ctx_r2.executed_tasks
    assert sched_on.get_task_view("battle.trial:sweep", now_ms=bundle.clock.now_ms()).state == TaskState.FINISHED
    assert len(bundle.raw_input.clicks) == clicks_after_r1
    assert not any(st.emitted_event for st in steps_r2)

    # Round 3: 跨 Asia/Shanghai 自然日重置 -> 重新执行并扫荡 1 次
    bundle.clock.advance(6 * 3600.0)  # 2025-12-14 02:00
    trial_ui["hero_sweeps"] = 0
    out_r3, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
        scheduler=sched_on,
    )
    assert out_r3.status == "completed"
    ctx_r3, _ = out_r3.result
    assert ctx_r3.day_key == "2025-12-14"
    assert "battle.trial" in ctx_r3.executed_modules
    assert ctx_r3.get_module_output("battle.trial").total_sweeps_done == 1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_welfare_daily_module_idle_chest_evening_21h_and_card_projection(
    tmp_path: Path,
) -> None:
    """Slice 2A: welfare.daily 覆盖挂机宝箱(5h±20%)、21:00 晚间任务、门控跳过与「福利」卡片投影（双设施气泡归口 island.building 独占）。"""
    from backend.engine.modules.welfare.daily import (
        ACTIVITY_CHEST_CLICK_PTS,
        BASE_BOTTOM_TAB_PT,
        CONGRATS_DISMISS_PT,
        DAILY_TASK_TAB_PT,
        GROWTH_TASK_TAB_PT,
        IDLE_CHEST_CLAIM_PT,
        IDLE_CHEST_TV_PT,
        PROFILE_AVATAR_PT,
        RED_BACK_PT,
        REDEEM_CONFIRM_PT,
        REDEEM_FEEDBACK_DISMISS_PT,
        REDEEM_INPUT_PT,
        SETTINGS_REDEEM_BTN_PT,
        STAGE_BOTTOM_TAB_PT,
        TASK_CLAIM_ROW_PTS,
        TASK_CLIPBOARD_PT,
        TASK_RED_BACK_PT,
        WelfareDailyModule,
    )

    # 全部直接静态点击坐标零命中 9 类付费黑名单（HANGUP_CLOSE_X_PT 走 VerifiedAnchorProof 验签通道）
    direct_points = [
        RED_BACK_PT,
        STAGE_BOTTOM_TAB_PT,
        BASE_BOTTOM_TAB_PT,
        IDLE_CHEST_TV_PT,
        IDLE_CHEST_CLAIM_PT,
        CONGRATS_DISMISS_PT,
        TASK_CLIPBOARD_PT,
        DAILY_TASK_TAB_PT,
        GROWTH_TASK_TAB_PT,
        TASK_RED_BACK_PT,
        PROFILE_AVATAR_PT,
        SETTINGS_REDEEM_BTN_PT,
        REDEEM_INPUT_PT,
        REDEEM_CONFIRM_PT,
        REDEEM_FEEDBACK_DISMISS_PT,
        *ACTIVITY_CHEST_CLICK_PTS,
        *TASK_CLAIM_ROW_PTS,
    ]
    for px, py in direct_points:
        assert check_forbidden_click(px, py) is None, f"坐标 ({px}, {py}) 误命中付费黑名单"

    store, sink, acc_id, _, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-welfare-1")

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 76), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_evening_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 66, 82), dtype=np.uint8)
    _paste_anchor(f_evening_panel, tpl_store, "red_back_btn")

    t_2030_ms = _shanghai_ms(2025, 12, 13, 20, 30)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2030_ms,
        repeat_last=True,
    )

    ui_w: dict[str, Any] = {
        "screen": "hud",
        "idle_claimed": False,
        "act_claimed": False,
        "daily_claimed": False,
        "growth_claimed": False,
    }
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        sc = ui_w["screen"]
        if sc == "hangup":
            return type(base)(
                frame_bgr=f_hangup.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_hangup",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "congrats":
            return type(base)(
                frame_bgr=f_congrats.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_congrats",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "evening":
            return type(base)(
                frame_bgr=f_evening_panel.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_evening",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]

    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "idle_chest:open_modal" in label:
            ui_w["idle_claimed"] = False
            ui_w["screen"] = "hangup"
        elif label == "stage6:idle_chest:claim_reward":
            ui_w["idle_claimed"] = True
            ui_w["screen"] = "congrats"
        elif label == "stage6:idle_chest:dismiss_congrats":
            ui_w["screen"] = "hangup"
        elif "idle_chest:close_modal" in label or "idle_chest:return_base" in label or "idle_chest:exit" in label:
            ui_w["screen"] = "hud"
        elif label in ("stage6:tasks:open_clipboard", "stage6:tasks:daily_tab", "stage6:tasks:growth_tab"):
            ui_w["screen"] = "evening"
        elif "stage6:tasks:claim_chest_" in label:
            ui_w["act_claimed"] = True
            ui_w["screen"] = "congrats"
        elif "stage6:tasks:chest_congrats_" in label:
            ui_w["screen"] = "evening"
        elif "stage6:tasks:claim_daily_" in label:
            ui_w["daily_claimed"] = True
        elif "stage6:tasks:claim_growth_" in label:
            ui_w["growth_claimed"] = True
        elif "stage6:tasks:exit" in label:
            ui_w["screen"] = "hud"

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            if ui_w["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:30:00 领取奖励", 0.99)]
        if roi_name == "idle_chest_congrats" and ui_w["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 已领取" if ui_w["act_claimed"] else "日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            t1 = "任务1 已领取" if ui_w["daily_claimed"] else "任务1 领取"
            return [OcrLine(t1, 0.99), OcrLine("任务2 前往", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 已领取" if ui_w["growth_claimed"] else "主线1 领取", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    welfare_mod = WelfareDailyModule()
    assert welfare_mod.descriptor.module_id == "welfare.daily"
    assert welfare_mod.descriptor.target_card == "福利"
    assert [t.task_id for t in welfare_mod.task_descriptors()] == [
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
    ]

    registry = ModuleRegistry([welfare_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-welfare-1", sink=sink)

    # Round 0: 开关全关 -> eligibility 门控跳过、零点击
    cfg_off = {
        "island": {"building": {"enabled": False, "collect": False}},
        "battle": {"stage": {"afk": {"enabled": False}}},
        "welfare": {
            "otherRewards": False,
            "dailyTask": False,
            "dailyActivity": False,
            "weeklyActivity": False,
            "mainTask": False,
            "redeemCode": False,
        },
    }
    out_off, sched_off = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_off,
    )
    assert out_off.status == "completed"
    ctx_off, _ = out_off.result
    assert ctx_off.executed_tasks == []
    active_ids_off = {
        t["taskId"]
        for t in sched_off.build_scheduler_snapshot(now_ms=bundle.clock.now_ms())["tasks"]
    }
    assert "welfare.daily:idle_chest" not in active_ids_off
    assert "welfare.daily:evening_tasks" not in active_ids_off
    assert len(bundle.raw_input.clicks) == 0

    # Round 1 @ 20:30: 挂机宝箱首次收取写入 5h±20% 冷却；晚间任务 <21:00 处于 waiting_schedule；不触碰双设施气泡
    cfg_on = {
        "island": {"building": {"enabled": True, "collect": True}},
        "battle": {"stage": {"afk": {"enabled": True}}},
        "welfare": {
            "otherRewards": True,
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
            "redeemCode": False,
        },
    }
    out_r1, sched_on = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
    )
    assert out_r1.status == "completed"
    ctx_r1, steps_r1 = out_r1.result
    res_r1 = ctx_r1.get_module_output("welfare.daily")
    assert res_r1 is not None
    assert res_r1.idle_chest is not None and res_r1.idle_chest.claimed is True
    assert res_r1.facility_bubbles is None
    assert res_r1.evening_tasks.claimed is False
    ev_view = sched_on.get_task_view("welfare.daily:evening_tasks", now_ms=bundle.clock.now_ms())
    assert ev_view.state == TaskState.WAITING and ev_view.reason == "waiting_schedule"

    rt = store.get_real_engine_runtime_state(acc_id)
    idle_delta = rt["idleChestNextDueAt"] - rt["idleChestLastClaimedAt"]
    assert 4 * 3600 * 1000 <= idle_delta <= 6 * 3600 * 1000
    assert rt["trainingBubbleNextDueAt"] is None

    cards_r1 = assembler.assemble_cards(ctx_r1)
    assert cards_r1["福利"]["layout"]["overview"]["kind"] == "welfare"
    assert cards_r1["福利"]["layout"]["overview"]["todayTotals"]["count"] >= 1
    events_r1 = [st.emitted_event for st in steps_r1 if st.emitted_event is not None]
    assert len(events_r1) == 1 and events_r1[0]["module"] == "福利"

    # Round 2 @ 21:05: 挂机宝箱冷却跳过；晚间任务到 21:00 点领取（过滤「前往」）
    bundle.clock.advance(35 * 60.0)
    out_r2, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
        scheduler=sched_on,
    )
    assert out_r2.status == "completed"
    ctx_r2, _ = out_r2.result
    res_r2 = ctx_r2.get_module_output("welfare.daily")
    assert "welfare.daily:idle_chest" not in ctx_r2.executed_tasks
    idle_view = sched_on.get_task_view("welfare.daily:idle_chest", now_ms=bundle.clock.now_ms())
    assert idle_view.state == TaskState.WAITING and idle_view.reason == "waiting_schedule"
    assert res_r2.evening_tasks is not None and res_r2.evening_tasks.claimed is True
    assert res_r2.evening_tasks.daily_tasks_claimed == 1
    assert res_r2.evening_tasks.activity_chests_claimed == 1
    assert res_r2.evening_tasks.growth_tasks_claimed == 1

    # Round 3 @ 21:30: 同日全冷却/已领 -> eligibility 门控直接跳过、零新增点击
    clicks_after_r2 = len(bundle.raw_input.clicks)
    bundle.clock.advance(25 * 60.0)
    out_r3, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
        scheduler=sched_on,
    )
    assert out_r3.status == "completed"
    ctx_r3, _ = out_r3.result
    assert ctx_r3.executed_tasks == []
    assert len(bundle.raw_input.clicks) == clicks_after_r2

    # Round 4 跨日 @ 2025-12-14 04:00: 冷却到期且跨日重置
    bundle.clock.advance(6.5 * 3600.0)
    out_r4, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg_on,
        scheduler=sched_on,
    )
    assert out_r4.status == "completed"
    ctx_r4, _ = out_r4.result
    res_r4 = ctx_r4.get_module_output("welfare.daily")
    assert ctx_r4.day_key == "2025-12-14"
    assert res_r4.idle_chest is not None and res_r4.idle_chest.claimed is True
    assert res_r4.evening_tasks.claimed is False
    ev_view_r4 = sched_on.get_task_view("welfare.daily:evening_tasks", now_ms=bundle.clock.now_ms())
    assert ev_view_r4.state == TaskState.WAITING and ev_view_r4.reason == "waiting_schedule"
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_welfare_daily_module_redeem_codes_four_states_global_expire_retry_and_mock_isolation(
    tmp_path: Path,
) -> None:
    """Slice 2B: welfare.daily 兑换码四态核销、全局过期真实域熔断（零污染 mock 域）、failed 自动重试与核销回执表卡片。"""
    from backend.engine.modules.welfare.daily import WelfareDailyModule

    store, sink, real1, real2, mock1 = _create_test_accounts(tmp_path)
    epoch = "ep-welfare-redeem"
    store.begin_account_start(real1)
    await sink.activate_epoch(real1, epoch)

    store.batch_register_redeem_codes(
        ["CODE_OK", "CODE_CLAIMED", "CODE_EXPIRED", "CODE_FLAKY"],
        note="模块测试码",
    )

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)
    f_redeem_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (68, 54, 72), dtype=np.uint8)
    _paste_anchor(f_redeem_modal, tpl_store, "red_back_btn")
    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    redeem_open = {"open": False}
    orig_cap_rd = bundle.window.capture_frame
    orig_clk_rd = bundle.raw_input.click

    def _cap_rd():
        base = orig_cap_rd()
        if redeem_open["open"]:
            return type(base)(
                frame_bgr=f_redeem_modal.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="redeem_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _clk_rd(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_rd(x, y, safe_radius_px=safe_radius_px, label=label)
        if label == "stage6:redeem:open_modal":
            redeem_open["open"] = True
        elif "stage6:redeem:exit" in label:
            redeem_open["open"] = False

    bundle.window.capture_frame = _cap_rd  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_rd  # type: ignore[method-assign]

    typed_history: list[str] = []
    orig_type = bundle.raw_input.type_text

    def _track_type(text: str) -> None:
        orig_type(text)
        typed_history.append(text)

    bundle.raw_input.type_text = _track_type  # type: ignore[method-assign]

    flaky_attempts = {"count": 0}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "redeem_feedback":
            cur = typed_history[-1] if typed_history else ""
            if cur == "CODE_OK":
                return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
            if cur == "CODE_CLAIMED":
                return [OcrLine("该兑换码您已领取过，请勿重复兑换", 0.99)]
            if cur == "CODE_EXPIRED":
                return [OcrLine("兑换码已过期或无效", 0.99)]
            if cur == "CODE_FLAKY":
                flaky_attempts["count"] += 1
                if flaky_attempts["count"] == 1:
                    return [OcrLine("网络繁忙，请稍后再试", 0.99)]
                return [OcrLine("兑换成功", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    cfg = {
        "island": {"building": {"enabled": False, "collect": False}},
        "battle": {"stage": {"afk": {"enabled": False}}},
        "welfare": {
            "otherRewards": False,
            "dailyTask": False,
            "dailyActivity": False,
            "weeklyActivity": False,
            "mainTask": False,
            "redeemCode": True,
        },
    }
    registry = ModuleRegistry([WelfareDailyModule()])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=real1, epoch=epoch, sink=sink)

    # Round 1: 四态全覆盖 + 全局过期真实域熔断（零污染 mock 域）
    out_r1, sched_redeem = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=real1,
        desired_config=cfg,
    )
    assert out_r1.status == "completed"
    ctx_r1, _ = out_r1.result
    res_r1 = ctx_r1.get_module_output("welfare.daily")
    assert res_r1.redeem_codes.attempted_count == 4
    by_code = {a.code: a for a in res_r1.redeem_codes.attempts}
    assert by_code["CODE_OK"].status == "redeemed"
    assert by_code["CODE_CLAIMED"].status == "skipped_claimed"
    assert by_code["CODE_EXPIRED"].status == "skipped_expired"
    assert by_code["CODE_EXPIRED"].is_global_expired is True
    assert by_code["CODE_FLAKY"].status == "failed"

    pool_r1 = {item["code"]: item for item in store.list_redeem_codes_with_ledgers()["items"]}
    assert pool_r1["CODE_EXPIRED"]["realStatus"] == "expired"
    assert pool_r1["CODE_EXPIRED"]["mockStatus"] == "active"
    exp_ledgers = {
        (row["accountId"], row["domain"]): row["status"]
        for row in pool_r1["CODE_EXPIRED"]["ledger"]
    }
    assert exp_ledgers[(real1, "real")] == "skipped_expired"
    assert exp_ledgers[(real2, "real")] == "skipped_expired"
    assert exp_ledgers[(mock1, "mock")] == "pending"

    cards_r1 = assembler.assemble_cards(ctx_r1)
    assert len(cards_r1["福利"]["layout"]["tables"]) == 1
    assert cards_r1["福利"]["layout"]["tables"][0]["id"] == "real_redeem_attempts"
    assert len(cards_r1["福利"]["layout"]["tables"][0]["rows"]) == 4

    # Round 2: 下一常规唤醒复位 cycle 后自动重试上次 failed 的 CODE_FLAKY 并成功转 redeemed
    bundle.clock.advance(60.0)
    sched_redeem.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=True)
    out_r2, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=real1,
        desired_config=cfg,
        scheduler=sched_redeem,
    )
    assert out_r2.status == "completed"
    ctx_r2, _ = out_r2.result
    res_r2 = ctx_r2.get_module_output("welfare.daily")
    assert res_r2.redeem_codes.attempted_count == 1
    assert res_r2.redeem_codes.attempts[0].code == "CODE_FLAKY"
    assert res_r2.redeem_codes.attempts[0].status == "redeemed"

    # Round 3: 全部码核销完毕 -> eligibility 门控直接跳过（零新增点击）
    clicks_after_r2 = len(bundle.raw_input.clicks)
    out_r3, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=real1,
        desired_config=cfg,
        scheduler=sched_redeem,
    )
    assert out_r3.status == "completed"
    ctx_r3, _ = out_r3.result
    assert ctx_r3.executed_tasks == []
    assert len(bundle.raw_input.clicks) == clicks_after_r2
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


def _make_sea_frame_with_floater(
    tpl_store: VisionTemplateStore,
    cx: int = 470,
    cy: int = 960,
) -> np.ndarray:
    """合成带干净 HUD 锚点与 open_sea 安全多边形内真实漂浮物（黑描边+异色本体+白波纹）的 894×1674 帧。"""
    frame = _make_clean_hud_frame(tpl_store)
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


@pytest.mark.asyncio
async def test_island_floater_module_shared_capability_full_warehouse_short_circuit_15m_cooldown_and_card(
    tmp_path: Path,
) -> None:
    """Slice 3: island.floater 共享 island.gather 父能力键、7 行满仓协同短路、6 FPS 15 分钟冷却短扫与「资源」卡片投影。"""
    from backend.engine.capabilities import ALL_CAPABILITY_MODULE_IDS
    from backend.engine.core import BaseGameplayModule, ModuleDescriptor
    from backend.engine.modules.island.floater import FLOATER_COOLDOWN_MS, IslandFloaterModule
    from backend.engine.pipeline_types import BasicMaterialStatus

    assert FLOATER_COOLDOWN_MS == 15 * 60 * 1000

    floater_mod = IslandFloaterModule()
    assert floater_mod.descriptor.module_id == "island.floater"
    assert floater_mod.descriptor.capability_id is None
    assert floater_mod.descriptor.effective_capability_id == "island.floater"
    assert floater_mod.descriptor.target_card == "资源"
    assert [t.task_id for t in floater_mod.task_descriptors()] == ["island.floater:scan"]

    # 验证一等能力键：点亮 island.floater（隶属 62 项规范能力键集合），不借壳 island.gather，资源卡片为 partial
    from backend.engine.capabilities import resolve_account_card_capabilities

    solo_registry = ModuleRegistry([floater_mod])
    caps = solo_registry.derive_capabilities()
    assert set(caps.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
    assert caps["island.floater"] == "connected"
    assert caps["island.gather"] == "unimplemented"
    assert resolve_account_card_capabilities("wechat_vision", caps)["资源"] == "partial"

    store, sink, acc_id, _, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-floater-1")

    tpl_store = VisionTemplateStore()
    f_sea = _make_sea_frame_with_floater(tpl_store, 470, 960)
    f_empty_sea = _make_clean_hud_frame(tpl_store)

    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_stub_in", f_empty_sea),
            ("hud_stub_out", f_empty_sea),
            ("hud_entry", f_empty_sea),
            ("sea_1", f_sea),
            ("sea_2", f_sea),
            ("sea_3", f_empty_sea),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    # 协同测试桩：模拟先序任务写入 7 行基础原料满仓状态，验证与 island.floater:scan 的短路联动
    full_state = {"is_full": True}

    async def _fake_warehouse_exec(ctx: Any) -> TaskExecutionOutcome:
        raw_names = ("鱼", "木材", "塑料", "碎布", "废金属", "玻璃", "海藻")
        statuses = {
            name: BasicMaterialStatus(
                material=name,
                scene="拾荒",
                owned=500 if full_state["is_full"] else 200,
                cap=500,
                ratio=1.0 if full_state["is_full"] else 0.4,
                is_full=full_state["is_full"],
            )
            for name in raw_names
        }
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                FACT_HUD_BASIC_MATERIALS,
                statuses,
                scope=FactScope.WAVE,
                producer_task_id="test.warehouse_stub:sync",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _FakeWarehouseStub(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="test.warehouse_stub",
            capability_id="",
            domain="island",
            target_card="",
            priority=10,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="test.warehouse_stub:sync",
                    display_name="原料满仓测试桩",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=1,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_fake_warehouse_exec,
            ),
        )

    registry = ModuleRegistry([_FakeWarehouseStub(), floater_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-floater-1", sink=sink)

    cfg = {"gather": {"floater": True, "floaterCollectWhenFull": False}}

    # Round 1: 7 行满仓且 floaterCollectWhenFull=False -> 执行前门控短路、不开流、零点击
    out_full, sched_flt = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
    )
    assert out_full.status == "completed"
    ctx_full, _ = out_full.result
    flt_full = ctx_full.get_module_output("island.floater")
    assert flt_full is not None
    assert flt_full.scanned is False
    assert flt_full.skipped_reason == "warehouse_full"
    assert sched_flt.get_task_view("island.floater:scan", now_ms=bundle.clock.now_ms()).state == TaskState.FINISHED
    assert bundle.window.stream_start_count == 0
    cards_full = assembler.assemble_cards(ctx_full)
    assert set(cards_full.keys()) == {"资源"}

    # Round 2: 未满仓首次运行（常规波次唤醒复位 WAVE 事实与 CYCLE 完成态）-> 开启 6 FPS SCStream 打捞漂浮物，退出必关流并落盘 15 分钟冷却
    full_state["is_full"] = False
    bundle.window._cursor = 0
    sched_flt.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=True)
    out_scan, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
        scheduler=sched_flt,
    )
    assert out_scan.status == "completed"
    ctx_scan, steps_scan = out_scan.result
    assert "island.floater" in ctx_scan.executed_modules
    flt_scan = ctx_scan.get_module_output("island.floater")
    assert flt_scan is not None
    assert flt_scan.scanned is True
    assert flt_scan.floaters_detected >= 1
    assert flt_scan.floaters_clicked >= 1
    assert bundle.window.stream_start_count == 1
    assert bundle.window.stream_stop_count == 1
    assert bundle.window.is_streaming() is False
    assert bundle.window.stream_fps == pytest.approx(6.0)

    rt = store.get_real_engine_runtime_state(acc_id)
    assert rt["floaterLastScannedAt"] is not None
    assert rt["floaterNextDueAt"] - rt["floaterLastScannedAt"] == 15 * 60 * 1000

    cards_scan = assembler.assemble_cards(ctx_scan)
    assert "metrics" not in cards_scan["资源"]["layout"]
    flt_events = [st.emitted_event for st in steps_scan if st.emitted_event is not None]
    assert len(flt_events) == 1
    assert flt_events[0]["module"] == "资源"
    assert "打捞外海漂浮物" in flt_events[0]["desc"]

    # Round 3: 仅推进 10 分钟 (< 15 分钟) -> 冷却跳过、不开流
    bundle.clock.advance(10 * 60.0)
    out_cd, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
        scheduler=sched_flt,
    )
    assert out_cd.status == "completed"
    ctx_cd, _ = out_cd.result
    assert "island.floater:scan" not in ctx_cd.executed_tasks
    cd_view = sched_flt.get_task_view("island.floater:scan", now_ms=bundle.clock.now_ms())
    assert cd_view.state == TaskState.WAITING and cd_view.reason == "waiting_schedule"
    assert bundle.window.stream_start_count == 1

    # Round 4: 再推进 6 分钟 (共 16 分钟 >= 15 分钟) -> 冷却到期重扫
    bundle.clock.advance(6 * 60.0)
    out_again, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
        scheduler=sched_flt,
    )
    assert out_again.status == "completed"
    ctx_again, _ = out_again.result
    flt_again = ctx_again.get_module_output("island.floater")
    assert flt_again is not None
    assert flt_again.scanned is True
    assert bundle.window.stream_start_count == 2
    assert bundle.window.stream_stop_count == 2
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage6_three_modules_orchestration_priority_card_aggregation_and_recoverable_isolation(
    tmp_path: Path,
) -> None:
    """Slice 4A: 三大阶段 6 模块联合编排、priority 序与聚合事件收敛、以及单模块可恢复视觉异常局部降级隔离（不触发全局安全熔断）。"""
    from backend.engine.modules.battle.trial import BattleTrialModule
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.welfare.daily import WelfareDailyModule

    store, sink, acc_ok, acc_deg, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_ok)
    await sink.activate_epoch(acc_ok, "ep-s6-combo-ok")
    store.batch_register_redeem_codes(["COMBO_2026"], note="三模块联合码")

    tpl_store = VisionTemplateStore()
    f_sea_hud = _make_sea_frame_with_floater(tpl_store, 470, 960)
    f_empty_sea_hud = _make_clean_hud_frame(tpl_store)
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 76), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_trial_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 56, 78), dtype=np.uint8)
    _paste_anchor(f_trial_panel, tpl_store, "red_back_btn")
    f_redeem_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (68, 54, 72), dtype=np.uint8)
    _paste_anchor(f_redeem_modal, tpl_store, "red_back_btn")

    t_2015_ms = _shanghai_ms(2025, 12, 13, 20, 15)
    bundle = build_offline_platform_ports(
        frames=[("sea_hud", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2015_ms,
        repeat_last=True,
    )

    ui_combo: dict[str, Any] = {
        "screen": "hud",
        "idle_claimed": False,
        "hero_sweeps": 0,
    }
    floater_collected = {"done": False}
    orig_capture = bundle.window.capture_frame
    orig_stream_frame = bundle.window.next_stream_frame

    def _dynamic_capture():
        base = orig_capture()
        sc = ui_combo["screen"]
        if sc == "hangup":
            return type(base)(
                frame_bgr=f_hangup.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_hangup",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "congrats":
            return type(base)(
                frame_bgr=f_congrats.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_congrats",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "trial_panel":
            return type(base)(
                frame_bgr=f_trial_panel.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_trial",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "redeem_modal":
            return type(base)(
                frame_bgr=f_redeem_modal.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_redeem",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if floater_collected["done"]:
            return type(base)(
                frame_bgr=f_empty_sea_hud.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_after_floater",
                geometry=base.geometry,
                sidebar_expanded=base.sidebar_expanded,
            )
        return base

    def _dynamic_stream_frame(timeout_s: float = 1.0):
        base = orig_stream_frame(timeout_s=timeout_s)
        if base is not None and floater_collected["done"]:
            return type(base)(
                frame_bgr=f_empty_sea_hud.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_after_floater",
                geometry=base.geometry,
                sidebar_expanded=base.sidebar_expanded,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.window.next_stream_frame = _dynamic_stream_frame  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "idle_chest:open_modal" in label:
            ui_combo["idle_claimed"] = False
            ui_combo["screen"] = "hangup"
        elif label == "stage6:idle_chest:claim_reward":
            ui_combo["idle_claimed"] = True
            ui_combo["screen"] = "congrats"
        elif label == "stage6:idle_chest:dismiss_congrats":
            ui_combo["screen"] = "hangup"
        elif "idle_chest:close_modal" in label or "idle_chest:return_base" in label or "idle_chest:exit" in label:
            ui_combo["screen"] = "hud"
        elif label == "stage6:trials:open_trial_drawer":
            ui_combo["screen"] = "trial_panel"
        elif "stage6:trials:free_sweep_" in label:
            ui_combo["hero_sweeps"] += 1
            ui_combo["screen"] = "congrats"
        elif "stage6:trials:dismiss_congrats_" in label:
            ui_combo["screen"] = "trial_panel"
        elif "stage6:trials:exit" in label:
            ui_combo["screen"] = "hud"
        elif label == "stage6:redeem:open_modal":
            ui_combo["screen"] = "redeem_modal"
        elif "stage6:redeem:exit" in label:
            ui_combo["screen"] = "hud"
        elif label == "stage6:floater_collect":
            floater_collected["done"] = True

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    inject_trial_fault = {"active": False}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            if ui_combo["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:10:00 领取奖励", 0.99)]
        if roi_name in ("idle_chest_congrats", "trial_congrats_overlay") and ui_combo["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            return [OcrLine("每日1 领取", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 领取", 0.99)]
        if roi_name == "redeem_feedback":
            return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name.endswith("_sweep_btn") and inject_trial_fault["active"]:
            raise ValueError("试炼扫荡按钮 OCR 视觉服务瞬时异常")
        if roi_name == "trial_heroExp_sweep_btn":
            if ui_combo["hero_sweeps"] == 0:
                return [OcrLine("免费扫荡", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name in ("trial_forge_sweep_btn", "trial_petExp_sweep_btn"):
            return [OcrLine("扫荡 💎 50", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    # 故意倒序注册，验证按 priority 确定性执行：island.floater(10) -> welfare.daily(20) -> battle.trial(30)
    registry = ModuleRegistry([BattleTrialModule(), WelfareDailyModule(), IslandFloaterModule()])
    assembler = CardAssembler(registry, engine_type="wechat_vision")

    desired_config = {
        "gather": {"floater": True, "floaterCollectWhenFull": False},
        "island": {"building": {"enabled": True, "collect": True}},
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
    projection = project_scheduling_config(desired_config, module_registry=registry)

    # 场景 1：三模块联合正常运行（按 P3 default_order 确定性执行）
    safety_ok = SafetyRuntime(ports=bundle.ports, account_id=acc_ok, epoch="ep-s6-combo-ok", sink=sink)
    out_ok, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety_ok,
        sink=sink,
        account_id=acc_ok,
        desired_config=desired_config,
        floater_scan_frames=2,
    )
    assert out_ok.status == "completed"
    ctx_ok, steps_ok = out_ok.result
    assert ctx_ok.executed_tasks == [
        "battle.trial:sweep",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
        "island.floater:scan",
    ]

    cards_ok = assembler.assemble_cards(ctx_ok)
    assert set(cards_ok.keys()) == {"资源", "试炼副本", "福利"}
    for card in cards_ok.values():
        assert "metrics" not in card["layout"]
        assert "alert" not in card["layout"]

    ev_descs = " | ".join(
        str(st.emitted_event.get("desc", "")) for st in steps_ok if st.emitted_event is not None
    )
    assert "打捞外海漂浮物" in ev_descs
    assert "挂机宝箱" in ev_descs
    assert "免费试炼扫荡 1 次" in ev_descs
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 场景 2：battle.trial:sweep 抛出可恢复视觉异常 -> 仅子任务局部降级并在「试炼副本」挂 alert，不触发全局安全熔断！
    store.begin_account_stop(acc_ok)
    store.complete_account_stop_sync(acc_ok)
    store.begin_account_start(acc_deg)
    await sink.activate_epoch(acc_deg, "ep-s6-combo-deg")

    inject_trial_fault["active"] = True
    bundle.clock.advance(20 * 60.0)
    safety_deg = SafetyRuntime(
        ports=bundle.ports, account_id=acc_deg, epoch="ep-s6-combo-deg", sink=sink
    )
    out_deg, sched_deg = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety_deg,
        sink=sink,
        account_id=acc_deg,
        desired_config=desired_config,
        floater_scan_frames=2,
    )
    assert out_deg.status == "completed"
    assert out_deg.breaker is None
    ctx_deg, _ = out_deg.result

    # 其余两模块照常完成，仅 battle.trial:sweep 被执行器捕获并局部降级为 SUSPENDED(degraded)
    assert "island.floater" in ctx_deg.executed_modules
    assert "welfare.daily" in ctx_deg.executed_modules
    assert sched_deg.get_task_view("battle.trial:sweep", now_ms=bundle.clock.now_ms()).state == TaskState.SUSPENDED
    assert sched_deg.get_task_view("battle.trial:sweep", now_ms=bundle.clock.now_ms()).reason == "degraded"
    assert safety_deg.degradation.is_task_degraded("battle.trial:sweep") is True
    assert safety_deg.degradation.is_task_degraded("welfare.daily:idle_chest") is False
    assert safety_deg.degradation.is_task_degraded("island.floater:scan") is False

    cards_deg = assembler.assemble_cards(ctx_deg)
    assert "alert" in cards_deg["试炼副本"]["layout"]
    assert cards_deg["试炼副本"]["layout"]["alert"]["type"] == "warning"
    assert "试炼扫荡按钮 OCR 视觉服务瞬时异常" in cards_deg["试炼副本"]["layout"]["alert"]["message"]
    assert "alert" not in cards_deg["福利"]["layout"]
    assert "alert" not in cards_deg["资源"]["layout"]

    # 同 epoch 下一轮：battle.trial:sweep 自动被局部降级门控直接跳过（不重新触发 OCR 异常）
    out_deg_r2, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety_deg,
        sink=sink,
        account_id=acc_deg,
        desired_config=desired_config,
        floater_scan_frames=2,
        scheduler=sched_deg,
    )
    assert out_deg_r2.status == "completed"
    ctx_deg_r2, _ = out_deg_r2.result
    assert "battle.trial:sweep" not in ctx_deg_r2.executed_tasks
    trial_view = sched_deg.get_task_view("battle.trial:sweep", now_ms=bundle.clock.now_ms())
    assert trial_view.state == TaskState.SUSPENDED
    assert trial_view.reason == "degraded"


@pytest.mark.asyncio
async def test_island_floater_stream_interrupt_cleans_up_stream_and_restarts_without_degrading(
    tmp_path: Path,
) -> None:
    """Slice 4B: 外海漂浮物 6 FPS 流中途遭遇人工输入退让时，必关流无泄漏、中断穿透重开且不误标为模块局部降级。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.safety_runtime import SafetyRuntimeConfig

    store, sink, acc_id, _, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-flt-yield")

    tpl_store = VisionTemplateStore()
    f_sea_hud = _make_sea_frame_with_floater(tpl_store, 470, 960)
    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[("sea_hud", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    injected = {"done": False}
    orig_next_stream = bundle.window.next_stream_frame

    def _interrupt_on_first_frame(timeout_s: float = 0.5):
        frame = orig_next_stream(timeout_s=timeout_s)
        if not injected["done"]:
            injected["done"] = True
            # 模拟人工移动鼠标：下一次中断检查触发 human_input -> OperationInterruptedError
            bundle.activity_monitor.trigger_human_input("user_moved_mouse_during_floater_scan")
        return frame

    bundle.window.next_stream_frame = _interrupt_on_first_frame  # type: ignore[method-assign]

    registry = ModuleRegistry([IslandFloaterModule()])
    cfg = {"gather": {"floater": True, "floaterCollectWhenFull": False}}
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=acc_id,
        epoch="ep-flt-yield",
        sink=sink,
        config=SafetyRuntimeConfig(
            foreground_idle_resume_s=1.0,
            wait_poll_step_s=0.25,
        ),
    )
    outcome, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
    )
    assert outcome.status == "restarted_and_completed"
    assert outcome.rounds_started >= 2
    assert bundle.window.is_streaming() is False
    assert bundle.window.stream_start_count == bundle.window.stream_stop_count
    assert safety.degradation.is_task_degraded("island.floater:scan") is False
    ctx_final, _ = outcome.result
    flt_final = ctx_final.get_module_output("island.floater")
    assert flt_final is not None
    assert flt_final.scanned is True
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_floater_lazy_samples_basic_materials_when_all_stage3_switches_off_and_short_circuits_when_full(
    tmp_path: Path,
) -> None:
    """阶段 3 三个主动补采开关均关闭且未采样 material_statuses 时，阶段 6 漂浮物按需只读懒加载共享水位并在 7 类全满仓时准确短路。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather.diving import IslandDivingModule
    from backend.engine.modules.island.gather.fishing import IslandFishingModule
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule

    store, sink, acc_full, acc_not_full, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_full)
    await sink.activate_epoch(acc_full, "ep-flt-lazy-full")

    tpl_store = VisionTemplateStore()
    f_sea_hud = _make_sea_frame_with_floater(tpl_store, 470, 960)
    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)

    bundle_full = build_offline_platform_ports(
        frames=[("sea_hud_full", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle_full.ocr.register(
        "sea_hud_full",
        "basic_materials_bar",
        [
            OcrLine("鱼: 500/500 已满仓", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    registry = ModuleRegistry(
        [
            IslandSalvageModule(),
            IslandFishingModule(),
            IslandDivingModule(),
            IslandFloaterModule(),
        ]
    )
    cfg_only_floater = {
        "gather": {
            "salvage": False,
            "fishing": False,
            "diving": False,
            "floater": True,
            "floaterCollectWhenFull": False,
        }
    }
    proj = project_scheduling_config(cfg_only_floater, module_registry=registry)
    safety_full = SafetyRuntime(
        ports=bundle_full.ports,
        account_id=acc_full,
        epoch="ep-flt-lazy-full",
        sink=sink,
    )
    out_full, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle_full,
        safety=safety_full,
        sink=sink,
        account_id=acc_full,
        desired_config=cfg_only_floater,
        floater_scan_frames=3,
    )
    assert out_full.status == "completed"
    ctx_full, _ = out_full.result
    # 三个主动补采任务全关，漂浮物按需懒加载 7 类水位后准确满仓短路
    full_statuses = get_basic_material_statuses(ctx_full)
    assert len(full_statuses) == 7
    assert all(st.is_full for st in full_statuses.values())
    assert tuple(ctx_full.get_output("island.gather:_scenes_entered") or ()) == ()
    flt_full_lazy = ctx_full.get_module_output("island.floater")
    assert flt_full_lazy is not None
    assert flt_full_lazy.scanned is False
    assert flt_full_lazy.skipped_reason == "warehouse_full"
    assert bundle_full.window.stream_start_count == 0
    assert len(bundle_full.raw_input.clicks) == 0

    # 未满仓场景：同样三主动开关全关，懒加载读到未满仓后正常开流打捞
    store.begin_account_stop(acc_full)
    store.complete_account_stop_sync(acc_full)
    store.begin_account_start(acc_not_full)
    await sink.activate_epoch(acc_not_full, "ep-flt-lazy-open")
    f_empty_sea_open = _make_clean_hud_frame(tpl_store)
    bundle_open = build_offline_platform_ports(
        frames=[
            ("sea_hud_open", f_empty_sea_open),
            ("sea_hud_entry", f_empty_sea_open),
            ("sea_hud_floater", f_sea_hud),
            ("sea_hud_after", f_empty_sea_open),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle_open.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine("鱼: 200/500", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )
    safety_open = SafetyRuntime(
        ports=bundle_open.ports,
        account_id=acc_not_full,
        epoch="ep-flt-lazy-open",
        sink=sink,
    )
    out_open, _ = await _run_flat_guarded_round(
        registry=registry,
        bundle=bundle_open,
        safety=safety_open,
        sink=sink,
        account_id=acc_not_full,
        desired_config=cfg_only_floater,
        floater_scan_frames=3,
    )
    assert out_open.status == "completed"
    ctx_open, _ = out_open.result
    open_statuses = get_basic_material_statuses(ctx_open)
    assert len(open_statuses) == 7
    assert not all(st.is_full for st in open_statuses.values())
    assert "island.floater" in ctx_open.executed_modules
    flt_open_lazy = ctx_open.get_module_output("island.floater")
    assert flt_open_lazy is not None
    assert flt_open_lazy.scanned is True
    assert flt_open_lazy.floaters_clicked >= 1
    assert bundle_open.window.stream_start_count == 1
    bundle_open.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_island_floater_solo_resource_card_includes_base_header_stats_and_dedups_in_full_registry(
    tmp_path: Path,
) -> None:
    """仅注册 IslandFloaterModule 单模块时，「资源」卡片完整包含战力/金币/钻石/收集器/漂浮物与 7 类基础原料网格，且全量组合零重复。"""
    from backend.engine.modules.island.floater import IslandFloaterModule
    from backend.engine.modules.island.gather.diving import IslandDivingModule
    from backend.engine.modules.island.gather.fishing import IslandFishingModule
    from backend.engine.modules.island.gather.salvage import IslandSalvageModule
    from backend.engine.pipeline_types import CollectorSnapshot, TopBarObservation

    store, sink, acc_id, _, _ = _create_test_accounts(tmp_path)
    store.begin_account_start(acc_id)
    await sink.activate_epoch(acc_id, "ep-flt-solo-card")

    tpl_store = VisionTemplateStore()
    f_sea_hud = _make_sea_frame_with_floater(tpl_store, 470, 960)
    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    bundle = build_offline_platform_ports(
        frames=[("sea_hud_solo", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle.ocr.register(
        "sea_hud_solo",
        "basic_materials_bar",
        [
            OcrLine("鱼: 200/500", 0.99),
            OcrLine("塑料: 500/500 已满仓", 0.99),
            OcrLine("木材: 500/500 已满仓", 0.99),
            OcrLine("碎布: 500/500 已满仓", 0.99),
            OcrLine("废金属: 500/500 已满仓", 0.99),
            OcrLine("玻璃: 500/500 已满仓", 0.99),
            OcrLine("海藻: 500/500 已满仓", 0.99),
        ],
    )

    solo_registry = ModuleRegistry([IslandFloaterModule()])
    cfg = {"gather": {"floater": True, "floaterCollectWhenFull": False}}
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=acc_id,
        epoch="ep-flt-solo-card",
        sink=sink,
    )
    out, _ = await _run_flat_guarded_round(
        registry=solo_registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=cfg,
        floater_scan_frames=3,
    )
    assert out.status == "completed"
    ctx, _ = out.result
    ctx.fact_store.set_fact(
        FACT_HUD_TOP_BAR,
        TopBarObservation(
            level=42,
            power_text="320万",
            gold_text="8.8万",
            diamond_text="1500",
        ),
        scope=FactScope.WAVE,
        producer_task_id="test.seed",
        observed_at_ms=ctx.now_ms(),
        day_key=ctx.day_key,
    )
    ctx.set_module_output("island.building:collector", CollectorSnapshot(claimed=True))

    solo_cards = CardAssembler(solo_registry, engine_type="wechat_vision").assemble_cards(ctx)
    assert set(solo_cards.keys()) == {"资源"}
    solo_layout = solo_cards["资源"]["layout"]
    solo_header_labels = [h["label"] for h in solo_layout["headerStats"]]
    assert solo_header_labels == ["战力", "金币", "钻石", "收集器", "漂浮物"]
    solo_header_map = {h["label"]: h["value"] for h in solo_layout["headerStats"]}
    assert solo_header_map["战力"] == "320万"
    assert solo_header_map["金币"] == "8.8万"
    assert solo_header_map["钻石"] == "1500"
    assert solo_header_map["收集器"] == "已收取"
    assert solo_header_map["漂浮物"].startswith("已打捞 ")
    solo_grid_ids = [item["id"] for item in solo_layout["grid"]["items"]]
    assert len(solo_grid_ids) == 7 and len(set(solo_grid_ids)) == 7

    # 与三主动补采全量组合装配时，headerStats 与 grid["items"] 均保持零重复
    full_registry = ModuleRegistry(
        [
            IslandSalvageModule(),
            IslandFishingModule(),
            IslandDivingModule(),
            IslandFloaterModule(),
        ]
    )
    full_cards = CardAssembler(full_registry, engine_type="wechat_vision").assemble_cards(ctx)
    full_layout = full_cards["资源"]["layout"]
    full_header_labels = [h["label"] for h in full_layout["headerStats"]]
    assert full_header_labels == ["战力", "金币", "钻石", "收集器", "拾荒", "钓鱼", "潜水", "漂浮物"]
    assert len(full_header_labels) == len(set(full_header_labels))
    full_grid_ids = [item["id"] for item in full_layout["grid"]["items"]]
    assert len(full_grid_ids) == 7 and len(set(full_grid_ids)) == 7
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
