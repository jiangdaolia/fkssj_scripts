"""阶段 6 独立低频玩法模块化迁移与编排器离线回放测试（Ticket #49）。

覆盖三个独立低频模块在 `CycleOrchestrator` + `ModuleRegistry` + `CardAssembler` 公共接缝下的：
1. `battle.trial`：三大免费试炼零钻石扫荡、日清落盘跳过、跨日重置、自包含坐标零黑名单与「试炼副本」卡片投影；
2. `welfare.daily`：主界面挂机宝箱、训练营/冶炼厂双设施经验气泡（5h±20% 冷却）、每日 20:00 晚间任务与四态兑换码核销及「福利」卡片投影；
3. `island.floater`：`capability_id="island.gather"` 共享父能力键、7 行满仓短路协同、15 分钟冷却 6 FPS 短扫与「资源」卡片投影；
4. 三模块联合编排、单模块可恢复视觉异常局部降级隔离（不触发全局安全熔断）与中断流清理穿透。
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
    CycleOrchestrator,
    ModuleRegistry,
    StageSlot,
)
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
    t0_ms = _shanghai_ms(2025, 12, 13, 19, 30)

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    hero_sweeps_seen = {"n": 0}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "trial_heroExp_sweep_btn":
            if hero_sweeps_seen["n"] == 0:
                hero_sweeps_seen["n"] += 1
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
    assert trial_mod.descriptor.stage_slots == (StageSlot.PERIPHERAL,)

    registry = ModuleRegistry([trial_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-trial-1", sink=sink)

    # Round 0: 配置关闭时通过 should_run 跳过、零点击、卡片呈现跳过原因
    cfg_off = {"battle": {"trial": {"enabled": False}}}
    orch_off = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg_off, module_registry=registry),
    )
    out_off = await orch_off.run_guarded_cycle(desired_config=cfg_off)
    assert out_off.status == "completed"
    ctx_off: CycleContext = out_off.result
    assert "battle.trial" in ctx_off.skipped_modules
    assert len(bundle.raw_input.clicks) == 0
    cards_off = assembler.assemble_cards(ctx_off)
    assert set(cards_off.keys()) == {"试炼副本"}
    assert ctx_off.skipped_modules["battle.trial"] in cards_off["试炼副本"]["latest"]["title"]
    assert assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_off) is None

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
    orch_on = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg_on, module_registry=registry),
    )
    out_r1 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r1.status == "completed"
    ctx_r1: CycleContext = out_r1.result
    assert "battle.trial" in ctx_r1.executed_modules
    trial_res_r1 = ctx_r1.get_module_output("battle.trial")
    assert trial_res_r1 is not None
    assert trial_res_r1.total_sweeps_done == 1
    assert trial_res_r1.all_exhausted is True
    by_key = {e.trial_key: e for e in trial_res_r1.entries}
    assert by_key["heroExp"].sweeps_done == 1 and by_key["heroExp"].diamond_trap_detected is True
    assert by_key["forge"].sweeps_done == 0 and by_key["forge"].diamond_trap_detected is True
    assert by_key["petExp"].sweeps_done == 0 and by_key["petExp"].exhausted is True

    # 验证「试炼副本」卡片与 stage6 聚合事件
    cards_r1 = assembler.assemble_cards(ctx_r1)
    trial_card = cards_r1["试炼副本"]
    assert "metrics" not in trial_card["layout"]
    assert trial_card["layout"]["headerStats"][0]["value"] == "1 次"
    assert trial_card["layout"]["headerStats"][1]["value"] == "今日已清"
    assert len(trial_card["layout"]["grid"]["items"]) == 3
    ev_r1 = assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_r1)
    assert ev_r1 is not None
    assert ev_r1["module"] == "试炼副本"
    assert "免费试炼扫荡 1 次" in ev_r1["desc"]

    # Round 2: 同日再跑 -> 台账已全部耗尽，should_run 门控直接跳过（零新增点击），卡片投影跳过原因
    clicks_after_r1 = len(bundle.raw_input.clicks)
    bundle.clock.advance(30 * 60.0)
    out_r2 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r2.status == "completed"
    ctx_r2: CycleContext = out_r2.result
    assert "battle.trial" in ctx_r2.skipped_modules
    assert len(bundle.raw_input.clicks) == clicks_after_r1
    cards_r2 = assembler.assemble_cards(ctx_r2)
    assert ctx_r2.skipped_modules["battle.trial"] in cards_r2["试炼副本"]["latest"]["title"]
    assert assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_r2) is None

    # Round 3: 跨 Asia/Shanghai 自然日重置 -> 重新执行并扫荡 1 次
    bundle.clock.advance(6 * 3600.0)  # 2025-12-14 02:00
    hero_sweeps_seen["n"] = 0
    out_r3 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r3.status == "completed"
    ctx_r3: CycleContext = out_r3.result
    assert ctx_r3.day_key == "2025-12-14"
    assert "battle.trial" in ctx_r3.executed_modules
    assert ctx_r3.get_module_output("battle.trial").total_sweeps_done == 1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_welfare_daily_module_idle_chest_facility_bubbles_evening_20h_and_card_projection(
    tmp_path: Path,
) -> None:
    """Slice 2A: welfare.daily 覆盖挂机宝箱、训练营/冶炼厂双设施气泡(5h±20%)、20:00 晚间任务、门控跳过与「福利」卡片投影。"""
    from backend.engine.modules.welfare.daily import (
        ACTIVITY_CHEST_CLICK_PTS,
        BASE_BOTTOM_TAB_PT,
        CONGRATS_DISMISS_PT,
        DAILY_TASK_TAB_PT,
        FACILITY_BUBBLE_FALLBACK_PT,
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
        FACILITY_BUBBLE_FALLBACK_PT,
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
    f_hangup = _make_clean_hud_frame(tpl_store, extra_anchors=("hangup_close_x",))

    t_1930_ms = _shanghai_ms(2025, 12, 13, 19, 30)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_1930_ms,
        repeat_last=True,
    )

    in_hangup = {"open": False}
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        if in_hangup["open"]:
            return type(base)(
                frame_bgr=f_hangup.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_hangup",
                geometry=base.geometry,
                sidebar_expanded=base.sidebar_expanded,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]

    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "idle_chest:open_modal" in label:
            in_hangup["open"] = True
        elif "idle_chest:close_modal" in label or "idle_chest:return_base" in label:
            in_hangup["open"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            return [OcrLine("挂机时间: 05:30:00", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            return [OcrLine("任务1 领取", 0.99), OcrLine("任务2 前往", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 领取", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    welfare_mod = WelfareDailyModule()
    assert welfare_mod.descriptor.module_id == "welfare.daily"
    assert welfare_mod.descriptor.target_card == "福利"
    assert welfare_mod.descriptor.stage_slots == (StageSlot.PERIPHERAL,)

    registry = ModuleRegistry([welfare_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-welfare-1", sink=sink)

    # Round 0: 开关全关 -> should_run 跳过、零点击、卡片呈现跳过原因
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
    orch_off = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg_off, module_registry=registry),
    )
    out_off = await orch_off.run_guarded_cycle(desired_config=cfg_off)
    assert out_off.status == "completed"
    ctx_off: CycleContext = out_off.result
    assert "welfare.daily" in ctx_off.skipped_modules
    assert len(bundle.raw_input.clicks) == 0
    cards_off = assembler.assemble_cards(ctx_off)
    assert ctx_off.skipped_modules["welfare.daily"] in cards_off["福利"]["latest"]["title"]

    # Round 1 @ 19:30: 挂机宝箱 & 双设施气泡首次收取写入 5h±20% 冷却；晚间任务 <20:00 跳过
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
    orch_on = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg_on, module_registry=registry),
    )
    out_r1 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r1.status == "completed"
    ctx_r1: CycleContext = out_r1.result
    res_r1 = ctx_r1.get_module_output("welfare.daily")
    assert res_r1 is not None
    assert res_r1.idle_chest.claimed is True
    assert res_r1.facility_bubbles.claimed is True
    assert res_r1.evening_tasks.claimed is False
    assert res_r1.evening_tasks.skipped_reason == "before_evening_window"

    rt = store.get_real_engine_runtime_state(acc_id)
    idle_delta = rt["idleChestNextDueAt"] - rt["idleChestLastClaimedAt"]
    train_delta = rt["trainingBubbleNextDueAt"] - rt["trainingBubbleLastClaimedAt"]
    assert 4 * 3600 * 1000 <= idle_delta <= 6 * 3600 * 1000
    assert 4 * 3600 * 1000 <= train_delta <= 6 * 3600 * 1000

    cards_r1 = assembler.assemble_cards(ctx_r1)
    assert cards_r1["福利"]["layout"]["overview"]["kind"] == "welfare"
    assert cards_r1["福利"]["layout"]["overview"]["todayTotals"]["count"] >= 2
    ev_r1 = assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_r1)
    assert ev_r1 is not None and ev_r1["module"] == "福利"

    # Round 2 @ 20:05: 挂机宝箱 & 双设施气泡冷却跳过；晚间任务到点领取（过滤「前往」）
    bundle.clock.advance(35 * 60.0)
    out_r2 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r2.status == "completed"
    ctx_r2: CycleContext = out_r2.result
    res_r2 = ctx_r2.get_module_output("welfare.daily")
    assert res_r2.idle_chest.claimed is False and res_r2.idle_chest.skipped_reason == "cooldown_active"
    assert res_r2.facility_bubbles.claimed is False and res_r2.facility_bubbles.skipped_reason == "cooldown_active"
    assert res_r2.evening_tasks.claimed is True
    assert res_r2.evening_tasks.daily_tasks_claimed == 1
    assert res_r2.evening_tasks.activity_chests_claimed == 1
    assert res_r2.evening_tasks.growth_tasks_claimed == 1

    # Round 3 @ 21:00: 同日全冷却/已领 -> should_run 门控直接跳过、零新增点击
    clicks_after_r2 = len(bundle.raw_input.clicks)
    bundle.clock.advance(55 * 60.0)
    out_r3 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r3.status == "completed"
    ctx_r3: CycleContext = out_r3.result
    assert "welfare.daily" in ctx_r3.skipped_modules
    assert len(bundle.raw_input.clicks) == clicks_after_r2
    cards_r3 = assembler.assemble_cards(ctx_r3)
    assert ctx_r3.skipped_modules["welfare.daily"] in cards_r3["福利"]["latest"]["title"]

    # Round 4 跨日 @ 2025-12-14 03:30: 冷却到期且跨日重置
    bundle.clock.advance(6.5 * 3600.0)
    out_r4 = await orch_on.run_guarded_cycle(desired_config=cfg_on)
    assert out_r4.status == "completed"
    ctx_r4: CycleContext = out_r4.result
    res_r4 = ctx_r4.get_module_output("welfare.daily")
    assert ctx_r4.day_key == "2025-12-14"
    assert res_r4.idle_chest.claimed is True
    assert res_r4.facility_bubbles.claimed is True
    assert res_r4.evening_tasks.claimed is False
    assert res_r4.evening_tasks.skipped_reason == "before_evening_window"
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
    t0_ms = _shanghai_ms(2025, 12, 13, 15, 0)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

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
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=real1,
        projection=project_scheduling_config(cfg, module_registry=registry),
    )

    # Round 1: 四态全覆盖 + 全局过期真实域熔断（零污染 mock 域）
    out_r1 = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_r1.status == "completed"
    ctx_r1: CycleContext = out_r1.result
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

    # Round 2: 自动重试上次 failed 的 CODE_FLAKY 并成功转 redeemed
    out_r2 = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_r2.status == "completed"
    ctx_r2: CycleContext = out_r2.result
    res_r2 = ctx_r2.get_module_output("welfare.daily")
    assert res_r2.redeem_codes.attempted_count == 1
    assert res_r2.redeem_codes.attempts[0].code == "CODE_FLAKY"
    assert res_r2.redeem_codes.attempts[0].status == "redeemed"

    # Round 3: 全部码核销完毕 -> should_run 门控直接跳过（零新增点击）
    clicks_after_r2 = len(bundle.raw_input.clicks)
    out_r3 = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_r3.status == "completed"
    ctx_r3: CycleContext = out_r3.result
    assert "welfare.daily" in ctx_r3.skipped_modules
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
    assert floater_mod.descriptor.stage_slots == (StageSlot.PERIPHERAL,)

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
        frames=[("sea_1", f_sea)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    # 协同测试桩：模拟阶段 3 写入 7 行基础原料满仓状态，验证与 StageSlot.PERIPHERAL 的短路联动
    full_state = {"is_full": True}

    class _FakeStage3WarehouseStub(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="test.warehouse_stub",
            capability_id="",
            domain="island",
            target_card="",
            stage_slots=(StageSlot.GATHER,),
            priority=10,
        )

        async def run(self, ctx: CycleContext) -> None:
            raw_names = ("鱼", "木材", "塑料", "碎布", "废金属", "玻璃", "海藻")
            ctx.material_statuses = {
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
            ctx.all_raw_full = full_state["is_full"]

    registry = ModuleRegistry([_FakeStage3WarehouseStub(), floater_mod])
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-floater-1", sink=sink)

    cfg = {"gather": {"floater": True, "floaterCollectWhenFull": False}}
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg, module_registry=registry),
        floater_scan_frames=3,
    )

    # Round 1: 7 行满仓且 floaterCollectWhenFull=False -> should_run 短路、不开流、零点击
    out_full = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_full.status == "completed"
    ctx_full: CycleContext = out_full.result
    assert "island.floater" in ctx_full.skipped_modules
    assert ctx_full.floater_result is not None
    assert ctx_full.floater_result.scanned is False
    assert ctx_full.floater_result.skipped_reason == "warehouse_full"
    assert bundle.window.stream_start_count == 0
    cards_full = assembler.assemble_cards(ctx_full)
    assert set(cards_full.keys()) == {"资源"}
    assert ctx_full.skipped_modules["island.floater"] in cards_full["资源"]["latest"]["title"]

    # Round 2: 未满仓首次运行 -> 开启 6 FPS SCStream 打捞漂浮物，退出必关流并落盘 15 分钟冷却
    full_state["is_full"] = False
    bundle.window._cursor = 0
    out_scan = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_scan.status == "completed"
    ctx_scan: CycleContext = out_scan.result
    assert "island.floater" in ctx_scan.executed_modules
    assert ctx_scan.floater_result is not None
    assert ctx_scan.floater_result.scanned is True
    assert ctx_scan.floater_result.floaters_detected >= 1
    assert ctx_scan.floater_result.floaters_clicked >= 1
    assert bundle.window.stream_start_count == 1
    assert bundle.window.stream_stop_count == 1
    assert bundle.window.is_streaming() is False
    assert bundle.window.stream_fps == pytest.approx(6.0)

    rt = store.get_real_engine_runtime_state(acc_id)
    assert rt["floaterLastScannedAt"] is not None
    assert rt["floaterNextDueAt"] - rt["floaterLastScannedAt"] == 15 * 60 * 1000

    cards_scan = assembler.assemble_cards(ctx_scan)
    assert "metrics" not in cards_scan["资源"]["layout"]
    ev_scan = assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_scan)
    assert ev_scan is not None
    assert ev_scan["module"] == "资源"
    assert "打捞外海漂浮物" in ev_scan["desc"]

    # Round 3: 仅推进 10 分钟 (< 15 分钟) -> 冷却跳过、不开流
    bundle.clock.advance(10 * 60.0)
    out_cd = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_cd.status == "completed"
    ctx_cd: CycleContext = out_cd.result
    assert "island.floater" in ctx_cd.skipped_modules
    assert ctx_cd.floater_result is not None
    assert ctx_cd.floater_result.skipped_reason == "cooldown_active"
    assert bundle.window.stream_start_count == 1

    # Round 4: 再推进 6 分钟 (共 16 分钟 >= 15 分钟) -> 冷却到期重扫
    bundle.clock.advance(6 * 60.0)
    out_again = await orch.run_guarded_cycle(desired_config=cfg)
    assert out_again.status == "completed"
    ctx_again: CycleContext = out_again.result
    assert ctx_again.floater_result is not None
    assert ctx_again.floater_result.scanned is True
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
    f_hangup = _make_clean_hud_frame(tpl_store, extra_anchors=("hangup_close_x",))

    t_2015_ms = _shanghai_ms(2025, 12, 13, 20, 15)
    bundle = build_offline_platform_ports(
        frames=[("sea_hud", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2015_ms,
        repeat_last=True,
    )

    in_hangup = {"open": False}
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        if in_hangup["open"]:
            return type(base)(
                frame_bgr=f_hangup.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"{base.frame_id}_hangup",
                geometry=base.geometry,
                sidebar_expanded=base.sidebar_expanded,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "idle_chest:open_modal" in label:
            in_hangup["open"] = True
        elif "idle_chest:close_modal" in label or "idle_chest:return_base" in label:
            in_hangup["open"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    hero_calls = {"n": 0}
    inject_trial_fault = {"active": False}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            return [OcrLine("挂机时间: 05:10:00", 0.99)]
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
        if roi_name.startswith("trial_") and inject_trial_fault["active"]:
            raise RuntimeError("试炼扫荡按钮 OCR 视觉服务瞬时异常")
        if roi_name == "trial_heroExp_sweep_btn":
            hero_calls["n"] += 1
            if hero_calls["n"] == 1:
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

    # 场景 1：三模块联合正常运行
    safety_ok = SafetyRuntime(ports=bundle.ports, account_id=acc_ok, epoch="ep-s6-combo-ok", sink=sink)
    orch_ok = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety_ok,
        sink=sink,
        account_id=acc_ok,
        projection=projection,
        floater_scan_frames=2,
    )
    out_ok = await orch_ok.run_guarded_cycle(desired_config=desired_config)
    assert out_ok.status == "completed"
    ctx_ok: CycleContext = out_ok.result
    assert ctx_ok.executed_modules == ["island.floater", "welfare.daily", "battle.trial"]

    cards_ok = assembler.assemble_cards(ctx_ok)
    assert set(cards_ok.keys()) == {"资源", "试炼副本", "福利"}
    for card in cards_ok.values():
        assert "metrics" not in card["layout"]
        assert "alert" not in card["layout"]

    ev_ok = assembler.build_stage_event(StageSlot.PERIPHERAL, ctx_ok)
    assert ev_ok is not None
    assert ev_ok["module"] == "福利"
    assert "打捞外海漂浮物" in ev_ok["desc"]
    assert "收取挂机宝箱" in ev_ok["desc"]
    assert "免费试炼扫荡 1 次" in ev_ok["desc"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 场景 2：battle.trial 抛出可恢复视觉异常 -> 仅降级自身并在「试炼副本」挂 alert，不触发全局安全熔断！
    store.begin_account_stop(acc_ok)
    store.complete_account_stop_sync(acc_ok)
    store.begin_account_start(acc_deg)
    await sink.activate_epoch(acc_deg, "ep-s6-combo-deg")

    inject_trial_fault["active"] = True
    bundle.clock.advance(20 * 60.0)
    safety_deg = SafetyRuntime(
        ports=bundle.ports, account_id=acc_deg, epoch="ep-s6-combo-deg", sink=sink
    )
    orch_deg = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety_deg,
        sink=sink,
        account_id=acc_deg,
        projection=projection,
        floater_scan_frames=2,
    )
    out_deg = await orch_deg.run_guarded_cycle(desired_config=desired_config)
    assert out_deg.status == "completed"
    assert out_deg.breaker is None
    ctx_deg: CycleContext = out_deg.result

    # 其余两模块照常完成，仅 battle.trial 被局部降级
    assert "island.floater" in ctx_deg.executed_modules
    assert "welfare.daily" in ctx_deg.executed_modules
    assert "battle.trial" not in ctx_deg.executed_modules
    assert safety_deg.degradation.is_module_degraded("battle.trial") is True
    assert safety_deg.degradation.is_module_degraded("welfare.daily") is False
    assert safety_deg.degradation.is_module_degraded("island.floater") is False

    cards_deg = assembler.assemble_cards(ctx_deg)
    assert "alert" in cards_deg["试炼副本"]["layout"]
    assert cards_deg["试炼副本"]["layout"]["alert"]["type"] == "warning"
    assert "试炼扫荡按钮 OCR 视觉服务瞬时异常" in cards_deg["试炼副本"]["layout"]["alert"]["message"]
    assert "alert" not in cards_deg["福利"]["layout"]
    assert "alert" not in cards_deg["资源"]["layout"]

    # 同 epoch 下一轮：battle.trial 自动被局部降级门控直接跳过（不重新触发 OCR 异常）
    out_deg_r2 = await orch_deg.run_guarded_cycle(desired_config=desired_config)
    assert out_deg_r2.status == "completed"
    ctx_deg_r2: CycleContext = out_deg_r2.result
    assert ctx_deg_r2.skipped_modules.get("battle.trial") == "当前会话已局部降级跳过"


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
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg, module_registry=registry),
        floater_scan_frames=3,
    )

    outcome = await orch.run_guarded_cycle(desired_config=cfg)
    assert outcome.status == "restarted_and_completed"
    assert outcome.rounds_started >= 2
    assert bundle.window.is_streaming() is False
    assert bundle.window.stream_start_count == bundle.window.stream_stop_count
    assert safety.degradation.is_module_degraded("island.floater") is False
    ctx_final: CycleContext = outcome.result
    assert ctx_final.floater_result is not None
    assert ctx_final.floater_result.scanned is True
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
    orch_full = CycleOrchestrator(
        registry=registry,
        ports=bundle_full.ports,
        safety=safety_full,
        sink=sink,
        account_id=acc_full,
        projection=proj,
        floater_scan_frames=3,
    )

    out_full = await orch_full.run_guarded_cycle(desired_config=cfg_only_floater)
    assert out_full.status == "completed"
    ctx_full: CycleContext = out_full.result
    # 阶段 3 全部因 switch_disabled 跳过，阶段 6 漂浮物按需懒加载 7 类水位后准确满仓短路
    assert ctx_full.material_statuses_sampled is True
    assert ctx_full.all_raw_full is True
    assert ctx_full.gather_scenes_entered == ()
    assert "island.floater" in ctx_full.skipped_modules
    assert ctx_full.floater_result is not None
    assert ctx_full.floater_result.scanned is False
    assert ctx_full.floater_result.skipped_reason == "warehouse_full"
    assert bundle_full.window.stream_start_count == 0
    assert len(bundle_full.raw_input.clicks) == 0

    # 未满仓场景：同样三主动开关全关，懒加载读到未满仓后正常开流打捞
    store.begin_account_stop(acc_full)
    store.complete_account_stop_sync(acc_full)
    store.begin_account_start(acc_not_full)
    await sink.activate_epoch(acc_not_full, "ep-flt-lazy-open")
    bundle_open = build_offline_platform_ports(
        frames=[("sea_hud_open", f_sea_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    bundle_open.ocr.register(
        "sea_hud_open",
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
    orch_open = CycleOrchestrator(
        registry=registry,
        ports=bundle_open.ports,
        safety=safety_open,
        sink=sink,
        account_id=acc_not_full,
        projection=proj,
        floater_scan_frames=3,
    )
    out_open = await orch_open.run_guarded_cycle(desired_config=cfg_only_floater)
    assert out_open.status == "completed"
    ctx_open: CycleContext = out_open.result
    assert ctx_open.material_statuses_sampled is True
    assert ctx_open.all_raw_full is False
    assert "island.floater" in ctx_open.executed_modules
    assert ctx_open.floater_result is not None
    assert ctx_open.floater_result.scanned is True
    assert ctx_open.floater_result.floaters_clicked >= 1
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
    orch = CycleOrchestrator(
        registry=solo_registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        projection=project_scheduling_config(cfg, module_registry=solo_registry),
        floater_scan_frames=3,
    )

    out = await orch.run_guarded_cycle(desired_config=cfg)
    assert out.status == "completed"
    ctx: CycleContext = out.result
    ctx.top_bar = TopBarObservation(
        level=42,
        power_text="320万",
        gold_text="8.8万",
        diamond_text="1500",
    )
    ctx.collector = CollectorSnapshot(claimed=True)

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
