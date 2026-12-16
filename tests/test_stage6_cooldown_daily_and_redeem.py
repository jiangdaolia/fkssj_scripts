"""公共接缝测试（Ticket #38 Slice 4）：阶段 6 分层冷却（漂浮物 15m/满仓、挂机/双设施 5h±20%、免费试炼零钻石日清、20:00任务）与四态兑换码真实域熔断隔离。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
    SharedResourceLedger,
    TaskScheduler,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.battle.trial import BattleTrialModule
from backend.engine.modules.island.building import IslandBuildingModule
from backend.engine.modules.island.floater import IslandFloaterModule
from backend.engine.modules.welfare.daily import WelfareDailyModule
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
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


def _make_sea_frame_with_floater(cx: int = 470, cy: int = 960) -> np.ndarray:
    """合成标准 894×1674 蓝海背景并在 open_sea 安全多边形内绘制带黑描边、异色本体与白波纹环的真实漂浮物。"""
    # HSV≈(106, 150, 198) 对应纯蓝海水 BGR
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    # 白色同心椭圆水波纹外环（高 V、低 S）
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    # 卡通黑描边 + 暖橙红色漂浮易拉罐本体（高饱和异色）
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


def _make_clean_sea_frame(store: VisionTemplateStore, *, with_floater: bool = False, cx: int = 470, cy: int = 960) -> np.ndarray:
    """合成带干净 HUD 四锚点的标准 894×1674 蓝海背景，可选在 open_sea 安全带绘制真实漂浮物。"""
    if with_floater:
        frame = _make_sea_frame_with_floater(cx, cy)
    else:
        sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
        frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _full_material_statuses() -> dict:
    from backend.engine.pipeline_types import BasicMaterialStatus

    scene_map = {
        "鱼": "钓鱼",
        "塑料": "拾荒",
        "木材": "拾荒",
        "碎布": "拾荒",
        "废金属": "潜水",
        "玻璃": "潜水",
        "海藻": "潜水",
    }
    return {
        mat: BasicMaterialStatus(material=mat, scene=scene, owned=50, cap=50, is_full=True)
        for mat, scene in scene_map.items()
    }


def _create_accounts_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int, int, int]:
    """创建 2 个真实引擎角色 + 1 个模拟引擎角色用于验证兑换码双域隔离与全局过期熔断。"""
    store = StateStore(tmp_path / "stage6.db")
    acc_real_1 = store.create_account(
        nickname="真实一号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-s6-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={"welfare": {"redeemCode": True}},
        default_card_prefs={},
    )
    acc_real_2 = store.create_account(
        nickname="真实二号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-s6-2",
        sort_order=2,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={"welfare": {"redeemCode": True}},
        default_card_prefs={},
    )
    acc_mock = store.create_account(
        nickname="模拟一号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="mock-s6-1",
        sort_order=3,
        engine_binding={"engineType": "mock"},
        default_desired_config={"welfare": {"redeemCode": True}},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc_real_1["id"]), int(acc_real_2["id"]), int(acc_mock["id"])


async def _run_modular_stage6(
    *,
    bundle,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict,
    all_raw_full: bool = False,
    floater_scan_frames: int = 12,
) -> CycleContext:
    registry = ModuleRegistry(
        [
            IslandFloaterModule(),
            WelfareDailyModule(),
            IslandBuildingModule(),
            BattleTrialModule(),
        ]
    )
    projection = project_scheduling_config(desired_config, module_registry=registry)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=desired_config,
        degradation=safety.degradation,
    )
    scheduler = TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=bundle.ports.clock.now_ms,
    )
    if all_raw_full:
        from backend.engine.core.contracts import FactScope
        from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS

        scheduler.fact_store.set_fact(
            FACT_HUD_BASIC_MATERIALS,
            _full_material_statuses(),
            scope=FactScope.WAVE,
            observed_at_ms=bundle.clock.now_ms(),
            day_key=format_shanghai_day(bundle.clock.now_ms()),
            producer_task_id="test.stage6_hud_baseline",
        )
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=desired_config,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        floater_scan_frames=floater_scan_frames,
        registered_module_ids=frozenset(registry.module_ids),
    )
    ctx.ledger = ledger
    await ctx.hydrate_persisted_state()
    await scheduler.hydrate(ctx)
    await scheduler.drain_until_quiescent(ctx)
    return ctx


@pytest.mark.asyncio
async def test_stage6_floaters_6fps_stream_15min_cooldown_and_full_warehouse_skip(
    tmp_path: Path,
) -> None:
    """外海漂浮物：未满仓开启 6 FPS SCStream + FloaterDetector 波纹复核打捞，15 分钟内冷却跳过，满仓跳过。"""

    store, sink, acc_id, _, _ = _create_accounts_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_sea = _make_clean_sea_frame(tpl_store, with_floater=True, cx=470, cy=960)
    f_empty_sea = _make_clean_sea_frame(tpl_store, with_floater=False)

    t0_ms = _shanghai_ms(2025, 12, 13, 14, 0)
    bundle = build_offline_platform_ports(
        frames=[
            ("hud_scan_entry", f_empty_sea),
            ("sea_1", f_sea),
            ("sea_2", f_empty_sea),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )

    desired_config = {
        "gather": {"floater": True, "floaterCollectWhenFull": False},
        "island": {"building": {"enabled": False, "collect": False}},
        "battle": {"stage": {"afk": {"enabled": False}}, "trial": {"enabled": False}},
        "welfare": {"dailyTask": False, "mainTask": False, "otherRewards": False, "redeemCode": False},
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s6-flt", sink=sink)

    # 1. 满仓时（all_raw_full=True）且 floaterCollectWhenFull=False -> 资格评估 finished_cycle，不开流、零点击
    ctx_full = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
        all_raw_full=True,
        floater_scan_frames=3,
    )
    assert "island.floater:scan" not in ctx_full.executed_tasks
    assert bundle.window.stream_start_count == 0

    # 2. 未满仓首次运行 -> 开启 6 FPS SCStream，检测到安全带漂浮物并点击，退出时关闭流并落盘 15 分钟冷却
    ctx_scan = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
        all_raw_full=False,
        floater_scan_frames=3,
    )
    floater_res = ctx_scan.get_module_output("island.floater")
    assert floater_res is not None
    assert floater_res.scanned is True
    assert floater_res.floaters_detected >= 1
    assert floater_res.floaters_clicked >= 1
    assert bundle.window.stream_start_count == 1
    assert bundle.window.stream_stop_count == 1
    assert bundle.window.is_streaming() is False
    assert bundle.window.stream_fps == pytest.approx(6.0)

    rt = store.get_real_engine_runtime_state(acc_id)
    assert rt["floaterLastScannedAt"] is not None
    assert rt["floaterNextDueAt"] - rt["floaterLastScannedAt"] == 15 * 60 * 1000

    # 3. 仅推进 10 分钟 (< 15 分钟) -> 冷却命中跳过
    bundle.clock.advance(10 * 60.0)
    ctx_cd = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
        all_raw_full=False,
        floater_scan_frames=3,
    )
    assert "island.floater:scan" not in ctx_cd.executed_tasks
    assert bundle.window.stream_start_count == 1

    # 4. 再推进 6 分钟（总计 16 分钟 >= 15 分钟）-> 冷却到期重新开流扫描
    bundle.clock.advance(6 * 60.0)
    ctx_again = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
        all_raw_full=False,
        floater_scan_frames=2,
    )
    floater_again = ctx_again.get_module_output("island.floater")
    assert floater_again is not None
    assert floater_again.scanned is True
    assert bundle.window.stream_start_count == 2
    assert bundle.window.stream_stop_count == 2
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage6_idle_chest_facility_bubbles_5h_cooldown_free_trials_zero_diamond_and_evening_20h_reset(
    tmp_path: Path,
) -> None:
    """验证 5h±20% 挂机宝箱/双设施气泡冷却、三本试炼零钻石守卫与同日跳过、20:00 晚间任务门控与跨日 Asia/Shanghai 重置。"""

    store, sink, acc_id, _, _ = _create_accounts_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_hud = np.full((REF_WIN_H, REF_WIN_W, 3), (90, 100, 110), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(f_hud, tpl_store, name)
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 76), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_trial_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 56, 78), dtype=np.uint8)
    _paste_anchor(f_trial_panel, tpl_store, "red_back_btn")
    f_evening_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 66, 82), dtype=np.uint8)
    _paste_anchor(f_evening_panel, tpl_store, "red_back_btn")

    # 初始时刻：2025-12-13 20:30 Asia/Shanghai（21:00 之前！）
    t_2030_ms = _shanghai_ms(2025, 12, 13, 20, 30)
    bundle = build_offline_platform_ports(
        frames=[("base", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t_2030_ms,
        repeat_last=True,
    )

    ui_s6: dict[str, Any] = {
        "screen": "hud",
        "idle_claimed": False,
        "hero_sweeps": 0,
        "act_claimed": False,
        "daily_claimed": False,
        "growth_claimed": False,
    }
    orig_cap_s6 = bundle.window.capture_frame
    orig_clk_s6 = bundle.raw_input.click

    def _cap_s6():
        base = orig_cap_s6()
        sc = ui_s6["screen"]
        img_map = {
            "hud": f_hud,
            "hangup": f_hangup,
            "congrats": f_congrats,
            "trial_panel": f_trial_panel,
            "evening_panel": f_evening_panel,
        }
        return type(base)(
            frame_bgr=img_map[sc].copy(),
            timestamp_s=base.timestamp_s,
            frame_id=f"{base.frame_id}_{sc}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk_s6(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk_s6(x, y, safe_radius_px=safe_radius_px, label=label)
        if "idle_chest:open_modal" in label:
            ui_s6["idle_claimed"] = False
            ui_s6["screen"] = "hangup"
        elif label == "stage6:idle_chest:claim_reward":
            ui_s6["idle_claimed"] = True
            ui_s6["screen"] = "congrats"
        elif label == "stage6:idle_chest:dismiss_congrats":
            ui_s6["screen"] = "hangup"
        elif "idle_chest:close_modal" in label or "idle_chest:exit" in label:
            ui_s6["screen"] = "hud"
        elif label == "stage6:trials:open_trial_drawer":
            ui_s6["screen"] = "trial_panel"
        elif "stage6:trials:free_sweep_" in label:
            ui_s6["hero_sweeps"] += 1
            ui_s6["screen"] = "congrats"
        elif "stage6:trials:dismiss_congrats_" in label:
            ui_s6["screen"] = "trial_panel"
        elif "stage6:trials:exit" in label:
            ui_s6["screen"] = "hud"
        elif label in ("stage6:tasks:open_clipboard", "stage6:tasks:daily_tab", "stage6:tasks:growth_tab"):
            ui_s6["screen"] = "evening_panel"
        elif "stage6:tasks:claim_chest_" in label:
            ui_s6["act_claimed"] = True
            ui_s6["screen"] = "congrats"
        elif "stage6:tasks:chest_congrats_" in label:
            ui_s6["screen"] = "evening_panel"
        elif "stage6:tasks:claim_daily_" in label:
            ui_s6["daily_claimed"] = True
        elif "stage6:tasks:claim_growth_" in label:
            ui_s6["growth_claimed"] = True
        elif "stage6:tasks:exit" in label:
            ui_s6["screen"] = "hud"

    bundle.window.capture_frame = _cap_s6  # type: ignore[method-assign]
    bundle.raw_input.click = _clk_s6  # type: ignore[method-assign]

    # 模拟三本试炼状态：heroExp 剩 1 次免费后变 💎 50 陷阱；forge 初始即 💎 50；petExp 初始即 📺 免费广告陷阱
    facility_bubble_clicks_baseline = {"count": 0}

    def _ocr_resolver(roi_bgr, frame_id, roi_name, roi_bbox):
        if roi_name == "idle_chest_modal":
            if ui_s6["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:30:00 领取奖励", 0.99)]
        if roi_name in ("idle_chest_congrats", "trial_congrats_overlay") and ui_s6["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "training_smelter_bubble":
            cur_claims = sum(
                1 for c in bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:claim"
            )
            if cur_claims > facility_bubble_clicks_baseline["count"]:
                return []
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            if ui_s6["hero_sweeps"] == 0:
                return [OcrLine("免费扫荡 剩余免费: 1", 0.99)]
            return [OcrLine("扫荡 💎 50 剩余次数: 2", 0.99)]
        if roi_name == "trial_forge_sweep_btn":
            return [OcrLine("扫荡 💎 50 剩余次数: 2", 0.99)]
        if roi_name == "trial_petExp_sweep_btn":
            return [OcrLine("📺 免费 广告扫荡", 0.99)]
        if roi_name == "daily_task_list":
            t1 = "任务1 已领取" if ui_s6["daily_claimed"] else "任务1 领取"
            return [OcrLine(t1, 0.99), OcrLine("任务2 前往", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 已领取" if ui_s6["act_claimed"] else "日活跃 可领取", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 已领取" if ui_s6["growth_claimed"] else "主线1 领取", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    desired_config = {
        "gather": {"floater": False},
        "island": {"building": {"enabled": True, "collect": True}},
        "battle": {
            "stage": {"afk": {"enabled": True}},
            "trial": {
                "enabled": True,
                "heroExp": {"challenge": True, "rubySweep": False},
                "forge": {"challenge": True, "rubySweep": False},
                "petExp": {"challenge": True, "rubySweep": False},
            },
        },
        "welfare": {
            "otherRewards": True,
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
            "redeemCode": False,
        },
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=acc_id, epoch="ep-s6-xp", sink=sink)

    # Round 1 @ 19:30：
    # - 挂机宝箱与双设施气泡均首次收取并写入 5h ± 20% ([4h, 6h]) 冷却
    # - 试炼：heroExp 纯免费扫 1 次后遇 💎 50 停手；forge/petExp 0 次立即停手；全部落盘 exhausted
    # - 日常/成长任务：19:30 < 20:00 -> 绝不触发！
    c1 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
    )
    w1 = c1.get_module_output("welfare.daily")
    t1 = c1.get_module_output("battle.trial")
    fb1 = c1.get_module_output("island.building:facility_bubbles")
    assert w1.idle_chest.claimed is True
    assert fb1 is not None and fb1.claimed is True
    rt = store.get_real_engine_runtime_state(acc_id)
    idle_delta = rt["idleChestNextDueAt"] - rt["idleChestLastClaimedAt"]
    train_delta = rt["trainingBubbleNextDueAt"] - rt["trainingBubbleLastClaimedAt"]
    assert 4 * 3600 * 1000 <= idle_delta <= 6 * 3600 * 1000
    assert 4 * 3600 * 1000 <= train_delta <= 6 * 3600 * 1000

    assert t1.total_sweeps_done == 1
    assert t1.all_exhausted is True
    by_trial = {e.trial_key: e for e in t1.entries}
    assert by_trial["heroExp"].sweeps_done == 1 and by_trial["heroExp"].diamond_trap_detected is True
    assert by_trial["forge"].sweeps_done == 0 and by_trial["forge"].diamond_trap_detected is True
    assert by_trial["petExp"].sweeps_done == 0 and by_trial["petExp"].exhausted is True

    assert "welfare.daily:evening_tasks" not in c1.executed_tasks
    assert w1.evening_tasks.claimed is False

    # Round 2 @ 21:05（推进 35 分钟）：
    # - 挂机宝箱 & 双设施气泡仍在 5h±20% 冷却期内 -> waiting_schedule 不执行
    # - 三本试炼同日已耗尽 -> finished(daily) 不执行（零扫荡点击）
    # - 晚间日常/成长任务到达 21:00 -> 触发单次集中领取并落盘
    bundle.clock.advance(35 * 60.0)
    c2 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
    )
    w2 = c2.get_module_output("welfare.daily")
    assert "welfare.daily:idle_chest" not in c2.executed_tasks
    assert "island.building:facility_bubbles" not in c2.executed_tasks
    assert "battle.trial:sweep" not in c2.executed_tasks
    assert "welfare.daily:evening_tasks" in c2.executed_tasks
    assert w2.evening_tasks.claimed is True
    assert w2.evening_tasks.daily_tasks_claimed == 1
    assert w2.evening_tasks.activity_chests_claimed == 1
    assert w2.evening_tasks.growth_tasks_claimed == 1

    # Round 3 @ 22:00 同日复跑 -> 晚间任务同日 finished(daily) 不重复触发
    bundle.clock.advance(55 * 60.0)
    c3 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
    )
    assert "welfare.daily:evening_tasks" not in c3.executed_tasks

    # Round 4 跨日重置 @ 2025-12-14 04:30（推进 6.5 小时，跨过 Asia/Shanghai 00:00 且超过 6h 冷却上限）
    bundle.clock.advance(6.5 * 3600.0)
    ui_s6["hero_sweeps"] = 0
    facility_bubble_clicks_baseline["count"] = sum(
        1 for c in bundle.raw_input.clicks if c.label == "stage6:facility_bubbles:claim"
    )
    c4 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=acc_id,
        desired_config=desired_config,
    )
    w4 = c4.get_module_output("welfare.daily")
    t4 = c4.get_module_output("battle.trial")
    fb4 = c4.get_module_output("island.building:facility_bubbles")
    assert c4.day_key == "2025-12-14"
    assert w4.idle_chest.claimed is True
    assert fb4 is not None and fb4.claimed is True
    assert t4.total_sweeps_done == 1  # 新自然日试炼台账自动重置
    assert "welfare.daily:evening_tasks" not in c4.executed_tasks
    assert w4.evening_tasks.claimed is False

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage6_redeem_codes_covers_all_four_states_global_expire_breaker_retry_and_mock_isolation(
    tmp_path: Path,
) -> None:
    """兑换码核销覆盖 redeemed / skipped_claimed / skipped_expired(全局真实域熔断) / failed(下轮重试)，且零污染 mock 域。"""

    store, sink, real1, real2, mock1 = _create_accounts_and_sink(tmp_path)
    # 激活 real1 的当前 epoch 以通过 EngineSink.report_redeem_result 的 epoch 校验
    epoch = "ep-s6-redeem"
    store.begin_account_start(real1)
    await sink.activate_epoch(real1, epoch)

    # 注册 4 条全局游戏兑换码
    batch = store.batch_register_redeem_codes(
        ["CODE_OK", "CODE_CLAIMED", "CODE_EXPIRED", "CODE_FLAKY"],
        note="测试礼包",
    )
    id_by_code = {item["code"]: int(item["id"]) for item in batch["created"]}

    tpl_store = VisionTemplateStore()
    f_hud = np.full((REF_WIN_H, REF_WIN_W, 3), (90, 100, 110), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(f_hud, tpl_store, name)
    f_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (75, 80, 90), dtype=np.uint8)
    _paste_anchor(f_modal, tpl_store, "red_back_btn")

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
                frame_bgr=f_modal.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="modal",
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

    desired_config = {
        "gather": {"floater": False},
        "island": {"building": {"enabled": False, "collect": False}},
        "battle": {"stage": {"afk": {"enabled": False}}, "trial": {"enabled": False}},
        "welfare": {
            "otherRewards": False,
            "dailyTask": False,
            "mainTask": False,
            "redeemCode": True,
        },
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=real1, epoch=epoch, sink=sink)

    # 第 1 轮核销：覆盖全部四态结果
    c1 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=real1,
        desired_config=desired_config,
    )
    r1 = c1.get_module_output("welfare.daily")
    assert r1.redeem_codes.enabled is True
    assert r1.redeem_codes.attempted_count == 4
    by_code_r1 = {a.code: a for a in r1.redeem_codes.attempts}
    assert by_code_r1["CODE_OK"].status == "redeemed"
    assert by_code_r1["CODE_CLAIMED"].status == "skipped_claimed"
    assert by_code_r1["CODE_EXPIRED"].status == "skipped_expired"
    assert by_code_r1["CODE_EXPIRED"].is_global_expired is True
    assert by_code_r1["CODE_FLAKY"].status == "failed"

    # 验证 SQLite 台账：
    # 1) real 域内 CODE_EXPIRED 已触发全局过期熔断，real2 同步被标为 skipped_expired
    # 2) mock 域内全部 4 条码（含 CODE_EXPIRED）保持 active & mock1 仍为 pending，零污染！
    pool_after_r1 = {item["code"]: item for item in store.list_redeem_codes_with_ledgers()["items"]}
    exp_item = pool_after_r1["CODE_EXPIRED"]
    assert exp_item["realStatus"] == "expired"
    assert exp_item["mockStatus"] == "active"
    exp_ledgers = {(row["accountId"], row["domain"]): row["status"] for row in exp_item["ledger"]}
    assert exp_ledgers[(real1, "real")] == "skipped_expired"
    assert exp_ledgers[(real2, "real")] == "skipped_expired"
    assert exp_ledgers[(mock1, "mock")] == "pending"

    # 第 2 轮：自动重试上次 failed 的 CODE_FLAKY 并成功转为 redeemed（其余 3 条均不再重复尝试）
    c2 = await _run_modular_stage6(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=real1,
        desired_config=desired_config,
    )
    r2 = c2.get_module_output("welfare.daily")
    assert r2.redeem_codes.attempted_count == 1
    assert r2.redeem_codes.attempts[0].code == "CODE_FLAKY"
    assert r2.redeem_codes.attempts[0].status == "redeemed"

    pool_after_r2 = {item["code"]: item for item in store.list_redeem_codes_with_ledgers()["items"]}
    flaky_ledgers = {
        (row["accountId"], row["domain"]): row["status"]
        for row in pool_after_r2["CODE_FLAKY"]["ledger"]
    }
    assert flaky_ledgers[(real1, "real")] == "redeemed"
    assert flaky_ledgers[(mock1, "mock")] == "pending"
    assert id_by_code["CODE_FLAKY"] > 0
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
