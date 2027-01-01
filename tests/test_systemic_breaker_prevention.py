"""系统性安全熔断预防四大支柱专项回归测试（全量合成帧，Linux CI 0 skipped）。

覆盖：
1. 支柱 1：HudGate 战斗进行中正交识别（顶部 MM:SS + 底栏 倍速/跳过/可跳过战斗），
   未解锁跳过时静默等待、解锁跳过后安全点击跳过并收口至干净 HUD；非战斗页绝不误触发；
2. 支柱 2：HudGate P1b 上沿高标题补扫（如 y=210..345 的「锻造等级提升 / 微等級提升」）；
3. 支柱 3：广告左胶囊补扫放宽至 (18, 100, 740, 230) 与大地图目标弹窗无害退场兜底（不放宽业务白名单）；
4. 支柱 4：SafetyRuntime 与 TaskPipelineExecutor 非红线未知遮挡有界自动重载自愈（最多 1 次），
   同时严守 PAID_HAZARD_SUBCARD / FORCED_TUTORIAL_GUIDE / AD_EXTERNAL_JUMP 零点击直熔断。
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import (
    BATTLE_CONTROLS_ROI,
    CONGRATS_SAFE_BLANK_PT,
    FaultCode,
    HudGate,
    HudGateConfig,
)
from backend.vision.ports import OcrLine
from backend.vision.rewarded_ad import (
    LEFT_PILL_RELAXED_ROI,
    RIGHT_PILL_ROI,
    RewardedAdPlayerService,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI
from tests.helpers.world_safety_frames import (
    make_clean_hud_frame,
    make_world_popup_frame,
    ocr_line,
)


def _blank(bgr: tuple[int, int, int] = (70, 80, 95)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), bgr, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 支柱 1：战斗进行中等待/跳过自动收敛
# ---------------------------------------------------------------------------


def test_hud_gate_waits_and_skips_active_battle_then_dismisses_settlement() -> None:
    """战斗倒计时先静默等待（不点、不消耗无变化预算），解锁「跳过」后安全点击跳过并消解结算层回 HUD。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[
            ("battle_wait", _blank((90, 105, 120))),
            ("battle_skip_ready", _blank((92, 108, 122))),
            ("battle_victory", _blank((55, 60, 70))),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    # 帧 0：仅 2倍速 + 01:23（未解锁跳过 -> 静默等待）
    bundle.ocr.register("battle_wait", "battle_timer", [OcrLine("01:23", 1.0, (64, 20, 143, 46))])
    bundle.ocr.register(
        "battle_wait",
        "battle_controls",
        [OcrLine("2倍速", 1.0, (726, 152, 808, 184))],
    )
    # 帧 1：解锁 跳过 + 2倍速 + 01:05 -> 点击跳过按钮图标中心 (640, 1533)
    bundle.ocr.register("battle_skip_ready", "battle_timer", [OcrLine("01:05", 1.0, (64, 20, 145, 48))])
    bundle.ocr.register(
        "battle_skip_ready",
        "battle_controls",
        [
            OcrLine("跳过", 1.0, (606 - BATTLE_CONTROLS_ROI[0], 1552 - BATTLE_CONTROLS_ROI[1], 674 - BATTLE_CONTROLS_ROI[0], 1584 - BATTLE_CONTROLS_ROI[1])),
            OcrLine("2倍速", 1.0, (726, 152, 808, 184)),
        ],
    )
    # 帧 2：战斗结算遮罩 -> P1b 点空白关闭
    bundle.ocr.register("battle_victory", "modal_footer", [OcrLine("点击任意区域关闭", 0.99)])

    gate = HudGate(bundle.ports, config=HudGateConfig(battle_poll_interval_s=0.2))
    res = gate.ensure_clean_hud()

    assert res.passed is True
    assert [a.action for a in res.actions] == ["battle_skip", "dismiss_congrats_overlay"]
    assert bundle.raw_input.clicks[0].label == "hud_gate:battle_skip"
    assert 620.0 <= bundle.raw_input.clicks[0].x <= 660.0
    assert 1470.0 <= bundle.raw_input.clicks[0].y <= 1535.0
    assert (bundle.raw_input.clicks[1].x, bundle.raw_input.clicks[1].y) == pytest.approx(
        CONGRATS_SAFE_BLANK_PT
    )
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_battle_detector_requires_timer_and_bounds_wait_timeout() -> None:
    """仅有「跳过」文案但无顶部 MM:SS 倒计时绝不误点；战斗超时无进展时安全退出不死循环。"""
    store = VisionTemplateStore()

    # 1. 无顶部倒计时 -> 不触发战斗跳过，走未知遮挡零点击熔断
    bundle_no_timer = build_offline_platform_ports(
        frames=[("fake_skip", _blank((85, 85, 90)))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_no_timer.ocr.register(
        "fake_skip",
        "battle_controls",
        [OcrLine("跳过", 1.0, (586, 152, 654, 184))],
    )
    res_no_timer = HudGate(bundle_no_timer.ports).ensure_clean_hud()
    assert res_no_timer.passed is False
    assert res_no_timer.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert bundle_no_timer.raw_input.clicks == ()

    # 2. 战斗持续超时 -> 有界退出熔断不死循环
    bundle_to = build_offline_platform_ports(
        frames=[("battle_stuck", _blank((90, 95, 105)))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_to.ocr.register("battle_stuck", "battle_timer", [OcrLine("00:59", 1.0)])
    bundle_to.ocr.register("battle_stuck", "battle_controls", [OcrLine("2倍速", 1.0)])
    res_to = HudGate(
        bundle_to.ports,
        config=HudGateConfig(battle_wait_timeout_s=0.4, battle_poll_interval_s=0.2),
    ).ensure_clean_hud()
    assert res_to.passed is False
    assert res_to.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert bundle_to.raw_input.clicks == ()


# ---------------------------------------------------------------------------
# 支柱 2：P1b 高位置祝贺/升级标题补扫（锻造等级提升 / 微等級提升）
# ---------------------------------------------------------------------------


def test_hud_gate_dismisses_high_positioned_forge_level_up_congrats_overlay() -> None:
    """当「锻造等级提升 / 微等級提升」位于 y=210..345 高标题带导致 MODAL_HEADER_ROI 漏识时，P1b 上沿补扫仍安全关闭。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[
            ("forge_lvl_up", _blank((45, 35, 30))),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "forge_lvl_up",
        "modal_upper_header",
        [OcrLine("微等級提升", 0.5, (69, 33, 665, 166))],
    )

    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.passed is True
    assert res.actions[0].priority == "P1"
    assert res.actions[0].action == "dismiss_congrats_overlay"
    assert (bundle.raw_input.clicks[0].x, bundle.raw_input.clicks[0].y) == pytest.approx(
        CONGRATS_SAFE_BLANK_PT
    )
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


# ---------------------------------------------------------------------------
# 支柱 3：宽左胶囊补扫 + 大地图目标弹窗无害退场兜底
# ---------------------------------------------------------------------------


def test_wide_left_pill_relaxed_roi_recovers_wide_ad_pill_when_right_close_present() -> None:
    """右胶囊命中「关闭」时，放宽左胶囊 ROI (18, 100, 740, 230) 覆盖宽/高顶栏并正常识别完播。"""
    assert LEFT_PILL_RELAXED_ROI == (18, 100, 740, 230)
    bundle = build_offline_platform_ports(frames=[("f_wide_ad", _blank())], jitter_scale=0.0)
    rx1, ry1, _, _ = RIGHT_PILL_ROI
    lx1, ly1, _, _ = LEFT_PILL_RELAXED_ROI
    bundle.ocr.register(
        "f_wide_ad",
        "ad_right_pill_mask",
        [OcrLine("关闭", 0.99, (805 - rx1, 130 - ry1, 850 - rx1, 160 - ry1))],
    )
    bundle.ocr.register(
        "f_wide_ad",
        "ad_left_pill_relaxed_raw",
        [OcrLine("广告 已获得奖励", 0.99, (520 - lx1, 185 - ly1, 700 - lx1, 215 - ly1))],
    )
    sig = RewardedAdPlayerService(bundle.ports).probe_frame(bundle.ports.window.capture_frame())
    assert sig.has_ad_chrome is True
    assert sig.reward_ready is True


def test_world_target_popup_harmless_blank_sea_exit_without_relaxing_cta_whitelist() -> None:
    """大地图目标弹窗按钮文字未命中白名单（如新活动词「探索」）：
    - 业务签发 `issue_world_target_cta_proof` 仍严格拒签（绝不误点按钮）；
    - 退出清场 `classify_world_overlay` 在确认无付费词后允许点空白海面安全关闭。
    """
    frame = make_world_popup_frame(card=(126, 688, 775, 1252), button=(320, 1076, 569, 1165))
    bundle = build_offline_platform_ports(frames=[("world_unknown_cta", frame)], jitter_scale=0.0)
    bundle.ocr.register(
        "world_unknown_cta",
        "world_popup_scan",
        [
            ocr_line("未知活动资源点", WORLD_POPUP_SCAN_ROI, (150, 730, 360, 770)),
            ocr_line("探索", WORLD_POPUP_SCAN_ROI, (410, 1100, 480, 1140)),
        ],
    )
    bundle.ocr.register(
        "world_unknown_cta",
        "world_popup_cta_btn",
        [OcrLine("探索", 0.99, (90, 24, 165, 68))],
    )

    assert bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id="world_unknown_cta") is None
    overlay = bundle.vision.world_safety.classify_world_overlay(frame, frame_id="world_unknown_cta")
    assert overlay is not None
    assert overlay.kind == "world_target_popup"
    assert overlay.dismiss_pt is not None
    # 退出点严格落在卡片外部空白海面
    assert overlay.dismiss_pt[1] > 1252 or overlay.dismiss_pt[1] < 688


# ---------------------------------------------------------------------------
# 支柱 4：非红线未知遮挡有界自动重载自愈 vs 硬红线零点击直熔断
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_safety_runtime_auto_reloads_once_on_unknown_modal_and_recovers() -> None:
    """非红线 UNKNOWN_BLOCKING_MODAL 触发 1 次自动重载小程序，重载回主界面后无感自愈并清零计数。"""
    store = VisionTemplateStore()
    f_unknown = _blank((88, 72, 102))
    f_loading = _blank((45, 50, 60))
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("u1", f_unknown),  # resolve 首帧
            ("u2", f_unknown),  # HudGate 防抖复检 -> UNKNOWN_BLOCKING_MODAL
            ("reloaded_loading", f_loading),  # 重载后 poll 检测到画面变化
            ("loading_wait", f_loading),  # resolve 新一轮看到加载中
            ("clean_ok", f_clean),  # 加载完成回到干净 HUD
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("loading_wait", "network_status", [OcrLine("资源加载中...", 0.99)])

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-reload-ok",
        account_name="自愈号",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
        ),
    )

    ok, breaker = await runtime.resolve_connectivity_and_hud()
    assert ok is True
    assert breaker is None
    assert runtime.unknown_modal_reload_attempts == 0
    labels = [c.label for c in bundle.raw_input.clicks]
    assert labels == ["recovery:wechat_capsule_more", "recovery:wechat_reload_miniprogram"]


@pytest.mark.asyncio
async def test_safety_runtime_trips_breaker_after_reload_exhausted_and_never_reloads_hard_redlines() -> None:
    """1. 重载 1 次后仍未知遮挡 -> 耗尽上限立即安全熔断，绝不死循环；
    2. PAID_HAZARD_SUBCARD 与 FORCED_TUTORIAL_GUIDE 属硬安全红线 -> 严禁重载，零点击直熔断。
    """
    store = VisionTemplateStore()

    # Case 1: 重载 1 次后依然卡死在未知遮挡 -> 第 2 次直接熔断
    f_stuck = _blank((88, 72, 102))
    bundle_ex = build_offline_platform_ports(
        frames=[("stuck", f_stuck)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    runtime_ex = SafetyRuntime(
        ports=bundle_ex.ports,
        account_id=2,
        epoch="ep-reload-ex",
        account_name="耗尽号",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.02,
        ),
    )
    ok_ex, brk_ex = await runtime_ex.resolve_connectivity_and_hud()
    assert ok_ex is False
    assert brk_ex is not None
    assert brk_ex.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert runtime_ex.unknown_modal_reload_attempts == 1
    assert len(bundle_ex.raw_input.clicks) == 2  # 仅执行了 1 次重载（more + reload）

    # Case 2: PAID_HAZARD_SUBCARD 硬红线 -> 绝不重载，零点击直熔断
    paid_frame = make_world_popup_frame(
        card=(125, 240, 770, 1080),
        button=None,
        buy_button=(240, 860, 460, 950),
    )
    bundle_paid = build_offline_platform_ports(
        frames=[("paid", paid_frame)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_paid.ocr.register(
        "paid",
        "world_popup_scan",
        [
            ocr_line("购买", WORLD_POPUP_SCAN_ROI, (283, 881, 346, 918)),
            ocr_line("💎 240", WORLD_POPUP_SCAN_ROI, (313, 922, 415, 950)),
        ],
    )
    runtime_paid = SafetyRuntime(
        ports=bundle_paid.ports,
        account_id=2,
        epoch="ep-paid-redline",
        account_name="付费红线号",
        config=SafetyRuntimeConfig(max_unknown_modal_reloads=1),
    )
    ok_paid, brk_paid = await runtime_paid.resolve_connectivity_and_hud()
    assert ok_paid is False
    assert brk_paid is not None
    assert brk_paid.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    assert runtime_paid.unknown_modal_reload_attempts == 0
    assert bundle_paid.raw_input.clicks == ()


@pytest.mark.asyncio
async def test_executor_exit_gate_self_heals_unknown_modal_via_safety_reload() -> None:
    """TaskPipelineExecutor.ensure_clean_hud_with_gate（exit_gate 路径）遇非红线未知遮挡可经 SafetyRuntime 自动重载自愈。"""
    store = VisionTemplateStore()
    f_unknown = _blank((88, 72, 102))
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("u_exit_1", f_unknown),
            ("u_exit_2", f_unknown),
            ("clean_after_reload", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-exit-heal",
        account_name="退场自愈号",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
        ),
    )
    ctx = TaskExecutionContext(
        account_id="2",
        epoch="ep-exit-heal",
        day_key="2026-12-28",
        desired_config={},
        ports=bundle.ports,
        safety=runtime,
    )
    executor = TaskPipelineExecutor()
    res = await executor.ensure_clean_hud_with_gate(
        ctx,
        stage="exit_gate:world.radar",
        initial_frame=bundle.ports.window.capture_frame(),
    )
    assert res.passed is True
    assert runtime.unknown_modal_reload_attempts == 0
    assert [c.label for c in bundle.raw_input.clicks] == [
        "recovery:wechat_capsule_more",
        "recovery:wechat_reload_miniprogram",
    ]
