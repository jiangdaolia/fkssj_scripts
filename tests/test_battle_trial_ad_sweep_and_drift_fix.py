"""试炼副本共享布局、实机坐标漂移修复与 `battle.trial.adSweep:claim` 自治任务单元测试（Issue #177 / ADR-0023）。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    FinishScope,
    TaskOutcomeStatus,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.modules.battle.trial import (
    TRIAL_FREE_SWEEP_BTN_PT,
    TRIAL_TAB_SPECS,
    BattleTrialModule,
)
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _paint_hsv_rect(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    hsv_color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = rect
    bgr = cv2.cvtColor(np.uint8([[list(hsv_color)]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[y1:y2, x1:x2] = bgr


def _make_trial_state_frame(
    store: VisionTemplateStore,
    state_kind: str,
) -> np.ndarray:
    """构造具备真实 HSV 绿/蓝/紫像素特征的试炼副本面板帧。"""
    frame = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 52, 72))
    if state_kind == "free_green":
        # 绿色扫荡按钮 (674, 610, 860, 685) -> 186 * 75 = 13,950 green px
        _paint_hsv_rect(frame, (674, 610, 860, 685), (60, 180, 190))
    elif state_kind == "ad_purple_ready":
        # 蓝色钻石按钮 (674, 610, 860, 685) + 紫色气泡 (545, 563, 671, 629)
        _paint_hsv_rect(frame, (674, 610, 860, 685), (105, 190, 200))
        _paint_hsv_rect(frame, (545, 563, 671, 629), (145, 160, 190))
    elif state_kind == "diamond_exhausted":
        # 仅蓝色钻石按钮，无紫色气泡
        _paint_hsv_rect(frame, (674, 610, 860, 685), (105, 190, 200))
    return frame


# ---------------------------------------------------------------------------
# 切片 1：试炼副本共享布局常量、三档正交像素判据与 `battle.trial:sweep` 漂移修复
# ---------------------------------------------------------------------------


def test_trial_layout_safe_coordinates_zero_forbidden_hits_and_three_state_classifier() -> None:
    """共享布局三页签新坐标、左沿免费扫荡点（r<=2px）、紫色气泡点全部 0 命中 10 类付费黑名单，且三档像素判据精准分类。"""
    from backend.engine.modules.battle._trial_layout import (
        TRIAL_AD_PURPLE_BUBBLE_PT,
        TRIAL_FREE_SWEEP_SAFE_RADIUS_PX,
        TrialTopRowState,
        classify_trial_top_row,
    )

    assert dict((k, pt) for k, _, pt in TRIAL_TAB_SPECS) == {
        "heroExp": (515.0, 1560.0),
        "forge": (630.0, 1560.0),
        "petExp": (780.0, 1500.0),
    }
    assert TRIAL_FREE_SWEEP_BTN_PT == (670.0, 650.0)
    assert TRIAL_FREE_SWEEP_SAFE_RADIUS_PX == 2.0
    assert TRIAL_AD_PURPLE_BUBBLE_PT == (600.0, 600.0)

    # 所有静态点及左沿免费点 r=2px 边界必须 100% 避开 10 类付费硬黑名单
    for _, _, pt in TRIAL_TAB_SPECS:
        assert DEFAULT_CALIBRATION.check_forbidden_click(*pt) is None
    assert DEFAULT_CALIBRATION.check_forbidden_click(*TRIAL_AD_PURPLE_BUBBLE_PT) is None
    for dx in (-2.0, 0.0, 2.0):
        for dy in (-2.0, 0.0, 2.0):
            assert (
                DEFAULT_CALIBRATION.check_forbidden_click(
                    TRIAL_FREE_SWEEP_BTN_PT[0] + dx,
                    TRIAL_FREE_SWEEP_BTN_PT[1] + dy,
                )
                is None
            )

    store = VisionTemplateStore()
    m1 = classify_trial_top_row(_make_trial_state_frame(store, "free_green"), sweep_ocr_text="扫荡")
    assert m1.state is TrialTopRowState.FREE_GREEN
    assert m1.green_px >= 6_000 and m1.blue_px <= 500 and m1.purple_px < 200

    # 实机回归：绿钮 ROI 边缘带入约 2000px 蓝底边框（如 green=11582, blue=2166, purple=0）仍应稳定判 FREE_GREEN
    f_green_blue_edge = _make_trial_state_frame(store, "free_green")
    f_green_blue_edge[595:605, 650:870] = (235, 130, 35)  # 2200px 蓝边，远低于钻石蓝钮且绿蓝比 > 5
    m1_edge = classify_trial_top_row(f_green_blue_edge, sweep_ocr_text="扫荡")
    assert m1_edge.state is TrialTopRowState.FREE_GREEN
    assert m1_edge.green_px >= 6_000 and 1_800 <= m1_edge.blue_px <= 3_000 and m1_edge.purple_px < 200

    # 反向守卫：绿蓝混杂比例失衡（green < 3*blue）禁止误判 FREE_GREEN
    f_mixed_bad = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 52, 72), dtype=np.uint8)
    f_mixed_bad[610:645, 660:860] = (60, 200, 60)  # 7000px 绿
    f_mixed_bad[650:665, 660:860] = (235, 130, 35)  # 3000px 蓝 (7000 < 3*3000)
    assert classify_trial_top_row(f_mixed_bad).state is TrialTopRowState.UNKNOWN

    m2 = classify_trial_top_row(_make_trial_state_frame(store, "ad_purple_ready"), sweep_ocr_text="扫荡 50")
    assert m2.state is TrialTopRowState.AD_PURPLE_READY
    assert m2.green_px == 0 and m2.blue_px >= 8_000 and m2.purple_px >= 900

    m3 = classify_trial_top_row(_make_trial_state_frame(store, "diamond_exhausted"), sweep_ocr_text="扫荡 50")
    assert m3.state is TrialTopRowState.DIAMOND_EXHAUSTED
    assert m3.green_px == 0 and m3.blue_px >= 8_000 and m3.purple_px < 200

    m_unk = classify_trial_top_row(
        np.full((REF_WIN_H, REF_WIN_W, 3), (45, 52, 72), dtype=np.uint8),
        sweep_ocr_text="",
    )
    assert m_unk.state is TrialTopRowState.UNKNOWN


@pytest.mark.asyncio
async def test_battle_trial_sweep_drift_fix_clicks_new_safe_coords_with_tight_radius() -> None:
    """`battle.trial:sweep` 同帧验真绿色免费按钮（实机 OCR 仅返回「扫荡」），点击左沿 (670, 650) 且 safe_radius_px=2.0，
    对第 2/3 档蓝色按钮严守零钻石/零广告红线绝不点击。"""
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_green = _make_trial_state_frame(store, "free_green")
    f_purple = _make_trial_state_frame(store, "ad_purple_ready")
    f_diamond = _make_trial_state_frame(store, "diamond_exhausted")
    f_congrats = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(115, 130, 155))

    state: dict[str, Any] = {
        "screen": "hud",
        "tab": "heroExp",
        "hero_free_done": False,
    }
    recorded_radii: list[tuple[str, float, float, float | None]] = []

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_driver_click = bundle.ports.input_driver.click

    def _cap():
        base = orig_cap()
        sc = state["screen"]
        if sc == "hud":
            return base
        if sc == "congrats":
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id="trial_congrats",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        tab = state["tab"]
        if tab == "heroExp":
            img = f_purple if state["hero_free_done"] else f_green
            fid = "hero_purple" if state["hero_free_done"] else "hero_green"
        elif tab == "forge":
            img = f_purple
            fid = "forge_purple"
        else:
            img = f_diamond
            fid = "pet_diamond"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        recorded_radii.append((label, float(x), float(y), safe_radius_px))
        orig_driver_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_trial_drawer" in label:
            state["screen"] = "panel"
        elif "select_heroExp" in label:
            state["tab"] = "heroExp"
        elif "select_forge" in label:
            state["tab"] = "forge"
        elif "select_petExp" in label:
            state["tab"] = "petExp"
        elif "free_sweep_heroExp" in label:
            state["hero_free_done"] = True
            state["screen"] = "congrats"
        elif "dismiss_congrats" in label:
            state["screen"] = "panel"
        elif "trials:exit" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trial_congrats_overlay" and frame_id == "trial_congrats":
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name and roi_name.endswith("_sweep_btn"):
            if frame_id == "hero_green":
                # 实机帧 10/11 OCR 仅读出「扫荡」（无「免费」字样）
                return [OcrLine("扫荡", 1.0)]
            return [OcrLine("扫荡", 0.9), OcrLine("50", 0.9)]
        return []

    bundle.ocr._resolver = _ocr

    mod = BattleTrialModule()
    unit = mod.task_units()[0]
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config={"battle": {"trial": {"enabled": True}}},
    )
    report = await TaskPipelineExecutor().run_task_unit(unit, ctx)

    assert report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.outcome.finish_scope is FinishScope.DAILY
    assert report.outcome.made_progress is True

    # 校验三页签新坐标与左沿免费扫荡坐标 + safe_radius_px=2.0
    clicks_by_label = {lbl: (x, y, r) for lbl, x, y, r in recorded_radii}
    assert clicks_by_label["stage6:trials:select_heroExp"][:2] == (515.0, 1560.0)
    assert clicks_by_label["stage6:trials:select_forge"][:2] == (630.0, 1560.0)
    assert clicks_by_label["stage6:trials:select_petExp"][:2] == (780.0, 1500.0)
    assert clicks_by_label["stage6:trials:free_sweep_heroExp"] == (670.0, 650.0, 2.0)
    # forge 与 petExp 处于第 2/3 档，严禁点击扫荡按钮或紫色气泡
    assert "stage6:trials:free_sweep_forge" not in clicks_by_label
    assert "stage6:trials:free_sweep_petExp" not in clicks_by_label
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


# ---------------------------------------------------------------------------
# 切片 2：`battle.trial.adSweep:claim` 试炼副本广告扫荡自治任务测试
# ---------------------------------------------------------------------------


def _build_trial_ad_env(
    *,
    tab_states: dict[str, str],
    ad_mode: str = "normal",
    desired_config: dict[str, Any] | None = None,
    ad_ledger: Any = None,
    preempt_after_claims: int | None = None,
    start_wall_ms: int = 1_770_000_000_000,
) -> tuple[Any, Any, dict[str, Any]]:
    """构造完整的试炼广告扫荡离线交互环境（内含真实 RewardedAdPlayerService 驱动帧流）。"""
    from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
    from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_green = _make_trial_state_frame(store, "free_green")
    f_purple = _make_trial_state_frame(store, "ad_purple_ready")
    f_diamond = _make_trial_state_frame(store, "diamond_exhausted")
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(25, 25, 30))

    state: dict[str, Any] = {
        "screen": "hud",
        "tab": "heroExp",
        "tab_states": dict(tab_states),
        "ad_polls": 0,
        "claims_completed": 0,
        "preempt_armed": False,
        "clicked_labels": [],
        "external_jump_armed": False,
    }

    t0_ms = int(start_wall_ms)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_driver_click = bundle.ports.input_driver.click

    def _cap():
        base = orig_cap()
        sc = state["screen"]
        if sc == "hud":
            return base
        if sc == "ad_playing":
            state["ad_polls"] += 1
            if ad_mode == "external_jump" and state["ad_polls"] >= 1:
                bundle.activity_monitor.set_foreground_active(False)
            fid = f"ad_frame_{state['tab']}_{state['ad_polls']}"
            return type(base)(
                frame_bgr=f_ad,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        tab = state["tab"]
        st = state["tab_states"][tab]
        img = (
            f_green
            if st == "free_green"
            else (f_purple if st == "ad_purple_ready" else f_diamond)
        )
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"trial_{tab}_{st}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        state["clicked_labels"].append((label, float(x), float(y), safe_radius_px))
        orig_driver_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_trial_drawer" in label:
            state["screen"] = "panel"
        elif "select_heroExp" in label:
            state["tab"] = "heroExp"
        elif "select_forge" in label:
            state["tab"] = "forge"
        elif "select_petExp" in label:
            state["tab"] = "petExp"
        elif "click_purple_bubble" in label:
            state["ad_polls"] = 0
            if ad_mode == "vip_shortcut":
                # VIP 免广短路：直接跃迁为第 3 档，留在试炼面板不拉起广告顶栏
                state["tab_states"][state["tab"]] = "diamond_exhausted"
                state["screen"] = "panel"
            elif ad_mode == "unavailable":
                state["screen"] = "ad_playing"
            else:
                state["screen"] = "ad_playing"
        elif "rewarded_ad:close" in label:
            # 关广后回试炼面板并转为第 3 档（除非 ad_mode == "no_transition"）
            if ad_mode != "no_transition":
                state["tab_states"][state["tab"]] = "diamond_exhausted"
                state["claims_completed"] += 1
                if (
                    preempt_after_claims is not None
                    and state["claims_completed"] >= preempt_after_claims
                ):
                    state["preempt_armed"] = True
            state["screen"] = "panel"
        elif ":exit" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _click  # type: ignore[method-assign]

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        fid = frame_id or ""
        if fid.startswith("ad_frame_"):
            if ad_mode == "unavailable":
                if roi_name == "ad_modal_center":
                    return [OcrLine("暂无广告，请稍后再试", 0.99, (120, 200, 420, 240))]
                return []
            if ad_mode == "timeout":
                # 永远停留在倒计时，不进入已获得奖励
                if roi_name == "ad_left_pill_mask":
                    return [OcrLine("广告 | 25秒后可获得奖励", 0.99, (20, 12, 340, 44))]
                if roi_name == "ad_right_pill_mask":
                    return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
                return []
            # 正常广告：第 1 帧倒计时，第 2+ 帧已获得奖励
            poll_idx = int(fid.rsplit("_", 1)[-1])
            if roi_name == "ad_left_pill_mask":
                if poll_idx <= 1:
                    return [OcrLine("广告 | 15秒后可获得奖励", 0.99, (20, 12, 340, 44))]
                return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
            if roi_name == "ad_right_pill_mask":
                return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
            return []
        if roi_name and roi_name.endswith("_sweep_btn"):
            if fid.endswith("_free_green"):
                return [OcrLine("扫荡", 1.0)]
            return [OcrLine("扫荡", 0.95), OcrLine("50", 0.95)]
        if roi_name and roi_name.endswith("_purple_bubble"):
            if fid.endswith("_ad_purple_ready"):
                return [OcrLine("免费", 0.95)]
            return []
        return []

    bundle.ocr._resolver = _ocr

    cfg = (
        desired_config
        if desired_config is not None
        else {
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "trialSweep": {"enabled": True},
                }
            },
            "battle": {"trial": {"enabled": True}},
        }
    )
    ledger = ad_ledger if ad_ledger is not None else RewardedAdSessionLedger(epoch="ep-trial-ad")
    mod = BattleTrialAdSweepModule()
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=cfg,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    ctx.bind_task_execution_hooks(
        task_id="battle.trial.adSweep:claim",
        preempt_check_fn=lambda: bool(state["preempt_armed"]),
    )
    return mod, (bundle, ctx, ledger), state


def test_trial_ad_sweep_descriptor_switches_and_no_fact_dependency() -> None:
    """元数据满足 ADR-0023：target_card='福利'、preempt_withdrawal_timeout_ms=90_000、P3、无 FactStore 硬依赖、双开关门禁。"""
    from backend.engine.core.contracts import EligibilityView, PriorityTier, TaskEligibilityStatus
    from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule

    mod = BattleTrialAdSweepModule()
    assert mod.descriptor.module_id == "battle.trial.adSweep"
    assert mod.descriptor.target_card == "福利"
    unit = mod.task_units()[0]
    td = unit.descriptor
    assert td.task_id == "battle.trial.adSweep:claim"
    assert td.default_tier is PriorityTier.P3
    assert td.preempt_withdrawal_timeout_ms == 90_000
    assert td.preemptible is True
    assert td.leaves_clean_hud is True
    assert td.requires_facts == ()

    # 总开关关闭 -> disabled
    v_off = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=1_770_000_000_000,
        desired_config={"welfare": {"rewardedAd": {"enabled": False, "trialSweep": {"enabled": True}}}},
    )
    assert unit.evaluate_eligibility(v_off).status is TaskEligibilityStatus.DISABLED

    # 子开关关闭 -> disabled
    v_sub_off = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=1_770_000_000_000,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "trialSweep": {"enabled": False}}}},
    )
    assert unit.evaluate_eligibility(v_sub_off).status is TaskEligibilityStatus.DISABLED

    # 双开关开启 -> runnable（即使 battle.trial:sweep 的 trialsExhausted 为空）
    v_on = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=1_770_000_000_000,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "trialSweep": {"enabled": True}}}},
        daily_ledger={"trialsExhausted": {}},
    )
    assert unit.evaluate_eligibility(v_on).status is TaskEligibilityStatus.RUNNABLE


@pytest.mark.asyncio
async def test_trial_ad_sweep_three_dungeons_full_watch_and_daily_exhaustion() -> None:
    """三副本均为第 2 档紫色气泡 -> 逐个点击 (600, 600) 完播并核验进入第 3 档 -> 记 FinishScope.DAILY 且 0 黑名单命中。"""
    mod, (bundle, ctx, ledger), state = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "ad_purple_ready",
            "petExp": "ad_purple_ready",
        }
    )
    unit = mod.task_units()[0]
    report = await TaskPipelineExecutor().run_task_unit(unit, ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert report.outcome.made_progress is True
    assert state["claims_completed"] == 3
    assert ledger.wave_watched_count == 3

    bubble_clicks = [
        (x, y, r) for lbl, x, y, r in state["clicked_labels"] if "click_purple_bubble" in lbl
    ]
    assert len(bubble_clicks) == 3
    for x, y, r in bubble_clicks:
        assert (x, y) == (600.0, 600.0)
        assert r is not None and r <= 4.0

    # 验证当日台账与福利卡片贡献
    daily_st = ctx.get_module_daily_state("battle.trial.adSweep")
    assert daily_st.get("exhaustedToday") is True
    assert daily_st.get("claimedCount") == 3
    card = mod.build_card(ctx)
    assert card is not None and card.card_name == "福利"
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_trial_ad_sweep_vip_toast_shortcut_does_not_consume_wave_budget() -> None:
    """VIP 免广短路（无模态飘字，>=1.5s 后连续 2 帧 shortcut_probe 证实进入第 3 档）：不扣波次预算且正常日清。"""
    mod, (bundle, ctx, ledger), state = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "diamond_exhausted",
            "petExp": "diamond_exhausted",
        },
        ad_mode="vip_shortcut",
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 1,
                    "trialSweep": {"enabled": True},
                }
            }
        },
    )
    unit = mod.task_units()[0]
    report = await TaskPipelineExecutor().run_task_unit(unit, ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert report.outcome.made_progress is True
    # 免广短路绝不扣减波次预算
    assert ledger.wave_watched_count == 0
    prog = ledger.get_task_progress("battle.trial.adSweep:claim")
    assert prog is not None and prog.shortcut_claims_today == 1
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
@pytest.mark.parametrize("free_trial_enabled", [True, False])
async def test_trial_ad_sweep_never_usurps_free_green_sweep_and_never_marks_daily(
    free_trial_enabled: bool,
) -> None:
    """遇第 1 档未耗尽纯免费态严禁越权代点免费扫荡；无论 battle.trial.enabled 开/关均绝不误标 FinishScope.DAILY。"""
    mod, (bundle, ctx, _ledger), state = _build_trial_ad_env(
        tab_states={
            "heroExp": "free_green",
            "forge": "ad_purple_ready",
            "petExp": "diamond_exhausted",
        },
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "trialSweep": {"enabled": True},
                }
            },
            "battle": {"trial": {"enabled": free_trial_enabled}},
        },
    )
    unit = mod.task_units()[0]
    report = await TaskPipelineExecutor().run_task_unit(unit, ctx)

    if free_trial_enabled:
        assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
        assert report.outcome.persistent_schedule is False
        assert report.outcome.wake_at_ms is not None
    else:
        assert report.outcome.status is TaskOutcomeStatus.COMPLETED
        assert report.outcome.finish_scope is FinishScope.CYCLE
    # 严禁点击免费扫荡点 (670, 650)
    assert all((x, y) != (670.0, 650.0) for _, x, y, _ in state["clicked_labels"])
    # forge 的广告应已正常领取，但 heroExp 仍为第 1 档 -> 绝不标当日耗尽
    assert state["claims_completed"] == 1
    daily_st = ctx.get_module_daily_state("battle.trial.adSweep")
    assert daily_st.get("exhaustedToday") is not True
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_trial_ad_sweep_wave_budget_soft_preempt_unavailable_and_external_jump() -> None:
    """验证波次限流 CYCLE 让出、单条完播后软抢占、AD_UNAVAILABLE 冷却/3连败降级，以及外跳零点击熔断。"""
    from backend.engine.rewarded_ad_ledger import (
        AD_UNAVAILABLE_TASK_COOLDOWN_MS,
        RewardedAdSessionLedger,
    )
    from backend.engine.safety_runtime import CircuitBreakerTrippedError
    from backend.vision.hud_gate import FaultCode

    # 1. maxPerWake=1 波次限流：看 1 条后以 CYCLE 让出，绝不误标 DAILY
    mod1, (_, ctx1, ledger1), st1 = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "ad_purple_ready",
            "petExp": "ad_purple_ready",
        },
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 1,
                    "trialSweep": {"enabled": True},
                }
            }
        },
    )
    rep1 = await TaskPipelineExecutor().run_task_unit(mod1.task_units()[0], ctx1)
    assert rep1.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep1.outcome.finish_scope is FinishScope.CYCLE
    assert rep1.outcome.made_progress is True
    assert st1["claims_completed"] == 1
    assert ledger1.is_wave_budget_exhausted(ctx1.desired_config) is True

    # 2. 单条完播后检查 ctx.should_preempt() -> PREEMPTED 立即撤退
    mod2, (_, ctx2, _), st2 = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "ad_purple_ready",
            "petExp": "ad_purple_ready",
        },
        preempt_after_claims=1,
    )
    rep2 = await TaskPipelineExecutor().run_task_unit(mod2.task_units()[0], ctx2)
    assert rep2.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert rep2.outcome.made_progress is True
    assert st2["claims_completed"] == 1

    # 3. AD_UNAVAILABLE：前 2 次返回非持久 WAITING_SCHEDULE(15m)，冷却期内拦截，到期第 3 次转 DEGRADED 并挂 30m 池冷却
    from backend.engine.rewarded_ad_ledger import AD_POOL_COOLDOWN_MS

    shared_ledger = RewardedAdSessionLedger(epoch="ep-unavail")
    run_ms = 1_770_000_000_000
    for attempt in range(1, 4):
        mod_u, (_, ctx_u, _), _ = _build_trial_ad_env(
            tab_states={
                "heroExp": "ad_purple_ready",
                "forge": "diamond_exhausted",
                "petExp": "diamond_exhausted",
            },
            ad_mode="unavailable",
            ad_ledger=shared_ledger,
            start_wall_ms=run_ms,
        )
        t_before = ctx_u.now_ms()
        rep_u = await TaskPipelineExecutor().run_task_unit(mod_u.task_units()[0], ctx_u)
        if attempt < 3:
            assert rep_u.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
            assert rep_u.outcome.persistent_schedule is False
            assert rep_u.outcome.wake_at_ms is not None
            run_ms = int(rep_u.outcome.wake_at_ms) + 60_000
            assert rep_u.outcome.wake_at_ms is not None
            assert rep_u.outcome.wake_at_ms >= t_before + AD_UNAVAILABLE_TASK_COOLDOWN_MS
        else:
            assert rep_u.outcome.status is TaskOutcomeStatus.DEGRADED
            assert shared_ledger.pool_cooldown_until_ms is not None
            assert shared_ledger.pool_cooldown_until_ms >= t_before + AD_POOL_COOLDOWN_MS

    # 4. 非人工外跳 -> 零点击直接穿透全局安全熔断 AD_EXTERNAL_JUMP
    mod_j, (_, ctx_j, _), _ = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "diamond_exhausted",
            "petExp": "diamond_exhausted",
        },
        ad_mode="external_jump",
    )
    with pytest.raises(CircuitBreakerTrippedError) as exc_info:
        await TaskPipelineExecutor().run_task_unit(mod_j.task_units()[0], ctx_j)
    assert exc_info.value.breaker is not None
    assert exc_info.value.breaker.fault_code is FaultCode.AD_EXTERNAL_JUMP


@pytest.mark.asyncio
async def test_trial_ad_sweep_12h_recheck_resets_prior_exhausted_dungeons_and_rescans() -> None:
    """12 小时复检到期重新唤醒时，即使当日台账留有上一周期 3 本均耗尽记录，仍须重扫全部 3 本试炼页签。"""
    from backend.engine.core.contracts import EligibilityView, TaskEligibilityStatus
    from backend.engine.rewarded_ad_ledger import (
        AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
        AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    )

    t0 = 1_770_000_000_000
    mod, (bundle, ctx, _ledger), state = _build_trial_ad_env(
        tab_states={
            "heroExp": "ad_purple_ready",
            "forge": "ad_purple_ready",
            "petExp": "ad_purple_ready",
        },
        start_wall_ms=t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
    )
    unit = mod.task_units()[0]
    # 模拟上一周期已将三本试炼标记为已耗尽且写入了 12h 复检冷却
    await ctx.update_module_daily_state(
        "battle.trial.adSweep",
        {
            "dungeonsExhausted": {"heroExp": True, "forge": True, "petExp": True},
            "claimedCount": 0,
            "dailyLimit": 3,
            "exhaustedToday": True,
            "recheckDueAtMs": t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
        },
    )
    ctx.runtime_state = {
        "cooldowns": {
            f"battle.trial.adSweep:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": (
                t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS
            )
        }
    }

    # 到期前处于持久化冷却
    elig_before = unit.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS - 1_000,
            desired_config=ctx.desired_config,
            daily_ledger=ctx.daily_ledger,
            runtime_state=ctx.runtime_state,
        )
    )
    assert elig_before.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_before.persistent_schedule is True

    # 12 小时到期后可运行，且执行时重新扫描全部 3 个副本并完成扫荡
    elig_due = unit.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
            desired_config=ctx.desired_config,
            daily_ledger=ctx.daily_ledger,
            runtime_state=ctx.runtime_state,
        )
    )
    assert elig_due.status is TaskEligibilityStatus.RUNNABLE

    report = await TaskPipelineExecutor().run_task_unit(unit, ctx)
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.made_progress is True
    assert state["claims_completed"] == 3
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
