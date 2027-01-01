"""主线闯关挂机 2 小时收益激励广告任务（`battle.stage.adAfk:claim`）单元测试（Issue #177 / ADR-0023）。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.rewarded_ad_ledger import (
    AD_POOL_COOLDOWN_MS,
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    RewardedAdSessionLedger,
)
from backend.engine.safety_runtime import CircuitBreakerTrippedError
from backend.vision.calibration import DEFAULT_CALIBRATION
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, name: str) -> None:
    anchor = store.get_ui_anchor(name)
    ah, aw = anchor.image_bgr.shape[:2]
    x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr


def _paint_hsv_rect(
    frame: np.ndarray,
    rect: tuple[int, int, int, int],
    hsv_color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = rect
    bgr = cv2.cvtColor(np.uint8([[list(hsv_color)]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[y1:y2, x1:x2] = bgr


def _make_hangup_modal_frame(
    store: VisionTemplateStore,
    *,
    with_2h_bubble: bool,
    with_close_x: bool = True,
) -> np.ndarray:
    frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(55, 62, 84)
    )
    if with_close_x:
        _paste_anchor(frame, store, "hangup_close_x")
    if with_2h_bubble:
        # 紫色气泡 (675, 1251, 822, 1315) -> 147 * 64 = 9,408 purple px
        _paint_hsv_rect(frame, (675, 1251, 822, 1315), (145, 160, 190))
    return frame


def _build_stage_afk_env(
    *,
    initial_timer_text: str = "挂机时间:00:10 24(最多9小时)",
    has_bubble_after_reset: bool = True,
    ad_mode: str = "normal",
    modal_has_close_x: bool = True,
    desired_config: dict[str, Any] | None = None,
    ad_ledger: RewardedAdSessionLedger | None = None,
    start_wall_ms: int = 1_770_000_000_000,
) -> tuple[Any, Any, dict[str, Any]]:
    from backend.engine.modules.battle.stage_ad_afk import BattleStageAdAfkModule

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_stage = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(40, 70, 90)
    )
    f_modal_over = _make_hangup_modal_frame(
        store, with_2h_bubble=False, with_close_x=modal_has_close_x
    )
    f_modal_bubble = _make_hangup_modal_frame(
        store, with_2h_bubble=True, with_close_x=modal_has_close_x
    )
    f_modal_exhausted = _make_hangup_modal_frame(
        store, with_2h_bubble=False, with_close_x=modal_has_close_x
    )
    f_congrats = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(70, 65, 55)
    )
    f_ad = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(20, 20, 25)
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "timer_cleared": False,
        "bubble_claimed": not has_bubble_after_reset,
        "ad_polls": 0,
        "clicks": [],
        "verified_clicks": [],
        "free_claim_clicks": 0,
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_wall_ms,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_driver_click = bundle.ports.input_driver.click
    orig_verified_click = getattr(
        bundle.ports.input_driver, "click_verified_anchor", None
    )

    def _cap():
        base = orig_cap()
        sc = state["screen"]
        if sc == "hud":
            return base
        if sc == "stage":
            return type(base)(
                frame_bgr=f_stage,
                timestamp_s=base.timestamp_s,
                frame_id="stage_main",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "modal":
            if (
                not state["timer_cleared"]
                and initial_timer_text != "挂机时间:00:00:05(最多9小时)"
            ):
                img, fid = f_modal_over, "modal_over1min"
            elif not state["bubble_claimed"]:
                img, fid = f_modal_bubble, "modal_under1min_bubble"
            else:
                img, fid = f_modal_exhausted, "modal_under1min_exhausted"
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "free_congrats":
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id="free_congrats",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "ad_settlement":
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id="ad_settlement",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "ad_playing":
            state["ad_polls"] += 1
            if ad_mode == "external_jump" and state["ad_polls"] >= 1:
                bundle.activity_monitor.set_foreground_active(False)
            return type(base)(
                frame_bgr=f_ad,
                timestamp_s=base.timestamp_s,
                frame_id=f"ad_playing_{state['ad_polls']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        state["clicks"].append((label, float(x), float(y), safe_radius_px))
        orig_driver_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_stage" in label:
            state["screen"] = "stage"
        elif "open_hangup_tv" in label:
            state["screen"] = "modal"
        elif "free_claim_reset" in label:
            state["free_claim_clicks"] += 1
            state["timer_cleared"] = True
            state["screen"] = "free_congrats"
        elif "dismiss_free_congrats" in label:
            state["screen"] = "stage"
        elif "click_2h_ad_bubble" in label:
            state["ad_polls"] = 0
            if ad_mode == "vip_shortcut":
                state["bubble_claimed"] = True
                state["screen"] = "ad_settlement"
            else:
                state["screen"] = "ad_playing"
        elif "rewarded_ad:close" in label:
            if ad_mode != "no_transition":
                state["bubble_claimed"] = True
            state["screen"] = "ad_settlement"
        elif "rewarded_ad:dismiss" in label:
            state["screen"] = "modal"
        elif "red_back" in label or ":exit" in label:
            state["screen"] = "hud"

    def _vclick(
        proof: Any, *, safe_radius_px: float | None = None, label: str = ""
    ) -> Any:
        state["verified_clicks"].append(
            (label, proof.anchor_name, float(proof.x), float(proof.y))
        )
        res = orig_verified_click(proof, safe_radius_px=safe_radius_px, label=label)
        if proof.anchor_name == "hangup_close_x":
            state["screen"] = "stage"
        return res

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _click  # type: ignore[method-assign]
    if orig_verified_click is not None:
        bundle.ports.input_driver.click_verified_anchor = _vclick  # type: ignore[method-assign]

    def _ocr(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        fid = frame_id or ""
        if fid.startswith("ad_playing_"):
            if ad_mode == "unavailable":
                if roi_name == "ad_modal_center":
                    return [OcrLine("暂无广告", 0.99, (120, 200, 320, 240))]
                return []
            poll_idx = int(fid.rsplit("_", 1)[-1])
            if roi_name == "ad_left_pill_mask":
                if poll_idx <= 1:
                    return [OcrLine("广告 | 20秒后可获得奖励", 0.99, (20, 12, 340, 44))]
                return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
            if roi_name == "ad_right_pill_mask":
                return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
            return []
        if fid == "ad_settlement":
            if roi_name == "ad_settlement_footer":
                return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
            if roi_name == "ad_settlement_header":
                return [OcrLine("恭喜获得", 0.99, (160, 40, 360, 90))]
            return []
        if fid == "free_congrats":
            if roi_name in ("stage_afk_congrats_overlay", "ad_settlement_footer"):
                return [OcrLine("恭喜获得 点击任意区域关闭", 0.99, (100, 40, 420, 80))]
            return []
        if fid.startswith("modal_"):
            if roi_name == "stage_afk_title":
                return [OcrLine("挂机奖励", 1.0, (30, 14, 218, 67))]
            if roi_name == "stage_afk_timer":
                if fid == "modal_over1min":
                    return [OcrLine(initial_timer_text, 0.85, (18, 10, 550, 57))]
                return [OcrLine("挂机时间:00:00:05(最多9小时)", 0.9, (18, 14, 550, 55))]
            if roi_name == "stage_afk_2h_bubble":
                if fid == "modal_under1min_bubble":
                    return [OcrLine("2小时收益", 1.0, (40, 45, 156, 74))]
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
                    "stageAfkBonus": {"enabled": True},
                }
            },
            # 即使主线挂机门槛高达 8 小时，显式授权仍允许为 2 小时广告先领清零
            "battle": {"stage": {"afk": {"claimAfterHours": 8}}},
        }
    )
    ledger = (
        ad_ledger
        if ad_ledger is not None
        else RewardedAdSessionLedger(epoch="ep-stage-afk")
    )
    mod = BattleStageAdAfkModule()
    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config=cfg,
        module_services={"welfare.rewarded_ad.ledger": ledger},
    )
    return mod, (bundle, ctx, ledger), state


def test_stage_afk_descriptor_coordinates_timer_parser_and_switches() -> None:
    """校验元数据、零黑名单安全坐标、挂机时间兼容解析（含实机帧 14 空格冒号）与双开关门禁。"""
    from backend.engine.modules.battle.stage_ad_afk import (
        HANGUP_AD_2H_SAFE_CLICK_PT,
        HANGUP_FREE_CLAIM_BTN_PT,
        STAGE_BOTTOM_TAB_PT,
        STAGE_HANGUP_TV_PT,
        BattleStageAdAfkModule,
        parse_hangup_timer_seconds,
    )

    mod = BattleStageAdAfkModule()
    assert mod.descriptor.module_id == "battle.stage.adAfk"
    assert mod.descriptor.target_card == "福利"
    unit = mod.task_units()[0]
    td = unit.descriptor
    assert td.task_id == "battle.stage.adAfk:claim"
    assert td.default_tier is PriorityTier.P3
    assert td.preempt_withdrawal_timeout_ms == 90_000
    assert td.preemptible is True
    assert td.leaves_clean_hud is True

    # 全部安全坐标 0 命中 10 类付费硬黑名单
    for pt in (
        STAGE_BOTTOM_TAB_PT,
        STAGE_HANGUP_TV_PT,
        HANGUP_FREE_CLAIM_BTN_PT,
        HANGUP_AD_2H_SAFE_CLICK_PT,
    ):
        assert DEFAULT_CALIBRATION.check_forbidden_click(*pt) is None

    # 兼容实机 Apple Vision OCR 的计时器解析（任一冒号识别为空格，同时拒绝无分隔符纯数字）
    from backend.engine.shared.stage_afk import strip_hangup_timer_text

    assert parse_hangup_timer_seconds("挂机时间:00:10 24(最多9小时)") == 624
    assert parse_hangup_timer_seconds("挂机时间:02 28:20(最多9小时)") == 8900
    assert parse_hangup_timer_seconds("挂机时间:00:00:05(最多9小时)") == 5
    assert parse_hangup_timer_seconds("挂机时间:00 00 01(最多9小时)") == 1
    assert parse_hangup_timer_seconds("挂机时间:01:02:03") == 3723
    assert parse_hangup_timer_seconds("无时间文案") is None
    assert parse_hangup_timer_seconds("金币 12 34 56") is None
    assert parse_hangup_timer_seconds("数量 1200 34 56") is None
    assert strip_hangup_timer_text(
        "挂机时间:02 28:20(最多9小时)"
    ) == strip_hangup_timer_text("挂机时间:02:28:25(最多9小时)")

    v_off = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=1_770_000_000_000,
        desired_config={
            "welfare": {
                "rewardedAd": {"enabled": False, "stageAfkBonus": {"enabled": True}}
            }
        },
    )
    assert unit.evaluate_eligibility(v_off).status is TaskEligibilityStatus.DISABLED

    v_sub_off = EligibilityView(
        account_id=1,
        day_key="2026-12-19",
        now_ms=1_770_000_000_000,
        desired_config={
            "welfare": {
                "rewardedAd": {"enabled": True, "stageAfkBonus": {"enabled": False}}
            }
        },
    )
    assert unit.evaluate_eligibility(v_sub_off).status is TaskEligibilityStatus.DISABLED


@pytest.mark.asyncio
async def test_stage_afk_over_1min_resets_free_claim_then_watches_2h_ad_and_verifies_withdrawal() -> (
    None
):
    """挂机时长 >= 00:01:00 -> 显式授权先领免费清零(628, 1353) -> 消解恭喜获得 -> 重开弹窗 -> 点击 (712, 1295) 看广告 ->
    核验气泡消失写 FinishScope.DAILY -> 经 VerifiedAnchorProof('hangup_close_x') 关闭并红返回回干净 HUD。"""
    mod, (bundle, ctx, ledger), state = _build_stage_afk_env(
        initial_timer_text="挂机时间:00:10 24(最多9小时)",
        has_bubble_after_reset=True,
    )
    report = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert report.outcome.made_progress is True
    assert state["free_claim_clicks"] == 1
    assert ledger.wave_watched_count == 1

    clicks_by_lbl = {lbl: (x, y, r) for lbl, x, y, r in state["clicks"]}
    assert clicks_by_lbl["rewarded_ad:stage_afk:open_stage"][:2] == (85.0, 1610.0)
    assert clicks_by_lbl["rewarded_ad:stage_afk:free_claim_reset"][:2] == (
        628.0,
        1353.0,
    )
    assert clicks_by_lbl["rewarded_ad:stage_afk:click_2h_ad_bubble"][:2] == (
        712.0,
        1295.0,
    )
    assert any(
        anchor == "hangup_close_x" for _, anchor, _, _ in state["verified_clicks"]
    )
    assert (
        ctx.get_module_daily_state("battle.stage.adAfk").get("exhaustedToday") is True
    )
    assert mod.build_card(ctx).card_name == "福利"
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_stage_afk_under_1min_already_exhausted_marks_daily_noop() -> None:
    """挂机时长 < 00:01:00 且正向确认无紫色气泡与「2小时收益」文案 -> 零广告点击直接记当日已耗尽。"""
    mod, (bundle, ctx, ledger), state = _build_stage_afk_env(
        initial_timer_text="挂机时间:00:00:05(最多9小时)",
        has_bubble_after_reset=False,
    )
    report = await TaskPipelineExecutor().run_task_unit(mod.task_units()[0], ctx)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert report.outcome.made_progress is False
    assert state["free_claim_clicks"] == 0
    assert ledger.wave_watched_count == 0
    assert not any("click_2h_ad_bubble" in lbl for lbl, _, _, _ in state["clicks"])
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_stage_afk_vip_modal_shortcut_unavailable_missing_anchor_and_external_jump() -> (
    None
):
    """覆盖 VIP 免广短路（不扣预算）、缺少 hangup_close_x 拒绝进场、AD_UNAVAILABLE 冷却/3连败降级、以及外跳熔断。"""
    # 1. VIP 免广短路（点击气泡直接弹恭喜获得）：不扣波次预算且正常日清
    mod_vip, (bundle_vip, ctx_vip, ledger_vip), _ = _build_stage_afk_env(
        initial_timer_text="挂机时间:00:00:05(最多9小时)",
        has_bubble_after_reset=True,
        ad_mode="vip_shortcut",
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 1,
                    "stageAfkBonus": {"enabled": True},
                }
            }
        },
    )
    rep_vip = await TaskPipelineExecutor().run_task_unit(
        mod_vip.task_units()[0], ctx_vip
    )
    assert rep_vip.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_vip.outcome.persistent_schedule is True
    assert rep_vip.outcome.wake_at_ms is not None
    assert rep_vip.outcome.made_progress is True
    assert ledger_vip.wave_watched_count == 0
    bundle_vip.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. 缺失 hangup_close_x 模板锚点 -> 进场双锚点上下文证明失败转 DEGRADED，绝不进入 execute
    mod_bad, (_, ctx_bad, _), st_bad = _build_stage_afk_env(
        initial_timer_text="挂机时间:00:00:05(最多9小时)",
        modal_has_close_x=False,
    )
    rep_bad = await TaskPipelineExecutor().run_task_unit(
        mod_bad.task_units()[0], ctx_bad
    )
    assert rep_bad.outcome.status is TaskOutcomeStatus.DEGRADED
    assert not any("click_2h_ad_bubble" in lbl for lbl, _, _, _ in st_bad["clicks"])

    # 3. AD_UNAVAILABLE：前 2 次 15m 非持久退避，第 3 次转 DEGRADED 并触发 30m 共享广告池冷却
    shared_ledger = RewardedAdSessionLedger(epoch="ep-stage-unavail")
    run_ms = 1_770_000_000_000
    for attempt in range(1, 4):
        mod_u, (_, ctx_u, _), _ = _build_stage_afk_env(
            initial_timer_text="挂机时间:00:00:05(最多9小时)",
            has_bubble_after_reset=True,
            ad_mode="unavailable",
            ad_ledger=shared_ledger,
            start_wall_ms=run_ms,
        )
        t0 = ctx_u.now_ms()
        rep_u = await TaskPipelineExecutor().run_task_unit(mod_u.task_units()[0], ctx_u)
        if attempt < 3:
            assert rep_u.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
            assert rep_u.outcome.persistent_schedule is False
            assert rep_u.outcome.wake_at_ms is not None
            assert rep_u.outcome.wake_at_ms >= t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS
            run_ms = int(rep_u.outcome.wake_at_ms) + 60_000
        else:
            assert rep_u.outcome.status is TaskOutcomeStatus.DEGRADED
            assert shared_ledger.pool_cooldown_until_ms is not None
            assert shared_ledger.pool_cooldown_until_ms >= t0 + AD_POOL_COOLDOWN_MS

    # 4. 非人工外跳 -> 零点击穿透全局熔断 AD_EXTERNAL_JUMP
    mod_j, (_, ctx_j, _), _ = _build_stage_afk_env(
        initial_timer_text="挂机时间:00:00:05(最多9小时)",
        has_bubble_after_reset=True,
        ad_mode="external_jump",
    )
    with pytest.raises(CircuitBreakerTrippedError) as exc_info:
        await TaskPipelineExecutor().run_task_unit(mod_j.task_units()[0], ctx_j)
    assert exc_info.value.breaker is not None
    assert exc_info.value.breaker.fault_code is FaultCode.AD_EXTERNAL_JUMP


@pytest.mark.asyncio
async def test_stage_afk_enter_retries_popup_animation_and_accepts_ocr_jitter_title() -> (
    None
):
    """TDD 回归（实机问题 1）：
    1) enter() 点击挂机电视后第 1 帧仍在弹出动画（close_x=False, title='在化大ル'），
       第 2 帧弹出就位且艺术字 OCR 读作 '挂机头励' + hangup_close_x 命中 ->
       稳态重抓成功通过 enter()、正常执行 execute() 并通过 hangup_close_x 撤退；
    2) 免费领奖清零后重开挂机弹窗遇到 1 帧弹出动画过渡也能通过稳态重抓正常续跑。
    """
    from backend.engine.modules.battle.stage_ad_afk import BattleStageAdAfkModule

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_stage = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(40, 70, 90)
    )
    f_anim = _make_hangup_modal_frame(store, with_2h_bubble=False, with_close_x=False)
    f_modal_over = _make_hangup_modal_frame(
        store, with_2h_bubble=False, with_close_x=True
    )
    f_modal_bubble = _make_hangup_modal_frame(
        store, with_2h_bubble=True, with_close_x=True
    )
    f_modal_exhausted = _make_hangup_modal_frame(
        store, with_2h_bubble=False, with_close_x=True
    )
    f_congrats = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(70, 65, 55)
    )
    f_ad = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(20, 20, 25)
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "modal_open_polls": 0,
        "timer_cleared": False,
        "bubble_claimed": False,
        "verified_clicks": [],
    }
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.ports.input_driver.click
    orig_vclk = bundle.ports.input_driver.click_verified_anchor

    def _cap():
        base = orig_cap()
        sc = state["screen"]
        if sc == "hud":
            return base
        if sc == "stage":
            return type(base)(
                frame_bgr=f_stage,
                timestamp_s=base.timestamp_s,
                frame_id="stage_main",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "modal":
            state["modal_open_polls"] += 1
            if state["modal_open_polls"] == 1:
                return type(base)(
                    frame_bgr=f_anim,
                    timestamp_s=base.timestamp_s,
                    frame_id="modal_animating",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if not state["timer_cleared"]:
                img, fid = f_modal_over, "modal_over1min_jitter"
            elif not state["bubble_claimed"]:
                img, fid = f_modal_bubble, "modal_under1min_bubble_jitter"
            else:
                img, fid = f_modal_exhausted, "modal_under1min_exhausted_jitter"
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc in ("free_congrats", "ad_settlement"):
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id=sc,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=f_ad,
            timestamp_s=base.timestamp_s,
            frame_id="ad_ready",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_stage" in label:
            state["screen"] = "stage"
        elif "open_hangup_tv" in label:
            state["modal_open_polls"] = 0
            state["screen"] = "modal"
        elif "free_claim_reset" in label:
            state["timer_cleared"] = True
            state["screen"] = "free_congrats"
        elif "dismiss_free_congrats" in label:
            state["screen"] = "stage"
        elif "click_2h_ad_bubble" in label:
            state["screen"] = "ad_ready"
        elif "rewarded_ad:close" in label:
            state["bubble_claimed"] = True
            state["screen"] = "ad_settlement"
        elif "rewarded_ad:dismiss" in label:
            state["modal_open_polls"] = 2
            state["screen"] = "modal"
        elif ":exit" in label:
            state["screen"] = "hud"

    def _vclk(
        proof: Any, *, safe_radius_px: float | None = None, label: str = ""
    ) -> Any:
        state["verified_clicks"].append((label, proof.anchor_name))
        res = orig_vclk(proof, safe_radius_px=safe_radius_px, label=label)
        if proof.anchor_name == "hangup_close_x":
            state["screen"] = "stage"
        return res

    def _ocr(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        fid = frame_id or ""
        if fid == "modal_animating":
            if roi_name == "stage_afk_title":
                return [OcrLine("在化大ル", 0.52, (30, 14, 180, 60))]
            return []
        if fid.endswith("_jitter"):
            if roi_name == "stage_afk_title":
                return [OcrLine("挂机头励", 0.88, (30, 14, 218, 67))]
            if roi_name == "stage_afk_timer":
                if "over1min" in fid:
                    return [
                        OcrLine("挂机时间:00:10 24(最多9小时)", 0.85, (18, 10, 550, 57))
                    ]
                return [OcrLine("挂机时间:00:00:05(最多9小时)", 0.9, (18, 14, 550, 55))]
            if roi_name == "stage_afk_2h_bubble" and "bubble" in fid:
                return [OcrLine("2小时收益", 0.99, (40, 45, 156, 74))]
            return []
        if fid == "free_congrats" and roi_name == "stage_afk_congrats_overlay":
            return [OcrLine("恭喜获得 点击任意区域关闭", 0.99, (100, 40, 420, 80))]
        if fid == "ad_ready":
            if roi_name == "ad_left_pill_mask":
                return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
            if roi_name == "ad_right_pill_mask":
                return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
        if fid == "ad_settlement" and roi_name == "ad_settlement_footer":
            return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    bundle.ports.input_driver.click_verified_anchor = _vclk  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    ctx = TaskExecutionContext.standalone(
        ports=bundle.ports,
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "stageAfkBonus": {"enabled": True},
                }
            }
        },
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-stage-anim-jitter")},
    )
    report = await TaskPipelineExecutor().run_task_unit(
        BattleStageAdAfkModule().task_units()[0], ctx
    )
    assert report.entry_result is not None
    assert report.entry_result.verified is True
    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms is not None
    assert report.outcome.made_progress is True
    assert any(anchor == "hangup_close_x" for _, anchor in state["verified_clicks"])
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_title", ["", "充值礼包"])
async def test_stage_afk_rejects_empty_or_unrelated_modal_on_enter_and_withdraw(
    bad_title: str,
) -> None:
    """TDD 回归（实机问题 1 负向双锚点防线）：标题为空或无关弹窗（如 '充值礼包'）时，
    即使 hangup_close_x 模板命中，enter() 必须严格拒绝且 withdraw() 绝不点击 hangup_close_x。
    """
    from backend.engine.modules.battle.stage_ad_afk import (
        HANGUP_CLOSE_X_PT,
        BattleStageAdAfkClaimTask,
    )
    from backend.engine.core.contracts import WithdrawReason

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_stage = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(40, 70, 90)
    )
    f_unrelated = _make_hangup_modal_frame(
        store, with_2h_bubble=False, with_close_x=True
    )

    st = {"screen": "hud"}
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.ports.input_driver.click
    orig_vclk = bundle.ports.input_driver.click_verified_anchor
    verified_anchors: list[str] = []

    def _cap():
        base = orig_cap()
        if st["screen"] == "hud":
            return base
        if st["screen"] == "stage":
            return type(base)(
                frame_bgr=f_stage,
                timestamp_s=base.timestamp_s,
                frame_id="stage_main",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=f_unrelated,
            timestamp_s=base.timestamp_s,
            frame_id="unrelated_modal",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_stage" in label:
            st["screen"] = "stage"
        elif "open_hangup_tv" in label:
            st["screen"] = "unrelated"
        elif ":exit" in label:
            st["screen"] = "hud"

    def _vclk(
        proof: Any, *, safe_radius_px: float | None = None, label: str = ""
    ) -> Any:
        verified_anchors.append(str(proof.anchor_name))
        return orig_vclk(proof, safe_radius_px=safe_radius_px, label=label)

    def _ocr(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if (
            frame_id == "unrelated_modal"
            and roi_name == "stage_afk_title"
            and bad_title
        ):
            return [OcrLine(bad_title, 0.99, (30, 14, 218, 67))]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    bundle.ports.input_driver.click_verified_anchor = _vclk  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    ctx = TaskExecutionContext.standalone(ports=bundle.ports)
    ctx.post_click_settle_s = 0.0
    unit = BattleStageAdAfkClaimTask()
    entry = await unit.enter(ctx)
    assert entry.verified is False

    # 停留在无关弹窗上调用 withdraw()，绝不点击 hangup_close_x
    st["screen"] = "unrelated"
    await unit.withdraw(ctx, reason=WithdrawReason.RECOVERABLE_ERROR)
    assert "hangup_close_x" not in verified_anchors
    assert all(
        not (
            abs(c.x - HANGUP_CLOSE_X_PT[0]) < 20.0
            and abs(c.y - HANGUP_CLOSE_X_PT[1]) < 20.0
        )
        for c in bundle.raw_input.clicks
    )
