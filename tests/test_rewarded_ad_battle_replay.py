"""挑战域（试炼副本 + 主线闯关挂机 2 小时收益）标定帧 `10..16` 共 7 帧实机离线回放（Issue #177 / ADR-0023）。

- 实机 PNG 夹具经 `tests/helpers/rewarded_ad_fixtures.py` 的 `load_rewarded_ad_calibration_frames()` 读取；
- 独立 OCR 转录 `tests/fixtures/rewarded_ad_battle_ocr_transcripts.json` 由本机 macOS Apple Vision 真实录制；
- 覆盖 4 帧试炼三档正交态（`10..13`）+ 3 帧闯关挂机弹窗三态（`14..16`），并验证全部 10 类付费硬黑名单 0 命中。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.modules.battle._trial_layout import (
    TRIAL_AD_PURPLE_BUBBLE_PT,
    TRIAL_FREE_SWEEP_BTN_PT,
    TRIAL_TAB_SPECS,
    TrialTopRowState,
    classify_trial_top_row,
)
from backend.engine.modules.battle.stage_ad_afk import (
    HANGUP_AD_2H_SAFE_CLICK_PT,
    HANGUP_FREE_CLAIM_BTN_PT,
    STAGE_BOTTOM_TAB_PT,
    STAGE_HANGUP_TV_PT,
    BattleStageAdAfkModule,
    inspect_hangup_modal,
)
from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.vision.calibration import DEFAULT_CALIBRATION
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.rewarded_ad_fixtures import (
    load_rewarded_ad_calibration_frames,
    requires_rewarded_ad_fixtures,
)
from tests.helpers.task_contract_matrix import (
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)

pytestmark = requires_rewarded_ad_fixtures

TRANSCRIPT_PATH = Path(__file__).resolve().parent / "fixtures" / "rewarded_ad_battle_ocr_transcripts.json"

BATTLE_CALIBRATION_FRAME_IDS: tuple[str, ...] = (
    "10_trial_state1_free_green_heroExp",
    "11_trial_state1_free_green_petExp",
    "12_trial_state2_purple_bubble_ready",
    "13_trial_state3_diamond_exhausted",
    "14_stage_afk_before_claim_over1min",
    "15_stage_afk_under1min_2h_bubble",
    "16_stage_afk_exhausted_under1min",
)


def _load_battle_transcripts() -> dict[str, Any]:
    return json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))


def _ocr_text_from_transcript(transcripts: dict[str, Any], frame_id: str, roi_name: str) -> str:
    entries = transcripts["frames"].get(frame_id, {}).get(roi_name, [])
    return " ".join(str(item[0]).strip() for item in entries if str(item[0]).strip())


def test_battle_calibration_frames_10_to_16_and_transcripts_complete() -> None:
    """校验 7 帧实机标定夹具（10..16）与 Apple Vision 独立转录 JSON 完整齐备，且全部静态安全点 0 命中 10 类黑名单。"""
    cal_frames = load_rewarded_ad_calibration_frames()
    transcripts = _load_battle_transcripts()

    assert set(BATTLE_CALIBRATION_FRAME_IDS) <= set(cal_frames.keys())
    assert set(BATTLE_CALIBRATION_FRAME_IDS) <= set(transcripts["frames"].keys())
    for fid in BATTLE_CALIBRATION_FRAME_IDS:
        assert cal_frames[fid].shape == (1674, 894, 3)

    all_safe_pts = [
        TRIAL_FREE_SWEEP_BTN_PT,
        TRIAL_AD_PURPLE_BUBBLE_PT,
        *(pt for _, _, pt in TRIAL_TAB_SPECS),
        STAGE_BOTTOM_TAB_PT,
        STAGE_HANGUP_TV_PT,
        HANGUP_FREE_CLAIM_BTN_PT,
        HANGUP_AD_2H_SAFE_CLICK_PT,
    ]
    for pt in all_safe_pts:
        assert DEFAULT_CALIBRATION.check_forbidden_click(*pt) is None


@pytest.mark.parametrize("frame_id", BATTLE_CALIBRATION_FRAME_IDS)
def test_real_calibration_frame_10_to_16_exact_classification(frame_id: str) -> None:
    """逐帧离线回放标定帧 10..16：
    - 10/11 判 FREE_GREEN；12 判 AD_PURPLE_READY；13 判 DIAMOND_EXHAUSTED（且均命中 red_back_btn、绝不误判挂机弹窗）；
    - 14 判挂机时间 >=60s；15 判 <60s 且紫色 2 小时气泡就绪；16 判 <60s 且气泡已耗尽（均通过双锚点验真、绝不误判试炼三态）。
    """
    cal_frames = load_rewarded_ad_calibration_frames()
    transcripts = _load_battle_transcripts()
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(frames=[(frame_id, cal_frames[frame_id])], template_store=store)
    img = cal_frames[frame_id]

    trial_cls = classify_trial_top_row(
        img,
        bubble_ocr_text=_ocr_text_from_transcript(transcripts, frame_id, "trial_purple_bubble"),
        sweep_ocr_text=_ocr_text_from_transcript(transcripts, frame_id, "trial_sweep_btn"),
    )
    red_back_ok = bundle.ports.vision.match_ui_anchor(img, "red_back_btn").matched
    hangup_close_ok = bundle.ports.vision.match_ui_anchor(img, "hangup_close_x").matched
    stage_insp = inspect_hangup_modal(
        img,
        title_text=_ocr_text_from_transcript(transcripts, frame_id, "stage_afk_title"),
        timer_text=_ocr_text_from_transcript(transcripts, frame_id, "stage_afk_timer"),
        bubble_text=_ocr_text_from_transcript(transcripts, frame_id, "stage_afk_2h_bubble"),
        close_x_matched=hangup_close_ok,
    )

    if frame_id in ("10_trial_state1_free_green_heroExp", "11_trial_state1_free_green_petExp"):
        assert red_back_ok is True
        assert trial_cls.state is TrialTopRowState.FREE_GREEN
        assert trial_cls.green_px >= 6_000 and trial_cls.blue_px <= 500 and trial_cls.purple_px < 200
        assert "扫荡" in trial_cls.sweep_ocr_text
        assert stage_insp.context_verified is False
    elif frame_id == "12_trial_state2_purple_bubble_ready":
        assert red_back_ok is True
        assert trial_cls.state is TrialTopRowState.AD_PURPLE_READY
        assert trial_cls.green_px == 0 and trial_cls.blue_px >= 8_000 and trial_cls.purple_px >= 900
        assert stage_insp.context_verified is False
    elif frame_id == "13_trial_state3_diamond_exhausted":
        assert red_back_ok is True
        assert trial_cls.state is TrialTopRowState.DIAMOND_EXHAUSTED
        assert trial_cls.green_px == 0 and trial_cls.blue_px >= 8_000 and trial_cls.purple_px < 200
        assert stage_insp.context_verified is False
    elif frame_id == "14_stage_afk_before_claim_over1min":
        assert stage_insp.context_verified is True
        assert stage_insp.title_matched is True and stage_insp.close_x_matched is True
        assert stage_insp.elapsed_seconds == 624
        assert stage_insp.bubble_ready is False
        assert trial_cls.state is TrialTopRowState.UNKNOWN
    elif frame_id == "15_stage_afk_under1min_2h_bubble":
        assert stage_insp.context_verified is True
        assert stage_insp.elapsed_seconds == 5
        assert stage_insp.purple_px >= 900
        assert "2小时收益" in stage_insp.bubble_ocr_text
        assert stage_insp.bubble_ready is True
        assert stage_insp.bubble_absent_confirmed is False
        assert trial_cls.state is TrialTopRowState.UNKNOWN
    elif frame_id == "16_stage_afk_exhausted_under1min":
        assert stage_insp.context_verified is True
        assert stage_insp.elapsed_seconds == 4
        assert stage_insp.purple_px < 200
        assert stage_insp.bubble_ready is False
        assert stage_insp.bubble_absent_confirmed is True
        assert trial_cls.state is TrialTopRowState.UNKNOWN


@pytest.mark.asyncio
async def test_end_to_end_real_frames_12_13_trial_ad_sweep_and_14_15_16_stage_afk_replay() -> None:
    """使用真实实机 PNG 标定帧（12/13 与 14/15/16）+ 真实录制转录端到端驱动两个新任务，验证 0 黑名单命中。"""
    cal_frames = load_rewarded_ad_calibration_frames()
    transcripts = _load_battle_transcripts()
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(25, 25, 30))
    f_stage = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(40, 70, 90))

    # --- A. 试炼广告扫荡：实机帧 12 (紫色气泡待看) -> 完播 -> 实机帧 13 (第3档钻石态) ---
    trial_state: dict[str, Any] = {
        "screen": "hud",
        "tab": "heroExp",
        "tab_fid": {
            "heroExp": "12_trial_state2_purple_bubble_ready",
            "forge": "13_trial_state3_diamond_exhausted",
            "petExp": "13_trial_state3_diamond_exhausted",
        },
        "ad_polls": 0,
    }
    b_trial = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    orig_cap_t = b_trial.window.capture_frame
    orig_clk_t = b_trial.ports.input_driver.click

    def _cap_t():
        base = orig_cap_t()
        if trial_state["screen"] == "hud":
            return base
        if trial_state["screen"] == "ad":
            trial_state["ad_polls"] += 1
            return type(base)(
                frame_bgr=f_ad,
                timestamp_s=base.timestamp_s,
                frame_id=f"ad_t_{trial_state['ad_polls']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        fid = trial_state["tab_fid"][trial_state["tab"]]
        return type(base)(
            frame_bgr=cal_frames[fid],
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk_t(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk_t(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_trial_drawer" in label:
            trial_state["screen"] = "panel"
        elif "select_heroExp" in label:
            trial_state["tab"] = "heroExp"
        elif "select_forge" in label:
            trial_state["tab"] = "forge"
        elif "select_petExp" in label:
            trial_state["tab"] = "petExp"
        elif "click_purple_bubble" in label:
            trial_state["ad_polls"] = 0
            trial_state["screen"] = "ad"
        elif "rewarded_ad:close" in label:
            trial_state["tab_fid"][trial_state["tab"]] = "13_trial_state3_diamond_exhausted"
            trial_state["screen"] = "panel"
        elif ":exit" in label:
            trial_state["screen"] = "hud"

    def _ocr_t(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        fid = frame_id or ""
        if fid.startswith("ad_t_"):
            if roi_name == "ad_left_pill_mask":
                return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
            if roi_name == "ad_right_pill_mask":
                return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
            return []
        key = (
            "trial_sweep_btn"
            if (roi_name and roi_name.endswith("_sweep_btn"))
            else ("trial_purple_bubble" if (roi_name and roi_name.endswith("_purple_bubble")) else roi_name)
        )
        return [
            OcrLine(text=row[0], confidence=float(row[1]), bbox=tuple(int(v) for v in row[2]))  # type: ignore[arg-type]
            for row in transcripts["frames"].get(fid, {}).get(key or "", [])
        ]

    b_trial.window.capture_frame = _cap_t  # type: ignore[method-assign]
    b_trial.ports.input_driver.click = _clk_t  # type: ignore[method-assign]
    b_trial.ocr._resolver = _ocr_t

    ctx_t = TaskExecutionContext.standalone(
        ports=b_trial.ports,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "trialSweep": {"enabled": True}}}},
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-replay-trial")},
    )
    rep_t = await TaskPipelineExecutor().run_task_unit(BattleTrialAdSweepModule().task_units()[0], ctx_t)
    assert rep_t.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_t.outcome.persistent_schedule is True
    assert rep_t.outcome.wake_at_ms is not None
    assert rep_t.outcome.made_progress is True
    b_trial.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # --- B. 闯关挂机 2 小时收益：实机帧 14 (>=1min) -> 免费清零 -> 实机帧 15 (<1min 紫色气泡) -> 完播 -> 实机帧 16 (耗尽) ---
    stage_state: dict[str, Any] = {"screen": "hud", "modal_fid": "14_stage_afk_before_claim_over1min"}
    b_stage = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    orig_cap_s = b_stage.window.capture_frame
    orig_clk_s = b_stage.ports.input_driver.click
    orig_vclk_s = b_stage.ports.input_driver.click_verified_anchor

    def _cap_s():
        base = orig_cap_s()
        sc = stage_state["screen"]
        if sc == "hud":
            return base
        if sc == "stage":
            return type(base)(
                frame_bgr=f_stage,
                timestamp_s=base.timestamp_s,
                frame_id="stage_bg",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if sc == "modal":
            fid = stage_state["modal_fid"]
            return type(base)(
                frame_bgr=cal_frames[fid],
                timestamp_s=base.timestamp_s,
                frame_id=fid,
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return type(base)(
            frame_bgr=f_ad,
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk_s(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk_s(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_stage" in label:
            stage_state["screen"] = "stage"
        elif "open_hangup_tv" in label:
            stage_state["screen"] = "modal"
        elif "free_claim_reset" in label:
            stage_state["modal_fid"] = "15_stage_afk_under1min_2h_bubble"
            stage_state["screen"] = "free_congrats"
        elif "dismiss_free_congrats" in label:
            stage_state["screen"] = "stage"
        elif "click_2h_ad_bubble" in label:
            stage_state["screen"] = "ad_ready"
        elif "rewarded_ad:close" in label:
            stage_state["modal_fid"] = "16_stage_afk_exhausted_under1min"
            stage_state["screen"] = "ad_settlement"
        elif "rewarded_ad:dismiss" in label:
            stage_state["screen"] = "modal"
        elif ":exit" in label:
            stage_state["screen"] = "hud"

    def _vclk_s(proof: Any, *, safe_radius_px: float | None = None, label: str = "") -> Any:
        res = orig_vclk_s(proof, safe_radius_px=safe_radius_px, label=label)
        if proof.anchor_name == "hangup_close_x":
            stage_state["screen"] = "stage"
        return res

    def _ocr_s(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        fid = frame_id or ""
        if fid == "ad_ready":
            if roi_name == "ad_left_pill_mask":
                return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
            if roi_name == "ad_right_pill_mask":
                return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
            return []
        if fid == "ad_settlement":
            if roi_name == "ad_settlement_footer":
                return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
            return []
        if fid == "free_congrats":
            if roi_name == "stage_afk_congrats_overlay":
                return [OcrLine("恭喜获得", 0.99, (100, 40, 260, 80))]
            return []
        return [
            OcrLine(text=row[0], confidence=float(row[1]), bbox=tuple(int(v) for v in row[2]))  # type: ignore[arg-type]
            for row in transcripts["frames"].get(fid, {}).get(roi_name or "", [])
        ]

    b_stage.window.capture_frame = _cap_s  # type: ignore[method-assign]
    b_stage.ports.input_driver.click = _clk_s  # type: ignore[method-assign]
    b_stage.ports.input_driver.click_verified_anchor = _vclk_s  # type: ignore[method-assign]
    b_stage.ocr._resolver = _ocr_s

    ctx_s = TaskExecutionContext.standalone(
        ports=b_stage.ports,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "stageAfkBonus": {"enabled": True}}}},
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-replay-stage")},
    )
    rep_s = await TaskPipelineExecutor().run_task_unit(BattleStageAdAfkModule().task_units()[0], ctx_s)
    assert rep_s.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_s.outcome.persistent_schedule is True
    assert rep_s.outcome.wake_at_ms is not None
    assert rep_s.outcome.made_progress is True
    b_stage.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
