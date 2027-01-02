"""实机标定夹具 `01..09` 共 9 帧离线回放验真（Issue #176 / ADR-0023，0 skipped）。

独立消费 `tests/fixtures/rewarded_ad_shop_recruit_ocr_transcripts.json`（本机 Apple Vision 真实录制），
与并行工单 #177 零文件冲突。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EntryVerificationResult,
    TaskOutcomeStatus,
)
from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitClaimTask
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_SAFE_PT,
    HERO_BOTTOM_TAB_PT,
    HERO_MAIN_RECRUIT_BTN_ROI,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_SAFE_PT,
    RECRUIT_TV_SAFE_CLICK_PT,
    HeroAdRecruitClaimTask,
    probe_recruit_tv,
    verify_recruit_panel_context,
)
from backend.engine.modules.welfare.ad_shop import (
    AD_SHOP_ITEM_SPECS,
    SHOP_DRAG_FROM_PT,
    SHOP_DRAG_TO_PT,
    SHOP_PLATFORM_CLICK_PT,
    SHOP_TAB2_ADSHOP_PT,
    TASK_CLIPBOARD_PT,
    TASKBOARD_DISCOUNT_SHOP_GOTO_PT,
    TRADE_PORT_SHORTCUT_PT,
    WelfareAdShopClaimTask,
    classify_ad_shop_slot,
    locate_taskboard_discount_shop_goto,
    verify_ad_shop_context,
)
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.vision.calibration import DEFAULT_CALIBRATION
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.testing import FixtureOcrBackend, OfflinePlatformBundle, build_offline_platform_ports
from tests.helpers.rewarded_ad_fixtures import (
    load_rewarded_ad_all_frames,
    load_rewarded_ad_calibration_frames,
    register_recorded_ocr,
    requires_rewarded_ad_fixtures,
)

pytestmark = requires_rewarded_ad_fixtures

TRANSCRIPT_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "rewarded_ad_shop_recruit_ocr_transcripts.json"
)

EXPECTED_01_TO_09_FRAME_IDS: tuple[str, ...] = (
    "01_shop_nav_taskboard_goto",
    "02_shop_nav_after_trade_drag",
    "03_shop_tab1_discount_negative",
    "04_shop_tab2_adshop_6of6_available",
    "05_shop_tab2_adshop_6of6_sold_out",
    "06_hero_main_recruit_entry",
    "07_hero_recruit_0of3_available",
    "08_antique_recruit_0of3_available",
    "09_antique_recruit_3of3_exhausted",
)


def _load_shop_recruit_transcripts() -> dict:
    return json.loads(TRANSCRIPT_PATH.read_text(encoding="utf-8"))


def _register_transcripts(ocr: FixtureOcrBackend) -> None:
    data = _load_shop_recruit_transcripts()
    roi_names = tuple(data["rois"].keys())
    for fid, per_roi in data["frames"].items():
        for roi_name in roi_names:
            lines = [
                OcrLine(text=text, confidence=float(conf), bbox=tuple(int(v) for v in bbox))  # type: ignore[arg-type]
                for text, conf, bbox in per_roi.get(roi_name, [])
            ]
            ocr.register(fid, roi_name, lines)


def _bundle_for(frame_ids: list[str]) -> OfflinePlatformBundle:
    cal = load_rewarded_ad_calibration_frames()
    seq = [(fid, cal[fid]) for fid in frame_ids]
    bundle = build_offline_platform_ports(frames=seq, jitter_scale=0.0)
    _register_transcripts(bundle.ocr)
    return bundle


def test_transcripts_and_calibration_cover_all_9_frames_01_to_09() -> None:
    cal = load_rewarded_ad_calibration_frames()
    transcripts = _load_shop_recruit_transcripts()
    for fid in EXPECTED_01_TO_09_FRAME_IDS:
        assert fid in cal, f"missing calibration PNG: {fid}"
        assert cal[fid].shape == (1674, 894, 3)
        assert fid in transcripts["frames"], f"missing transcript for: {fid}"


def test_all_shop_and_recruit_direct_safe_click_points_zero_hit_10_forbidden_zones() -> None:
    all_pts = {
        "trade_port_shortcut": TRADE_PORT_SHORTCUT_PT,
        "shop_drag_from": SHOP_DRAG_FROM_PT,
        "shop_drag_to": SHOP_DRAG_TO_PT,
        "shop_platform": SHOP_PLATFORM_CLICK_PT,
        "task_clipboard": TASK_CLIPBOARD_PT,
        "taskboard_discount_goto": TASKBOARD_DISCOUNT_SHOP_GOTO_PT,
        "shop_tab2_adshop": SHOP_TAB2_ADSHOP_PT,
        "hero_bottom_tab": HERO_BOTTOM_TAB_PT,
        "hero_recruit_enter": HERO_RECRUIT_ENTER_SAFE_PT,
        "hero_tab": HERO_TAB_SAFE_PT,
        "antique_tab": ANTIQUE_TAB_SAFE_PT,
        "recruit_tv": RECRUIT_TV_SAFE_CLICK_PT,
        **{f"ad_shop_slot_{s.key}": s.safe_click_pt for s in AD_SHOP_ITEM_SPECS},
    }
    for name, (x, y) in all_pts.items():
        hit = DEFAULT_CALIBRATION.check_forbidden_click(x, y, exempt_zones=frozenset())
        assert hit is None, f"{name} ({x}, {y}) hit forbidden zone {hit}"


@pytest.mark.parametrize("frame_id", EXPECTED_01_TO_09_FRAME_IDS)
def test_real_calibration_frame_01_to_09_classification_and_negative_rejection(frame_id: str) -> None:
    bundle = _bundle_for([frame_id])
    ctx = TaskExecutionContext.standalone(ports=bundle.ports)
    frame: CapturedFrame = bundle.ports.window.capture_frame()

    ad_proof = verify_ad_shop_context(ctx, frame)
    hero_proof = verify_recruit_panel_context(ctx, frame, target="hero")
    antique_proof = verify_recruit_panel_context(ctx, frame, target="antique")

    if frame_id == "01_shop_nav_taskboard_goto":
        assert ad_proof.verified is False
        assert hero_proof.verified is False
        assert antique_proof.verified is False
        goto_pt = locate_taskboard_discount_shop_goto(ctx, frame)
        assert goto_pt is not None
        assert goto_pt[0] == pytest.approx(TASKBOARD_DISCOUNT_SHOP_GOTO_PT[0], abs=1.0)
        assert 820.0 <= goto_pt[1] <= 856.0
        assert DEFAULT_CALIBRATION.check_forbidden_click(goto_pt[0], goto_pt[1], exempt_zones=frozenset()) is None

    elif frame_id == "02_shop_nav_after_trade_drag":
        assert ad_proof.verified is False
        assert hero_proof.verified is False
        assert antique_proof.verified is False

    elif frame_id == "03_shop_tab1_discount_negative":
        # 折扣商店负样本必须 100% 拒绝！
        assert ad_proof.verified is False
        assert ad_proof.sat_anchor_ok is False
        assert ad_proof.sat_delta < -50.0
        assert ad_proof.footer_anchor_ok is False
        assert "免费刷新" in ad_proof.negative_hits
        assert any(kw in ad_proof.negative_hits for kw in ("4折", "6折", "8折"))

    elif frame_id == "04_shop_tab2_adshop_6of6_available":
        assert ad_proof.verified is True
        assert ad_proof.sat_delta >= 50.0
        assert ad_proof.footer_anchor_ok is True
        assert ad_proof.negative_hits == ()
        for spec in AD_SHOP_ITEM_SPECS:
            state, text = classify_ad_shop_slot(ctx, frame, spec)
            assert state == "available", f"{spec.key} expected available, got {state} ({text!r})"

    elif frame_id == "05_shop_tab2_adshop_6of6_sold_out":
        assert ad_proof.verified is True
        assert ad_proof.sat_delta >= 50.0
        assert ad_proof.footer_anchor_ok is True
        assert ad_proof.negative_hits == ()
        for spec in AD_SHOP_ITEM_SPECS:
            state, text = classify_ad_shop_slot(ctx, frame, spec)
            assert state == "sold_out", f"{spec.key} expected sold_out, got {state} ({text!r})"

    elif frame_id == "06_hero_main_recruit_entry":
        assert ad_proof.verified is False
        assert hero_proof.verified is False
        assert antique_proof.verified is False
        lines = bundle.ports.vision.ocr_roi(
            frame.frame_bgr, HERO_MAIN_RECRUIT_BTN_ROI, frame_id=frame.frame_id, roi_name="hero_main_recruit_btn"
        )
        assert any("英雄招募" in ln.text for ln in lines)

    elif frame_id == "07_hero_recruit_0of3_available":
        assert ad_proof.verified is False
        assert hero_proof.verified is True
        assert hero_proof.v_delta >= 40.0
        assert antique_proof.verified is False
        tv = probe_recruit_tv(ctx, frame)
        assert tv.state == "available"
        assert tv.icon_present is True
        assert tv.claimed_count == 0
        assert tv.daily_cap == 3

    elif frame_id == "08_antique_recruit_0of3_available":
        assert ad_proof.verified is False
        assert hero_proof.verified is False
        assert antique_proof.verified is True
        assert antique_proof.v_delta >= 40.0
        tv = probe_recruit_tv(ctx, frame)
        assert tv.state == "available"
        assert tv.icon_present is True
        assert tv.claimed_count == 0
        assert tv.daily_cap == 3

    elif frame_id == "09_antique_recruit_3of3_exhausted":
        assert ad_proof.verified is False
        assert hero_proof.verified is False
        assert antique_proof.verified is True
        assert antique_proof.v_delta >= 40.0
        tv = probe_recruit_tv(ctx, frame)
        assert tv.state == "absent"
        assert tv.icon_present is False


def test_real_exhausted_frames_05_and_09_execute_zero_clicks_and_mark_daily() -> None:
    """实机已耗尽帧 05（广告商店 6/6 已售完）与 09（藏品 3/3 小电视消失）直接 0 业务点击标 FinishScope.DAILY。"""
    # 1. 广告商店 05 帧
    b_shop = _bundle_for(["05_shop_tab2_adshop_6of6_sold_out"])
    f_shop = b_shop.ports.window.capture_frame()
    ctx_shop = TaskExecutionContext.standalone(
        ports=b_shop.ports,
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "adShop": {"enabled": True, "items": [s.key for s in AD_SHOP_ITEM_SPECS]},
                }
            }
        },
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-replay-shop")},
    )
    entry_shop = EntryVerificationResult.ok(
        target_name="广告商店",
        frame_id=f_shop.frame_id,
        panel_session={"ad_shop_frame": f_shop},
    )
    draft_shop = asyncio.run(WelfareAdShopClaimTask().execute(ctx_shop, entry=entry_shop))
    assert draft_shop.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_shop.persistent_schedule is True
    assert draft_shop.wake_at_ms is not None
    assert draft_shop.daily_exhaustion is not None
    assert draft_shop.daily_exhaustion.is_positive_evidence is True
    assert draft_shop.verified_noop is True
    assert b_shop.raw_input.clicks == ()

    # 2. 藏品视频搜集 09 帧
    b_ant = _bundle_for(["09_antique_recruit_3of3_exhausted"])
    f_ant = b_ant.ports.window.capture_frame()
    ctx_ant = TaskExecutionContext.standalone(
        ports=b_ant.ports,
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "antiqueRecruit": {"enabled": True},
                }
            }
        },
        now_ms=1_770_000_000_000,
        module_services={"welfare.rewarded_ad.ledger": RewardedAdSessionLedger(epoch="ep-replay-ant")},
    )
    entry_ant = EntryVerificationResult.ok(
        target_name="藏品搜集",
        frame_id=f_ant.frame_id,
        panel_session={"recruit_frame": f_ant},
    )
    draft_ant = asyncio.run(AntiqueAdRecruitClaimTask().execute(ctx_ant, entry=entry_ant))
    assert draft_ant.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_ant.persistent_schedule is True
    assert draft_ant.wake_at_ms is not None
    assert draft_ant.daily_exhaustion is not None
    assert draft_ant.daily_exhaustion.is_positive_evidence is True
    assert draft_ant.verified_noop is True
    assert b_ant.raw_input.clicks == ()
    assert isinstance(HeroAdRecruitClaimTask(), HeroAdRecruitClaimTask)


def test_real_player_service_e2e_replay_for_ad_shop_and_antique_recruit() -> None:
    """零替身端到端回放：真实 RewardedAdPlayerService + 实机标定帧 + 实机播放器帧，验证领奖闭环与零黑名单命中。"""
    all_frames = load_rewarded_ad_all_frames()

    # 1. 广告商店：04 可领 -> 点击 heroExp 第 3 列左偏安全点 (695,816) -> 01 倒计时 -> 02 完播 -> 09 结算 -> 05 已售完
    shop_seq = [
        ("04_shop_tab2_adshop_6of6_available", all_frames["04_shop_tab2_adshop_6of6_available"]),
        ("01_playable_countdown", all_frames["01_playable_countdown"]),
        ("02_playable_endcard_ready", all_frames["02_playable_endcard_ready"]),
        ("09_settlement_modal_congrats", all_frames["09_settlement_modal_congrats"]),
        ("05_shop_tab2_adshop_6of6_sold_out", all_frames["05_shop_tab2_adshop_6of6_sold_out"]),
        ("05_shop_tab2_adshop_6of6_sold_out", all_frames["05_shop_tab2_adshop_6of6_sold_out"]),
    ]
    b_shop = build_offline_platform_ports(
        frames=shop_seq, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    register_recorded_ocr(b_shop.ocr)
    _register_transcripts(b_shop.ocr)
    f_shop0 = b_shop.ports.window.capture_frame()
    ledger_s = RewardedAdSessionLedger(epoch="ep-e2e-shop")
    ctx_s = TaskExecutionContext.standalone(
        ports=b_shop.ports,
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "adShop": {"enabled": True, "items": ["heroExp"]},
                }
            }
        },
        module_services={"welfare.rewarded_ad.ledger": ledger_s},
    )
    entry_s = EntryVerificationResult.ok(
        target_name="广告商店",
        frame_id=f_shop0.frame_id,
        panel_session={"ad_shop_frame": f_shop0},
    )
    draft_s = asyncio.run(WelfareAdShopClaimTask().execute(ctx_s, entry=entry_s))
    assert draft_s.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_s.persistent_schedule is True
    assert draft_s.wake_at_ms is not None
    assert draft_s.claimed_made_progress is True
    assert len(draft_s.action_evidences) == 1
    assert ledger_s.wave_watched_count == 1
    b_shop.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. 藏品视频搜集：08 可领 -> 点击小电视 (88,490) -> 01 倒计时 -> 02 完播 -> 09 结算 -> 09 藏品小电视消失
    ant_seq = [
        ("08_antique_recruit_0of3_available", all_frames["08_antique_recruit_0of3_available"]),
        ("01_playable_countdown", all_frames["01_playable_countdown"]),
        ("02_playable_endcard_ready", all_frames["02_playable_endcard_ready"]),
        ("09_settlement_modal_congrats", all_frames["09_settlement_modal_congrats"]),
        ("09_antique_recruit_3of3_exhausted", all_frames["09_antique_recruit_3of3_exhausted"]),
        ("09_antique_recruit_3of3_exhausted", all_frames["09_antique_recruit_3of3_exhausted"]),
    ]
    b_ant = build_offline_platform_ports(
        frames=ant_seq, jitter_scale=0.0, start_wall_ms=1_770_000_000_000
    )
    register_recorded_ocr(b_ant.ocr)
    _register_transcripts(b_ant.ocr)
    f_ant0 = b_ant.ports.window.capture_frame()
    ledger_a = RewardedAdSessionLedger(epoch="ep-e2e-ant")
    ctx_a = TaskExecutionContext.standalone(
        ports=b_ant.ports,
        desired_config={
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "antiqueRecruit": {"enabled": True},
                }
            }
        },
        module_services={"welfare.rewarded_ad.ledger": ledger_a},
    )
    entry_a = EntryVerificationResult.ok(
        target_name="藏品搜集",
        frame_id=f_ant0.frame_id,
        panel_session={"recruit_frame": f_ant0},
    )
    draft_a = asyncio.run(AntiqueAdRecruitClaimTask().execute(ctx_a, entry=entry_a))
    assert draft_a.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_a.persistent_schedule is True
    assert draft_a.wake_at_ms is not None
    assert draft_a.claimed_made_progress is True
    assert len(draft_a.action_evidences) == 1
    assert ledger_a.wave_watched_count == 1
    b_ant.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

