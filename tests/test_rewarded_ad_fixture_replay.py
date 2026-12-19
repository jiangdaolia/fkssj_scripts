"""28 帧实机脱敏夹具离线回放（Issue #174 / ADR-0023）：
- `rewarded_ad_player`（12 帧：倒计时 / 完播 / 电商干扰 / 挽留弹窗 / 结算层 / 非广告已耗尽页）
- `rewarded_ad_ui_calibration`（16 帧：4 大玩法域全部非广告 UI 标定帧，严防误判为广告顶栏或挽留弹窗）

夹具图片被 `.gitignore` 忽略：本机工作树优先读 `<REPO_ROOT>/data/runtime-artifacts/fixtures`，
否则回退至 `git rev-parse --git-common-dir` 父目录；Linux CI 无夹具时物理 PNG 回放自动跳过，
而核心状态机与合成帧测试（`test_rewarded_ad_player.py` / `test_hud_gate_residual_ad.py`）保持 0 skipped。
"""

from __future__ import annotations

import pytest

from backend.vision.calibration import DEFAULT_CALIBRATION
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT, FaultCode, HudGate
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    AD_CLOSE_FENCE_RECT,
    RETENTION_BUTTON_FENCE_RECT,
    RIGHT_PILL_ROI,
    RewardedAdPlayerService,
    RewardedAdStatus,
    build_white_text_mask_bgr,
    validate_ad_click_target,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import OfflinePlatformBundle, build_offline_platform_ports
from tests.helpers.rewarded_ad_fixtures import (
    EXPECTED_CALIBRATION_FRAME_COUNT,
    EXPECTED_PLAYER_FRAME_COUNT,
    EXPECTED_TOTAL_FRAME_COUNT,
    load_ocr_transcripts,
    load_rewarded_ad_all_frames,
    load_rewarded_ad_calibration_frames,
    load_rewarded_ad_player_frames,
    register_recorded_ocr,
    requires_rewarded_ad_fixtures,
    resolve_rewarded_ad_fixture_root,
)
from tests.helpers.world_safety_frames import make_clean_hud_frame

pytestmark = requires_rewarded_ad_fixtures

# 12 帧播放器实机帧真值表
COUNTDOWN_AD_FRAMES: dict[str, int] = {
    "01_playable_countdown": 30,
    "03_ecommerce_countdown": 23,
    "05_landscape_brand_countdown": 30,
}
READY_AD_FRAMES: frozenset[str] = frozenset(
    {
        "02_playable_endcard_ready",
        "04_ecommerce_endcard_dwell",
        "06_landscape_brand_endcard_ready",
    }
)
RETENTION_AD_FRAMES: frozenset[str] = frozenset({"07_retention_modal"})
BG_INTERFERENCE_FRAME = "08_bg_text_interference_killer"
SETTLEMENT_MODAL_FRAMES: frozenset[str] = frozenset({"09_settlement_modal_congrats"})
NON_AD_PLAYER_FRAMES: frozenset[str] = frozenset(
    {
        "10_settlement_direct_float_trial",
        "11_collectible_exhausted_3of3",
        "12_adshop_6of6_sold_out",
    }
)


def _bundle(frame_ids: list[str], *, append_clean_hud: bool = False) -> OfflinePlatformBundle:
    all_frames = load_rewarded_ad_all_frames()
    store = VisionTemplateStore()
    seq = [(fid, all_frames[fid]) for fid in frame_ids]
    if append_clean_hud:
        seq.append(("synthetic_clean_hud", make_clean_hud_frame(store)))
    bundle = build_offline_platform_ports(frames=seq, template_store=store, jitter_scale=0.0)
    register_recorded_ocr(bundle.ocr)
    return bundle


def _all_28_frame_ids() -> list[str]:
    if resolve_rewarded_ad_fixture_root() is None:
        return []
    return list(load_rewarded_ad_all_frames().keys())


def test_fixture_sets_and_transcripts_cover_all_28_frames() -> None:
    """确认本机主仓 12 播放器 + 16 UI 标定共 28 帧齐备，且录制 OCR 转录覆盖全部 28 帧。"""
    player_frames = load_rewarded_ad_player_frames()
    cal_frames = load_rewarded_ad_calibration_frames()
    all_frames = load_rewarded_ad_all_frames()
    transcripts = load_ocr_transcripts()

    assert len(player_frames) == EXPECTED_PLAYER_FRAME_COUNT
    assert len(cal_frames) == EXPECTED_CALIBRATION_FRAME_COUNT
    assert len(all_frames) == EXPECTED_TOTAL_FRAME_COUNT
    assert all(img.shape == (1674, 894, 3) for img in all_frames.values())
    assert set(all_frames.keys()) <= set(transcripts["frames"].keys())


@pytest.mark.parametrize("frame_id", _all_28_frame_ids())
def test_every_one_of_28_real_frames_matches_expected_ad_probe_classification(frame_id: str) -> None:
    """逐帧回放全部 28 帧实机夹具：
    - 12 帧播放器实机帧准确区分倒计时 / 已完播 / 电商背景干扰 / 挽留弹窗 / 结算层 / 非广告耗尽页；
    - 16 帧 UI 标定帧绝不误判为广告顶栏、原生挽留弹窗或未知外跳落地页。
    """
    bundle = _bundle([frame_id])
    player = RewardedAdPlayerService(bundle.ports)
    frame = CapturedFrame(frame_bgr=load_rewarded_ad_all_frames()[frame_id], timestamp_s=0.0, frame_id=frame_id)
    sig = player.probe_frame(frame)

    if frame_id in COUNTDOWN_AD_FRAMES:
        assert sig.has_ad_chrome is True
        assert sig.reward_ready is False
        assert sig.countdown_seconds == COUNTDOWN_AD_FRAMES[frame_id]
        assert sig.close_button_pt is not None
        assert sig.close_button_label == "关闭"
        validate_ad_click_target(*sig.close_button_pt, zone="ad_close", signal=sig)
        assert sig.retention_modal_detected is False
        assert sig.settlement_modal_detected is False
    elif frame_id in READY_AD_FRAMES:
        assert sig.has_ad_chrome is True
        assert sig.reward_ready is True
        assert sig.close_button_pt is not None
        assert sig.close_button_label == "关闭"
        validate_ad_click_target(*sig.close_button_pt, zone="ad_close", signal=sig)
        assert sig.retention_modal_detected is False
        assert sig.settlement_modal_detected is False
    elif frame_id in RETENTION_AD_FRAMES:
        assert sig.has_ad_chrome is True
        assert sig.reward_ready is False
        assert sig.countdown_seconds == 21
        assert sig.retention_modal_detected is True
        assert sig.retention_title_detected is True
        assert sig.retention_abort_pt is not None
        assert sig.retention_continue_pt is not None
        x1, y1, x2, y2 = RETENTION_BUTTON_FENCE_RECT
        assert x1 <= sig.retention_abort_pt[0] <= x2 and y1 <= sig.retention_abort_pt[1] <= y2
        assert x1 <= sig.retention_continue_pt[0] <= x2 and y1 <= sig.retention_continue_pt[1] <= y2
        assert sig.retention_abort_pt[0] < sig.retention_continue_pt[0]
        validate_ad_click_target(*sig.retention_abort_pt, zone="retention_button", signal=sig)
        validate_ad_click_target(*sig.retention_continue_pt, zone="retention_button", signal=sig)
    elif frame_id == BG_INTERFERENCE_FRAME:
        # 08 帧高对比深蓝大字「旗舰店」背景干扰：HSV 白字掩码清晰提取白字并恢复右上「关闭」
        rx1, ry1, rx2, ry2 = RIGHT_PILL_ROI
        mask_bgr = build_white_text_mask_bgr(frame.frame_bgr[ry1:ry2, rx1:rx2])
        assert mask_bgr.shape == (ry2 - ry1, rx2 - rx1, 3)
        assert int((mask_bgr[:, :, 0] == 255).sum()) > 100
        assert sig.close_button_pt is not None
        cx, cy = sig.close_button_pt
        fx1, fy1, fx2, fy2 = AD_CLOSE_FENCE_RECT
        assert fx1 <= cx <= fx2 and fy1 <= cy <= fy2
        assert sig.close_button_label == "关闭"
        # 因该历史脱敏样本左上胶囊被红线遮黑，不含广告顶栏但落地页主体含「微信小店/去购买」，外跳探针可检出
        assert sig.has_ad_chrome is False
        assert player.detect_unknown_ad_landing_page(frame, signal=sig) is not None
    elif frame_id in SETTLEMENT_MODAL_FRAMES:
        assert sig.has_ad_chrome is False
        assert sig.retention_modal_detected is False
        assert sig.settlement_modal_detected is True
        assert sig.settlement_anchor_kind == "footer_primary"
        validate_ad_click_target(*CONGRATS_SAFE_BLANK_PT, zone="settlement_blank", signal=sig)
    else:
        # 其余 3 帧非广告播放器样本 + 全部 16 帧 UI 标定样本：绝不误判为广告顶栏、挽留弹窗、结算层或未知外跳
        assert sig.has_ad_chrome is False, f"{frame_id} falsely matched ad chrome: {sig.left_pill_hits}"
        assert sig.reward_ready is False
        assert sig.retention_modal_detected is False
        assert sig.settlement_modal_detected is False
        assert player.detect_unknown_ad_landing_page(frame, signal=sig) is None


def test_end_to_end_real_fixture_replay_player_and_hud_gate_convergence() -> None:
    """串联真实实机脱敏帧回放：
    1. 播放器完整跑通 倒计时(01) -> 完播(02) -> 结算层(09) -> 原入口面板(12)，零黑名单命中；
    2. HudGate 接管实机残留挽留弹窗(07)安全点「放弃」并收敛，以及对无顶栏外跳电商页(08)零点击熔断 AD_EXTERNAL_JUMP。
    """
    # 1. 播放器实机帧端到端闭环
    bundle = _bundle(
        [
            "01_playable_countdown",
            "02_playable_endcard_ready",
            "09_settlement_modal_congrats",
            "12_adshop_6of6_sold_out",
        ]
    )
    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(settlement_mode="modal")
    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.settlement_dismissed is True
    assert res.close_clicks == 1
    assert res.last_frame_id == "12_adshop_6of6_sold_out"
    assert len(bundle.raw_input.clicks) == 2
    assert bundle.raw_input.clicks[0].y < 200.0
    assert (bundle.raw_input.clicks[1].x, bundle.raw_input.clicks[1].y) == pytest.approx(CONGRATS_SAFE_BLANK_PT)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. HudGate 实机残留挽留弹窗(07) -> 点击「放弃」安全退回并回到干净 HUD
    bundle_ret = _bundle(["07_retention_modal"], append_clean_hud=True)
    res_ret = HudGate(bundle_ret.ports).ensure_clean_hud()
    assert res_ret.passed is True
    assert len(bundle_ret.raw_input.clicks) == 1
    assert bundle_ret.raw_input.clicks[0].x == pytest.approx(308.0, abs=4.0)
    assert bundle_ret.raw_input.clicks[0].y == pytest.approx(1007.0, abs=4.0)
    bundle_ret.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 3. HudGate 遇无顶栏电商落地页(08) -> 零点击直接触发 FaultCode.AD_EXTERNAL_JUMP
    bundle_jump = _bundle([BG_INTERFERENCE_FRAME, BG_INTERFERENCE_FRAME])
    res_jump = HudGate(bundle_jump.ports).ensure_clean_hud()
    assert res_jump.passed is False
    assert res_jump.requires_circuit_breaker is True
    assert res_jump.fault_code is FaultCode.AD_EXTERNAL_JUMP
    assert bundle_jump.raw_input.clicks == ()
