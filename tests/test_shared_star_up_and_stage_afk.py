"""Unit tests for backend.engine.shared.{star_up_vision, stage_afk}."""

from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from backend.engine.shared import stage_afk, star_up_vision
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# star_up_vision seams
# ---------------------------------------------------------------------------


def test_parse_shard_ratio_and_clean_ocr_digits() -> None:
    assert star_up_vision.clean_ocr_digits("Il|Oo") == "11100"
    assert star_up_vision.parse_shard_ratio("碎片 40/30") == (40, 30)
    assert star_up_vision.parse_shard_ratio("20／20") == (20, 20)
    assert star_up_vision.parse_shard_ratio("I0/O5") == (10, 5)
    assert star_up_vision.parse_shard_ratio("10/0") is None
    assert star_up_vision.parse_shard_ratio("") is None
    assert star_up_vision.parse_shard_ratio("无比例") is None


def test_measure_auto_exchange_checkbox_is_fail_closed() -> None:
    box_roi = (100, 100, 150, 150)
    assert star_up_vision.measure_auto_exchange_checkbox_checked(None, box_roi) is True
    assert (
        star_up_vision.measure_auto_exchange_checkbox_checked(np.zeros((0, 0, 3), dtype=np.uint8), box_roi)
        is True
    )

    dark_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    assert star_up_vision.measure_auto_exchange_checkbox_checked(dark_frame, box_roi) is False
    # Checked text marker overrides dark frame -> Fail-Closed True
    assert (
        star_up_vision.measure_auto_exchange_checkbox_checked(
            dark_frame, box_roi, auto_exchange_ocr="✓ 自动兑换"
        )
        is True
    )

    # Bright green checkmark pixels inside box -> True
    checked_frame = dark_frame.copy()
    checked_frame[110:130, 110:130] = (0, 220, 0)  # BGR green
    assert star_up_vision.measure_auto_exchange_checkbox_checked(checked_frame, box_roi) is True


def test_measure_starup_button_visual_prioritizes_red_text_rejection() -> None:
    btn_roi = (200, 1300, 600, 1450)
    text_roi = (280, 1330, 520, 1420)
    badge_roi = (550, 1300, 600, 1350)

    assert star_up_vision.measure_starup_button_visual(
        None,
        btn_roi=btn_roi,
        text_roi=text_roi,
        badge_roi=badge_roi,
        min_blue_px=1000.0,
        min_white_text_px=200.0,
        min_red_text_px=100.0,
        min_badge_red_px=50.0,
    ) == (False, "unknown", False)

    frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    # Fill blue button (BGR pure blue: B=230, G=120, R=20 -> HSV H~105)
    frame[1300:1450, 200:600] = (230, 120, 20)
    # White text inside text_roi
    frame[1350:1380, 320:420] = (255, 255, 255)
    # Red badge inside badge_roi (BGR red: B=10, G=10, R=230)
    frame[1310:1330, 560:580] = (10, 10, 230)

    is_blue, text_color, has_badge = star_up_vision.measure_starup_button_visual(
        frame,
        btn_roi=btn_roi,
        text_roi=text_roi,
        badge_roi=badge_roi,
        min_blue_px=1000.0,
        min_white_text_px=200.0,
        min_red_text_px=100.0,
        min_badge_red_px=50.0,
    )
    assert (is_blue, text_color, has_badge) == (True, "white", True)

    # Add red text inside text_roi -> MUST return "red" even though white pixels remain
    frame[1385:1405, 320:360] = (10, 10, 230)
    is_blue2, text_color2, has_badge2 = star_up_vision.measure_starup_button_visual(
        frame,
        btn_roi=btn_roi,
        text_roi=text_roi,
        badge_roi=badge_roi,
        min_blue_px=1000.0,
        min_white_text_px=200.0,
        min_red_text_px=100.0,
        min_badge_red_px=50.0,
    )
    assert (is_blue2, text_color2, has_badge2) == (True, "red", True)


# ---------------------------------------------------------------------------
# stage_afk seams
# ---------------------------------------------------------------------------


def test_hangup_timer_parsing_stripping_and_title_verification() -> None:
    assert stage_afk.parse_hangup_timer_seconds("挂机时间: 01:02:03(最多9小时)") == 3723
    assert stage_afk.parse_hangup_timer_seconds("00:10 24") == 624
    assert stage_afk.parse_hangup_timer_seconds("02 28:20") == 2 * 3600 + 28 * 60 + 20
    assert stage_afk.parse_hangup_timer_seconds("挂机时间:00 00 01(最多9小时)") == 1
    assert stage_afk.parse_hangup_timer_seconds("00:61:00") is None
    assert stage_afk.parse_hangup_timer_seconds("") is None

    s1 = stage_afk.strip_hangup_timer_text("挂机时间: 00:10:24 (最多9小时)")
    s2 = stage_afk.strip_hangup_timer_text("挂机时间: 00:10:29 (最多9小时)")
    assert s1 == s2

    assert stage_afk.is_hangup_title_verified("挂机奖励") is True
    assert stage_afk.is_hangup_title_verified("挂机头励") is True
    assert stage_afk.is_hangup_title_verified("商店弹窗") is False
    assert stage_afk.is_hangup_title_verified("") is False


def test_sample_5h_cooldown_ms_respects_jitter_bounds() -> None:
    ctx = SimpleNamespace(rng=random.Random(42))
    lo = int(round(stage_afk.FIVE_HOUR_BASE_MS * (1.0 - stage_afk.FIVE_HOUR_JITTER_RATIO)))
    hi = int(round(stage_afk.FIVE_HOUR_BASE_MS * (1.0 + stage_afk.FIVE_HOUR_JITTER_RATIO)))
    samples = [stage_afk.sample_5h_cooldown_ms(ctx) for _ in range(50)]  # type: ignore[arg-type]
    assert all(lo <= s <= hi for s in samples)
    assert min(samples) < max(samples)


def test_wait_for_hangup_modal_and_withdraw_flow() -> None:
    frames = [
        CapturedFrame(frame_bgr=np.zeros((20, 20, 3), dtype=np.uint8), timestamp_s=1.0, frame_id="f1"),
        CapturedFrame(frame_bgr=np.zeros((20, 20, 3), dtype=np.uint8), timestamp_s=2.0, frame_id="f2"),
    ]
    frame_iter = iter(frames)
    ctx = SimpleNamespace(
        ports=SimpleNamespace(
            window=SimpleNamespace(capture_frame=lambda: next(frame_iter)),
            clock=SimpleNamespace(sleep_interruptible=MagicMock()),
        ),
        safety=SimpleNamespace(check_interrupt=lambda: None),
        tuning=SimpleNamespace(post_click_settle_s=0.0),
    )

    frame, insp = stage_afk.wait_for_hangup_modal(
        ctx,  # type: ignore[arg-type]
        inspect_fn=lambda f: f.frame_id,
        is_ready_fn=lambda fid: fid == "f2",
        max_attempts=3,
    )
    assert frame.frame_id == "f2"
    assert insp == "f2"

    # Withdraw flow: frame 1 has hangup_close_x + title, frame 2 is clean HUD
    w_frames = iter(
        [
            CapturedFrame(frame_bgr=np.zeros((20, 20, 3), dtype=np.uint8), timestamp_s=1.0, frame_id="modal"),
            CapturedFrame(frame_bgr=np.zeros((20, 20, 3), dtype=np.uint8), timestamp_s=2.0, frame_id="hud"),
        ]
    )
    hud_seq = iter([False, True])
    input_driver = MagicMock()
    input_driver.record_verified_click = MagicMock()
    w_ctx = SimpleNamespace(
        ports=SimpleNamespace(
            window=SimpleNamespace(capture_frame=lambda: next(w_frames)),
            clock=SimpleNamespace(sleep_interruptible=MagicMock()),
            input_driver=input_driver,
            vision=SimpleNamespace(
                ocr_backend=SimpleNamespace(_resolver=lambda *_a, **_k: []),
                get_frame_ocr_cache=None,
                check_clean_hud=lambda _bgr: SimpleNamespace(is_clean_hud=next(hud_seq, True)),
                match_ui_anchor=lambda _bgr, name: SimpleNamespace(matched=(name == "hangup_close_x")),
                ocr_roi=lambda _bgr, _roi, *, frame_id, roi_name: [
                    OcrLine(text="挂机奖励", confidence=0.99, bbox=(0, 0, 50, 20))
                ],
                issue_modal_control_proof=lambda _bgr, *, frame_id, anchor_name, expected_pt, panel_verified: SimpleNamespace(
                    x=expected_pt[0], y=expected_pt[1], anchor_name=anchor_name, frame_id=frame_id
                ),
            ),
        ),
        safety=SimpleNamespace(check_interrupt=lambda: None),
        tuning=SimpleNamespace(post_click_settle_s=0.0),
    )

    stage_afk.withdraw_from_stage_hangup_modal(
        w_ctx,  # type: ignore[arg-type]
        close_label_fn=lambda i: f"close_{i}",
        dismiss_label_fn=lambda i: f"dismiss_{i}",
        exit_label_fn=lambda i: f"exit_{i}",
    )
    input_driver.record_verified_click.assert_called_once()
