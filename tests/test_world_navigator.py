"""`WorldNavigator` 合成帧离线测试（Issue #104，Linux CI 无 `data/`、无 pyobjc 100% 运行）。

以真实种子 UI 锚点贴片合成基地干净 HUD / 红返回子面板 / 世界大地图回基地按钮帧，覆盖撤退四规则、
外层硬中断零额外点击、进场失败零盲点与绿勾角标探针。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.engine.shared.world_fleet.layout import (
    RADAR_CLAIM_BADGE_ROI,
    RADAR_RED_BACK_PT,
    RADAR_SHORTCUT_PT,
    WORLD_RETURN_TO_BASE_PT,
)
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame, synthesize_non_hud_frame
from tests.helpers.world_screen_sim import Transition, around, build_world_rig

STORE = VisionTemplateStore()


def _world_map_frame() -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (110, 70, 40), dtype=np.uint8)
    anchor = STORE.get_ui_anchor("hud_return_to_base")
    ah, aw = anchor.image_bgr.shape[:2]
    x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


FRAMES = {
    "base": synthesize_clean_hud_frame(STORE),
    "panel": synthesize_non_hud_frame(STORE, with_red_back=True),
    "world": _world_map_frame(),
    "unknown": synthesize_non_hud_frame(STORE),
}
TOPOLOGY = [
    Transition("panel", around(*RADAR_RED_BACK_PT, 30), "world"),
    Transition("world", (740, 1630, 860, 1674), "base"),
]


def test_withdraw_first_frame_clean_hud_short_circuits_with_zero_clicks() -> None:
    rig = build_world_rig(frames=FRAMES, start="base", transitions=TOPOLOGY)
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean and report.clicks == ()
    assert rig.clicks == []


def test_withdraw_red_back_then_world_safe_zone_back_to_base() -> None:
    rig = build_world_rig(frames=FRAMES, start="panel", transitions=TOPOLOGY)
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean, report.reason
    assert rig.clicks == [RADAR_RED_BACK_PT, WORLD_RETURN_TO_BASE_PT]
    assert WORLD_RETURN_TO_BASE_PT[1] >= 1630  # 严格避开 resident_active_refresh
    rig.bundle.raw_input.assert_no_forbidden_clicks()


def test_withdraw_gives_up_after_repeated_ineffective_action_and_hands_off_to_exit_gate() -> None:
    rig = build_world_rig(frames=FRAMES, start="world")  # 无转移：点回基地无效
    report = WorldNavigator().withdraw(rig.ctx)
    assert not report.clean
    assert rig.clicks == [WORLD_RETURN_TO_BASE_PT, WORLD_RETURN_TO_BASE_PT]


def test_withdraw_unrecognized_screen_makes_zero_clicks() -> None:
    rig = build_world_rig(frames=FRAMES, start="unknown")
    report = WorldNavigator().withdraw(rig.ctx)
    assert not report.clean and rig.clicks == []


@pytest.mark.parametrize("trigger", ["trigger_manual_pause", "trigger_emergency_stop"])
def test_withdraw_outer_hard_interrupt_zero_clicks(trigger: str) -> None:
    rig = build_world_rig(frames=FRAMES, start="panel", transitions=TOPOLOGY)
    getattr(rig.bundle.activity_monitor, trigger)()
    with pytest.raises(OperationInterruptedError):
        WorldNavigator().withdraw(rig.ctx)
    assert rig.clicks == []


def test_withdraw_hard_interrupt_during_50ms_settle_slice_stops_before_next_click() -> None:
    rig = build_world_rig(frames=FRAMES, start="panel", transitions=TOPOLOGY)
    fired: list[int] = []

    def _hook(_clock: object) -> None:
        if rig.clicks and not fired:
            fired.append(1)
            rig.bundle.activity_monitor.trigger_emergency_stop()

    rig.bundle.clock.set_slice_hook(_hook)
    with pytest.raises(OperationInterruptedError):
        WorldNavigator().withdraw(rig.ctx)
    assert rig.clicks == [RADAR_RED_BACK_PT]


def test_enter_from_unrecognized_screen_refuses_to_click_shortcut() -> None:
    rig = build_world_rig(frames=FRAMES, start="unknown")
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert not entry.result.verified
    assert rig.clicks == []


def test_enter_from_base_fails_honestly_when_radar_map_is_not_verified() -> None:
    rig = build_world_rig(
        frames=FRAMES, start="base", transitions=[Transition("base", around(*RADAR_SHORTCUT_PT), "unknown")]
    )
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert not entry.result.verified
    assert entry.origin == "base"
    assert rig.clicks == [RADAR_SHORTCUT_PT]


def test_enter_hard_interrupt_makes_zero_clicks() -> None:
    rig = build_world_rig(frames=FRAMES, start="base")
    rig.bundle.activity_monitor.trigger_manual_pause()
    with pytest.raises(OperationInterruptedError):
        WorldNavigator().enter_radar_map(rig.ctx)
    assert rig.clicks == []


def test_claim_badge_probe_detects_green_check_blob_only() -> None:
    lit = FRAMES["base"].copy()
    x1, y1, x2, y2 = RADAR_CLAIM_BADGE_ROI
    cv2.circle(lit, ((x1 + x2) // 2, (y1 + y2) // 2), 15, (60, 200, 60), thickness=-1)
    nav = WorldNavigator()
    assert nav.has_radar_claim_badge(lit) is True
    assert nav.has_radar_claim_badge(FRAMES["base"]) is False
    assert nav.has_radar_claim_badge(FRAMES["world"]) is False


def test_enter_retries_once_when_still_on_clean_hud_and_succeeds_on_second_click() -> None:
    """第 1 次点击未切离基地干净 HUD 时自动执行第 2 次点击并验真进入全屏海图。"""
    from backend.vision.ports import OcrLine
    from tests.helpers.world_safety_frames import make_radar_map_frame

    frames = {
        **FRAMES,
        "base_retry": synthesize_clean_hud_frame(STORE),
        "radar": make_radar_map_frame(STORE),
    }
    rig = build_world_rig(
        frames=frames,
        start="base",
        transitions=[
            Transition("base", around(*RADAR_SHORTCUT_PT), "base_retry"),
            Transition("base_retry", around(*RADAR_SHORTCUT_PT), "radar"),
        ],
        ocr_entries={
            ("radar", "radar_title"): [OcrLine("联盟情报7级", 0.99)],
            ("radar", "radar_refresh_top"): [OcrLine("下次刷新时间 00:40:30", 0.99)],
        },
    )
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert entry.result.verified is True
    assert entry.origin == "base"
    assert rig.clicks == [RADAR_SHORTCUT_PT, RADAR_SHORTCUT_PT]


def test_enter_fails_only_after_two_consecutive_unverified_attempts_on_base() -> None:
    """连续 2 次点击入口仍停留在基地干净 HUD 未命中海图强锚点时，才返回失败触发降级。"""
    rig = build_world_rig(frames=FRAMES, start="base")
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert entry.result.verified is False
    assert entry.origin == "base"
    assert rig.clicks == [RADAR_SHORTCUT_PT, RADAR_SHORTCUT_PT]
    assert entry.result.meta.get("attempts") == 2


def test_withdraw_waits_for_world_to_base_transition_before_reclicking() -> None:
    """实机回归：点击 `world_to_base` 后切回主城过场动画耗时 ~1s（首帧仍在世界、第 2 拍才出现干净 HUD），
    须稳态轮询收敛，仅点一次回基地按钮即 clean=True，不连点误触发 `exit_gate` 降级。"""
    from dataclasses import replace

    rig = build_world_rig(frames=FRAMES, start="world")
    orig_cap = rig.bundle.window.capture_frame
    post_click = {"n": 0}

    def _delayed_hud_cap():
        if rig.clicks:
            post_click["n"] += 1
            if post_click["n"] >= 2 and rig.screen is not None:
                rig.screen.jump_to("base")
        return orig_cap()

    rig.bundle.window.capture_frame = _delayed_hud_cap  # type: ignore[method-assign]
    rig.ctx.tuning = replace(rig.ctx.tuning, post_click_settle_s=0.05)
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean is True
    assert report.clicks == ("world_nav:withdraw:world_to_base",)
