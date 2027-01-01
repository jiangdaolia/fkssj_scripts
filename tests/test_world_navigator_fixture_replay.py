"""`WorldNavigator` 41 帧实机脱敏夹具回放（Issue #104 / ADR-0014 撤退四规则）。

基地一步进海图 + 正交进场验真 → 展开底卡 → 幂等规范撤退（首帧干净 HUD 零点击短路、收起底卡、
按来源经红返回回基地或经世界安全区 `y >= 1630` 回基地）完整闭环；外层硬中断绝对零额外点击；
左下绿勾角标探针区分亮绿勾与无绿勾。Linux CI 无夹具时整模块跳过，本机必须 0 skipped 实跑。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.shared.world_fleet.layout import (
    RADAR_RED_BACK_PT,
    RADAR_SHORTCUT_PT,
    WORLD_RETURN_TO_BASE_PT,
)
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.vision.ports import OperationInterruptedError
from backend.vision.world_safety import (
    FLEET_DETAIL_DIM_BELOW_PT,
    FLEET_SELECT_SAFE_OUTSIDE_PT,
    RADAR_BOTTOM_CARD_COLLAPSE_PT,
    RADAR_RULES_CARD_CLOSE_PT,
)
from tests.helpers.world_radar_fixtures import load_world_radar_frames, requires_world_radar_fixtures
from tests.helpers.world_screen_sim import Transition, WorldTestRig, around, build_world_rig

pytestmark = requires_world_radar_fixtures

BASE = "01_base_clean_hud"
RADAR = "02_radar_idle_8pins"
RADAR_CARD = "03_radar_pin_box_selected"
WORLD = "13_world_marching_fleet_bar"
BOX_PIN = (545.0, 1098.0)

# 全局界面拓扑（点击落点 → 下一帧）
TOPOLOGY: list[Transition] = [
    Transition(BASE, around(*RADAR_SHORTCUT_PT), RADAR),
    Transition("16_world_shortcut_green_check_badge", around(*RADAR_SHORTCUT_PT), "17_radar_pin_claimable_badge"),
    Transition(RADAR, around(*BOX_PIN), RADAR_CARD),
    Transition(RADAR_CARD, around(*RADAR_BOTTOM_CARD_COLLAPSE_PT), RADAR),
    Transition(RADAR, around(*RADAR_RED_BACK_PT, 30), BASE),
    Transition("17_radar_pin_claimable_badge", around(*RADAR_RED_BACK_PT, 30), "16_world_shortcut_green_check_badge"),
    Transition("07_radar_info_rules_modal", around(*RADAR_RULES_CARD_CLOSE_PT), RADAR),
    Transition("08_world_popup_salvage_box", (0, 1100, 300, 1440), WORLD),
    Transition("11_fleet_select_single_default", around(*FLEET_SELECT_SAFE_OUTSIDE_PT), WORLD),
    Transition("03_world_fleet1_detail_modal", around(*FLEET_DETAIL_DIM_BELOW_PT), "01_world_map_idle_fleets"),
    Transition(WORLD, (740, 1630, 860, 1674), BASE),
    Transition("16_world_shortcut_green_check_badge", (740, 1630, 860, 1674), BASE),
    Transition("01_world_map_idle_fleets", (740, 1630, 860, 1674), BASE),
]


def _rig(start: str, tmp_path: Path | None = None) -> WorldTestRig:
    from backend.vision.artifacts import JsonlContextClickAuditLog

    sink = JsonlContextClickAuditLog(tmp_path / "ctx.jsonl") if tmp_path is not None else None
    return build_world_rig(
        frames=load_world_radar_frames(),
        start=start,
        transitions=TOPOLOGY,
        register_fixture_ocr=True,
        context_audit_sink=sink,
    )


def _assert_safe_clicks(rig: WorldTestRig) -> None:
    rig.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 一步进海图 + 正交进场验真
# ---------------------------------------------------------------------------


def test_enter_from_base_clicks_shortcut_once_and_verifies_radar_map_orthogonally() -> None:
    rig = _rig(BASE)
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert isinstance(entry.result, EntryVerificationResult)
    assert entry.result.verified, entry.result.reason
    assert entry.origin == "base"
    assert entry.level == 7
    assert entry.frame is not None and entry.frame.frame_id == RADAR
    assert {"title", "red_back_btn", "refresh_countdown"} <= set(entry.result.matched_anchors)
    assert "联盟情报7级" in entry.result.ocr_summary
    assert rig.clicks == [RADAR_SHORTCUT_PT]  # 一步直达，不绕道世界大地图
    assert rig.screen is not None and rig.screen.visited == [BASE, RADAR]


def test_enter_from_world_map_uses_same_shortcut_and_records_world_origin() -> None:
    rig = _rig("16_world_shortcut_green_check_badge")
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert entry.result.verified
    assert entry.origin == "world"
    assert rig.clicks == [RADAR_SHORTCUT_PT]


def test_enter_when_already_on_radar_map_is_verified_in_place_without_click() -> None:
    rig = _rig("15_radar_empty_zero_pins_center_timer")
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert entry.result.verified and entry.origin == "radar"
    assert entry.result.skipped_in_place is False
    assert rig.clicks == []


@pytest.mark.parametrize("start", ["12_refugee_item_detail_diamond_hazard", "18_radar_claim_reward_overlay"])
def test_enter_from_unrecognized_screen_fails_without_any_click(start: str) -> None:
    rig = _rig(start)
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert not entry.result.verified
    assert rig.clicks == []


def test_enter_fails_verification_when_shortcut_does_not_open_radar_map() -> None:
    rig = build_world_rig(frames=load_world_radar_frames(), start=BASE, register_fixture_ocr=True)  # 无转移
    entry = WorldNavigator().enter_radar_map(rig.ctx)
    assert not entry.result.verified
    assert "海图" in entry.result.reason
    assert rig.clicks == [RADAR_SHORTCUT_PT, RADAR_SHORTCUT_PT]
    assert entry.result.meta.get("attempts") == 2


# ---------------------------------------------------------------------------
# 完整闭环：进海图 → 展开底卡 → 幂等规范撤退
# ---------------------------------------------------------------------------


def test_full_loop_enter_open_bottom_card_then_canonical_withdraw_back_to_base(tmp_path: Path) -> None:
    rig = _rig(BASE, tmp_path)
    nav = WorldNavigator()
    entry = nav.enter_radar_map(rig.ctx)
    assert entry.result.verified

    selection = nav.select_pin(rig.ctx, BOX_PIN)
    assert selection.selected and selection.bottom_card_open
    assert selection.frame is not None and selection.frame.frame_id == RADAR_CARD

    report = nav.withdraw(rig.ctx)
    assert report.clean, report.reason
    assert rig.clicks == [RADAR_SHORTCUT_PT, BOX_PIN, RADAR_BOTTOM_CARD_COLLAPSE_PT, RADAR_RED_BACK_PT]
    assert rig.screen is not None and rig.screen.current == BASE
    _assert_safe_clicks(rig)

    # 幂等：已在干净 HUD 再次撤退零点击短路
    again = nav.withdraw(rig.ctx)
    assert again.clean and again.clicks == ()
    assert len(rig.clicks) == 4


def test_withdraw_on_clean_hud_first_frame_short_circuits_with_zero_clicks() -> None:
    rig = _rig(BASE)
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean and report.clicks == ()
    assert rig.clicks == []


@pytest.mark.parametrize(
    ("start", "expected_clicks"),
    [
        ("07_radar_info_rules_modal", [RADAR_RULES_CARD_CLOSE_PT, RADAR_RED_BACK_PT]),
        ("11_fleet_select_single_default", [FLEET_SELECT_SAFE_OUTSIDE_PT, WORLD_RETURN_TO_BASE_PT]),
        ("03_world_fleet1_detail_modal", [FLEET_DETAIL_DIM_BELOW_PT, WORLD_RETURN_TO_BASE_PT]),
        (WORLD, [WORLD_RETURN_TO_BASE_PT]),
        # 海图源自世界（曾点「前往」）：红返回落回世界大地图，再经右下安全区切基地
        ("17_radar_pin_claimable_badge", [RADAR_RED_BACK_PT, WORLD_RETURN_TO_BASE_PT]),
    ],
)
def test_withdraw_collapses_overlays_inside_out_then_returns_to_base(
    start: str, expected_clicks: list[tuple[float, float]]
) -> None:
    rig = _rig(start)
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean, report.reason
    assert rig.clicks == expected_clicks
    assert all(y >= 1630 for x, y in rig.clicks if (x, y) == WORLD_RETURN_TO_BASE_PT)
    _assert_safe_clicks(rig)


def test_withdraw_from_world_target_popup_dismisses_on_blank_sea_then_switches_base() -> None:
    rig = _rig("08_world_popup_salvage_box")
    report = WorldNavigator().withdraw(rig.ctx)
    assert report.clean, report.reason
    assert len(rig.clicks) == 2
    assert rig.clicks[1] == WORLD_RETURN_TO_BASE_PT
    _assert_safe_clicks(rig)


def test_withdraw_never_blind_clicks_on_paid_diamond_subcard() -> None:
    rig = _rig("12_refugee_item_detail_diamond_hazard")
    report = WorldNavigator().withdraw(rig.ctx)
    assert not report.clean
    assert "付费" in report.reason
    assert rig.clicks == []  # 交由内核 exit_gate 强验真 / 兜底


def test_withdraw_stops_on_unrecognized_screen_and_hands_off_to_exit_gate() -> None:
    rig = _rig("18_radar_claim_reward_overlay")
    report = WorldNavigator().withdraw(rig.ctx)
    assert not report.clean
    assert rig.clicks == []


@pytest.mark.parametrize("trigger", ["trigger_manual_pause", "trigger_emergency_stop"])
def test_withdraw_hard_interrupt_before_start_makes_zero_clicks(trigger: str) -> None:
    rig = _rig(RADAR_CARD)
    getattr(rig.bundle.activity_monitor, trigger)()
    with pytest.raises(OperationInterruptedError):
        WorldNavigator().withdraw(rig.ctx)
    assert rig.clicks == []


def test_withdraw_hard_interrupt_mid_retreat_makes_zero_additional_clicks() -> None:
    rig = _rig(RADAR_CARD)
    fired: list[int] = []

    def _hook(_clock: object) -> None:
        if rig.clicks and not fired:
            fired.append(1)
            rig.bundle.activity_monitor.trigger_manual_pause()

    rig.bundle.clock.set_slice_hook(_hook)
    with pytest.raises(OperationInterruptedError):
        WorldNavigator().withdraw(rig.ctx)
    assert rig.clicks == [RADAR_BOTTOM_CARD_COLLAPSE_PT]


# ---------------------------------------------------------------------------
# 左下绿勾角标单向探针
# ---------------------------------------------------------------------------


def test_claim_badge_probe_distinguishes_lit_green_check_from_no_badge_on_all_41_frames() -> None:
    nav = WorldNavigator()
    lit = {fid for fid, img in load_world_radar_frames().items() if nav.has_radar_claim_badge(img)}
    assert lit == {"16_world_shortcut_green_check_badge"}
