"""世界舰队调度底座 41 帧实机脱敏夹具回放（Issue #104）。

复用 `tests/helpers/world_radar_fixtures.py` 定位夹具与 Apple Vision 逐 ROI 实录转录；Linux CI 无夹具时整模块跳过，
本机必须 0 skipped 全部实跑。
"""

from __future__ import annotations

import pytest

from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_solver import FleetState
from backend.engine.shared.world_fleet.fleet_state import CheckboxState
from tests.helpers.world_radar_fixtures import load_world_radar_frames, requires_world_radar_fixtures
from tests.helpers.world_screen_sim import WorldTestRig, build_world_rig

pytestmark = requires_world_radar_fixtures

IDLE, MARCHING, GARRISONED = FleetState.IDLE, FleetState.MARCHING, FleetState.GARRISONED
CHECKED, UNCHECKED, HIDDEN = CheckboxState.CHECKED, CheckboxState.UNCHECKED, CheckboxState.HIDDEN


def _rig(start: str, **kwargs: object) -> WorldTestRig:
    return build_world_rig(frames=load_world_radar_frames(), start=start, register_fixture_ocr=True, **kwargs)  # type: ignore[arg-type]


# 世界大地图零弹窗读数真值：frame_id -> (顶栏粗汽油, 各槽 (状态, 行军剩余秒))
WORLD_STATUS_FRAMES: dict[str, tuple[int, tuple[tuple[FleetState, int | None], ...]]] = {
    "01_world_map_idle_fleets": (303_800, ((IDLE, None), (IDLE, None))),
    "02_world_fleet1_locate_view_ring": (303_800, ((IDLE, None), (IDLE, None))),
    "04_world_marching_fleet_and_speedup_ring": (304_000, ((MARCHING, 9), (IDLE, None))),
    "05_world_garrisoning_fleet_bar": (304_000, ((GARRISONED, None), (IDLE, None))),
    "13_world_marching_fleet_bar": (301_900, ((MARCHING, 16), (IDLE, None))),
    "16_world_shortcut_green_check_badge": (302_500, ((IDLE, None), (IDLE, None))),
}


@pytest.mark.parametrize("frame_id", sorted(WORLD_STATUS_FRAMES))
def test_world_status_reads_coarse_gasoline_and_three_state_fleet_bar(frame_id: str) -> None:
    rig = _rig(frame_id)
    status = WorldFleetService().read_world_status(rig.ctx)
    assert status is not None
    gasoline, slots = WORLD_STATUS_FRAMES[frame_id]
    assert status.coarse_gasoline == gasoline
    assert tuple((s.state, s.march_remaining_s) for s in status.slots) == slots
    assert rig.clicks == []  # 零弹窗零点击只读


@pytest.mark.parametrize(
    "frame_id",
    ["01_base_clean_hud", "02_radar_idle_8pins", "11_fleet_select_single_default", "08_world_popup_salvage_box"],
)
def test_world_status_is_unknown_off_the_world_map_fleet_bar(frame_id: str) -> None:
    rig = _rig(frame_id)
    assert WorldFleetService().read_world_status(rig.ctx) is None


# `选择舰队` 弹窗同屏读数真值：frame_id -> (各行 (战力, 状态, 复选框), 余额, 耗量)
FLEET_SELECT_FRAMES: dict[str, tuple[tuple[tuple[int, FleetState, CheckboxState], ...], int, int]] = {
    "11_fleet_select_single_default": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, UNCHECKED)), 302_239, 500),
    "12_fleet_select_multi_checked": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, CHECKED)), 302_939, 1_000),
    "06_fleet_select_one_busy_marching": (((1_501_600, MARCHING, HIDDEN), (2_341_000, IDLE, CHECKED)), 303_539, 500),
    "09_wild_pirate_fleet_select_single": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, UNCHECKED)), 304_539, 300),
    "10_wild_pirate_fleet_select_multi": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, CHECKED)), 304_539, 600),
    # 斜杠丢失 `309759500`：以同帧顶栏粗汽油 `30.97万` 消歧
    "14_refugee_after_click_enters_fleet_select": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, UNCHECKED)), 309_759, 500),
    # `选择舰队` 标题被脱敏遮挡：由 `舰队详情` + `出征` 同屏兜底识别
    "21_radar_repel_pirates_fleet_select": (((1_501_600, IDLE, CHECKED), (2_341_000, IDLE, UNCHECKED)), 310_559, 500),
}


@pytest.mark.parametrize("frame_id", sorted(FLEET_SELECT_FRAMES))
def test_fleet_select_reads_exact_power_state_checkbox_and_bottom_gasoline(frame_id: str) -> None:
    rig = _rig(frame_id)
    snapshot = WorldFleetService().read_fleet_select(rig.ctx)
    assert snapshot is not None
    rows, balance, cost = FLEET_SELECT_FRAMES[frame_id]
    assert tuple((r.power, r.state, r.checkbox) for r in snapshot.rows) == rows
    assert tuple(r.name for r in snapshot.rows) == ("舰队一", "舰队二")
    assert (snapshot.gasoline_balance, snapshot.gasoline_cost) == (balance, cost)
    assert snapshot.depart_pt is not None
    assert abs(snapshot.depart_pt[0] - 621) <= 40 and abs(snapshot.depart_pt[1] - 1320) <= 40
    assert rig.clicks == []


def test_fleet_select_marching_row_exposes_remaining_seconds() -> None:
    rig = _rig("06_fleet_select_one_busy_marching")
    snapshot = WorldFleetService().read_fleet_select(rig.ctx)
    assert snapshot is not None
    assert snapshot.rows[0].march_remaining_s == 4


@pytest.mark.parametrize(
    "frame_id",
    [
        "01_world_map_idle_fleets",
        "03_world_fleet1_detail_modal",
        "20_radar_repel_pirates_world_popup",
        "12_refugee_item_detail_diamond_hazard",
        "02_radar_idle_8pins",
    ],
)
def test_fleet_select_is_not_recognized_on_other_screens(frame_id: str) -> None:
    rig = _rig(frame_id)
    assert WorldFleetService().read_fleet_select(rig.ctx) is None


def test_opening_fleet_select_overwrites_epoch_cache_without_opening_fleet_detail() -> None:
    rig = _rig("12_fleet_select_multi_checked")
    service = WorldFleetService()
    assert service.cached_powers(rig.ctx) == {}
    service.read_fleet_select(rig.ctx)
    assert service.cached_powers(rig.ctx) == {0: 1_501_600, 1: 2_341_000}
    assert service.cached_gasoline(rig.ctx) == 302_939
    assert rig.clicks == []
    service.invalidate_cache()
    assert service.cached_powers(rig.ctx) == {}


# ---------------------------------------------------------------------------
# 选队防误耗双保险出征（实机帧拓扑回放）
# ---------------------------------------------------------------------------

from backend.engine.shared.world_fleet.fleet_solver import DispatchKind, DispatchMission  # noqa: E402
from backend.engine.shared.world_fleet.layout import (  # noqa: E402
    FLEET_SELECT_SAFE_CLOSE_PT,
    fleet_select_checkbox_pt,
)
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES  # noqa: E402
from tests.helpers.world_screen_sim import Transition, around  # noqa: E402

ROW0_CB = fleet_select_checkbox_pt(0)
ROW1_CB = fleet_select_checkbox_pt(1)
DEPART_RECT = around(621, 1320, 45)
CLOSE_RECT = around(*FLEET_SELECT_SAFE_CLOSE_PT)
WORLD_AFTER = "13_world_marching_fleet_bar"
REPAIR_SPEEDUP_COL = (735.0, 415.0, 865.0, 1180.0)


def _assert_never_touched_paid_or_repair(rig: WorldTestRig) -> None:
    rig.bundle.raw_input.assert_no_forbidden_clicks()
    x1, y1, x2, y2 = REPAIR_SPEEDUP_COL
    assert not any(x1 <= x <= x2 and y1 <= y <= y2 for x, y in rig.clicks)
    assert all(z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES)


def _depart_clicked(rig: WorldTestRig) -> bool:
    x1, y1, x2, y2 = DEPART_RECT
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x, y in rig.clicks)


def test_dispatch_unchecks_non_target_default_before_departing_single_fleet() -> None:
    """默认双选 → 击退海盗仅需舰队一：先取消舰队二，再经双校验（勾选 1 == k、`/500`）后点出征。"""
    rig = _rig(
        "12_fleet_select_multi_checked",
        transitions=[
            Transition("12_fleet_select_multi_checked", around(*ROW1_CB), "11_fleet_select_single_default"),
            Transition("11_fleet_select_single_default", DEPART_RECT, WORLD_AFTER),
        ],
    )
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_000_000, power_margin_pct=115)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert outcome.dispatched, outcome.reason
    assert outcome.plan is not None and outcome.plan.fleet_indices == (0,)
    assert rig.clicks[0] == ROW1_CB
    assert len(rig.clicks) == 2 and _depart_clicked(rig)
    assert outcome.evidence is not None and outcome.evidence.has_state_transition
    _assert_never_touched_paid_or_repair(rig)


def test_dispatch_checks_additional_fleet_for_two_fleet_combination() -> None:
    rig = _rig(
        "11_fleet_select_single_default",
        transitions=[
            Transition("11_fleet_select_single_default", around(*ROW1_CB), "12_fleet_select_multi_checked"),
            Transition("12_fleet_select_multi_checked", DEPART_RECT, WORLD_AFTER),
        ],
    )
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=3_000_000, power_margin_pct=115)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert outcome.dispatched, outcome.reason
    assert outcome.plan is not None and outcome.plan.fleet_indices == (0, 1)
    assert outcome.plan.cost == 1_000
    assert rig.clicks[0] == ROW1_CB and _depart_clicked(rig)
    _assert_never_touched_paid_or_repair(rig)


def test_dispatch_closes_dialog_when_checkbox_toggle_did_not_take_effect() -> None:
    """取消勾选点击无效（仍双选）→ 实测勾选 2 ≠ k=1：点左上安全外区关闭并跳过，绝不点出征。"""
    rig = _rig(
        "12_fleet_select_multi_checked",
        transitions=[Transition("12_fleet_select_multi_checked", CLOSE_RECT, WORLD_AFTER)],
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched
    assert outcome.closed_dialog
    assert "勾选" in outcome.reason
    assert rig.clicks[-1] == FLEET_SELECT_SAFE_CLOSE_PT
    assert not _depart_clicked(rig)
    _assert_never_touched_paid_or_repair(rig)


def test_dispatch_closes_dialog_when_bottom_gasoline_cost_is_not_500_per_fleet() -> None:
    """野生海盗选队窗 `304539/300`：勾选数吻合但耗量 300 ≠ 500 × 1 → 安全关闭，绝不点出征。"""
    rig = _rig(
        "09_wild_pirate_fleet_select_single",
        transitions=[Transition("09_wild_pirate_fleet_select_single", CLOSE_RECT, WORLD_AFTER)],
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched and outcome.closed_dialog
    assert "汽油" in outcome.reason
    assert rig.clicks == [FLEET_SELECT_SAFE_CLOSE_PT]


def test_dispatch_skips_without_toggling_when_idle_power_cannot_reach_threshold() -> None:
    rig = _rig(
        "11_fleet_select_single_default",
        transitions=[Transition("11_fleet_select_single_default", CLOSE_RECT, WORLD_AFTER)],
    )
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=5_000_000, power_margin_pct=115)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert not outcome.dispatched and outcome.closed_dialog
    assert rig.clicks == [FLEET_SELECT_SAFE_CLOSE_PT]


def test_louis_trace_insufficient_idle_degrades_safely_without_touching_any_fleet() -> None:
    rig = _rig(
        "06_fleet_select_one_busy_marching",
        transitions=[Transition("06_fleet_select_one_busy_marching", CLOSE_RECT, WORLD_AFTER)],
    )
    mission = DispatchMission(kind=DispatchKind.LOUIS_TRACE, recommended_power=3_000_000, power_margin_pct=115)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert not outcome.dispatched
    assert outcome.recall is not None and outcome.recall.available is False
    assert "未标定" in outcome.reason
    assert rig.clicks == [FLEET_SELECT_SAFE_CLOSE_PT]


def test_dispatch_hard_interrupt_makes_zero_clicks() -> None:
    rig = _rig("12_fleet_select_multi_checked")
    rig.bundle.activity_monitor.trigger_manual_pause()
    from backend.vision.ports import OperationInterruptedError

    with pytest.raises(OperationInterruptedError):
        WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert rig.clicks == []
