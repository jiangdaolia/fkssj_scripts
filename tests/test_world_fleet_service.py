"""`WorldFleetService` 合成帧离线测试（Issue #104，Linux CI 无 `data/`、无 pyobjc 100% 运行）。

合成 `选择舰队` 弹窗：浅紫底 + 行左上复选框像素（勾选绿块 / 未勾选深色描边 / 隐藏）+ 逐帧注册
`world_popup_scan` / `world_gasoline` OCR 行（文本与相对 bbox 取自 Apple Vision 实录转录的真实污噪形态）。
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import pytest

from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_solver import DispatchKind, DispatchMission, FleetState
from backend.engine.shared.world_fleet.fleet_state import CheckboxState
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_SAFE_CLOSE_PT,
    fleet_select_checkbox_pt,
    fleet_select_row_top,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine, OperationInterruptedError
from tests.helpers.world_screen_sim import Transition, WorldTestRig, around, build_world_rig

ROW_DY = 260  # 相对 world_popup_scan ROI 的行距


def _fleet_select_frame(checkboxes: Sequence[CheckboxState]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 205, 205), dtype=np.uint8)
    for idx, state in enumerate(checkboxes):
        top = fleet_select_row_top(idx)
        if state is CheckboxState.CHECKED:
            cv2.rectangle(frame, (42, top + 12), (78, top + 48), (60, 200, 60), thickness=-1)
        elif state is CheckboxState.UNCHECKED:
            cv2.rectangle(frame, (40, top + 10), (84, top + 54), (30, 30, 30), thickness=4)
    return frame


def _scan_lines(
    rows: Sequence[tuple[str, str, str | None]],
    gasoline_text: str,
    *,
    title: bool = True,
) -> list[OcrLine]:
    """rows: (舰队名, 战力行文本, 独立状态文本或 None)；bbox 相对 world_popup_scan ROI (90, 180)。"""
    lines: list[OcrLine] = []
    if title:
        lines.append(OcrLine("选择舰队", 1.0, (264, 156, 448, 208)))
    for idx, (name, power_text, state_text) in enumerate(rows):
        dy = ROW_DY * idx
        lines.append(OcrLine(name, 1.0, (160, 276 + dy, 272, 314 + dy)))
        lines.append(OcrLine(power_text, 0.3, (306, 271 + dy, 644, 331 + dy)))
        if state_text is not None:
            lines.append(OcrLine(state_text, 1.0, (564, 282 + dy, 642, 310 + dy)))
        lines.append(OcrLine("维修", 1.0, (674, 282 + dy, 738, 316 + dy)))
    lines.append(OcrLine(gasoline_text, 0.5, (474, 1054, 628, 1090)))
    lines.append(OcrLine("舰队详情", 1.0, (98, 1112, 284, 1166)))
    lines.append(OcrLine("出征", 0.3, (486, 1112, 580, 1164)))
    return lines


ROWS_TWO_IDLE = [("舰队一", "12150.16万9空闲中", None), ("舰队二", "(2234,10万●空闲中", None)]
WORLD_FRAME = "world_after"


def _rig(
    screens: dict[str, tuple[Sequence[CheckboxState], Sequence[tuple[str, str, str | None]], str]],
    *,
    start: str,
    transitions: Sequence[Transition] = (),
    title: bool = True,
) -> WorldTestRig:
    frames: dict[str, np.ndarray] = {WORLD_FRAME: np.full((REF_WIN_H, REF_WIN_W, 3), (90, 60, 30), dtype=np.uint8)}
    ocr: dict[tuple[str, str], list[OcrLine]] = {}
    for fid, (boxes, rows, gas) in screens.items():
        frames[fid] = _fleet_select_frame(boxes)
        ocr[(fid, "world_popup_scan")] = _scan_lines(rows, gas, title=title)
        ocr[(fid, "world_gasoline")] = [OcrLine("30.29万", 1.0, (0, 2, 93, 27))]
    return build_world_rig(frames=frames, start=start, transitions=transitions, ocr_entries=ocr)


C, U, H = CheckboxState.CHECKED, CheckboxState.UNCHECKED, CheckboxState.HIDDEN
CB0, CB1 = fleet_select_checkbox_pt(0), fleet_select_checkbox_pt(1)
DEPART = around(533 + 90, 1138 + 180, 45)
CLOSE = around(*FLEET_SELECT_SAFE_CLOSE_PT)


def _depart_clicked(rig: WorldTestRig) -> bool:
    x1, y1, x2, y2 = DEPART
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x, y in rig.clicks)


def test_read_fleet_select_parses_noisy_rows_checkbox_pixels_and_slashless_gasoline() -> None:
    rig = _rig({"fs": ((C, U), ROWS_TWO_IDLE, "3029391000")}, start="fs", title=False)
    snap = WorldFleetService().read_fleet_select(rig.ctx)
    assert snap is not None
    assert [(r.name, r.power, r.state, r.checkbox) for r in snap.rows] == [
        ("舰队一", 1_501_600, FleetState.IDLE, C),
        ("舰队二", 2_341_000, FleetState.IDLE, U),
    ]
    assert (snap.gasoline_balance, snap.gasoline_cost) == (302_939, 1_000)


def test_read_fleet_select_marks_marching_row_with_hidden_checkbox() -> None:
    rows = [("舰队一", "150.16万", "00:04"), ("舰队二", "12234,10万●空闲中", None)]
    rig = _rig({"fs": ((H, C), rows, "303539/500")}, start="fs")
    snap = WorldFleetService().read_fleet_select(rig.ctx)
    assert snap is not None
    assert [(r.state, r.checkbox, r.march_remaining_s) for r in snap.rows] == [
        (FleetState.MARCHING, H, 4),
        (FleetState.IDLE, C, None),
    ]


def test_dispatch_full_double_insurance_flow_unchecks_default_then_checks_target() -> None:
    """默认勾选舰队一 → 目标舰队二：先取消舰队一（空选中间态），再勾舰队二，双校验通过后出征。"""
    screens = {
        "default": ((C, U), ROWS_TWO_IDLE, "302939/500"),
        "none": ((U, U), ROWS_TWO_IDLE, "302939/0"),
        "target": ((U, C), ROWS_TWO_IDLE, "302939/500"),
    }
    rig = _rig(
        screens,
        start="default",
        transitions=[
            Transition("default", around(*CB0), "none"),
            Transition("none", around(*CB1), "target"),
            Transition("target", DEPART, WORLD_FRAME),
        ],
    )
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=1_800_000, power_margin_pct=115)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert outcome.dispatched, outcome.reason
    assert outcome.plan is not None and outcome.plan.fleet_indices == (1,)
    assert rig.clicks[:2] == [CB0, CB1]
    assert _depart_clicked(rig) and len(rig.clicks) == 3
    assert outcome.evidence is not None and outcome.evidence.has_state_transition
    rig.bundle.raw_input.assert_no_forbidden_clicks()


def test_dispatch_refuses_depart_when_count_matches_but_bottom_cost_is_doubled() -> None:
    """勾选像素显示 1 队，但底部耗量 `/1000`（疑似隐藏多选翻倍）→ 安全关闭，绝不出征。"""
    rig = _rig(
        {"fs": ((C, U), ROWS_TWO_IDLE, "302939/1000")},
        start="fs",
        transitions=[Transition("fs", CLOSE, WORLD_FRAME)],
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched and outcome.closed_dialog
    assert "耗量" in outcome.reason
    assert rig.clicks == [FLEET_SELECT_SAFE_CLOSE_PT]


def test_dispatch_refuses_depart_when_bottom_gasoline_is_unreadable() -> None:
    rig = _rig(
        {"fs": ((C, U), ROWS_TWO_IDLE, "出征")},
        start="fs",
        transitions=[Transition("fs", CLOSE, WORLD_FRAME)],
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched and outcome.closed_dialog
    assert not _depart_clicked(rig)


def test_dispatch_refuses_depart_when_balance_below_cost() -> None:
    rig = _rig(
        {"fs": ((C, U), ROWS_TWO_IDLE, "420/500")},
        start="fs",
        transitions=[Transition("fs", CLOSE, WORLD_FRAME)],
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched and outcome.closed_dialog
    assert not _depart_clicked(rig)


def test_dispatch_without_open_fleet_select_makes_no_click() -> None:
    rig = build_world_rig(
        frames={WORLD_FRAME: np.full((REF_WIN_H, REF_WIN_W, 3), (90, 60, 30), dtype=np.uint8)}, start=WORLD_FRAME
    )
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert not outcome.dispatched
    assert rig.clicks == []


def test_dispatch_never_selects_garrisoned_fleet_even_if_strongest() -> None:
    rows = [("舰队一", "150.16万", "空闲中"), ("舰队二", "934.10万", "驻防中")]
    rig = _rig(
        {"fs": ((C, U), rows, "302939/500")},
        start="fs",
        transitions=[Transition("fs", CLOSE, WORLD_FRAME)],
    )
    mission = DispatchMission(kind=DispatchKind.REPEL_PIRATES, recommended_power=3_000_000)
    outcome = WorldFleetService().dispatch(rig.ctx, mission)
    assert not outcome.dispatched
    assert CB1 not in rig.clicks
    assert rig.clicks == [FLEET_SELECT_SAFE_CLOSE_PT]


def test_recall_mining_fleets_is_uncalibrated_safe_degradation_with_zero_clicks() -> None:
    rig = _rig({"fs": ((C, U), ROWS_TWO_IDLE, "302939/500")}, start="fs")
    verdict = WorldFleetService().recall_mining_fleets(rig.ctx, required_power=5_000_000)
    assert verdict.available is False and verdict.recalled_indices == ()
    assert "未标定" in verdict.reason
    assert rig.clicks == []


@pytest.mark.parametrize("trigger", ["trigger_manual_pause", "trigger_emergency_stop"])
def test_dispatch_hard_interrupt_mid_flow_stops_without_any_further_click(trigger: str) -> None:
    screens = {
        "default": ((C, C), ROWS_TWO_IDLE, "302939/1000"),
        "single": ((C, U), ROWS_TWO_IDLE, "302939/500"),
    }
    rig = _rig(
        screens,
        start="default",
        transitions=[Transition("default", around(*CB1), "single"), Transition("single", DEPART, WORLD_FRAME)],
    )
    fired: list[int] = []

    def _hook(_clock: object) -> None:
        if rig.clicks and not fired:  # 第一次点击（取消勾选）后的 50ms 等待切片中触发外层硬中断
            fired.append(1)
            getattr(rig.bundle.activity_monitor, trigger)()

    rig.bundle.clock.set_slice_hook(_hook)
    with pytest.raises(OperationInterruptedError):
        WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert rig.clicks == [CB1]  # 硬中断后绝对零额外点击（不关窗、不出征）


def test_precheck_and_power_margin_config_feed_from_task_context() -> None:
    rig = build_world_rig(
        frames={WORLD_FRAME: np.full((REF_WIN_H, REF_WIN_W, 3), (90, 60, 30), dtype=np.uint8)},
        start=WORLD_FRAME,
        desired_config={"world": {"fleet": {"powerMarginPct": 130}}},
    )
    assert WorldFleetService.power_margin_pct(rig.ctx) == 130
    default_rig = build_world_rig(
        frames={WORLD_FRAME: np.full((REF_WIN_H, REF_WIN_W, 3), (90, 60, 30), dtype=np.uint8)}, start=WORLD_FRAME
    )
    assert WorldFleetService.power_margin_pct(default_rig.ctx) == 115


def test_read_fleet_select_prefers_focused_row_power_ocr_over_glued_popup_line() -> None:
    """实机校准回归：整弹窗 OCR 把舰队一战力粘连误识时，聚焦单行纯战力裁切 OCR 返回的清晰数值优先覆盖。"""
    from backend.vision.ports import OcrLine

    glued_rows = [("舰队一", "1299999万&空闲中", "空闲中"), ("舰队二", "152.89万", "空闲中")]
    rig = _rig({"fs": ((C, U), glued_rows, "644511/500")}, start="fs")
    rig.bundle.ocr.register("fs", "fleet_select_row_power_0", [OcrLine("327.45万", 0.99, (10, 10, 260, 80))])
    rig.bundle.ocr.register("fs", "fleet_select_row_power_1", [OcrLine("152.89万", 0.99, (10, 10, 260, 80))])
    snap = WorldFleetService().read_fleet_select(rig.ctx)
    assert snap is not None
    assert len(snap.rows) == 2
    assert snap.rows[0].power == 3_274_500
    assert snap.rows[1].power == 1_528_900


def test_read_fleet_select_does_not_reject_slashed_gasoline_due_to_dimmed_top_bar_misread() -> None:
    """实机校准回归：选队弹窗压暗遮罩下顶栏把 `65.65万` 误读为 `05.05万` 时，绝不否决底部清晰 `656571/500`。"""
    from backend.vision.ports import OcrLine

    rig = _rig({"fs": ((C, U), ROWS_TWO_IDLE, "656571/500")}, start="fs")
    rig.bundle.ocr.register("fs", "world_gasoline", [OcrLine("05.05万", 0.5, (4, 2, 90, 26))])
    snap = WorldFleetService().read_fleet_select(rig.ctx)
    assert snap is not None
    assert snap.gasoline_balance == 656_571
    assert snap.gasoline_cost == 500


def test_read_coarse_gasoline_ignores_truncated_two_digit_noise_when_high_balance_cached() -> None:
    """实机回归：世界顶栏偶发将 `65.65万` 截断识为 `65` 时，不覆盖本会话已观测的高额汽油缓存、绝不误报缺油。"""
    from backend.vision.ports import OcrLine

    rig = _rig({"fs": ((C, U), ROWS_TWO_IDLE, "656571/500")}, start="fs")
    svc = WorldFleetService()
    snap = svc.read_fleet_select(rig.ctx)
    assert snap is not None and snap.gasoline_balance == 656_571

    rig.bundle.ocr.register("fs", "world_gasoline", [OcrLine("65", 0.5, (4, 2, 40, 26))])
    coarse = svc.read_coarse_gasoline(rig.ctx, rig.bundle.window.capture_frame())
    assert coarse == 656_571


def test_read_world_status_supports_three_fleet_layout_and_combat_state() -> None:
    """实机回归：3 支舰队时左下舰队条槽心左移至 x=75/195/315 且会出现 `交战中` 状态。"""
    from backend.vision.ports import OcrLine

    rig = build_world_rig(
        frames={WORLD_FRAME: np.full((REF_WIN_H, REF_WIN_W, 3), (90, 60, 30), dtype=np.uint8)},
        start=WORLD_FRAME,
    )
    rig.bundle.ocr.register(
        WORLD_FRAME,
        "world_fleet_bar",
        [
            OcrLine("我的", 0.99, (362, 70, 412, 98)),
            OcrLine("舰队", 0.99, (362, 98, 412, 126)),
            OcrLine("空闲中", 0.99, (46, 110, 104, 132)),
            OcrLine("00:02", 0.99, (170, 114, 220, 132)),
            OcrLine("交战中", 0.99, (286, 110, 344, 132)),
        ],
    )
    rig.bundle.ocr.register(WORLD_FRAME, "world_gasoline", [OcrLine("63.86万", 0.99, (4, 2, 90, 26))])
    status = WorldFleetService().read_world_status(rig.ctx)
    assert status is not None
    assert len(status.slots) == 3
    assert status.slots[0].state is FleetState.IDLE
    assert status.slots[1].state is FleetState.MARCHING and status.slots[1].march_remaining_s == 2
    assert status.slots[2].state is FleetState.MARCHING and status.slots[2].march_remaining_s is None

    # 偶发漏识槽 0 时，槽 1(x=195) 与槽 2(x=315) 仍准确落位而不错位到 0/1
    rig.bundle.ocr.register(
        WORLD_FRAME,
        "world_fleet_bar",
        [
            OcrLine("我的", 0.99, (362, 70, 412, 98)),
            OcrLine("舰队", 0.99, (362, 98, 412, 126)),
            OcrLine("00:07", 0.99, (170, 113, 219, 133)),
            OcrLine("驻防中", 0.99, (286, 112, 342, 132)),
        ],
    )
    partial = WorldFleetService().read_world_status(rig.ctx)
    assert partial is not None
    assert len(partial.slots) == 3
    assert partial.slots[0].state is FleetState.UNKNOWN
    assert partial.slots[1].state is FleetState.MARCHING and partial.slots[1].march_remaining_s == 7
    assert partial.slots[2].state is FleetState.GARRISONED


def test_read_fleet_select_recovers_from_dropped_leading_digit_even_with_cached_hint() -> None:
    """实机事故回归：6 位数汽油（如 `781234/500`）首位偶发丢字识成 `81234/500` 时，
    即使会话已有 `cached_hint`，也不应否决清晰斜杠读数导致明明有空闲船却拒发出征；且残数不污染缓存。"""
    from backend.vision.ports import OcrLine

    svc = WorldFleetService()
    # 场景 A：先缓存真实余额 781234，再遇丢首位 `80734/500` -> 不返回 None，且不污染高量级缓存
    rig = _rig(
        {
            "fs1": ((C, U), ROWS_TWO_IDLE, "781234/500"),
            "fs2": ((C, U), ROWS_TWO_IDLE, "80734/500"),
        },
        start="fs1",
    )
    snap1 = svc.read_fleet_select(rig.ctx)
    assert snap1 is not None and snap1.gasoline_balance == 781_234 and snap1.gasoline_cost == 500
    assert rig.screen is not None
    rig.screen.jump_to("fs2")
    snap2 = svc.read_fleet_select(rig.ctx)
    assert snap2 is not None
    assert snap2.gasoline_cost == 500
    assert snap2.gasoline_balance is not None and snap2.gasoline_balance >= 500
    # 高量级缓存不被丢首位残数污染
    assert svc.cached_gasoline(rig.ctx) is not None and svc.cached_gasoline(rig.ctx) >= 700_000

    # 场景 B：聚焦放大 OCR 返回清晰完整 `645478/500` 时，优先于整弹窗截断文本 `45478/500`
    svc_b = WorldFleetService()
    rig_b = _rig({"fs_trunc": ((C, U), ROWS_TWO_IDLE, "45478/500")}, start="fs_trunc")
    rig_b.bundle.ocr.register("fs_trunc", "fleet_select_gasoline", [OcrLine("645478/500", 0.99, (8, 6, 170, 44))])
    snap_b = svc_b.read_fleet_select(rig_b.ctx)
    assert snap_b is not None
    assert snap_b.gasoline_balance == 645_478
    assert snap_b.gasoline_cost == 500


def test_dispatch_retries_fleet_select_open_when_dialog_animates_late() -> None:
    """实机回归：点击目标动作钮后选队弹窗慢半拍（首帧仍在大地图、第 2 帧才出选队窗），须稳态重抓并成功出征。"""
    from dataclasses import replace

    rig = _rig(
        {
            "fs": ((C, U), ROWS_TWO_IDLE, "645000/500"),
        },
        transitions=[
            Transition("fs", DEPART, WORLD_FRAME),
        ],
        start=WORLD_FRAME,
    )
    # 模拟选队窗在首帧后第 2 次抓帧才渲染完成（舰队一已是最弱空闲 150.16万，默认勾选即可直接出征）
    orig_cap = rig.bundle.window.capture_frame
    calls = {"n": 0}

    def _delayed_cap():
        calls["n"] += 1
        if calls["n"] == 2 and rig.screen is not None:
            rig.screen.jump_to("fs")
        return orig_cap()

    rig.bundle.window.capture_frame = _delayed_cap  # type: ignore[method-assign]
    rig.ctx.tuning = replace(rig.ctx.tuning, post_click_settle_s=0.05)
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert outcome.dispatched is True


def test_dispatch_polls_until_fleet_select_closes_after_depart_click() -> None:
    """实机回归：点击「出征」后选队弹窗关闭动画慢半拍（首帧仍见选队窗、第 2 帧才关闭回大地图），
    须稳态重抓确认跃迁并回报 `dispatched=True`，绝不误判失败。"""
    from dataclasses import replace

    rig = _rig({"fs": ((C, U), ROWS_TWO_IDLE, "788182/500")}, start="fs")
    orig_cap = rig.bundle.window.capture_frame
    post_depart = {"n": 0}

    def _lagging_close_cap():
        if _depart_clicked(rig):
            post_depart["n"] += 1
            if post_depart["n"] >= 2 and rig.screen is not None:
                rig.screen.jump_to(WORLD_FRAME)
        return orig_cap()

    rig.bundle.window.capture_frame = _lagging_close_cap  # type: ignore[method-assign]
    rig.ctx.tuning = replace(rig.ctx.tuning, post_click_settle_s=0.05)
    outcome = WorldFleetService().dispatch(rig.ctx, DispatchMission(kind=DispatchKind.NON_COMBAT))
    assert outcome.dispatched is True
    assert outcome.evidence is not None
    assert outcome.evidence.meta["gasolineBefore"] == 788_182
