"""城战（`cityWar.core`）ADR-0014 强制 6 项离线契约测试矩阵（零 skip）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.city_war.layout import CITY_WAR_CHEST_CIRCLE_Y
from backend.engine.modules.city_war.task import (
    CITY_WAR_MODULE_ID,
    CITY_WAR_TASK_ID,
    CityWarModule,
    CityWarRunStats,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    ContractTestHarness,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
)
from tests.helpers.world_safety_frames import make_clean_hud_frame, paste_anchor

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _in_window_ms() -> int:
    return int(datetime(2026, 12, 22, 20, 15, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _synth_world_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), 45, dtype=np.uint8)
    paste_anchor(frame, store, "hud_return_to_base")
    return frame


def _synth_chest_modal_frame(*, claimable_chest: bool) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), 25, dtype=np.uint8)
    bg_bgr = tuple(
        int(c)
        for c in cv2.cvtColor(np.uint8([[[93, 150, 120]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cv2.rectangle(frame, (105, 970), (790, 1120), bg_bgr, -1)
    chests = [
        (273, "claimed", True),
        (420, "claimable" if claimable_chest else "claimed", True),
        (566, "claimed", True),
        (703, "claimable", False),  # 第 7 个：严禁领取
    ]
    cy = CITY_WAR_CHEST_CIRCLE_Y
    for cx, kind, has_chev in chests:
        cv2.circle(frame, (cx, cy), 46, (60, 150, 220), -1)
        cv2.circle(frame, (cx, cy), 46, (0, 215, 255), 8)
        if kind == "claimed":
            cv2.line(frame, (cx - 22, cy + 2), (cx - 4, cy + 20), (60, 230, 80), 10)
            cv2.line(frame, (cx - 4, cy + 20), (cx + 24, cy - 18), (60, 230, 80), 10)
        if has_chev:
            pts = np.array(
                [[cx + 62, cy - 16], [cx + 80, cy], [cx + 62, cy + 16]], dtype=np.int32
            )
            cv2.polylines(frame, [pts], False, (255, 255, 255), 5)
    return frame


def _build_city_war_contract_harness(
    tpl_store: VisionTemplateStore,
    *,
    claimable_chest: bool = True,
    fail_entry: bool = False,
    preempt_after_first_step: bool = False,
) -> tuple[Any, ModuleRegistry, ContractTestHarness]:
    desired: dict[str, Any] = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": True,
                "fleets": [{"enabled": False}, {"enabled": False}, {"enabled": False}],
            }
        }
    }
    if preempt_after_first_step:
        desired["world"]["cityWar"]["fleets"] = [
            {"enabled": True},
            {"enabled": False},
            {"enabled": False},
        ]

    mod = CityWarModule(max_iterations=2)
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(CITY_WAR_TASK_ID)
    assert unit is not None

    clean_hud = make_clean_hud_frame(tpl_store)
    world_frame = _synth_world_frame(tpl_store)
    state: dict[str, Any] = {
        "screen": "base",
        "chest_claimed": not claimable_chest,
        "preempt": False,
        "seq": 0,
    }
    harness = build_contract_offline_context(
        frames=[("hud", clean_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=desired,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )
    harness.ctx.now_ms_override = _in_window_ms()

    def _cap() -> CapturedFrame:
        state["seq"] += 1
        fid = f"cw-contract-{state['seq']}"
        if state["screen"] == "base":
            img = clean_hud.copy()
        elif state["screen"] == "world":
            img = world_frame.copy()
        else:
            img = _synth_chest_modal_frame(claimable_chest=not state["chest_claimed"])
        return CapturedFrame(
            frame_bgr=img, timestamp_s=float(state["seq"]), frame_id=fid
        )

    def _clk(x: float, y: float, **kw: Any) -> None:
        _ = kw
        if state["screen"] == "base" and y >= 1630.0:
            if not fail_entry:
                state["screen"] = "world"
        elif state["screen"] == "world" and 255.0 <= x <= 345.0 and 200.0 <= y <= 315.0:
            state["screen"] = "chest_modal"
        elif (
            state["screen"] == "chest_modal"
            and 370.0 <= x <= 470.0
            and 980.0 <= y <= 1085.0
        ):
            state["chest_claimed"] = True
            if preempt_after_first_step:
                state["preempt"] = True
        elif (
            state["screen"] == "chest_modal"
            and 750.0 <= x <= 820.0
            and 185.0 <= y <= 255.0
        ):
            state["screen"] = "world"
        elif state["screen"] == "world" and y >= 1630.0:
            state["screen"] = "base"

    def _ocr(
        _img: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        rx1, ry1 = (roi[0], roi[1]) if roi is not None else (0, 0)

        def _rel(text: str, x1: int, y1: int, x2: int, y2: int) -> OcrLine:
            return OcrLine(text, 0.99, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))

        if state["screen"] == "chest_modal":
            if roi_name == "city_war_modal_title":
                return [_rel("城市争夺战", 119, 284, 299, 327)]
            if roi_name == "city_war_modal_status":
                return [_rel("城战进行中", 355, 440, 537, 487)]
            if roi_name == "city_war_modal_header":
                return [_rel("城战在线奖励", 372, 934, 518, 964)]
            return []
        if state["screen"] == "world":
            if roi_name == "city_war_status":
                return [_rel("城战进行中", 90, 400, 220, 432)]
            if roi_name == "world_fleet_bar":
                return [
                    _rel("我的", 370, 1345, 415, 1372),
                    _rel("舰队", 365, 1377, 415, 1406),
                    _rel("00:30", 73, 1394, 126, 1414),
                ]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    return unit, reg, harness


def _build_city_war_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, harness = _build_city_war_contract_harness(
            tpl_store, claimable_chest=True
        )

        def _post_check(h: ContractTestHarness, _rep: Any) -> bool:
            out = h.ctx.get_module_output(CITY_WAR_MODULE_ID)
            assert isinstance(out, CityWarRunStats)
            assert out.chests_claimed == 1
            return True

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=_post_check,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, harness = _build_city_war_contract_harness(
            tpl_store, claimable_chest=False
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, harness = _build_city_war_contract_harness(
            tpl_store, claimable_chest=True, fail_entry=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, harness = _build_city_war_contract_harness(
            tpl_store, claimable_chest=True, preempt_after_first_step=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, harness = _build_city_war_contract_harness(
            tpl_store, claimable_chest=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=CITY_WAR_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_city_war_contract_matrix_6_invariants(case_id: str) -> None:
    run_contract_matrix_case(_build_city_war_scenario(), case_id)


def _build_prewar_repair_contract_harness(
    tpl_store: VisionTemplateStore,
    *,
    damaged: bool = True,
    fail_entry: bool = False,
    preempt_after_first_fleet: bool = False,
) -> tuple[Any, ModuleRegistry, ContractTestHarness]:
    from backend.engine.modules.city_war.prewar_repair import (
        CITY_WAR_PREWAR_REPAIR_TASK_ID,
    )

    desired: dict[str, Any] = {
        "world": {
            "fleet": {"repair": True},
            "cityWar": {
                "enabled": True,
                "online": False,
                "fleets": [{"enabled": True}, {"enabled": True}, {"enabled": False}],
            },
        }
    }
    mod = CityWarModule(max_iterations=2)
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(CITY_WAR_PREWAR_REPAIR_TASK_ID)
    assert unit is not None

    clean_hud = make_clean_hud_frame(tpl_store)
    world_frame = _synth_world_frame(tpl_store)
    state: dict[str, Any] = {
        "screen": "base",
        "repaired": not damaged,
        "preempt": False,
        "seq": 0,
    }
    harness = build_contract_offline_context(
        frames=[("hud", clean_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=desired,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )
    harness.ctx.now_ms_override = int(
        datetime(2026, 12, 22, 19, 46, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )

    def _cap() -> CapturedFrame:
        state["seq"] += 1
        fid = f"cw-prewar-{state['seq']}"
        img = clean_hud.copy() if state["screen"] == "base" else world_frame.copy()
        return CapturedFrame(
            frame_bgr=img, timestamp_s=float(state["seq"]), frame_id=fid
        )

    def _clk(x: float, y: float, **kw: Any) -> None:
        label = str(kw.get("label") or "")
        if state["screen"] == "base" and y >= 1630.0:
            if not fail_entry:
                state["screen"] = "world"
        elif label.startswith("city_war_prewar:view_fleet_"):
            state["screen"] = "detail"
        elif label.startswith("city_war_prewar:repair_fleet_"):
            state["repaired"] = True
            if preempt_after_first_fleet:
                state["preempt"] = True
        elif label.startswith("city_war_prewar:close_fleet_") or label.startswith(
            "city_war_prewar:withdraw_close_detail"
        ):
            state["screen"] = "world"
        elif state["screen"] == "world" and y >= 1630.0:
            state["screen"] = "base"

    def _ocr(
        _img: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        _ = roi
        if state["screen"] == "detail":
            if state["repaired"]:
                return [
                    OcrLine("耐久度:2500/2500", 0.99, (10, 10, 100, 30)),
                    OcrLine("正在维修中", 0.99, (10, 50, 100, 70)),
                ]
            return [
                OcrLine("耐久度:1700/2500", 0.99, (10, 10, 100, 30)),
                OcrLine("维修", 0.99, (10, 80, 60, 100)),
            ]
        return []

    harness.bundle.ports.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda img, roi, frame_id=None, roi_name=None: _ocr(
            img, frame_id, roi_name, roi
        )
    )
    return unit, reg, harness


def _build_city_war_prewar_repair_scenario() -> TaskContractScenario:
    from backend.engine.modules.city_war.prewar_repair import (
        CITY_WAR_PREWAR_REPAIR_TASK_ID,
    )

    tpl_store = VisionTemplateStore()

    def _normal() -> ContractCaseSetup:
        unit, reg, h = _build_prewar_repair_contract_harness(tpl_store, damaged=True)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        unit, reg, h = _build_prewar_repair_contract_harness(tpl_store, damaged=False)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_pos() -> ContractCaseSetup:
        unit, reg, h = _build_prewar_repair_contract_harness(tpl_store, fail_entry=True)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
            expect_made_progress=False,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h = _build_prewar_repair_contract_harness(
            tpl_store, damaged=True, preempt_after_first_fleet=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expect_made_progress=True,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h = _build_prewar_repair_contract_harness(tpl_store, damaged=True)
        return ContractCaseSetup(unit=unit, harness=h, registry=reg)

    return TaskContractScenario(
        task_id=CITY_WAR_PREWAR_REPAIR_TASK_ID,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_pos,
        missing_facts=None,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_city_war_prewar_repair_contract_matrix_6_invariants(case_id: str) -> None:
    run_contract_matrix_case(_build_city_war_prewar_repair_scenario(), case_id)
