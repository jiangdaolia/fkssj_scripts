"""不差钱商人（`activity.weekOrder:deliver`）ADR-0014 强制 6 项离线契约测试矩阵（零 skip，#315）。"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.activity._week_order_vision import (
    WEEK_ORDER_GRAND_PRIZE_ROI,
    WEEK_ORDER_SKIP_ANIM_ROI,
    WEEK_ORDER_SLOT_COUNT_ROIS,
    WEEK_ORDER_SUBMIT_BTN_PT,
)
from backend.engine.modules.activity.week_order import (
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_TASK_ID,
    ActivityWeekOrderModule,
    WeekOrderRunResult,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.right_col_entry import (
    WEEK_ORDER_ENTRY_SPEC,
    load_right_col_entry_template,
)
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    ContractTestHarness,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
)
from tests.helpers.world_safety_frames import make_clean_hud_frame


def _synth_week_order_panel_frame(
    *,
    all_green: bool = True,
    skip_checked: bool = True,
    grand_prize_claimed: bool = False,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 50, 40), dtype=np.uint8)
    for idx, (x1, y1, _x2, _y2) in enumerate(WEEK_ORDER_SLOT_COUNT_ROIS):
        if all_green or idx != 3:
            cv2.rectangle(frame, (x1 + 20, y1 + 10), (x1 + 60, y1 + 25), (80, 240, 80), -1)
        else:
            cv2.rectangle(frame, (x1 + 20, y1 + 10), (x1 + 60, y1 + 25), (255, 255, 255), -1)
    if skip_checked:
        sx1, sy1, sx2, sy2 = WEEK_ORDER_SKIP_ANIM_ROI
        cv2.rectangle(frame, (sx1 + 10, sy1 + 10), (sx2 - 10, sy2 - 10), (80, 240, 80), -1)
    if grand_prize_claimed:
        gx1, gy1, gx2, gy2 = WEEK_ORDER_GRAND_PRIZE_ROI
        cv2.rectangle(frame, (gx1 + 20, gy1 + 20), (gx2 - 20, gy2 - 20), (80, 240, 80), -1)
    return frame


def _build_week_order_contract_harness(
    tpl_store: VisionTemplateStore,
    *,
    event_open: bool = True,
    fail_entry: bool = False,
    preempt_after_first_submit: bool = False,
) -> tuple[Any, ModuleRegistry, ContractTestHarness]:
    desired: dict[str, Any] = {
        "world": {"weekOrder": {"enabled": True}},
        "island": {"factory": {"demandPriority": ["trade", "weekOrder", "factory"]}},
        "basic": {"reconnectInterval": 300_000},
    }
    mod = ActivityWeekOrderModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(WEEK_ORDER_TASK_ID)
    assert unit is not None

    clean_hud = make_clean_hud_frame(tpl_store)
    hud_with_entry = clean_hud.copy()
    if event_open:
        loaded_tpl = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
        assert loaded_tpl is not None
        tpl, _edges, _fg = loaded_tpl
        th, tw = tpl.shape[:2]
        hud_with_entry[966 : 966 + th, 789 : 789 + tw] = tpl

    state: dict[str, Any] = {
        "screen": "hud",
        "orders_done": 12,
        "orders_total": 32,
        "grand_claimed": False,
        "preempt": False,
        "seq": 0,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_with_entry)],
        registry=reg,
        template_store=tpl_store,
        desired_config=desired,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )

    def _cap() -> CapturedFrame:
        state["seq"] += 1
        fid = f"wo-contract-{state['seq']}"
        if state["screen"] == "hud":
            img = hud_with_entry.copy() if event_open else clean_hud.copy()
        elif state["screen"] == "panel_all_green":
            img = _synth_week_order_panel_frame(all_green=True, skip_checked=True)
        elif state["screen"] == "panel_done":
            img = _synth_week_order_panel_frame(
                all_green=False,
                skip_checked=True,
                grand_prize_claimed=bool(state["grand_claimed"]),
            )
        else:
            img = np.full((REF_WIN_H, REF_WIN_W, 3), (30, 30, 30), dtype=np.uint8)
        return CapturedFrame(frame_bgr=img, timestamp_s=float(state["seq"]), frame_id=fid)

    def _clk(x: float, y: float, **kw: Any) -> None:
        _ = kw
        if state["screen"] == "hud" and x >= 820.0 and 350.0 <= y <= 1140.0:
            if not fail_entry:
                state["screen"] = "panel_all_green"
        elif (
            abs(x - WEEK_ORDER_SUBMIT_BTN_PT[0]) <= 20.0
            and abs(y - WEEK_ORDER_SUBMIT_BTN_PT[1]) <= 20.0
            and state["screen"] == "panel_all_green"
        ):
            state["orders_done"] = int(state["orders_done"]) + 1
            if preempt_after_first_submit:
                state["preempt"] = True
            else:
                state["orders_done"] = 32
                state["grand_claimed"] = True
                state["screen"] = "panel_done"
        elif abs(x - RED_BACK_PT[0]) <= 25.0 and abs(y - RED_BACK_PT[1]) <= 25.0:
            state["screen"] = "hud"

    def _ocr(
        _img: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        roi: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        if state["screen"] == "hud":
            if roi is not None and roi[1] >= 1500:
                return [OcrLine("世界 联盟", 0.99, (0, 0, 120, 40))]
            return []
        if state["screen"] not in ("panel_all_green", "panel_done"):
            return []
        if roi_name == "week_order_title":
            return [OcrLine("不差钱商人", 0.99, (0, 0, 120, 40))]
        if roi_name == "week_order_progress":
            return [
                OcrLine(
                    f"完成全部订单领大奖 {state['orders_done']}/{state['orders_total']}",
                    0.99,
                    (0, 0, 260, 40),
                )
            ]
        if roi_name == "week_order_remaining":
            return [OcrLine("5天", 0.99, (0, 0, 80, 40))]
        if roi_name == "week_order_hint":
            return [OcrLine("交付下列物品可获得奖励", 0.99, (0, 0, 240, 40))]
        return []

    class _AuditSink:
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []

        def record_context_click(self, record: Any) -> None:
            self.records.append(dict(record))

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    harness.bundle.ports.input_driver.set_context_click_audit_sink(_AuditSink())
    return unit, reg, harness


def _build_week_order_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, harness = _build_week_order_contract_harness(
            tpl_store, event_open=True
        )

        def _post_check(h: ContractTestHarness, _rep: Any) -> bool:
            out = h.ctx.get_module_output(WEEK_ORDER_MODULE_ID)
            assert isinstance(out, WeekOrderRunResult)
            assert out.submitted_count >= 1
            assert out.grand_prize_claimed is True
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
        unit, reg, harness = _build_week_order_contract_harness(
            tpl_store, event_open=False
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, harness = _build_week_order_contract_harness(
            tpl_store, event_open=True, fail_entry=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, harness = _build_week_order_contract_harness(
            tpl_store, event_open=True, preempt_after_first_submit=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, harness = _build_week_order_contract_harness(
            tpl_store, event_open=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=WEEK_ORDER_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_activity_week_order_contract_matrix_6_invariants(case_id: str) -> None:
    run_contract_matrix_case(_build_week_order_scenario(), case_id)
