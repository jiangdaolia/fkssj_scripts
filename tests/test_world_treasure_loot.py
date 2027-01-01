"""搁浅的货轮一期自治任务、6 项离线契约矩阵与实仓落盘回归测试（#286）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.world.treasure_loot.card import (
    WORLD_CARD_NAME,
    build_treasure_loot_card,
)
from backend.engine.shared.world_fleet.fleet_service import (
    CheckboxState,
    WorldFleetService,
)
from backend.engine.shared.world_fleet.fleet_solver import FleetState
from backend.engine.shared.world_fleet.fleet_state import (
    FleetSelectRow,
    FleetSelectSnapshot,
)
from backend.engine.modules.world.treasure_loot import (
    WORLD_TREASURE_LOOT_MODULE_ID,
    WORLD_TREASURE_LOOT_TASK_ID,
    WorldTreasureLootModule,
    WorldTreasureLootTask,
    _persist_treasure_loot_state,
    is_treasure_loot_enabled,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_COOLDOWN_KEY,
    LOOT_REFRESH_BUFFER_MS,
)
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    ContractTestHarness,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _sample_loot_cfg(
    *, hours: list[int] | None = None, repeat_attack: bool = False
) -> dict[str, Any]:
    return {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 3,
                        "hours": [] if hours is None else hours,
                        "participationMode": "stop_when_full",
                        "departureProgressMax": 50,
                        "maxPersonalProgress": 100,
                        "repeatAttack": repeat_attack,
                    },
                    {"enabled": False, "levels": [], "hours": []},
                    {"enabled": False, "levels": [], "hours": []},
                ],
            }
        }
    }


def test_treasure_loot_eligibility_switch_cooldown_and_hours() -> None:
    task = WorldTreasureLootTask()

    # 关闭 -> disabled
    v_off = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=1_798_275_900_000,
        desired_config={"world": {"treasureLoot": {"enabled": False}}},
        runtime_state={},
    )
    assert not is_treasure_loot_enabled(v_off)
    assert task.evaluate_eligibility(v_off).status.value == "disabled"

    # 冷却未到 -> waiting_schedule
    v_cool = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=1_798_275_900_000,
        desired_config=_sample_loot_cfg(),
        runtime_state={
            "cooldowns": {
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": 1_798_276_500_000
            }
        },
    )
    elig = task.evaluate_eligibility(v_cool)
    assert elig.status.value == "waiting_schedule"
    assert elig.wake_at_ms == 1_798_276_500_000

    # 当前 17:05 不在允许时段 [20] 内 -> 0 点击休眠至 20:00 + buffer
    v_hr = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=1_798_275_900_000,  # 2026-12-26 17:05+08:00
        desired_config=_sample_loot_cfg(hours=[20]),
        runtime_state={},
    )
    elig_hr = task.evaluate_eligibility(v_hr)
    assert elig_hr.status.value == "waiting_schedule"
    assert elig_hr.wake_at_ms is not None and elig_hr.wake_at_ms > 1_798_275_900_000


def _build_loot_contract_harness(
    *,
    mode: str = "dispatch_normal",
    preempt_on_list: bool = False,
    now_ms: int = 1_798_275_900_000,
) -> tuple[WorldTreasureLootTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    fleet_svc = WorldFleetService()
    mod = WorldTreasureLootModule()
    unit = WorldTreasureLootTask(fleet_service=fleet_svc)
    mod.units = (unit,)
    reg = ModuleRegistry([mod])
    preempt_flag = [False]
    cfg = _sample_loot_cfg(repeat_attack=False)

    h = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        runtime_state={},
        start_wall_ms=now_ms,
        account_id=1,
        preempt_check_fn=(lambda: preempt_flag[0]) if preempt_on_list else None,
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "fleet0_checked": True,
        "dispatched": False,
    }
    hud_img = synthesize_clean_hud_frame()
    modal_img = synthesize_non_hud_frame(with_red_back=False)
    orig_click = h.bundle.ports.input_driver.click

    def _capture() -> CapturedFrame:
        img = hud_img if state["screen"] == "hud" else modal_img
        return CapturedFrame(
            frame_bgr=img.copy(),
            timestamp_s=h.bundle.ports.clock.now_ms() / 1000.0,
            frame_id=f"f_{state['screen']}",
            geometry=h.bundle.ports.window.locate_window(),
        )

    def _screen_lines() -> list[OcrLine]:
        sc = state["screen"]
        if sc == "hud" or mode == "false_positive":
            return []
        if sc == "overview":
            small_cnt = 0 if mode == "noop_empty" else 4
            return [
                OcrLine(text="搁浅的货轮", confidence=1.0, bbox=(80, 177, 255, 62)),
                OcrLine(
                    text="下次刷新时间 1分20秒", confidence=1.0, bbox=(80, 360, 306, 39)
                ),
                OcrLine(text="万吨货轮", confidence=1.0, bbox=(366, 641, 152, 46)),
                OcrLine(text="当前剩余:0", confidence=1.0, bbox=(377, 706, 148, 36)),
                OcrLine(text="中型货轮", confidence=1.0, bbox=(187, 946, 144, 45)),
                OcrLine(text="当前剩余:0", confidence=1.0, bbox=(194, 999, 146, 34)),
                OcrLine(text="小型货轮", confidence=1.0, bbox=(556, 949, 147, 41)),
                OcrLine(
                    text=f"当前剩余:{small_cnt}",
                    confidence=1.0,
                    bbox=(566, 1000, 143, 32),
                ),
                OcrLine(
                    text="今日可领奖次数:3", confidence=1.0, bbox=(296, 1375, 255, 34)
                ),
            ]
        if sc == "list":
            return [
                OcrLine(text="货轮列表", confidence=1.0, bbox=(352, 302, 187, 51)),
                OcrLine(text="小型货轮19", confidence=1.0, bbox=(255, 406, 197, 42)),
                OcrLine(text="占领舰队:0", confidence=1.0, bbox=(296, 464, 158, 33)),
            ]
        if sc == "target":
            return [
                OcrLine(text="小型货轮19", confidence=1.0, bbox=(355, 333, 184, 39)),
                OcrLine(text="占领舰队:0", confidence=1.0, bbox=(369, 391, 139, 34)),
                OcrLine(text="占领进度", confidence=1.0, bbox=(177, 445, 95, 27)),
                OcrLine(text="0%", confidence=1.0, bbox=(491, 448, 39, 24)),
            ]
        if sc == "world_map":
            return [OcrLine(text="基地", confidence=1.0, bbox=(770, 1633, 61, 29))]
        return []

    def _ocr_roi(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **_kwargs: Any,
    ) -> list[OcrLine]:
        _ = frame_bgr
        rx1, ry1, rx2, ry2 = roi
        out: list[OcrLine] = []
        for line in _screen_lines():
            cx = line.bbox[0] + line.bbox[2] * 0.5
            cy = line.bbox[1] + line.bbox[3] * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(
                    OcrLine(
                        text=line.text,
                        confidence=line.confidence,
                        bbox=(
                            int(line.bbox[0] - rx1),
                            int(line.bbox[1] - ry1),
                            int(line.bbox[2]),
                            int(line.bbox[3]),
                        ),
                    )
                )
        return out

    def _fake_verify_entry(
        frame_bgr: np.ndarray, *, frame_id: str | None = None
    ) -> Any:
        _ = (frame_bgr, frame_id)
        if state["screen"] == "hud":
            return SimpleNamespace(
                x=832.0, y=1035.0, context_kind="world_treasure_loot_entry"
            )
        return None

    def _fake_click_ctx(proof: Any, *, label: str = "") -> None:
        _ = proof
        if label.startswith("treasure_loot:open_entry_"):
            state["screen"] = "overview"
        elif label.startswith("treasure_loot:withdraw_close_list_"):
            state["screen"] = "overview"

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        res = orig_click(x, y, **kwargs)
        if label == "treasure_loot:open_list":
            state["screen"] = "list"
            if preempt_on_list:
                preempt_flag[0] = True
        elif label.startswith("treasure_loot:goto_"):
            state["screen"] = "target"
        elif label.startswith("treasure_loot:open_fleet_select_"):
            state["screen"] = "fleet_select"
        elif label.startswith("treasure_loot:depart_"):
            state["dispatched"] = True
            state["screen"] = "world_map"
        elif label.startswith("treasure_loot:withdraw_dismiss_list_"):
            state["screen"] = "overview"
        elif label.startswith("treasure_loot:withdraw_close_overview_"):
            state["screen"] = "hud"
        elif label.startswith(
            "treasure_loot:withdraw_return_base_"
        ) or label.startswith("treasure_loot:withdraw_dismiss_"):
            state["screen"] = "hud"
        return res

    def _fake_read_fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none",
                rows=(),
                gasoline_balance=None,
                gasoline_cost=None,
            )
        return FleetSelectSnapshot(
            frame_id="fleet_select",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队1",
                    state=FleetState.IDLE,
                    power=100_000,
                    checkbox=CheckboxState.CHECKED
                    if state["fleet0_checked"]
                    else CheckboxState.UNCHECKED,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    h.bundle.ports.vision.right_col.verify_treasure_loot_entry = _fake_verify_entry  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click_with_context_proof = _fake_click_ctx  # type: ignore[method-assign]
    fleet_svc.read_fleet_select = _fake_read_fleet_select  # type: ignore[method-assign]
    return unit, reg, h, state


def _build_treasure_loot_scenario() -> TaskContractScenario:
    """构造 `world.treasureLoot:loot` 的 ADR-0014 6 项离线契约测试矩阵场景。"""

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _state = _build_loot_contract_harness(mode="dispatch_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=True,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _state = _build_loot_contract_harness(mode="noop_empty")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _state = _build_loot_contract_harness(mode="false_positive")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_loot_contract_harness(
            mode="dispatch_normal",
            preempt_on_list=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_loot_contract_harness(mode="dispatch_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=WORLD_TREASURE_LOOT_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_treasure_loot_6_item_contract_matrix(case_id: str) -> None:
    """`world.treasureLoot:loot` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    run_contract_matrix_case(_build_treasure_loot_scenario(), case_id)


def test_treasure_loot_persist_state_against_real_engine_sink(tmp_path: Path) -> None:
    """回归：实机 `EngineSink(StateStore)` 持久化货轮冷却绝不触发异常且可精准还原。"""
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "loot_sink.db")
    acc = store.create_account(
        nickname="货轮落盘测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="loot_test_01",
        sort_order=1,
        default_desired_config=_sample_loot_cfg(),
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)
    now_ms = 1_798_275_900_000
    due_ms = now_ms + 80_000 + LOOT_REFRESH_BUFFER_MS

    cycle = CycleContext(
        account_id=acc_id,
        epoch="ep-loot-sink",
        day_key="2026-12-26",
        desired_config=_sample_loot_cfg(),
        projection=SimpleNamespace(),
        runtime_state={},
        ports=None,
        sink=sink,
        now_ms_override=now_ms,
    )
    ctx = TaskExecutionContext.from_cycle_context(cycle)

    asyncio.run(
        _persist_treasure_loot_state(
            ctx,
            module_id=WORLD_TREASURE_LOOT_MODULE_ID,
            next_due_at_ms=due_ms,
            snapshot_payload={"dailyRewardsRemaining": 3, "smallRemaining": 4},
        )
    )
    rt = asyncio.run(sink.get_runtime_state(acc_id))
    assert (
        rt["cooldowns"][f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}"]
        == due_ms
    )

    card = build_treasure_loot_card(
        ctx,
        module_id=WORLD_TREASURE_LOOT_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=now_ms,
    )
    assert card.card_name == WORLD_CARD_NAME
    assert card.meta["treasureLootNextDueAtMs"] == due_ms


def test_treasure_loot_rejects_dispatch_when_gasoline_none_or_modal_stays_open() -> (
    None
):
    """回归（Standards/Spec）：汽油不可信 (None) 或点击出征后选队弹窗未关闭时，严禁上报出征成功。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    fleet_svc = unit._fleet_service

    # 场景 A：汽油余额 OCR 返回 None -> 安全关窗拒发
    def _gas_none(ctx: Any, frame: Any) -> FleetSelectSnapshot | None:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return None
        return FleetSelectSnapshot(
            frame_id="fleet_select",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队1",
                    state=FleetState.IDLE,
                    power=100_000,
                    checkbox=CheckboxState.CHECKED,
                ),
            ),
            gasoline_balance=None,
            gasoline_cost=500,
        )

    fleet_svc.read_fleet_select = _gas_none  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is False
    assert state["dispatched"] is False


def test_treasure_loot_row2_nudge_does_not_permanently_prune_target() -> None:
    """回归（Rule 1）：行 2 目标经轻滑移入行 1 后不得被 seen_names 永久跳过，应正常出征。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    nudged = [False]
    orig_drag = h.bundle.ports.input_driver.drag

    def _wrapped_drag(
        sx: float, sy: float, ex: float, ey: float, **kwargs: Any
    ) -> None:
        if str(kwargs.get("label", "")).startswith("treasure_loot:nudge_row2_safe_"):
            nudged[0] = True
        orig_drag(sx, sy, ex, ey, **kwargs)

    def _row2_then_row1_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **_kwargs: Any,
    ) -> list[OcrLine]:
        _ = frame_bgr
        rx1, ry1, rx2, ry2 = roi
        sc = state["screen"]
        if sc == "list":
            # 轻滑前货轮在行 2 (y=908)，轻滑后移至行 1 (y=656)
            y_base = 656 if nudged[0] else 908
            lines = [
                OcrLine(text="货轮列表", confidence=1.0, bbox=(352, 302, 187, 51)),
                OcrLine(text="小型货轮19", confidence=1.0, bbox=(255, y_base, 197, 42)),
                OcrLine(
                    text="占领舰队:0", confidence=1.0, bbox=(296, y_base + 58, 158, 33)
                ),
            ]
        elif sc == "overview":
            lines = [
                OcrLine(text="搁浅的货轮", confidence=1.0, bbox=(80, 177, 255, 62)),
                OcrLine(
                    text="下次刷新时间 1分20秒", confidence=1.0, bbox=(80, 360, 306, 39)
                ),
                OcrLine(text="小型货轮", confidence=1.0, bbox=(556, 949, 147, 41)),
                OcrLine(text="当前剩余:1", confidence=1.0, bbox=(566, 1000, 143, 32)),
                OcrLine(
                    text="今日可领奖次数:3", confidence=1.0, bbox=(296, 1375, 255, 34)
                ),
            ]
        elif sc == "target":
            lines = [
                OcrLine(text="小型货轮19", confidence=1.0, bbox=(355, 333, 184, 39)),
                OcrLine(text="占领舰队:0", confidence=1.0, bbox=(369, 391, 139, 34)),
                OcrLine(text="占领进度", confidence=1.0, bbox=(177, 445, 95, 27)),
                OcrLine(text="0%", confidence=1.0, bbox=(491, 448, 39, 24)),
            ]
        elif sc == "world_map":
            lines = [OcrLine(text="基地", confidence=1.0, bbox=(770, 1633, 61, 29))]
        else:
            lines = []
        out: list[OcrLine] = []
        for line in lines:
            cx = line.bbox[0] + line.bbox[2] * 0.5
            cy = line.bbox[1] + line.bbox[3] * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(
                    OcrLine(
                        text=line.text,
                        confidence=line.confidence,
                        bbox=(
                            int(line.bbox[0] - rx1),
                            int(line.bbox[1] - ry1),
                            int(line.bbox[2]),
                            int(line.bbox[3]),
                        ),
                    )
                )
        return out

    h.bundle.ports.input_driver.drag = _wrapped_drag  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _row2_then_row1_ocr  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert nudged[0] is True
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED


def test_treasure_loot_withdraw_clicks_overview_red_x_and_list_dismiss() -> None:
    """实机回归：总览弹窗不支持点空白关闭，withdraw 须点右上角红 X (778, 196)；列表页先退总览再关红 X。"""
    from backend.engine.core.contracts import WithdrawReason
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_MODAL_SAFE_DISMISS_PT,
        LOOT_OVERVIEW_CLOSE_PT,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="noop_empty")
    state["screen"] = "list"
    clicks: list[tuple[float, float, str]] = []

    def _strict_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label", ""))
        clicks.append((float(x), float(y), label))
        if state["screen"] == "list" and abs(x - LOOT_MODAL_SAFE_DISMISS_PT[0]) < 15:
            state["screen"] = "overview"
        elif (
            state["screen"] == "overview"
            and abs(x - LOOT_OVERVIEW_CLOSE_PT[0]) < 15
            and abs(y - LOOT_OVERVIEW_CLOSE_PT[1]) < 15
        ):
            state["screen"] = "hud"
        # 点左侧空白 (32, 800) 在总览页上故意不关闭，复现实机行为

    # 场景 A：无 verify_world_treasure_loot_list_close 时退化走空白关闭列表，再点红 X 关总览
    h.bundle.ports.vision.right_col.verify_treasure_loot_list_close = None  # type: ignore[assignment]
    h.bundle.ports.input_driver.click = _strict_click  # type: ignore[method-assign]
    asyncio.run(unit.withdraw(h.ctx, reason=WithdrawReason.COMPLETED))
    assert state["screen"] == "hud"
    assert len(clicks) == 2
    assert clicks[0][2].startswith("treasure_loot:withdraw_dismiss_list_")
    assert clicks[1][2].startswith("treasure_loot:withdraw_close_overview_")
    assert abs(clicks[1][0] - LOOT_OVERVIEW_CLOSE_PT[0]) < 1.0
    assert abs(clicks[1][1] - LOOT_OVERVIEW_CLOSE_PT[1]) < 1.0

    # 场景 B：当 vision 提供 verify_world_treasure_loot_list_close 时，优先走 StrongContextProof 点白 X (825, 323)
    state["screen"] = "list"
    proof_clicks: list[tuple[float, float, str]] = []
    h.bundle.ports.vision.right_col.verify_treasure_loot_list_close = (  # type: ignore[method-assign]
        lambda frame_bgr, **kw: SimpleNamespace(
            x=825.0, y=323.0, context_kind="world_treasure_loot_entry"
        )
    )

    def _proof_click(proof: Any, *, label: str = "") -> None:
        proof_clicks.append((float(proof.x), float(proof.y), label))
        if label.startswith("treasure_loot:withdraw_close_list_"):
            state["screen"] = "overview"

    h.bundle.ports.input_driver.click_with_context_proof = _proof_click  # type: ignore[method-assign]
    asyncio.run(unit.withdraw(h.ctx, reason=WithdrawReason.COMPLETED))
    assert state["screen"] == "hud"
    assert len(proof_clicks) == 1
    assert proof_clicks[0] == (825.0, 323.0, "treasure_loot:withdraw_close_list_1")


def test_treasure_loot_withdraw_returns_to_base_via_anchor_when_ocr_drops_char() -> (
    None
):
    """实机回归：世界大地图右下角「基地」OCR 漏字为「地」或空时，须凭 hud_return_to_base 模板锚点直接点回基地。"""
    from backend.engine.core.contracts import WithdrawReason
    from backend.engine.shared.world_fleet.layout import WORLD_RETURN_TO_BASE_PT
    from backend.vision.ports import OcrLine

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    state["screen"] = "world_map"
    clicks: list[tuple[float, float, str]] = []

    def _dropped_char_ocr(
        frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **kwargs: Any
    ) -> list[OcrLine]:
        _ = (frame_bgr, kwargs)
        rx1, ry1, _rx2, _ry2 = roi
        if rx1 >= 700 and ry1 >= 1580:
            # 复现 2026-12-27 12:00:20 实机截帧：右下角「基地」被识别为单字「地」
            return [OcrLine(text="地", confidence=1.0, bbox=(20, 20, 40, 40))]
        return []

    orig_match = h.bundle.ports.vision.match_ui_anchor

    def _anchor_match(frame_bgr: np.ndarray, anchor_name: str, **kwargs: Any) -> Any:
        if anchor_name == "hud_return_to_base":
            if state["screen"] == "world_map":
                return SimpleNamespace(matched=True, score=0.9533, center=(795, 1605))
            return SimpleNamespace(matched=False, score=0.0, center=(0, 0))
        return orig_match(frame_bgr, anchor_name, **kwargs)

    def _strict_world_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label", ""))
        clicks.append((float(x), float(y), label))
        if (
            state["screen"] == "world_map"
            and abs(x - WORLD_RETURN_TO_BASE_PT[0]) < 15
            and abs(y - WORLD_RETURN_TO_BASE_PT[1]) < 15
        ):
            state["screen"] = "hud"

    h.bundle.ports.vision.ocr_roi = _dropped_char_ocr  # type: ignore[method-assign]
    h.bundle.ports.vision.match_ui_anchor = _anchor_match  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _strict_world_click  # type: ignore[method-assign]

    asyncio.run(unit.withdraw(h.ctx, reason=WithdrawReason.COMPLETED))
    assert state["screen"] == "hud"
    assert len(clicks) == 1
    assert clicks[0][2] == "treasure_loot:withdraw_return_base_1"
    assert abs(clicks[0][0] - WORLD_RETURN_TO_BASE_PT[0]) < 1.0
    assert abs(clicks[0][1] - WORLD_RETURN_TO_BASE_PT[1]) < 1.0


def test_treasure_loot_withdraw_dismisses_target_popup_before_returning_to_base() -> None:
    """实机回归：世界大地图上叠加货轮详情弹窗时，withdraw 须自内向外先关详情再点回基地。"""
    from backend.engine.core.contracts import WithdrawReason
    from backend.engine.shared.world_fleet.layout import WORLD_RETURN_TO_BASE_PT
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_MODAL_SAFE_DISMISS_PT,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    state["screen"] = "target"
    clicks: list[tuple[float, float, str]] = []

    orig_match = h.bundle.ports.vision.match_ui_anchor

    def _anchor_match(frame_bgr: np.ndarray, anchor_name: str, **kwargs: Any) -> Any:
        if anchor_name == "hud_return_to_base":
            if state["screen"] in ("target", "world_map"):
                return SimpleNamespace(matched=True, score=0.95, center=(795, 1605))
            return SimpleNamespace(matched=False, score=0.0, center=(0, 0))
        return orig_match(frame_bgr, anchor_name, **kwargs)

    def _layered_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label", ""))
        clicks.append((float(x), float(y), label))
        if state["screen"] == "target" and abs(x - LOOT_MODAL_SAFE_DISMISS_PT[0]) < 15:
            state["screen"] = "world_map"
        elif (
            state["screen"] == "world_map"
            and abs(x - WORLD_RETURN_TO_BASE_PT[0]) < 15
            and abs(y - WORLD_RETURN_TO_BASE_PT[1]) < 15
        ):
            state["screen"] = "hud"

    h.bundle.ports.vision.match_ui_anchor = _anchor_match  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _layered_click  # type: ignore[method-assign]

    asyncio.run(unit.withdraw(h.ctx, reason=WithdrawReason.PREEMPTED))
    assert state["screen"] == "hud"
    assert [c[2] for c in clicks] == [
        "treasure_loot:withdraw_dismiss_target_1",
        "treasure_loot:withdraw_return_base_2",
    ]


def test_treasure_loot_dispatches_with_default_max_personal_progress_20() -> None:
    """实机回归：默认 maxPersonalProgress=20 时列表预筛放行并完成 0% 货轮出征。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    # 将配置改为实机默认 maxPersonalProgress=20
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0][
        "maxPersonalProgress"
    ] = 20
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED


def test_treasure_loot_repeat_attack_wakes_on_busy_fleet_return() -> None:
    """货轮仍在但目标舰队正行军且开启 repeatAttack 时，按最早返航倒计时 + 5s 精准唤醒补刀。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0][
        "maxPersonalProgress"
    ] = 100
    start_ms = h.bundle.ports.clock.now_ms()

    def _busy_fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none",
                rows=(),
                gasoline_balance=None,
                gasoline_cost=None,
            )
        return FleetSelectSnapshot(
            frame_id="fleet_select",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.MARCHING,
                    power=8_248_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=42,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    unit._fleet_service.read_fleet_select = _busy_fleet_select  # type: ignore[method-assign]
    orig_click = h.bundle.ports.input_driver.click

    def _close_busy_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label == "treasure_loot:close_fleet_select_no_idle":
            state["screen"] = "world_map"
        return orig_click(x, y, **kwargs)

    h.bundle.ports.input_driver.click = _close_busy_click  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    # 42s 返航 + 5s 缓冲 = 47s（显著早于 80s 刷新倒计时）
    assert start_ms + 42_000 <= wake_at <= start_ms + 55_000


def test_treasure_loot_repeat_attack_dispatch_returns_waiting_schedule_for_same_wave_wake() -> (
    None
):
    """实机回归：开启 repeatAttack 出征成功后须返回 WAITING_SCHEDULE(60s)，确保同波次内准点唤醒补刀。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    start_ms = h.bundle.ports.clock.now_ms()
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is True
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    assert start_ms + 55_000 <= wake_at <= start_ms + 70_000


def test_farm_growing_plot_info_clamps_absurd_ocr_duration() -> None:
    """实机回归：农田 OCR 误读出 500 小时须丢弃为 0，且农田单查唤醒间隔严格上限 30 分钟。"""
    from backend.engine.modules.island.farm import (
        FARM_COOLDOWN_NEXT_MATURE_AT_KEY,
        FARM_MAX_SINGLE_CHECK_WAIT_S,
        _parse_growing_plot_info,
        resolve_stored_farm_wake_at_ms,
    )

    crop_ok, rem_ok = _parse_growing_plot_info("胡萝卜 49分26秒 加速")
    assert crop_ok == "胡萝卜" and rem_ok == 49 * 60 + 26

    crop_bad, rem_bad = _parse_growing_plot_info("小麦 500小时12分 加速")
    assert crop_bad == "小麦" and rem_bad == 0

    now_ms = 1_798_334_000_000
    # 50 分钟后成熟的作物，单查唤醒钳制在 30 分钟
    wake_ms, tag = resolve_stored_farm_wake_at_ms(
        {
            "cooldowns": {
                f"island.farm:{FARM_COOLDOWN_NEXT_MATURE_AT_KEY}": now_ms
                + 50 * 60 * 1000
            }
        },
        now_ms=now_ms,
    )
    assert tag == "farm_shortest"
    assert wake_ms == now_ms + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000

    # 10 分钟后成熟的作物保持精准成熟唤醒（+2m 延迟 = 12m < 30m）
    wake_short, _ = resolve_stored_farm_wake_at_ms(
        {
            "cooldowns": {
                f"island.farm:{FARM_COOLDOWN_NEXT_MATURE_AT_KEY}": now_ms
                + 10 * 60 * 1000
            }
        },
        now_ms=now_ms,
    )
    assert wake_short is not None and wake_short < now_ms + 15 * 60 * 1000

    # compute_farm_independent_wake_at_ms 同样受 30 分钟单查上限钳制
    from backend.engine.modules.island.farm import compute_farm_independent_wake_at_ms

    ind_wake_ms, ind_tag = compute_farm_independent_wake_at_ms(
        now_ms=now_ms,
        earliest_farm_ms=now_ms + 50 * 60 * 1000,
    )
    assert ind_tag == "farm_shortest"
    assert ind_wake_ms == now_ms + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000


def test_treasure_loot_open_list_retries_when_first_click_stays_on_overview() -> None:
    """实机回归：点击「货轮列表」首击被吞仍停在总览弹窗时，须自动补点一次并成功完成出征。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    orig_click = h.bundle.ports.input_driver.click
    open_clicks: list[str] = []

    def _swallow_first_open_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_list"):
            open_clicks.append(label)
            if len(open_clicks) == 1:
                # 首次点击被吞，画面仍留在总览弹窗
                return None
            state["screen"] = "list"
            return None
        return orig_click(x, y, **kwargs)

    h.bundle.ports.input_driver.click = _swallow_first_open_click  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert len(open_clicks) == 2
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED


def _wrap_long_refresh_ocr(orig_ocr: Any, minutes: int) -> Any:
    """测试辅助：将总览弹窗刷新倒计时替换为较长分钟数，以区分短重试/行军唤醒与下轮刷新。"""

    def _wrapped(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        lines = orig_ocr(frame_bgr, roi, **kwargs)
        return [
            OcrLine(
                text=f"下次刷新时间 {minutes}分00秒"
                if "下次刷新时间" in ln.text
                else ln.text,
                confidence=ln.confidence,
                bbox=ln.bbox,
            )
            for ln in lines
        ]

    return _wrapped


def test_treasure_loot_list_unverified_uses_short_transient_retry_instead_of_next_refresh() -> (
    None
):
    """实机回归（13:06:54 现场）：目标档位仍有剩余货轮但点击「货轮列表」未验真时，不得睡到 33 分钟后下轮刷新，须 30s 短冷却重试。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_TRANSIENT_RETRY_S,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    start_ms = h.bundle.ports.clock.now_ms()
    orig_click = h.bundle.ports.input_driver.click

    def _never_open_list(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_list"):
            # 模拟列表弹窗始终未打开，画面停留在总览弹窗
            return None
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 33
    )  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _never_open_list  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    # 必须按 30s 短重试唤醒，而不是被 33 分钟刷新倒计时拉到 13:39:57
    assert start_ms + (LOOT_TRANSIENT_RETRY_S - 5) * 1000 <= wake_at <= start_ms + (
        LOOT_TRANSIENT_RETRY_S + 10
    ) * 1000


def test_treasure_loot_transient_dispatch_failure_uses_short_retry_when_stock_remains() -> (
    None
):
    """实机回归：目标档位仍有货轮，但前往后未检测到货轮详情/选队弹窗时，须 30s 短冷却重试而非睡到下轮刷新。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_TRANSIENT_RETRY_S,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    start_ms = h.bundle.ports.clock.now_ms()
    orig_click = h.bundle.ports.input_driver.click

    def _drop_fleet_select(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_fleet_select_"):
            # 点击前往后选队弹窗未弹出
            state["screen"] = "world_map"
            return None
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 40
    )  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _drop_fleet_select  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    assert start_ms + (LOOT_TRANSIENT_RETRY_S - 5) * 1000 <= wake_at <= start_ms + (
        LOOT_TRANSIENT_RETRY_S + 10
    ) * 1000


def test_treasure_loot_list_ocr_misses_all_rows_uses_short_retry() -> None:
    """实机回归：总览明示目标档位有船，但货轮列表行 OCR 瞬态未识出任何目标行时，须 30s 短冷却重试而非睡到下小时。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_TRANSIENT_RETRY_S,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    start_ms = h.bundle.ports.clock.now_ms()
    base_ocr = _wrap_long_refresh_ocr(h.bundle.ports.vision.ocr_roi, 35)

    def _blank_rows_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        roi_name = str(kwargs.get("roi_name") or "")
        if roi_name.startswith("loot_list_row_"):
            return []
        return base_ocr(frame_bgr, roi, **kwargs)

    h.bundle.ports.vision.ocr_roi = _blank_rows_ocr  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert rep.pipeline_report is not None
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    assert start_ms + (LOOT_TRANSIENT_RETRY_S - 5) * 1000 <= wake_at <= start_ms + (
        LOOT_TRANSIENT_RETRY_S + 10
    ) * 1000


def test_treasure_loot_busy_fleet_without_repeat_attack_still_wakes_on_return() -> None:
    """实机回归：未开启 repeatAttack 但首次进场时目标舰队正行军未派出一队，须按返航倒计时 + 5s 唤醒抢船而非跳过整波。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = False
    start_ms = h.bundle.ports.clock.now_ms()
    orig_click = h.bundle.ports.input_driver.click

    def _busy_fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none",
                rows=(),
                gasoline_balance=None,
                gasoline_cost=None,
            )
        return FleetSelectSnapshot(
            frame_id="fleet_select",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.MARCHING,
                    power=8_248_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=35,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    def _close_busy_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label == "treasure_loot:close_fleet_select_no_idle":
            state["screen"] = "world_map"
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 45
    )  # type: ignore[method-assign]
    unit._fleet_service.read_fleet_select = _busy_fleet_select  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _close_busy_click  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    # 35s 返航 + 5s 缓冲 = 40s（远早于 45 分钟刷新倒计时）
    assert start_ms + 35_000 <= wake_at <= start_ms + 50_000


def test_observe_treasure_loot_list_tolerates_whitespace_in_title() -> None:
    """回归：OCR 将标题识别为「货轮 列表」等含空格变体时仍正向验真货轮列表弹窗。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        observe_treasure_loot_list,
    )

    _unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    state["screen"] = "list"
    orig_ocr = h.bundle.ports.vision.ocr_roi

    def _spaced_title_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        lines = orig_ocr(frame_bgr, roi, **kwargs)
        return [
            OcrLine(
                text="货轮 列表" if ln.text == "货轮列表" else ln.text,
                confidence=ln.confidence,
                bbox=ln.bbox,
            )
            for ln in lines
        ]

    h.bundle.ports.vision.ocr_roi = _spaced_title_ocr  # type: ignore[method-assign]
    obs = observe_treasure_loot_list(h.ctx, h.bundle.ports.window.capture_frame())
    assert obs.is_list_panel is True
    assert len(obs.rows) == 1
    assert obs.rows[0].name == "小型货轮19"


def test_treasure_loot_dispatch_uses_world_fleet_bar_march_countdown_for_repeat_wake() -> (
    None
):
    """实机改进：出征后零弹窗调用真实 WorldFleetService.read_world_status 读大地图舰队单程倒计时 T，按 2*T+5s 唤醒补刀并落事件。"""
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus

    assert hasattr(WorldFleetService, "read_world_status")
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    start_ms = h.bundle.ports.clock.now_ms()

    def _fake_world_status(ctx: Any, frame: Any = None) -> WorldFleetStatus:
        _ = (ctx, frame)
        return WorldFleetStatus(
            frame_id="bar_post_depart",
            slots=(
                FleetSlot(index=0, state=FleetState.MARCHING, march_remaining_s=72),
            ),
            coarse_gasoline=50_000,
        )

    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 40
    )  # type: ignore[method-assign]
    unit._fleet_service.read_world_status = _fake_world_status  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert outcome.event is not None
    assert "成功出征 1 支舰队" in str(
        outcome.event.title if hasattr(outcome.event, "title") else outcome.event
    )
    wake_at = outcome.wake_at_ms
    assert wake_at is not None
    # 单程 72s -> 零多余 +10s 缓冲，按单程抵达 72s 精准到点复查
    assert start_ms + 67_000 <= wake_at <= start_ms + 77_000


def test_treasure_loot_empty_stock_arms_post_loot_repair_once_per_hour() -> None:
    """实机需求：发现目标档位货轮已无剩余时，立即写入 loot_repair_due_at 并通过 peer_drafts 唤醒 TaskScheduler 中休眠的修船槽位。"""
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
        WorldTreasureLootRepairTask,
        shanghai_hour_key,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_DONE_HOUR_KEY,
        LOOT_REPAIR_DUE_AT_KEY,
        LOOT_REPAIR_TRIGGER_HOUR_KEY,
    )

    unit, _reg, h, _state = _build_loot_contract_harness(mode="noop_empty")
    h.ctx.desired_config["world"]["fleet"] = {"repair": True}
    now_ms = h.bundle.ports.clock.now_ms()

    # 1. 在真实 TaskScheduler 上验证同波次 peer_drafts 解除原本长休眠的 repair 槽位
    mod = WorldTreasureLootModule()
    repair_task = WorldTreasureLootRepairTask()
    mod.units = (unit, repair_task)
    sched_reg = ModuleRegistry([mod])
    sched = TaskScheduler(registry=sched_reg, clock_fn=lambda: now_ms)
    cycle_ctx = CycleContext(
        account_id=1,
        epoch="ep-loot-repair",
        day_key="2026-12-26",
        desired_config=h.ctx.desired_config,
        projection=None,
        sink=None,
        runtime_state=h.ctx.runtime_state,
    )
    asyncio.run(sched.refresh_eligibility(cycle_ctx))
    # 初始状态下 repair 处于长休眠等待（远晚于 now_ms）
    repair_slot = sched._slots[WORLD_TREASURE_LOOT_REPAIR_TASK_ID]
    assert repair_slot.wake_at_ms is not None and repair_slot.wake_at_ms > now_ms

    # 执行 loot 发现目标货轮剩余 0 -> 通过 peer_outcomes 立即将 repair 槽位唤醒为 ready
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID in outcome.peer_outcomes
    sched._apply_outcome_to_slot(
        repair_slot,
        outcome.peer_outcomes[WORLD_TREASURE_LOOT_REPAIR_TASK_ID],
        ctx=cycle_ctx,
        now_ms=now_ms + 1_000,
    )
    ready_ids = [s.descriptor.task_id for s in sched._ready_schedulable_slots(now_ms + 1_000)]
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID in ready_ids

    cds = h.ctx.runtime_state.get("cooldowns", {})
    repair_key = f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}"
    trigger_key = f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_TRIGGER_HOUR_KEY}"
    assert int(cds.get(repair_key, 0)) >= now_ms
    assert int(cds.get(trigger_key, 0)) == shanghai_hour_key(now_ms)

    # 2. 若本小时已修完，再次遇空船不再重复写入 loot_repair_due_at 或唤醒 repair
    unit2, _reg2, h2, _state2 = _build_loot_contract_harness(mode="noop_empty")
    h2.ctx.desired_config["world"]["fleet"] = {"repair": True}
    done_key = f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DONE_HOUR_KEY}"
    h2.ctx.runtime_state = {"cooldowns": {done_key: shanghai_hour_key(now_ms)}}
    rep2 = asyncio.run(h2.runner.run_task_unit(unit2, h2.ctx))
    assert rep2.pipeline_report is not None
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID not in rep2.pipeline_report.outcome.peer_outcomes
    cds2 = h2.ctx.runtime_state.get("cooldowns", {})
    assert int(cds2.get(repair_key, 0)) == 0


def test_treasure_loot_repair_task_repairs_idle_and_waits_for_marching_fleet() -> None:
    """实机回归：货轮后修船通过 read_world_status 跳过返航舰队并按倒计时补修，且跨整点补修按原始触发小时记完成不污染新整点。"""
    from datetime import datetime
    from backend.engine.mock_engine import SHANGHAI_TZ
    from backend.engine.shared.world_fleet.fleet_repair import (
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_SAFE_DISMISS_PT,
    )
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus
    from backend.engine.modules.world.treasure_loot.repair import (
        WorldTreasureLootRepairTask,
        shanghai_hour_key,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_DONE_HOUR_KEY,
        LOOT_REPAIR_DUE_AT_KEY,
        LOOT_REPAIR_TRIGGER_HOUR_KEY,
    )

    fleet_svc = WorldFleetService()
    repair_task = WorldTreasureLootRepairTask(fleet_service=fleet_svc)
    mod = WorldTreasureLootModule()
    mod.units = (repair_task,)
    reg = ModuleRegistry([mod])
    cfg = _sample_loot_cfg()
    cfg["world"]["fleet"] = {"repair": True}
    cfg["world"]["treasureLoot"]["fleets"][1] = {
        "enabled": True,
        "levels": 3,
        "hours": [],
        "participationMode": "always",
        "departureProgressMax": 99,
        "maxPersonalProgress": 100,
        "repeatAttack": True,
    }
    # 模拟 13:59:30 发现空船触发修船（trigger_hour = 13），返航后 14:00:15 才补修完
    trigger_ms = int(
        datetime(2026, 12, 27, 13, 59, 30, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )
    trigger_hour = shanghai_hour_key(trigger_ms)
    h = build_contract_offline_context(
        frames=[synthesize_non_hud_frame(with_red_back=False)],
        registry=reg,
        desired_config=cfg,
        runtime_state={
            "cooldowns": {
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}": trigger_ms,
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_TRIGGER_HOUR_KEY}": trigger_hour,
            }
        },
        start_wall_ms=trigger_ms,
        account_id=1,
    )

    state: dict[str, Any] = {
        "fleet1_marching": True,
        "detail_open": False,
        "repair_clicked": [],
        "repaired_fleets": set(),
        "selected_idx": 0,
    }

    def _fake_world_status(ctx: Any, frame: Any = None) -> WorldFleetStatus:
        _ = (ctx, frame)
        return WorldFleetStatus(
            frame_id="bar",
            slots=(
                FleetSlot(index=0, state=FleetState.IDLE, march_remaining_s=None),
                FleetSlot(
                    index=1,
                    state=FleetState.MARCHING
                    if state["fleet1_marching"]
                    else FleetState.IDLE,
                    march_remaining_s=38 if state["fleet1_marching"] else None,
                ),
            ),
            coarse_gasoline=50_000,
        )

    def _fake_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        _ = (frame_bgr, roi, kwargs)
        if not state["detail_open"]:
            return []
        if state["selected_idx"] in state["repaired_fleets"]:
            return [
                OcrLine(text="耐久度 1200/2000", confidence=1.0, bbox=(50, 50, 200, 30)),
                OcrLine(text="正在维修中", confidence=1.0, bbox=(50, 200, 150, 30)),
            ]
        return [
            OcrLine(text="耐久度 1200/2000", confidence=1.0, bbox=(50, 50, 200, 30)),
            OcrLine(text="维修", confidence=1.0, bbox=(120, 800, 80, 40)),
        ]

    def _fake_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        if "select_fleet_" in label:
            state["selected_idx"] = int(label.rsplit("_", 1)[-1]) - 1
        elif "view_fleet_" in label:
            state["detail_open"] = True
        elif abs(x - FLEET_DETAIL_REPAIR_SAFE_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_REPAIR_SAFE_PT[1]
        ) < 5:
            state["repair_clicked"].append(state["selected_idx"] + 1)
            state["repaired_fleets"].add(state["selected_idx"])
        elif abs(x - FLEET_DETAIL_SAFE_DISMISS_PT[0]) < 5:
            state["detail_open"] = False

    fleet_svc.read_world_status = _fake_world_status  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _fake_ocr  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _fake_click  # type: ignore[method-assign]

    # 第一轮（13:59:30）：舰队 1 空闲直接修，舰队 2 返航剩余 38s -> 43s 后（14:00:13）补修
    draft1 = asyncio.run(repair_task.execute(h.ctx))
    assert state["repair_clicked"] == [1]
    assert draft1.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft1.claimed_made_progress is True
    assert draft1.wake_at_ms is not None
    assert trigger_ms + 38_000 <= draft1.wake_at_ms <= trigger_ms + 50_000

    # 第二轮（跨整点 14:00:15）：舰队 2 返航归港 -> 补修舰队 2，done_hour 记原始 13 点，绝不污染 14 点
    h.bundle.ports.clock.sleep_interruptible(45.0)
    state["fleet1_marching"] = False
    draft2 = asyncio.run(repair_task.execute(h.ctx))
    assert state["repair_clicked"] == [1, 2]
    assert draft2.status is TaskOutcomeStatus.COMPLETED
    cds = h.ctx.runtime_state.get("cooldowns", {})
    assert int(cds[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}"]) == 0
    assert int(cds[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_TRIGGER_HOUR_KEY}"]) == 0
    assert int(cds[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DONE_HOUR_KEY}"]) == trigger_hour


def test_treasure_loot_default_tier_is_p0_and_manual_trigger_preempts_same_tier() -> None:
    """实机改进：货轮默认 P0；手动直启可抢占非 P0 任务（含 P2 抢 P1）但绝不打断 P0；19:58 城战独占窗开启瞬间强制抢占 P0 货轮。"""
    from datetime import datetime
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskRole,
    )
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.mock_engine import SHANGHAI_TZ

    assert WorldTreasureLootTask.descriptor.default_tier is PriorityTier.P0
    assert WorldTreasureLootTask.descriptor.default_order == 10

    class _DummyTask(BaseAutonomousTask):
        def __init__(self, tid: str, tier: PriorityTier) -> None:
            self.descriptor = TaskDescriptor(
                task_id=tid,
                display_name=tid,
                role=TaskRole.STANDALONE,
                default_tier=tier,
                default_order=10,
                preemptible=True,
                leaves_clean_hud=False,
                min_dwell_s=15.0,
            )

        def evaluate_eligibility(self, view: EligibilityView) -> Any:
            _ = view
            from backend.engine.core.contracts import TaskEligibility

            return TaskEligibility.runnable()

        def execute(self, ctx: TaskExecutionContext, *, entry: Any = None, session: Any = None) -> Any:
            _ = (ctx, entry, session)
            raise NotImplementedError

    class _DummyMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="dummy.preempt", target_card="世界")

        def __init__(self) -> None:
            self.units = (
                _DummyTask("dummy.preempt:p0", PriorityTier.P0),
                _DummyTask("dummy.preempt:p1", PriorityTier.P1),
                _DummyTask("dummy.preempt:p2", PriorityTier.P2),
            )

    from backend.engine.modules.city_war.task import CityWarModule

    reg = ModuleRegistry([_DummyMod(), CityWarModule()])
    now_ms = int(datetime(2026, 12, 27, 13, 15, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    cw_cfg = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": True,
                "fleets": [{"enabled": True}, {"enabled": False}, {"enabled": False}],
            }
        }
    }
    sched = TaskScheduler(registry=reg, clock_fn=lambda: now_ms)
    cycle_ctx = CycleContext(
        account_id=1,
        epoch="ep-preempt",
        day_key="2026-12-27",
        desired_config=cw_cfg,
        projection=None,
        sink=None,
        runtime_state={},
    )
    asyncio.run(sched.refresh_eligibility(cycle_ctx))
    slot_p1 = sched._slots["dummy.preempt:p1"]
    slot_p0 = sched._slots["dummy.preempt:p0"]
    slot_p1.is_running = True
    slot_p1.running_started_at_ms = now_ms
    slot_p1.dwell_started_at_ms = now_ms

    # 1. 手动直启 P2 可打断运行中的 P1（含 15s 最小驻留窗内）
    sched.request_manual_trigger("dummy.preempt:p2", now_ms=now_ms + 1_000)
    assert sched.should_preempt_running(now_ms=now_ms + 1_000) is True

    # 2. 但手动直启 P2 绝不打断正在运行的 P0 强时效任务
    slot_p1.is_running = False
    slot_p0.is_running = True
    slot_p0.running_started_at_ms = now_ms
    slot_p0.dwell_started_at_ms = now_ms
    assert sched.should_preempt_running(now_ms=now_ms + 1_000) is False

    # 3. 19:58:00 城战独占窗开启瞬间，即使运行中的非城战任务为 P0 也必须立即软抢占让权
    cw_start_ms = int(
        datetime(2026, 12, 27, 19, 58, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )
    assert sched.should_preempt_running(now_ms=cw_start_ms) is True


def _build_treasure_loot_repair_contract_harness(
    *,
    damaged: bool = True,
    fail_entry: bool = False,
    preempt_after_first_fleet: bool = False,
) -> tuple[Any, ModuleRegistry, ContractTestHarness]:
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_DUE_AT_KEY,
    )
    from backend.vision.templates import VisionTemplateStore
    from tests.test_city_war_contract import _synth_world_frame, make_clean_hud_frame

    tpl_store = VisionTemplateStore()
    desired = _sample_loot_cfg()
    desired["world"]["fleet"] = {"repair": True}
    desired["world"]["treasureLoot"]["fleets"][1] = {
        "enabled": True,
        "levels": 3,
        "hours": [],
        "participationMode": "always",
        "departureProgressMax": 99,
        "maxPersonalProgress": 100,
        "repeatAttack": True,
    }
    mod = WorldTreasureLootModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(WORLD_TREASURE_LOOT_REPAIR_TASK_ID)
    assert unit is not None

    clean_hud = make_clean_hud_frame(tpl_store)
    world_frame = _synth_world_frame(tpl_store)
    now_ms = 1_798_275_900_000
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
        runtime_state={
            "cooldowns": {
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}": now_ms
            }
        },
        start_wall_ms=now_ms,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )

    def _cap() -> CapturedFrame:
        state["seq"] += 1
        fid = f"tl-repair-{state['seq']}"
        img = clean_hud.copy() if state["screen"] == "base" else world_frame.copy()
        return CapturedFrame(
            frame_bgr=img, timestamp_s=float(state["seq"]), frame_id=fid
        )

    def _clk(x: float, y: float, **kw: Any) -> None:
        label = str(kw.get("label") or "")
        if state["screen"] == "base" and y >= 1630.0:
            if not fail_entry:
                state["screen"] = "world"
        elif label.startswith("treasure_loot_repair:view_fleet_"):
            state["screen"] = "detail"
        elif label.startswith("treasure_loot_repair:repair_fleet_"):
            state["repaired"] = True
            if preempt_after_first_fleet:
                state["preempt"] = True
        elif label.startswith("treasure_loot_repair:close_fleet_") or label.startswith(
            "treasure_loot_repair:withdraw_close_detail"
        ):
            state["screen"] = "world"
        elif state["screen"] == "world" and y >= 1630.0:
            state["screen"] = "base"

    def _ocr(
        _img: np.ndarray,
        roi: tuple[int, int, int, int],
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]:
        _ = (roi, frame_id, roi_name)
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
    harness.bundle.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]
    return unit, reg, harness


def _build_treasure_loot_repair_scenario() -> TaskContractScenario:
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    )

    def _normal() -> ContractCaseSetup:
        unit, reg, h = _build_treasure_loot_repair_contract_harness(damaged=True)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        unit, reg, h = _build_treasure_loot_repair_contract_harness(damaged=False)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_pos() -> ContractCaseSetup:
        unit, reg, h = _build_treasure_loot_repair_contract_harness(fail_entry=True)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
            expect_made_progress=False,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h = _build_treasure_loot_repair_contract_harness(
            damaged=True, preempt_after_first_fleet=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expect_made_progress=True,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h = _build_treasure_loot_repair_contract_harness(damaged=True)
        return ContractCaseSetup(unit=unit, harness=h, registry=reg)

    return TaskContractScenario(
        task_id=WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_pos,
        missing_facts=None,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_treasure_loot_repair_contract_matrix_6_invariants(case_id: str) -> None:
    run_contract_matrix_case(_build_treasure_loot_repair_scenario(), case_id)


def test_estimate_fleet_select_durability_ratio_on_live_fixture_and_synthetic() -> None:
    """实机标定回归：选队弹窗每行船下耐久血条比例解析精准，纯黑合成帧保守返回 None 绝不假阳性。"""
    import cv2
    from backend.engine.shared.world_fleet.fleet_service import (
        estimate_fleet_select_durability_ratio,
    )
    from tests.helpers.world_radar_fixtures import resolve_world_radar_fixture_root

    # 纯黑合成帧必须返回 None
    black = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert estimate_fleet_select_durability_ratio(black, 0) is None

    root = resolve_world_radar_fixture_root()
    if root is not None:
        fixture = root / "world_radar_probe_85/frames/11_fleet_select_single_default.png"
        if fixture.exists():
            img = cv2.imread(str(fixture))
            assert img is not None
            r0 = estimate_fleet_select_durability_ratio(img, 0)
            r1 = estimate_fleet_select_durability_ratio(img, 1)
            assert r0 is not None and 0.62 <= r0 <= 0.76
            assert r1 is not None and 0.52 <= r1 <= 0.66


def test_treasure_loot_midrun_threshold_splits_healthy_dispatch_and_damaged_repair() -> None:
    """实机需求：按 world.fleet.repairThresholds=[2100,2100,2100]（84%）过滤残血舰队；健康队照常出征，残血队经位掩码精准中途修船、持久化满耐久且不误修健康空闲队、不写 done_hour。"""
    from backend.engine.shared.world_fleet.fleet_repair import (
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_SAFE_DISMISS_PT,
    )
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
        WorldTreasureLootRepairTask,
        resolve_fleet_max_durabilities,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_FLEET_MAX_DUR_KEY_PREFIX,
        LOOT_REPAIR_DONE_HOUR_KEY,
        LOOT_REPAIR_DUE_AT_KEY,
        LOOT_REPAIR_MID_RUN_MASK_KEY,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["fleet"] = {
        "repair": True,
        "repairThresholds": [2100, 2100, 2100],
    }
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    for idx in (1, 2):
        h.ctx.desired_config["world"]["treasureLoot"]["fleets"][idx] = {
            "enabled": True,
            "levels": 3,
            "hours": [],
            "participationMode": "always",
            "departureProgressMax": 99,
            "maxPersonalProgress": 100,
            "repeatAttack": True,
        }
    # 舰队 0 满血 96% (>= 84%)、舰队 1 残血 60% (< 84%)、舰队 2 健康 90%（且随后回港空闲用于验证不误修）
    state["fleet0_checked"] = True
    state["fleet1_checked"] = False
    state["fleet2_checked"] = False

    def _three_fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None
            )
        return FleetSelectSnapshot(
            frame_id="fs_mid",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.IDLE,
                    power=8_200_000,
                    checkbox=CheckboxState.CHECKED
                    if state["fleet0_checked"]
                    else CheckboxState.UNCHECKED,
                    durability_ratio=0.96,
                ),
                FleetSelectRow(
                    index=1,
                    name="舰队二",
                    state=FleetState.IDLE,
                    power=2_600_000,
                    checkbox=CheckboxState.CHECKED
                    if state["fleet1_checked"]
                    else CheckboxState.UNCHECKED,
                    durability_ratio=0.60,
                ),
                FleetSelectRow(
                    index=2,
                    name="舰队三",
                    state=FleetState.MARCHING,
                    power=2_100_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=15,
                    durability_ratio=0.90,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    unit._fleet_service.read_fleet_select = _three_fleet_select  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    # 健康舰队 0 出征，同时通过 peer_outcomes + mid_run_mask=2（仅 1<<1）立刻唤醒同模块 repair 给残血舰队 1 点修
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID in outcome.peer_outcomes
    cds = h.ctx.runtime_state.get("cooldowns", {})
    assert int(cds[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_MID_RUN_MASK_KEY}"]) == (
        1 << 1
    )

    # 紧接着运行中途修船：舰队 0 行军中、舰队 1 残血空闲、舰队 2 健康已回港空闲（但不在残血掩码内）
    fleet_svc = WorldFleetService()
    repair_task = WorldTreasureLootRepairTask(fleet_service=fleet_svc)
    repair_state: dict[str, Any] = {
        "detail_open": False,
        "repaired": set(),
        "selected": set(),
        "selected_idx": 0,
    }
    fleet_svc.read_world_status = lambda _ctx, _f=None: WorldFleetStatus(  # type: ignore[method-assign]
        frame_id="bar",
        slots=(
            FleetSlot(index=0, state=FleetState.MARCHING, march_remaining_s=45),
            FleetSlot(index=1, state=FleetState.IDLE, march_remaining_s=None),
            FleetSlot(index=2, state=FleetState.IDLE, march_remaining_s=None),
        ),
        coarse_gasoline=50_000,
    )
    h.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda _img, _roi, **_kw: (
            [
                OcrLine("耐久度:1500/2500", 1.0, (50, 50, 200, 30)),
                OcrLine("正在维修中", 1.0, (50, 200, 150, 30)),
            ]
            if repair_state["selected_idx"] in repair_state["repaired"]
            else [
                OcrLine("耐久度:1500/2500", 1.0, (50, 50, 200, 30)),
                OcrLine("维修", 1.0, (120, 800, 80, 40)),
            ]
        )
        if repair_state["detail_open"]
        else []
    )

    def _repair_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        if "select_fleet_" in label:
            idx = int(label.rsplit("_", 1)[-1]) - 1
            repair_state["selected_idx"] = idx
            repair_state["selected"].add(idx)
        elif "view_fleet_" in label:
            repair_state["detail_open"] = True
        elif abs(x - FLEET_DETAIL_REPAIR_SAFE_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_REPAIR_SAFE_PT[1]
        ) < 5:
            repair_state["repaired"].add(repair_state["selected_idx"])
        elif abs(x - FLEET_DETAIL_SAFE_DISMISS_PT[0]) < 5:
            repair_state["detail_open"] = False

    h.bundle.ports.input_driver.click = _repair_click  # type: ignore[method-assign]
    draft = asyncio.run(repair_task.execute(h.ctx))
    assert draft.status is TaskOutcomeStatus.COMPLETED
    # 严格只修掩码指定的残血舰队 1，绝不点选/误修健康的空闲舰队 2
    assert repair_state["selected"] == {1}
    assert repair_state["repaired"] == {1}
    cds_after = h.ctx.runtime_state.get("cooldowns", {})
    assert int(cds_after[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}"]) == 0
    assert (
        int(cds_after[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_MID_RUN_MASK_KEY}"])
        == 0
    )
    # 中途修船绝不写入 done_hour，保留万吨清空后的全员修满机会
    assert (
        int(cds_after.get(f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DONE_HOUR_KEY}", 0))
        == 0
    )
    # 详情页观测到的实测满耐久持久化落入 cooldowns，跨波次/重启不丢失
    assert (
        int(cds_after[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_FLEET_MAX_DUR_KEY_PREFIX}1"])
        == 2500
    )
    assert resolve_fleet_max_durabilities(h.ctx.runtime_state) == {1: 2500}


def test_treasure_loot_repair_never_wakes_on_loot_next_and_waits_for_garrisoned_fleet() -> (
    None
):
    """实机回归（14:01/14:14 现场）：未武装时 repair 绝不借用 loot_next 误醒；清空后遇交战舰队或详情未验真须等待补修不误写 done_hour。"""
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus
    from backend.engine.modules.world.treasure_loot.repair import (
        WorldTreasureLootRepairTask,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_DONE_HOUR_KEY,
        LOOT_REPAIR_DUE_AT_KEY,
    )

    repair_task = WorldTreasureLootRepairTask()
    now_ms = 1_798_351_260_000
    cfg = _sample_loot_cfg()
    cfg["world"]["fleet"] = {"repair": True}
    # 即使 loot_next 在 60 秒后，未武装时 repair 必须休眠至次日零点，绝不跟着 60 秒后误醒
    elig = repair_task.evaluate_eligibility(
        EligibilityView(
            account_id=2,
            day_key="2026-12-27",
            now_ms=now_ms,
            desired_config=cfg,
            runtime_state={
                "cooldowns": {
                    f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": now_ms + 60_000
                }
            },
        )
    )
    assert elig.status.value == "waiting_schedule"
    assert elig.wake_at_ms is not None and elig.wake_at_ms > now_ms + 3_600_000

    # 清空后维修遇 GARRISONED（占领/交战中）舰队：不得误判已满血，须排程等待回港
    fleet_svc = WorldFleetService()
    repair_task2 = WorldTreasureLootRepairTask(fleet_service=fleet_svc)
    mod = WorldTreasureLootModule()
    mod.units = (repair_task2,)
    reg = ModuleRegistry([mod])
    h = build_contract_offline_context(
        frames=[synthesize_non_hud_frame(with_red_back=False)],
        registry=reg,
        desired_config=cfg,
        runtime_state={
            "cooldowns": {
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}": now_ms
            }
        },
        start_wall_ms=now_ms,
        account_id=2,
    )
    fleet_svc.read_world_status = lambda _ctx, _f=None: WorldFleetStatus(  # type: ignore[method-assign]
        frame_id="bar_garrison",
        slots=(FleetSlot(index=0, state=FleetState.GARRISONED, march_remaining_s=None),),
        coarse_gasoline=50_000,
    )
    draft = asyncio.run(repair_task2.execute(h.ctx))
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.wake_at_ms is not None and draft.wake_at_ms >= now_ms + 55_000

    # 清空后维修底栏瞬态漏识且未能打开详情验真（OCR 返回空）：不得误判全员满血并落盘 done_hour
    fleet_svc.read_world_status = lambda _ctx, _f=None: WorldFleetStatus(  # type: ignore[method-assign]
        frame_id="bar_empty",
        slots=(),
        coarse_gasoline=50_000,
    )
    h.bundle.ports.vision.ocr_roi = lambda _img, _roi, **_kw: []  # type: ignore[method-assign]
    draft_unverified = asyncio.run(repair_task2.execute(h.ctx))
    assert draft_unverified.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert (
        draft_unverified.wake_at_ms is not None
        and draft_unverified.wake_at_ms >= now_ms + 55_000
    )
    cds_unverified = h.ctx.runtime_state.get("cooldowns", {})
    assert (
        int(
            cds_unverified.get(
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DONE_HOUR_KEY}", 0
            )
        )
        == 0
    )


def test_fleet_repair_safe_pt_never_hits_forbidden_zone_under_jitter() -> None:
    """实机回归（15:08 现场）：大世界修船蓝钮安全点收紧 safe_radius_px=2.0 后，在完整拟人抖动下 100% 落入蓝钮且 0 命中禁区。"""
    import random
    from backend.engine.shared.world_fleet.fleet_repair import (
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX,
        repair_world_fleets_on_map,
    )
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
    from backend.vision.testing import RecordingInputDriver, VirtualClock

    inner = RecordingInputDriver()
    clock = VirtualClock()
    driver = HumanizedInputDriver(
        inner=inner,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=1.0, default_safe_radius_px=8.0),
        rng=random.Random(20261227),
    )
    for idx in range(500):
        driver.click(
            FLEET_DETAIL_REPAIR_SAFE_PT[0],
            FLEET_DETAIL_REPAIR_SAFE_PT[1],
            safe_radius_px=FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX,
            label=f"repair_jitter_trial_{idx}",
        )
    assert len(driver.interceptions) == 0
    assert len(inner.clicks) == 500
    for click in inner.clicks:
        # 实测蓝钮实心区 y=[1207..1297]，shortage_modal_buy_diamond y1=1215
        assert 1207.0 <= click.y < 1215.0

    # 验证 repair_world_fleets_on_map 调用点击「维修」时显式传入收紧后的 safe_radius_px
    _unit, _reg, h = _build_treasure_loot_repair_contract_harness(damaged=True)
    orig_click = h.bundle.ports.input_driver.click
    recorded_repair_radii: list[float | None] = []

    def _capture_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if "repair_fleet_" in label:
            recorded_repair_radii.append(kwargs.get("safe_radius_px"))
        return orig_click(x, y, **kwargs)

    h.bundle.ports.input_driver.click = _capture_click  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click(447.0, 1640.0, label="enter_world")
    res = repair_world_fleets_on_map(
        h.ctx,
        (0,),
        label_prefix="treasure_loot_repair",
        evidence_kind="test_repair",
        evidence_summary_prefix="测试",
    )
    assert res.repaired_fleets == (1,)
    assert recorded_repair_radii == [FLEET_DETAIL_REPAIR_SAFE_RADIUS_PX]


def test_treasure_loot_battle_polls_every_5s_on_world_map_until_return_countdown() -> None:
    """实机优化：多舰队混合态（一队打仗、一队行军）须进入大地图原位 5s 快查，且部分槽位漏识时不提前退出，全员进返航后精准卡点。"""
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_BATTLE_POLL_INTERVAL_S,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][1] = {
        "enabled": True,
        "levels": 3,
        "hours": [],
        "participationMode": "always",
        "departureProgressMax": 99,
        "maxPersonalProgress": 100,
        "repeatAttack": True,
    }
    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 40
    )  # type: ignore[method-assign]

    def _mixed_battling_fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None
            )
        # 舰队 0 正在打仗无倒计时，舰队 1 已开始返航 50s -> 仍须进入 5s 原位快查
        return FleetSelectSnapshot(
            frame_id="fs_battle",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.GARRISONED,
                    power=8_248_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=None,
                ),
                FleetSelectRow(
                    index=1,
                    name="舰队二",
                    state=FleetState.MARCHING,
                    power=2_600_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=50,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    poll_calls = {"n": 0}
    poll_times: list[int] = []

    def _poll_world_status(ctx: Any, frame: Any = None) -> WorldFleetStatus:
        _ = (ctx, frame)
        poll_calls["n"] += 1
        poll_times.append(h.bundle.ports.clock.now_ms())
        if poll_calls["n"] == 1:
            # 仅识出 1 队返航（漏识舰队 0）-> 不得误判全员返航而提前退出
            return WorldFleetStatus(
                frame_id="poll_1",
                slots=(FleetSlot(index=1, state=FleetState.MARCHING, march_remaining_s=48),),
                coarse_gasoline=50_000,
            )
        if poll_calls["n"] == 2:
            return WorldFleetStatus(
                frame_id="poll_2",
                slots=(
                    FleetSlot(index=0, state=FleetState.GARRISONED, march_remaining_s=None),
                    FleetSlot(index=1, state=FleetState.MARCHING, march_remaining_s=43),
                ),
                coarse_gasoline=50_000,
            )
        # 第 3 次：两队全部进入返航 -> 立即按最早剩余 38s 精准卡点
        return WorldFleetStatus(
            frame_id="poll_3",
            slots=(
                FleetSlot(index=0, state=FleetState.MARCHING, march_remaining_s=62),
                FleetSlot(index=1, state=FleetState.MARCHING, march_remaining_s=38),
            ),
            coarse_gasoline=50_000,
        )

    orig_click = h.bundle.ports.input_driver.click

    def _close_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label == "treasure_loot:close_fleet_select_no_idle":
            state["screen"] = "target"
        elif label == "treasure_loot:dismiss_target_for_battle_poll":
            state["screen"] = "world_map"
        return orig_click(x, y, **kwargs)

    unit._fleet_service.read_fleet_select = _mixed_battling_fleet_select  # type: ignore[method-assign]
    unit._fleet_service.read_world_status = _poll_world_status  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _close_click  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    finish_ms = h.bundle.ports.clock.now_ms()
    assert poll_calls["n"] == 3
    step_ms = LOOT_BATTLE_POLL_INTERVAL_S * 1000
    assert poll_times[1] - poll_times[0] == step_ms
    assert poll_times[2] - poll_times[1] == step_ms
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.wake_at_ms is not None
    assert finish_ms + 36_000 <= outcome.wake_at_ms <= finish_ms + 40_000


def test_treasure_loot_battle_poll_wakes_promptly_on_idle_and_propagates_hard_interrupt() -> None:
    """原位 5s 快查期间舰队归港转 IDLE 时按防活锁最小退避（2s）唤醒，且硬中断在底栏读数期间原样穿透绝不被吞。"""
    from backend.engine.shared.world_fleet.fleet_state import FleetSlot, WorldFleetStatus
    from backend.engine.modules.world.treasure_loot.vision import LOOT_IDLE_RECHECK_MIN_S
    from backend.vision.ports import OperationInterruptedError

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    h.bundle.ports.vision.ocr_roi = _wrap_long_refresh_ocr(
        h.bundle.ports.vision.ocr_roi, 40
    )  # type: ignore[method-assign]
    poll_n = {"n": 0}
    unit._fleet_service.read_fleet_select = lambda _c, _f: (  # type: ignore[method-assign]
        FleetSelectSnapshot(
            frame_id="fs_b2",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.GARRISONED,
                    power=8_248_000,
                    checkbox=CheckboxState.UNCHECKED,
                    march_remaining_s=None,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )
        if state["screen"] == "fleet_select"
        else FleetSelectSnapshot(frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None)
    )

    def _poll_to_idle(ctx: Any, frame: Any = None) -> WorldFleetStatus:
        _ = (ctx, frame)
        poll_n["n"] += 1
        st = FleetState.IDLE if poll_n["n"] >= 2 else FleetState.GARRISONED
        return WorldFleetStatus(
            frame_id=f"poll2_{poll_n['n']}",
            slots=(FleetSlot(index=0, state=st, march_remaining_s=None),),
            coarse_gasoline=50_000,
        )

    orig_click = h.bundle.ports.input_driver.click

    def _close_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label == "treasure_loot:close_fleet_select_no_idle":
            state["screen"] = "world_map"
        return orig_click(x, y, **kwargs)

    unit._fleet_service.read_world_status = _poll_to_idle  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _close_click  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    finish_ms = h.bundle.ports.clock.now_ms()
    assert poll_n["n"] == 2
    assert rep.pipeline_report is not None
    wake_at = rep.pipeline_report.outcome.wake_at_ms
    assert wake_at is not None
    assert finish_ms + (LOOT_IDLE_RECHECK_MIN_S - 1) * 1000 <= wake_at <= finish_ms + (LOOT_IDLE_RECHECK_MIN_S + 2) * 1000

    # 硬中断穿透校验：_read_world_status_safe 绝不得吞掉 OperationInterruptedError
    def _raise_interrupt(_c: Any, _f: Any = None) -> Any:
        raise OperationInterruptedError("human_activity", signal_kind="human_activity")

    unit._fleet_service.read_world_status = _raise_interrupt  # type: ignore[method-assign]
    with pytest.raises(OperationInterruptedError):
        unit._read_world_status_safe(h.ctx)


def test_treasure_loot_dispatch_event_includes_observed_durability_pcts() -> None:
    """出征事件附带实测血条百分比，便于实机巡检复盘。"""
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    unit._fleet_service.read_fleet_select = lambda _c, _f: (  # type: ignore[method-assign]
        FleetSelectSnapshot(
            frame_id="fs_dur",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.IDLE,
                    power=8_248_000,
                    checkbox=CheckboxState.CHECKED,
                    durability_ratio=0.92,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )
        if state["screen"] == "fleet_select"
        else FleetSelectSnapshot(frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None)
    )
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert rep.pipeline_report is not None
    ev = rep.pipeline_report.outcome.event
    assert ev is not None
    assert "舰队1(92%)" in str(ev.desc)


def test_fleet_repair_uses_left_arrow_to_switch_fleets_without_reopening_detail() -> None:
    """实机提速：多队维修从最大编号舰队点开一次详情后，复用零黑名单左侧 `<` 箭头倒序连切 3->2->1（含跳过中间非目标队与异常回退兜底）。"""
    import random
    from backend.engine.shared.world_fleet.fleet_repair import (
        FLEET_DETAIL_PREV_FLEET_PT,
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_SAFE_DISMISS_PT,
        repair_world_fleets_on_map,
    )
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
    from backend.vision.testing import RecordingInputDriver, VirtualClock

    # 1. 左侧 `<` 箭头 (24, 296) 在完整拟人抖动下 0 命中任何黑名单
    inner = RecordingInputDriver()
    driver = HumanizedInputDriver(
        inner=inner,
        clock=VirtualClock(),
        config=HumanizedInputConfig(jitter_scale=1.0, default_safe_radius_px=8.0),
        rng=random.Random(20261227),
    )
    for idx in range(200):
        driver.click(
            FLEET_DETAIL_PREV_FLEET_PT[0],
            FLEET_DETAIL_PREV_FLEET_PT[1],
            label=f"prev_arrow_{idx}",
        )
    assert len(driver.interceptions) == 0

    # 2. 全员 3 队维修：仅点开舰队 3 一次，随后点 2 次 `<` 箭头切至舰队 2、舰队 1，全程仅关闭 1 次
    _unit, _reg, h = _build_treasure_loot_repair_contract_harness(damaged=True)
    titles = {0: "远征舰队一", 1: "远征舰队二", 2: "远征舰队三"}
    sim: dict[str, Any] = {
        "detail_open": False,
        "cur_idx": 0,
        "repaired": set(),
        "full": {2},  # 舰队 3 已满血，舰队 2/1 残血
        "labels": [],
    }

    def _sim_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        sim["labels"].append(label)
        if "select_fleet_" in label:
            sim["cur_idx"] = int(label.rsplit("_", 1)[-1]) - 1
        elif "view_fleet_" in label:
            sim["detail_open"] = True
        elif abs(x - FLEET_DETAIL_PREV_FLEET_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_PREV_FLEET_PT[1]
        ) < 5:
            sim["cur_idx"] = max(0, sim["cur_idx"] - 1)
        elif abs(x - FLEET_DETAIL_REPAIR_SAFE_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_REPAIR_SAFE_PT[1]
        ) < 5:
            sim["repaired"].add(sim["cur_idx"])
        elif abs(x - FLEET_DETAIL_SAFE_DISMISS_PT[0]) < 5:
            sim["detail_open"] = False

    def _sim_ocr(
        _img: np.ndarray,
        _roi: tuple[int, int, int, int],
        **_kw: Any,
    ) -> list[OcrLine]:
        if not sim["detail_open"]:
            return []
        idx = sim["cur_idx"]
        if idx in sim["full"]:
            return [
                OcrLine(titles[idx], 1.0, (300, 15, 200, 35)),
                OcrLine("耐久度:2500/2500", 1.0, (50, 50, 200, 30)),
            ]
        if idx in sim["repaired"]:
            return [
                OcrLine(titles[idx], 1.0, (300, 15, 200, 35)),
                OcrLine("耐久度:1700/2500", 1.0, (50, 50, 200, 30)),
                OcrLine("正在维修中", 1.0, (50, 200, 150, 30)),
            ]
        return [
            OcrLine(titles[idx], 1.0, (300, 15, 200, 35)),
            OcrLine("耐久度:1700/2500", 1.0, (50, 50, 200, 30)),
            OcrLine("维修", 1.0, (120, 800, 80, 40)),
        ]

    h.bundle.ports.input_driver.click = _sim_click  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _sim_ocr  # type: ignore[method-assign]

    res = repair_world_fleets_on_map(
        h.ctx,
        (0, 1, 2),
        label_prefix="treasure_loot_repair",
        evidence_kind="test_arrow",
        evidence_summary_prefix="测试",
    )
    assert res.repaired_fleets == (1, 2)
    assert res.full_fleets == (3,)
    assert res.observed_max_durabilities == {0: 2500, 1: 2500, 2: 2500}
    assert sim["detail_open"] is False
    # 仅打开过 1 次肖像/查看（舰队 3），关闭 1 次，中间全靠 `<` 箭头切换
    assert [lb for lb in sim["labels"] if "view_fleet_" in lb] == [
        "treasure_loot_repair:view_fleet_3"
    ]
    assert len([lb for lb in sim["labels"] if "prev_fleet_" in lb]) == 2
    assert len([lb for lb in sim["labels"] if "close_fleet" in lb]) == 1

    # 3. 跨队子集 (0, 2) 跳过忙碌舰队 2：从舰队 3 连续左切 2 次跳过舰队 2 直达舰队 1，绝不误修舰队 2
    sim["detail_open"] = False
    sim["repaired"] = set()
    sim["full"] = set()
    sim["labels"] = []
    res_sparse = repair_world_fleets_on_map(
        h.ctx,
        (0, 2),
        label_prefix="treasure_loot_repair",
        evidence_kind="test_arrow_sparse",
        evidence_summary_prefix="测试",
    )
    assert res_sparse.repaired_fleets == (1, 3)
    assert sim["repaired"] == {0, 2}
    assert [lb for lb in sim["labels"] if "view_fleet_" in lb] == [
        "treasure_loot_repair:view_fleet_3"
    ]
    assert len([lb for lb in sim["labels"] if "prev_fleet_" in lb]) == 2

    # 4. 异常回退兜底：若 `<` 箭头未切动标题（如模拟失灵），自动关窗并回退至目标舰队肖像+查看
    sim["detail_open"] = False
    sim["repaired"] = set()
    sim["full"] = set()
    sim["labels"] = []
    sim["arrow_broken"] = True

    def _broken_arrow_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        sim["labels"].append(label)
        if "select_fleet_" in label:
            sim["cur_idx"] = int(label.rsplit("_", 1)[-1]) - 1
        elif "view_fleet_" in label:
            sim["detail_open"] = True
        elif abs(x - FLEET_DETAIL_PREV_FLEET_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_PREV_FLEET_PT[1]
        ) < 5:
            # 模拟 `<` 点击被吞、cur_idx 不变
            return
        elif abs(x - FLEET_DETAIL_REPAIR_SAFE_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_REPAIR_SAFE_PT[1]
        ) < 5:
            sim["repaired"].add(sim["cur_idx"])
        elif abs(x - FLEET_DETAIL_SAFE_DISMISS_PT[0]) < 5:
            sim["detail_open"] = False

    h.bundle.ports.input_driver.click = _broken_arrow_click  # type: ignore[method-assign]
    res_fallback = repair_world_fleets_on_map(
        h.ctx,
        (0, 1),
        label_prefix="treasure_loot_repair",
        evidence_kind="test_arrow_fallback",
        evidence_summary_prefix="测试",
    )
    assert res_fallback.repaired_fleets == (1, 2)
    assert [lb for lb in sim["labels"] if "view_fleet_" in lb] == [
        "treasure_loot_repair:view_fleet_2",
        "treasure_loot_repair:view_fleet_1",
    ]

    # 5. 实机回归（17:17 现场）：首次点选舰队肖像镜头平移较慢时，须等待 >=0.65s 并在首击未开窗时自动补点一次「查看」
    sim["detail_open"] = False
    sim["repaired"] = set()
    sim["full"] = set()
    sim["labels"] = []
    view_attempts = {"n": 0}
    h.ctx.tuning = type(h.ctx.tuning)(post_click_settle_s=0.2)

    def _slow_pan_click(x: float, y: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        sim["labels"].append(label)
        if "select_fleet_" in label:
            sim["cur_idx"] = int(label.rsplit("_", 1)[-1]) - 1
        elif "view_fleet_" in label:
            view_attempts["n"] += 1
            if view_attempts["n"] >= 2:
                sim["detail_open"] = True
        elif abs(x - FLEET_DETAIL_REPAIR_SAFE_PT[0]) < 5 and abs(
            y - FLEET_DETAIL_REPAIR_SAFE_PT[1]
        ) < 5:
            sim["repaired"].add(sim["cur_idx"])
        elif abs(x - FLEET_DETAIL_SAFE_DISMISS_PT[0]) < 5:
            sim["detail_open"] = False

    h.bundle.ports.input_driver.click = _slow_pan_click  # type: ignore[method-assign]
    t0 = h.bundle.ports.clock.now_ms()
    res_pan = repair_world_fleets_on_map(
        h.ctx,
        (2,),
        label_prefix="treasure_loot_repair",
        evidence_kind="test_pan_retry",
        evidence_summary_prefix="测试",
    )
    t1 = h.bundle.ports.clock.now_ms()
    assert res_pan.repaired_fleets == (3,)
    assert "treasure_loot_repair:view_fleet_3_retry" in sim["labels"]
    assert t1 - t0 >= 1_000


def test_enter_right_col_scroll_uses_narrow_bend_retries_stuck_drag_and_skips_scrollback_from_top(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """实机回归（09:16/09:29/10:00 现场）：
    1. 右侧活动栏上滑必须传入窄列 max_bend_px 限制弯曲；
    2. 首次上滑未产生右栏位移（MAD<3）时自动换起止点与慢速重试并可成功进场；
    3. 初始帧右栏 OCR 已见「周活动/首充」（确知在顶）且上滑耗尽仍未命中时，禁止执行把列表滑回顶部的反向拖拽，并输出结构化 WARNING 诊断日志；
    4. 初始帧不在顶部（未见「周活动/首充」）时保留向下兜底拖拽并可成功进场。
    """
    import logging

    from backend.vision.calibration import _issue_strong_context_proof

    # --- 子场景 A：首次上滑无位移 -> 自动换起止点 (920->480) 产生位移后成功进场 ---
    unit_a, _reg_a, h_a, _state_a = _build_loot_contract_harness(mode="noop_empty")
    scroll_calls_a: list[dict[str, Any]] = []
    frame_idx_a = {"n": 0, "scrolled": False, "overview": False}

    def _capture_a() -> CapturedFrame:
        frame_idx_a["n"] += 1
        bgr = synthesize_clean_hud_frame()
        if frame_idx_a["scrolled"]:
            # 模拟右栏发生真实滚动位移（MAD >> 3.0）
            bgr[400:1020, 780:880] = 210
        return CapturedFrame(
            frame_bgr=bgr,
            timestamp_s=float(frame_idx_a["n"]),
            frame_id=f"sc_a_{frame_idx_a['n']}",
        )

    def _ocr_a(frame_bgr: Any, roi: tuple[int, int, int, int], **kwargs: Any) -> list[OcrLine]:
        if frame_idx_a["overview"] and roi[1] < 300:
            return [OcrLine(text="搁浅的货轮", confidence=0.98, bbox=(360, 200, 530, 240))]
        return []

    def _verify_entry_a(frame_bgr: Any, *, frame_id: str | None = None) -> Any:
        if not frame_idx_a["scrolled"]:
            return None
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=str(frame_id or "a_ok"),
            x=832.0,
            y=782.0,
            anchor_scores={"main_bottom_nav": 1.0, "treasure_loot_ship_masked": 0.92},
            exempted_zones=frozenset({"right_shop_and_packs_col"}),
            action_word="搁浅的货轮",
        )

    def _verify_scroll_a(
        frame_bgr: Any,
        *,
        start_y: float = 960.0,
        end_y: float = 560.0,
        frame_id: str | None = None,
    ) -> Any:
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=str(frame_id or "a_sc"),
            x=838.0,
            y=float(start_y),
            end_x=838.0,
            end_y=float(end_y),
            anchor_scores={"main_bottom_nav": 1.0},
            exempted_zones=frozenset({"right_shop_and_packs_col"}),
            action_word="滚动活动栏",
        )

    def _drag_a(proof: Any, **kwargs: Any) -> None:
        scroll_calls_a.append(
            {
                "start_y": proof.y,
                "end_y": proof.end_y,
                "duration_s": kwargs.get("duration_s"),
                "max_bend_px": kwargs.get("max_bend_px"),
                "label": kwargs.get("label"),
            }
        )
        # 第 1 次拖拽模拟未滑动画（无位移），第 2 次换起止点后成功滑动
        if len(scroll_calls_a) >= 2:
            frame_idx_a["scrolled"] = True

    def _click_a(proof: Any, **kwargs: Any) -> None:
        frame_idx_a["overview"] = True

    h_a.bundle.ports.window.capture_frame = _capture_a  # type: ignore[method-assign]
    h_a.bundle.ports.vision.ocr_roi = _ocr_a  # type: ignore[method-assign]
    h_a.bundle.ports.vision.right_col.verify_treasure_loot_entry = _verify_entry_a  # type: ignore[method-assign]
    h_a.bundle.ports.vision.right_col.verify_scroll = _verify_scroll_a  # type: ignore[method-assign]
    h_a.bundle.ports.vision.right_col.get_last_treasure_loot_diagnostics = lambda: {  # type: ignore[method-assign]
        "max_b": 0.27,
        "max_m": 0.26,
        "edge_at_m": 0.02,
        "max_e": 0.12,
        "right_col_ocr": ["周活动", "首充", "1天14小时"],
        "reason": "no_match",
    }
    h_a.bundle.ports.input_driver.drag_with_context_proof = _drag_a  # type: ignore[attr-defined]
    h_a.bundle.ports.input_driver.click_with_context_proof = _click_a  # type: ignore[method-assign]

    entry_a = asyncio.run(unit_a.enter(h_a.ctx))
    assert entry_a.verified is True
    assert len(scroll_calls_a) == 2
    assert scroll_calls_a[0]["max_bend_px"] is not None
    assert float(scroll_calls_a[0]["max_bend_px"]) <= 8.0
    # 首次无位移后，第 2 次自动换起止点（不再机械重复 960->560）且放慢时长
    assert scroll_calls_a[1]["start_y"] != scroll_calls_a[0]["start_y"]
    assert float(scroll_calls_a[1]["duration_s"] or 0.0) > float(scroll_calls_a[0]["duration_s"] or 0.0)

    # --- 子场景 B：初始在顶部（OCR 含「周活动」），全部上滑均未命中 -> 严禁末尾反向回滚且打印诊断 WARNING ---
    unit_b, _reg_b, h_b, _state_b = _build_loot_contract_harness(mode="noop_empty")
    scroll_calls_b: list[tuple[float, float]] = []

    h_b.bundle.ports.window.capture_frame = lambda: CapturedFrame(  # type: ignore[method-assign]
        frame_bgr=synthesize_clean_hud_frame(), timestamp_s=1.0, frame_id="sc_b"
    )
    h_b.bundle.ports.vision.ocr_roi = lambda frame_bgr, roi, **kw: []  # type: ignore[method-assign]
    h_b.bundle.ports.vision.right_col.verify_treasure_loot_entry = lambda frame_bgr, **kw: None  # type: ignore[method-assign]
    h_b.bundle.ports.vision.right_col.verify_scroll = _verify_scroll_a  # type: ignore[method-assign]
    h_b.bundle.ports.vision.right_col.get_last_treasure_loot_diagnostics = lambda: {  # type: ignore[method-assign]
        "max_b": 0.25,
        "max_m": 0.26,
        "edge_at_m": 0.01,
        "max_e": 0.11,
        "right_col_ocr": ["周活动", "6天14小时", "首充"],
        "reason": "no_match",
    }
    h_b.bundle.ports.input_driver.drag_with_context_proof = (  # type: ignore[attr-defined]
        lambda proof, **kw: scroll_calls_b.append((proof.y, proof.end_y))
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        entry_b = asyncio.run(unit_b.enter(h_b.ctx))
    assert entry_b.verified is False
    assert entry_b.reason == "treasure_loot_entry_icon_not_found"
    # 全部为向上滚动（start_y > end_y），严禁出现反向回滚（start_y < end_y）破坏失败快照
    assert len(scroll_calls_b) == 3
    assert all(sy > ey for sy, ey in scroll_calls_b)
    assert any(
        "treasure_loot_entry_icon_not_found" in rec.message and "周活动" in rec.message
        for rec in caplog.records
    )

    # --- 子场景 C：初始已滚离顶部（右栏 OCR 不含「周活动/首充」）-> 允许第 4 次向下兜底滚动并成功命中 ---
    unit_c, _reg_c, h_c, _state_c = _build_loot_contract_harness(mode="noop_empty")
    scroll_calls_c: list[tuple[float, float]] = []
    state_c = {"found": False, "overview": False}

    h_c.bundle.ports.window.capture_frame = lambda: CapturedFrame(  # type: ignore[method-assign]
        frame_bgr=synthesize_clean_hud_frame(), timestamp_s=1.0, frame_id="sc_c"
    )
    h_c.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda frame_bgr, roi, **kw: (
            [OcrLine(text="搁浅的货轮", confidence=0.98, bbox=(360, 200, 530, 240))]
            if state_c["overview"] and roi[1] < 300
            else []
        )
    )
    h_c.bundle.ports.vision.right_col.verify_treasure_loot_entry = (  # type: ignore[method-assign]
        lambda frame_bgr, **kw: (
            _issue_strong_context_proof(
                context_kind="world_treasure_loot_entry",
                frame_id="c_ok",
                x=832.0,
                y=782.0,
                anchor_scores={"main_bottom_nav": 1.0, "treasure_loot_ship_masked": 0.91},
                exempted_zones=frozenset({"right_shop_and_packs_col"}),
                action_word="搁浅的货轮",
            )
            if state_c["found"]
            else None
        )
    )
    h_c.bundle.ports.vision.right_col.verify_scroll = _verify_scroll_a  # type: ignore[method-assign]
    h_c.bundle.ports.vision.right_col.get_last_treasure_loot_diagnostics = lambda: {  # type: ignore[method-assign]
        "max_b": 0.21,
        "max_m": 0.22,
        "edge_at_m": 0.01,
        "max_e": 0.10,
        "right_col_ocr": ["2天22小时"],
        "reason": "no_match",
    }

    def _drag_c(proof: Any, **kw: Any) -> None:
        scroll_calls_c.append((proof.y, proof.end_y))
        if proof.y < proof.end_y:
            state_c["found"] = True

    h_c.bundle.ports.input_driver.drag_with_context_proof = _drag_c  # type: ignore[attr-defined]
    h_c.bundle.ports.input_driver.click_with_context_proof = (  # type: ignore[method-assign]
        lambda proof, **kw: state_c.__setitem__("overview", True)
    )

    entry_c = asyncio.run(unit_c.enter(h_c.ctx))
    assert entry_c.verified is True
    assert len(scroll_calls_c) == 4
    assert scroll_calls_c[-1][0] < scroll_calls_c[-1][1]


def test_treasure_loot_outside_hours_never_misreports_daily_full_and_aligns_legacy_due() -> (
    None
):
    """实机回归：07:59:09 不在允许时段 [8..19, 21..23] 时，绝不可误报「今日货轮领奖次数已满（0/3）」并睡到次日 00:00。"""
    from datetime import datetime

    from backend.engine.core.contracts import WakeupQueryView
    from backend.engine.mock_engine import SHANGHAI_TZ

    hours_cfg = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23]
    ts_075346 = int(datetime(2026, 12, 29, 7, 53, 46, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_075909 = int(datetime(2026, 12, 29, 7, 59, 9, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_080005 = int(datetime(2026, 12, 29, 8, 0, 5, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_120500 = int(datetime(2026, 12, 29, 12, 5, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_140005 = int(datetime(2026, 12, 29, 14, 0, 5, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_next_day_080005 = int(
        datetime(2026, 12, 30, 8, 0, 5, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )

    cfg_always = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 5,
                        "hours": hours_cfg,
                        "participationMode": "always",
                        "departureProgressMax": 99,
                        "maxPersonalProgress": 100,
                        "repeatAttack": True,
                    },
                    {"enabled": False, "levels": [], "hours": []},
                    {"enabled": False, "levels": [], "hours": []},
                ],
            }
        }
    }

    # --- 1. evaluate_eligibility & resolve_next_wakeup 对齐旧库遗留的 07:59:09 ---
    legacy_runtime_state = {
        "cooldowns": {f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": ts_075909}
    }
    task = WorldTreasureLootTask()
    elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=2,
            day_key="2026-12-29",
            now_ms=ts_075346,
            desired_config=cfg_always,
            runtime_state=legacy_runtime_state,
        )
    )
    assert elig.status.value == "waiting_schedule"
    assert elig.wake_at_ms == ts_080005
    cand = WorldTreasureLootModule().resolve_next_wakeup(
        WakeupQueryView(
            now_ms=ts_075346,
            desired_config=cfg_always,
            runtime_state=legacy_runtime_state,
        )
    )
    assert cand is not None and cand.wake_at_ms == ts_080005

    # --- 2. 非手动触发在 07:59:09 进场+执行 -> 0 点击短路并排程至 08:00:05，绝不误报已满 ---
    unit_a, _reg_a, h_a, state_a = _build_loot_contract_harness(
        mode="noop_empty", now_ms=ts_075909
    )
    h_a.ctx.desired_config["world"]["treasureLoot"] = cfg_always["world"]["treasureLoot"]
    entry_clicks_a: list[str] = []
    orig_click_ctx_a = h_a.bundle.ports.input_driver.click_with_context_proof
    h_a.bundle.ports.input_driver.click_with_context_proof = (  # type: ignore[method-assign]
        lambda proof, **kw: (
            entry_clicks_a.append(str(kw.get("label") or "")),
            orig_click_ctx_a(proof, **kw),
        )[1]
    )
    entry_a = asyncio.run(unit_a.enter(h_a.ctx))
    assert entry_a.verified is True
    assert entry_clicks_a == []
    assert state_a["screen"] == "hud"

    draft_a = asyncio.run(unit_a.execute(h_a.ctx, entry=entry_a))
    assert draft_a.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_a.wake_at_ms == ts_080005
    assert "已满" not in (draft_a.wait_summary or "")
    assert "时段" in (draft_a.wait_summary or "")

    # --- 3. 手动直启在 07:59:09 打开总览弹窗（今日可领奖 3 次、余船 0）-> 绝不误报已满，排程至 08:00:05 ---
    from backend.engine.core.context import SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY

    unit_b, _reg_b, h_b, state_b = _build_loot_contract_harness(
        mode="noop_empty", now_ms=ts_075909
    )
    h_b.ctx.desired_config["world"]["treasureLoot"] = cfg_always["world"]["treasureLoot"]
    h_b.ctx.set_module_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, True)
    assert h_b.ctx.is_manual_trigger is True
    entry_b = asyncio.run(unit_b.enter(h_b.ctx))
    assert entry_b.verified is True
    assert state_b["screen"] == "overview"
    draft_b = asyncio.run(unit_b.execute(h_b.ctx, entry=entry_b))
    assert draft_b.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_b.wake_at_ms == ts_080005
    assert "已满" not in (draft_b.wait_summary or "")

    # --- 4. 允许时段 12:05 真正领奖次数=0 且 stop_when_full -> 报已满并排程至次日首个允许整点 08:00:05 ---
    cfg_stop_full = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 3,
                        "hours": hours_cfg,
                        "participationMode": "stop_when_full",
                        "maxPersonalProgress": 100,
                    },
                    {"enabled": False, "levels": [], "hours": []},
                    {"enabled": False, "levels": [], "hours": []},
                ],
            }
        }
    }
    unit_c, _reg_c, h_c, _state_c = _build_loot_contract_harness(
        mode="dispatch_normal", now_ms=ts_120500
    )
    h_c.ctx.desired_config["world"]["treasureLoot"] = cfg_stop_full["world"]["treasureLoot"]
    orig_ocr_c = h_c.bundle.ports.vision.ocr_roi
    h_c.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda frame_bgr, roi, **kw: [
            OcrLine(
                text=ln.text.replace("今日可领奖次数:3", "今日可领奖次数:0"),
                confidence=ln.confidence,
                bbox=ln.bbox,
            )
            for ln in orig_ocr_c(frame_bgr, roi, **kw)
        ]
    )
    entry_c = asyncio.run(unit_c.enter(h_c.ctx))
    assert entry_c.verified is True
    draft_c = asyncio.run(unit_c.execute(h_c.ctx, entry=entry_c))
    assert draft_c.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert "领奖次数已满" in (draft_c.wait_summary or "")
    assert draft_c.wake_at_ms == ts_next_day_080005

    # --- 5. 当前时段舰队 stop_when_full 已满，但另一支舰队在 14 点配置了 always -> 排程至当日 14:00:05 ---
    cfg_mixed = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 3,
                        "hours": [12],
                        "participationMode": "stop_when_full",
                        "maxPersonalProgress": 100,
                    },
                    {
                        "enabled": True,
                        "levels": 5,
                        "hours": [14],
                        "participationMode": "always",
                        "maxPersonalProgress": 100,
                    },
                    {"enabled": False, "levels": [], "hours": []},
                ],
            }
        }
    }
    unit_d, _reg_d, h_d, _state_d = _build_loot_contract_harness(
        mode="dispatch_normal", now_ms=ts_120500
    )
    h_d.ctx.desired_config["world"]["treasureLoot"] = cfg_mixed["world"]["treasureLoot"]
    orig_ocr_d = h_d.bundle.ports.vision.ocr_roi
    h_d.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda frame_bgr, roi, **kw: [
            OcrLine(
                text=ln.text.replace("今日可领奖次数:3", "今日可领奖次数:0"),
                confidence=ln.confidence,
                bbox=ln.bbox,
            )
            for ln in orig_ocr_d(frame_bgr, roi, **kw)
        ]
    )
    entry_d = asyncio.run(unit_d.enter(h_d.ctx))
    assert entry_d.verified is True
    draft_d = asyncio.run(unit_d.execute(h_d.ctx, entry=entry_d))
    assert draft_d.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_d.wake_at_ms == ts_140005


def test_treasure_loot_inline_repair_repairs_damaged_and_dispatches_healthy_in_same_modal() -> (
    None
):
    """混合场景：选队弹窗发现舰队 1 健康(96%)、舰队 2 残血(40%<44%)时，在弹窗内原地点右侧免费维修并直发健康队，绝不退回基地绕道大世界修船。"""
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_DUE_AT_KEY,
        LOOT_REPAIR_MID_RUN_MASK_KEY,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["fleet"] = {
        "repair": True,
        "repairThresholds": [1100, 1100, 1100],
    }
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][0]["repeatAttack"] = True
    h.ctx.desired_config["world"]["treasureLoot"]["fleets"][1] = {
        "enabled": True,
        "levels": 3,
        "hours": [],
        "participationMode": "always",
        "departureProgressMax": 99,
        "maxPersonalProgress": 100,
        "repeatAttack": True,
    }
    state["fleet0_checked"] = True
    state["fleet1_checked"] = True
    state["repaired_rows"] = set()
    state["proof_clicks"] = []
    state["hazard_refreshes"] = 0
    state["issuer_kwargs"] = []

    def _issue_proof(
        _frame_bgr: Any,
        *,
        frame_id: str,
        row_index: int,
        require_low_durability_text: bool = True,
    ) -> dict[str, Any] | None:
        state["issuer_kwargs"].append((row_index, require_low_durability_text))
        if row_index in state["repaired_rows"]:
            return None
        return {"kind": "world_fleet_free_repair", "row": row_index, "frame_id": frame_id}

    orig_click_proof = h.bundle.ports.input_driver.click_with_context_proof

    def _click_proof(proof: Any, *, label: str = "") -> None:
        if isinstance(proof, dict) and proof.get("kind") == "world_fleet_free_repair":
            state["proof_clicks"].append((label, proof["row"]))
            state["repaired_rows"].add(int(proof["row"]))
            if int(proof["row"]) == 1:
                state["fleet1_checked"] = False
            return
        orig_click_proof(proof, label=label)

    def _detect_hazards(_frame_bgr: Any, *, frame_id: str = "") -> tuple[Any, ...]:
        _ = frame_id
        state["hazard_refreshes"] += 1
        return ()

    h.bundle.ports.vision.world_safety.issue_fleet_free_repair_proof = _issue_proof  # type: ignore[method-assign]
    h.bundle.ports.vision.world_safety.detect_layer_a_hazards = _detect_hazards  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click_with_context_proof = _click_proof  # type: ignore[method-assign]

    def _fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None
            )
        f1_repairing = 1 in state["repaired_rows"]
        return FleetSelectSnapshot(
            frame_id="fs_inline_mix",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.IDLE,
                    power=8_200_000,
                    checkbox=CheckboxState.CHECKED
                    if state["fleet0_checked"]
                    else CheckboxState.UNCHECKED,
                    durability_ratio=0.96,
                ),
                FleetSelectRow(
                    index=1,
                    name="舰队二",
                    state=FleetState.MARCHING if f1_repairing else FleetState.IDLE,
                    power=2_600_000,
                    checkbox=CheckboxState.HIDDEN
                    if f1_repairing
                    else (
                        CheckboxState.CHECKED
                        if state["fleet1_checked"]
                        else CheckboxState.UNCHECKED
                    ),
                    march_remaining_s=88 if f1_repairing else None,
                    durability_ratio=0.40,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    unit._fleet_service.read_fleet_select = _fleet_select  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is True
    assert state["issuer_kwargs"] == [(1, False)]
    assert state["proof_clicks"] == [("treasure_loot:inline_repair_fleet_2", 1)]
    assert state["hazard_refreshes"] >= 1
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    # 弹窗内已修成功 -> 绝不武装或唤醒大世界修船任务
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID not in outcome.peer_outcomes
    cds = h.ctx.runtime_state.get("cooldowns", {})
    assert int(cds.get(f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_MID_RUN_MASK_KEY}", 0)) == 0
    assert int(cds.get(f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_DUE_AT_KEY}", 0)) == 0
    assert outcome.event is not None
    assert "选队直修舰队 2(40%)" in outcome.event.desc


def test_treasure_loot_inline_repair_all_idle_damaged_schedules_by_min_countdown() -> (
    None
):
    """全员残血场景：舰队 1 正在修剩 18s，舰队 2/3 均 44% 触发阈值 -> 弹窗原地直修 2/3（剩 90s），不触发大世界修船，并按 min(18s, 90s)=18s 精准复查（早于 30s 兜底）。"""
    from datetime import datetime

    from backend.engine.mock_engine import SHANGHAI_TZ
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    )

    now_ms = int(datetime(2026, 12, 30, 13, 16, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    unit, _reg, h, state = _build_loot_contract_harness(
        mode="dispatch_normal", now_ms=now_ms
    )
    h.ctx.desired_config["world"]["fleet"] = {
        "repair": True,
        "repairThresholds": [1100, 1100, 1100],
    }
    for idx in (0, 1, 2):
        h.ctx.desired_config["world"]["treasureLoot"]["fleets"][idx] = {
            "enabled": True,
            "levels": 3,
            "hours": [],
            "participationMode": "always",
            "departureProgressMax": 99,
            "maxPersonalProgress": 100,
            "repeatAttack": True,
        }
    state["repaired_rows"] = set()
    state["proof_clicks"] = []

    h.bundle.ports.vision.world_safety.issue_fleet_free_repair_proof = (  # type: ignore[method-assign]
        lambda _img, *, frame_id, row_index, require_low_durability_text=True: (
            {"kind": "world_fleet_free_repair", "row": row_index, "frame_id": frame_id}
            if row_index not in state["repaired_rows"]
            else None
        )
    )
    orig_click_proof = h.bundle.ports.input_driver.click_with_context_proof

    def _click_proof(proof: Any, *, label: str = "") -> None:
        if isinstance(proof, dict) and proof.get("kind") == "world_fleet_free_repair":
            state["proof_clicks"].append((label, proof["row"]))
            state["repaired_rows"].add(int(proof["row"]))
            return
        orig_click_proof(proof, label=label)

    h.bundle.ports.input_driver.click_with_context_proof = _click_proof  # type: ignore[method-assign]

    def _fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None
            )
        rows = [
            FleetSelectRow(
                index=0,
                name="舰队一",
                state=FleetState.MARCHING,
                power=8_200_000,
                checkbox=CheckboxState.HIDDEN,
                march_remaining_s=18,
                durability_ratio=0.80,
            )
        ]
        for idx, name in ((1, "舰队二"), (2, "舰队三")):
            repaired = idx in state["repaired_rows"]
            rows.append(
                FleetSelectRow(
                    index=idx,
                    name=name,
                    state=FleetState.MARCHING if repaired else FleetState.IDLE,
                    power=2_600_000,
                    checkbox=CheckboxState.HIDDEN if repaired else CheckboxState.UNCHECKED,
                    march_remaining_s=90 if repaired else None,
                    durability_ratio=0.44,
                )
            )
        return FleetSelectSnapshot(
            frame_id="fs_all_low",
            rows=tuple(rows),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    unit._fleet_service.read_fleet_select = _fleet_select  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["dispatched"] is False
    assert state["proof_clicks"] == [
        ("treasure_loot:inline_repair_fleet_2", 1),
        ("treasure_loot:inline_repair_fleet_3", 2),
    ]
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID not in outcome.peer_outcomes
    assert outcome.event is not None
    assert outcome.event.title == "货轮中途残血维修启动"
    assert "已在选队弹窗直接启动普通维修" in outcome.event.desc
    # 最早倒计时取 min(舰队1的18s, 舰队2/3的90s) = 18s（早于 30s 兜底且不含 90s 盲等）
    assert outcome.wake_at_ms is not None
    assert now_ms + 18 * 1000 <= outcome.wake_at_ms <= h.bundle.ports.clock.now_ms() + 18 * 1000
    assert outcome.wake_at_ms < now_ms + 30 * 1000


def test_treasure_loot_inline_repair_partial_failure_falls_back_only_unrepaired() -> None:
    """部分兜底场景：舰队 1 弹窗直修成功、舰队 2 弹窗证明拒签 -> 仅将未修上的舰队 2 写入 mid_run_mask=2 交由大世界维修兜底。"""
    from backend.engine.modules.world.treasure_loot.repair import (
        WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_REPAIR_MID_RUN_MASK_KEY,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    h.ctx.desired_config["world"]["fleet"] = {
        "repair": True,
        "repairThresholds": [1100, 1100, 1100],
    }
    for idx in (0, 1):
        h.ctx.desired_config["world"]["treasureLoot"]["fleets"][idx] = {
            "enabled": True,
            "levels": 3,
            "hours": [],
            "participationMode": "always",
            "departureProgressMax": 99,
            "maxPersonalProgress": 100,
            "repeatAttack": True,
        }
    state["repaired_rows"] = set()
    # 仅放行第 0 行，第 1 行返回 None 模拟弹窗直修失败
    h.bundle.ports.vision.world_safety.issue_fleet_free_repair_proof = (  # type: ignore[method-assign]
        lambda _img, *, frame_id, row_index, require_low_durability_text=True: (
            {"kind": "world_fleet_free_repair", "row": row_index, "frame_id": frame_id}
            if row_index == 0 and row_index not in state["repaired_rows"]
            else None
        )
    )
    orig_click_proof = h.bundle.ports.input_driver.click_with_context_proof

    def _click_proof(proof: Any, *, label: str = "") -> None:
        if isinstance(proof, dict) and proof.get("kind") == "world_fleet_free_repair":
            state["repaired_rows"].add(int(proof["row"]))
            return
        orig_click_proof(proof, label=label)

    h.bundle.ports.input_driver.click_with_context_proof = _click_proof  # type: ignore[method-assign]

    def _fleet_select(ctx: Any, frame: Any) -> FleetSelectSnapshot:
        _ = (ctx, frame)
        if state["screen"] != "fleet_select":
            return FleetSelectSnapshot(
                frame_id="none", rows=(), gasoline_balance=None, gasoline_cost=None
            )
        f0_rep = 0 in state["repaired_rows"]
        return FleetSelectSnapshot(
            frame_id="fs_partial",
            rows=(
                FleetSelectRow(
                    index=0,
                    name="舰队一",
                    state=FleetState.MARCHING if f0_rep else FleetState.IDLE,
                    power=8_200_000,
                    checkbox=CheckboxState.HIDDEN if f0_rep else CheckboxState.UNCHECKED,
                    march_remaining_s=80 if f0_rep else None,
                    durability_ratio=0.40,
                ),
                FleetSelectRow(
                    index=1,
                    name="舰队二",
                    state=FleetState.IDLE,
                    power=2_600_000,
                    checkbox=CheckboxState.UNCHECKED,
                    durability_ratio=0.42,
                ),
            ),
            gasoline_balance=50_000,
            gasoline_cost=500,
        )

    unit._fleet_service.read_fleet_select = _fleet_select  # type: ignore[method-assign]
    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert state["repaired_rows"] == {0}
    assert rep.pipeline_report is not None
    outcome = rep.pipeline_report.outcome
    assert WORLD_TREASURE_LOOT_REPAIR_TASK_ID in outcome.peer_outcomes
    cds = h.ctx.runtime_state.get("cooldowns", {})
    assert int(cds[f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_REPAIR_MID_RUN_MASK_KEY}"]) == (
        1 << 1
    )
    assert outcome.event is not None
    assert outcome.event.title == "货轮中途残血维修启动"
    assert "待转大世界补修" in outcome.event.desc or "转大世界补修" in outcome.event.desc


def test_treasure_loot_open_list_succeeds_under_marquee_banner_without_false_retry() -> (
    None
):
    """实机回归（09:05:43）：点击「货轮列表」后列表已弹出但全服横幅盖住标题时，须直接验真列表并出征，不误判失败也不重复补点。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_LIST_GO_COL_ROI,
        LOOT_LIST_TITLE_ROI,
        LOOT_OVERVIEW_TITLE_ROI,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    orig_ocr = h.bundle.ports.vision.ocr_roi
    orig_click = h.bundle.ports.input_driver.click
    open_clicks: list[tuple[float, float, str]] = []

    def _banner_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        if state["screen"] == "list":
            if roi == LOOT_LIST_TITLE_ROI:
                return [OcrLine(text="恭喜玩家占领万吨货轮", confidence=0.95)]
            if roi == LOOT_OVERVIEW_TITLE_ROI:
                # 列表背后上方总览标题仍露出
                return [OcrLine(text="搁浅的货轮", confidence=0.95)]
            if roi == LOOT_LIST_GO_COL_ROI:
                return [OcrLine(text="前往", confidence=0.99)]
        return orig_ocr(frame_bgr, roi, **kwargs)

    def _track_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_list"):
            open_clicks.append((x, y, label))
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _banner_ocr  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _track_click  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert len(open_clicks) == 1
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED


def test_treasure_loot_open_list_retry_uses_dynamic_ocr_btn_pt_and_logs_on_failure(
    caplog: Any,
) -> None:
    """实机回归（12:10:00 现场）：首击被吞仍停总览页时补点采用按钮动态 OCR 坐标；若最终仍未验真，须输出结构化诊断日志。"""
    import logging

    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_OPEN_LIST_BTN_ROI,
    )

    # 1. 首击被吞 -> 补点命中动态 OCR 偏移坐标 (rx1 + 190, ry1 + 85) = (450, 1485) 并成功出征
    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    orig_ocr = h.bundle.ports.vision.ocr_roi
    orig_click = h.bundle.ports.input_driver.click
    open_clicks: list[tuple[float, float, str]] = []
    rx1, ry1, _rx2, _ry2 = LOOT_OPEN_LIST_BTN_ROI

    def _shifted_btn_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        if state["screen"] == "overview" and roi == LOOT_OPEN_LIST_BTN_ROI:
            return [
                OcrLine(
                    text="货轮列表",
                    confidence=0.99,
                    bbox=(100, 65, 280, 105),
                )
            ]
        return orig_ocr(frame_bgr, roi, **kwargs)

    def _accept_retry_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_list"):
            open_clicks.append((x, y, label))
            if len(open_clicks) == 1:
                return None
            state["screen"] = "list"
            return None
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _shifted_btn_ocr  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _accept_retry_click  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert len(open_clicks) == 2
    assert open_clicks[1][2] == "treasure_loot:open_list_retry"
    assert open_clicks[1][0] == rx1 + 190.0
    assert open_clicks[1][1] == ry1 + 85.0
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED

    # 2. 两次均未打开列表时，输出结构化诊断 warning 日志
    unit2, _reg2, h2, state2 = _build_loot_contract_harness(mode="dispatch_normal")
    orig_click2 = h2.bundle.ports.input_driver.click

    def _never_open(x: float, y: float, **kwargs: Any) -> Any:
        if str(kwargs.get("label") or "").startswith("treasure_loot:open_list"):
            return None
        return orig_click2(x, y, **kwargs)

    h2.bundle.ports.input_driver.click = _never_open  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="backend.engine.modules.world.treasure_loot"):
        rep2 = asyncio.run(h2.runner.run_task_unit(unit2, h2.ctx))
    assert state2["dispatched"] is False
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert any(
        "点击「货轮列表」后未验真列表弹窗" in rec.message
        and "still_overview=True" in rec.message
        and "title_ocr=" in rec.message
        for rec in caplog.records
    )


def test_treasure_loot_enters_and_clicks_bottom_list_button_when_banners_occlude_overview() -> (
    None
):
    """横幅遮挡总览页顶部标题及余船计数时，须凭底部「货轮列表」验真进场、不误判无船跳过，并首击直接命中该按钮坐标进入列表出征。"""
    from backend.engine.core.contracts import WithdrawReason
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_MEGA_REMAIN_ROI,
        LOOT_MEDIUM_REMAIN_ROI,
        LOOT_OPEN_LIST_BTN_ROI,
        LOOT_OVERVIEW_CLOSE_PT,
        LOOT_OVERVIEW_TITLE_ROI,
        LOOT_REFRESH_TIMER_ROI,
        LOOT_SMALL_REMAIN_ROI,
    )

    unit, _reg, h, state = _build_loot_contract_harness(mode="dispatch_normal")
    orig_ocr = h.bundle.ports.vision.ocr_roi
    orig_click = h.bundle.ports.input_driver.click
    open_clicks: list[tuple[float, float, str]] = []
    rx1, ry1, _rx2, _ry2 = LOOT_OPEN_LIST_BTN_ROI

    occluded_rois = {
        LOOT_OVERVIEW_TITLE_ROI,
        LOOT_REFRESH_TIMER_ROI,
        LOOT_MEGA_REMAIN_ROI,
        LOOT_MEDIUM_REMAIN_ROI,
        LOOT_SMALL_REMAIN_ROI,
    }

    def _banner_occluded_overview_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **kwargs: Any,
    ) -> list[OcrLine]:
        if state["screen"] == "overview":
            if roi == LOOT_OPEN_LIST_BTN_ROI:
                return [
                    OcrLine(
                        text="货轮列表",
                        confidence=0.99,
                        bbox=(90, 58, 270, 98),
                    )
                ]
            if roi in occluded_rois:
                return [OcrLine(text="全服公告横幅遮挡", confidence=0.95)]
        return orig_ocr(frame_bgr, roi, **kwargs)

    def _track_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:open_list"):
            open_clicks.append((x, y, label))
        return orig_click(x, y, **kwargs)

    h.bundle.ports.vision.ocr_roi = _banner_occluded_overview_ocr  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _track_click  # type: ignore[method-assign]

    rep = asyncio.run(h.runner.run_task_unit(unit, h.ctx))
    assert len(open_clicks) == 1
    assert open_clicks[0] == (rx1 + 180.0, ry1 + 78.0, "treasure_loot:open_list")
    assert state["dispatched"] is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED

    # 撤退时若总览页标题同样被横幅遮挡，仍须凭底部「货轮列表」识别总览页并点击右上角红 X
    state["screen"] = "overview"
    close_clicks: list[tuple[float, float, str]] = []

    def _track_withdraw_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        if label.startswith("treasure_loot:withdraw_close_overview_"):
            close_clicks.append((x, y, label))
        return orig_click(x, y, **kwargs)

    h.bundle.ports.input_driver.click = _track_withdraw_click  # type: ignore[method-assign]
    asyncio.run(unit.withdraw(h.ctx, reason=WithdrawReason.COMPLETED))
    assert len(close_clicks) == 1
    assert close_clicks[0][:2] == LOOT_OVERVIEW_CLOSE_PT
    assert state["screen"] == "hud"



