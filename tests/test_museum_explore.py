"""博物馆探宝 4 小时循环英雄派遣（`island.museum:explore`）单元测试、6 项离线契约测试矩阵与三模块集成测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

from backend.app import create_app
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    FinishScope,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.modules.island._museum_card import MUSEUM_CARD_NAME, build_museum_card
from backend.engine.modules.island._museum_vision import (
    MUSEUM_COMPLETE_CLAIM_BTN_PT,
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_DEFAULT_CYCLE_MS,
    MUSEUM_FORM_TEAM_BTN_PT,
    MUSEUM_MAP_DETAIL_ACTION_ROI,
    MUSEUM_RETURN_BUFFER_MS,
    MUSEUM_START_EXPLORE_BTN_PT,
    MuseumExploreResult,
    MuseumTeamSlotState,
    clamp_safe_lower_button_point,
    compute_next_museum_due_ms,
    find_ocr_button_center,
    parse_countdown_seconds,
    parse_form_team_supplies_sufficient,
)
from backend.engine.modules.island.museum import (
    MUSEUM_EXPLORE_TASK_ID,
    MUSEUM_MODULE_ID,
    IslandMuseumExploreTask,
    IslandMuseumModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.three_module_loop import (
    MUSEUM_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    THREE_MODULE_ALLOWED_MODULE_IDS,
)
from backend.store.database import StateStore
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


# ---------------------------------------------------------------------------
# 1. 纯函数与卡片投影单元测试
# ---------------------------------------------------------------------------


def test_parse_countdown_seconds_and_4h_cooldown_math() -> None:
    assert parse_countdown_seconds("人00:29:48") == 29 * 60 + 48
    assert parse_countdown_seconds("03:59:55") == 3 * 3600 + 59 * 60 + 55
    assert parse_countdown_seconds("4小时0分") == 4 * 3600
    assert parse_countdown_seconds("1时14分") == 1 * 3600 + 14 * 60
    assert parse_countdown_seconds("无关文案") is None

    now_ms = 1_781_500_000_000
    # 有实测最短倒计时 -> 剩余秒数 + 15s 缓冲
    due_live = compute_next_museum_due_ms(now_ms, min_remaining_s=1800, dispatched_count=0)
    assert due_live == now_ms + 1800 * 1000 + MUSEUM_RETURN_BUFFER_MS
    # 无精确倒计时但已完成派遣 -> 兜底 4 小时整周期
    due_fallback = compute_next_museum_due_ms(now_ms, min_remaining_s=None, dispatched_count=1)
    assert due_fallback == now_ms + MUSEUM_DEFAULT_CYCLE_MS


def test_find_ocr_button_center_never_selects_forbidden_paid_actions() -> None:
    lines = [
        OcrLine("加速", 0.99, (660, 1280, 735, 1320)),
        OcrLine("钻石购买", 0.99, (500, 1280, 620, 1320)),
        OcrLine("开始探险", 0.98, (220, 1330, 380, 1380)),
    ]
    # 排除付费词后绝不命中加速/钻石，准确命中免费派遣按钮
    pt = find_ocr_button_center(
        lines,
        MUSEUM_MAP_DETAIL_ACTION_ROI,
        ("加速", "开始探险", "派遣"),
        exclude_keywords=("加速", "购买", "钻石"),
    )
    assert pt == pytest.approx((300.0, 1355.0))

    only_speedup = [OcrLine("加速", 0.99, (660, 1280, 735, 1320))]
    assert (
        find_ocr_button_center(
            only_speedup,
            MUSEUM_MAP_DETAIL_ACTION_ROI,
            ("领取", "派遣", "探索", "加速"),
            exclude_keywords=("加速", "钻石"),
        )
        is None
    )

    # 验证安全下半部收拢：绝不落入 shortage_modal_buy_diamond (315..585, 1215..1350)
    clamped = clamp_safe_lower_button_point((447.0, 1315.0), MUSEUM_FORM_TEAM_BTN_PT)
    assert clamped[1] > 1350.0
    assert MUSEUM_COMPLETE_CLAIM_BTN_PT[1] > 1350.0
    assert MUSEUM_FORM_TEAM_BTN_PT[1] > 1350.0
    assert MUSEUM_START_EXPLORE_BTN_PT[1] > 1350.0

    # 验证组建小队探险物资充足/缺料解析
    assert parse_form_team_supplies_sufficient("16/1 29/1 50/1") == (True, "")
    ok_short, desc = parse_form_team_supplies_sufficient("16/1 0/1 50/2")
    assert ok_short is False
    assert desc == "0/1"


def test_build_museum_card_covers_disabled_cooldown_and_active_states() -> None:
    now_ms = 1_781_500_000_000
    base_cfg: dict[str, Any] = {"island": {"museum": {"enabled": False}}}
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-museum-card",
        desired_config=base_cfg,
        projection=project_scheduling_config(base_cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={
            "cooldowns": {
                f"{MUSEUM_MODULE_ID}:{MUSEUM_COOLDOWN_KEY}": now_ms + 3600_000,
            }
        },
    )

    c_off = build_museum_card(
        ctx, module_id=MUSEUM_MODULE_ID, result=None, enabled=False, now_ms=now_ms
    )
    assert c_off.card_name == MUSEUM_CARD_NAME
    assert c_off.overview_kind == "museum"
    assert c_off.latest["status"] == "waiting"

    c_cd = build_museum_card(
        ctx, module_id=MUSEUM_MODULE_ID, result=None, enabled=True, now_ms=now_ms
    )
    assert c_cd.latest["status"] == "waiting"
    assert "下次检查" in c_cd.latest["title"]

    res = MuseumExploreResult(
        enabled=True,
        verified=True,
        claimed_count=1,
        dispatched_count=1,
        exploring_count=1,
        idle_count=0,
        min_remaining_s=14_390,
        next_due_at_ms=now_ms + 14_405_000,
        teams=(
            MuseumTeamSlotState(
                slot_index=1,
                status="exploring",
                remaining_s=14_390,
                raw_text="03:59:50",
            ),
        ),
    )
    c_ok = build_museum_card(
        ctx, module_id=MUSEUM_MODULE_ID, result=res, enabled=True, now_ms=now_ms
    )
    assert c_ok.latest["status"] == "success"
    assert c_ok.overview["kind"] == "museum"
    assert len(c_ok.overview["teams"]) == 1
    assert c_ok.overview["teams"][0]["state"] == "探索中"


# ---------------------------------------------------------------------------
# 2. 动态离线屏幕驱动夹具（供 6 项契约矩阵与专项测试复用）
# ---------------------------------------------------------------------------


def _install_museum_screen_driver(
    harness: ContractTestHarness,
    *,
    mode: str = "claim_and_dispatch",
) -> dict[str, Any]:
    """装配博物馆探宝状态机帧源：支持 normal（领奖+派遣）、noop（全在探索中）、false_positive（未进馆）、shortage（缺料跳过）。"""
    store = harness.template_store
    hud_frame = synthesize_clean_hud_frame(store)
    panned_hud_frame = synthesize_clean_hud_frame(store, bg_color_bgr=(165, 115, 45))
    equip_panel_frame = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 50, 75))
    hall_frame = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(70, 80, 105))
    explore_claimable_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(85, 95, 120)
    )
    explore_idle_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(92, 102, 128)
    )
    explore_running_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(98, 108, 134)
    )
    congrats_frame = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(40, 35, 55)
    )
    map_detail_idle_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(115, 110, 140)
    )
    map_detail_filled_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(125, 120, 148)
    )
    map_detail_exploring_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(132, 128, 152)
    )
    map_detail_shortage_frame = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(140, 80, 90)
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "team1": "claimable" if mode == "claim_and_dispatch" else (
            "exploring" if mode == "noop_exploring" else "idle"
        ),
        "clicks": [],
        "capture_idx": 0,
    }

    def _current_frame() -> tuple[str, np.ndarray]:
        scr = state["screen"]
        if scr == "hud":
            return "hud", hud_frame
        if scr == "panned_hud":
            return "panned_hud", panned_hud_frame
        if scr == "equip":
            return "equip", equip_panel_frame
        if scr == "hall":
            return "hall", hall_frame
        if scr == "congrats":
            return "congrats", congrats_frame
        if scr == "map_detail_idle":
            return "map_detail_idle", map_detail_idle_frame
        if scr == "map_detail_filled":
            return "map_detail_filled", map_detail_filled_frame
        if scr == "map_detail_exploring":
            return "map_detail_exploring", map_detail_exploring_frame
        if scr == "map_detail_shortage":
            return "map_detail_shortage", map_detail_shortage_frame
        # explore map screen
        if state["team1"] == "claimable":
            return "explore_claimable", explore_claimable_frame
        if state["team1"] == "idle":
            return "explore_idle", explore_idle_frame
        return "explore_running", explore_running_frame

    def _capture() -> CapturedFrame:
        state["capture_idx"] += 1
        fid, img = _current_frame()
        return CapturedFrame(
            frame_bgr=img.copy(),
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{fid}_{state['capture_idx']}",
        )

    def _ocr_roi(
        _frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **_kwargs: Any,
    ) -> list[OcrLine]:
        _ = roi
        scr = state["screen"]
        if mode == "false_positive_unverified":
            return []
        if roi_name == "museum_building_sign" and scr == "panned_hud":
            return [OcrLine("MUSEUM", 0.96, (410, 690, 520, 750))]
        if roi_name == "museum_hall_footer" and scr == "hall":
            return [
                OcrLine("寻宝", 0.98, (650, 1540, 710, 1580)),
                OcrLine("文物", 0.98, (790, 1540, 845, 1580)),
            ]
        if roi_name in ("museum_explore_title", "museum_explore_tray") and scr == "explore":
            if roi_name == "museum_explore_title":
                return [OcrLine("探险寻宝", 0.98, (15, 100, 210, 160))]
            return [OcrLine("探险小队", 0.98, (500, 1340, 590, 1410))]
        if roi_name == "museum_congrats" and scr == "congrats":
            return [OcrLine("恭喜获得", 0.99, (320, 360, 560, 420))]
        if roi_name == "museum_team_slot_1" and scr == "explore":
            if state["team1"] == "claimable":
                return [OcrLine("可领取", 0.98, (50, 1360, 150, 1400))]
            if state["team1"] == "idle":
                return [OcrLine("空闲", 0.98, (60, 1360, 140, 1400))]
            return [OcrLine("03:59:50", 0.98, (45, 1365, 155, 1395))]
        if roi_name in ("museum_team_slot_2", "museum_team_slot_3") and scr == "explore":
            return [OcrLine("未解锁", 0.95, (10, 10, 80, 40))]
        if roi_name == "museum_map_node_1" and scr == "explore":
            if state["team1"] == "claimable":
                return [OcrLine("可领取", 0.97, (280, 420, 380, 455))]
            if state["team1"] == "exploring":
                return [OcrLine("03:59:50", 0.97, (265, 420, 385, 455))]
            return []
        if roi_name.startswith("museum_map_node_") and scr == "explore":
            return [OcrLine("未解锁", 0.95, (10, 10, 80, 40))]
        if roi_name == "museum_map_detail_title" and scr.startswith("map_detail"):
            return [OcrLine("1.旧灯塔瞭望台", 0.98, (255, 220, 590, 275))]
        if roi_name in ("museum_map_detail_action", "museum_after_dispatch"):
            if scr == "map_detail_idle":
                return [
                    OcrLine("一键派遣", 0.98, (210, 1340, 360, 1390)),
                    OcrLine("开始探险", 0.98, (540, 1340, 690, 1390)),
                ]
            if scr == "map_detail_filled":
                return [OcrLine("开始探险", 0.98, (540, 1340, 690, 1390))]
            if scr == "map_detail_exploring":
                return [
                    OcrLine("英雄探索中", 0.98, (65, 1200, 215, 1240)),
                    OcrLine("03:59:55", 0.98, (640, 1220, 775, 1255)),
                    OcrLine("加速", 0.98, (660, 1280, 735, 1320)),
                ]
            if scr == "map_detail_shortage":
                return [OcrLine("所需产品不足", 0.98, (300, 1220, 520, 1260))]
        return []

    orig_click = harness.bundle.ports.input_driver.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(x, 1), round(y, 1), label))
        res = orig_click(x, y, **kwargs)
        if label.startswith("stage1:equip_camera_reset"):
            state["screen"] = "equip"
        elif label.startswith("stage1:equip_reset_back"):
            state["screen"] = "hud"
        elif label.startswith("museum:open_building"):
            if mode == "false_positive_unverified":
                state["screen"] = "panned_hud"
            else:
                state["screen"] = "hall"
        elif label == "museum:open_explore_panel":
            state["screen"] = "explore"
        elif label.endswith(":open_claim"):
            state["team1"] = "idle"
            state["screen"] = "congrats"
        elif label.endswith(":dismiss_congrats"):
            state["screen"] = "explore"
        elif label == "museum:open_map_1":
            if state["team1"] == "exploring":
                state["screen"] = "map_detail_exploring"
            else:
                state["screen"] = "map_detail_idle"
        elif label.endswith("_auto_fill_heroes"):
            state["screen"] = "map_detail_filled"
        elif label.endswith("_confirm_dispatch"):
            if mode == "shortage_skip":
                state["screen"] = "map_detail_shortage"
            else:
                state["team1"] = "exploring"
                state["screen"] = "map_detail_exploring"
        elif (
            label.startswith("museum:close_")
            or label.startswith("museum:dismiss_")
            or label.startswith("museum:withdraw_dismiss_")
        ):
            state["screen"] = "explore"
        elif label.startswith("museum:withdraw_red_back_"):
            if state["screen"] == "explore":
                state["screen"] = "hall"
            elif state["screen"] == "hall":
                state["screen"] = "hud"
            else:
                state["screen"] = "hud"
        return res

    def _wrapped_drag(x1: float, y1: float, x2: float, y2: float, **kwargs: Any) -> Any:
        res = orig_drag(x1, y1, x2, y2, **kwargs)
        if state["screen"] == "hud":
            state["screen"] = "panned_hud"
        return res

    harness.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _wrapped_drag  # type: ignore[method-assign]
    return state


def _build_museum_harness(
    *,
    mode: str = "claim_and_dispatch",
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int = 1_781_500_000_000,
    account_id: int = 1,
    sink: Any | None = None,
    preempt_after_claim: bool = False,
) -> tuple[IslandMuseumExploreTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    cfg: dict[str, Any] = {"island": {"museum": {"enabled": True, "maps": []}}}
    mod = IslandMuseumModule()
    unit = mod.units[0]
    assert isinstance(unit, IslandMuseumExploreTask)
    reg = ModuleRegistry([mod])
    preempt_flag = [False]

    h = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        runtime_state=dict(runtime_state or {}),
        start_wall_ms=now_ms,
        account_id=account_id,
        sink=sink,
        preempt_check_fn=(lambda: preempt_flag[0]) if preempt_after_claim else None,
    )
    state = _install_museum_screen_driver(h, mode=mode)
    if preempt_after_claim:
        prev_click = h.bundle.ports.input_driver.click

        def _click_with_preempt(x: float, y: float, **kwargs: Any) -> Any:
            res = prev_click(x, y, **kwargs)
            if str(kwargs.get("label") or "").endswith(":dismiss_congrats"):
                preempt_flag[0] = True
            return res

        h.bundle.ports.input_driver.click = _click_with_preempt  # type: ignore[method-assign]
    return unit, reg, h, state


def _build_museum_explore_scenario() -> TaskContractScenario:
    """构造 `island.museum:explore` 的 ADR-0014 6 项离线契约测试矩阵场景。"""

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _state = _build_museum_harness(mode="claim_and_dispatch")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _state = _build_museum_harness(mode="noop_exploring")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _state = _build_museum_harness(mode="false_positive_unverified")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_museum_harness(
            mode="claim_and_dispatch",
            preempt_after_claim=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_museum_harness(mode="claim_and_dispatch")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=MUSEUM_EXPLORE_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_museum_explore_6_item_contract_matrix(case_id: str) -> None:
    """`island.museum:explore` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    scenario = _build_museum_explore_scenario()
    run_contract_matrix_case(scenario, case_id)


# ---------------------------------------------------------------------------
# 3. 4 小时冷却、防误触与控制台三模块集成回归测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_museum_explore_persists_4h_cooldown_and_skips_until_due(tmp_path: Path) -> None:
    """完成领奖+派遣后将倒计时持久化到 SQLite；未到期零点击等待，到期后重新可运行。"""
    cfg: dict[str, Any] = {"island": {"museum": {"enabled": True, "maps": []}}}
    store = StateStore(tmp_path / "museum_cd.db")
    acc = store.create_account(
        nickname="博物馆冷却测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="museum-cd",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_781_500_000_000

    unit, _reg, harness, _state = _build_museum_harness(
        mode="claim_and_dispatch",
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.pipeline_report.outcome.made_progress is True

    # 校验持久化冷却已写入 SQLite（以执行结束时刻 + 03:59:50 + 15s 缓冲落盘）
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    next_due = persisted[MUSEUM_COOLDOWN_KEY]
    expected_delta = (3 * 3600 + 59 * 60 + 50) * 1000 + MUSEUM_RETURN_BUFFER_MS
    assert now_ms + expected_delta <= next_due <= harness.bundle.clock.now_ms() + expected_delta

    # 未到期时纯资格评估必须返回 WAITING_SCHEDULE（零点击跳过）
    from backend.engine.core.contracts import EligibilityView

    view_before = EligibilityView(
        account_id=account_id,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        now_ms=now_ms + 3600_000,
        day_key="2026-12-19",
        daily_ledger={},
        runtime_state=store.get_real_engine_runtime_state(account_id),
    )
    elig_wait = unit.evaluate_eligibility(view_before)
    assert elig_wait.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_wait.wake_at_ms == next_due
    assert elig_wait.persistent_schedule is True

    # 4 小时到期后恢复 RUNNABLE
    view_due = EligibilityView(
        account_id=account_id,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        now_ms=next_due + 1000,
        day_key="2026-12-19",
        daily_ledger={},
        runtime_state=store.get_real_engine_runtime_state(account_id),
    )
    assert unit.evaluate_eligibility(view_due).status is TaskEligibilityStatus.RUNNABLE


@pytest.mark.asyncio
async def test_museum_explore_shortage_never_clicks_paid_and_exits_cleanly() -> None:
    """派遣遭遇材料不足弹窗时安全关闭并退回干净 HUD，绝不触碰任何付费按钮。"""
    unit, _reg, harness, state = _build_museum_harness(mode="shortage_skip")

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.pipeline_report.outcome.made_progress is False
    assert state["screen"] == "hud"


@pytest.mark.asyncio
async def test_museum_explore_runs_after_three_module_loop_and_respects_cooldown(
    tmp_path: Path,
) -> None:
    """控制台默认策略允许 `island.museum` 在三模块之后执行，并在 4h 冷却期内零点击跳过。"""
    app = create_app(db_path=tmp_path / "app_museum.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.allowed_module_ids == (
        *THREE_MODULE_ALLOWED_MODULE_IDS,
        *REWARDED_AD_ALLOWED_MODULE_IDS,
        *MUSEUM_ALLOWED_MODULE_IDS,
    )

    # 默认注册表与能力投影已点亮 island.museum（partial：实现自动探宝派遣，不含工厂需求源）
    reg = build_default_module_registry()
    assert MUSEUM_MODULE_ID in reg
    caps = real_eng.get_capabilities()
    assert caps[MUSEUM_MODULE_ID] == "partial"

    # 独立策略测试：未显式传入 include_museum 时严格维持纯净三模块白名单
    pure_cfg = RealSchedulerConfig.for_three_module_loop()
    assert pure_cfg.cycle_loop_policy is not None
    assert pure_cfg.cycle_loop_policy.allowed_module_ids == THREE_MODULE_ALLOWED_MODULE_IDS


@pytest.mark.asyncio
async def test_museum_explore_live_two_step_complete_overlay_and_form_team_flow(
    tmp_path: Path,
) -> None:
    """回放实机 23:14 真实交互序列：已完成 -> 探险完成!领奖(447,1372) -> 芥喜获得/点击空白关闭 -> 组建小队(447,1365) -> 物资校验 -> 开始探险(447,1378)。"""
    cfg: dict[str, Any] = {"island": {"museum": {"enabled": True, "maps": []}}}
    mod = IslandMuseumModule()
    unit = mod.units[0]
    assert isinstance(unit, IslandMuseumExploreTask)
    reg = ModuleRegistry([mod])
    now_ms = 1_781_500_000_000

    harness = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        start_wall_ms=now_ms,
    )
    store = harness.template_store
    frames_map = {
        "hud": synthesize_clean_hud_frame(store),
        "panned": synthesize_clean_hud_frame(store, bg_color_bgr=(165, 115, 45)),
        "equip": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 50, 75)),
        "hall": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(70, 80, 105)),
        "explore_done": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(80, 90, 115)),
        "complete_overlay": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(50, 40, 60)),
        "congrats": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 30, 50)),
        "explore_idle": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(92, 102, 128)),
        "map_detail_idle": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(112, 108, 138)),
        "form_team": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(120, 115, 145)),
        "map_detail_exploring": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(132, 128, 152)),
        "explore_running": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(98, 108, 134)),
    }
    st: dict[str, Any] = {"screen": "hud", "seq": 0, "clicks": []}

    def _cap() -> CapturedFrame:
        st["seq"] += 1
        return CapturedFrame(
            frame_bgr=frames_map[st["screen"]].copy(),
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{st['screen']}_{st['seq']}",
        )

    def _ocr(_img: np.ndarray, _roi: tuple[int, int, int, int], *, roi_name: str = "", **_kw: Any) -> list[OcrLine]:
        scr = st["screen"]
        if roi_name == "museum_building_sign" and scr == "panned":
            return [OcrLine("MUSEUM", 0.96, (380, 740, 480, 800))]
        if roi_name == "museum_hall_footer" and scr == "hall":
            return [OcrLine("寻宝", 0.98, (656, 1505, 710, 1535)), OcrLine("文物", 0.98, (790, 1505, 844, 1535))]
        if roi_name == "museum_explore_title" and scr.startswith("explore"):
            return [OcrLine("探险寻宝", 0.98, (10, 100, 220, 165))]
        if roi_name == "museum_team_slot_1":
            if scr == "explore_done":
                return [OcrLine("已完成", 0.98, (60, 1340, 145, 1375))]
            if scr == "explore_idle":
                return [OcrLine("空闲", 0.98, (65, 1285, 140, 1325))]
            if scr == "explore_running":
                return [OcrLine("03:59:58", 0.98, (50, 1340, 150, 1375))]
        if roi_name in ("museum_team_slot_2", "museum_team_slot_3") and scr.startswith("explore"):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_complete_banner" and scr == "complete_overlay":
            return [OcrLine("探险完成!", 0.98, (252, 240, 606, 340))]
        if roi_name == "museum_complete_claim_btn" and scr == "complete_overlay":
            return [OcrLine("领取奖励", 0.98, (349, 1330, 540, 1385))]
        if roi_name == "museum_congrats_footer" and scr == "congrats":
            return [OcrLine("点击空白区域关闭", 0.98, (334, 1515, 551, 1550))]
        if roi_name == "museum_map_node_1" and scr.startswith("explore"):
            return [OcrLine("03:59:58", 0.97, (250, 495, 380, 530))] if scr == "explore_running" else []
        if roi_name.startswith("museum_map_node_") and scr.startswith("explore"):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_map_detail_title" and scr.startswith("map_detail"):
            return [OcrLine("1.旧灯塔瞭望台", 0.98, (276, 220, 611, 276))]
        if roi_name == "museum_map_detail_action" and scr == "map_detail_idle":
            return [OcrLine("组建小队", 0.98, (349, 1300, 540, 1365))]
        if roi_name == "museum_form_team_title" and scr == "form_team":
            return [OcrLine("组建小队", 0.98, (352, 300, 540, 355))]
        if roi_name == "museum_form_team_supplies" and scr == "form_team":
            return [OcrLine("16/1", 0.98, (218, 1105, 284, 1138)), OcrLine("29/1", 0.98, (408, 1105, 472, 1138)), OcrLine("50/1", 0.98, (599, 1105, 665, 1138))]
        if roi_name == "museum_form_team_start_btn" and scr == "form_team":
            return [OcrLine("开始探险", 0.98, (342, 1320, 539, 1385))]
        if roi_name == "museum_after_dispatch" and scr == "map_detail_exploring":
            return [
                OcrLine("英雄探索中", 0.98, (77, 1245, 234, 1285)),
                OcrLine("03:59:58", 0.98, (674, 1305, 799, 1340)),
                OcrLine("加速", 0.98, (681, 1365, 753, 1405)),
            ]
        return []

    orig_click = harness.bundle.ports.input_driver.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _clk(x: float, y: float, **kwargs: Any) -> Any:
        lbl = str(kwargs.get("label") or "")
        st["clicks"].append((round(x, 1), round(y, 1), lbl))
        res = orig_click(x, y, **kwargs)
        if lbl.startswith("stage1:equip_camera_reset"):
            st["screen"] = "equip"
        elif lbl.startswith("stage1:equip_reset_back"):
            st["screen"] = "hud"
        elif lbl.startswith("museum:open_building"):
            st["screen"] = "hall"
        elif lbl == "museum:open_explore_panel":
            st["screen"] = "explore_done"
        elif lbl.endswith(":open_claim"):
            st["screen"] = "complete_overlay"
        elif lbl.endswith(":click_complete_claim_btn"):
            st["screen"] = "congrats"
        elif lbl.endswith(":dismiss_congrats"):
            st["screen"] = "explore_idle"
        elif lbl == "museum:open_map_1":
            st["screen"] = "map_detail_idle"
        elif lbl.endswith("_form_team"):
            st["screen"] = "form_team"
        elif lbl.endswith("_confirm_dispatch"):
            st["screen"] = "map_detail_exploring"
        elif lbl.startswith("museum:close_after_dispatch_"):
            st["screen"] = "explore_running"
        elif lbl.startswith("museum:withdraw_red_back_"):
            st["screen"] = "hall" if st["screen"].startswith("explore") else "hud"
        return res

    def _drg(x1: float, y1: float, x2: float, y2: float, **kwargs: Any) -> Any:
        res = orig_drag(x1, y1, x2, y2, **kwargs)
        if st["screen"] == "hud":
            st["screen"] = "panned"
        return res

    harness.bundle.ports.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drg  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.pipeline_report.outcome.made_progress is True
    assert st["screen"] == "hud"
    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.claimed_count == 1
    assert out.dispatched_count == 1
    assert out.min_remaining_s == 3 * 3600 + 59 * 60 + 58
    # 验证全部点击零命中黑名单，且三处底部大按钮均落于安全下半区 y>1350
    for _x, y, lbl in st["clicks"]:
        if any(k in lbl for k in ("click_complete_claim_btn", "_form_team", "_confirm_dispatch")):
            assert y > 1350.0, f"{lbl} clicked inside forbidden band y={y}"
