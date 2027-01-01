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
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.museum.card import (
    MUSEUM_CARD_NAME,
    build_museum_card,
)
from backend.engine.modules.island.museum.nav import pan_to_museum_building
from backend.engine.modules.island.museum.vision import (
    MUSEUM_COMPLETE_CLAIM_BTN_PT,
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_DEFAULT_CYCLE_MS,
    MUSEUM_FORM_TEAM_BTN_PT,
    MUSEUM_MAP_DETAIL_ACTION_ROI,
    MUSEUM_RETURN_BUFFER_MS,
    MUSEUM_SHORTAGE_RETRY_MS,
    MUSEUM_START_EXPLORE_BTN_PT,
    MuseumExploreResult,
    MuseumTeamSlotState,
    clamp_safe_lower_button_point,
    compute_next_museum_due_ms,
    find_ocr_button_center,
    parse_countdown_seconds,
    parse_form_team_supplies_sufficient,
)
from backend.engine.modules.island._supply_helpers import (
    _FARM_CAMERA_PAN_DONE_KEY,
    _STAGE1_CAMERA_RESET_KEY,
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
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import (
    ANTIQUE_CORE_ALLOWED_MODULE_IDS,
    ARENA_ALLOWED_MODULE_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    CORE_ECONOMY_ALLOWED_MODULE_IDS,
    EQUIP_ALLOWED_MODULE_IDS,
    FLOATER_ALLOWED_MODULE_IDS,
    FREE_RECRUIT_ALLOWED_MODULE_IDS,
    HERO_GROWTH_ALLOWED_MODULE_IDS,
    HOMELAND_ALLOWED_MODULE_IDS,
    LEAGUE_ALLOWED_MODULE_IDS,
    MUSEUM_ALLOWED_MODULE_IDS,
    ORDER_MODULES_ALLOWED_MODULE_IDS,
    PET_BREED_ALLOWED_MODULE_IDS,
    RADAR_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
    build_single_module_loop_policy,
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
    due_live = compute_next_museum_due_ms(
        now_ms, min_remaining_s=1800, dispatched_count=0
    )
    assert due_live == now_ms + 1800 * 1000 + MUSEUM_RETURN_BUFFER_MS
    # 无精确倒计时但已完成派遣 -> 兜底 4 小时整周期
    due_fallback = compute_next_museum_due_ms(
        now_ms, min_remaining_s=None, dispatched_count=1
    )
    assert due_fallback == now_ms + MUSEUM_DEFAULT_CYCLE_MS
    # 订单物资不满足 -> 每 5 分钟唤醒一次（即便另一支队还有 3 小时返航也不被拖延）
    due_unmet = compute_next_museum_due_ms(
        now_ms, min_remaining_s=3 * 3600, dispatched_count=0, has_unmet_order=True
    )
    assert due_unmet == now_ms + MUSEUM_SHORTAGE_RETRY_MS
    # 订单物资不满足但另一支队 2 分钟后返航 -> 取更早者
    due_sooner = compute_next_museum_due_ms(
        now_ms, min_remaining_s=120, dispatched_count=0, has_unmet_order=True
    )
    assert due_sooner == now_ms + 120 * 1000 + MUSEUM_RETURN_BUFFER_MS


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
    equip_panel_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(60, 50, 75)
    )
    hall_frame = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(70, 80, 105)
    )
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
        "team1": "claimable"
        if mode == "claim_and_dispatch"
        else ("exploring" if mode == "noop_exploring" else "idle"),
        "clicks": [],
        "capture_idx": 0,
    }

    def _current_frame() -> tuple[str, np.ndarray]:
        scr = state["screen"]
        if scr == "hud":
            return "hud", hud_frame
        if scr == "panned_hud":
            return "panned_hud", panned_hud_frame
        if scr in ("equip", "cargo_port"):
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
        if (
            roi_name in ("museum_explore_title", "museum_explore_tray")
            and scr == "explore"
        ):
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
        if (
            roi_name in ("museum_team_slot_2", "museum_team_slot_3")
            and scr == "explore"
        ):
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
    orig_verified_click = harness.bundle.ports.input_driver.click_verified_anchor
    orig_drag = harness.bundle.ports.input_driver.drag

    def _wrapped_verified_click(proof: Any, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(float(proof.x), 1), round(float(proof.y), 1), label))
        res = orig_verified_click(proof, **kwargs)
        if label.startswith("museum:cargo_camera_close"):
            state["screen"] = "hud"
        return res

    harness.bundle.ports.input_driver.click_verified_anchor = _wrapped_verified_click  # type: ignore[method-assign]

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(x, 1), round(y, 1), label))
        res = orig_click(x, y, **kwargs)
        if label.startswith("museum:cargo_camera_reset"):
            state["screen"] = "cargo_port"
        elif label.startswith("museum:cargo_camera_close"):
            state["screen"] = "hud"
        elif label.startswith("stage1:equip_camera_reset"):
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
    desired_config: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int = 1_781_500_000_000,
    account_id: int = 1,
    sink: Any | None = None,
    preempt_after_claim: bool = False,
) -> tuple[
    IslandMuseumExploreTask, ModuleRegistry, ContractTestHarness, dict[str, Any]
]:
    cfg: dict[str, Any] = (
        dict(desired_config)
        if desired_config is not None
        else {"island": {"museum": {"enabled": True, "maps": []}}}
    )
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
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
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
async def test_museum_explore_persists_4h_cooldown_and_skips_until_due(
    tmp_path: Path,
) -> None:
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
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is True
    assert report.pipeline_report.outcome.persistent_schedule is True
    assert report.pipeline_report.outcome.wake_at_ms is not None

    # 校验持久化冷却已写入 SQLite（以执行结束时刻 + 03:59:50 + 15s 缓冲落盘）
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    next_due = persisted[MUSEUM_COOLDOWN_KEY]
    expected_delta = (3 * 3600 + 59 * 60 + 50) * 1000 + MUSEUM_RETURN_BUFFER_MS
    assert (
        now_ms + expected_delta
        <= next_due
        <= harness.bundle.clock.now_ms() + expected_delta
    )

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
async def test_museum_explore_shortage_never_clicks_paid_and_exits_cleanly(
    tmp_path: Path,
) -> None:
    """派遣遭遇材料不足时：安全关闭退回干净 HUD、写入 5 分钟重试冷却并驱动主循环每 5 分钟唤醒一次。"""
    cfg: dict[str, Any] = {"island": {"museum": {"enabled": True, "maps": []}}}
    store = StateStore(tmp_path / "museum_shortage_5m.db")
    acc = store.create_account(
        nickname="博物馆缺料5分钟测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="museum-shortage-5m",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_781_500_000_000

    unit, _reg, harness, state = _build_museum_harness(
        mode="shortage_skip",
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is False
    assert report.pipeline_report.outcome.persistent_schedule is True
    assert state["screen"] == "hud"

    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.has_unmet_order is True
    assert out.next_due_at_ms is not None

    # 验证 5 分钟（300_000ms）重试冷却已持久化到 SQLite
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    due_ms = persisted[MUSEUM_COOLDOWN_KEY]
    assert due_ms == out.next_due_at_ms
    assert (
        now_ms + MUSEUM_SHORTAGE_RETRY_MS
        <= due_ms
        <= harness.bundle.clock.now_ms() + MUSEUM_SHORTAGE_RETRY_MS
    )

    # 验证卡片状态文案
    snap_ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-museum-shortage",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=harness.bundle.clock.now_ms(),
        daily_ledger={},
        runtime_state=store.get_real_engine_runtime_state(account_id),
    )
    card = build_museum_card(
        snap_ctx,
        module_id=MUSEUM_MODULE_ID,
        result=out,
        enabled=True,
        now_ms=harness.bundle.clock.now_ms(),
    )
    assert card.latest["status"] == "waiting"
    assert "5 分钟" in card.latest["title"]

    # 验证主循环在工厂 30 分钟 / 农田 20 分钟才到期时，优先按博物馆 5 分钟重试时刻唤醒
    museum_mod = IslandMuseumModule()
    now_snap = harness.bundle.clock.now_ms()
    museum_cand = museum_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            snap_ctx,
            now_ms=now_snap,
            runtime_state=store.get_real_engine_runtime_state(account_id),
            desired_config=cfg,
        )
    )
    assert museum_cand is not None and museum_cand.wake_at_ms == due_ms
    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=now_snap + 30 * 60_000, source="factory_shortest"),
            WakeupCandidate(wake_at_ms=now_snap + 20 * 60_000, source="farm_shortest"),
            museum_cand,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == due_ms
    assert winner.source == "museum_due"

    # 开关关闭时不参与主循环唤醒
    cfg_off = {"island": {"museum": {"enabled": False}}}
    assert (
        museum_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_snap,
                runtime_state=store.get_real_engine_runtime_state(account_id),
                desired_config=cfg_off,
            )
        )
        is None
    )


@pytest.mark.asyncio
async def test_museum_explore_runs_after_single_module_loop_and_respects_cooldown(
    tmp_path: Path,
) -> None:
    """控制台默认策略允许 `island.museum` 在基础经济之后执行，并在 4h 冷却期内零点击跳过。"""
    app = create_app(
        db_path=tmp_path / "app_museum.db", enable_mock_background_loop=False
    )
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None

    assert policy.allowed_module_ids == ()
    assert policy.is_module_allowed(MUSEUM_MODULE_ID) is True
    for expected_mod in (
        *CORE_ECONOMY_ALLOWED_MODULE_IDS,
        *REWARDED_AD_ALLOWED_MODULE_IDS,
        *MUSEUM_ALLOWED_MODULE_IDS,
        *EQUIP_ALLOWED_MODULE_IDS,
        *PET_BREED_ALLOWED_MODULE_IDS,
        *TREASURE_LOOT_ALLOWED_MODULE_IDS,
        *FREE_RECRUIT_ALLOWED_MODULE_IDS,
        *ANTIQUE_CORE_ALLOWED_MODULE_IDS,
        *HERO_GROWTH_ALLOWED_MODULE_IDS,
        *LEAGUE_ALLOWED_MODULE_IDS,
        *ARENA_ALLOWED_MODULE_IDS,
        *HOMELAND_ALLOWED_MODULE_IDS,
        *RADAR_ALLOWED_MODULE_IDS,
        *FLOATER_ALLOWED_MODULE_IDS,
        *CITY_WAR_ALLOWED_MODULE_IDS,
        *TRIAL_ALLOWED_MODULE_IDS,
        *ORDER_MODULES_ALLOWED_MODULE_IDS,
    ):
        assert policy.is_module_allowed(expected_mod) is True

    # 默认注册表与能力投影已点亮 island.museum（partial：实现自动探宝派遣，不含工厂需求源）
    reg = build_default_module_registry()
    assert MUSEUM_MODULE_ID in reg
    caps = real_eng.get_capabilities()
    assert caps[MUSEUM_MODULE_ID] == "partial"

    # 显式排除或子集限制仍可精确屏蔽 island.museum
    pure_cfg = RealSchedulerConfig.for_single_module_loop(
        excluded_module_ids=(MUSEUM_MODULE_ID,)
    )
    assert pure_cfg.cycle_loop_policy is not None
    assert pure_cfg.cycle_loop_policy.is_module_allowed(MUSEUM_MODULE_ID) is False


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
        "equip": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(60, 50, 75)
        ),
        "cargo_port": synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(60, 50, 75)
        ),
        "hall": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(70, 80, 105)
        ),
        "explore_done": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(80, 90, 115)
        ),
        "complete_overlay": synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(50, 40, 60)
        ),
        "congrats": synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(35, 30, 50)
        ),
        "explore_idle": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(92, 102, 128)
        ),
        "map_detail_idle": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(112, 108, 138)
        ),
        "form_team": synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(120, 115, 145)
        ),
        "map_detail_exploring": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(132, 128, 152)
        ),
        "explore_running": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(98, 108, 134)
        ),
    }
    st: dict[str, Any] = {"screen": "hud", "seq": 0, "clicks": []}

    def _cap() -> CapturedFrame:
        st["seq"] += 1
        return CapturedFrame(
            frame_bgr=frames_map[st["screen"]].copy(),
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{st['screen']}_{st['seq']}",
        )

    def _ocr(
        _img: np.ndarray,
        _roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **_kw: Any,
    ) -> list[OcrLine]:
        scr = st["screen"]
        if roi_name == "museum_building_sign" and scr == "panned":
            return [OcrLine("MUSEUM", 0.96, (380, 740, 480, 800))]
        if roi_name == "museum_hall_footer" and scr == "hall":
            return [
                OcrLine("寻宝", 0.98, (656, 1505, 710, 1535)),
                OcrLine("文物", 0.98, (790, 1505, 844, 1535)),
            ]
        if roi_name == "museum_explore_title" and scr.startswith("explore"):
            return [OcrLine("探险寻宝", 0.98, (10, 100, 220, 165))]
        if roi_name == "museum_team_slot_1":
            if scr == "explore_done":
                return [OcrLine("已完成", 0.98, (60, 1340, 145, 1375))]
            if scr == "explore_idle":
                return [OcrLine("空闲", 0.98, (65, 1285, 140, 1325))]
            if scr == "explore_running":
                return [OcrLine("03:59:58", 0.98, (50, 1340, 150, 1375))]
        if roi_name in ("museum_team_slot_2", "museum_team_slot_3") and scr.startswith(
            "explore"
        ):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_complete_banner" and scr == "complete_overlay":
            return [OcrLine("探险完成!", 0.98, (252, 240, 606, 340))]
        if roi_name == "museum_complete_claim_btn" and scr == "complete_overlay":
            return [OcrLine("领取奖励", 0.98, (349, 1330, 540, 1385))]
        if roi_name == "museum_congrats_footer" and scr == "congrats":
            return [OcrLine("点击空白区域关闭", 0.98, (334, 1515, 551, 1550))]
        if roi_name == "museum_map_node_1" and scr.startswith("explore"):
            return (
                [OcrLine("03:59:58", 0.97, (250, 495, 380, 530))]
                if scr == "explore_running"
                else []
            )
        if roi_name.startswith("museum_map_node_") and scr.startswith("explore"):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_map_detail_title" and scr.startswith("map_detail"):
            return [OcrLine("1.旧灯塔瞭望台", 0.98, (276, 220, 611, 276))]
        if roi_name == "museum_map_detail_action" and scr == "map_detail_idle":
            return [OcrLine("组建小队", 0.98, (349, 1300, 540, 1365))]
        if roi_name == "museum_form_team_title" and scr == "form_team":
            return [OcrLine("组建小队", 0.98, (352, 300, 540, 355))]
        if roi_name == "museum_form_team_supplies" and scr == "form_team":
            return [
                OcrLine("16/1", 0.98, (218, 1105, 284, 1138)),
                OcrLine("29/1", 0.98, (408, 1105, 472, 1138)),
                OcrLine("50/1", 0.98, (599, 1105, 665, 1138)),
            ]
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
    orig_verified_click = harness.bundle.ports.input_driver.click_verified_anchor
    orig_drag = harness.bundle.ports.input_driver.drag

    def _wrapped_verified_click(proof: Any, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        st["clicks"].append((round(float(proof.x), 1), round(float(proof.y), 1), label))
        res = orig_verified_click(proof, **kwargs)
        if label.startswith("museum:cargo_camera_close"):
            st["screen"] = "hud"
        return res

    harness.bundle.ports.input_driver.click_verified_anchor = _wrapped_verified_click  # type: ignore[method-assign]

    def _clk(x: float, y: float, **kwargs: Any) -> Any:
        lbl = str(kwargs.get("label") or "")
        st["clicks"].append((round(x, 1), round(y, 1), lbl))
        res = orig_click(x, y, **kwargs)
        if lbl.startswith("museum:cargo_camera_reset"):
            st["screen"] = "cargo_port"
        elif lbl.startswith("museum:cargo_camera_close"):
            st["screen"] = "hud"
        elif lbl.startswith("stage1:equip_camera_reset"):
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
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is True
    assert st["screen"] == "hud"
    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.claimed_count == 1
    assert out.dispatched_count == 1
    assert out.min_remaining_s == 3 * 3600 + 59 * 60 + 58
    # 验证全部点击零命中黑名单，且三处底部大按钮均落于安全下半区 y>1350
    for _x, y, lbl in st["clicks"]:
        if any(
            k in lbl
            for k in ("click_complete_claim_btn", "_form_team", "_confirm_dispatch")
        ):
            assert y > 1350.0, f"{lbl} clicked inside forbidden band y={y}"


@pytest.mark.asyncio
async def test_independent_module_loops_preempt_by_priority_on_collision() -> None:
    """各模块独立循环，撞车同时到期时按 `basic.taskPriorities` 优先级顺位插队（未定制时保持默认序）。"""
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        FactRequirement,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskEligibility,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.scheduler import TaskScheduler

    log: list[str] = []

    class _StubTask(BaseAutonomousTask):
        def __init__(
            self,
            *,
            task_id: str,
            role: TaskRole = TaskRole.STANDALONE,
            default_tier: PriorityTier | None = PriorityTier.P3,
            default_order: int = 100,
            provides_facts: tuple[str, ...] = (),
            requires_facts: tuple[FactRequirement, ...] = (),
            supplies_categories: tuple[str, ...] = (),
            wake_after_ms: int | None = None,
        ) -> None:
            from backend.engine.core.contracts import FactProvision, FactScope

            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=role,
                default_tier=default_tier,
                default_order=default_order,
                finish_scope=FinishScope.CYCLE,
                supplies_categories=supplies_categories,
                provides_facts=tuple(
                    FactProvision(fact_key=fk, scope=FactScope.WAVE)
                    for fk in provides_facts
                ),
                requires_facts=requires_facts,
                leaves_clean_hud=False,
            )
            self._wake_after_ms = wake_after_ms

        def evaluate_eligibility(self, _view: Any) -> TaskEligibility:
            return TaskEligibility.runnable()

        async def execute(
            self,
            ctx: Any,
            *,
            entry: Any,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            log.append(self.descriptor.task_id)
            for prov in self.descriptor.provides_facts:
                if ctx.fact_store is not None:
                    ctx.fact_store.set_fact(
                        prov.fact_key,
                        {"ok": True},
                        scope=prov.scope,
                        producer_task_id=self.descriptor.task_id,
                        observed_at_ms=ctx.now_ms(),
                        day_key=ctx.day_key,
                        epoch=ctx.epoch,
                    )
            if self._wake_after_ms is not None:
                return TaskExecutionDraft.waiting_schedule(
                    ctx.now_ms() + self._wake_after_ms,
                    persistent=True,
                    wait_summary="独立循环冷却中",
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="stub",
            )

    class _StubMod(BaseGameplayModule):
        def __init__(self, mod_id: str, units: tuple[BaseAutonomousTask, ...]) -> None:
            self.descriptor = ModuleDescriptor(module_id=mod_id, target_card=mod_id)
            self._units = units

        @property
        def units(self) -> tuple[BaseAutonomousTask, ...]:
            return self._units

    farm_replant = _StubTask(
        task_id="island.farm:replant",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P3,
        default_order=100,
        supplies_categories=("crop",),
        provides_facts=("island.farm:plots",),
        wake_after_ms=300_000,
    )
    factory_produce = _StubTask(
        task_id="island.factory:produce",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=20,
        supplies_categories=("crafted",),
        provides_facts=("island.factory:snapshot",),
    )
    museum_explore = _StubTask(
        task_id="island.museum:explore",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=55,
        wake_after_ms=300_000,  # 5 分钟缺料重试周期
    )
    ad_shop = _StubTask(
        task_id="welfare.adShop:claim",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=110,
    )

    reg = ModuleRegistry(
        (
            _StubMod("island.farm", (farm_replant,)),
            _StubMod("island.factory", (factory_produce,)),
            _StubMod("island.museum", (museum_explore,)),
            _StubMod("welfare.adShop", (ad_shop,)),
        )
    )
    policy = build_single_module_loop_policy(
        extra_allowed_module_ids=(
            *REWARDED_AD_ALLOWED_MODULE_IDS,
            *MUSEUM_ALLOWED_MODULE_IDS,
        ),
    )

    now_box = [1_781_500_000_000]

    # 场景 1：未定制 basic.taskPriorities ({})，撞车时走默认序，且博物馆(55)排在激励广告(110)之前
    sched_default = TaskScheduler(
        registry=reg, clock_fn=lambda: now_box[0], cycle_loop_policy=policy
    )
    cfg_default: dict[str, Any] = {"basic": {"taskPriorities": {}}}
    ctx_default = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-collision-default",
        desired_config=cfg_default,
        projection=project_scheduling_config(cfg_default),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_box[0],
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_box[0],
    )
    await sched_default.hydrate(ctx_default)
    await sched_default.drain_until_quiescent(ctx_default)
    assert log == [
        "island.factory:produce",
        "island.museum:explore",
        "island.farm:replant",
        "welfare.adShop:claim",
    ]
    # 博物馆刚挂入 5 分钟 WAITING_SCHEDULE：2 分钟后常规唤醒时，博物馆零点击跳过不执行
    log.clear()
    now_box[0] += 120_000
    sched_default.on_wake_tick(now_ms=now_box[0], is_regular_wake=True, ctx=ctx_default)
    await sched_default.drain_until_quiescent(ctx_default)
    assert "island.museum:explore" not in log

    # 场景 2：用户定制优先级（博物馆 P0、工厂 P1、农田 P3），多模块撞车时严格按优先级插队且跨模块软依赖不反插队
    log.clear()
    sched_custom = TaskScheduler(
        registry=reg, clock_fn=lambda: now_box[0], cycle_loop_policy=policy
    )
    cfg_custom: dict[str, Any] = {
        "basic": {
            "taskPriorities": {
                "P0": ["island.museum:explore"],
                "P1": ["island.factory:produce"],
                "P2": [],
                "P3": ["island.farm:replant", "welfare.adShop:claim"],
            }
        }
    }
    ctx_custom = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-collision-custom",
        desired_config=cfg_custom,
        projection=project_scheduling_config(cfg_custom),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_box[0],
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_box[0],
    )
    await sched_custom.hydrate(ctx_custom)
    await sched_custom.drain_until_quiescent(ctx_custom)
    assert log == [
        "island.museum:explore",
        "island.factory:produce",
        "island.farm:replant",
        "welfare.adShop:claim",
    ]
    # 且 P0 定时等待槽位可直接暴露给休眠唤醒截断（earliest_p0_schedule_wake_ms == now + 5m）
    assert (
        sched_custom.earliest_p0_schedule_wake_ms(now_ms=now_box[0])
        == now_box[0] + 300_000
    )


def test_museum_dual_source_vision_status_pill_fallback_badge_and_padlock() -> None:
    """双源视觉观测：整槽 1x OCR 为空时回退底部胶囊 OCR、紧缩卡槽白锁识锁、地图右上绿勾与中央暗化锁头正交判定。"""
    import cv2

    from backend.engine.modules.island.museum.vision import (
        MUSEUM_MAP_CARD_BOUNDS,
        MUSEUM_TEAM_SLOT_BOX_ROIS,
        observe_map_nodes,
        observe_team_slots,
    )

    frame_bgr = np.full((1674, 894, 3), (120, 95, 70), dtype=np.uint8)
    # 给槽位 1 绘制非纯色内容（触发紧缩底部胶囊 OCR 回退）
    cv2.rectangle(frame_bgr, (25, 1320), (180, 1420), (210, 170, 90), -1)
    cv2.rectangle(frame_bgr, (25, 1422), (180, 1468), (25, 25, 25), -1)
    cv2.rectangle(frame_bgr, (60, 1432), (140, 1456), (40, 220, 60), -1)

    # 给槽位 2/3 绘制灰底 + 中央白色锁身（紧缩卡槽内白锁特征）
    for slot_roi in MUSEUM_TEAM_SLOT_BOX_ROIS[1:]:
        x1, y1, x2, y2 = slot_roi
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (110, 108, 112), -1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.rectangle(
            frame_bgr, (cx - 24, cy - 26), (cx + 24, cy + 28), (235, 232, 236), -1
        )

    # 给地图 1 绘制彩色风景 + 右上角白底绿色对勾完成徽章
    m1_x1, m1_y1, m1_x2, m1_y2 = MUSEUM_MAP_CARD_BOUNDS[1]
    cv2.rectangle(
        frame_bgr, (m1_x1 + 6, m1_y1 + 6), (m1_x2 - 6, m1_y2 - 20), (220, 160, 40), -1
    )
    cv2.circle(frame_bgr, (m1_x2 - 8, m1_y1 + 10), 22, (250, 250, 250), -1)
    cv2.line(
        frame_bgr, (m1_x2 - 19, m1_y1 + 10), (m1_x2 - 10, m1_y1 + 20), (30, 210, 45), 6
    )
    cv2.line(
        frame_bgr, (m1_x2 - 10, m1_y1 + 20), (m1_x2 + 6, m1_y1 + 1), (30, 210, 45), 6
    )

    # 给地图 2..8 绘制暗化遮罩 + 中央白紫锁身（三维正交锁头特征）
    for mid in range(2, 9):
        mx1, my1, mx2, my2 = MUSEUM_MAP_CARD_BOUNDS[mid]
        cv2.rectangle(
            frame_bgr, (mx1 + 4, my1 + 4), (mx2 - 4, my2 - 4), (48, 42, 46), -1
        )
        icx = (mx1 + mx2) // 2
        icy = (my1 + min(my1 + 104, my2)) // 2
        cv2.rectangle(
            frame_bgr, (icx - 20, icy - 20), (icx + 20, icy + 22), (236, 224, 228), -1
        )

    frame = CapturedFrame(
        frame_bgr=frame_bgr, timestamp_s=0.0, frame_id="dual_vision_test"
    )
    seen_rois: list[str] = []

    class _MockVision:
        def ocr_roi(
            self,
            _img: np.ndarray,
            _roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **_kw: Any,
        ) -> list[OcrLine]:
            seen_rois.append(roi_name)
            # 模拟实机现象：整槽 1x 返回空，底部紧缩状态胶囊 1x 准确出字「已完成」
            if roi_name == "museum_team_slot_1_status":
                return [OcrLine("已完成", 0.99, (45, 15, 125, 42))]
            return []

    class _MockPorts:
        vision = _MockVision()

    class _MockCtx:
        ports = _MockPorts()

    teams = observe_team_slots(_MockCtx(), frame)  # type: ignore[arg-type]
    assert "museum_team_slot_1_status" in seen_rois
    assert [t.status for t in teams] == ["claimable", "locked", "locked"]
    assert teams[0].raw_text == "已完成"

    maps = observe_map_nodes(_MockCtx(), frame)  # type: ignore[arg-type]
    by_idx = {m.map_index: m for m in maps}
    assert by_idx[1].unlocked is True
    assert by_idx[1].claimable is True
    for locked_idx in range(2, 9):
        assert by_idx[locked_idx].unlocked is False
        assert by_idx[locked_idx].claimable is False


def test_museum_map_node_sorting_prefers_highest_unlocked_or_configured_maps() -> None:
    """未配置 maps 时按编号降序优先高图；配置数字 ID 或中文名时按配置顺序优先。"""
    from backend.engine.modules.island.museum.vision import observe_map_nodes

    frame = CapturedFrame(
        frame_bgr=np.full((1674, 894, 3), (85, 95, 110), dtype=np.uint8),
        timestamp_s=0.0,
        frame_id="sort_test",
    )

    class _MockVision:
        def ocr_roi(
            self,
            _img: np.ndarray,
            _roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **_kw: Any,
        ) -> list[OcrLine]:
            # 仅解锁地图 1、3、5，其余返回未解锁
            if roi_name in (
                "museum_map_node_1",
                "museum_map_node_3",
                "museum_map_node_5",
            ):
                return []
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]

    class _MockPorts:
        vision = _MockVision()

    class _MockCtx:
        ports = _MockPorts()

    default_nodes = observe_map_nodes(_MockCtx(), frame)  # type: ignore[arg-type]
    unlocked_default = [n.map_index for n in default_nodes if n.unlocked]
    assert unlocked_default == [5, 3, 1]

    # 支持数字 ID 与带序号/纯中文名混合配置
    pref_nodes = observe_map_nodes(
        _MockCtx(),  # type: ignore[arg-type]
        frame,
        preferred_map_names=("1", "3.羽蛇神祭坛"),
    )
    unlocked_pref = [n.map_index for n in pref_nodes if n.unlocked]
    assert unlocked_pref == [1, 3, 5]


@pytest.mark.asyncio
async def test_museum_shortage_uses_basic_reconnect_interval_from_config(
    tmp_path: Path,
) -> None:
    """缺料重试冷却遵循 ADR-0027 复用 `basic.reconnectInterval`（如 10 分钟 = 600_000ms），不硬编码 5 分钟。"""
    custom_interval_ms = 600_000
    cfg: dict[str, Any] = {
        "basic": {"reconnectInterval": custom_interval_ms},
        "island": {"museum": {"enabled": True, "maps": []}},
    }
    store = StateStore(tmp_path / "museum_reconnect_10m.db")
    acc = store.create_account(
        nickname="博物馆10分钟重检测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="museum-reconnect-10m",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_781_500_000_000

    unit, _reg, harness, _state = _build_museum_harness(
        mode="shortage_skip",
        desired_config=cfg,
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    due_ms = persisted[MUSEUM_COOLDOWN_KEY]
    assert (
        now_ms + custom_interval_ms
        <= due_ms
        <= harness.bundle.clock.now_ms() + custom_interval_ms
    )


@pytest.mark.asyncio
async def test_museum_all_unknown_slots_backs_off_with_reconnect_interval_and_warning(
    tmp_path: Path,
) -> None:
    """探险寻宝面板验真通过但有效槽位全为 unknown 时，按 `basic.reconnectInterval` 退避重检并输出告警卡片与事件。"""
    retry_ms = 420_000  # 7 分钟
    cfg: dict[str, Any] = {
        "basic": {"reconnectInterval": retry_ms},
        "island": {"museum": {"enabled": True, "maps": []}},
    }
    store = StateStore(tmp_path / "museum_unknown_slots.db")
    acc = store.create_account(
        nickname="博物馆全盲退避测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="museum-unknown-slots",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_781_500_000_000

    unit, _reg, harness, state = _build_museum_harness(
        mode="all_exploring",
        desired_config=cfg,
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )
    # 覆写 OCR：主面板标题/托盘字样可验真，但 3 个槽位与地图全部返回空字符串（全 unknown）
    orig_ocr = harness.bundle.ports.vision.ocr_roi

    def _blind_slots_ocr(
        img: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **kw: Any,
    ) -> list[OcrLine]:
        if roi_name.startswith("museum_team_slot_") or roi_name.startswith(
            "museum_map_node_"
        ):
            return []
        return orig_ocr(img, roi, roi_name=roi_name, **kw)

    harness.bundle.ports.vision.ocr_roi = _blind_slots_ocr  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.persistent_schedule is True
    assert report.pipeline_report.outcome.made_progress is False
    assert state["screen"] == "hud"

    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.slots_unrecognized is True
    assert out.skipped_reason == "slots_unrecognized_retry"
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    assert (
        now_ms + retry_ms
        <= persisted[MUSEUM_COOLDOWN_KEY]
        <= harness.bundle.clock.now_ms() + retry_ms
    )

    snap_ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-museum-unknown",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=harness.bundle.clock.now_ms(),
        daily_ledger={},
        runtime_state=store.get_real_engine_runtime_state(account_id),
    )
    card = build_museum_card(
        snap_ctx,
        module_id=MUSEUM_MODULE_ID,
        result=out,
        enabled=True,
        now_ms=harness.bundle.clock.now_ms(),
    )
    assert card.latest["status"] == "warning"
    assert "槽位状态未识别" in card.latest["title"]
    assert "7 分钟" in card.latest["title"]


def test_museum_team_slot_noise_ocr_falls_back_to_status_pill_and_padlock() -> None:
    """整槽 1x OCR 返回无意义噪点（如 '快仏'）时不得短路，须回退底部胶囊识别「已完成」且不屏蔽锁头判定。"""
    import cv2

    from backend.engine.modules.island.museum.vision import (
        MUSEUM_TEAM_SLOT_BOX_ROIS,
        observe_team_slots,
    )

    frame_bgr = np.full((1674, 894, 3), (120, 95, 70), dtype=np.uint8)
    # 槽位 1 绘制非纯色内容
    cv2.rectangle(frame_bgr, (25, 1320), (180, 1420), (210, 170, 90), -1)
    cv2.rectangle(frame_bgr, (25, 1422), (180, 1468), (25, 25, 25), -1)
    # 槽位 2/3 绘制灰底 + 中央白色锁身
    for slot_roi in MUSEUM_TEAM_SLOT_BOX_ROIS[1:]:
        x1, y1, x2, y2 = slot_roi
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (110, 108, 112), -1)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.rectangle(
            frame_bgr, (cx - 24, cy - 26), (cx + 24, cy + 28), (235, 232, 236), -1
        )

    frame = CapturedFrame(
        frame_bgr=frame_bgr, timestamp_s=0.0, frame_id="noise_fallback_test"
    )

    class _NoisyVision:
        def ocr_roi(
            self,
            _img: np.ndarray,
            _roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **_kw: Any,
        ) -> list[OcrLine]:
            # 整槽 1x 对 1/2/3 号槽都返回背景误识噪点
            if roi_name in (
                "museum_team_slot_1",
                "museum_team_slot_2",
                "museum_team_slot_3",
            ):
                return [OcrLine("快仏", 0.42, (20, 20, 60, 45))]
            # 底部胶囊 1x 准确读出槽位 1 的「已完成」
            if roi_name == "museum_team_slot_1_status":
                return [OcrLine("已完成", 0.99, (45, 15, 125, 42))]
            return []

    class _MockPorts:
        vision = _NoisyVision()

    class _MockCtx:
        ports = _MockPorts()

    teams = observe_team_slots(_MockCtx(), frame)  # type: ignore[arg-type]
    assert [t.status for t in teams] == ["claimable", "locked", "locked"]
    assert teams[0].raw_text == "已完成"


@pytest.mark.asyncio
async def test_museum_multi_team_claim_falls_back_to_remaining_map_badge_after_slot_claim() -> (
    None
):
    """多队完成时：托盘槽位 1 领完后，阶段 1b 须补扫地图 2 残余可领奖绿勾节点，不短路漏领。"""
    unit, _reg, harness, state = _build_museum_harness(mode="claim_and_dispatch")
    multi_st = {"map2_claimable": True}

    orig_ocr = harness.bundle.ports.vision.ocr_roi
    orig_click = harness.bundle.ports.input_driver.click

    def _ocr_multi(
        img: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **kw: Any,
    ) -> list[OcrLine]:
        # 模拟槽位 2 OCR 漏识（返回空），但地图 2 处于可领奖态
        if roi_name == "museum_team_slot_2" and state["screen"] == "explore":
            return []
        if roi_name == "museum_map_node_2" and state["screen"] == "explore":
            if multi_st["map2_claimable"]:
                return [OcrLine("可领取", 0.97, (580, 500, 660, 535))]
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        return orig_ocr(img, roi, roi_name=roi_name, **kw)

    def _click_multi(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        res = orig_click(x, y, **kwargs)
        if label == "museum:map_2:open_claim":
            multi_st["map2_claimable"] = False
            state["screen"] = "congrats"
        return res

    harness.bundle.ports.vision.ocr_roi = _ocr_multi  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _click_multi  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True
    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.claimed_count == 2
    labels = [lbl for _x, _y, lbl in state["clicks"]]
    assert "museum:slot_1:open_claim" in labels
    assert "museum:map_2:open_claim" in labels


@pytest.mark.asyncio
async def test_museum_shortage_with_earlier_exploring_team_uses_min_wake_and_matching_text(
    tmp_path: Path,
) -> None:
    """缺料（reconnectInterval=10m）且存在 3 分钟后返航的在途队伍时，唤醒时间取 min 且文案与实际冷却一致。"""
    retry_ms = 600_000  # 10 分钟
    cfg: dict[str, Any] = {
        "basic": {"reconnectInterval": retry_ms},
        "island": {"museum": {"enabled": True, "maps": []}},
    }
    store = StateStore(tmp_path / "museum_shortage_min_return.db")
    acc = store.create_account(
        nickname="博物馆缺料取min测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="museum-shortage-min",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_781_500_000_000

    unit, _reg, harness, _state = _build_museum_harness(
        mode="shortage_skip",
        desired_config=cfg,
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )
    orig_ocr = harness.bundle.ports.vision.ocr_roi

    def _ocr_with_slot2_returning(
        img: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **kw: Any,
    ) -> list[OcrLine]:
        # 槽位 2 正在探索，仅剩 00:03:00（180s < 10m）
        if roi_name == "museum_team_slot_2":
            return [OcrLine("00:03:00", 0.98, (215, 1430, 320, 1460))]
        return orig_ocr(img, roi, roi_name=roi_name, **kw)

    harness.bundle.ports.vision.ocr_roi = _ocr_with_slot2_returning  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    # 冷却应按最早返航 180s + 15s = 195s 计算，而非 10 分钟（600s）
    expected_delta_ms = 180 * 1000 + 15_000
    persisted = store.get_module_cooldowns(account_id, MUSEUM_MODULE_ID)
    due_ms = persisted[MUSEUM_COOLDOWN_KEY]
    assert (
        now_ms + expected_delta_ms
        <= due_ms
        <= harness.bundle.clock.now_ms() + expected_delta_ms
    )
    assert "3 分钟" in report.pipeline_report.outcome.wait_summary
    assert "10 分钟" not in report.pipeline_report.outcome.wait_summary

    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    snap_ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-museum-min-return",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=harness.bundle.clock.now_ms(),
        daily_ledger={},
        runtime_state=store.get_real_engine_runtime_state(account_id),
    )
    card = build_museum_card(
        snap_ctx,
        module_id=MUSEUM_MODULE_ID,
        result=out,
        enabled=True,
        now_ms=harness.bundle.clock.now_ms(),
    )
    assert "3 分钟" in card.latest["title"]
    assert "10 分钟" not in card.latest["title"]


@pytest.mark.asyncio
async def test_museum_failed_claim_does_not_misclassify_as_slots_unrecognized() -> None:
    """存在 claimable 槽位但领奖未成功时，不得误判为 slots_unrecognized（槽位全盲）。"""
    unit, _reg, harness, state = _build_museum_harness(mode="claim_and_dispatch")
    orig_ocr = harness.bundle.ports.vision.ocr_roi
    orig_click = harness.bundle.ports.input_driver.click

    def _ocr_with_unknown_slot2(
        img: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **kw: Any,
    ) -> list[OcrLine]:
        # 槽位 1 仍为 claimable，槽位 2 识别为空（unknown）
        if roi_name == "museum_team_slot_2" and state["screen"] == "explore":
            return []
        if roi_name == "museum_map_node_1" and state["screen"] == "explore":
            return []
        return orig_ocr(img, roi, roi_name=roi_name, **kw)

    def _click_claim_no_effect(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        # 拦截 open_claim 使其停留在 explore 且状态不变（模拟领奖失败）
        if label.endswith(":open_claim"):
            state["clicks"].append((round(x, 1), round(y, 1), label))
            return None
        return orig_click(x, y, **kwargs)

    harness.bundle.ports.vision.ocr_roi = _ocr_with_unknown_slot2  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _click_claim_no_effect  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True
    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.claimed_count == 0
    assert out.slots_unrecognized is False


def test_reset_cargo_camera_for_museum_zero_drag_and_invalidates_stage1_cache() -> None:
    """博物馆经贸易港口快捷入口复位后直点左上角进馆：全程零拖拽，且正常/异常均清零阶段 1 镜头缓存。"""
    from backend.engine.modules.island.cargo.vision import TRADE_PORT_SHORTCUT_PT
    from backend.engine.modules.island.museum.nav import reset_cargo_camera_for_museum
    from backend.engine.modules.island.museum.vision import (
        MUSEUM_FROM_CARGO_DEFAULT_PT,
        MUSEUM_FROM_CARGO_FALLBACK_PTS,
    )
    from backend.engine.modules.island.resident.vision import RESIDENT_SHORTCUT_PT
    from backend.vision.templates import VisionTemplateStore

    zones = VisionTemplateStore().calibration.forbidden_zones

    # 1. 所有贸易港口退出后博物馆点击点零重叠 10 类黑名单，且严格落在基础材料栏下方与装备厂快捷栏上方安全带
    for cand in (MUSEUM_FROM_CARGO_DEFAULT_PT, *MUSEUM_FROM_CARGO_FALLBACK_PTS):
        assert 60.0 <= cand[0] <= 190.0
        assert 515.0 <= cand[1] <= 670.0
        for z in zones:
            in_zone = z.x1 <= cand[0] <= z.x2 and z.y1 <= cand[1] <= z.y2
            assert not in_zone, f"博物馆点击点 {cand} 落入黑名单 {z.name} ({z})"
    # 与家园工坊居民需求入口保持独立
    assert abs(TRADE_PORT_SHORTCUT_PT[1] - RESIDENT_SHORTCUT_PT[1]) >= 100.0

    # 2. 正常复位清零 stage1 镜头缓存且零拖拽
    unit, _reg, harness, state = _build_museum_harness(mode="all_exploring")
    drag_calls: list[Any] = []
    harness.bundle.ports.input_driver.drag = lambda *a, **kw: drag_calls.append((a, kw))  # type: ignore[method-assign]
    harness.ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    harness.ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, True)

    reset_cargo_camera_for_museum(harness.ctx, settle_s=0.0)
    assert drag_calls == []
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    assert harness.ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY) is False

    # 3. 完整进馆流程全程零拖拽，点击贸易港口入口后直点左上角博物馆
    import asyncio

    state["clicks"].clear()
    entry = asyncio.run(unit.enter(harness.ctx))
    assert entry.verified is True
    assert drag_calls == []
    click_labels = [lbl for _, _, lbl in state["clicks"]]
    assert "museum:cargo_camera_reset" in click_labels
    assert "museum:cargo_camera_close" in click_labels
    assert "museum:open_building" in click_labels

    # 4. 中途点击抛异常时 finally 仍清零缓存
    harness.ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    harness.ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, True)

    def _boom_click(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("interrupted mid cargo reset")

    harness.bundle.ports.input_driver.click = _boom_click  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="interrupted mid cargo reset"):
        reset_cargo_camera_for_museum(harness.ctx, settle_s=0.0)
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    assert harness.ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY) is False


def test_pan_to_museum_building_invalidates_stage1_camera_reset_cache() -> None:
    """博物馆平移偏离装备厂视口后（含中途异常中断），必须清零阶段 1 镜头复位与农田平移缓存标记。"""
    _unit, _reg, harness, _state = _build_museum_harness(mode="all_exploring")
    harness.ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    harness.ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, True)

    pan_to_museum_building(harness.ctx, settle_s=0.0)
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    assert harness.ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY) is False

    # 中途拖拽抛异常时 finally 仍必须清零缓存，防止遗留脏复位状态
    harness.ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)
    harness.ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, True)

    def _boom_drag(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("interrupted mid pan")

    harness.bundle.ports.input_driver.drag = _boom_drag  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="interrupted mid pan"):
        pan_to_museum_building(harness.ctx, settle_s=0.0)
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    assert harness.ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY) is False


def test_museum_building_anchor_uses_open_sign_offset_and_avoids_forbidden_zones() -> (
    None
):
    """实机仅识出相邻黄船 OPEN 招牌时自动偏移锁定博物馆核心，且全部默认/备选/推导点击点零重叠 10 类黑名单。"""
    from backend.engine.modules.island.museum.nav import locate_museum_building_click_point
    from backend.engine.modules.island.museum.vision import (
        MUSEUM_BUILDING_DEFAULT_PT,
        MUSEUM_BUILDING_FALLBACK_PTS,
    )
    from backend.vision.templates import VisionTemplateStore

    zones = VisionTemplateStore().calibration.forbidden_zones

    class _OpenOnlyVision:
        def ocr_roi(
            self,
            _img: np.ndarray,
            _roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **_kw: Any,
        ) -> list[OcrLine]:
            if roi_name == "museum_building_sign":
                # 模拟实机：手绘 MUSEUM 被误识为 Masne，黄船 OPEN 稳定检出（ROI 相对坐标）
                return [
                    OcrLine("OPEN", 0.99, (102, 78, 244, 146)),
                    OcrLine("Masne", 0.50, (352, 498, 370, 570)),
                ]
            return []

    class _Ports:
        vision = _OpenOnlyVision()

    class _Ctx:
        ports = _Ports()

    frame = CapturedFrame(
        frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
        timestamp_s=0.0,
        frame_id="open_sign_test",
    )
    pt = locate_museum_building_click_point(_Ctx(), frame)  # type: ignore[arg-type]
    # OPEN 绝对中心 = (120 + 173, 340 + 112) = (293, 452) -> + (272, 318) = (565, 770)
    assert 550.0 <= pt[0] <= 580.0
    assert 755.0 <= pt[1] <= 785.0

    for cand in (MUSEUM_BUILDING_DEFAULT_PT, *MUSEUM_BUILDING_FALLBACK_PTS, pt):
        for z in zones:
            in_zone = z.x1 <= cand[0] <= z.x2 and z.y1 <= cand[1] <= z.y2
            assert not in_zone, f"博物馆点击点 {cand} 落入黑名单 {z.name} ({z})"


def test_museum_and_homeland_use_strictly_separate_entry_shortcuts() -> None:
    """守卫契约：博物馆探宝与家园工坊必须使用各自独立的左侧快捷入口，绝不共用同一入口坐标。"""
    from backend.engine.modules.island.homeland.nav import (
        PAN_TO_COMMAND_CENTER_END,
        PAN_TO_COMMAND_CENTER_START,
    )
    from backend.engine.modules.island.museum.vision import (
        MUSEUM_PAN_END_PT,
        MUSEUM_PAN_START_PT,
    )
    from backend.engine.modules.island.resident.vision import RESIDENT_SHORTCUT_PT
    from backend.engine.modules.island._supply_helpers import EQUIP_SHORTCUT_PT

    # 博物馆走装备厂复位 (65, 895)，家园工坊走居民需求复位 (65, 1125)，两入口纵向间距 > 200px
    assert abs(EQUIP_SHORTCUT_PT[1] - RESIDENT_SHORTCUT_PT[1]) >= 200.0
    # 博物馆向南偏东拖屏（dy < 0），家园工坊向东北拖屏（dy > 0），两模块平移方向相反、互不干扰
    assert MUSEUM_PAN_END_PT[1] < MUSEUM_PAN_START_PT[1]
    assert PAN_TO_COMMAND_CENTER_END[1] > PAN_TO_COMMAND_CENTER_START[1]


# ---------------------------------------------------------------------------
# 探宝倍数（4/8/12 小时）选择、强上下文证明与未解锁降级回退测试
# ---------------------------------------------------------------------------


def _paint_form_team_duration_dots(
    base_bgr: np.ndarray, *, selected_factor: int
) -> np.ndarray:
    """在合成「组建小队」帧上绘制三枚探宝时长单选圆钮（选中项为白边+亮绿实心，其余为灰底）。"""
    import cv2

    from backend.engine.modules.island.museum.vision import MUSEUM_DURATION_RADIO_PTS

    img = base_bgr.copy()
    for fac, (cx, cy) in MUSEUM_DURATION_RADIO_PTS.items():
        center = (int(cx), int(cy))
        if fac == selected_factor:
            cv2.circle(img, center, 20, (255, 255, 255), -1)
            cv2.circle(img, center, 14, (30, 175, 45), -1)
        else:
            cv2.circle(img, center, 20, (145, 145, 145), -1)
            cv2.circle(img, center, 20, (60, 60, 60), 2)
    return img


class _RecordingAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record_context_click(self, record: Mapping[str, Any]) -> None:
        self.records.append(dict(record))


def test_museum_factor_normalization_and_radio_dot_observation() -> None:
    """校验探宝倍数规整、周期毫秒计算与单选圆钮绿点状态观测（含实机 10_form_team_modal 夹具）。"""
    import cv2

    from backend.engine.modules.island.museum.vision import (
        museum_cycle_ms_for_factor,
        normalize_museum_factor,
        observe_form_team_selected_factor,
    )
    from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W
    from tests.helpers.world_radar_fixtures import resolve_world_radar_fixture_root

    assert normalize_museum_factor(None) == 1
    assert normalize_museum_factor(True) == 1
    assert normalize_museum_factor(0) == 1
    assert normalize_museum_factor(1) == 1
    assert normalize_museum_factor(2) == 2
    assert normalize_museum_factor("2") == 2
    assert normalize_museum_factor(3) == 3
    assert normalize_museum_factor(99) == 3
    assert normalize_museum_factor("bad") == 1

    assert museum_cycle_ms_for_factor(1) == 4 * 3600 * 1000
    assert museum_cycle_ms_for_factor(2) == 8 * 3600 * 1000
    assert museum_cycle_ms_for_factor(3) == 12 * 3600 * 1000

    uniform = np.full((REF_WIN_H, REF_WIN_W, 3), 180, dtype=np.uint8)
    assert (
        observe_form_team_selected_factor(
            CapturedFrame(frame_bgr=uniform, timestamp_s=0.0, frame_id="uniform")
        )
        is None
    )

    for expected_fac in (1, 2, 3):
        painted = _paint_form_team_duration_dots(uniform, selected_factor=expected_fac)
        assert (
            observe_form_team_selected_factor(
                CapturedFrame(
                    frame_bgr=painted, timestamp_s=0.0, frame_id=f"fac_{expected_fac}"
                )
            )
            == expected_fac
        )

    # 本地存在脱敏实机夹具时同步验证 10_form_team_modal.png 准确识出当前选中的 4 小时档（factor=1）
    fixture_root = resolve_world_radar_fixture_root()
    fixture_path = (
        fixture_root / "museum_explore_live" / "10_form_team_modal.png"
        if fixture_root is not None
        else None
    )
    if fixture_path is not None and fixture_path.is_file():
        raw = cv2.imread(str(fixture_path))
        assert raw is not None
        if raw.shape[0] == REF_WIN_H:
            ref_img = raw
        else:
            ref_img = np.full((REF_WIN_H, REF_WIN_W, 3), 255, dtype=np.uint8)
            ref_img[REF_TITLE_H : REF_TITLE_H + raw.shape[0], : raw.shape[1]] = raw
        assert (
            observe_form_team_selected_factor(
                CapturedFrame(
                    frame_bgr=ref_img, timestamp_s=0.0, frame_id="live_form_team"
                )
            )
            == 1
        )


def test_museum_form_team_duration_proof_safety_matrix() -> None:
    """强上下文证明 `museum_form_team_duration` 正反例矩阵：合法组建小队放行 8h/12h，缺货/付费/主界面 100% 拒签。"""
    from backend.engine.modules.island.museum.safety import MuseumSafetyVerifier
    from backend.vision.calibration import STRONG_CONTEXT_KINDS, StrongContextProof
    from backend.vision.humanized_input import ForbiddenClickError
    from backend.vision.testing import build_offline_platform_ports

    assert "museum_form_team_duration" in STRONG_CONTEXT_KINDS

    audit = _RecordingAuditSink()
    dummy_store = build_offline_platform_ports(
        frames=[("boot", np.zeros((1674, 894, 3), dtype=np.uint8))]
    )
    store = dummy_store.template_store
    hud_img = synthesize_clean_hud_frame(store)
    modal_img = _paint_form_team_duration_dots(
        synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(230, 210, 200)
        ),
        selected_factor=1,
    )

    bundle = build_offline_platform_ports(
        frames=[("modal", modal_img)],
        template_store=store,
        jitter_scale=0.0,
        context_audit_sink=audit,
    )
    museum_safety = MuseumSafetyVerifier(bundle.vision)

    # 1. 普通直接点击 8 小时单选圆钮（落在 Layer C shortage_modal_buy_diamond 内）必须 100% 硬拦截
    with pytest.raises(ForbiddenClickError):
        bundle.humanized_input.click(378.0, 1254.0, label="unverified_8h_click")

    # 2. 正例：三锚点正交齐备（组建小队 + 4/8/12小时 + 开始探险，无付费词且非缺货弹窗）-> 签发并审计落盘
    ocr_map: dict[str, list[OcrLine]] = {
        "shortage_modal_title": [],
        "museum_form_team_title": [OcrLine("组建小队", 0.99, (350, 300, 540, 355))],
        "museum_form_team_duration": [
            OcrLine("4小时", 0.98, (210, 1240, 290, 1274)),
            OcrLine("8小时", 0.98, (415, 1240, 495, 1274)),
            OcrLine("12小时", 0.98, (620, 1240, 718, 1274)),
        ],
        "museum_form_team_start_btn": [
            OcrLine("开始探险", 0.99, (345, 1320, 540, 1385))
        ],
    }
    for roi_k, lines_v in ocr_map.items():
        bundle.ocr.register(None, roi_k, lines_v)

    proof_8h = museum_safety.issue_form_team_duration_proof(
        modal_img, frame_id="modal_ok", factor=2
    )
    assert isinstance(proof_8h, StrongContextProof)
    assert proof_8h.context_kind == "museum_form_team_duration"
    assert proof_8h.action_word == "8小时"
    assert proof_8h.exempted_zones == frozenset({"shortage_modal_buy_diamond"})

    bundle.humanized_input.click_with_context_proof(
        proof_8h, safe_radius_px=4.0, label="museum:select_8h"
    )
    assert len(audit.records) == 1
    assert audit.records[0]["context_kind"] == "museum_form_team_duration"
    assert audit.records[0]["action_word"] == "8小时"
    assert audit.records[0]["exempted_zones"] == ["shortage_modal_buy_diamond"]

    # 3. 反例 A：干净主界面 -> 拒签
    assert (
        museum_safety.issue_form_team_duration_proof(
            hud_img, frame_id="hud_neg", factor=2
        )
        is None
    )

    # 4. 反例 B：「所需产品不足」缺货弹窗 -> 拒签
    bundle.ocr.register(
        None,
        "shortage_modal_title",
        [OcrLine("所需产品不足", 0.99, (330, 405, 560, 455))],
    )
    assert (
        museum_safety.issue_form_team_duration_proof(
            modal_img, frame_id="shortage_neg", factor=2
        )
        is None
    )
    bundle.ocr.register(None, "shortage_modal_title", [])

    # 5. 反例 C：包含付费关键词（购买/钻石/加速）-> 拒签
    bundle.ocr.register(
        None,
        "museum_form_team_start_btn",
        [OcrLine("钻石购买", 0.99, (345, 1320, 540, 1385))],
    )
    assert (
        museum_safety.issue_form_team_duration_proof(
            modal_img, frame_id="paid_neg", factor=2
        )
        is None
    )
    bundle.ocr.register(
        None,
        "museum_form_team_start_btn",
        [OcrLine("开始探险", 0.99, (345, 1320, 540, 1385))],
    )

    # 6. 反例 D：缺少标题或时长行锚点 -> 拒签
    bundle.ocr.register(None, "museum_form_team_duration", [])
    assert (
        museum_safety.issue_form_team_duration_proof(
            modal_img, frame_id="no_duration_neg", factor=2
        )
        is None
    )

    # 7. 1x 低分窗口回归：1x 漏读黄底「开始探险」按钮时，2x 放大补读命中后正常签发；
    #    但若 1x 检出付费词，即使 2x 命中也必须 100% 拒签
    import cv2

    textured_modal = modal_img.copy()
    cv2.rectangle(textured_modal, (300, 1300), (600, 1410), (40, 195, 250), -1)
    cv2.putText(
        textured_modal,
        "START",
        (340, 1370),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (20, 20, 20),
        4,
    )
    bundle.ocr.register(
        None,
        "museum_form_team_duration",
        [
            OcrLine("8小时", 0.5, (415, 1240, 495, 1274)),
            OcrLine("12小时", 0.3, (620, 1240, 718, 1274)),
        ],
    )
    bundle.ocr.register(None, "museum_form_team_start_btn", [])
    bundle.ocr.register(
        None,
        "museum_form_team_start_btn_2x",
        [OcrLine("开始探险", 1.0, (140, 88, 524, 198))],
    )
    proof_2x = museum_safety.issue_form_team_duration_proof(
        textured_modal, frame_id="modal_1x_fallback_ok", factor=2
    )
    assert isinstance(proof_2x, StrongContextProof)
    assert proof_2x.action_word == "8小时"

    # 若 1x 存在付费词，2x 不得覆盖绕过拦截
    bundle.ocr.register(
        None,
        "museum_form_team_start_btn",
        [OcrLine("钻石购买", 0.99, (345, 1320, 540, 1385))],
    )
    assert (
        museum_safety.issue_form_team_duration_proof(
            textured_modal, frame_id="modal_1x_paid_blocked", factor=2
        )
        is None
    )


def _run_form_team_factor_scenario(
    *,
    configured_factor: int,
    max_unlocked_factor: int,
    supplies_by_factor: Mapping[int, list[OcrLine]],
    emit_countdown: bool = True,
) -> tuple[Any, dict[str, Any], _RecordingAuditSink]:
    """构建支持 4/8/12 小时单选与按档位变更物资需求的博物馆探宝端到端测试台。"""
    from backend.engine.modules.island.museum.vision import MUSEUM_FACTOR_HOURS

    cfg: dict[str, Any] = {
        "island": {"museum": {"enabled": True, "factor": configured_factor, "maps": []}}
    }
    now_ms = 1_781_500_000_000
    reg = ModuleRegistry([IslandMuseumModule()])
    harness = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        start_wall_ms=now_ms,
    )
    audit = _RecordingAuditSink()
    harness.bundle.humanized_input.set_context_click_audit_sink(audit)
    store = harness.template_store

    form_base = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(230, 210, 200)
    )
    frames_map = {
        "hud": synthesize_clean_hud_frame(store),
        "panned": synthesize_clean_hud_frame(store, bg_color_bgr=(165, 115, 45)),
        "equip": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(60, 50, 75)
        ),
        "cargo_port": synthesize_non_hud_frame(
            store, with_red_back=False, bg_color_bgr=(60, 50, 75)
        ),
        "hall": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(70, 80, 105)
        ),
        "explore_idle": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(92, 102, 128)
        ),
        "map_detail_idle": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(112, 108, 138)
        ),
        "map_detail_exploring": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(132, 128, 152)
        ),
        "explore_running": synthesize_non_hud_frame(
            store, with_red_back=True, bg_color_bgr=(98, 108, 134)
        ),
    }
    st: dict[str, Any] = {
        "screen": "hud",
        "seq": 0,
        "selected_factor": 1,
        "dispatched_factor": None,
        "clicks": [],
        "supply_checks": [],
    }

    def _cap() -> CapturedFrame:
        st["seq"] += 1
        scr = st["screen"]
        if scr == "form_team":
            img = _paint_form_team_duration_dots(
                form_base, selected_factor=int(st["selected_factor"])
            )
        else:
            img = frames_map[scr].copy()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{scr}_{st['selected_factor']}_{st['seq']}",
        )

    def _countdown_text() -> str:
        fac = int(st["dispatched_factor"] or 1)
        hours = MUSEUM_FACTOR_HOURS[fac]
        return f"{hours - 1:02d}:59:58"

    def _ocr(
        _img: np.ndarray,
        _roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **_kw: Any,
    ) -> list[OcrLine]:
        scr = st["screen"]
        if roi_name == "shortage_modal_title":
            return []
        if roi_name == "museum_building_sign" and scr == "panned":
            return [OcrLine("MUSEUM", 0.96, (380, 740, 480, 800))]
        if roi_name == "museum_hall_footer" and scr == "hall":
            return [
                OcrLine("寻宝", 0.98, (656, 1505, 710, 1535)),
                OcrLine("文物", 0.98, (790, 1505, 844, 1535)),
            ]
        if roi_name == "museum_explore_title" and scr.startswith("explore"):
            return [OcrLine("探险寻宝", 0.98, (10, 100, 220, 165))]
        if roi_name == "museum_team_slot_1":
            if scr == "explore_idle":
                return [OcrLine("空闲", 0.98, (65, 1285, 140, 1325))]
            if scr == "explore_running":
                return (
                    [OcrLine(_countdown_text(), 0.98, (50, 1340, 150, 1375))]
                    if emit_countdown
                    else []
                )
        if roi_name in ("museum_team_slot_2", "museum_team_slot_3") and scr.startswith(
            "explore"
        ):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_map_node_1" and scr.startswith("explore"):
            if scr == "explore_running" and emit_countdown:
                return [OcrLine(_countdown_text(), 0.97, (250, 495, 380, 530))]
            return []
        if roi_name.startswith("museum_map_node_") and scr.startswith("explore"):
            return [OcrLine("未解锁", 0.95, (10, 10, 60, 35))]
        if roi_name == "museum_map_detail_title" and scr.startswith("map_detail"):
            return [OcrLine("1.旧灯塔瞭望台", 0.98, (276, 220, 611, 276))]
        if roi_name == "museum_map_detail_action" and scr == "map_detail_idle":
            return [OcrLine("组建小队", 0.98, (349, 1300, 540, 1365))]
        if roi_name == "museum_form_team_title" and scr == "form_team":
            return [OcrLine("组建小队", 0.98, (352, 300, 540, 355))]
        if roi_name == "museum_form_team_duration" and scr == "form_team":
            return [
                OcrLine("4小时", 0.98, (210, 1240, 290, 1274)),
                OcrLine("8小时", 0.98, (415, 1240, 495, 1274)),
                OcrLine("12小时", 0.98, (620, 1240, 718, 1274)),
            ]
        if roi_name == "museum_form_team_supplies" and scr == "form_team":
            cur_fac = int(st["selected_factor"])
            st["supply_checks"].append(cur_fac)
            return list(supplies_by_factor.get(cur_fac, supplies_by_factor[1]))
        if roi_name == "museum_form_team_start_btn" and scr == "form_team":
            return [OcrLine("开始探险", 0.98, (342, 1320, 539, 1385))]
        if roi_name == "museum_after_dispatch" and scr == "map_detail_exploring":
            lines = [OcrLine("英雄探索中", 0.98, (77, 1245, 234, 1285))]
            if emit_countdown:
                lines.append(OcrLine(_countdown_text(), 0.98, (674, 1305, 799, 1340)))
            lines.append(OcrLine("加速", 0.98, (681, 1365, 753, 1405)))
            return lines
        return []

    orig_click = harness.bundle.ports.input_driver.click
    orig_ctx_click = harness.bundle.ports.input_driver.click_with_context_proof
    orig_drag = harness.bundle.ports.input_driver.drag

    def _clk(x: float, y: float, **kwargs: Any) -> Any:
        lbl = str(kwargs.get("label") or "")
        st["clicks"].append((round(x, 1), round(y, 1), lbl))
        res = orig_click(x, y, **kwargs)
        if lbl.startswith("museum:cargo_camera_reset"):
            st["screen"] = "cargo_port"
        elif lbl.startswith("museum:cargo_camera_close"):
            st["screen"] = "hud"
        elif lbl.startswith("stage1:equip_camera_reset"):
            st["screen"] = "equip"
        elif lbl.startswith("stage1:equip_reset_back"):
            st["screen"] = "hud"
        elif lbl.startswith("museum:open_building"):
            st["screen"] = "hall"
        elif lbl == "museum:open_explore_panel":
            st["screen"] = "explore_idle"
        elif lbl == "museum:open_map_1":
            st["screen"] = "map_detail_idle"
        elif lbl.endswith("_form_team"):
            st["screen"] = "form_team"
            st["selected_factor"] = 1
        elif lbl.endswith("_select_4h"):
            st["selected_factor"] = 1
        elif lbl.endswith("_confirm_dispatch"):
            st["dispatched_factor"] = int(st["selected_factor"])
            st["screen"] = "map_detail_exploring"
        elif lbl.startswith("museum:close_supply_shortage_"):
            st["screen"] = "explore_idle"
        elif lbl.startswith("museum:close_after_dispatch_"):
            st["screen"] = "explore_running"
        elif lbl.startswith("museum:withdraw_red_back_"):
            st["screen"] = "hall" if st["screen"].startswith("explore") else "hud"
        return res

    def _ctx_clk(proof: Any, **kwargs: Any) -> Any:
        lbl = str(kwargs.get("label") or "")
        st["clicks"].append((round(float(proof.x), 1), round(float(proof.y), 1), lbl))
        res = orig_ctx_click(proof, **kwargs)
        if lbl.endswith("_select_8h") and max_unlocked_factor >= 2:
            st["selected_factor"] = 2
        elif lbl.endswith("_select_12h") and max_unlocked_factor >= 3:
            st["selected_factor"] = 3
        return res

    def _drg(x1: float, y1: float, x2: float, y2: float, **kwargs: Any) -> Any:
        res = orig_drag(x1, y1, x2, y2, **kwargs)
        if st["screen"] == "hud":
            st["screen"] = "panned"
        return res

    harness.bundle.ports.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click_with_context_proof = _ctx_clk  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drg  # type: ignore[method-assign]
    return harness, st, audit


@pytest.mark.asyncio
async def test_museum_explore_dispatches_8h_factor_and_checks_2x_supplies() -> None:
    """配置 factor=2（8小时）时：经强证明切换至 8 小时后再核验 2 倍物资，派遣成功后按 8 小时档落盘冷却与卡片。"""
    supplies_ok = {
        1: [OcrLine("16/1", 0.98, (218, 1105, 284, 1138))],
        2: [OcrLine("16/2", 0.98, (218, 1105, 284, 1138))],
    }
    harness, st, audit = _run_form_team_factor_scenario(
        configured_factor=2,
        max_unlocked_factor=2,
        supplies_by_factor=supplies_ok,
    )
    unit = IslandMuseumExploreTask()
    report = await harness.runner.run_task_unit(unit, harness.ctx)

    assert report.ok is True
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert st["supply_checks"] == [2]  # 先切换 8 小时，再按 2 倍物资核验
    assert len(audit.records) == 1
    assert audit.records[0]["action_word"] == "8小时"

    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.dispatched_count == 1
    assert out.target_factor == 2
    assert out.effective_factor == 2
    assert out.min_remaining_s == 7 * 3600 + 59 * 60 + 58
    assert any(
        "8小时" in ev.summary for ev in report.pipeline_report.evidence.action_evidences
    )
    assert report.pipeline_report.outcome.event is not None
    assert report.pipeline_report.outcome.event.meta["effectiveFactor"] == 2

    card = build_museum_card(
        harness.ctx,  # type: ignore[arg-type]
        module_id=MUSEUM_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=harness.bundle.clock.now_ms(),
    )
    assert "8 小时" in card.kv_list[0]["value"]

    # 2 倍物资不足（1 倍足够 1/1，切换 8 小时后变为 1/2）：必须安全跳过绝不点开始探险
    supplies_short_at_2x = {
        1: [OcrLine("1/1", 0.98, (218, 1105, 284, 1138))],
        2: [OcrLine("1/2", 0.98, (218, 1105, 284, 1138))],
    }
    harness2, st2, _audit2 = _run_form_team_factor_scenario(
        configured_factor=2,
        max_unlocked_factor=2,
        supplies_by_factor=supplies_short_at_2x,
    )
    report2 = await harness2.runner.run_task_unit(unit, harness2.ctx)
    assert report2.ok is True
    assert st2["supply_checks"] == [2]
    assert not any(lbl.endswith("_confirm_dispatch") for _x, _y, lbl in st2["clicks"])
    out2 = harness2.ctx.get_module_output("island.museum:explore")
    assert isinstance(out2, MuseumExploreResult)
    assert out2.dispatched_count == 0
    assert out2.has_unmet_order is True


@pytest.mark.asyncio
async def test_museum_explore_factor_3_falls_back_to_8h_when_12h_locked() -> None:
    """配置 factor=3（12小时）但仅解锁至 8 小时时，自动降级至 8 小时并按 8 小时整周期兜底冷却。"""
    supplies = {
        1: [OcrLine("16/1", 0.98, (218, 1105, 284, 1138))],
        2: [OcrLine("16/2", 0.98, (218, 1105, 284, 1138))],
        3: [OcrLine("16/3", 0.98, (218, 1105, 284, 1138))],
    }
    harness, st, audit = _run_form_team_factor_scenario(
        configured_factor=3,
        max_unlocked_factor=2,
        supplies_by_factor=supplies,
        emit_countdown=False,
    )
    unit = IslandMuseumExploreTask()
    start_ms = harness.bundle.clock.now_ms()
    report = await harness.runner.run_task_unit(unit, harness.ctx)

    assert report.ok is True
    assert [rec["action_word"] for rec in audit.records] == ["12小时", "8小时"]
    assert st["supply_checks"] == [2]
    out = harness.ctx.get_module_output("island.museum:explore")
    assert isinstance(out, MuseumExploreResult)
    assert out.dispatched_count == 1
    assert out.target_factor == 3
    assert out.effective_factor == 2
    assert any("factor_fallback_3_to_2" in n for n in out.notes)
    # 无精确倒计时时按实际生效的 8 小时整周期兜底（而非旧 4 小时）
    assert out.next_due_at_ms is not None
    assert out.next_due_at_ms >= start_ms + 8 * 3600 * 1000


@pytest.mark.asyncio
async def test_museum_explore_writes_and_clears_shared_demand_table_on_shortage() -> (
    None
):
    """博物馆参与共享需求表排队：物资不足时触发缺货弹窗写表（demand_source='museum'），高优阻止贸易抢料。"""
    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.demand_deduction_planner import (
        compute_higher_priority_forbidden_items,
    )

    assert IslandMuseumModule.descriptor.demand_source == "museum"
    assert IslandMuseumModule.descriptor.establishes_reservation is True

    supplies = {
        1: [OcrLine("0/2", 0.98, (218, 1105, 284, 1138))],
    }
    harness, st, _audit = _run_form_team_factor_scenario(
        configured_factor=1,
        max_unlocked_factor=1,
        supplies_by_factor=supplies,
        emit_countdown=False,
    )
    demand_table = ModuleDemandTable()
    harness.ctx.demand_table = demand_table

    orig_ocr = harness.bundle.ports.vision.ocr_roi

    def _ocr_with_shortage(frame_bgr: Any, roi: Any, **kwargs: Any) -> list[OcrLine]:
        if kwargs.get("roi_name") == "shortage_modal_list":
            return [OcrLine("鱼皮风筝还需: 2", 0.99, (120, 520, 420, 560))]
        return orig_ocr(frame_bgr, roi, **kwargs)

    harness.bundle.ports.vision.ocr_roi = _ocr_with_shortage  # type: ignore[method-assign]

    unit = IslandMuseumExploreTask()
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.ok is True

    row = demand_table.get_entry("island.museum:explore")
    assert row is not None
    assert row.demand_source == "museum"
    assert row.demands.get("鱼皮风筝", 0) >= 2

    # museum 排在 trade 之前时，trade 必须礼让 鱼皮风筝
    from backend.engine.core.demand_table import OrderedDemandRow

    ordered_rows = (
        OrderedDemandRow(
            source_id=row.source_id,
            module_id="island.museum",
            demand_source=row.demand_source,
            priority_rank=0,
            demands=row.demands,
        ),
    )
    forbidden_for_trade = compute_higher_priority_forbidden_items(
        ordered_rows,
        caller_rank=1,
    )
    assert "鱼皮风筝" in forbidden_for_trade
