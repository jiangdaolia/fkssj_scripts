"""竞技场每 9 小时定时扫荡（`battle.arena:sweep`）与单模块独立循环接入回归测试（Issue #210 / ADR-0025）。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.app import create_app
from backend.engine.core.card_assembler import CardAssembler
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    EligibilityView,
    FinishScope,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.fact_store import FactStore
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    RED_BACK_PT,
)
from backend.engine.modules.battle.arena import (
    ARENA_BTN_X1,
    ARENA_BTN_X2,
    ARENA_CARD_NAME,
    ARENA_DRAWER_ENTRY_PT,
    ARENA_MODULE_ID,
    ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
    ARENA_SWEEP_COOLDOWN_FULL_KEY,
    ARENA_SWEEP_COOLDOWN_KEY,
    ARENA_SWEEP_INTERVAL_MS,
    ARENA_SWEEP_TASK_ID,
    ArenaSweepButtonState,
    ArenaSweepResult,
    BattleArenaModule,
    BattleArenaSweepTask,
    classify_arena_sweep_button,
    compute_next_arena_sweep_due_ms,
    find_arena_sweep_buttons,
    parse_arena_daily_reward_progress,
    parse_arena_self_rank,
    parse_arena_tickets,
    pick_safe_arena_sweep_click,
    read_arena_sweep_next_due_ms,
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
    BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    CORE_ECONOMY_ALLOWED_MODULE_IDS,
    DAILY_TASKS_ALLOWED_TASK_IDS,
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
    STAGE_AFK_ALLOWED_TASK_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
    build_single_module_loop_policy,
)
from backend.store.database import StateStore
from backend.vision.calibration import DEFAULT_CALIBRATION, DEFAULT_FORBIDDEN_CLICK_ZONES
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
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
from tests.helpers.world_radar_fixtures import _git_common_dir_fixture_root

REPO_ROOT = Path(__file__).resolve().parent.parent
ARENA_LIVE_FIXTURE_FILES: tuple[str, ...] = (
    "00_start_hud.png",
    "02_arena_main.png",
    "04_arena_with_ticket.png",
    "05a_after_sweep_500ms.png",
    "05b_after_sweep_1500ms.png",
    "07_back_clean_hud.png",
)


def _resolve_arena_live_fixture_dir() -> Path | None:
    candidates = [REPO_ROOT / "data" / "runtime-artifacts" / "fixtures" / "arena_sweep_live"]
    common_root = _git_common_dir_fixture_root()
    if common_root is not None:
        candidates.append(common_root / "arena_sweep_live")
    for candidate in candidates:
        if all((candidate / name).is_file() for name in ARENA_LIVE_FIXTURE_FILES):
            return candidate
    return None


def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, f"无法读取实机夹具图像: {path}"
    return img


def _build_arena_config(
    *,
    enabled: bool = True,
    sweep: bool = True,
    keep_tickets: int = 0,
    challenge: bool = False,
) -> dict[str, Any]:
    return {
        "battle": {
            "arena": {
                "enabled": enabled,
                "challenge": challenge,
                "sweep": sweep,
                "keepTickets": keep_tickets,
                "powerPercent": 100,
                "protectGuild": False,
                "chaseKeywords": "",
                "chaseGuilds": [],
                "challengeTime": {"start": "00:00", "end": "00:00"},
                "targetFailureLimit": 2,
                "buyTickets": {"enabled": False, "weekdays": [], "quantity": 0},
            }
        }
    }


def _create_test_account(store: StateStore, nickname: str, cfg: dict[str, Any]) -> int:
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="110服",
        server_no="110",
        account_code=f"arena-{nickname}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    return int(acc["id"])


# ---------------------------------------------------------------------------
# 确定性状态机测试驱动（支持合成帧与实机脱敏帧回放，并供 6 项契约矩阵复用）
# ---------------------------------------------------------------------------


def _attach_arena_state_machine(
    harness: ContractTestHarness,
    *,
    mode: str = "sweep_all",
    initial_tickets: int = 3,
    max_tickets: int = 10,
    frame_map: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """为离线测试束注入竞技场状态机，覆盖多票扫荡、0 票顺延、结算静默、无扫荡行、无变化、残留飘字与软抢占。"""
    store = harness.template_store
    arena_ready_bgr = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(70, 55, 45))
    arena_ready_bgr[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (50, 50, 210)  # 激活态红按钮
    arena_toast_bgr = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(65, 50, 42))
    arena_toast_bgr[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (110, 110, 110)  # 扫完 0 票禁用态灰按钮
    arena_zero_bgr = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(80, 62, 52))
    arena_zero_bgr[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (110, 110, 110)  # 0 票禁用态灰按钮
    frames: dict[str, np.ndarray] = {
        "hud": synthesize_clean_hud_frame(store),
        "arena_ready": arena_ready_bgr,
        "arena_toast": arena_toast_bgr,
        "arena_zero": arena_zero_bgr,
    }
    if frame_map:
        frames.update(frame_map)

    state: dict[str, Any] = {
        "screen": "hud",
        "tickets": int(initial_tickets),
        "max_tickets": int(max_tickets),
        "seq": 0,
        "sweeps": 0,
        "sweep_clicks": 0,
        "clicks": [],
        "raise_once": mode == "recoverable_error",
    }

    def _capture() -> CapturedFrame:
        state["seq"] += 1
        scr = state["screen"]
        bgr = frames[scr].copy()
        return CapturedFrame(
            frame_bgr=bgr,
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{scr}_{state['seq']}",
        )

    def _ocr_roi(
        _frame_bgr: np.ndarray,
        _roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **_kwargs: Any,
    ) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "hud":
            return []
        if roi_name == "arena_title":
            return [OcrLine("竞技场", 1.0, (45, 16, 285, 106))]
        if roi_name == "arena_subtitle":
            if mode == "explicit_noop":
                return [OcrLine("竞技场赛季结算中，暂未开启", 0.98, (20, 10, 360, 40))]
            return [OcrLine("每日23点59分结算排行奖励", 0.99, (45, 16, 361, 44))]
        if roi_name == "arena_tickets":
            if mode == "ocr_empty_tickets":
                return []
            if mode == "lingering_toast_empty_after_tickets" and state["sweep_clicks"] > 0:
                return []
            return [OcrLine(f"{state['tickets']}/{state['max_tickets']}", 1.0, (71, 16, 128, 41))]
        if roi_name == "arena_self_footer":
            return [OcrLine("我的排名:58 318.04万", 0.99, (32, 16, 231, 60))]
        if roi_name == "arena_opponent_btns":
            if mode == "no_sweep_row":
                return [
                    OcrLine("挑战", 1.0, (84, 116, 141, 148)),
                    OcrLine("挑战", 1.0, (84, 266, 141, 298)),
                ]
            return [
                OcrLine("挑战", 1.0, (84, 116, 141, 148)),
                OcrLine("挑战", 1.0, (84, 266, 141, 298)),
                OcrLine("扫荡", 1.0, (84, 861, 141, 893)),
            ]
        if roi_name == "arena_sweep_toast":
            if scr == "arena_toast" or mode in (
                "lingering_toast_no_decrement",
                "lingering_toast_empty_after_tickets",
            ):
                # 还原实机 Apple Vision 原始两行错序输出（05a_after_sweep_500ms_ocr.json）
                return [
                    OcrLine("10/10成", 0.96, (501, 37, 636, 86)),
                    OcrLine("扫荡成功,今日奖励次数:", 0.98, (53, 41, 491, 91)),
                    OcrLine("竞技币x150", 0.99, (256, 126, 422, 158)),
                ]
            return []
        return []

    orig_click = harness.bundle.ports.input_driver.click

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(x, 1), round(y, 1), label))
        res = orig_click(x, y, **kwargs)
        if label == "battle:arena:open_arena_panel":
            if mode == "entry_failed_hud":
                state["screen"] = "hud"
            elif state["tickets"] <= 0 or mode == "visual_grey_contradiction":
                state["screen"] = "arena_zero"
            else:
                state["screen"] = "arena_ready"
        elif label.startswith("battle:arena:sweep_"):
            state["sweep_clicks"] += 1
            if state["raise_once"]:
                state["raise_once"] = False
                raise RuntimeError("transient_arena_capture_error")
            if mode in (
                "no_change",
                "lingering_toast_no_decrement",
                "lingering_toast_empty_after_tickets",
            ):
                state["screen"] = "arena_ready"
            else:
                state["sweeps"] += 1
                state["tickets"] = max(0, state["tickets"] - 1)
                state["screen"] = "arena_toast" if state["tickets"] == 0 else "arena_ready"
        elif label.startswith("battle:arena:exit"):
            state["screen"] = "hud"
        return res

    harness.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return state


def _build_arena_harness(
    *,
    mode: str = "sweep_all",
    initial_tickets: int = 3,
    max_tickets: int = 10,
    keep_tickets: int = 0,
    now_ms: int = 1_781_600_000_000,
    account_id: int = 1,
    sink: Any | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    frame_map: Mapping[str, np.ndarray] | None = None,
    preempt_check_fn: Any = None,
) -> tuple[BattleArenaSweepTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    cfg = _build_arena_config(enabled=True, sweep=True, keep_tickets=keep_tickets)
    mod = BattleArenaModule()
    unit = mod.units[0]
    assert isinstance(unit, BattleArenaSweepTask)
    reg = ModuleRegistry((mod,))
    store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("init_hud", synthesize_clean_hud_frame(store))],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        runtime_state=runtime_state,
        sink=sink,
        account_id=account_id,
        start_wall_ms=now_ms,
        preempt_check_fn=preempt_check_fn,
    )
    st = _attach_arena_state_machine(
        harness,
        mode=mode,
        initial_tickets=initial_tickets,
        max_tickets=max_tickets,
        frame_map=frame_map,
    )
    return unit, reg, harness, st


# ---------------------------------------------------------------------------
# 1. 安全坐标（含全行高零黑名单证明）、纯 OCR 解析与 9 小时冷却计算单测
# ---------------------------------------------------------------------------


def test_arena_click_coords_and_all_row_heights_zero_forbidden_hits() -> None:
    """竞技场静态入口及任意行高扫荡安全点在抖动半径内均 0 命中 10 类付费硬黑名单。"""
    for name, pt in (
        ("challenge_bottom_tab", CHALLENGE_BOTTOM_TAB_PT),
        ("arena_drawer_entry", ARENA_DRAWER_ENTRY_PT),
        ("red_back", RED_BACK_PT),
    ):
        hit = DEFAULT_CALIBRATION.check_forbidden_click(pt[0], pt[1])
        assert hit is None, f"{name} {pt} 误命中付费黑名单: {hit}"

    # 扫描对手列表所有可能行高（y=360..1320），确认每行都能选中按钮宽度内且半径外零禁区安全点
    for y in range(360, 1321, 5):
        pt = pick_safe_arena_sweep_click(float(y))
        assert pt is not None, f"y={y} 找不到安全点击点"
        cx, cy = pt
        assert ARENA_BTN_X1 + 4 <= cx <= ARENA_BTN_X2 - 4
        r = ARENA_SWEEP_CLICK_SAFE_RADIUS_PX
        for dx, dy in ((0, 0), (-r, -r), (-r, r), (r, -r), (r, r)):
            hit = DEFAULT_CALIBRATION.check_forbidden_click(cx + dx, cy + dy)
            assert hit is None, f"y={y} 安全点 {(cx, cy)} 半径角 {(cx + dx, cy + dy)} 命中 {hit}"
            for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
                assert not zone.contains(cx + dx, cy + dy)


def test_arena_pure_parsers_and_9h_cooldown_math() -> None:
    """验证挑战券/排名/飘字解析器及 9 小时冷却与防满 10 溢出计算。"""
    assert parse_arena_tickets("1/10") == (1, 10)
    assert parse_arena_tickets("0/10") == (0, 10)
    assert parse_arena_tickets("12/10") == (12, 10)
    assert parse_arena_tickets("SRESd) 9 / 10") == (9, 10)
    assert parse_arena_tickets("") is None
    assert parse_arena_tickets("竞技场") is None

    assert parse_arena_self_rank("我的排名:58 318.04万") == "58"
    assert parse_arena_self_rank("我的排名：1") == "1"
    assert parse_arena_self_rank("") is None

    assert parse_arena_daily_reward_progress("扫荡成功,今日奖励次数: 10/10") == "10/10"
    assert parse_arena_daily_reward_progress("10/10成 扫荡成功,今日奖励次数: 竞技币x150") == "10/10"
    assert parse_arena_daily_reward_progress("扫荡成功") is None

    now_ms = 1_781_600_000_000
    # 默认扫完至 0/10：精确 9 小时
    assert compute_next_arena_sweep_due_ms(now_ms, remaining_tickets=0, max_tickets=10) == (
        now_ms + ARENA_SWEEP_INTERVAL_MS
    )
    # 留票 3 张（上限 10）：9 - 3 = 6 小时后回满至 9/10，不溢出 10/10
    assert compute_next_arena_sweep_due_ms(now_ms, remaining_tickets=3, max_tickets=10) == (
        now_ms + 6 * 3600 * 1000
    )
    # 留票 >= 9 张：保底 1 小时
    assert compute_next_arena_sweep_due_ms(now_ms, remaining_tickets=9, max_tickets=10) == (
        now_ms + 3600 * 1000
    )


def test_arena_live_button_hsv_classifier_matches_real_frames() -> None:
    """实机截图红/灰按钮 HSV 判据校验（本地 0 skipped；无夹具 CI 用合成红/灰按钮验证）。"""
    fixture_dir = _resolve_arena_live_fixture_dir()
    sweep_bbox = (ARENA_BTN_X1, 1198, ARENA_BTN_X2, 1289)
    if fixture_dir is not None:
        img_active = _load_bgr(fixture_dir / "04_arena_with_ticket.png")
        img_zero = _load_bgr(fixture_dir / "02_arena_main.png")
        img_after = _load_bgr(fixture_dir / "05a_after_sweep_500ms.png")
    else:
        img_active = np.zeros((1674, 894, 3), dtype=np.uint8)
        img_active[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (50, 50, 210)  # BGR crimson red
        img_zero = np.zeros((1674, 894, 3), dtype=np.uint8)
        img_zero[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (110, 110, 110)  # BGR neutral grey
        img_after = img_zero.copy()

    st_act, red_act, grey_act = classify_arena_sweep_button(img_active, sweep_bbox)
    assert st_act is ArenaSweepButtonState.ACTIVE_RED
    assert red_act >= 4_000 and grey_act < 8_000

    st_zero, red_zero, grey_zero = classify_arena_sweep_button(img_zero, sweep_bbox)
    assert st_zero is ArenaSweepButtonState.DISABLED_GREY
    assert red_zero < 1_000 and grey_zero >= 6_000

    st_after, _, _ = classify_arena_sweep_button(img_after, sweep_bbox)
    assert st_after is ArenaSweepButtonState.DISABLED_GREY

    # 同步校验 find_arena_sweep_buttons 忽略「挑战」行并正确提取「扫荡」行
    cands = find_arena_sweep_buttons(
        [
            OcrLine("挑战", 1.0, (84, 116, 141, 148)),
            OcrLine("扫荡", 1.0, (84, 861, 141, 893)),
        ],
        (610, 350, 845, 1320),
        img_active,
    )
    assert len(cands) == 1
    assert cands[0].visual_state is ArenaSweepButtonState.ACTIVE_RED
    assert DEFAULT_CALIBRATION.check_forbidden_click(*cands[0].click_pt) is None


# ---------------------------------------------------------------------------
# 2. ADR-0014 6 项离线契约测试矩阵（接入全局任务零遗漏回归）
# ---------------------------------------------------------------------------


def _build_arena_sweep_scenario() -> TaskContractScenario:
    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _st = _build_arena_harness(mode="sweep_all", initial_tickets=3)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_arena_sweep_next_due_ms(harness.ctx.runtime_state) is not None
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _st = _build_arena_harness(mode="explicit_noop", initial_tickets=0)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _st = _build_arena_harness(mode="no_change", initial_tickets=2)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_arena_sweep_next_due_ms(harness.ctx.runtime_state) is None
            ),
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _st = _build_arena_harness(
            mode="sweep_all",
            initial_tickets=5,
            preempt_check_fn=lambda: True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_arena_sweep_next_due_ms(harness.ctx.runtime_state) is None
            ),
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _st = _build_arena_harness(mode="sweep_all", initial_tickets=3)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=ARENA_SWEEP_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_arena_sweep_contract_matrix_6_invariants(case_id: str) -> None:
    """`battle.arena:sweep` 通过全部 6 项强制离线契约不变量。"""
    run_contract_matrix_case(_build_arena_sweep_scenario(), case_id)


# ---------------------------------------------------------------------------
# 3. 扫完所有票 / 留票线 / 0 票顺延 / 软抢占 / 防假阳性护栏 / 持久化冷却
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_arena_sweeps_all_9_tickets_persists_exact_9h_cooldown_and_projects_card(
    tmp_path: Path,
) -> None:
    """满 9 票进场连续扫完至 0/10，持久化写入精确 9 小时冷却并投影卡片与 roleCard.arenaRank。"""
    now_ms = 1_781_600_000_000
    cfg = _build_arena_config(enabled=True, sweep=True, keep_tickets=0)
    store_db = StateStore(db_path=tmp_path / "arena.db")
    account_id = _create_test_account(store_db, "竞技场扫荡号", cfg)
    sink = EngineSink(store_db)

    unit, reg, harness, state = _build_arena_harness(
        mode="sweep_all",
        initial_tickets=9,
        max_tickets=10,
        keep_tickets=0,
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.made_progress is True
    assert out.persistent_schedule is True
    end_ms = harness.bundle.clock.now_ms()
    assert out.wake_at_ms is not None
    assert now_ms + ARENA_SWEEP_INTERVAL_MS <= out.wake_at_ms <= end_ms + ARENA_SWEEP_INTERVAL_MS
    assert state["sweeps"] == 9
    assert state["tickets"] == 0

    mod_out = harness.ctx.get_module_output(ARENA_MODULE_ID)
    assert isinstance(mod_out, ArenaSweepResult)
    assert mod_out.sweeps_done == 9
    assert mod_out.tickets_before == 9
    assert mod_out.tickets_after == 0
    assert mod_out.rank_text == "58"
    assert mod_out.daily_reward_progress == "10/10"
    assert mod_out.next_due_at_ms == out.wake_at_ms

    # 验证冷却已持久化至 SQLite（跨重启恢复）
    persisted = store_db.get_module_cooldowns(account_id, ARENA_MODULE_ID)
    assert persisted[ARENA_SWEEP_COOLDOWN_KEY] == out.wake_at_ms

    # 冷却未到期 -> WAITING_SCHEDULE；到期后 -> RUNNABLE
    elig_waiting = unit.evaluate_eligibility(
        EligibilityView(
            account_id=account_id,
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            daily_ledger={},
            runtime_state={"cooldowns": {ARENA_SWEEP_COOLDOWN_FULL_KEY: out.wake_at_ms}},
            day_key="2026-12-20",
            now_ms=now_ms + 3600 * 1000,
        )
    )
    assert elig_waiting.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_waiting.wake_at_ms == out.wake_at_ms

    elig_due = unit.evaluate_eligibility(
        EligibilityView(
            account_id=account_id,
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            daily_ledger={},
            runtime_state={"cooldowns": {ARENA_SWEEP_COOLDOWN_FULL_KEY: out.wake_at_ms}},
            day_key="2026-12-20",
            now_ms=out.wake_at_ms,
        )
    )
    assert elig_due.status is TaskEligibilityStatus.RUNNABLE

    # 卡片与 roleCard.arenaRank 投影校验
    assembler = CardAssembler(reg)
    cycle_ctx = CycleContext(
        account_id=account_id,
        epoch="arena-card-check",
        sink=sink,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        daily_ledger={},
        runtime_state=dict(harness.ctx.runtime_state),
        day_key="2026-12-20",
        ports=harness.bundle.ports,
        fact_store=harness.fact_store,
    )
    cycle_ctx.set_module_output(ARENA_MODULE_ID, mod_out)
    cards = assembler.assemble_cards(cycle_ctx)
    assert ARENA_CARD_NAME in cards
    assert "9 次" in cards[ARENA_CARD_NAME]["latest"]["title"]
    role_card = assembler.build_role_card(cycle_ctx, account_row={"serverName": "110服"})
    assert role_card["arenaRank"] == 58


@pytest.mark.asyncio
async def test_arena_zero_tickets_and_keep_tickets_behavior() -> None:
    """0 票进场零点击顺延 9 小时；配置留票线时停在留票线并按防满 10 溢出计算冷却。"""
    now_ms = 1_781_600_000_000
    u0, _r0, h0, st0 = _build_arena_harness(mode="sweep_all", initial_tickets=0, now_ms=now_ms)
    rep0 = await h0.runner.run_task_unit(u0, h0.ctx)
    assert rep0.pipeline_report is not None
    out0 = rep0.pipeline_report.outcome
    assert out0.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out0.made_progress is False
    assert out0.wake_at_ms is not None
    assert (
        now_ms + ARENA_SWEEP_INTERVAL_MS
        <= out0.wake_at_ms
        <= h0.bundle.clock.now_ms() + ARENA_SWEEP_INTERVAL_MS
    )
    assert st0["sweeps"] == 0
    assert not any(lbl.startswith("battle:arena:sweep_") for _, _, lbl in st0["clicks"])

    # keepTickets=2，5 票进场扫 3 次剩 2 票，冷却 10 - 1 - 2 = 7 小时
    u2, _r2, h2, st2 = _build_arena_harness(
        mode="sweep_all", initial_tickets=5, keep_tickets=2, now_ms=now_ms
    )
    rep2 = await h2.runner.run_task_unit(u2, h2.ctx)
    assert rep2.pipeline_report is not None
    out2 = rep2.pipeline_report.outcome
    assert out2.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out2.made_progress is True
    assert st2["sweeps"] == 3
    assert st2["tickets"] == 2
    assert out2.wake_at_ms is not None
    assert (
        now_ms + 7 * 3600 * 1000
        <= out2.wake_at_ms
        <= h2.bundle.clock.now_ms() + 7 * 3600 * 1000
    )


@pytest.mark.asyncio
async def test_arena_anti_false_positive_guards_never_write_cooldown() -> None:
    """票数 OCR 空读、无扫荡行、实机灰按钮矛盾、进场失败均严禁写入 9 小时冷却或误点挑战。"""
    # 1. 票数 OCR 空读 -> DEGRADED，无冷却
    u1, _r1, h1, st1 = _build_arena_harness(mode="ocr_empty_tickets", initial_tickets=3)
    rep1 = await h1.runner.run_task_unit(u1, h1.ctx)
    assert rep1.pipeline_report is not None
    assert rep1.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_arena_sweep_next_due_ms(h1.ctx.runtime_state) is None
    assert st1["sweeps"] == 0

    # 2. 列表中仅见「挑战」无「扫荡」行 -> DEGRADED，严禁点挑战，无冷却
    u2, _r2, h2, st2 = _build_arena_harness(mode="no_sweep_row", initial_tickets=3)
    rep2 = await h2.runner.run_task_unit(u2, h2.ctx)
    assert rep2.pipeline_report is not None
    assert rep2.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_arena_sweep_next_due_ms(h2.ctx.runtime_state) is None
    assert st2["sweeps"] == 0

    # 3. 视觉灰按钮与 OCR 余票 1/10 矛盾 -> DEGRADED，0 点击扫荡，无冷却
    grey_frame = synthesize_non_hud_frame(VisionTemplateStore(), with_red_back=True)
    grey_frame[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (110, 110, 110)
    u3, _r3, h3, st3 = _build_arena_harness(
        mode="visual_grey_contradiction",
        initial_tickets=1,
        frame_map={"arena_zero": grey_frame},
    )
    rep3 = await h3.runner.run_task_unit(u3, h3.ctx)
    assert rep3.pipeline_report is not None
    assert rep3.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_arena_sweep_next_due_ms(h3.ctx.runtime_state) is None
    assert st3["sweeps"] == 0

    # 4. 按钮视觉为 UNKNOWN 态（例如弹窗遮挡/蓝色未知元素落入 ROI）-> 严格拒绝盲点，DEGRADED 且无冷却
    unknown_frame = synthesize_non_hud_frame(VisionTemplateStore(), with_red_back=True)
    unknown_frame[1198:1289, ARENA_BTN_X1:ARENA_BTN_X2] = (200, 120, 30)  # 蓝色未知遮挡
    u_unk, _r_unk, h_unk, st_unk = _build_arena_harness(
        mode="sweep_all",
        initial_tickets=2,
        frame_map={"arena_ready": unknown_frame},
    )
    rep_unk = await h_unk.runner.run_task_unit(u_unk, h_unk.ctx)
    assert rep_unk.pipeline_report is not None
    assert rep_unk.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_arena_sweep_next_due_ms(h_unk.ctx.runtime_state) is None
    assert st_unk["sweep_clicks"] == 0

    # 5. 上一票残留飘字存在但本次票数未递减 -> 严禁假阳性计步或写入 9 小时冷却
    u_lt1, _r_lt1, h_lt1, _st_lt1 = _build_arena_harness(
        mode="lingering_toast_no_decrement",
        initial_tickets=2,
    )
    rep_lt1 = await h_lt1.runner.run_task_unit(u_lt1, h_lt1.ctx)
    assert rep_lt1.pipeline_report is not None
    assert rep_lt1.pipeline_report.outcome.made_progress is False
    assert read_arena_sweep_next_due_ms(h_lt1.ctx.runtime_state) is None

    # 6. 上一票残留飘字存在且本次票数 OCR 空读（按钮仍红未转灰）-> 严禁凭飘字自减并误写 9 小时冷却
    u_lt2, _r_lt2, h_lt2, _st_lt2 = _build_arena_harness(
        mode="lingering_toast_empty_after_tickets",
        initial_tickets=1,
    )
    rep_lt2 = await h_lt2.runner.run_task_unit(u_lt2, h_lt2.ctx)
    assert rep_lt2.pipeline_report is not None
    assert rep_lt2.pipeline_report.outcome.made_progress is False
    assert read_arena_sweep_next_due_ms(h_lt2.ctx.runtime_state) is None

    # 7. 进场仍停主界面 -> 进场验真失败，不写冷却
    u4, _r4, h4, _st4 = _build_arena_harness(mode="entry_failed_hud", initial_tickets=3)
    rep4 = await h4.runner.run_task_unit(u4, h4.ctx)
    assert rep4.pipeline_report is not None
    assert rep4.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_arena_sweep_next_due_ms(h4.ctx.runtime_state) is None


def test_arena_eligibility_requires_both_enabled_and_sweep_switches() -> None:
    """`battle.arena:sweep` 严格要求 `battle.arena.enabled && battle.arena.sweep` 同时开启。"""
    unit = BattleArenaSweepTask()
    for en, sw, expected in (
        (False, False, TaskEligibilityStatus.DISABLED),
        (True, False, TaskEligibilityStatus.DISABLED),
        (False, True, TaskEligibilityStatus.DISABLED),
        (True, True, TaskEligibilityStatus.RUNNABLE),
    ):
        cfg = _build_arena_config(enabled=en, sweep=sw)
        elig = unit.evaluate_eligibility(
            EligibilityView(
                account_id=1,
                desired_config=cfg,
                projection=project_scheduling_config(cfg),
                daily_ledger={},
                runtime_state={},
                day_key="2026-12-20",
                now_ms=1_781_600_000_000,
            )
        )
        assert elig.status is expected


# ---------------------------------------------------------------------------
# 4. 控制台默认白名单、能力投影与单模块独立循环唤醒 min(...) 集成
# ---------------------------------------------------------------------------


def test_app_default_single_module_policy_includes_arena_and_capability_partial(
    tmp_path: Path,
) -> None:
    """默认 `create_app()` 放行 `battle.arena` 且 `build_default_module_registry()` 能力投影为 `partial`。"""
    app = create_app(db_path=tmp_path / "arena_app.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.allowed_module_ids == (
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
    )
    assert policy.allowed_task_ids == (
        *STAGE_AFK_ALLOWED_TASK_IDS,
        *DAILY_TASKS_ALLOWED_TASK_IDS,
        *BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    )
    assert policy.is_task_allowed(ARENA_MODULE_ID, ARENA_SWEEP_TASK_ID) is True

    caps = build_default_module_registry().derive_capabilities()
    assert caps[ARENA_MODULE_ID] == "partial"


def test_arena_sweep_wakeup_candidate_integrated_with_min_and_isolated() -> None:
    """`arena_sweep_due` 参与最短唤醒 `min(...)` 计算；关闭开关时不参与唤醒。"""
    now_ms = 1_781_600_000_000
    arena_due = now_ms + 90_000
    factory_due = now_ms + 600_000
    arena_mod = BattleArenaModule()

    rt_state = {"cooldowns": {ARENA_SWEEP_COOLDOWN_FULL_KEY: arena_due}}
    cand_on = arena_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state=rt_state,
            desired_config=_build_arena_config(enabled=True, sweep=True),
        )
    )
    assert cand_on is not None and cand_on.wake_at_ms == arena_due
    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=factory_due, source="factory_shortest"),
            cand_on,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == arena_due
    assert winner.source == "arena_sweep_due"

    assert (
        arena_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_arena_config(enabled=False, sweep=True),
            )
        )
        is None
    )
    assert (
        arena_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_arena_config(enabled=True, sweep=False),
            )
        )
        is None
    )


def test_real_engine_arena_wakeup_respects_policy_paused_and_degraded(tmp_path: Path) -> None:
    """`RealExecutionEngine` 统一唤醒汇聚遵守策略白名单、任务暂停与任务降级。"""
    cfg_on = _build_arena_config(enabled=True, sweep=True)
    store_db = StateStore(db_path=tmp_path / "arena_wake.db")
    account_id = _create_test_account(store_db, "竞技场唤醒号", cfg_on)
    now_ms = 1_781_600_000_000
    arena_due = now_ms + 120_000

    sink = EngineSink(store_db)
    eng_allowed = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_arena=True),
    )
    ctx_on = CycleContext(
        account_id=account_id,
        epoch="test-arena-wake-on",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state={"cooldowns": {ARENA_SWEEP_COOLDOWN_FULL_KEY: arena_due}},
        day_key="2026-12-20",
        fact_store=FactStore(),
    )

    class _FakeDegradation:
        def __init__(self, degraded: bool = False) -> None:
            self._degraded = degraded

        def is_task_degraded(self, task_id: str) -> bool:
            return self._degraded and task_id == ARENA_SWEEP_TASK_ID

    class _FakeSafety:
        def __init__(self, degraded: bool = False) -> None:
            self.degradation = _FakeDegradation(degraded)

    class _FakeSession:
        def __init__(self, ctx: CycleContext, degraded: bool = False) -> None:
            self.modular_ctx = ctx
            self.desired_config = ctx.desired_config
            self.safety = _FakeSafety(degraded)

    def _collect_arena_wake(eng: RealExecutionEngine, sess: Any) -> int | None:
        cands = [
            c
            for c in eng._collect_registered_module_wakeups(
                sess, now_ms=now_ms, independent_module_loops=True
            )
            if c.task_id == ARENA_SWEEP_TASK_ID
        ]
        winner = select_earliest_wakeup(cands)
        return winner.wake_at_ms if winner is not None else None

    assert _collect_arena_wake(eng_allowed, _FakeSession(ctx_on)) == arena_due

    ctx_paused = CycleContext(
        account_id=account_id,
        epoch="test-arena-wake-paused",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state={
            "cooldowns": {ARENA_SWEEP_COOLDOWN_FULL_KEY: arena_due},
            "pausedTasks": [ARENA_SWEEP_TASK_ID],
        },
        day_key="2026-12-20",
        fact_store=FactStore(),
    )
    assert _collect_arena_wake(eng_allowed, _FakeSession(ctx_paused)) is None
    assert _collect_arena_wake(eng_allowed, _FakeSession(ctx_on, degraded=True)) is None

    eng_excluded = RealExecutionEngine(
        sink=EngineSink(store_db),
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_arena=False),
    )
    assert _collect_arena_wake(eng_excluded, _FakeSession(ctx_on)) is None


# ---------------------------------------------------------------------------
# 5. 实机脱敏夹具离线回放（本地 0 skipped；无夹具 CI 回退至合成帧保持 0 skipped）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_arena_sweep_live_fixture_replay_1_to_0_and_0_ticket_deferral() -> None:
    """使用实机脱敏截图序列（`arena_sweep_live`）回放 1/10 -> 0/10 扫荡与 0/10 零点击顺延全链路。"""
    fixture_dir = _resolve_arena_live_fixture_dir()
    frame_map: dict[str, np.ndarray] | None = None
    if fixture_dir is not None:
        frame_map = {
            "hud": _load_bgr(fixture_dir / "07_back_clean_hud.png"),
            "arena_ready": _load_bgr(fixture_dir / "04_arena_with_ticket.png"),
            "arena_toast": _load_bgr(fixture_dir / "05a_after_sweep_500ms.png"),
            "arena_zero": _load_bgr(fixture_dir / "02_arena_main.png"),
        }

    policy = build_single_module_loop_policy(extra_allowed_module_ids=ARENA_ALLOWED_MODULE_IDS)
    assert policy.is_task_allowed(ARENA_MODULE_ID, ARENA_SWEEP_TASK_ID) is True

    # 回放 1：1/10 红按钮 -> 扫荡成功飘字 + 0/10 灰按钮 -> 精确 9 小时冷却 -> 回干净主界面
    now_ms = 1_781_600_000_000
    u1, reg1, h1, st1 = _build_arena_harness(
        mode="sweep_all",
        initial_tickets=1,
        max_tickets=10,
        now_ms=now_ms,
        frame_map=frame_map,
    )
    rep1 = await h1.runner.run_task_unit(u1, h1.ctx)
    assert rep1.pipeline_report is not None
    out1 = rep1.pipeline_report.outcome
    assert out1.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out1.made_progress is True
    assert out1.wake_at_ms is not None
    assert (
        now_ms + ARENA_SWEEP_INTERVAL_MS
        <= out1.wake_at_ms
        <= h1.bundle.clock.now_ms() + ARENA_SWEEP_INTERVAL_MS
    )
    assert st1["sweeps"] == 1
    assert st1["tickets"] == 0
    mod_out1 = h1.ctx.get_module_output(ARENA_MODULE_ID)
    assert isinstance(mod_out1, ArenaSweepResult)
    assert mod_out1.sweeps_done == 1
    assert mod_out1.tickets_before == 1
    assert mod_out1.tickets_after == 0
    assert mod_out1.rank_text == "58"
    assert mod_out1.daily_reward_progress == "10/10"

    # 验证单模块独立循环 TaskScheduler 下：冷却期内零点击入 WAITING_SCHEDULE
    sched = TaskScheduler(registry=reg1, cycle_loop_policy=policy)
    cfg_on = _build_arena_config(enabled=True, sweep=True)
    cycle_ctx = CycleContext(
        account_id=2,
        epoch="arena-replay-cooldown",
        sink=None,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state=dict(h1.ctx.runtime_state),
        day_key="2026-12-20",
        ports=h1.bundle.ports,
        fact_store=h1.fact_store,
    )
    await sched.hydrate(cycle_ctx)
    await sched.refresh_eligibility(cycle_ctx)
    assert sched.earliest_any_schedule_wake_ms(now_ms=h1.bundle.clock.now_ms()) == out1.wake_at_ms

    # 回放 2：0/10 灰按钮实机帧 -> 0 点击扫荡直接顺延 9 小时冷却
    u2, _r2, h2, st2 = _build_arena_harness(
        mode="sweep_all",
        initial_tickets=0,
        max_tickets=10,
        now_ms=now_ms,
        frame_map=frame_map,
    )
    rep2 = await h2.runner.run_task_unit(u2, h2.ctx)
    assert rep2.pipeline_report is not None
    out2 = rep2.pipeline_report.outcome
    assert out2.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out2.made_progress is False
    assert out2.wake_at_ms is not None
    assert (
        now_ms + ARENA_SWEEP_INTERVAL_MS
        <= out2.wake_at_ms
        <= h2.bundle.clock.now_ms() + ARENA_SWEEP_INTERVAL_MS
    )
    assert st2["sweeps"] == 0
