"""跨服积分赛挂机奖励（`battle.league:hangup_reward`）5h±20% 自动领取与单模块独立循环接入回归测试（Issue #199 / ADR-0025）。"""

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
from backend.engine.modules.battle.league import (
    LEAGUE_CARD_NAME,
    LEAGUE_CONGRATS_DISMISS_PT,
    LEAGUE_DRAWER_ENTRY_PT,
    LEAGUE_FIVE_HOUR_BASE_MS,
    LEAGUE_FIVE_HOUR_JITTER_RATIO,
    LEAGUE_HANGUP_CHEST_PT,
    LEAGUE_HANGUP_COOLDOWN_FULL_KEY,
    LEAGUE_HANGUP_COOLDOWN_KEY,
    LEAGUE_HANGUP_TASK_ID,
    LEAGUE_MODULE_ID,
    LEAGUE_TOOLTIP_DISMISS_PT,
    BattleLeagueHangupRewardTask,
    BattleLeagueModule,
    LeagueHangupResult,
    parse_league_accumulated,
    parse_league_coin_balance,
    parse_league_dan,
    parse_league_hourly_rate,
    parse_league_self_rank_and_score,
    read_league_hangup_next_due_ms,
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
from backend.vision.calibration import DEFAULT_CALIBRATION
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
LEAGUE_LIVE_FIXTURE_FILES: tuple[str, ...] = (
    "00_start_hud.png",
    "02_league_main.png",
    "03b_after_click_box_950ms.png",
    "04_after_dismiss_tooltip.png",
    "06_league_after_1400.png",
    "07_after_claim_click.png",
    "08_league_after_claim_zero.png",
    "09_return_hud.png",
)


def _resolve_league_live_fixture_dir() -> Path | None:
    candidates = [REPO_ROOT / "data" / "runtime-artifacts" / "fixtures" / "league_hangup_live"]
    common_root = _git_common_dir_fixture_root()
    if common_root is not None:
        candidates.append(common_root / "league_hangup_live")
    for candidate in candidates:
        if all((candidate / name).is_file() for name in LEAGUE_LIVE_FIXTURE_FILES):
            return candidate
    return None


def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, f"无法读取实机夹具图像: {path}"
    return img


def _build_league_config(*, enabled: bool = True, hangup_reward: bool = True) -> dict[str, Any]:
    return {
        "battle": {
            "league": {
                "enabled": enabled,
                "challenge": False,
                "hangupReward": hangup_reward,
                "danReward": True,
                "passReward": True,
                "keepTickets": 0,
            }
        }
    }


def _create_test_account(store: StateStore, nickname: str, cfg: dict[str, Any]) -> int:
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="110服",
        server_no="110",
        account_code=f"league-{nickname}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    return int(acc["id"])


# ---------------------------------------------------------------------------
# 确定性状态机测试驱动（支持合成帧与实机脱敏帧回放，并供 6 项契约矩阵复用）
# ---------------------------------------------------------------------------


def _attach_league_state_machine(
    harness: ContractTestHarness,
    *,
    mode: str,
    frame_map: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """为离线测试束注入跨服积分赛交互状态机，覆盖领奖、0 收益顺延、规则浮层、进场失败与无变化。"""
    store = harness.template_store
    frames: dict[str, np.ndarray] = {
        "hud": synthesize_clean_hud_frame(store),
        "league_ready": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(80, 60, 45)),
        "congrats": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 25, 25)),
        "league_zero": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(92, 72, 56)),
        "tooltip": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(125, 125, 135)),
    }
    if frame_map:
        frames.update(frame_map)

    state: dict[str, Any] = {
        "screen": "hud",
        "seq": 0,
        "clicks": [],
        "claimed": False,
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
        if scr == "congrats":
            if roi_name in ("league_claim_overlay", "league_withdraw_overlay"):
                return [
                    OcrLine("燕喜获谈", 0.5, (173, 33, 544, 138)),
                    OcrLine("-502", 1.0, (350, 399, 422, 433)),
                    OcrLine("积分币", 1.0, (305, 460, 387, 490)),
                    OcrLine("点击空白区域关闭", 1.0, (236, 1300, 454, 1329)),
                ]
            return []
        if scr == "tooltip":
            if roi_name in ("league_claim_overlay", "league_withdraw_overlay"):
                return [
                    OcrLine("【奖励规则】", 1.0, (137, 420, 293, 458)),
                    OcrLine("1.积分币奖励每小时结算一次", 1.0, (122, 455, 762, 502)),
                    OcrLine("2.积分币收益需要手动领取", 1.0, (120, 534, 762, 572)),
                ]
            return []
        if roi_name == "league_title":
            return [OcrLine("跨服积分赛", 1.0, (60, 20, 340, 80))]
        if roi_name == "league_banner":
            if mode == "explicit_noop":
                return [
                    OcrLine(
                        "本组段位: 咸鱼 收益速率: 502/小时 暂无可领",
                        0.95,
                        (10, 10, 520, 160),
                    )
                ]
            if mode == "zero_accumulated" or scr == "league_zero":
                return [
                    OcrLine(
                        "咸鱼 本组段位: 收益速率: 502/小时 0/15000 累积收益:",
                        0.95,
                        (10, 10, 580, 180),
                    )
                ]
            if mode == "rule_tooltip":
                return [
                    OcrLine(
                        "本组段位: 咸鱼 收益速率: 502/小时",
                        0.92,
                        (10, 10, 480, 160),
                    )
                ]
            return [
                OcrLine(
                    "咸鱼 本组段位: 保持当前排名至结算将进入对虾段位 收益速率: 502/小时 502/15000 累积收益:1",
                    0.95,
                    (10, 10, 580, 180),
                )
            ]
        if roi_name in ("league_coins", "league_coins_after"):
            return [OcrLine("68750" if state["claimed"] else "68248", 1.0, (10, 10, 110, 40))]
        if roi_name == "league_self_footer":
            return [OcrLine("我的排名:10 积分 开始匹配 1255 ,486.15万", 0.95, (10, 10, 420, 90))]
        if roi_name == "league_accumulated_after":
            if state["claimed"]:
                return [OcrLine("0/15000 累积收益:", 1.0, (10, 10, 240, 50))]
            return [OcrLine("502/15000 累积收益:1", 1.0, (10, 10, 240, 50))]
        return []

    orig_click = harness.bundle.ports.input_driver.click

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(x, 1), round(y, 1), label))
        res = orig_click(x, y, **kwargs)
        if label == "battle:league:open_league_panel":
            if mode == "entry_failed_hud":
                state["screen"] = "hud"
            elif mode == "zero_accumulated":
                state["screen"] = "league_zero"
            else:
                state["screen"] = "league_ready"
        elif label == "battle:league:claim_hangup_chest":
            if state["raise_once"]:
                state["raise_once"] = False
                raise RuntimeError("transient_ocr_capture_error")
            if mode == "rule_tooltip":
                state["screen"] = "tooltip"
            elif mode == "no_change":
                state["screen"] = "league_ready"
            else:
                state["claimed"] = True
                state["screen"] = "congrats"
        elif label.startswith("battle:league:dismiss_congrats") or label.startswith(
            "battle:league:withdraw_congrats_"
        ):
            state["screen"] = "league_zero"
        elif label == "battle:league:dismiss_rule_tooltip" or label.startswith(
            "battle:league:withdraw_tooltip_"
        ):
            state["screen"] = "league_zero"
        elif label.startswith("battle:league:exit"):
            state["screen"] = "hud"
        return res

    harness.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return state


def _build_league_harness(
    *,
    mode: str = "claim_success",
    now_ms: int = 1_781_500_000_000,
    account_id: int = 1,
    sink: Any | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    frame_map: Mapping[str, np.ndarray] | None = None,
) -> tuple[BattleLeagueHangupRewardTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    cfg = _build_league_config(enabled=True, hangup_reward=True)
    mod = BattleLeagueModule()
    unit = mod.units[0]
    assert isinstance(unit, BattleLeagueHangupRewardTask)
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
    )
    st = _attach_league_state_machine(harness, mode=mode, frame_map=frame_map)
    return unit, reg, harness, st


# ---------------------------------------------------------------------------
# 1. 安全坐标与纯 OCR 解析器单测
# ---------------------------------------------------------------------------


def test_league_click_coords_zero_forbidden_hits() -> None:
    """跨服积分赛全部交互点必须 0 命中 10 类付费硬黑名单。"""
    for name, pt in (
        ("challenge_bottom_tab", CHALLENGE_BOTTOM_TAB_PT),
        ("league_drawer_entry", LEAGUE_DRAWER_ENTRY_PT),
        ("league_hangup_chest", LEAGUE_HANGUP_CHEST_PT),
        ("league_tooltip_dismiss", LEAGUE_TOOLTIP_DISMISS_PT),
        ("league_congrats_dismiss", LEAGUE_CONGRATS_DISMISS_PT),
        ("red_back", RED_BACK_PT),
    ):
        hit = DEFAULT_CALIBRATION.check_forbidden_click(pt[0], pt[1])
        assert hit is None, f"{name} {pt} 误命中付费黑名单: {hit}"


def test_league_pure_ocr_parsers_match_live_transcripts() -> None:
    """验证纯 OCR 解析函数对实机 Apple Vision 原始输出与边界噪声的鲁棒性。"""
    live_banner_ready = "咸鱼 本组段位: 保持当前排名至结算将进入对虾段位 收益速率: 502/小时 502/15000 累积收益:1"
    assert parse_league_accumulated(live_banner_ready) == (502, 15000)
    assert parse_league_hourly_rate(live_banner_ready) == 502
    assert parse_league_dan(live_banner_ready) == "咸鱼"

    live_banner_zero = "咸鱼 本组段位: 收益速率: 502/小时 0/15000 累积收益:"
    assert parse_league_accumulated(live_banner_zero) == (0, 15000)
    assert parse_league_dan(live_banner_zero) == "咸鱼"

    assert parse_league_dan("本组段位: 对虾 收益速率: 600/小时") == "对虾"

    # 仅存在挑战券 0/10 时严禁误识别为累积收益
    assert parse_league_accumulated("0/10 跨服积分赛") is None
    assert parse_league_accumulated("累积收益: 1,250 / 15,000") == (1250, 15000)

    assert parse_league_coin_balance("68248") == 68248
    assert parse_league_coin_balance("68,750") == 68750
    assert parse_league_coin_balance("") is None

    rank_t, score_t = parse_league_self_rank_and_score("我的排名:10 积分 开始匹配 1255 ,486.15万")
    assert rank_t == "10"
    assert score_t == "1255"

    rank_t2, score_t2 = parse_league_self_rank_and_score("我的排名：3 积分：1980")
    assert rank_t2 == "3"
    assert score_t2 == "1980"


# ---------------------------------------------------------------------------
# 2. ADR-0014 6 项离线契约测试矩阵（接入全局 27 任务零遗漏回归）
# ---------------------------------------------------------------------------


def _build_league_hangup_scenario() -> TaskContractScenario:
    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _st = _build_league_harness(mode="claim_success")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_league_hangup_next_due_ms(harness.ctx.runtime_state) is not None
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _st = _build_league_harness(mode="explicit_noop")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _st = _build_league_harness(mode="no_change")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_league_hangup_next_due_ms(harness.ctx.runtime_state) is None
            ),
        )

    def _recovery() -> ContractCaseSetup:
        unit, reg, h, _st = _build_league_harness(mode="recoverable_error")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _st = _build_league_harness(mode="claim_success")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=LEAGUE_HANGUP_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_recovery,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_league_hangup_6_item_contract_matrix(case_id: str) -> None:
    """`battle.league:hangup_reward` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    scenario = _build_league_hangup_scenario()
    run_contract_matrix_case(scenario, case_id)


# ---------------------------------------------------------------------------
# 3. 注册表、默认单模块独立循环白名单与开关/冷却门控
# ---------------------------------------------------------------------------


def test_app_default_single_module_policy_allows_battle_league_and_marks_partial(
    tmp_path: Path,
) -> None:
    """控制台默认单模块独立循环放行 `battle.league`，能力投影标记 `partial`，纯净策略不夹带。"""
    app = create_app(db_path=tmp_path / "app_league.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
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
    assert policy.is_task_allowed(LEAGUE_MODULE_ID, LEAGUE_HANGUP_TASK_ID) is True

    reg = build_default_module_registry()
    assert LEAGUE_MODULE_ID in reg
    assert real_eng.get_capabilities()[LEAGUE_MODULE_ID] == "partial"

    pure_cfg = RealSchedulerConfig.for_single_module_loop()
    assert pure_cfg.cycle_loop_policy is not None
    assert pure_cfg.cycle_loop_policy.allowed_module_ids == CORE_ECONOMY_ALLOWED_MODULE_IDS
    assert LEAGUE_MODULE_ID not in pure_cfg.cycle_loop_policy.allowed_module_ids


@pytest.mark.parametrize(
    ("enabled", "hangup_reward", "expected_status"),
    [
        (False, True, TaskEligibilityStatus.DISABLED),
        (True, False, TaskEligibilityStatus.DISABLED),
        (True, True, TaskEligibilityStatus.RUNNABLE),
    ],
)
def test_league_hangup_eligibility_respects_config_toggles(
    enabled: bool,
    hangup_reward: bool,
    expected_status: TaskEligibilityStatus,
) -> None:
    """仅在 `battle.league.enabled && battle.league.hangupReward` 双开时可运行。"""
    task = BattleLeagueHangupRewardTask()
    now_ms = 1_781_500_000_000
    cfg = _build_league_config(enabled=enabled, hangup_reward=hangup_reward)
    view = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=now_ms,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
    )
    elig = task.evaluate_eligibility(view)
    assert elig.status is expected_status


def test_league_hangup_eligibility_waits_while_cooldown_active() -> None:
    """持久化冷却未到期时零点击返回 `WAITING_SCHEDULE(persistent=True)`。"""
    task = BattleLeagueHangupRewardTask()
    now_ms = 1_781_500_000_000
    due_ms = now_ms + 4 * 3600 * 1000
    cfg = _build_league_config(enabled=True, hangup_reward=True)
    rt_state = {"cooldowns": {LEAGUE_HANGUP_COOLDOWN_FULL_KEY: due_ms}}
    view = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=now_ms,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        runtime_state=rt_state,
    )
    elig = task.evaluate_eligibility(view)
    assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig.wake_at_ms == due_ms
    assert elig.persistent_schedule is True
    assert read_league_hangup_next_due_ms(rt_state) == due_ms

    # 同冷却键在扁平/嵌套双源存在旧值滞留时必须取最新值 max，避免误判提前到期
    stale_rt = {
        "cooldowns": {LEAGUE_HANGUP_COOLDOWN_FULL_KEY: now_ms - 1000},
        "moduleCooldowns": {LEAGUE_MODULE_ID: {LEAGUE_HANGUP_COOLDOWN_KEY: due_ms}},
    }
    assert read_league_hangup_next_due_ms(stale_rt) == due_ms
    cand_stale = task.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, runtime_state=stale_rt, desired_config=cfg)
    )
    assert cand_stale is not None and cand_stale.wake_at_ms == due_ms


# ---------------------------------------------------------------------------
# 4. 完整闭环测试：SQLite 持久化 / 0 收益顺延 / 规则浮层 / 进场失败与无变化
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_league_hangup_claim_success_persists_5h_cooldown_and_updates_card_and_role_card(
    tmp_path: Path,
) -> None:
    """`累积收益: 502/15000` -> 点击蓝箱 -> 恭喜获得 -> 0/15000 & 68750 -> SQLite 持久化 5h±20% 冷却。"""
    cfg = _build_league_config(enabled=True, hangup_reward=True)
    store_db = StateStore(db_path=tmp_path / "league_claim.db")
    account_id = _create_test_account(store_db, "积分赛测试号", cfg)
    sink = EngineSink(store_db)
    now_ms = 1_781_500_000_000

    unit, reg, harness, state = _build_league_harness(
        mode="claim_success",
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )

    run_res = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = run_res.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert outcome.persistent_schedule is True
    assert outcome.wake_at_ms is not None
    min_due = now_ms + int(round(LEAGUE_FIVE_HOUR_BASE_MS * (1.0 - LEAGUE_FIVE_HOUR_JITTER_RATIO)))
    max_due = harness.bundle.clock.now_ms() + int(
        round(LEAGUE_FIVE_HOUR_BASE_MS * (1.0 + LEAGUE_FIVE_HOUR_JITTER_RATIO))
    )
    assert min_due <= outcome.wake_at_ms <= max_due

    # SQLite 重启持久化校验
    persisted = store_db.get_module_cooldowns(account_id, LEAGUE_MODULE_ID)
    assert persisted[LEAGUE_HANGUP_COOLDOWN_KEY] == outcome.wake_at_ms
    persisted_rt = store_db.get_real_engine_runtime_state(account_id)
    assert persisted_rt["cooldowns"][LEAGUE_HANGUP_COOLDOWN_FULL_KEY] == outcome.wake_at_ms

    # 点击序列校验：绝不触碰开始匹配/商店/战令等任何高危或无关按钮
    labels = [lbl for _, _, lbl in state["clicks"]]
    assert labels == [
        "battle:league:open_challenge_drawer",
        "battle:league:open_league_panel",
        "battle:league:claim_hangup_chest",
        "battle:league:dismiss_congrats",
        "battle:league:exit",
    ]

    # 模块输出、积分赛卡片与角色概览回填校验
    out = harness.ctx.get_module_output(LEAGUE_MODULE_ID)
    assert isinstance(out, LeagueHangupResult)
    assert out.claimed is True
    assert out.claimed_amount == 502
    assert out.dan_text == "咸鱼"
    assert out.rank_text == "10"
    assert out.score_text == "1255"

    mod = reg.get(LEAGUE_MODULE_ID)
    assert isinstance(mod, BattleLeagueModule)
    cycle_ctx = CycleContext(
        account_id=account_id,
        epoch="test-league-card",
        sink=sink,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        daily_ledger={},
        runtime_state=dict(harness.ctx.runtime_state),
        day_key="2026-12-20",
        fact_store=harness.fact_store,
    )
    cycle_ctx.set_module_output(LEAGUE_MODULE_ID, out)
    card = mod.build_card(cycle_ctx)
    assert card is not None
    assert card.card_name == LEAGUE_CARD_NAME
    assert "+502" in card.latest["title"]
    kv_by_label = {item["label"]: item["value"] for item in card.kv_list}
    assert kv_by_label["累积收益"] == "0/15000"
    assert kv_by_label["收益速率"] == "502/小时"

    # verified_noop（no_reward_available）渲染为 info 而非 warning
    cycle_ctx.set_module_output(
        LEAGUE_MODULE_ID,
        LeagueHangupResult(
            enabled=True,
            claimed=False,
            accumulated_before=0,
            accumulated_cap=15000,
            hourly_rate=502,
            dan_text="咸鱼",
            skipped_reason="no_reward_available",
        ),
    )
    noop_card = mod.build_card(cycle_ctx)
    assert noop_card is not None
    assert noop_card.latest["status"] == "info"
    assert "暂无可领" in noop_card.latest["title"]
    # 恢复正常输出供后续 role_card 校验
    cycle_ctx.set_module_output(LEAGUE_MODULE_ID, out)

    assembler = CardAssembler(registry=reg)
    cards = assembler.assemble_cards(cycle_ctx)
    assert LEAGUE_CARD_NAME in cards
    role_card = assembler.build_role_card(
        cycle_ctx,
        account_row={"serverName": "110服"},
    )
    assert role_card["leagueDanText"] == "咸鱼"
    assert role_card["leagueRankText"] == "10"
    assert role_card["leagueScoreText"] == "1255"


@pytest.mark.asyncio
async def test_league_hangup_zero_accumulated_defers_5h_without_clicking_chest() -> None:
    """`累积收益: 0/15000` 时不盲点蓝箱、不报错降级，直接顺延下一次 5h±20% 持久化冷却。"""
    unit, _reg, harness, state = _build_league_harness(mode="zero_accumulated")
    run_res = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = run_res.pipeline_report.outcome

    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is False
    assert outcome.persistent_schedule is True
    assert outcome.wake_at_ms is not None
    assert read_league_hangup_next_due_ms(harness.ctx.runtime_state) == outcome.wake_at_ms

    labels = [lbl for _, _, lbl in state["clicks"]]
    assert "battle:league:claim_hangup_chest" not in labels
    assert labels == [
        "battle:league:open_challenge_drawer",
        "battle:league:open_league_panel",
        "battle:league:exit",
    ]


@pytest.mark.asyncio
async def test_league_hangup_rule_tooltip_dismissed_and_defers_5h() -> None:
    """若进场未读出精确累积数字、点击蓝箱后弹出【奖励规则】浮层，则关闭浮层并顺延 5h±20% 冷却。"""
    unit, _reg, harness, state = _build_league_harness(mode="rule_tooltip")
    run_res = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = run_res.pipeline_report.outcome

    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is False
    assert outcome.persistent_schedule is True

    labels = [lbl for _, _, lbl in state["clicks"]]
    assert labels == [
        "battle:league:open_challenge_drawer",
        "battle:league:open_league_panel",
        "battle:league:claim_hangup_chest",
        "battle:league:dismiss_rule_tooltip",
        "battle:league:exit",
    ]


@pytest.mark.asyncio
async def test_league_hangup_entry_failed_or_no_change_never_writes_5h_cooldown() -> None:
    """进场仍停留 HUD 或点击后毫无变化时，严禁写入 5h 冷却。"""
    unit_fail, _r1, harness_fail, _s1 = _build_league_harness(mode="entry_failed_hud")
    res_fail = await harness_fail.runner.run_task_unit(unit_fail, harness_fail.ctx)
    assert res_fail.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert read_league_hangup_next_due_ms(harness_fail.ctx.runtime_state) is None

    unit_nc, _r2, harness_nc, _s2 = _build_league_harness(mode="no_change")
    res_nc = await harness_nc.runner.run_task_unit(unit_nc, harness_nc.ctx)
    assert res_nc.pipeline_report.outcome.made_progress is False
    assert res_nc.pipeline_report.outcome.status is not TaskOutcomeStatus.WAITING_SCHEDULE
    assert read_league_hangup_next_due_ms(harness_nc.ctx.runtime_state) is None


# ---------------------------------------------------------------------------
# 5. 单模块独立循环唤醒 min(...) 集成与开关/暂停/降级隔离
# ---------------------------------------------------------------------------


def test_league_hangup_wakeup_candidate_integrated_with_min_and_isolated() -> None:
    """`league_hangup_due` 参与最短唤醒 `min(...)` 计算；关闭开关时不参与唤醒。"""
    now_ms = 1_781_500_000_000
    league_due = now_ms + 90_000
    factory_due = now_ms + 600_000
    league_mod = BattleLeagueModule()

    rt_state = {"cooldowns": {LEAGUE_HANGUP_COOLDOWN_FULL_KEY: league_due}}
    cand_on = league_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state=rt_state,
            desired_config=_build_league_config(enabled=True, hangup_reward=True),
        )
    )
    assert cand_on is not None and cand_on.wake_at_ms == league_due
    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=factory_due, source="factory_shortest"),
            cand_on,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == league_due
    assert winner.source == "league_hangup_due"

    assert (
        league_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_league_config(enabled=False, hangup_reward=True),
            )
        )
        is None
    )
    assert (
        league_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_league_config(enabled=True, hangup_reward=False),
            )
        )
        is None
    )


def test_real_engine_league_wakeup_respects_policy_paused_and_degraded(tmp_path: Path) -> None:
    """`RealExecutionEngine` 统一唤醒汇聚遵守策略白名单、暂停列表与降级状态。"""
    cfg_on = _build_league_config(enabled=True, hangup_reward=True)
    store_db = StateStore(db_path=tmp_path / "league_wake.db")
    account_id = _create_test_account(store_db, "唤醒隔离号", cfg_on)
    now_ms = 1_781_500_000_000
    league_due = now_ms + 120_000

    sink = EngineSink(store_db)
    eng_allowed = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_league=True),
    )
    ctx_on = CycleContext(
        account_id=account_id,
        epoch="test-wake-on",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state={"cooldowns": {LEAGUE_HANGUP_COOLDOWN_FULL_KEY: league_due}},
        day_key="2026-12-20",
        fact_store=FactStore(),
    )

    class _FakeDegradation:
        def __init__(self, degraded: bool = False) -> None:
            self._degraded = degraded

        def is_task_degraded(self, task_id: str) -> bool:
            return self._degraded and task_id == LEAGUE_HANGUP_TASK_ID

    class _FakeSafety:
        def __init__(self, degraded: bool = False) -> None:
            self.degradation = _FakeDegradation(degraded)

    class _FakeSession:
        def __init__(self, ctx: CycleContext, degraded: bool = False) -> None:
            self.modular_ctx = ctx
            self.desired_config = ctx.desired_config
            self.safety = _FakeSafety(degraded)

    def _collect_hangup_wake(eng: RealExecutionEngine, sess: Any) -> int | None:
        cands = [
            c
            for c in eng._collect_registered_module_wakeups(
                sess, now_ms=now_ms, independent_module_loops=True
            )
            if c.task_id == LEAGUE_HANGUP_TASK_ID
        ]
        winner = select_earliest_wakeup(cands)
        return winner.wake_at_ms if winner is not None else None

    assert _collect_hangup_wake(eng_allowed, _FakeSession(ctx_on)) == league_due

    ctx_paused = CycleContext(
        account_id=account_id,
        epoch="test-wake-paused",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state={
            "cooldowns": {LEAGUE_HANGUP_COOLDOWN_FULL_KEY: league_due},
            "pausedTasks": [LEAGUE_HANGUP_TASK_ID],
        },
        day_key="2026-12-20",
        fact_store=FactStore(),
    )
    assert _collect_hangup_wake(eng_allowed, _FakeSession(ctx_paused)) is None
    assert _collect_hangup_wake(eng_allowed, _FakeSession(ctx_on, degraded=True)) is None

    eng_pure = RealExecutionEngine(
        sink=EngineSink(store_db),
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_league=False),
    )
    assert _collect_hangup_wake(eng_pure, _FakeSession(ctx_on)) is None


# ---------------------------------------------------------------------------
# 6. 实机脱敏夹具离线回放（本地 0 skipped；无夹具的 CI 回退至合成帧保持 0 skipped）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_league_hangup_live_fixture_replay_claim_and_tooltip_flows() -> None:
    """使用实机脱敏截图序列（`league_hangup_live`）回放 502/15000 领奖与规则浮层顺延全链路。"""
    fixture_dir = _resolve_league_live_fixture_dir()
    frame_map: dict[str, np.ndarray] | None = None
    if fixture_dir is not None:
        frame_map = {
            "hud": _load_bgr(fixture_dir / "09_return_hud.png"),
            "league_ready": _load_bgr(fixture_dir / "06_league_after_1400.png"),
            "congrats": _load_bgr(fixture_dir / "07_after_claim_click.png"),
            "league_zero": _load_bgr(fixture_dir / "08_league_after_claim_zero.png"),
            "tooltip": _load_bgr(fixture_dir / "03b_after_click_box_950ms.png"),
        }

    # 回放 1：502/15000 -> 恭喜获得 -> 0/15000 (+502) -> 回干净主界面（经 StandaloneTaskRunner + 单模块策略校验）
    policy = build_single_module_loop_policy(extra_allowed_module_ids=LEAGUE_ALLOWED_MODULE_IDS)
    assert policy.is_task_allowed(LEAGUE_MODULE_ID, LEAGUE_HANGUP_TASK_ID) is True

    u1, reg1, harness1, _s1 = _build_league_harness(mode="claim_success", frame_map=frame_map)
    rep1 = await harness1.runner.run_task_unit(u1, harness1.ctx)
    assert rep1.pipeline_report is not None
    out1 = rep1.pipeline_report.outcome
    assert out1.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out1.made_progress is True
    mod_out1 = harness1.ctx.get_module_output(LEAGUE_MODULE_ID)
    assert isinstance(mod_out1, LeagueHangupResult)
    assert mod_out1.claimed_amount == 502
    assert mod_out1.coins_before == 68248
    assert mod_out1.coins_after == 68750

    # 验证在 TaskScheduler 单模块独立循环策略下：冷却期内零点击入 WAITING_SCHEDULE
    sched = TaskScheduler(registry=reg1, cycle_loop_policy=policy)
    cfg_on = _build_league_config(enabled=True, hangup_reward=True)
    cycle_ctx = CycleContext(
        account_id=2,
        epoch="replay-cooldown-check",
        sink=None,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state=dict(harness1.ctx.runtime_state),
        day_key="2026-12-20",
        ports=harness1.bundle.ports,
        fact_store=harness1.fact_store,
    )
    await sched.hydrate(cycle_ctx)
    await sched.refresh_eligibility(cycle_ctx)
    assert sched.earliest_any_schedule_wake_ms(now_ms=harness1.bundle.clock.now_ms()) == out1.wake_at_ms

    # 回放 2：0/15000 意外点出【奖励规则】浮层 -> 关闭浮层并顺延 5h 冷却
    u2, _reg2, harness2, _s2 = _build_league_harness(mode="rule_tooltip", frame_map=frame_map)
    rep2 = await harness2.runner.run_task_unit(u2, harness2.ctx)
    assert rep2.pipeline_report is not None
    out2 = rep2.pipeline_report.outcome
    assert out2.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out2.made_progress is False
