"""跨服积分赛自动挑战（`battle.league:challenge`）9h±10% + 23:00 前清票保底、按战力最低选人回归测试（Issue #200 / ADR-0025）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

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
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.battle._league_common import (
    LEAGUE_BATTLE_RETURN_PT,
    LEAGUE_CARD_NAME,
    LEAGUE_MODULE_ID,
    parse_league_power,
    parse_league_tickets,
)
from backend.engine.modules.battle.league import BattleLeagueModule
from backend.engine.modules.battle.league_challenge import (
    LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX,
    LEAGUE_CHALLENGE_COOLDOWN_KEY,
    LEAGUE_CHALLENGE_PRE23_DAY_KEY,
    LEAGUE_CHALLENGE_TASK_ID,
    LEAGUE_LINEUP_CONFIRM_PT,
    LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX,
    LEAGUE_NINE_HOUR_BASE_MS,
    LEAGUE_NINE_HOUR_JITTER_RATIO,
    LEAGUE_OPPONENT_ROWS,
    LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX,
    LEAGUE_REMATCH_FREE_PT,
    LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX,
    LEAGUE_START_MATCH_PT,
    LEAGUE_START_MATCH_SAFE_RADIUS_PX,
    BattleLeagueChallengeTask,
    LeagueChallengeResult,
    LeagueOpponentSnapshot,
    clamp_to_league_open_window_ms,
    compute_league_challenge_effective_due_ms,
    compute_pre23_drain_at_ms,
    count_challenge_btn_red_px,
    count_rematch_cost_strip_white_px,
    is_challenge_button_disabled,
    is_in_pre23_satisfaction_window,
    is_league_open_time,
    is_rematch_button_free,
    next_league_open_at_ms,
    parse_battle_outcome,
    parse_opponent_score,
    read_league_challenge_next_due_ms,
    read_league_challenge_pre23_drained_day,
    select_lowest_power_opponent,
    should_try_free_rematch,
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
    LEAGUE_ALLOWED_MODULE_IDS,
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
LEAGUE_CHALLENGE_LIVE_FILES: tuple[str, ...] = (
    "21_league_main.png",
    "22_match_modal.png",
    "23_after_rematch.png",
    "24_after_challenge_06s.png",
    "26_battle_t01s.png",
    "26_battle_t05s.png",
    "27_after_return.png",
    "28_final_hud.png",
)


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)
    return int(dt.timestamp() * 1000)


def _resolve_league_challenge_fixture_dir() -> Path | None:
    candidates = [REPO_ROOT / "data" / "runtime-artifacts" / "fixtures" / "league_challenge_live"]
    common_root = _git_common_dir_fixture_root()
    if common_root is not None:
        candidates.append(common_root / "league_challenge_live")
    for candidate in candidates:
        if all((candidate / name).is_file() for name in LEAGUE_CHALLENGE_LIVE_FILES):
            return candidate
    return None


def _load_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, f"无法读取实机夹具图像: {path}"
    return img


def _build_league_config(
    *,
    enabled: bool = True,
    challenge: bool = True,
    hangup_reward: bool = True,
    keep_tickets: int = 0,
) -> dict[str, Any]:
    return {
        "battle": {
            "league": {
                "enabled": enabled,
                "challenge": challenge,
                "hangupReward": hangup_reward,
                "danReward": True,
                "passReward": True,
                "keepTickets": keep_tickets,
            }
        }
    }


def _create_test_account(store: StateStore, nickname: str, cfg: dict[str, Any]) -> int:
    acc = store.create_account(
        nickname=nickname,
        channel="wechat",
        server_name="110服",
        server_no="110",
        account_code=f"league-challenge-{nickname}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    return int(acc["id"])


def _attach_challenge_state_machine(
    harness: ContractTestHarness,
    *,
    mode: str,
    initial_tickets: int,
    my_power_text: str,
    rematch_paid: bool,
    frame_map: Mapping[str, np.ndarray] | None,
) -> dict[str, Any]:
    """为离线测试束注入跨服积分赛自动挑战状态机（全程经真实 input_driver 10 类付费黑名单护栏）。"""
    store = harness.template_store
    frames: dict[str, np.ndarray] = {
        "hud": synthesize_clean_hud_frame(store),
        "main_before": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(80, 60, 45)),
        "main_after": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(92, 72, 56)),
        "modal_free": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(65, 55, 68)),
        "modal_paid": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(72, 62, 74)),
        "lineup": synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(55, 65, 85)),
        "battle_running": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(40, 75, 45)),
        "battle_done": synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(45, 90, 50)),
    }
    if frame_map:
        frames.update(frame_map)

    state: dict[str, Any] = {
        "screen": "hud",
        "seq": 0,
        "clicks": [],
        "tickets": 0 if mode == "zero_tickets" else int(initial_tickets),
        "rematched": False,
        "picked_rows": [],
        "rematch_clicks": 0,
        "battle_polls": 0,
        "battles_fought": 0,
        "raise_once": mode == "recoverable_error",
    }

    def _capture() -> CapturedFrame:
        state["seq"] += 1
        sc = state["screen"]
        if sc == "league_main":
            key = "main_after" if state["battles_fought"] > 0 else "main_before"
        elif sc == "match_modal":
            key = "modal_paid" if (rematch_paid or state["rematched"]) else "modal_free"
        elif sc == "lineup_modal":
            key = "lineup"
        else:
            key = sc
        return CapturedFrame(
            frame_bgr=frames[key].copy(),
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id=f"{key}_{state['seq']}",
        )

    def _current_opponents() -> list[tuple[str, str]]:
        if mode in ("rematch_all_stronger", "rematch_paid_blocked") and not state["rematched"]:
            return [
                ("618.33万", "1265"),
                ("590.10万", "1226"),
                ("540.50万", "1086"),
                ("510.20万", "1055"),
            ]
        if state["rematched"]:
            return [
                ("507.14万", "1154"),
                ("397.71万", "1104"),
                ("426.86万", "1104"),
                ("358.90万", "1083"),
            ]
        return [
            ("618.33万", "1265"),
            ("470.85万", "1226"),
            ("351.09万", "1086"),
            ("366.07万", "1055"),
        ]

    def _ocr_roi(
        _frame_bgr: np.ndarray,
        _roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **_kwargs: Any,
    ) -> list[OcrLine]:
        sc = state["screen"]
        if sc == "hud":
            return []
        if sc == "battle_running":
            if roi_name == "league_battle_return":
                state["battle_polls"] += 1
                if state["battle_polls"] >= 2:
                    state["screen"] = "battle_done"
            return []
        if sc == "battle_done":
            if roi_name in ("league_battle_return", "league_withdraw_battle_return"):
                return [OcrLine("返回", 0.99, (40, 20, 140, 80))]
            if roi_name == "league_battle_result_header":
                outcome_txt = "胜利" if state["battles_fought"] % 2 == 0 else "平局"
                return [OcrLine(outcome_txt, 0.99, (120, 20, 260, 90))]
            return []
        if sc == "lineup_modal":
            if roi_name in ("league_lineup_modal_title", "league_withdraw_modal_title"):
                return [OcrLine("敌方阵容", 0.99, (40, 10, 200, 55))]
            if roi_name == "league_lineup_confirm_btn":
                return [OcrLine("挑战 1/1", 0.99, (30, 10, 180, 70))]
            return []
        if sc == "match_modal":
            if roi_name == "league_match_modal_title":
                return [OcrLine("挑战", 0.99, (60, 10, 160, 55))]
            if roi_name == "league_match_modal_tickets":
                return [OcrLine(f"{state['tickets']}/10", 0.99, (60, 10, 160, 50))]
            if roi_name == "league_match_rematch_btn":
                btn_txt = "重新匹配 100" if (rematch_paid or state["rematched"]) else "重新匹配"
                return [OcrLine(btn_txt, 0.99, (40, 15, 200, 70))]
            opps = _current_opponents()
            for idx, (pwr_s, scr_s) in enumerate(opps):
                if roi_name == f"league_opponent_power_{idx}":
                    return [OcrLine(pwr_s, 0.99, (10, 10, 160, 55))]
                if roi_name == f"league_opponent_score_{idx}":
                    return [OcrLine(scr_s, 0.99, (10, 10, 100, 55))]
            return []
        if sc == "league_main":
            if roi_name == "league_title":
                return [OcrLine("跨服积分赛", 1.0, (60, 20, 340, 80))]
            if roi_name == "league_tickets":
                if mode == "post_battle_ticket_ocr_missing" and state["battles_fought"] > 0:
                    return []
                return [OcrLine(f"{state['tickets']}/10", 1.0, (10, 10, 110, 40))]
            if roi_name == "league_coins":
                return [OcrLine("68750", 1.0, (10, 10, 110, 40))]
            if roi_name == "league_banner":
                if mode == "explicit_noop":
                    return [
                        OcrLine("本组段位: 咸鱼 当前休赛期 无法进行挑战", 0.95, (10, 10, 520, 160))
                    ]
                return [
                    OcrLine(
                        "咸鱼 本组段位: 收益速率: 502/小时 502/15000 累积收益:1",
                        0.95,
                        (10, 10, 580, 180),
                    )
                ]
            if roi_name == "league_self_power":
                return [OcrLine(my_power_text, 0.99, (10, 10, 180, 50))]
            if roi_name == "league_self_footer":
                return [OcrLine(f"我的排名:10 积分 1255 {my_power_text}", 0.95, (10, 10, 420, 90))]
        return []

    orig_click = harness.bundle.ports.input_driver.click

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        state["clicks"].append((round(x, 1), round(y, 1), label))
        res = orig_click(x, y, **kwargs)
        if label == "battle:league:challenge:open_league_panel":
            state["screen"] = "league_main"
        elif label.startswith("battle:league:challenge:start_match_"):
            if state["raise_once"]:
                state["raise_once"] = False
                raise RuntimeError("transient_match_modal_capture_error")
            if mode == "fail_second_ticket_modal" and state["battles_fought"] >= 1:
                return res
            if mode != "no_change":
                state["screen"] = "match_modal"
        elif label.startswith("battle:league:challenge:withdraw_modal_backdrop_") or label.startswith(
            "battle:league:challenge:withdraw_modal_close_x_"
        ):
            state["screen"] = "league_main"
        elif label.startswith("battle:league:challenge:free_rematch_"):
            state["rematch_clicks"] += 1
            state["rematched"] = True
        elif label.startswith("battle:league:challenge:pick_row"):
            row_idx = int(label.split("pick_row", 1)[1].split("_", 1)[0])
            state["picked_rows"].append(row_idx)
            state["screen"] = "lineup_modal"
        elif label.startswith("battle:league:challenge:confirm_fight_"):
            state["battle_polls"] = 0
            state["screen"] = "battle_running"
        elif label.startswith("battle:league:challenge:battle_return_") or label.startswith(
            "battle:league:challenge:withdraw_battle_return_"
        ):
            state["tickets"] = max(0, int(state["tickets"]) - 1)
            state["battles_fought"] += 1
            state["rematched"] = False
            state["screen"] = "league_main"
        elif label.startswith("battle:league:challenge:exit"):
            state["screen"] = "hud"
        return res

    harness.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return state


def _make_challenge_harness(
    *,
    mode: str = "single_ticket_drain",
    initial_tickets: int = 1,
    keep_tickets: int = 0,
    now_ms: int | None = None,
    my_power_text: str = "489.73万",
    rematch_paid: bool = False,
    frame_map: Mapping[str, np.ndarray] | None = None,
    should_yield_after_first: bool = False,
) -> tuple[BattleLeagueChallengeTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    cfg = _build_league_config(
        enabled=True,
        challenge=True,
        hangup_reward=True,
        keep_tickets=keep_tickets,
    )
    mod = BattleLeagueModule()
    unit = mod.units[1]
    assert isinstance(unit, BattleLeagueChallengeTask)
    reg = ModuleRegistry((mod,))
    store = VisionTemplateStore()
    base_ms = now_ms if now_ms is not None else _shanghai_ms(2026, 12, 20, 14, 0, 0)
    harness = build_contract_offline_context(
        frames=[("init_hud", synthesize_clean_hud_frame(store))],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        account_id=2,
        start_wall_ms=base_ms,
    )
    state = _attach_challenge_state_machine(
        harness,
        mode=mode,
        initial_tickets=initial_tickets,
        my_power_text=my_power_text,
        rematch_paid=rematch_paid,
        frame_map=frame_map,
    )
    if should_yield_after_first:
        harness.ctx.should_preempt = lambda: state["battles_fought"] >= 1  # type: ignore[method-assign]
    return unit, reg, harness, state


# ---------------------------------------------------------------------------
# 1. 零黑名单安全走廊审计 & 纯解析 / 选人 / 双门禁免费判据单测
# ---------------------------------------------------------------------------


def test_league_challenge_all_click_corridors_zero_hit_paid_blacklist() -> None:
    """跨服积分赛自动挑战全部点击坐标（含安全抖动半径四角）必须 0 命中 10 类付费硬黑名单。"""
    click_specs: list[tuple[str, tuple[float, float], float]] = [
        ("start_match", LEAGUE_START_MATCH_PT, LEAGUE_START_MATCH_SAFE_RADIUS_PX),
        ("rematch_free", LEAGUE_REMATCH_FREE_PT, LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX),
        ("lineup_confirm", LEAGUE_LINEUP_CONFIRM_PT, LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX),
        ("battle_return", LEAGUE_BATTLE_RETURN_PT, 4.0),
    ]
    for row in LEAGUE_OPPONENT_ROWS:
        click_specs.append((f"opponent_row_{row.row_index}", row.click_pt, row.safe_radius_px))

    for name, (cx, cy), radius in click_specs:
        corners = (
            (cx, cy),
            (cx - radius, cy - radius),
            (cx + radius, cy - radius),
            (cx - radius, cy + radius),
            (cx + radius, cy + radius),
        )
        for px, py in corners:
            hits = [z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.contains(px, py)]
            assert not hits, f"{name} 点 ({px}, {py}) 误触付费黑名单: {hits}"
            assert DEFAULT_CALIBRATION.check_forbidden_click(px, py) is None


def test_league_challenge_parsers_and_lowest_power_selection() -> None:
    """校验票数/战力/积分/战果解析及按战力最低选人（同战力取高分）契约。"""
    assert parse_league_tickets("0/10") == (0, 10)
    assert parse_league_tickets("1/10") == (1, 10)
    assert parse_league_tickets("10/10") == (10, 10)
    assert parse_league_tickets("502/15000") is None
    assert parse_league_tickets("") is None

    assert parse_league_power("489.73万") == 4_897_300
    assert parse_league_power("351.09万") == 3_510_900
    assert parse_league_power("1.25亿") == 125_000_000
    assert parse_league_power("85000") == 85_000
    assert parse_league_power("") is None

    assert parse_opponent_score("1265") == 1265
    assert parse_opponent_score("¥1055") == 1055
    assert parse_opponent_score("") is None

    assert parse_battle_outcome("胜利") == "win"
    assert parse_battle_outcome("平局") == "draw"
    assert parse_battle_outcome("失败") == "lose"
    assert parse_battle_outcome("1:1") == "unknown"

    # 第 3 行战力最低（351.09万 < 第 4 行 366.07万），即使第 4 行积分更低也必须选第 3 行
    opps = [
        LeagueOpponentSnapshot(0, 6_183_300, 1265, LEAGUE_OPPONENT_ROWS[0].click_pt, 4.0),
        LeagueOpponentSnapshot(1, 4_708_500, 1226, LEAGUE_OPPONENT_ROWS[1].click_pt, 4.0),
        LeagueOpponentSnapshot(2, 3_510_900, 1086, LEAGUE_OPPONENT_ROWS[2].click_pt, 2.0),
        LeagueOpponentSnapshot(3, 3_660_700, 1055, LEAGUE_OPPONENT_ROWS[3].click_pt, 4.0),
    ]
    picked = select_lowest_power_opponent(opps)
    assert picked is not None and picked.row_index == 2

    # 战力相同时优先积分更高者
    tied = [
        LeagueOpponentSnapshot(0, 3_500_000, 1020, LEAGUE_OPPONENT_ROWS[0].click_pt, 4.0),
        LeagueOpponentSnapshot(1, 3_500_000, 1180, LEAGUE_OPPONENT_ROWS[1].click_pt, 4.0),
    ]
    picked_tied = select_lowest_power_opponent(tied)
    assert picked_tied is not None and picked_tied.row_index == 1

    # 4 人全高于自身战力才允许免费重新匹配（且必须读满 4 人，缺行不触发）
    assert should_try_free_rematch(opps, 4_897_300) is False
    assert should_try_free_rematch(opps, 3_000_000) is True
    assert should_try_free_rematch(opps[:3], 3_000_000) is False
    assert should_try_free_rematch(opps, None) is False

    # 双门禁免费「重新匹配」校验：空帧 fail-closed，含数字或钻石关键词一律拦截
    blank = np.full((1674, 894, 3), 40, dtype=np.uint8)
    assert is_rematch_button_free(None, "重新匹配") is False
    assert is_rematch_button_free(np.empty((0, 0, 3), dtype=np.uint8), "重新匹配") is False
    assert is_rematch_button_free(blank, "重新匹配") is True
    assert is_rematch_button_free(blank, "重新匹配 100") is False
    assert is_rematch_button_free(blank, "重新匹配 💎100") is False
    assert is_rematch_button_free(blank, "刷新") is False

    # 真实纹理灰态无票按钮（std>=5 且 red_px<4000）一律过滤，绝不点击
    textured_grey = np.full((1674, 894, 3), 90, dtype=np.uint8)
    textured_grey[603:695, 633:733] = 140
    assert is_challenge_button_disabled(textured_grey, LEAGUE_OPPONENT_ROWS[0].button_roi) is True
    disabled_opps = [
        LeagueOpponentSnapshot(
            0, 3_500_000, 1020, LEAGUE_OPPONENT_ROWS[0].click_pt, 4.0, red_px=120, button_disabled=True
        ),
        LeagueOpponentSnapshot(
            1, 3_600_000, 1050, LEAGUE_OPPONENT_ROWS[1].click_pt, 4.0, red_px=130, button_disabled=True
        ),
    ]
    assert select_lowest_power_opponent(disabled_opps) is None


def test_league_challenge_schedule_open_window_and_pre23_drain_math() -> None:
    """校验 06:00–23:59:30 开放窗口、9h 常规冷却与每日 22:45 23点前清票保底取 min(...)。"""
    t_0230 = _shanghai_ms(2026, 12, 20, 2, 30, 0)
    assert is_league_open_time(t_0230) is False
    assert next_league_open_at_ms(t_0230) == _shanghai_ms(2026, 12, 20, 6, 1, 0)
    assert compute_league_challenge_effective_due_ms(t_0230, {}) == _shanghai_ms(
        2026, 12, 20, 6, 1, 0
    )

    t_235935 = _shanghai_ms(2026, 12, 20, 23, 59, 35)
    assert is_league_open_time(t_235935) is False
    assert next_league_open_at_ms(t_235935) == _shanghai_ms(2026, 12, 21, 6, 1, 0)

    # 07:30 刚跑完（9h 后 = 16:30 < 22:45）-> min(16:30, 22:45) = 16:30
    t_0730 = _shanghai_ms(2026, 12, 20, 7, 30, 0)
    due_1630 = _shanghai_ms(2026, 12, 20, 16, 30, 0)
    rt_morning = {"cooldowns": {f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": due_1630}}
    assert compute_league_challenge_effective_due_ms(t_0730, rt_morning) == due_1630

    # 16:00 刚跑完（9h 后 = 次日 01:00 -> 顺延次日 06:01 > 当日 22:45）-> min = 当日 22:45
    t_1600 = _shanghai_ms(2026, 12, 20, 16, 0, 0)
    due_next_day_0601 = clamp_to_league_open_window_ms(_shanghai_ms(2026, 12, 21, 1, 0, 0))
    assert due_next_day_0601 == _shanghai_ms(2026, 12, 21, 6, 1, 0)
    rt_afternoon = {
        "cooldowns": {f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": due_next_day_0601}
    }
    pre23_today = compute_pre23_drain_at_ms(t_1600)
    assert pre23_today == _shanghai_ms(2026, 12, 20, 22, 45, 0)
    assert compute_league_challenge_effective_due_ms(t_1600, rt_afternoon) == pre23_today

    # 到达 22:45 且当日未清票 -> 即使 9h 冷却未到期也立刻可运行（返回 None）
    t_2245 = _shanghai_ms(2026, 12, 20, 22, 45, 0)
    assert compute_league_challenge_effective_due_ms(t_2245, rt_afternoon) is None

    # 22:46 清票完毕并标记当日已清 -> 22:50 查资格不再重跑，唤醒点为次日 ~07:46
    t_2250 = _shanghai_ms(2026, 12, 20, 22, 50, 0)
    due_next_0746 = _shanghai_ms(2026, 12, 21, 7, 46, 0)
    rt_drained = {
        "cooldowns": {
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": due_next_0746,
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_PRE23_DAY_KEY}": "2026-12-20",
        }
    }
    assert is_in_pre23_satisfaction_window(_shanghai_ms(2026, 12, 20, 22, 35, 0)) is True
    assert is_in_pre23_satisfaction_window(_shanghai_ms(2026, 12, 20, 22, 10, 0)) is False
    assert compute_league_challenge_effective_due_ms(t_2250, rt_drained) == due_next_0746

    # 6. 休赛期（次日 01:00）检查资格：更晚的 9h 冷却（07:46）不可被 06:01 覆盖导致提前空唤醒
    t_next_0100 = _shanghai_ms(2026, 12, 21, 1, 0, 0)
    assert compute_league_challenge_effective_due_ms(t_next_0100, rt_drained) == due_next_0746
    unit = BattleLeagueChallengeTask()
    cfg = _build_league_config(enabled=True, challenge=True)
    elig_0100 = unit.evaluate_eligibility(
        EligibilityView(
            account_id=2,
            day_key="2026-12-21",
            now_ms=t_next_0100,
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            runtime_state=rt_drained,
        )
    )
    assert elig_0100.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_0100.wake_at_ms == due_next_0746
    assert elig_0100.reason == "league_closed_window"


# ---------------------------------------------------------------------------
# 2. ADR-0014 6 项离线契约测试矩阵（接入全局 30 任务零遗漏回归）
# ---------------------------------------------------------------------------


def _build_league_challenge_scenario() -> TaskContractScenario:
    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _st = _make_challenge_harness(mode="single_ticket_drain", initial_tickets=1)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_league_challenge_next_due_ms(harness.ctx.runtime_state) is not None
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _st = _make_challenge_harness(mode="explicit_noop", initial_tickets=1)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _st = _make_challenge_harness(mode="no_change", initial_tickets=1)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_post_withdraw_check=lambda harness, _rep: (
                read_league_challenge_next_due_ms(harness.ctx.runtime_state) is None
            ),
        )

    def _recovery() -> ContractCaseSetup:
        unit, reg, h, _st = _make_challenge_harness(mode="recoverable_error", initial_tickets=1)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _st = _make_challenge_harness(mode="single_ticket_drain", initial_tickets=1)
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=LEAGUE_CHALLENGE_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_recovery,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_league_challenge_6_item_contract_matrix(case_id: str) -> None:
    """`battle.league:challenge` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    scenario = _build_league_challenge_scenario()
    run_contract_matrix_case(scenario, case_id)


# ---------------------------------------------------------------------------
# 3. 开关门控、休赛期、多票清空、keepTickets 与免费/付费重新匹配分支测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("enabled", "challenge", "expected_status"),
    [
        (False, False, TaskEligibilityStatus.DISABLED),
        (False, True, TaskEligibilityStatus.DISABLED),
        (True, False, TaskEligibilityStatus.DISABLED),
        (True, True, TaskEligibilityStatus.RUNNABLE),
    ],
)
def test_league_challenge_eligibility_respects_config_toggles(
    enabled: bool, challenge: bool, expected_status: TaskEligibilityStatus
) -> None:
    unit = BattleLeagueChallengeTask()
    cfg = _build_league_config(enabled=enabled, challenge=challenge)
    view = EligibilityView(
        account_id=2,
        day_key="2026-12-20",
        now_ms=_shanghai_ms(2026, 12, 20, 14, 0, 0),
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
    )
    elig = unit.evaluate_eligibility(view)
    assert elig.status is expected_status


def test_league_challenge_eligibility_waits_in_closed_window() -> None:
    unit = BattleLeagueChallengeTask()
    cfg = _build_league_config(enabled=True, challenge=True)
    t_0300 = _shanghai_ms(2026, 12, 20, 3, 0, 0)
    view = EligibilityView(
        account_id=2,
        day_key="2026-12-20",
        now_ms=t_0300,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
    )
    elig = unit.evaluate_eligibility(view)
    assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig.wake_at_ms == _shanghai_ms(2026, 12, 20, 6, 1, 0)
    assert elig.reason == "league_closed_window"


@pytest.mark.asyncio
async def test_league_challenge_multi_ticket_drain_and_keep_tickets_and_card_projection() -> None:
    """多票场景（3/10，keepTickets=1）连续按最低战力打 2 场停在 1/10，更新卡片与角色概览。"""
    t_0800 = _shanghai_ms(2026, 12, 20, 8, 0, 0)
    unit, reg, harness, st = _make_challenge_harness(
        mode="multi_ticket_drain",
        initial_tickets=3,
        keep_tickets=1,
        now_ms=t_0800,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.made_progress is True
    assert st["battles_fought"] == 2
    assert st["tickets"] == 1
    assert st["picked_rows"] == [2, 2]  # 每轮均选战力最低第 3 行（351.09万）
    assert st["rematch_clicks"] == 0

    stored_due = read_league_challenge_next_due_ms(harness.ctx.runtime_state)
    assert stored_due is not None
    delta_ms = stored_due - t_0800
    assert int(LEAGUE_NINE_HOUR_BASE_MS * (1.0 - LEAGUE_NINE_HOUR_JITTER_RATIO)) <= delta_ms <= int(
        LEAGUE_NINE_HOUR_BASE_MS * (1.0 + LEAGUE_NINE_HOUR_JITTER_RATIO)
    )
    assert out.wake_at_ms == stored_due

    mod_out = harness.ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
    assert isinstance(mod_out, LeagueChallengeResult)
    assert mod_out.battles_completed == 2
    assert mod_out.tickets_before == 3
    assert mod_out.tickets_after == 1
    assert mod_out.last_opponent_power == 3_510_900

    cfg = _build_league_config(enabled=True, challenge=True, hangup_reward=True, keep_tickets=1)
    card_ctx = CycleContext(
        account_id=2,
        epoch="card-check",
        sink=None,
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        daily_ledger={},
        runtime_state=dict(harness.ctx.runtime_state),
        day_key="2026-12-20",
        ports=harness.bundle.ports,
        fact_store=harness.fact_store,
    )
    card_ctx.set_module_output(LEAGUE_CHALLENGE_TASK_ID, mod_out)
    assembler = CardAssembler(registry=reg)
    cards = assembler.assemble_cards(card_ctx)
    assert LEAGUE_CARD_NAME in cards
    assert "2 场" in cards[LEAGUE_CARD_NAME]["latest"]["title"]
    role_card = assembler.build_role_card(card_ctx, account_row={"server_name": "测试服"})
    assert role_card["leagueDanText"] == "咸鱼"
    assert role_card["leagueRankText"] == "10"
    assert role_card["leagueScoreText"] == "1255"


@pytest.mark.asyncio
async def test_league_challenge_pre23_run_marks_daily_drained_and_schedules_next_morning() -> None:
    """22:45 触发 23 点前保底清票后，写入当日已清标记，下次唤醒推至次日早间而非当晚重跑。"""
    t_2245 = _shanghai_ms(2026, 12, 20, 22, 45, 0)
    unit, _reg, harness, st = _make_challenge_harness(
        mode="single_ticket_drain",
        initial_tickets=1,
        now_ms=t_2245,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert st["battles_fought"] == 1
    assert read_league_challenge_pre23_drained_day(harness.ctx.runtime_state) == "2026-12-20"
    assert out.wake_at_ms is not None
    assert out.wake_at_ms >= _shanghai_ms(2026, 12, 21, 6, 1, 0)


@pytest.mark.asyncio
async def test_league_challenge_free_rematch_when_all_stronger_and_blocks_paid_rematch() -> None:
    """4 人战力全高于自身时：免费态点一次重新匹配再选新列表最低战力；付费 💎100 态绝不点击刷新。"""
    unit_free, _reg1, h_free, st_free = _make_challenge_harness(
        mode="rematch_all_stronger",
        initial_tickets=1,
        rematch_paid=False,
    )
    rep_free = await h_free.runner.run_task_unit(unit_free, h_free.ctx)
    assert rep_free.pipeline_report is not None
    assert rep_free.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert st_free["rematch_clicks"] == 1
    assert st_free["picked_rows"] == [3]
    out_free = h_free.ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
    assert isinstance(out_free, LeagueChallengeResult)
    assert out_free.rematches_used == 1
    assert out_free.last_opponent_power == 3_589_000

    unit_paid, _reg2, h_paid, st_paid = _make_challenge_harness(
        mode="rematch_paid_blocked",
        initial_tickets=1,
        rematch_paid=True,
    )
    rep_paid = await h_paid.runner.run_task_unit(unit_paid, h_paid.ctx)
    assert rep_paid.pipeline_report is not None
    assert rep_paid.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert st_paid["rematch_clicks"] == 0
    assert st_paid["picked_rows"] == [3]


@pytest.mark.asyncio
async def test_league_challenge_zero_tickets_defers_without_opening_match_modal() -> None:
    """0/10 票时零盲点顺延下次计划，且 16:00 运行时下次唤醒准确落在当日 22:45。"""
    t_1600 = _shanghai_ms(2026, 12, 20, 16, 0, 0)
    unit, _reg, harness, st = _make_challenge_harness(mode="zero_tickets", now_ms=t_1600)
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.made_progress is False
    assert out.wake_at_ms == _shanghai_ms(2026, 12, 20, 22, 45, 0)
    assert st["picked_rows"] == []
    assert st["rematch_clicks"] == 0


@pytest.mark.asyncio
async def test_league_challenge_soft_preempt_between_tickets_preserves_remaining_drain() -> None:
    """多票执行期间票间安全检查点响应高优软抢占：不提前写 9h 冷却，确保让权后继续清票。"""
    unit, _reg, harness, st = _make_challenge_harness(
        mode="multi_ticket_drain",
        initial_tickets=3,
        should_yield_after_first=True,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.PREEMPTED
    assert out.made_progress is True
    assert st["battles_fought"] == 1
    assert st["tickets"] == 2
    assert read_league_challenge_next_due_ms(harness.ctx.runtime_state) is None


@pytest.mark.asyncio
async def test_league_challenge_partial_failure_does_not_persist_cooldown_or_swallow_tickets() -> None:
    """多票中途第 2 票打开匹配窗失败时：回报真实进展但严禁写 9h 冷却与 pre23 标记，防止吞掉余票。"""
    t_2245 = _shanghai_ms(2026, 12, 20, 22, 45, 0)
    unit, _reg, harness, st = _make_challenge_harness(
        mode="fail_second_ticket_modal",
        initial_tickets=3,
        now_ms=t_2245,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.COMPLETED
    assert out.made_progress is True
    assert st["battles_fought"] == 1
    assert st["tickets"] == 2
    assert read_league_challenge_next_due_ms(harness.ctx.runtime_state) is None
    assert read_league_challenge_pre23_drained_day(harness.ctx.runtime_state) is None


@pytest.mark.asyncio
async def test_league_challenge_post_battle_ticket_ocr_missing_decrements_and_finishes() -> None:
    """战后主面板 OCR 漏读余票时按已验真消耗 1 票推算（1 -> 0），正常收口并写下次唤醒。"""
    t_1400 = _shanghai_ms(2026, 12, 20, 14, 0, 0)
    unit, _reg, harness, st = _make_challenge_harness(
        mode="post_battle_ticket_ocr_missing",
        initial_tickets=1,
        now_ms=t_1400,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.made_progress is True
    assert st["battles_fought"] == 1
    mod_out = harness.ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
    assert isinstance(mod_out, LeagueChallengeResult)
    assert mod_out.tickets_after == 0


@pytest.mark.asyncio
async def test_league_challenge_withdraw_dismisses_lineup_modal_before_red_back() -> None:
    """在「敌方阵容」二级弹窗中止撤退时，先点弹窗外安全区/关闭再走红返回退回干净主界面。"""
    from backend.engine.core.contracts import WithdrawReason

    unit, _reg, harness, st = _make_challenge_harness(mode="single_ticket_drain", initial_tickets=1)
    st["screen"] = "lineup_modal"
    await unit.withdraw(harness.ctx, reason=WithdrawReason.PREEMPTED)
    assert st["screen"] == "hud"
    labels = [lbl for _, _, lbl in st["clicks"]]
    assert any("withdraw_modal_backdrop" in lbl or "withdraw_modal_close_x" in lbl for lbl in labels)
    assert any(lbl.startswith("battle:league:challenge:exit") for lbl in labels)


# ---------------------------------------------------------------------------
# 4. 单模块独立循环唤醒 min(...) 与 RealExecutionEngine 门控隔离回归
# ---------------------------------------------------------------------------


def test_league_challenge_wakeup_candidate_integrated_with_min_and_isolated() -> None:
    now_ms = _shanghai_ms(2026, 12, 20, 16, 0, 0)
    league_chal_due = _shanghai_ms(2026, 12, 20, 22, 45, 0)
    rt = {
        "cooldowns": {
            f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": _shanghai_ms(
                2026, 12, 21, 6, 1, 0
            )
        }
    }
    mod = BattleLeagueModule()
    assert (
        mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt,
                desired_config=_build_league_config(enabled=False, challenge=True),
            )
        )
        is None
    )
    assert (
        mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt,
                desired_config=_build_league_config(enabled=True, challenge=False),
            )
        )
        is None
    )
    cand = mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=now_ms,
            runtime_state=rt,
            desired_config=_build_league_config(enabled=True, challenge=True),
        )
    )
    assert cand is not None and cand.wake_at_ms == league_chal_due

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=now_ms + 8 * 3600 * 1000, source="factory_shortest"),
            cand,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == league_chal_due
    assert winner.source == "league_challenge_due"


def test_real_engine_league_challenge_wakeup_respects_policy_pause_and_degraded(
    tmp_path: Path,
) -> None:
    cfg_on = _build_league_config(enabled=True, challenge=True)
    store_db = StateStore(db_path=tmp_path / "league_challenge_wake.db")
    account_id = _create_test_account(store_db, "挑战唤醒隔离号", cfg_on)
    now_ms = _shanghai_ms(2026, 12, 20, 16, 0, 0)
    next_morning = _shanghai_ms(2026, 12, 21, 6, 1, 0)
    expected_pre23 = _shanghai_ms(2026, 12, 20, 22, 45, 0)

    sink = EngineSink(store_db)
    eng_allowed = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(),
    )
    eng_pure = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            excluded_module_ids=(LEAGUE_MODULE_ID,)
        ),
    )
    rt_on = {"cooldowns": {f"{LEAGUE_MODULE_ID}:{LEAGUE_CHALLENGE_COOLDOWN_KEY}": next_morning}}
    ctx_on = CycleContext(
        account_id=account_id,
        epoch="test-chal-wake-on",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state=rt_on,
        day_key="2026-12-20",
        fact_store=FactStore(),
    )
    ctx_paused = CycleContext(
        account_id=account_id,
        epoch="test-chal-wake-paused",
        sink=sink,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state={**rt_on, "pausedTasks": [LEAGUE_CHALLENGE_TASK_ID]},
        day_key="2026-12-20",
        fact_store=FactStore(),
    )

    class _FakeDegradation:
        def __init__(self, degraded: bool = False) -> None:
            self._degraded = degraded

        def is_task_degraded(self, task_id: str) -> bool:
            return self._degraded and task_id == LEAGUE_CHALLENGE_TASK_ID

    class _FakeSafety:
        def __init__(self, degraded: bool = False) -> None:
            self.degradation = _FakeDegradation(degraded)

    class _FakeSession:
        def __init__(self, ctx: CycleContext, degraded: bool = False) -> None:
            self.modular_ctx = ctx
            self.desired_config = ctx.desired_config
            self.safety = _FakeSafety(degraded)

    def _collect_challenge_wake(eng: RealExecutionEngine, sess: Any) -> int | None:
        cands = [
            c
            for c in eng._collect_registered_module_wakeups(
                sess, now_ms=now_ms, independent_module_loops=True
            )
            if c.task_id == LEAGUE_CHALLENGE_TASK_ID
        ]
        winner = select_earliest_wakeup(cands)
        return winner.wake_at_ms if winner is not None else None

    assert _collect_challenge_wake(eng_allowed, _FakeSession(ctx_on)) == expected_pre23
    assert _collect_challenge_wake(eng_allowed, _FakeSession(ctx_paused)) is None
    assert _collect_challenge_wake(eng_allowed, _FakeSession(ctx_on, degraded=True)) is None
    assert _collect_challenge_wake(eng_pure, _FakeSession(ctx_on)) is None


# ---------------------------------------------------------------------------
# 5. 实机脱敏夹具离线回放（本地 0 skipped；无夹具 CI 自动退回合成帧 0 skipped）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_league_challenge_live_fixture_replay_end_to_end() -> None:
    """使用实机脱敏夹具（`league_challenge_live`）验证双门禁免费/付费像素判据与完整 1 票挑战回放。"""
    fixture_dir = _resolve_league_challenge_fixture_dir()
    frame_map: dict[str, np.ndarray] | None = None
    if fixture_dir is not None:
        modal_free = _load_bgr(fixture_dir / "22_match_modal.png")
        modal_paid = _load_bgr(fixture_dir / "23_after_rematch.png")
        # 校验实机帧上「重新匹配」免费 vs 💎100 付费像素分离度与双门禁拦截
        free_px = count_rematch_cost_strip_white_px(modal_free)
        paid_px = count_rematch_cost_strip_white_px(modal_paid)
        assert free_px is not None and free_px <= LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX
        assert paid_px is not None and paid_px > LEAGUE_REMATCH_FREE_COST_STRIP_MAX_PX
        assert is_rematch_button_free(modal_free, "重新匹配") is True
        # 即使 OCR 漏读 100，像素门禁仍必须拦截付费「重新匹配 💎100」
        assert is_rematch_button_free(modal_paid, "重新匹配") is False
        assert is_rematch_button_free(modal_paid, "重新匹配 100") is False
        # 校验有票红按钮像素远高于阈值且未被判为置灰
        for row in LEAGUE_OPPONENT_ROWS:
            assert (
                count_challenge_btn_red_px(modal_free, row.button_roi)
                >= LEAGUE_ACTIVE_CHALLENGE_RED_MIN_PX
            )
            assert is_challenge_button_disabled(modal_free, row.button_roi) is False

        # 若同时存在 0/10 无票实机灰按钮夹具，校验 4 行全部判为置灰禁点
        probe_zero = fixture_dir.parent / "league_challenge_probe" / "12_after_click_match.png"
        if probe_zero.is_file():
            zero_bgr = _load_bgr(probe_zero)
            for row in LEAGUE_OPPONENT_ROWS:
                assert is_challenge_button_disabled(zero_bgr, row.button_roi) is True

        frame_map = {
            "hud": _load_bgr(fixture_dir / "28_final_hud.png"),
            "main_before": _load_bgr(fixture_dir / "21_league_main.png"),
            "modal_free": modal_free,
            "modal_paid": modal_paid,
            "lineup": _load_bgr(fixture_dir / "24_after_challenge_06s.png"),
            "battle_running": _load_bgr(fixture_dir / "26_battle_t01s.png"),
            "battle_done": _load_bgr(fixture_dir / "26_battle_t05s.png"),
            "main_after": _load_bgr(fixture_dir / "27_after_return.png"),
        }

    default_reg = build_default_module_registry()
    assert LEAGUE_CHALLENGE_TASK_ID in {u.descriptor.task_id for u in default_reg.all_task_units()}
    policy = build_single_module_loop_policy(extra_allowed_module_ids=LEAGUE_ALLOWED_MODULE_IDS)
    assert policy.is_task_allowed(LEAGUE_MODULE_ID, LEAGUE_CHALLENGE_TASK_ID) is True

    t_1622 = _shanghai_ms(2026, 12, 20, 16, 22, 0)
    unit, reg, harness, st = _make_challenge_harness(
        mode="single_ticket_drain",
        initial_tickets=1,
        now_ms=t_1622,
        frame_map=frame_map,
    )
    rep = await harness.runner.run_task_unit(unit, harness.ctx)
    assert rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.made_progress is True
    assert out.wake_at_ms == _shanghai_ms(2026, 12, 20, 22, 45, 0)
    assert st["battles_fought"] == 1
    assert st["tickets"] == 0
    assert st["screen"] == "hud"

    sched = TaskScheduler(registry=reg, cycle_loop_policy=policy)
    cfg_on = _build_league_config(enabled=True, challenge=True, hangup_reward=False)
    cycle_ctx = CycleContext(
        account_id=2,
        epoch="replay-league-challenge-cd",
        sink=None,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state=dict(harness.ctx.runtime_state),
        day_key="2026-12-20",
        ports=harness.bundle.ports,
        fact_store=harness.fact_store,
    )
    await sched.hydrate(cycle_ctx)
    await sched.refresh_eligibility(cycle_ctx)
    assert sched.earliest_any_schedule_wake_ms(now_ms=t_1622) == out.wake_at_ms
