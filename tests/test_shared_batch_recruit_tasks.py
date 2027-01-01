"""英雄/藏品共享批量招募与搜集执行底座、任务闭环与 6 项契约矩阵测试（Issue #320）。

本文件承载独立任务契约矩阵场景，严格不含 skip/skipif/xfail 豁免标记。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import (
    EligibilityView,
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.shared.weekly_policy import (
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    read_weekly_score_record,
)
from backend.engine.modules.antique.free_recruit import (
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    ANTIQUE_FREE_RECRUIT_MODULE_ID,
    AntiqueBatchRecruitTask,
    AntiqueFreeRecruitModule,
    AntiqueFreeRecruitTask,
)
from backend.engine.modules.hero.batch_recruit import (
    HERO_BATCH_RECRUIT_TASK_ID,
    HeroBatchRecruitTask,
)
from backend.engine.modules.hero.free_recruit import (
    HERO_FREE_RECRUIT_MODULE_ID,
    HeroFreeRecruitModule,
    HeroFreeRecruitTask,
)
from backend.engine.shared.recruit import (
    ANTIQUE_TAB_ROI,
    ANTIQUE_TAB_SAFE_PT,
    BATCH_RECRUIT_COOLDOWN_KEY,
    HERO_BOTTOM_TAB_PT,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_ROI,
    HERO_TAB_SAFE_PT,
    RECRUIT_RIGHT_BTN_SAFE_PT,
    RECRUIT_TASK_CHEST_SAFE_PT,
    BatchRecruitRunResult,
    claim_recruit_task_chest_if_ready,
    run_shared_batch_recruit,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.core.contracts import WakeupQueryView, select_earliest_wakeup
from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    REF_WIN_H,
    REF_WIN_W,
)
from backend.vision.ports import CapturedFrame, OcrLine, OperationInterruptedError
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _make_panel_bgr(
    store: VisionTemplateStore,
    *,
    active: str = "hero",
    right_yellow: bool = True,
    right_red_badge: bool = True,
) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    if active == "hero":
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    else:
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)
    if right_yellow:
        hsv[1208:1312, 525:773] = (24, 185, 240)
    if right_red_badge:
        hsv[1200:1232, 742:774] = (2, 210, 220)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
    return bgr


def _make_modal_bgr() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), 38, dtype=np.uint8)


def _register_recruit_panel(
    ocr: Any,
    frame_id: str,
    *,
    target: str,
    batch_size: int = 10,
    balance_text: str | None = None,
    chest_text: str = "400/1000",
) -> None:
    if target == "hero":
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再招募8次必得传说品质英雄", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine(f"招募{batch_size}次", 0.99, (480, 70, 620, 115))])
        ocr.register(
            frame_id,
            "recruit_right_batch_btn",
            [
                OcrLine(f"招募{batch_size}次", 0.99, (80, 40, 220, 82)),
                OcrLine(f"ROTH {batch_size}", 0.96, (90, 90, 200, 122)),
            ],
        )
    else:
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再搜集5次必得史诗品质藏品", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine(f"搜集{batch_size}次", 0.99, (480, 70, 620, 115))])
        ocr.register(
            frame_id,
            "recruit_right_batch_btn",
            [
                OcrLine(f"搜集{batch_size}次", 0.99, (80, 40, 220, 82)),
                OcrLine(f"{batch_size}", 0.96, (120, 90, 190, 122)),
            ],
        )
    if balance_text is not None:
        ocr.register(frame_id, "recruit_ticket_balance", [OcrLine(balance_text, 0.99, (120, 18, 220, 50))])
    if chest_text:
        ocr.register(frame_id, "recruit_task_chest", [OcrLine(chest_text, 0.99, (25, 20, 150, 58))])


def _register_result_continue(
    ocr: Any,
    frame_id: str,
    *,
    target: str,
    continue_size: int,
    balance_text: str | None = None,
) -> None:
    verb = "再招募" if target == "hero" else "再搜集"
    ocr.register(
        frame_id,
        "recruit_result_actions",
        [
            OcrLine("确定", 0.99, (120, 100, 220, 148)),
            OcrLine(f"{verb}{continue_size}次", 0.99, (480, 100, 640, 148)),
        ],
    )
    if balance_text is not None:
        ocr.register(frame_id, "recruit_ticket_balance", [OcrLine(balance_text, 0.99, (120, 18, 220, 50))])


def _register_congrats_modal(ocr: Any, frame_id: str) -> None:
    ocr.register(frame_id, "ad_settlement_header", [OcrLine("恭喜获得", 0.99, (180, 20, 360, 75))])
    ocr.register(frame_id, "ad_settlement_footer", [OcrLine("点击任意区域关闭", 0.99, (150, 10, 420, 55))])


# ---------------------------------------------------------------------------
# 切片 2：共享批量抽执行底座行为测试（Fail-Closed / 连续抽 / #321 / #322 / 宝箱 / 检查点）
# ---------------------------------------------------------------------------


def test_shared_batch_recruit_fail_closed_when_balance_unreadable_or_insufficient() -> None:
    store = VisionTemplateStore()
    panel_bgr = _make_panel_bgr(store, active="hero")

    # 1. 余额 OCR 为空 -> 严格 Fail-Closed，零点击、降级
    h1 = build_contract_offline_context(frames=[("p_empty", panel_bgr)])
    _register_recruit_panel(h1.bundle.ocr, "p_empty", target="hero", batch_size=10, balance_text=None)
    res1 = run_shared_batch_recruit(h1.ctx, target="hero", module_id="hero.recruit")
    assert res1.stop_reason == "balance_unreadable"
    assert res1.cards_consumed == 0
    assert res1.rounds_executed == 0
    assert res1.degraded is True
    assert not h1.bundle.raw_input.clicks

    # 2. 余额 49 < 右按钮 50 连 -> 严格 Fail-Closed，零点击、合法静默完结
    h2 = build_contract_offline_context(frames=[("p_49", panel_bgr)])
    _register_recruit_panel(h2.bundle.ocr, "p_49", target="hero", batch_size=50, balance_text="49")
    res2 = run_shared_batch_recruit(h2.ctx, target="hero", module_id="hero.recruit")
    assert res2.stop_reason == "insufficient_balance"
    assert res2.cards_consumed == 0
    assert res2.initial_balance == 49
    assert res2.remaining_balance == 49
    assert res2.verified_noop is True
    assert res2.degraded is False
    assert not h2.bundle.raw_input.clicks


def test_shared_batch_recruit_continuous_draws_from_result_page_and_tracks_exact_consumption() -> None:
    store = VisionTemplateStore()
    panel_bgr = _make_panel_bgr(store, active="hero")
    modal_bgr = _make_modal_bgr()

    frames = [
        ("p_start_70", panel_bgr),
        ("res_after_50_bal20", modal_bgr),
        ("res_after_10_bal10", modal_bgr),
        ("res_after_10_bal0", modal_bgr),
        ("p_end_0", panel_bgr),
    ]
    h = build_contract_offline_context(frames=frames)
    _register_recruit_panel(h.bundle.ocr, "p_start_70", target="hero", batch_size=50, balance_text="70")
    _register_result_continue(h.bundle.ocr, "res_after_50_bal20", target="hero", continue_size=10, balance_text="20")
    _register_result_continue(h.bundle.ocr, "res_after_10_bal10", target="hero", continue_size=10, balance_text="10")
    _register_result_continue(h.bundle.ocr, "res_after_10_bal0", target="hero", continue_size=10, balance_text="0")
    _register_recruit_panel(h.bundle.ocr, "p_end_0", target="hero", batch_size=10, balance_text="0")

    res: BatchRecruitRunResult = run_shared_batch_recruit(
        h.ctx,
        target="hero",
        module_id="hero.recruit",
        claim_task_chest=False,
    )
    assert res.rounds_executed == 3
    assert res.cards_consumed == 70
    assert res.initial_balance == 70
    assert res.remaining_balance == 0
    assert res.stop_reason == "insufficient_balance"
    assert res.degraded is False
    assert any(ev.verified and ev.delta == 70 for ev in res.action_evidences)
    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
    # 第一下点击必须是右按钮安全点附近（绝不点左按钮 x<400）
    first_click = h.bundle.raw_input.clicks[0]
    assert abs(first_click.x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 12.0
    assert abs(first_click.y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 12.0


def test_shared_batch_recruit_supports_321_target_cards_overshoot_50_and_322_single_round() -> None:
    store = VisionTemplateStore()
    hero_bgr = _make_panel_bgr(store, active="hero")
    antique_bgr = _make_panel_bgr(store, active="antique")
    modal_bgr = _make_modal_bgr()

    # 下游 #321：缺口 30 张但余额 65（右按钮 50 连），allow_overshoot_50=True 允许最后一次 50 连达标即停
    h321 = build_contract_offline_context(
        frames=[
            ("h_65", hero_bgr),
            ("h_res_15", modal_bgr),
            ("h_end_15", hero_bgr),
        ]
    )
    _register_recruit_panel(h321.bundle.ocr, "h_65", target="hero", batch_size=50, balance_text="65")
    _register_result_continue(h321.bundle.ocr, "h_res_15", target="hero", continue_size=10, balance_text="15")
    _register_recruit_panel(h321.bundle.ocr, "h_end_15", target="hero", batch_size=10, balance_text="15")

    res321 = run_shared_batch_recruit(
        h321.ctx,
        target="hero",
        module_id="hero.recruit",
        target_cards=30,
        allow_overshoot_50=True,
    )
    assert res321.rounds_executed == 1
    assert res321.cards_consumed == 50
    assert res321.remaining_balance == 15
    assert res321.stop_reason == "quota_reached"
    h321.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # allow_overshoot_50=False 时，缺口 30 < 右按钮 50 连 -> 零点击停手
    h_no_over = build_contract_offline_context(frames=[("h_no_over", hero_bgr)])
    _register_recruit_panel(h_no_over.bundle.ocr, "h_no_over", target="hero", batch_size=50, balance_text="65")
    res_no_over = run_shared_batch_recruit(
        h_no_over.ctx,
        target="hero",
        module_id="hero.recruit",
        target_cards=30,
        allow_overshoot_50=False,
    )
    assert res_no_over.rounds_executed == 0
    assert res_no_over.cards_consumed == 0
    assert res_no_over.stop_reason == "quota_reached"
    assert not h_no_over.bundle.raw_input.clicks

    # 下游 #322：藏品小步迭代 max_rounds=1，即使结果页仍有足够余额也仅抽 1 轮后退出回面板
    h322 = build_contract_offline_context(
        frames=[
            ("a_80", antique_bgr),
            ("a_res_30", modal_bgr),
            ("a_end_30", antique_bgr),
        ]
    )
    _register_recruit_panel(h322.bundle.ocr, "a_80", target="antique", batch_size=50, balance_text="80")
    _register_result_continue(h322.bundle.ocr, "a_res_30", target="antique", continue_size=10, balance_text="30")
    _register_recruit_panel(h322.bundle.ocr, "a_end_30", target="antique", batch_size=10, balance_text="30")

    res322 = run_shared_batch_recruit(
        h322.ctx,
        target="antique",
        module_id="antique.recruit",
        max_rounds=1,
        claim_task_chest=False,
    )
    assert res322.rounds_executed == 1
    assert res322.cards_consumed == 50
    assert res322.remaining_balance == 30
    assert res322.stop_reason == "max_rounds_reached"
    h322.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_shared_batch_recruit_claims_task_chest_and_dismisses_congrats_modal() -> None:
    store = VisionTemplateStore()
    hero_bgr = _make_panel_bgr(store, active="hero")
    modal_bgr = _make_modal_bgr()

    frames = [
        ("h_start_10", hero_bgr),
        ("h_draw_modal", modal_bgr),
        ("h_after_draw_full_chest", hero_bgr),
        ("h_chest_congrats", modal_bgr),
        ("h_after_chest_reset", hero_bgr),
    ]
    h = build_contract_offline_context(frames=frames)
    _register_recruit_panel(h.bundle.ocr, "h_start_10", target="hero", batch_size=10, balance_text="10", chest_text="990/1000")
    _register_congrats_modal(h.bundle.ocr, "h_draw_modal")
    _register_recruit_panel(h.bundle.ocr, "h_after_draw_full_chest", target="hero", batch_size=10, balance_text="0", chest_text="1000/1000")
    _register_congrats_modal(h.bundle.ocr, "h_chest_congrats")
    _register_recruit_panel(h.bundle.ocr, "h_after_chest_reset", target="hero", batch_size=10, balance_text="0", chest_text="0/1000")

    res = run_shared_batch_recruit(
        h.ctx,
        target="hero",
        module_id="hero.recruit",
        claim_task_chest=True,
    )
    assert res.rounds_executed == 1
    assert res.cards_consumed == 10
    assert res.remaining_balance == 0
    assert res.chest_claims == 1
    assert res.chest_points_before == (1000, 1000)
    assert res.chest_points_after == (0, 1000)
    assert any(ev.kind == "hero_recruit_task_chest_claimed" and ev.verified for ev in res.action_evidences)
    assert any(
        abs(c.x - RECRUIT_TASK_CHEST_SAFE_PT[0]) <= 10.0 and abs(c.y - RECRUIT_TASK_CHEST_SAFE_PT[1]) <= 10.0
        for c in h.bundle.raw_input.clicks
    )
    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 独立 helper 调用（未达标时零点击）
    h_inc = build_contract_offline_context(frames=[("inc_chest", hero_bgr)])
    _register_recruit_panel(h_inc.bundle.ocr, "inc_chest", target="hero", batch_size=10, balance_text="0", chest_text="842/1000")
    init_f = h_inc.bundle.window.capture_frame()
    _f, claims, pts_b, pts_a, evs = claim_recruit_task_chest_if_ready(
        h_inc.ctx,
        target="hero",
        module_id="hero.recruit",
        current_frame=init_f,
    )
    assert claims == 0
    assert pts_b == (842, 1000) and pts_a == (842, 1000)
    assert evs == ()
    assert not h_inc.bundle.raw_input.clicks


def test_shared_batch_recruit_respects_soft_preempt_hard_interrupt_and_diamond_prompt_guard() -> None:
    store = VisionTemplateStore()
    hero_bgr = _make_panel_bgr(store, active="hero")
    modal_bgr = _make_modal_bgr()

    # 1. 内层软抢占：第 1 轮抽完后触发抢占 -> 停止第 2 轮并保留第 1 轮成果
    frames_p = [
        ("p1_70", hero_bgr),
        ("p1_res_20", modal_bgr),
        ("p1_back_20", hero_bgr),
    ]
    hp = build_contract_offline_context(frames=frames_p)
    _register_recruit_panel(hp.bundle.ocr, "p1_70", target="hero", batch_size=50, balance_text="70")
    _register_result_continue(hp.bundle.ocr, "p1_res_20", target="hero", continue_size=10, balance_text="20")
    _register_recruit_panel(hp.bundle.ocr, "p1_back_20", target="hero", batch_size=10, balance_text="20")

    hp.ctx._preempt_check_fn = lambda: len(hp.bundle.raw_input.clicks) >= 1

    res_p = run_shared_batch_recruit(hp.ctx, target="hero", module_id="hero.recruit")
    assert res_p.preempted is True
    assert res_p.rounds_executed == 1
    assert res_p.cards_consumed == 50
    assert res_p.stop_reason == "preempted"
    hp.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. 外层硬中断（人工退让）-> 零点击直接抛出 OperationInterruptedError
    hh = build_contract_offline_context(frames=[("h_int", hero_bgr)])
    _register_recruit_panel(hh.bundle.ocr, "h_int", target="hero", batch_size=10, balance_text="20")
    hh.bundle.activity_monitor.trigger_human_input("manual_mouse_move")
    with pytest.raises(OperationInterruptedError):
        run_shared_batch_recruit(hh.ctx, target="hero", module_id="hero.recruit")
    assert not hh.bundle.raw_input.clicks

    # 3. 钻石补齐弹窗拦截 -> 立刻熔断停手，绝不点购买钻石
    hd = build_contract_offline_context(
        frames=[
            ("d_start", hero_bgr),
            ("d_diamond_modal", modal_bgr),
        ]
    )
    _register_recruit_panel(hd.bundle.ocr, "d_start", target="hero", batch_size=10, balance_text="10")
    hd.bundle.ocr.register("d_diamond_modal", "recruit_dialog_guard", [OcrLine("招募卡不足，是否消耗200钻石补齐", 0.99, (40, 200, 560, 260))])

    res_d = run_shared_batch_recruit(hd.ctx, target="hero", module_id="hero.recruit")
    assert res_d.stop_reason == "diamond_prompt_guard"
    assert res_d.cards_consumed == 0
    assert res_d.degraded is True
    # 仅点了一次右按钮后见到钻石提示即停手，绝无第二次点击
    assert len(hd.bundle.raw_input.clicks) == 1
    hd.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


# ---------------------------------------------------------------------------
# 切片 3：独立自治任务 E2E、周活动门控协同、最短唤醒与 6 项契约矩阵
# ---------------------------------------------------------------------------


def _shanghai_ts_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_paid_config(
    *,
    hero_enabled: bool = True,
    hero_paid: bool = True,
    hero_task: bool = True,
    antique_master: bool = True,
    antique_enabled: bool = True,
    antique_paid: bool = True,
    weekly_enabled: bool = False,
    weekly_hero: bool = False,
    weekly_antique: bool = False,
    time_range: dict[str, str] | None = None,
) -> dict[str, Any]:
    tr = time_range or {"start": "08:00", "end": "22:00"}
    return {
        "hero": {
            "recruit": {
                "enabled": hero_enabled,
                "paid": hero_paid,
                "task": hero_task,
            }
        },
        "antique": {
            "enabled": antique_master,
            "recruit": {
                "enabled": antique_enabled,
                "paid": antique_paid,
            },
        },
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "hero": {
                    "enabled": weekly_hero,
                    "timeRange": dict(tr),
                    "stopCondition": "time",
                    "scoreTarget": "unlimited",
                    "customScore": None,
                },
                "antique": {
                    "enabled": weekly_antique,
                    "timeRange": dict(tr),
                    "stopCondition": "time",
                    "scoreTarget": "unlimited",
                    "customScore": None,
                },
            }
        },
    }


def _build_batch_recruit_task_harness(
    *,
    target: str,
    mode: str,  # "draw_and_chest" | "insufficient_noop" | "balance_unreadable"
    now_ms: int = 1_782_000_000_000,
    desired_config: dict[str, Any] | None = None,
    preempt_after_enter: bool = False,
) -> tuple[Any, Any, ModuleRegistry, Any, dict[str, Any]]:
    store = VisionTemplateStore()
    hud_bgr = synthesize_clean_hud_frame(store)
    hero_main_bgr = synthesize_non_hud_frame(store, with_red_back=True)
    hero_panel_bgr = _make_panel_bgr(store, active="hero")
    antique_panel_bgr = _make_panel_bgr(store, active="antique")
    modal_bgr = _make_modal_bgr()

    cfg = desired_config or _make_paid_config()
    mod = HeroFreeRecruitModule() if target == "hero" else AntiqueFreeRecruitModule()
    unit = (
        HeroBatchRecruitTask(module_id=HERO_FREE_RECRUIT_MODULE_ID)
        if target == "hero"
        else AntiqueBatchRecruitTask(module_id=ANTIQUE_FREE_RECRUIT_MODULE_ID)
    )
    reg = ModuleRegistry((mod,))

    state: dict[str, Any] = {
        "screen": "hud",
        "balance": 50 if mode == "draw_and_chest" else (5 if mode == "insufficient_noop" else None),
        "chest_full": target == "hero" and mode == "draw_and_chest",
        "draw_clicks": 0,
        "chest_clicks": 0,
        "dismiss_clicks": 0,
        "preempt_now": False,
        "frame_seq": 0,
    }

    harness = build_contract_offline_context(
        frames=[("init_hud", hud_bgr)],
        desired_config=cfg,
        start_wall_ms=now_ms,
        registry=reg,
        preempt_check_fn=(lambda: bool(state["preempt_now"])) if preempt_after_enter else None,
    )

    def _cap() -> CapturedFrame:
        state["frame_seq"] += 1
        fid = f"dyn_{state['screen']}_{state['frame_seq']}"
        scr = state["screen"]
        if scr == "hud":
            bgr = hud_bgr
        elif scr == "hero_main":
            bgr = hero_main_bgr
            harness.bundle.ocr.register(
                fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (100, 40, 354, 116))]
            )
        elif scr == "recruit_hero":
            bgr = hero_panel_bgr
            bal = state["balance"]
            bsize = 50 if (bal is not None and bal >= 50) else 10
            chest_txt = "1000/1000" if state["chest_full"] else "200/1000"
            _register_recruit_panel(
                harness.bundle.ocr,
                fid,
                target="hero",
                batch_size=bsize,
                balance_text=str(bal) if bal is not None else None,
                chest_text=chest_txt,
            )
        elif scr == "recruit_antique":
            bgr = antique_panel_bgr
            bal = state["balance"]
            bsize = 50 if (bal is not None and bal >= 50) else 10
            _register_recruit_panel(
                harness.bundle.ocr,
                fid,
                target="antique",
                batch_size=bsize,
                balance_text=str(bal) if bal is not None else None,
                chest_text="300/600",
            )
        elif scr == "draw_modal":
            bgr = modal_bgr
            _register_congrats_modal(harness.bundle.ocr, fid)
        elif scr == "chest_modal":
            bgr = modal_bgr
            _register_congrats_modal(harness.bundle.ocr, fid)
        else:
            bgr = modal_bgr
        return CapturedFrame(frame_bgr=bgr, timestamp_s=float(state["frame_seq"]), frame_id=fid)

    orig_click = harness.bundle.raw_input.click

    def _on_click(x: float, y: float, **kwargs: Any) -> Any:
        out = orig_click(x, y, **kwargs)
        scr = state["screen"]
        if scr == "hud" and abs(x - HERO_BOTTOM_TAB_PT[0]) <= 30 and abs(y - HERO_BOTTOM_TAB_PT[1]) <= 30:
            state["screen"] = "hero_main"
        elif scr == "hero_main" and abs(x - HERO_RECRUIT_ENTER_SAFE_PT[0]) <= 40 and abs(y - HERO_RECRUIT_ENTER_SAFE_PT[1]) <= 40:
            state["screen"] = "recruit_hero"
            if preempt_after_enter and target == "hero":
                state["preempt_now"] = True
        elif scr in ("recruit_hero", "recruit_antique") and abs(x - ANTIQUE_TAB_SAFE_PT[0]) <= 40 and abs(y - ANTIQUE_TAB_SAFE_PT[1]) <= 40:
            state["screen"] = "recruit_antique"
            if preempt_after_enter and target == "antique":
                state["preempt_now"] = True
        elif scr in ("recruit_hero", "recruit_antique") and abs(x - HERO_TAB_SAFE_PT[0]) <= 40 and abs(y - HERO_TAB_SAFE_PT[1]) <= 40:
            state["screen"] = "recruit_hero"
        elif scr in ("recruit_hero", "recruit_antique") and abs(x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 40 and abs(y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 40:
            state["draw_clicks"] += 1
            if state["balance"] is not None:
                cost = 50 if state["balance"] >= 50 else 10
                state["balance"] = max(0, state["balance"] - cost)
            state["screen"] = "draw_modal"
        elif scr == "recruit_hero" and abs(x - RECRUIT_TASK_CHEST_SAFE_PT[0]) <= 40 and abs(y - RECRUIT_TASK_CHEST_SAFE_PT[1]) <= 40:
            state["chest_clicks"] += 1
            state["chest_full"] = False
            state["screen"] = "chest_modal"
        elif scr in ("draw_modal", "chest_modal") and abs(x - CONGRATS_SAFE_BLANK_PT[0]) <= 50 and abs(y - CONGRATS_SAFE_BLANK_PT[1]) <= 50:
            state["dismiss_clicks"] += 1
            state["screen"] = f"recruit_{target}"
        elif abs(x - RED_BACK_PT[0]) <= 30 and abs(y - RED_BACK_PT[1]) <= 30:
            if scr in ("recruit_hero", "recruit_antique"):
                state["screen"] = "hero_main"
            else:
                state["screen"] = "hud"
        return out

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _on_click  # type: ignore[method-assign]
    return mod, unit, reg, harness, state


@pytest.mark.asyncio
async def test_hero_and_antique_paid_tasks_run_e2e_without_weekly_gating_and_project_cards() -> None:
    # 1. 英雄付费批量招募（未开周活动门控）：50 连 + 顺手领积分宝箱 + 规范撤退 + 卡片投影
    now_ms = _shanghai_ts_ms(2026, 7, 1, 14, 0)  # 周三，周活动门控关闭 -> 正常放行
    hero_mod, hero_unit, _reg, hh, h_state = _build_batch_recruit_task_harness(
        target="hero",
        mode="draw_and_chest",
        now_ms=now_ms,
    )
    rep = await hh.runner.run_task_unit(hero_unit, hh.ctx)
    outcome = rep.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert h_state["draw_clicks"] == 1
    assert h_state["chest_clicks"] == 1
    assert h_state["screen"] == "hud"
    hh.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    card = hero_mod.build_card(hh.ctx)  # type: ignore[arg-type]
    assert card is not None
    assert any("招募卡" in str(item.get("label", "")) or "批量" in str(item.get("label", "")) for item in card.kv_list)

    # 2. 藏品付费批量搜集（未开周活动门控）：50 连 + 规范撤退 + 卡片投影
    ant_mod, ant_unit, _areg, ah, a_state = _build_batch_recruit_task_harness(
        target="antique",
        mode="draw_and_chest",
        now_ms=now_ms,
    )
    arep = await ah.runner.run_task_unit(ant_unit, ah.ctx)
    aout = arep.pipeline_report.outcome
    assert aout.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert aout.made_progress is True
    assert a_state["draw_clicks"] == 1
    assert a_state["chest_clicks"] == 0
    assert a_state["screen"] == "hud"
    ah.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    acard = ant_mod.build_card(ah.ctx)  # type: ignore[arg-type]
    assert acard is not None
    assert any("藏品券" in str(item.get("label", "")) or "批量" in str(item.get("label", "")) for item in acard.kv_list)


@pytest.mark.asyncio
async def test_weekly_gating_suppresses_paid_tasks_on_non_event_days_and_allows_on_event_day() -> None:
    # 2026-07-01 为周三，2026-07-05 为周日
    wed_10 = _shanghai_ts_ms(2026, 7, 1, 10, 0)
    sun_10 = _shanghai_ts_ms(2026, 7, 5, 10, 0)
    sun_08 = _shanghai_ts_ms(2026, 7, 5, 8, 0)
    next_wed_08 = _shanghai_ts_ms(2026, 7, 8, 8, 0)

    cfg = _make_paid_config(
        weekly_enabled=True,
        weekly_hero=True,
        weekly_antique=True,
        time_range={"start": "08:00", "end": "22:00"},
    )
    hero_paid = HeroBatchRecruitTask()
    hero_free = HeroFreeRecruitTask()
    ant_paid = AntiqueBatchRecruitTask()
    ant_free = AntiqueFreeRecruitTask()

    # 1. 周三：英雄付费被抑制至周日 08:00（英雄纯免费不受影响）；藏品付费在周三窗口放行
    wed_view = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg,
        now_ms=wed_10,
        runtime_state={},
        daily_ledger={},
    )
    el_hp_wed = hero_paid.evaluate_eligibility(wed_view)
    assert el_hp_wed.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_hp_wed.wake_at_ms == sun_08
    assert hero_free.evaluate_eligibility(wed_view).status is TaskEligibilityStatus.RUNNABLE
    assert ant_paid.evaluate_eligibility(wed_view).status is TaskEligibilityStatus.RUNNABLE

    # 2. 周日：藏品付费被抑制至下周三 08:00（藏品纯免费不受影响）；英雄付费在周日窗口放行且累加估算积分
    sun_view = EligibilityView(
        account_id=1,
        day_key="2026-07-05",
        desired_config=cfg,
        now_ms=sun_10,
        runtime_state={},
        daily_ledger={},
    )
    el_ap_sun = ant_paid.evaluate_eligibility(sun_view)
    assert el_ap_sun.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_ap_sun.wake_at_ms == next_wed_08
    assert ant_free.evaluate_eligibility(sun_view).status is TaskEligibilityStatus.RUNNABLE
    assert hero_paid.evaluate_eligibility(sun_view).status is TaskEligibilityStatus.RUNNABLE

    # 3. 周日窗口内执行英雄 50 连：自动向 activity.weekly 当日台账累加 50 * 60 = 3000 估算积分
    _hm, h_unit, _hreg, hh, _hs = _build_batch_recruit_task_harness(
        target="hero",
        mode="draw_and_chest",
        now_ms=sun_10,
        desired_config=cfg,
    )
    hrep = await hh.runner.run_task_unit(h_unit, hh.ctx)
    assert hrep.pipeline_report.outcome.made_progress is True
    rec = read_weekly_score_record("hero", day_key="2026-07-05", ctx=hh.ctx)
    assert rec.estimated_score == 50 * HERO_RECRUIT_CARD_WEEKLY_SCORE

    # 4. 队列静止最短唤醒同时感知免费与付费任务冷却/周活动对齐唤醒点
    recruit_mods = (HeroFreeRecruitModule(), AntiqueFreeRecruitModule())
    view_cd = WakeupQueryView(
        now_ms=wed_10,
        runtime_state={
            "cooldowns": {
                f"{HERO_FREE_RECRUIT_MODULE_ID}:{BATCH_RECRUIT_COOLDOWN_KEY}": wed_10 + 600_000,
            }
        },
        desired_config=_make_paid_config(
            hero_enabled=True,
            hero_paid=True,
            antique_master=False,
            weekly_enabled=False,
        ),
    )
    earliest = select_earliest_wakeup(m.resolve_next_wakeup(view_cd) for m in recruit_mods)
    assert earliest is not None and earliest.wake_at_ms == wed_10 + 600_000

    # 开启周活动门控后，周三下英雄付费对齐唤醒点为周日 08:00
    view_weekly = WakeupQueryView(
        now_ms=wed_10,
        runtime_state={},
        desired_config=_make_paid_config(
            hero_enabled=True,
            hero_paid=True,
            antique_master=False,
            weekly_enabled=True,
            weekly_hero=True,
            time_range={"start": "08:00", "end": "22:00"},
        ),
    )
    earliest_weekly = select_earliest_wakeup(
        m.resolve_next_wakeup(view_weekly) for m in recruit_mods
    )
    assert earliest_weekly is not None and earliest_weekly.wake_at_ms == sun_08


def _build_batch_recruit_contract_scenario(target: str) -> TaskContractScenario:
    task_id = HERO_BATCH_RECRUIT_TASK_ID if target == "hero" else ANTIQUE_BATCH_RECRUIT_TASK_ID

    def _normal() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_batch_recruit_task_harness(target=target, mode="draw_and_chest")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_batch_recruit_task_harness(target=target, mode="insufficient_noop")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_batch_recruit_task_harness(target=target, mode="balance_unreadable")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_batch_recruit_task_harness(
            target=target,
            mode="draw_and_chest",
            preempt_after_enter=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_batch_recruit_task_harness(target=target, mode="draw_and_chest")
        return ContractCaseSetup(unit=unit, harness=h, registry=reg)

    return TaskContractScenario(
        task_id=task_id,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("target", ["hero", "antique"])
@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_batch_recruit_6_item_contract_matrix(target: str, case_id: str) -> None:
    run_contract_matrix_case(_build_batch_recruit_contract_scenario(target), case_id)


def test_default_registry_exposes_paid_batch_recruit_tasks_and_priority_groups() -> None:
    reg = build_default_module_registry()
    hero_td = reg.get_task(HERO_BATCH_RECRUIT_TASK_ID)
    ant_td = reg.get_task(ANTIQUE_BATCH_RECRUIT_TASK_ID)
    assert hero_td is not None and ant_td is not None
    assert hero_td.default_tier is PriorityTier.P3
    assert ant_td.default_tier is PriorityTier.P3
    assert hero_td.priority_group == "hero.recruit:free"
    assert ant_td.priority_group == "antique.recruit:free"
    assert "hero.recruit.paid" in hero_td.implemented_config_paths
    assert "hero.recruit.task" in hero_td.implemented_config_paths
    assert "antique.recruit.paid" in ant_td.implemented_config_paths


def test_shared_batch_recruit_allows_final_10_pull_overshoot_for_sunday_16000_and_20000_targets() -> None:
    """Spec #1（#321 AC3-4）：270 张冲 16,000（需 267 张）与 340 张冲 20,000（需 334 张），末次缺口 < 10 须允许最后一次 10 连直接达标。"""
    store = VisionTemplateStore()
    hero_bgr = _make_panel_bgr(store, active="hero")
    modal_bgr = _make_modal_bgr()

    # 1. 270 张冲 16,000 分（ceil(16000/60) = 267 张）：5×50 + 2×10 = 270 张（末次缺口 7 < 10，余额 10 须执行最后一次 10 连）
    h16k = build_contract_offline_context(
        frames=[
            ("p_270", hero_bgr),
            ("r_220", modal_bgr),
            ("r_170", modal_bgr),
            ("r_120", modal_bgr),
            ("r_70", modal_bgr),
            ("r_20", modal_bgr),
            ("r_10", modal_bgr),
            ("r_0", modal_bgr),
            ("p_0", hero_bgr),
        ]
    )
    _register_recruit_panel(h16k.bundle.ocr, "p_270", target="hero", batch_size=50, balance_text="270")
    _register_result_continue(h16k.bundle.ocr, "r_220", target="hero", continue_size=50, balance_text="220")
    _register_result_continue(h16k.bundle.ocr, "r_170", target="hero", continue_size=50, balance_text="170")
    _register_result_continue(h16k.bundle.ocr, "r_120", target="hero", continue_size=50, balance_text="120")
    _register_result_continue(h16k.bundle.ocr, "r_70", target="hero", continue_size=50, balance_text="70")
    _register_result_continue(h16k.bundle.ocr, "r_20", target="hero", continue_size=10, balance_text="20")
    _register_result_continue(h16k.bundle.ocr, "r_10", target="hero", continue_size=10, balance_text="10")
    _register_result_continue(h16k.bundle.ocr, "r_0", target="hero", continue_size=10, balance_text="0")
    _register_recruit_panel(h16k.bundle.ocr, "p_0", target="hero", batch_size=10, balance_text="0")

    res16k = run_shared_batch_recruit(
        h16k.ctx,
        target="hero",
        module_id="hero.recruit",
        target_cards=267,
        allow_overshoot_50=True,
        claim_task_chest=False,
    )
    assert res16k.cards_consumed == 270
    assert res16k.cards_consumed * HERO_RECRUIT_CARD_WEEKLY_SCORE == 16_200
    assert res16k.rounds_executed == 7
    assert res16k.remaining_balance == 0
    assert res16k.stop_reason == "quota_reached"
    h16k.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 2. 340 张冲 20,000 分（ceil(20000/60) = 334 张）：6×50 + 4×10 = 340 张（末次缺口 4 < 10，余额 10 须执行最后一次 10 连）
    h20k = build_contract_offline_context(
        frames=[
            ("q_340", hero_bgr),
            ("qr_290", modal_bgr),
            ("qr_240", modal_bgr),
            ("qr_190", modal_bgr),
            ("qr_140", modal_bgr),
            ("qr_90", modal_bgr),
            ("qr_40", modal_bgr),
            ("qr_30", modal_bgr),
            ("qr_20", modal_bgr),
            ("qr_10", modal_bgr),
            ("qr_0", modal_bgr),
            ("q_0", hero_bgr),
        ]
    )
    _register_recruit_panel(h20k.bundle.ocr, "q_340", target="hero", batch_size=50, balance_text="340")
    for fid, bal in (("qr_290", "290"), ("qr_240", "240"), ("qr_190", "190"), ("qr_140", "140"), ("qr_90", "90")):
        _register_result_continue(h20k.bundle.ocr, fid, target="hero", continue_size=50, balance_text=bal)
    for fid, bal in (("qr_40", "40"), ("qr_30", "30"), ("qr_20", "20"), ("qr_10", "10"), ("qr_0", "0")):
        _register_result_continue(h20k.bundle.ocr, fid, target="hero", continue_size=10, balance_text=bal)
    _register_recruit_panel(h20k.bundle.ocr, "q_0", target="hero", batch_size=10, balance_text="0")

    res20k = run_shared_batch_recruit(
        h20k.ctx,
        target="hero",
        module_id="hero.recruit",
        target_cards=334,
        allow_overshoot_50=True,
        claim_task_chest=False,
    )
    assert res20k.cards_consumed == 340
    assert res20k.cards_consumed * HERO_RECRUIT_CARD_WEEKLY_SCORE == 20_400
    assert res20k.rounds_executed == 10
    assert res20k.remaining_balance == 0
    assert res20k.stop_reason == "quota_reached"
    h20k.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_shared_batch_recruit_exits_result_page_to_main_panel_when_50_drops_balance_into_10_to_49() -> None:
    """Spec #2（#320 AC3）：余额 60 张先 50 连后结果页仍显「再招募50次」且余额 10，须退回主面板切 10 连续抽至总耗 60 张。"""
    store = VisionTemplateStore()
    hero_bgr = _make_panel_bgr(store, active="hero")
    modal_bgr = _make_modal_bgr()

    h = build_contract_offline_context(
        frames=[
            ("p_60", hero_bgr),         # 主面板：右按钮 50 连，余额 60
            ("res_50_bal10", modal_bgr),# 结果页：续抽按钮仍显示 50 连，余额落入 10 (10 <= 10 < 50)
            ("p_10", hero_bgr),         # 退回主面板：游戏已自动切换右按钮为 10 连，余额 10
            ("res_10_bal0", modal_bgr), # 10 连结果页：余额 0
            ("p_0", hero_bgr),          # 收尾退回主面板：余额 0
        ]
    )
    _register_recruit_panel(h.bundle.ocr, "p_60", target="hero", batch_size=50, balance_text="60")
    _register_result_continue(h.bundle.ocr, "res_50_bal10", target="hero", continue_size=50, balance_text="10")
    _register_recruit_panel(h.bundle.ocr, "p_10", target="hero", batch_size=10, balance_text="10")
    _register_result_continue(h.bundle.ocr, "res_10_bal0", target="hero", continue_size=10, balance_text="0")
    _register_recruit_panel(h.bundle.ocr, "p_0", target="hero", batch_size=10, balance_text="0")

    res = run_shared_batch_recruit(
        h.ctx,
        target="hero",
        module_id="hero.recruit",
        claim_task_chest=False,
    )
    assert res.rounds_executed == 2
    assert res.cards_consumed == 60
    assert res.initial_balance == 60
    assert res.remaining_balance == 0
    assert res.stop_reason == "insufficient_balance"
    assert res.degraded is False
    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


