"""周三藏品培养策略、降档止损、小步迭代闭环与 6 项契约矩阵测试（Issue #322）。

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
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    evaluate_weekly_gating,
    read_weekly_score_record,
    record_weekly_verified_score,
)
from backend.engine.modules.antique._cultivation_policy import (
    ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET,
    ANTIQUE_WEEKLY_STOP_LOSS_FLOOR,
    is_antique_activate_enabled,
    is_antique_cultivation_enabled,
    is_antique_upgrade_enabled,
    plan_antique_weekly_cultivation,
)
from backend.engine.modules.antique._cultivation_vision import (
    ANTIQUE_DETAIL_ACTION_BADGE_ROI,
    ANTIQUE_DETAIL_ACTION_BTN_ROI,
    ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT,
    ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI,
    ANTIQUE_DETAIL_NEXT_PAGE_ROI,
    ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT,
    ANTIQUE_LIST_CARD_SLOTS,
)
from backend.engine.modules.antique.cultivation import (
    ANTIQUE_CULTIVATION_TASK_ID,
    AntiqueCoreModule,
    AntiqueCultivationTask,
)
from backend.engine.modules.antique.free_recruit import AntiqueFreeRecruitTask
from backend.engine.modules.hero._batch_recruit_vision import RECRUIT_RIGHT_BTN_SAFE_PT
from backend.engine.modules.hero.ad_recruit import ANTIQUE_TAB_ROI, HERO_TAB_ROI
from backend.engine.modules.hero.batch_recruit import AntiqueBatchRecruitTask
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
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


def _ts_ms(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_antique_config(
    *,
    antique_enabled: bool = True,
    upgrade: bool = True,
    activate: bool = True,
    recruit_enabled: bool = True,
    recruit_paid: bool = True,
    weekly_enabled: bool = True,
    weekly_antique: bool = True,
    stop_condition: str = "score",
    score_target: str = "24000",
    custom_score: int | None = None,
    time_range: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "antique": {
            "enabled": antique_enabled,
            "upgrade": upgrade,
            "activate": activate,
            "suit": {
                "enabled": True,
                "activate": True,
                "levelUp": True,
            },
            "recruit": {
                "enabled": recruit_enabled,
                "paid": recruit_paid,
            },
        },
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "antique": {
                    "enabled": weekly_antique,
                    "timeRange": time_range or {"start": "00:00", "end": "24:00"},
                    "stopCondition": stop_condition,
                    "scoreTarget": score_target,
                    "customScore": custom_score,
                },
            }
        },
    }


def test_antique_cultivation_switches_respect_master_gate() -> None:
    """模块总开关关闭时，即使开启周活动与升星/激活开关也绝不越权放行。"""
    off_master = _make_antique_config(antique_enabled=False, upgrade=True, activate=True)
    assert is_antique_cultivation_enabled(off_master) is False
    assert is_antique_upgrade_enabled(off_master) is False
    assert is_antique_activate_enabled(off_master) is False

    off_both = _make_antique_config(antique_enabled=True, upgrade=False, activate=False)
    assert is_antique_cultivation_enabled(off_both) is False

    only_upgrade = _make_antique_config(antique_enabled=True, upgrade=True, activate=False)
    assert is_antique_cultivation_enabled(only_upgrade) is True
    assert is_antique_upgrade_enabled(only_upgrade) is True
    assert is_antique_activate_enabled(only_upgrade) is False

    only_activate = _make_antique_config(antique_enabled=True, upgrade=False, activate=True)
    assert is_antique_cultivation_enabled(only_activate) is True
    assert is_antique_upgrade_enabled(only_activate) is False
    assert is_antique_activate_enabled(only_activate) is True


def test_weekly_antique_tier_downgrade_and_16000_stop_loss() -> None:
    """周三 stopCondition=score 按 24000 -> 20000 -> 16000 自动降档，不足 16,000 分整包止损一分不动；unlimited 豁免。"""
    # 2026-07-01 为周三
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    per_ticket = ANTIQUE_TICKET_CONSERVATIVE_SCORE_PER_TICKET
    assert ANTIQUE_WEEKLY_STOP_LOSS_FLOOR == 16_000
    assert per_ticket > 0

    # 1. 目标 24000，确定性升星 12000 + 藏品券期望 >= 12000 -> 按 24000 执行不降档
    cfg_24k = _make_antique_config(stop_condition="score", score_target="24000")
    dec_24k = evaluate_weekly_gating("antique", now_ms=wed_10, desired_config=cfg_24k)
    plan_24k = plan_antique_weekly_cultivation(
        dec_24k,
        deterministic_starup_score=12_000,
        ticket_balance=12_000 // per_ticket + 10,
        paid_recruit_enabled=True,
    )
    assert plan_24k.should_proceed is True
    assert plan_24k.effective_target_score == 24_000
    assert plan_24k.downgraded is False
    assert plan_24k.stop_loss_triggered is False

    # 2. 目标 24000，总预估 21,000 -> 自动降档至 20,000
    plan_down_20k = plan_antique_weekly_cultivation(
        dec_24k,
        deterministic_starup_score=16_000,
        ticket_balance=5_000 // per_ticket,
        paid_recruit_enabled=True,
    )
    assert plan_down_20k.should_proceed is True
    assert plan_down_20k.effective_target_score == 20_000
    assert plan_down_20k.downgraded is True
    assert plan_down_20k.stop_loss_triggered is False

    # 3. 目标 24000，总预估 17,500 -> 自动降档至 16,000
    plan_down_16k = plan_antique_weekly_cultivation(
        dec_24k,
        deterministic_starup_score=15_000,
        ticket_balance=2_500 // per_ticket,
        paid_recruit_enabled=True,
    )
    assert plan_down_16k.should_proceed is True
    assert plan_down_16k.effective_target_score == 16_000
    assert plan_down_16k.downgraded is True
    assert plan_down_16k.stop_loss_triggered is False

    # 4. 目标 24000 / 16000，总预估 15,800 (< 16,000) -> 触发 16,000 整包止损，一分不动
    plan_stop = plan_antique_weekly_cultivation(
        dec_24k,
        deterministic_starup_score=10_000,
        ticket_balance=5_800 // per_ticket,
        paid_recruit_enabled=True,
    )
    assert plan_stop.should_proceed is False
    assert plan_stop.stop_loss_triggered is True
    assert plan_stop.effective_target_score is None
    assert plan_stop.reason == "weekly_antique_stop_loss_below_16000"

    # 5. 若用户关闭藏品券搜集（paid_recruit_enabled=False），藏品券不计入期望分，即使有 1000 张券也不乐观放行
    plan_no_paid = plan_antique_weekly_cultivation(
        dec_24k,
        deterministic_starup_score=12_000,
        ticket_balance=1000,
        paid_recruit_enabled=False,
    )
    assert plan_no_paid.should_proceed is False
    assert plan_no_paid.stop_loss_triggered is True
    assert plan_no_paid.expected_ticket_score == 0

    # 6. scoreTarget == "unlimited" 时豁免 16,000 止损底线，有多少升多少
    cfg_unlim = _make_antique_config(stop_condition="score", score_target="unlimited")
    dec_unlim = evaluate_weekly_gating("antique", now_ms=wed_10, desired_config=cfg_unlim)
    plan_unlim = plan_antique_weekly_cultivation(
        dec_unlim,
        deterministic_starup_score=600,
        ticket_balance=0,
        paid_recruit_enabled=False,
    )
    assert plan_unlim.should_proceed is True
    assert plan_unlim.stop_loss_triggered is False
    assert plan_unlim.effective_target_score is None

    # 7. stopCondition == "time" 时同样豁免 16,000 止损底线
    cfg_time = _make_antique_config(stop_condition="time")
    dec_time = evaluate_weekly_gating("antique", now_ms=wed_10, desired_config=cfg_time)
    plan_time = plan_antique_weekly_cultivation(
        dec_time,
        deterministic_starup_score=400,
        ticket_balance=0,
        paid_recruit_enabled=False,
    )
    assert plan_time.should_proceed is True
    assert plan_time.stop_loss_triggered is False


# ---------------------------------------------------------------------------
# Slice 3: 自治任务闭环、非周三抑制、16,000 整包止损、小步迭代、卡片投影与 6 项契约矩阵
# ---------------------------------------------------------------------------


def _paint_hsv_rect(
    bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    hsv_val: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = roi
    patch = np.empty((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    patch[:, :] = hsv_val
    bgr[y1:y2, x1:x2] = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)


def _stamp_red_back(bgr: np.ndarray, store: VisionTemplateStore) -> np.ndarray:
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
    return bgr


def _make_list_bgr(
    store: VisionTemplateStore,
    ready_slots: dict[int, str],
) -> np.ndarray:
    quality_hsv = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 210, 235),
        "RED": (2, 200, 220),
    }
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 48, dtype=np.uint8)
    for idx, qcode in ready_slots.items():
        slot = ANTIQUE_LIST_CARD_SLOTS[idx]
        _paint_hsv_rect(img, slot.quality_border_roi, quality_hsv[qcode])
        _paint_hsv_rect(img, slot.red_badge_roi, (2, 220, 230))
        _paint_hsv_rect(img, slot.progress_bar_roi, (60, 200, 215))
    return _stamp_red_back(img, store)


def _make_detail_bgr(
    store: VisionTemplateStore,
    *,
    quality_color: str = "ORANGE",
    auto_exchange_checked: bool = False,
    red_badge: bool = True,
    btn_color: str = "blue",
    has_next_arrow: bool = False,
) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 42, dtype=np.uint8)
    quality_hsv = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 210, 235),
        "RED": (2, 200, 220),
    }
    _paint_hsv_rect(img, (200, 310, 680, 370), quality_hsv[quality_color])
    if auto_exchange_checked:
        _paint_hsv_rect(img, ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI, (60, 210, 225))
    else:
        _paint_hsv_rect(img, ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI, (0, 10, 75))
    btn_map = {"blue": (108, 190, 225), "gray": (0, 12, 120)}
    _paint_hsv_rect(img, ANTIQUE_DETAIL_ACTION_BTN_ROI, btn_map[btn_color])
    bx1, by1, bx2, by2 = ANTIQUE_DETAIL_ACTION_BTN_ROI
    _paint_hsv_rect(img, (bx1 + 110, by1 + 35, bx2 - 110, by2 - 35), (0, 10, 245))
    if red_badge:
        _paint_hsv_rect(img, ANTIQUE_DETAIL_ACTION_BADGE_ROI, (2, 220, 235))
    if has_next_arrow:
        nx1, ny1, nx2, ny2 = ANTIQUE_DETAIL_NEXT_PAGE_ROI
        _paint_hsv_rect(img, (nx1 + 12, ny1 + 30, nx2 - 10, ny2 - 30), (22, 160, 235))
    return _stamp_red_back(img, store)


def _make_antique_recruit_panel_bgr(store: VisionTemplateStore) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
    hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)
    hsv[1208:1312, 525:773] = (24, 185, 240)
    hsv[1200:1232, 742:774] = (2, 210, 220)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return _stamp_red_back(bgr, store)


def _register_list_ocr(ocr: Any, fid: str, card_ratios: dict[int, str] | None = None) -> None:
    ocr.register(fid, "antique_list_header", [OcrLine("藏品总加成", 0.99, (40, 20, 260, 65))])
    ocr.register(fid, "antique_list_bottom", [OcrLine("藏品", 0.99, (80, 30, 180, 75))])
    for idx, ratio_txt in (card_ratios or {}).items():
        ocr.register(fid, f"antique_card_{idx}", [OcrLine(ratio_txt, 0.99, (20, 10, 120, 40))])


def _register_detail_ocr(
    ocr: Any,
    fid: str,
    *,
    title: str,
    shard_ratio: str,
    action_text: str = "升星",
    guard_text: str = "升星属性加成",
) -> None:
    ocr.register(fid, "antique_detail_header", [OcrLine(title, 0.99, (40, 20, 320, 70))])
    ocr.register(fid, "antique_detail_shard_bar", [OcrLine(shard_ratio, 0.99, (180, 30, 340, 80))])
    ocr.register(fid, "antique_detail_auto_exchange", [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))])
    ocr.register(fid, "antique_detail_action_btn", [OcrLine(action_text, 0.99, (140, 30, 280, 85))])
    ocr.register(fid, "antique_detail_guard", [OcrLine(guard_text, 0.99, (80, 100, 360, 145))])


def _register_antique_recruit_ocr(
    ocr: Any,
    fid: str,
    *,
    batch_size: int = 10,
    balance_text: str = "30",
) -> None:
    ocr.register(fid, "recruit_pity_band", [OcrLine("再搜集5次必得史诗品质藏品", 0.99, (40, 20, 450, 60))])
    ocr.register(fid, "recruit_cta_band", [OcrLine(f"搜集{batch_size}次", 0.99, (480, 70, 620, 115))])
    ocr.register(
        fid,
        "recruit_right_batch_btn",
        [
            OcrLine(f"搜集{batch_size}次", 0.99, (80, 40, 220, 82)),
            OcrLine(f"{batch_size}", 0.96, (120, 90, 190, 122)),
        ],
    )
    ocr.register(fid, "recruit_ticket_balance", [OcrLine(balance_text, 0.99, (120, 18, 220, 50))])


def test_non_wednesday_suppresses_cultivation_and_paid_recruit_while_free_runs() -> None:
    """非周三启用周活动时完全抑制藏品升星/激活与藏品券搜集并精准对齐下个周三，纯免费搜集正常放行。"""
    # 2026-07-02 为周四，下周三为 2026-07-08 08:00
    thu_10 = _ts_ms(2026, 7, 2, 10, 0)
    next_wed_08 = _ts_ms(2026, 7, 8, 8, 0)
    cfg = _make_antique_config(
        weekly_enabled=True,
        weekly_antique=True,
        time_range={"start": "08:00", "end": "22:00"},
    )
    thu_view = EligibilityView(
        account_id=1,
        day_key="2026-07-02",
        desired_config=cfg,
        now_ms=thu_10,
        runtime_state={},
        daily_ledger={},
    )
    cult_task = AntiqueCultivationTask()
    paid_task = AntiqueBatchRecruitTask()
    free_task = AntiqueFreeRecruitTask()

    el_cult = cult_task.evaluate_eligibility(thu_view)
    assert el_cult.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_cult.wake_at_ms == next_wed_08

    el_paid = paid_task.evaluate_eligibility(thu_view)
    assert el_paid.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_paid.wake_at_ms == next_wed_08

    assert free_task.evaluate_eligibility(thu_view).status is TaskEligibilityStatus.RUNNABLE

    # 周三活动窗口内：cultivation 放行，paid_recruit 自动礼让避免一口气抽光藏品券
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    wed_view = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg,
        now_ms=wed_10,
        runtime_state={},
        daily_ledger={},
    )
    assert cult_task.evaluate_eligibility(wed_view).status is TaskEligibilityStatus.RUNNABLE
    el_paid_wed = paid_task.evaluate_eligibility(wed_view)
    assert el_paid_wed.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_paid_wed.reason == "weekly_antique_delegated_to_cultivation"


@pytest.mark.asyncio
async def test_wednesday_stop_loss_below_16000_holds_all_shards_and_tickets() -> None:
    """周三 stopCondition=score 预估总分不足 16,000 时，连同已有专属碎片一并憋到下周三，零升星零抽券。"""
    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_ready = _make_list_bgr(store, {0: "ORANGE", 1: "PURPLE"})
    hero_main = synthesize_non_hud_frame(store, with_red_back=True)
    recruit_panel = _make_antique_recruit_panel_bgr(store)

    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    next_wed_08 = _ts_ms(2026, 7, 8, 8, 0)
    cfg = _make_antique_config(
        stop_condition="score",
        score_target="24000",
        time_range={"start": "08:00", "end": "22:00"},
    )

    frames = [
        ("hud_pre", hud),
        ("list_enter", list_ready),  # enter 进列表页，扫出 600+400 = 1000 分
        ("hud_before_bal", hud),  # 退回 HUD 查券余额
        ("hero_main", hero_main),
        ("recruit_bal_check", recruit_panel),  # 只读查余额：100 张券 -> 期望 2500 分，总计 3500 < 16000
        ("hud_exit", hud),
    ]
    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h = build_contract_offline_context(
        frames=frames,
        registry=reg,
        desired_config=cfg,
        start_wall_ms=wed_10,
    )
    _register_list_ocr(h.bundle.ocr, "list_enter", {0: "25/20", 1: "15/10"})
    h.bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    _register_antique_recruit_ocr(h.bundle.ocr, "recruit_bal_check", batch_size=50, balance_text="100")

    rep = await h.runner.run_task_unit(unit, h.ctx)
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is False
    assert rep.pipeline_report.outcome.wake_at_ms == next_wed_08

    # 一分不动：绝不点击升星按钮，绝不点击右按钮抽券，台账积分为 0
    clicks = [(c.x, c.y) for c in h.bundle.raw_input.clicks]
    assert not any(
        abs(x - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[0]) <= 20
        and abs(y - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[1]) <= 20
        for x, y in clicks
    )
    assert not any(
        abs(x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 20
        and abs(y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 20
        for x, y in clicks
    )
    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
    rec = read_weekly_score_record("antique", day_key="2026-07-01", ctx=h.ctx)
    assert rec.estimated_score == 0


@pytest.mark.asyncio
async def test_wednesday_small_step_iteration_starup_then_1_round_recruit_then_starup_stops_on_target() -> None:
    """周三小步迭代省券闭环：先消化已有专属碎片升星（含右侧 > 翻页）→ 抽 1 轮右按钮 → 回藏品页消化新碎片达标即停。"""
    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_round1 = _make_list_bgr(store, {0: "ORANGE"})
    detail_r1_card1 = _make_detail_bgr(store, quality_color="ORANGE", has_next_arrow=True)
    detail_r1_card1_after = _make_detail_bgr(store, quality_color="ORANGE", red_badge=False, has_next_arrow=True)
    detail_r1_card2 = _make_detail_bgr(store, quality_color="PURPLE", has_next_arrow=False)
    detail_r1_card2_after = _make_detail_bgr(store, quality_color="PURPLE", red_badge=False, has_next_arrow=False)
    hero_main = synthesize_non_hud_frame(store, with_red_back=True)
    recruit_before = _make_antique_recruit_panel_bgr(store)
    recruit_after = _make_antique_recruit_panel_bgr(store)
    list_round2 = _make_list_bgr(store, {0: "RED"})
    detail_r2_card = _make_detail_bgr(store, quality_color="RED", has_next_arrow=False)
    detail_r2_card_after = _make_detail_bgr(store, quality_color="RED", red_badge=False, has_next_arrow=False)

    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    # 预先已有 14,600 估算积分，目标 16,000（差 1,400 分）：
    # Round 1 升星橙(600) + 右侧 > 翻页激活紫(400) = +1,000 -> 15,600（仍差 400）
    # Step 2 藏品券右按钮只抽 1 轮 10 连（余额 80 -> 70，不一次抽光！）
    # Step 3 回藏品页消化新爆出红藏品升星(+600) -> 16,200 >= 16,000 达标即停！
    cfg = _make_antique_config(
        stop_condition="score",
        score_target="16000",
        time_range={"start": "08:00", "end": "22:00"},
    )
    pre_ledger = {
        "dayKey": "2026-07-01",
        "moduleStates": {
            "activity.weekly": {
                "antique": {
                    "dayKey": "2026-07-01",
                    "estimatedScore": 14_600,
                    "actionCount": 25,
                    "breakdown": {"upgrade_orange": 25},
                }
            }
        },
    }

    frames = [
        ("hud_pre", hud),
        ("list_r1", list_round1),  # enter + 扫描 600 分 -> 需要查券判断是否能达 16,000
        ("hud_bal", hud),
        ("hero_bal", hero_main),
        ("rec_bal", recruit_before),  # 余额 80 张 -> 期望 2000 分，14600+600+2000=17200 >= 16000 可行！
        ("hud_back_r1", hud),
        ("list_r1_exec", list_round1),  # Step 1 回列表点入首张卡片
        ("det_r1_c1", detail_r1_card1),  # 三重防呆通过 -> 点升星 (+600 -> 15200)
        ("det_r1_c1_after", detail_r1_card1_after),  # 碎片消耗验真 -> 点右侧 > 翻页
        ("det_r1_c2", detail_r1_card2),  # 翻页到紫藏品激活 (+400 -> 15600)
        ("det_r1_c2_after", detail_r1_card2_after),  # 无下一页 -> 退回 HUD
        ("hud_before_rec", hud),
        ("hero_rec", hero_main),
        ("rec_draw_before", recruit_before),  # Step 2 藏品券右按钮只抽 1 轮 (10 连)
        ("rec_draw_after", recruit_after),  # 余额 80 -> 70 验真，因 max_rounds=1 立刻停手！
        ("hud_before_r2", hud),
        ("list_r2", list_round2),  # Step 3 回到藏品列表页消化新产出的红藏品
        ("det_r2_c1", detail_r2_card),  # 红藏品升星 (+600 -> 16200 >= 16000 达标即停!)
        ("det_r2_c1_after", detail_r2_card_after),
        ("hud_exit", hud),
    ]

    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h = build_contract_offline_context(
        frames=frames,
        registry=reg,
        desired_config=cfg,
        start_wall_ms=wed_10,
        daily_ledger=pre_ledger,
    )
    _register_list_ocr(h.bundle.ocr, "list_r1", {0: "25/20"})
    _register_list_ocr(h.bundle.ocr, "list_r1_exec", {0: "25/20"})
    _register_list_ocr(h.bundle.ocr, "list_r2", {0: "20/20"})
    h.bundle.ocr.register("hero_bal", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    h.bundle.ocr.register("hero_rec", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    _register_antique_recruit_ocr(h.bundle.ocr, "rec_bal", batch_size=10, balance_text="80")
    _register_antique_recruit_ocr(h.bundle.ocr, "rec_draw_before", batch_size=10, balance_text="80")
    _register_antique_recruit_ocr(h.bundle.ocr, "rec_draw_after", batch_size=10, balance_text="70")
    _register_detail_ocr(h.bundle.ocr, "det_r1_c1", title="黄金罗盘 传说", shard_ratio="25/20", action_text="升星")
    _register_detail_ocr(h.bundle.ocr, "det_r1_c1_after", title="黄金罗盘 传说", shard_ratio="5/30", action_text="升星")
    _register_detail_ocr(h.bundle.ocr, "det_r1_c2", title="深海怀表 史诗", shard_ratio="20/20", action_text="激活")
    _register_detail_ocr(h.bundle.ocr, "det_r1_c2_after", title="深海怀表 史诗", shard_ratio="0/20", action_text="升星")
    _register_detail_ocr(h.bundle.ocr, "det_r2_c1", title="亚特兰蒂斯圣杯 超凡", shard_ratio="20/20", action_text="升星")
    _register_detail_ocr(h.bundle.ocr, "det_r2_c1_after", title="亚特兰蒂斯圣杯 超凡", shard_ratio="0/30", action_text="升星")

    rep = await h.runner.run_task_unit(unit, h.ctx)
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is True
    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 验证右按钮批量抽仅点击了 1 轮（绝未一口气抽光 80 张券！）
    recruit_clicks = [
        c
        for c in h.bundle.raw_input.clicks
        if abs(c.x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 20
        and abs(c.y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 20
    ]
    assert len(recruit_clicks) == 1

    # 验证触发了同页右侧 > 翻页遍历
    next_page_clicks = [
        c
        for c in h.bundle.raw_input.clicks
        if abs(c.x - ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT[0]) <= 20
        and abs(c.y - ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT[1]) <= 20
    ]
    assert len(next_page_clicks) >= 1

    # 验证当日估算积分精准累加为 14600 + 600 + 400 + 600 = 16200，且达标后卡片展示「估算积分」与真值「面板积分」自动切换
    rec = read_weekly_score_record("antique", day_key="2026-07-01", ctx=h.ctx)
    assert rec.estimated_score == 16_200

    card_est = mod.build_card(h.ctx)  # type: ignore[arg-type]
    assert card_est is not None
    kv_labels_est = {kv["label"]: kv["value"] for kv in card_est.kv_list}
    assert "周活动（估算积分）" in kv_labels_est
    assert "16200/16000" in kv_labels_est["周活动（估算积分）"]

    # 二期真值注入后自动显示「面板积分」
    await record_weekly_verified_score(
        h.ctx, "antique", verified_score=16_500, now_ms=wed_10 + 1000
    )
    card_truth = mod.build_card(h.ctx)  # type: ignore[arg-type]
    assert card_truth is not None
    kv_labels_truth = {kv["label"]: kv["value"] for kv in card_truth.kv_list}
    assert "周活动（面板积分）" in kv_labels_truth
    assert "16500/16000" in kv_labels_truth["周活动（面板积分）"]


def _build_antique_cultivation_contract_scenario() -> TaskContractScenario:
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    daily_cfg = _make_antique_config(weekly_enabled=False, weekly_antique=False)

    def _normal(*, preempt: bool = False) -> ContractCaseSetup:
        store = VisionTemplateStore()
        hud = synthesize_clean_hud_frame(store)
        list_f = _make_list_bgr(store, {0: "ORANGE"})
        det_before = _make_detail_bgr(store, quality_color="ORANGE")
        det_after = _make_detail_bgr(store, quality_color="ORANGE", red_badge=False)
        mod = AntiqueCoreModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry((mod,))
        h = build_contract_offline_context(
            frames=[
                ("hud_pre", hud),
                ("list_in", list_f),
                ("det_before", det_before),
                ("det_after", det_after),
                ("hud_out", hud),
            ],
            registry=reg,
            desired_config=daily_cfg,
            start_wall_ms=wed_10,
            preempt_check_fn=(lambda: True) if preempt else None,
        )
        _register_list_ocr(h.bundle.ocr, "list_in", {0: "25/20"})
        _register_detail_ocr(h.bundle.ocr, "det_before", title="黄金罗盘 传说", shard_ratio="25/20")
        _register_detail_ocr(h.bundle.ocr, "det_after", title="黄金罗盘 传说", shard_ratio="5/30")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        store = VisionTemplateStore()
        hud = synthesize_clean_hud_frame(store)
        list_empty = _make_list_bgr(store, {})
        mod = AntiqueCoreModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry((mod,))
        h = build_contract_offline_context(
            frames=[("hud_pre", hud), ("list_empty", list_empty), ("hud_out", hud)],
            registry=reg,
            desired_config=daily_cfg,
            start_wall_ms=wed_10,
        )
        _register_list_ocr(h.bundle.ocr, "list_empty", {})
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        store = VisionTemplateStore()
        hud = synthesize_clean_hud_frame(store)
        list_f = _make_list_bgr(store, {0: "ORANGE"})
        det_same = _make_detail_bgr(store, quality_color="ORANGE")
        mod = AntiqueCoreModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry((mod,))
        h = build_contract_offline_context(
            frames=[
                ("hud_pre", hud),
                ("list_in", list_f),
                ("det_same_1", det_same),
                ("det_same_2", det_same),
                ("det_same_3", det_same),
                ("hud_out", hud),
            ],
            registry=reg,
            desired_config=daily_cfg,
            start_wall_ms=wed_10,
        )
        _register_list_ocr(h.bundle.ocr, "list_in", {0: "25/20"})
        for fid in ("det_same_1", "det_same_2", "det_same_3"):
            _register_detail_ocr(h.bundle.ocr, fid, title="黄金罗盘 传说", shard_ratio="25/20")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        setup = _normal(preempt=True)
        return ContractCaseSetup(
            unit=setup.unit,
            harness=setup.harness,
            registry=setup.registry,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal()
        return ContractCaseSetup(unit=setup.unit, harness=setup.harness, registry=setup.registry)

    return TaskContractScenario(
        task_id=ANTIQUE_CULTIVATION_TASK_ID,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_antique_cultivation_6_item_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_build_antique_cultivation_contract_scenario(), case_id)


@pytest.mark.asyncio
async def test_e2e_guards_block_auto_exchange_checked_exp_upgrade_and_suit_tab() -> None:
    """端到端守卫：自动兑换勾选、藏品经验升级与套装页签均绝对零业务点击且不虚报进度。"""
    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_ready = _make_list_bgr(store, {0: "ORANGE"})
    det_checked = _make_detail_bgr(store, auto_exchange_checked=True)
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    daily_cfg = _make_antique_config(weekly_enabled=False, weekly_antique=False)

    # 1. 详情页右下 [x] 自动兑换已勾选 -> 绝不点击升星按钮
    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h_chk = build_contract_offline_context(
        frames=[("hud_pre", hud), ("list_in", list_ready), ("det_chk", det_checked), ("hud_out", hud)],
        registry=reg,
        desired_config=daily_cfg,
        start_wall_ms=wed_10,
    )
    _register_list_ocr(h_chk.bundle.ocr, "list_in", {0: "25/20"})
    _register_detail_ocr(h_chk.bundle.ocr, "det_chk", title="黄金罗盘 传说", shard_ratio="25/20")
    rep_chk = await h_chk.runner.run_task_unit(unit, h_chk.ctx)
    assert rep_chk.pipeline_report.outcome.made_progress is False
    assert not any(
        abs(c.x - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[0]) <= 20
        and abs(c.y - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[1]) <= 20
        for c in h_chk.bundle.raw_input.clicks
    )

    # 2. 误入「藏品套装」页签 -> 进场验真直接拦停，绝不触碰 antique.suit
    h_suit = build_contract_offline_context(
        frames=[("hud_pre", hud), ("suit_tab", list_ready), ("hud_out", hud)],
        registry=reg,
        desired_config=daily_cfg,
        start_wall_ms=wed_10,
    )
    h_suit.bundle.ocr.register("suit_tab", "antique_list_header", [OcrLine("藏品套装 大师徽章", 0.99, (40, 20, 320, 65))])
    h_suit.bundle.ocr.register("suit_tab", "antique_list_bottom", [OcrLine("套装", 0.99, (380, 30, 480, 75))])
    rep_suit = await h_suit.runner.run_task_unit(unit, h_suit.ctx)
    assert rep_suit.pipeline_report.outcome.made_progress is False
    assert not any(
        abs(c.x - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[0]) <= 20
        and abs(c.y - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[1]) <= 20
        for c in h_suit.bundle.raw_input.clicks
    )


@pytest.mark.asyncio
async def test_wednesday_downgrade_from_24000_to_16000_stops_at_16000_and_unlimited_bypasses_floor() -> None:
    """目标 24000 自动降档至 16000 后达 16000 即停不浪费券；unlimited 模式 600 分也正常执行不触发止损。"""
    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_f = _make_list_bgr(store, {0: "ORANGE"})
    det_before = _make_detail_bgr(store, quality_color="ORANGE")
    det_after = _make_detail_bgr(store, quality_color="ORANGE", red_badge=False)
    hero_main = synthesize_non_hud_frame(store, with_red_back=True)
    recruit_panel = _make_antique_recruit_panel_bgr(store)
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)

    # 1. 目标 24000，已有 15,600 + 确定性橙 600 + 100 券(2500) = 18,700 -> 自动降档至 16,000，升完橙(16,200)直接达标停手 0 抽券！
    cfg_24k = _make_antique_config(stop_condition="score", score_target="24000")
    pre_ledger = {
        "dayKey": "2026-07-01",
        "moduleStates": {
            "activity.weekly": {
                "antique": {
                    "dayKey": "2026-07-01",
                    "estimatedScore": 15_600,
                    "actionCount": 26,
                    "breakdown": {},
                }
            }
        },
    }
    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h_down = build_contract_offline_context(
        frames=[
            ("hud_pre", hud),
            ("list_r1", list_f),
            ("hud_bal", hud),
            ("hero_bal", hero_main),
            ("rec_bal", recruit_panel),
            ("hud_back", hud),
            ("list_exec", list_f),
            ("det_b", det_before),
            ("det_a", det_after),
            ("hud_out", hud),
        ],
        registry=reg,
        desired_config=cfg_24k,
        start_wall_ms=wed_10,
        daily_ledger=pre_ledger,
    )
    _register_list_ocr(h_down.bundle.ocr, "list_r1", {0: "25/20"})
    _register_list_ocr(h_down.bundle.ocr, "list_exec", {0: "25/20"})
    h_down.bundle.ocr.register("hero_bal", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    _register_antique_recruit_ocr(h_down.bundle.ocr, "rec_bal", batch_size=50, balance_text="100")
    _register_detail_ocr(h_down.bundle.ocr, "det_b", title="黄金罗盘 传说", shard_ratio="25/20")
    _register_detail_ocr(h_down.bundle.ocr, "det_a", title="黄金罗盘 传说", shard_ratio="5/30")

    rep_down = await h_down.runner.run_task_unit(unit, h_down.ctx)
    assert rep_down.pipeline_report.outcome.made_progress is True
    assert read_weekly_score_record("antique", day_key="2026-07-01", ctx=h_down.ctx).estimated_score == 16_200
    # 降档至 16,000 后升星直接达标 -> 0 次点击抽卡按钮！
    assert not any(
        abs(c.x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 20
        and abs(c.y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 20
        for c in h_down.bundle.raw_input.clicks
    )

    # 2. scoreTarget == "unlimited" 时 600 分不触发 16,000 止损，直接升星并记录 600 估算积分
    cfg_unlim = _make_antique_config(
        stop_condition="score",
        score_target="unlimited",
        recruit_paid=False,
    )
    h_unlim = build_contract_offline_context(
        frames=[("hud_pre", hud), ("list_u", list_f), ("det_ub", det_before), ("det_ua", det_after), ("hud_out", hud)],
        registry=reg,
        desired_config=cfg_unlim,
        start_wall_ms=wed_10,
    )
    _register_list_ocr(h_unlim.bundle.ocr, "list_u", {0: "25/20"})
    _register_detail_ocr(h_unlim.bundle.ocr, "det_ub", title="黄金罗盘 传说", shard_ratio="25/20")
    _register_detail_ocr(h_unlim.bundle.ocr, "det_ua", title="黄金罗盘 传说", shard_ratio="5/30")
    rep_unlim = await h_unlim.runner.run_task_unit(unit, h_unlim.ctx)
    assert rep_unlim.pipeline_report.outcome.made_progress is True
    assert read_weekly_score_record("antique", day_key="2026-07-01", ctx=h_unlim.ctx).estimated_score == 600


def test_capability_matrix_exposes_weekly_antique_and_excludes_suit_and_hidden_weekly() -> None:
    """ADR-0029：透出 activity.weekly.antique.*、antique.upgrade、antique.activate；绝不启用 antique.suit 与隐藏 .weekly。"""
    from backend.engine.core.registry import build_default_module_registry
    from backend.engine.three_module_loop import (
        compute_shortest_production_wake_at_ms,
        resolve_earliest_antique_cultivation_due_ms,
    )

    reg = build_default_module_registry()
    td = reg.get_task(ANTIQUE_CULTIVATION_TASK_ID)
    assert td is not None
    assert td.default_tier is PriorityTier.P3
    paths = set(td.implemented_config_paths)
    for expected in (
        "antique.enabled",
        "antique.upgrade",
        "antique.activate",
        "activity.weekly.enabled",
        "activity.weekly.antique.enabled",
        "activity.weekly.antique.timeRange",
        "activity.weekly.antique.stopCondition",
        "activity.weekly.antique.scoreTarget",
        "activity.weekly.antique.customScore",
    ):
        assert expected in paths
    for forbidden in (
        "antique.suit.enabled",
        "antique.suit.activate",
        "antique.suit.levelUp",
        "antique.weekly.enabled",
        "antique.weekly.targetScore",
    ):
        assert forbidden not in paths

    # 非周三多等待源最短唤醒精准对齐下周三 timeRange.start
    thu_10 = _ts_ms(2026, 7, 2, 10, 0)
    next_wed_08 = _ts_ms(2026, 7, 8, 8, 0)
    cfg = _make_antique_config(time_range={"start": "08:00", "end": "22:00"})
    due = resolve_earliest_antique_cultivation_due_ms(None, desired_config=cfg, now_ms=thu_10)
    assert due == next_wed_08
    wake_ms, src = compute_shortest_production_wake_at_ms(
        now_ms=thu_10,
        earliest_production_ms=None,
        earliest_antique_cultivation_ms=due,
    )
    assert wake_ms == next_wed_08
    assert src == "antique_cultivation_due"


@pytest.mark.asyncio
async def test_wednesday_ticket_balance_read_failure_retries_with_short_cooldown_not_stop_loss() -> None:
    """Spec #6a（#320 AC2 / #322 AC3）：周三查藏品券余额失败（OCR 读不到）绝不按 ticket_balance=0 误锁整包止损至下周三，而是 Fail-Closed 短冷却重试。"""
    from backend.engine.modules.antique._cultivation_policy import (
        ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S,
        read_antique_cultivation_next_due_ms,
        read_antique_cultivation_weekly_aligned_due_ms,
    )

    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_ready = _make_list_bgr(store, {0: "ORANGE"})
    hero_main = synthesize_non_hud_frame(store, with_red_back=True)
    recruit_panel = _make_antique_recruit_panel_bgr(store)

    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    next_wed_08 = _ts_ms(2026, 7, 8, 8, 0)
    cfg = _make_antique_config(
        stop_condition="score",
        score_target="24000",
        time_range={"start": "08:00", "end": "22:00"},
    )
    frames = [
        ("hud_pre", hud),
        ("list_enter", list_ready),
        ("hud_before_bal", hud),
        ("hero_main", hero_main),
        ("recruit_bal_unreadable", recruit_panel),  # 故意不注册 recruit_ticket_balance -> 读券失败
        ("hud_exit", hud),
    ]
    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h = build_contract_offline_context(
        frames=frames,
        registry=reg,
        desired_config=cfg,
        start_wall_ms=wed_10,
    )
    _register_list_ocr(h.bundle.ocr, "list_enter", {0: "25/20"})
    h.bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    # 搜集页只注册面板锚点，不注册余额 -> probe_ticket_balance 返回 verified=False / balance=None
    h.bundle.ocr.register("recruit_bal_unreadable", "recruit_pity_band", [OcrLine("再搜集5次必得史诗品质藏品", 0.99, (40, 20, 450, 60))])
    h.bundle.ocr.register("recruit_bal_unreadable", "recruit_cta_band", [OcrLine("搜集10次", 0.99, (480, 70, 620, 115))])

    rep = await h.runner.run_task_unit(unit, h.ctx)
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.made_progress is False
    assert rep.pipeline_report.outcome.wake_at_ms is not None
    # 严禁误锁至下周三！必须是短冷却重试（~30 分钟）
    assert rep.pipeline_report.outcome.wake_at_ms < next_wed_08
    assert abs(rep.pipeline_report.outcome.wake_at_ms - (wed_10 + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000)) <= 60_000

    snap = h.ctx.get_module_output(ANTIQUE_CULTIVATION_TASK_ID)
    assert snap is not None
    assert snap.stop_loss_triggered is False
    assert snap.verified is False
    assert "余额" in snap.summary

    assert read_antique_cultivation_next_due_ms(h.ctx.runtime_state) == rep.pipeline_report.outcome.wake_at_ms
    assert read_antique_cultivation_weekly_aligned_due_ms(h.ctx.runtime_state) is None
    # 零升星、零抽券
    clicks = [(c.x, c.y) for c in h.bundle.raw_input.clicks]
    assert not any(
        abs(x - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[0]) <= 20
        and abs(y - ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[1]) <= 20
        for x, y in clicks
    )
    assert not any(
        abs(x - RECRUIT_RIGHT_BTN_SAFE_PT[0]) <= 20
        and abs(y - RECRUIT_RIGHT_BTN_SAFE_PT[1]) <= 20
        for x, y in clicks
    )


@pytest.mark.asyncio
async def test_wednesday_hot_config_update_unlocks_stale_aligned_due_and_stop_loss() -> None:
    """Spec #6b（#322 AC3）：周三热改配置（提前 timeRange.start、切换 unlimited、调整 scoreTarget/customScore）须立即清除过期 aligned_due 解锁调度。"""
    from backend.engine.modules.antique._cultivation_policy import (
        ANTIQUE_CORE_MODULE_ID,
        ANTIQUE_CULTIVATION_COOLDOWN_KEY,
        ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY,
        resolve_antique_cultivation_due_ms,
    )

    task = AntiqueCultivationTask()
    wed_10 = _ts_ms(2026, 7, 1, 10, 0)
    wed_18 = _ts_ms(2026, 7, 1, 18, 0)
    next_wed_08 = _ts_ms(2026, 7, 8, 8, 0)

    # 场景 1：先前因 timeRange=18:00-22:00 落盘 aligned_due=周三18:00，热改提前 timeRange.start 至 08:00 -> 立即解锁 RUNNABLE
    stale_before_window_rt = {
        "cooldowns": {
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_COOLDOWN_KEY}": wed_18,
            f"{ANTIQUE_CORE_MODULE_ID}:{ANTIQUE_CULTIVATION_WEEKLY_ALIGNED_KEY}": wed_18,
        }
    }
    cfg_earlier = _make_antique_config(
        stop_condition="score",
        score_target="24000",
        time_range={"start": "08:00", "end": "22:00"},
    )
    view_earlier = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg_earlier,
        now_ms=wed_10,
        runtime_state=stale_before_window_rt,
        daily_ledger={},
    )
    assert task.evaluate_eligibility(view_earlier).status is TaskEligibilityStatus.RUNNABLE
    assert (
        resolve_antique_cultivation_due_ms(
            None,
            runtime_state=stale_before_window_rt,
            desired_config=cfg_earlier,
            now_ms=wed_10,
        )
        is None
    )

    # 场景 2：周三触发 16,000 整包止损后落盘对齐下周三 -> 原配置保持休眠；热改 scoreTarget=unlimited 或 customScore 后立即解锁 RUNNABLE
    store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(store)
    list_ready = _make_list_bgr(store, {0: "ORANGE"})
    hero_main = synthesize_non_hud_frame(store, with_red_back=True)
    recruit_panel = _make_antique_recruit_panel_bgr(store)
    mod = AntiqueCoreModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry((mod,))
    h = build_contract_offline_context(
        frames=[
            ("hud_pre", hud),
            ("list_enter", list_ready),
            ("hud_bal", hud),
            ("hero_main", hero_main),
            ("rec_bal", recruit_panel),
            ("hud_out", hud),
        ],
        registry=reg,
        desired_config=cfg_earlier,
        start_wall_ms=wed_10,
    )
    _register_list_ocr(h.bundle.ocr, "list_enter", {0: "25/20"})
    h.bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (80, 30, 260, 80))])
    _register_antique_recruit_ocr(h.bundle.ocr, "rec_bal", batch_size=50, balance_text="100")

    rep = await h.runner.run_task_unit(unit, h.ctx)
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.wake_at_ms == next_wed_08

    # 原配置不变：继续休眠至下周三 08:00
    view_same = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg_earlier,
        now_ms=wed_10 + 60_000,
        runtime_state=h.ctx.runtime_state,
        daily_ledger=h.ctx.daily_ledger,
    )
    el_same = task.evaluate_eligibility(view_same)
    assert el_same.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_same.wake_at_ms == next_wed_08

    # 热改为 unlimited -> 立即解锁 RUNNABLE
    cfg_unlim = _make_antique_config(
        stop_condition="score",
        score_target="unlimited",
        time_range={"start": "08:00", "end": "22:00"},
    )
    view_unlim = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg_unlim,
        now_ms=wed_10 + 60_000,
        runtime_state=h.ctx.runtime_state,
        daily_ledger=h.ctx.daily_ledger,
    )
    assert task.evaluate_eligibility(view_unlim).status is TaskEligibilityStatus.RUNNABLE

    # 热改为 customScore=10000 -> 立即解锁 RUNNABLE
    cfg_custom = _make_antique_config(
        stop_condition="score",
        score_target="custom",
        custom_score=10_000,
        time_range={"start": "08:00", "end": "22:00"},
    )
    view_custom = EligibilityView(
        account_id=1,
        day_key="2026-07-01",
        desired_config=cfg_custom,
        now_ms=wed_10 + 60_000,
        runtime_state=h.ctx.runtime_state,
        daily_ledger=h.ctx.daily_ledger,
    )
    assert task.evaluate_eligibility(view_custom).status is TaskEligibilityStatus.RUNNABLE

