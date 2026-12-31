"""周日英雄培育阶梯降档止损算法、零万能碎片升星遍历与三段式省卡编排测试（Issue #321）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    evaluate_weekly_gating,
    read_weekly_score_record,
)
from backend.engine.modules.hero._star_up_vision import (
    HERO_DETAIL_NEXT_ARROW_SAFE_PT,
    HERO_DETAIL_QUALITY_ROI,
    HERO_STARUP_AUTO_EXCHANGE_BOX_ROI,
    HERO_STARUP_BTN_BADGE_ROI,
    HERO_STARUP_BTN_ROI,
    HERO_STARUP_BTN_SAFE_PT,
    HERO_STARUP_BTN_TEXT_ROI,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    HERO_TAB_ROI,
)
from backend.engine.modules.hero.sunday_cultivation import (
    HERO_WEEKLY_MIN_STOP_LOSS_SCORE,
    HERO_WEEKLY_SCORE_TIERS_DESC,
    plan_sunday_hero_target,
    run_hero_starup_pass,
    run_sunday_hero_cultivation,
)
from backend.engine.modules.island._vision_helpers import capture_frame
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _sunday_ms(hour: int = 10, minute: int = 0) -> int:
    # 2026-12-27 为周日
    return int(datetime(2026, 12, 27, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_hero_list_bgr(store: VisionTemplateStore) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 60), dtype=np.uint8)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    img[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
    return img


def _make_starup_bgr(
    store: VisionTemplateStore,
    *,
    btn_text_color: str = "white",
    btn_red_badge: bool = True,
    auto_exchange_checked: bool = False,
    quality_color: str = "ORANGE",
) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 42, 38), dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    qx1, qy1, qx2, qy2 = HERO_DETAIL_QUALITY_ROI
    hsv[qy1 + 10 : qy2 - 10, qx1 + 10 : qx2 - 10] = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 200, 235),
        "RED": (2, 210, 220),
    }[quality_color]
    bx1, by1, bx2, by2 = HERO_STARUP_BTN_ROI
    hsv[by1 + 8 : by2 - 8, bx1 + 20 : bx2 - 20] = (106, 185, 225)
    tx1, ty1, tx2, ty2 = HERO_STARUP_BTN_TEXT_ROI
    if btn_text_color == "white":
        hsv[ty1 + 14 : ty2 - 14, tx1 + 40 : tx2 - 40] = (0, 8, 248)
    elif btn_text_color == "red":
        hsv[ty1 + 14 : ty2 - 14, tx1 + 40 : tx2 - 40] = (2, 220, 225)
    if btn_red_badge:
        rx1, ry1, rx2, ry2 = HERO_STARUP_BTN_BADGE_ROI
        hsv[ry1 + 6 : ry2 - 8, rx1 + 18 : rx2 - 10] = (2, 225, 230)
    cx1, cy1, cx2, cy2 = HERO_STARUP_AUTO_EXCHANGE_BOX_ROI
    hsv[cy1 + 6 : cy2 - 6, cx1 + 6 : cx2 - 6] = (110, 35, 70)
    if auto_exchange_checked:
        hsv[cy1 + 12 : cy2 - 12, cx1 + 12 : cx2 - 12] = (58, 210, 230)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
    return bgr


def _make_recruit_panel_bgr(store: VisionTemplateStore) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
    hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    hsv[1208:1312, 525:773] = (24, 185, 240)
    hsv[1200:1232, 742:774] = (2, 210, 220)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
    return bgr


def _reg_starup(
    ocr: Any,
    frame_id: str,
    *,
    name: str,
    shards: str,
    btn_text: str = "升星",
    auto_text: str = "自动兑换",
    dialog_text: str = "",
) -> None:
    ocr.register(frame_id, "hero_detail_name", [OcrLine(name, 0.99, (100, 20, 300, 70))])
    ocr.register(frame_id, "hero_starup_shard_progress", [OcrLine(shards, 0.99, (120, 20, 260, 60))])
    ocr.register(frame_id, "hero_starup_auto_exchange", [OcrLine(auto_text, 0.98, (60, 20, 190, 60))])
    ocr.register(frame_id, "hero_starup_btn", [OcrLine(btn_text, 0.99, (120, 20, 240, 70))])
    ocr.register(
        frame_id,
        "hero_starup_dialog_guard",
        [OcrLine(dialog_text, 0.99, (80, 100, 560, 180))] if dialog_text else [],
    )


def _reg_recruit(
    ocr: Any,
    frame_id: str,
    *,
    batch_size: int,
    balance_text: str,
    chest_text: str = "400/1000",
) -> None:
    ocr.register(frame_id, "recruit_pity_band", [OcrLine("再招募8次必得传说品质英雄", 0.99, (40, 20, 450, 60))])
    ocr.register(frame_id, "recruit_cta_band", [OcrLine(f"招募{batch_size}次", 0.99, (480, 70, 620, 115))])
    ocr.register(
        frame_id,
        "recruit_right_batch_btn",
        [OcrLine(f"招募{batch_size}次", 0.99, (80, 40, 220, 82))],
    )
    ocr.register(frame_id, "recruit_ticket_balance", [OcrLine(balance_text, 0.99, (120, 18, 220, 50))])
    ocr.register(frame_id, "recruit_task_chest", [OcrLine(chest_text, 0.99, (25, 20, 150, 58))])
    ocr.register(frame_id, "recruit_dialog_guard", [])


def test_sunday_score_tier_downgrade_and_16000_stop_loss_policy() -> None:
    """ADR-0036：按 24000 → 20000 → 16000 阶梯自动降档；不足 16000 跳过抽卡全额留卡；unlimited 不受限。"""
    assert HERO_WEEKLY_SCORE_TIERS_DESC == (24_000, 20_000, 16_000)
    assert HERO_WEEKLY_MIN_STOP_LOSS_SCORE == 16_000

    # 1. 目标 24000，总潜力 24600 -> 保持 24000，不降档
    p1 = plan_sunday_hero_target(
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=0,
        pending_starup_score=3_000,
        ticket_balance=360,
    )
    assert p1.should_run is True
    assert p1.skip_draw is False
    assert p1.effective_target_score == 24_000
    assert p1.downgraded is False
    assert p1.recommended_target_cards == 400  # 24000 / 60（尚未升星前按当前缺口）

    # 2. 目标 24000，升星 2500 + 300 张卡(18000) = 20500 -> 自动降档至 20000
    p2 = plan_sunday_hero_target(
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=2_500,
        pending_starup_score=0,
        ticket_balance=300,
    )
    assert p2.should_run is True
    assert p2.effective_target_score == 20_000
    assert p2.downgraded is True
    assert p2.remaining_score_gap == 17_500
    assert p2.recommended_target_cards == 292  # ceil(17500 / 60)

    # 3. 目标 24000，升星 1500 + 250 张卡(15000) = 16500 -> 自动降档至 16000
    p3 = plan_sunday_hero_target(
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=0,
        pending_starup_score=1_500,
        ticket_balance=250,
    )
    assert p3.should_run is True
    assert p3.effective_target_score == 16_000
    assert p3.downgraded is True

    # 4. 目标 24000，升星 2000 + 200 张卡(12000) = 14000 < 16000 -> 触发止损跳过抽卡、全额留卡
    p4 = plan_sunday_hero_target(
        stop_condition="score",
        score_target_raw="24000",
        configured_target_score=24_000,
        current_score=0,
        pending_starup_score=2_000,
        ticket_balance=200,
    )
    assert p4.should_run is False
    assert p4.skip_draw is True
    assert p4.effective_target_score is None
    assert p4.reason == "below_min_stop_loss_16000"

    # 5. scoreTarget == "unlimited" 时即便总潜力仅 3500 也不受 16000 底线限制
    p5 = plan_sunday_hero_target(
        stop_condition="score",
        score_target_raw="unlimited",
        configured_target_score=None,
        current_score=0,
        pending_starup_score=500,
        ticket_balance=50,
    )
    assert p5.should_run is True
    assert p5.skip_draw is False
    assert p5.effective_target_score is None
    assert p5.recommended_target_cards is None

    # 6. stopCondition == "time" 不受 16000 止损限制
    p6 = plan_sunday_hero_target(
        stop_condition="time",
        score_target_raw="24000",
        configured_target_score=None,
        current_score=0,
        pending_starup_score=0,
        ticket_balance=10,
    )
    assert p6.should_run is True
    assert p6.skip_draw is False


@pytest.mark.asyncio
async def test_hero_starup_pass_respects_triple_guard_next_arrow_and_whitelist() -> None:
    """英雄升星遍历：支持 `>` 翻页、白名单过滤，红字/自动兑换勾选绝不点击升星，仅对合规英雄升星并记正交证据。"""
    store = VisionTemplateStore()
    f_list = _make_hero_list_bgr(store)
    # 英雄1（北境大帝 RED）：满足三重校验 -> 点击升星 -> 碎片从 40/30 变为 10/40（红字）
    f_h1_ready = _make_starup_bgr(store, btn_text_color="white", btn_red_badge=True, auto_exchange_checked=False, quality_color="RED")
    f_h1_done = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, auto_exchange_checked=False, quality_color="RED")
    # 英雄2（水底之王 RED）：自动兑换被勾选 -> 绝不点击升星，直接 `>` 翻页
    f_h2_checked = _make_starup_bgr(store, btn_text_color="white", btn_red_badge=True, auto_exchange_checked=True, quality_color="RED")
    # 英雄3（铁肘老大 RED）：红字按钮（15/30）-> 绝不点击升星，直接 `>` 翻页
    f_h3_red = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, auto_exchange_checked=False, quality_color="RED")
    # 英雄4（雾隐千代 RED）：满足三重校验，但不在 hero.heroes 白名单内 -> 绝不点击升星，直接 `>` 翻页
    f_h4_filtered = _make_starup_bgr(store, btn_text_color="white", btn_red_badge=True, auto_exchange_checked=False, quality_color="RED")
    # 翻页回到英雄1 -> 环路终止
    f_loop_back = f_h1_done.copy()

    frames = [
        ("f0", f_list),       # 初始在英雄列表
        ("f1", f_h1_ready),   # 点首卡进详情
        ("f2", f_h1_ready),   # 点「升星」页签
        ("f3", f_h1_done),    # 点「升星」后碎片减少
        ("f4", f_h2_checked), # 点 `>` 到英雄2（自动兑换勾选 -> 拒点）
        ("f5", f_h3_red),     # 点 `>` 到英雄3（红字 -> 拒点）
        ("f6", f_h4_filtered),# 点 `>` 到英雄4（不在白名单 -> 拒点）
        ("f7", f_loop_back),  # 点 `>` 回到英雄1 -> 结束
    ]
    now_ms = _sunday_ms(10, 0)
    bundle = build_offline_platform_ports(
        frames=frames,
        start_wall_ms=now_ms,
    )
    bundle.ocr.register("f0", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))])
    _reg_starup(bundle.ocr, "f1", name="北境大帝", shards="40/30")
    _reg_starup(bundle.ocr, "f2", name="北境大帝", shards="40/30")
    _reg_starup(bundle.ocr, "f3", name="北境大帝", shards="10/40")
    _reg_starup(bundle.ocr, "f4", name="水底之王", shards="60/30")
    _reg_starup(bundle.ocr, "f5", name="铁肘老大", shards="15/30")
    _reg_starup(bundle.ocr, "f6", name="雾隐千代", shards="50/30")
    _reg_starup(bundle.ocr, "f7", name="北境大帝", shards="10/40")

    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-starup-pass",
        desired_config={
            "hero": {
                "starUp": True,
                "heroes": ["北境大帝", "水底之王", "铁肘老大"],
            }
        },
        ports=bundle.ports,
        now_ms=_sunday_ms(10, 0),
    )
    init_frame = capture_frame(ctx)

    res = await run_hero_starup_pass(
        ctx,
        module_id="hero.growth",
        initial_frame=init_frame,
        whitelist=["北境大帝", "水底之王", "铁肘老大"],
        record_weekly_score=False,
    )

    assert res.starups_completed == 1
    assert res.estimated_score_gained == 2_000
    assert res.skipped_auto_exchange == 1
    assert res.skipped_red_text == 1
    assert res.skipped_whitelist == 1
    assert len(res.action_evidences) == 1
    assert res.action_evidences[0].verified is True

    # 校验点击记录：仅点击 1 次升星按钮，0 命中黑名单
    starup_clicks = [
        c for c in bundle.raw_input.clicks
        if abs(c.x - HERO_STARUP_BTN_SAFE_PT[0]) <= 12 and abs(c.y - HERO_STARUP_BTN_SAFE_PT[1]) <= 12
    ]
    assert len(starup_clicks) == 1
    next_clicks = [
        c for c in bundle.raw_input.clicks
        if abs(c.x - HERO_DETAIL_NEXT_ARROW_SAFE_PT[0]) <= 12 and abs(c.y - HERO_DETAIL_NEXT_ARROW_SAFE_PT[1]) <= 12
    ]
    assert len(next_clicks) == 4
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_sunday_three_stage_loop_starup_then_batch_draw_overshoot_50_chest_and_post_starup() -> None:
    """周日三段式闭环：
    ① 先升星（橙 1500 + 紫 1000 = 2500，叠加当日已有 11500 -> 14000）；
    ② 目标 16000 剩缺口 2000 分（34 张），当前余额 60 显示 50 连 -> 允许最后一次 50 连（+3000 -> 17000）直接达标；
    ③ 顺手领取同页面 1000/1000 积分宝箱，达标切回抑制态（不额外补扫升星）。
    """
    store = VisionTemplateStore()
    f_list = _make_hero_list_bgr(store)
    f_h1_ready = _make_starup_bgr(store, quality_color="ORANGE")
    f_h1_done = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, quality_color="ORANGE")
    f_h2_ready = _make_starup_bgr(store, quality_color="PURPLE")
    f_h2_done = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, quality_color="PURPLE")
    f_rec_pre = _make_recruit_panel_bgr(store)
    f_rec_after_50 = _make_recruit_panel_bgr(store)
    f_rec_after_chest = _make_recruit_panel_bgr(store)

    frames = [
        ("f0", f_list),            # f0: 初始在英雄列表
        ("f1", f_rec_pre),         # f1: Step0 进招募页探余额 (60张 -> 11500+3600=15100 < 16000, 需要只读预估升星分)
        ("f2", f_list),            # f2: 返回英雄列表做只读预估扫描
        ("f3", f_h1_ready),        # f3: 点首卡进详情（预估：橙 1500）
        ("f4", f_h1_ready),        # f4: 点升星页签（预估：橙 1500）
        ("f5", f_h2_ready),        # f5: 点 `>` 预估英雄2（紫 1000 -> 总计 11500+2500+3600=17600 >= 16000 可行！）
        ("f6", f_h1_ready),        # f6: 回到英雄1 -> 预估结束
        ("f7", f_list),            # f7: 返回英雄列表准备阶段①实升星
        ("f8", f_h1_ready),        # f8: 点首卡进详情
        ("f9", f_h1_ready),        # f9: 点升星页签
        ("f10", f_h1_done),        # f10: 英雄1 升星完成 (+1500 -> 13000)
        ("f11", f_h2_ready),       # f11: `>` 到英雄2
        ("f12", f_h2_done),        # f12: 英雄2 升星完成 (+1000 -> 14000)
        ("f13", f_h1_done),        # f13: `>` 回到英雄1，阶段①结束
        ("f14", f_list),           # f14: 返回英雄列表
        ("f15", f_rec_pre),        # f15: 阶段②进招募页（余额 60，右按钮 50 连，缺口 2000 分 = 34 张 < 50 允许最后一次 50 连）
        ("f16", f_rec_after_50),   # f16: 50 连完成回到主招募页（余额 10，+3000 -> 17000 >= 16000，宝箱 1000/1000 可领）
        ("f17", f_rec_after_chest),# f17: 领取宝箱后进度变 200/1000
    ]
    now_ms = _sunday_ms(10, 0)
    bundle = build_offline_platform_ports(
        frames=frames,
        start_wall_ms=now_ms,
    )
    for fid in ("f0", "f2", "f7", "f14"):
        bundle.ocr.register(fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))])

    _reg_recruit(bundle.ocr, "f1", batch_size=50, balance_text="60", chest_text="400/1000")
    for fid in ("f3", "f4", "f6", "f8", "f9"):
        _reg_starup(bundle.ocr, fid, name="测试橙将", shards="40/30")
    _reg_starup(bundle.ocr, "f5", name="测试紫将", shards="30/20")
    _reg_starup(bundle.ocr, "f10", name="测试橙将", shards="10/40")
    _reg_starup(bundle.ocr, "f11", name="测试紫将", shards="30/20")
    _reg_starup(bundle.ocr, "f12", name="测试紫将", shards="10/30")
    _reg_starup(bundle.ocr, "f13", name="测试橙将", shards="10/40")
    _reg_recruit(bundle.ocr, "f15", batch_size=50, balance_text="60", chest_text="500/1000")
    _reg_recruit(bundle.ocr, "f16", batch_size=10, balance_text="10", chest_text="1000/1000")
    _reg_recruit(bundle.ocr, "f17", batch_size=10, balance_text="10", chest_text="200/1000")

    now_ms = _sunday_ms(10, 0)
    cfg = {
        "hero": {
            "starUp": True,
            "heroes": [],
            "recruit": {"enabled": True, "paid": True, "task": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "00:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                    "customScore": None,
                },
            }
        },
    }
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-sunday-3stage",
        desired_config=cfg,
        ports=bundle.ports,
        now_ms=now_ms,
        daily_ledger={
            "dayKey": "2026-12-27",
            "moduleStates": {
                "activity.weekly": {
                    "hero": {
                        "dayKey": "2026-12-27",
                        "estimatedScore": 11_500,
                        "actionCount": 5,
                        "breakdown": {},
                    }
                }
            },
        },
    )
    decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
    init_frame = capture_frame(ctx)

    res = await run_sunday_hero_cultivation(
        ctx,
        module_id="hero.growth",
        allow_star_up=True,
        allow_paid_recruit=True,
        claim_task_chest=True,
        decision=decision,
        initial_hero_list_frame=init_frame,
    )

    assert res.skipped_stop_loss is False
    assert res.effective_target_score == 16_000  # 从 24000 自动降档至 16000
    assert res.downgraded is True
    assert res.pre_starups == 2
    assert res.cards_consumed == 50  # 缺口 34 张但余额 60 显示 50 连 -> 允许最后一次 50 连直接达标
    assert res.chest_claims == 1
    assert res.target_reached is True
    assert res.final_score == 17_000
    rec = read_weekly_score_record("hero", day_key="2026-12-27", ctx=ctx)
    assert rec.estimated_score == 17_000
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_sunday_stop_loss_below_16000_skips_draw_and_keeps_all_cards() -> None:
    """启动前预估「已有可升星预估分 + 招募卡库存 × 60 < 16000」时，跳过抽卡、全额留卡至下周日（0 升星、0 抽卡）。"""
    store = VisionTemplateStore()
    f_list = _make_hero_list_bgr(store)
    f_rec = _make_recruit_panel_bgr(store)
    f_h1 = _make_starup_bgr(store, quality_color="ORANGE")

    frames = [
        ("f0", f_list), # f0: 英雄列表
        ("f1", f_rec),  # f1: 进招募页读余额 100 张（6000 分）
        ("f2", f_list), # f2: 返回英雄列表做只读预估
        ("f3", f_h1),   # f3: 点首卡
        ("f4", f_h1),   # f4: 点升星页签（橙 1500 分 -> 总计 7500 < 16000）
        ("f5", f_h1),   # f5: 点 `>` 仍是唯一英雄 -> 预估结束
    ]
    now_ms = _sunday_ms(10, 0)
    bundle = build_offline_platform_ports(
        frames=frames,
        start_wall_ms=now_ms,
    )
    for fid in ("f0", "f2"):
        bundle.ocr.register(fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))])
    _reg_recruit(bundle.ocr, "f1", batch_size=50, balance_text="100")
    for fid in ("f3", "f4", "f5"):
        _reg_starup(bundle.ocr, fid, name="测试橙将", shards="40/30")

    now_ms = _sunday_ms(10, 0)
    cfg = {
        "hero": {
            "starUp": True,
            "heroes": [],
            "recruit": {"enabled": True, "paid": True, "task": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "00:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                    "customScore": None,
                },
            }
        },
    }
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-sunday-stop-loss",
        desired_config=cfg,
        ports=bundle.ports,
        now_ms=now_ms,
    )
    decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
    init_frame = capture_frame(ctx)

    res = await run_sunday_hero_cultivation(
        ctx,
        module_id="hero.growth",
        allow_star_up=True,
        allow_paid_recruit=True,
        claim_task_chest=True,
        decision=decision,
        initial_hero_list_frame=init_frame,
    )

    assert res.skipped_stop_loss is True
    assert res.pre_starups == 0
    assert res.cards_consumed == 0
    assert res.post_starups == 0
    assert res.verified_noop is True
    # 严禁点击升星按钮与右按钮抽卡
    assert not any(
        abs(c.x - HERO_STARUP_BTN_SAFE_PT[0]) <= 12 and abs(c.y - HERO_STARUP_BTN_SAFE_PT[1]) <= 12
        for c in bundle.raw_input.clicks
    )
    assert not any(abs(c.x - 660.0) <= 12 and abs(c.y - 1260.0) <= 12 for c in bundle.raw_input.clicks)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_sunday_three_stage_post_draw_starup_rescan_reaches_target() -> None:
    """周日三段式第③步验证：
    ① 先升星（红将 +2000，叠加已有 10500 -> 12500）；
    ② 目标 16000 剩缺口 3500（59张），手头 60 张余额显示 50 连：抽 50 连后余 10 张、剩余缺口 9 张 < 10 停手省卡（15500 未达标）；
    ③ 抽后仍未达标且爆出新碎片 -> 退回英雄列表补扫一轮升星（蓝将 +500 -> 16000 刚好达标，实省 10 张招募卡！）。
    """
    store = VisionTemplateStore()
    f_list = _make_hero_list_bgr(store)
    f_red_ready = _make_starup_bgr(store, quality_color="RED")
    f_red_done = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, quality_color="RED")
    f_blue_ready = _make_starup_bgr(store, quality_color="BLUE")
    f_blue_done = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, quality_color="BLUE")
    f_rec_pre = _make_recruit_panel_bgr(store)
    f_rec_after_50 = _make_recruit_panel_bgr(store)

    frames = [
        ("f0", f_list),          # 初始英雄列表
        ("f1", f_rec_pre),       # Step0 进招募页探余额 (60张 -> 10500+3600=14100<16000 -> 进预估)
        ("f2", f_list),          # 返回列表预估
        ("f3", f_red_ready),     # 点首卡
        ("f4", f_red_ready),     # 点升星页签（红 2000 -> 16100 >= 16000 可行）
        ("f5", f_red_ready),     # 回到红将，预估结束
        ("f6", f_list),          # 返回列表进入①实升星
        ("f7", f_red_ready),     # 点首卡
        ("f8", f_red_ready),     # 点升星页签
        ("f9", f_red_done),      # 红将升星完成 (+2000 -> 12500)
        ("f10", f_blue_done),    # 点 `>` 蓝将此时碎片不足
        ("f11", f_red_done),     # 回到红将，①结束
        ("f12", f_list),         # 返回列表
        ("f13", f_rec_pre),      # ②进招募页（余额 60，50 连）
        ("f14", f_rec_after_50), # 50 连后余额 10（右按钮 10 连，缺口 9 张 < 10 停手 -> 15500 未达 16000！）
        ("f15", f_list),         # ③退回英雄列表补扫升星（抽卡爆出蓝将新碎片！）
        ("f16", f_blue_ready),   # 点首卡
        ("f17", f_blue_ready),   # 点升星页签（蓝将 30/20 可升！）
        ("f18", f_blue_done),    # 补升星完成 (+500 -> 16000 刚好达标！)
    ]
    now_ms = _sunday_ms(11, 0)
    bundle = build_offline_platform_ports(
        frames=frames,
        start_wall_ms=now_ms,
    )
    for fid in ("f0", "f2", "f6", "f12", "f15"):
        bundle.ocr.register(fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))])
    _reg_recruit(bundle.ocr, "f1", batch_size=50, balance_text="60", chest_text="400/1000")
    for fid in ("f3", "f4", "f5", "f7", "f8"):
        _reg_starup(bundle.ocr, fid, name="北境大帝", shards="40/30")
    _reg_starup(bundle.ocr, "f9", name="北境大帝", shards="10/40")
    _reg_starup(bundle.ocr, "f10", name="测试蓝将", shards="10/20")
    _reg_starup(bundle.ocr, "f11", name="北境大帝", shards="10/40")
    _reg_recruit(bundle.ocr, "f13", batch_size=50, balance_text="60", chest_text="400/1000")
    _reg_recruit(bundle.ocr, "f14", batch_size=10, balance_text="10", chest_text="450/1000")
    for fid in ("f16", "f17"):
        _reg_starup(bundle.ocr, fid, name="测试蓝将", shards="30/20")
    _reg_starup(bundle.ocr, "f18", name="测试蓝将", shards="10/30")

    cfg = {
        "hero": {
            "starUp": True,
            "heroes": [],
            "recruit": {"enabled": True, "paid": True, "task": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "00:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "16000",
                    "customScore": None,
                },
            }
        },
    }
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-sunday-post-starup",
        desired_config=cfg,
        ports=bundle.ports,
        now_ms=now_ms,
        daily_ledger={
            "dayKey": "2026-12-27",
            "moduleStates": {
                "activity.weekly": {
                    "hero": {
                        "dayKey": "2026-12-27",
                        "estimatedScore": 10_500,
                        "actionCount": 4,
                        "breakdown": {},
                    }
                }
            },
        },
    )
    decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
    init_frame = capture_frame(ctx)

    res = await run_sunday_hero_cultivation(
        ctx,
        module_id="hero.growth",
        allow_star_up=True,
        allow_paid_recruit=True,
        claim_task_chest=True,
        decision=decision,
        initial_hero_list_frame=init_frame,
    )

    assert res.pre_starups == 1
    assert res.cards_consumed == 50
    assert res.remaining_ticket_balance == 10
    assert res.post_starups == 1
    assert res.starup_score_gained == 2_500
    assert res.card_score_gained == 3_000
    assert res.final_score == 16_000
    assert res.target_reached is True
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)
