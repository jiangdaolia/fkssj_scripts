"""英雄自动升星与周日英雄培育自治任务、卡片投影与 6 项契约矩阵测试（Issue #321）。

本文件承载 `hero.growth:star_up` 独立任务 6 项契约矩阵场景，严格不含 skip/skipif/xfail 豁免标记。
"""

from __future__ import annotations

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
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.shared.weekly_policy import (
    record_weekly_estimated_score,
    record_weekly_verified_score,
)
from backend.engine.modules.hero._star_up_vision import (
    HERO_DETAIL_NEXT_ARROW_SAFE_PT,
    HERO_DETAIL_QUALITY_ROI,
    HERO_LIST_FIRST_CARD_SAFE_PT,
    HERO_STARUP_AUTO_EXCHANGE_BOX_ROI,
    HERO_STARUP_BTN_BADGE_ROI,
    HERO_STARUP_BTN_ROI,
    HERO_STARUP_BTN_SAFE_PT,
    HERO_STARUP_BTN_TEXT_ROI,
    HERO_STARUP_TAB_SAFE_PT,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    HERO_BOTTOM_TAB_PT,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_ROI,
)
from backend.engine.modules.hero.batch_recruit import HeroBatchRecruitTask
from backend.engine.modules.hero.free_recruit import (
    HeroFreeRecruitModule,
    HeroFreeRecruitTask,
)
from backend.engine.modules.hero.star_up import (
    HERO_STARUP_TASK_ID,
    HeroGrowthModule,
    HeroStarUpTask,
)
from backend.engine.shared.vision_io import RED_BACK_PT
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.store.database import StateStore
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
)


def _shanghai_ms(year: int, month: int, day: int, hour: int = 10, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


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
    quality_color: str = "RED",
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
    dialog_text: str = "",
) -> None:
    ocr.register(frame_id, "hero_detail_name", [OcrLine(name, 0.99, (100, 20, 300, 70))])
    ocr.register(frame_id, "hero_starup_shard_progress", [OcrLine(shards, 0.99, (120, 20, 260, 60))])
    ocr.register(frame_id, "hero_starup_auto_exchange", [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))])
    ocr.register(frame_id, "hero_starup_btn", [OcrLine("升星", 0.99, (120, 20, 240, 70))])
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


# ---------------------------------------------------------------------------
# 1. 动态状态机 Harness 与 6 项强制契约矩阵（接入全量 41 任务契约回归）
# ---------------------------------------------------------------------------


def _build_starup_task_harness(
    *,
    mode: str,
    now_ms: int | None = None,
    desired_config: dict[str, Any] | None = None,
    preempt_after_enter: bool = False,
) -> tuple[HeroGrowthModule, HeroStarUpTask, ModuleRegistry, Any, dict[str, Any]]:
    store = VisionTemplateStore()
    hud_bgr = synthesize_clean_hud_frame(store)
    list_bgr = _make_hero_list_bgr(store)
    ready_bgr = _make_starup_bgr(store, quality_color="RED")
    done_bgr = _make_starup_bgr(store, btn_text_color="red", btn_red_badge=False, quality_color="RED")

    mod = HeroGrowthModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == HERO_STARUP_TASK_ID)
    reg = ModuleRegistry((mod,))

    cfg = desired_config or {
        "hero": {"starUp": True, "heroes": []},
        "activity": {"weekly": {"enabled": False}},
    }
    ts_ms = now_ms if now_ms is not None else _shanghai_ms(2026, 12, 27, 10, 0)

    state: dict[str, Any] = {
        "screen": "hud",
        "upgraded": mode == "insufficient_noop",
        "universal_modal": mode == "universal_modal_guard",
        "starup_clicks": 0,
        "preempt_now": False,
        "frame_seq": 0,
    }

    harness = build_contract_offline_context(
        frames=[("init_hud", hud_bgr)],
        desired_config=cfg,
        start_wall_ms=ts_ms,
        registry=reg,
        preempt_check_fn=(lambda: bool(state["preempt_now"])) if preempt_after_enter else None,
    )

    def _cap() -> CapturedFrame:
        state["frame_seq"] += 1
        fid = f"dyn_{state['screen']}_{state['frame_seq']}"
        scr = state["screen"]
        if scr == "hud":
            bgr = hud_bgr
        elif scr == "hero_list":
            bgr = list_bgr
            harness.bundle.ocr.register(
                fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))]
            )
        elif scr == "hero_detail":
            if state["universal_modal"]:
                bgr = ready_bgr
                _reg_starup(
                    harness.bundle.ocr,
                    fid,
                    name="北境大帝",
                    shards="40/30",
                    dialog_text="是否消耗传说万能碎片兑换",
                )
            elif state["upgraded"]:
                bgr = done_bgr
                _reg_starup(harness.bundle.ocr, fid, name="北境大帝", shards="10/40")
            else:
                bgr = ready_bgr
                _reg_starup(harness.bundle.ocr, fid, name="北境大帝", shards="40/30")
        else:
            bgr = hud_bgr
        return CapturedFrame(frame_bgr=bgr, timestamp_s=float(state["frame_seq"]), frame_id=fid)

    orig_click = harness.bundle.raw_input.click

    def _on_click(x: float, y: float, **kwargs: Any) -> Any:
        out = orig_click(x, y, **kwargs)
        scr = state["screen"]
        if scr == "hud" and abs(x - HERO_BOTTOM_TAB_PT[0]) <= 30 and abs(y - HERO_BOTTOM_TAB_PT[1]) <= 30:
            state["screen"] = "hero_list"
            if preempt_after_enter:
                state["preempt_now"] = True
        elif scr == "hero_list" and abs(x - HERO_LIST_FIRST_CARD_SAFE_PT[0]) <= 40 and abs(y - HERO_LIST_FIRST_CARD_SAFE_PT[1]) <= 40:
            state["screen"] = "hero_detail"
        elif scr == "hero_detail" and abs(x - HERO_STARUP_TAB_SAFE_PT[0]) <= 40 and abs(y - HERO_STARUP_TAB_SAFE_PT[1]) <= 40:
            state["screen"] = "hero_detail"
        elif scr == "hero_detail" and abs(x - HERO_STARUP_BTN_SAFE_PT[0]) <= 40 and abs(y - HERO_STARUP_BTN_SAFE_PT[1]) <= 40:
            state["starup_clicks"] += 1
            state["upgraded"] = True
        elif scr == "hero_detail" and abs(x - HERO_DETAIL_NEXT_ARROW_SAFE_PT[0]) <= 40 and abs(y - HERO_DETAIL_NEXT_ARROW_SAFE_PT[1]) <= 40:
            state["screen"] = "hero_detail"
        elif abs(x - RED_BACK_PT[0]) <= 30 and abs(y - RED_BACK_PT[1]) <= 30:
            if scr == "hero_detail":
                state["screen"] = "hero_list"
            else:
                state["screen"] = "hud"
        return out

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _on_click  # type: ignore[method-assign]
    return mod, unit, reg, harness, state  # type: ignore[return-value]


def _build_hero_star_up_contract_scenario() -> TaskContractScenario:
    def _normal() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_starup_task_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_starup_task_harness(mode="insufficient_noop")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_starup_task_harness(mode="universal_modal_guard")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_starup_task_harness(
            mode="normal", preempt_after_enter=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_starup_task_harness(mode="normal")
        return ContractCaseSetup(unit=unit, harness=h, registry=reg)

    return TaskContractScenario(
        task_id=HERO_STARUP_TASK_ID,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_hero_star_up_6_item_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_build_hero_star_up_contract_scenario(), case_id)


# ---------------------------------------------------------------------------
# 2. 非周日门控抑制、模块开关尊重与纯免费招募放行
# ---------------------------------------------------------------------------


def test_non_sunday_gating_suppresses_starup_and_paid_while_allowing_free_recruit() -> None:
    """周一至周六开启周日英雄门控时，完全抑制 hero.starUp 与 hero.recruit:paid 并对齐下周日 timeRange.start，平时纯免费照常放行。"""
    wed_ms = _shanghai_ms(2026, 12, 23, 14, 0)
    expected_sun_ms = _shanghai_ms(2026, 12, 27, 8, 30)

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
                    "timeRange": {"start": "08:30", "end": "23:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                    "customScore": None,
                },
            }
        },
    }
    view = EligibilityView(
        account_id=1,
        now_ms=wed_ms,
        day_key="2026-12-23",
        desired_config=cfg,
        runtime_state={},
        daily_ledger={"dayKey": "2026-12-23", "moduleStates": {}},
    )

    starup_elig = HeroStarUpTask().evaluate_eligibility(view)
    paid_elig = HeroBatchRecruitTask().evaluate_eligibility(view)
    free_elig = HeroFreeRecruitTask().evaluate_eligibility(view)

    assert starup_elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert starup_elig.wake_at_ms == expected_sun_ms
    assert paid_elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert paid_elig.wake_at_ms == expected_sun_ms
    assert free_elig.status is TaskEligibilityStatus.RUNNABLE

    # 遵守模块开关：若用户关闭 hero.starUp 与 hero.recruit，绝不越权强开
    cfg_off = {
        **cfg,
        "hero": {"starUp": False, "heroes": [], "recruit": {"enabled": False, "paid": False, "task": True}},
    }
    view_off = EligibilityView(
        account_id=1,
        now_ms=_shanghai_ms(2026, 12, 27, 10, 0),
        day_key="2026-12-27",
        desired_config=cfg_off,
        runtime_state={},
        daily_ledger={"dayKey": "2026-12-27", "moduleStates": {}},
    )
    assert HeroStarUpTask().evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED
    assert HeroBatchRecruitTask().evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED


# ---------------------------------------------------------------------------
# 3. 周日独立付费抽卡（hero.starUp=False）仍执行降档止损与热更新解除
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sunday_paid_only_respects_stop_loss_and_downgrade_without_starup() -> None:
    """用户关闭 hero.starUp、仅开启 hero.recruit.paid 时，周日窗口仍遵守 16000 分止损与降档，且绝不越权执行升星。"""
    store = VisionTemplateStore()
    hud_bgr = synthesize_clean_hud_frame(store)
    list_bgr = _make_hero_list_bgr(store)
    rec_bgr = _make_recruit_panel_bgr(store)

    sun_ms = _shanghai_ms(2026, 12, 27, 10, 0)
    next_sun_ms = _shanghai_ms(2027, 1, 3, 9, 0)
    cfg = {
        "hero": {
            "starUp": False,
            "heroes": [],
            "recruit": {"enabled": True, "paid": True, "task": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "09:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                    "customScore": None,
                },
            }
        },
    }
    mod = HeroFreeRecruitModule()
    task = next(u for u in mod.task_units() if isinstance(u, HeroBatchRecruitTask))
    reg = ModuleRegistry((mod,))
    harness = build_contract_offline_context(
        frames=[("hud0", hud_bgr)],
        desired_config=cfg,
        start_wall_ms=sun_ms,
        registry=reg,
    )
    scr_state: dict[str, Any] = {"screen": "hud", "seq": 0}

    def _cap() -> CapturedFrame:
        scr_state["seq"] += 1
        fid = f"paid_{scr_state['screen']}_{scr_state['seq']}"
        if scr_state["screen"] == "hud":
            bgr = hud_bgr
        elif scr_state["screen"] == "hero_list":
            bgr = list_bgr
            harness.bundle.ocr.register(
                fid, "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 320, 95))]
            )
        else:
            bgr = rec_bgr
            _reg_recruit(harness.bundle.ocr, fid, batch_size=50, balance_text="200")
        return CapturedFrame(frame_bgr=bgr, timestamp_s=float(scr_state["seq"]), frame_id=fid)

    orig_click = harness.bundle.raw_input.click

    def _on_click(x: float, y: float, **kwargs: Any) -> Any:
        out = orig_click(x, y, **kwargs)
        s = scr_state["screen"]
        if s == "hud" and abs(x - HERO_BOTTOM_TAB_PT[0]) <= 30 and abs(y - HERO_BOTTOM_TAB_PT[1]) <= 30:
            scr_state["screen"] = "hero_list"
        elif s == "hero_list" and abs(x - HERO_RECRUIT_ENTER_SAFE_PT[0]) <= 40 and abs(y - HERO_RECRUIT_ENTER_SAFE_PT[1]) <= 40:
            scr_state["screen"] = "recruit_hero"
        elif abs(x - RED_BACK_PT[0]) <= 30 and abs(y - RED_BACK_PT[1]) <= 30:
            scr_state["screen"] = "hero_list" if s == "recruit_hero" else "hud"
        return out

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _on_click  # type: ignore[method-assign]

    report = await harness.runner.run_task_unit(task, harness.ctx)
    outcome = report.pipeline_report.outcome

    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.wake_at_ms == next_sun_ms
    assert outcome.made_progress is False
    # 严禁点击右按钮抽卡 (660, 1260) 或升星按钮
    assert not any(abs(c.x - 660.0) <= 12 and abs(c.y - 1260.0) <= 12 for c in harness.bundle.raw_input.clicks)
    assert not any(
        abs(c.x - HERO_STARUP_BTN_SAFE_PT[0]) <= 12 and abs(c.y - HERO_STARUP_BTN_SAFE_PT[1]) <= 12
        for c in harness.bundle.raw_input.clicks
    )
    harness.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 重建 EligibilityView：当日止损标记持久化，直接休眠对齐下周日 09:00
    view_after = EligibilityView(
        account_id=1,
        now_ms=sun_ms + 60_000,
        day_key="2026-12-27",
        desired_config=cfg,
        runtime_state=harness.ctx.runtime_state,
        daily_ledger=harness.ctx.daily_ledger,
    )
    elig_after = task.evaluate_eligibility(view_after)
    assert elig_after.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_after.wake_at_ms == next_sun_ms

    # 热更新配置（例如把 scoreTarget 改为 unlimited）-> 立即解除旧止损，恢复可调度
    cfg_hot = {
        **cfg,
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "09:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "unlimited",
                    "customScore": None,
                },
            }
        },
    }
    view_hot = EligibilityView(
        account_id=1,
        now_ms=sun_ms + 120_000,
        day_key="2026-12-27",
        desired_config=cfg_hot,
        runtime_state=harness.ctx.runtime_state,
        daily_ledger=harness.ctx.daily_ledger,
    )
    assert task.evaluate_eligibility(view_hot).status is TaskEligibilityStatus.RUNNABLE


# ---------------------------------------------------------------------------
# 4. 英雄复合卡片投影：门控态、估算积分与二期面板真值积分自动切换
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hero_card_projection_shows_gating_estimated_and_panel_truth_scores(
    tmp_path: Path,
) -> None:
    """「英雄」复合卡片准确展示当日门控态与「估算积分」，二期注入真值后自动切换显示「面板积分」。"""
    sun_ms = _shanghai_ms(2026, 12, 27, 12, 0)
    cfg = {
        "hero": {
            "starUp": True,
            "heroes": ["北境大帝"],
            "recruit": {"enabled": True, "paid": True, "task": True},
        },
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "00:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "20000",
                    "customScore": None,
                },
            }
        },
    }

    store = StateStore(tmp_path / "hero_card.db")
    acct = store.create_account(
        nickname="周日英雄卡片测试",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="hero-test-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    bundle = build_offline_platform_ports(frames=[], start_wall_ms=sun_ms)
    cycle_ctx = CycleContext(
        account_id=acct["id"],
        epoch="ep-card",
        day_key="2026-12-27",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=sink,
        ports=bundle.ports,
    )
    await record_weekly_estimated_score(
        cycle_ctx, "hero", delta=14_500, now_ms=sun_ms, category="recruit_card", count=200
    )

    reg = ModuleRegistry((HeroFreeRecruitModule(), HeroGrowthModule()))
    assembler = CardAssembler(reg)
    cards = assembler.assemble_cards(cycle_ctx)
    hero_card = cards["英雄"]
    layout = hero_card["layout"]
    kv_text = " ".join(f"{kv['label']}:{kv['value']}" for kv in layout.get("kvList", []))
    assert "估算积分" in kv_text
    assert "14500/20000" in kv_text
    assert "周日活动窗口" in kv_text or "放行中" in kv_text

    # 注入二期面板真值积分 -> 卡片自动显示「面板积分」且不再标「估算积分」
    await record_weekly_verified_score(
        cycle_ctx, "hero", verified_score=20_100, now_ms=sun_ms + 5_000
    )
    cards_truth = assembler.assemble_cards(cycle_ctx)
    kv_truth = " ".join(
        f"{kv['label']}:{kv['value']}" for kv in cards_truth["英雄"]["layout"].get("kvList", [])
    )
    assert "面板积分" in kv_truth
    assert "20100/20000" in kv_truth
    assert "估算积分" not in kv_truth

    # 模块能力元数据校验
    td = HeroStarUpTask.descriptor
    assert td.default_tier is PriorityTier.P3
    assert "hero.starUp" in td.implemented_config_paths
    assert "hero.heroes" in td.implemented_config_paths
    assert "activity.weekly.hero.enabled" in td.implemented_config_paths
    assert "hero.recruit.weekly.enabled" not in td.implemented_config_paths


def test_hero_growth_shortest_wakeup_takes_min_across_wait_sources() -> None:
    """多等待源取最小值：非周日周活动对齐下周日，但若有更早的普通/其他模块等待源须取 min(...)，绝不覆盖更早唤醒点。"""
    sat_22 = _shanghai_ms(2026, 12, 26, 22, 0)
    sun_08 = _shanghai_ms(2026, 12, 27, 8, 0)
    cfg = {
        "hero": {"starUp": True, "heroes": []},
        "activity": {
            "weekly": {
                "enabled": True,
                "hero": {
                    "enabled": True,
                    "timeRange": {"start": "08:00", "end": "24:00"},
                    "stopCondition": "score",
                    "scoreTarget": "24000",
                    "customScore": None,
                },
            }
        },
    }
    hero_cand = HeroGrowthModule().resolve_next_wakeup(
        WakeupQueryView(now_ms=sat_22, runtime_state={}, desired_config=cfg)
    )
    assert hero_cand is not None and hero_cand.wake_at_ms == sun_08

    # 若工厂在 20 分钟后完工（早于周日 08:00），全局取 min -> 工厂；若工厂更晚则取 hero_growth_due
    winner_fac = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=sat_22 + 20 * 60_000, source="factory_shortest"),
            hero_cand,
        ]
    )
    assert winner_fac is not None
    assert winner_fac.wake_at_ms == sat_22 + 20 * 60_000
    assert winner_fac.source == "factory_shortest"

    winner_hero = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=sat_22 + 18 * 3600_000, source="factory_shortest"),
            hero_cand,
        ]
    )
    assert winner_hero is not None
    assert winner_hero.wake_at_ms == sun_08
    assert winner_hero.source == "hero_growth_due"


def test_real_engine_non_quiescent_branch_includes_hero_growth_earliest_due_ms(
    tmp_path: Path,
) -> None:
    """Spec #4 & Standards 规则 5：real_engine 非 quiescent 唤醒分支必须纳入 hero_growth_due 参与 min(...)。"""
    from types import SimpleNamespace
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig

    sat_22 = _shanghai_ms(2026, 12, 26, 22, 0)
    hero_earlier_due = sat_22 + 10 * 60_000   # 10 分钟后
    antique_later_due = sat_22 + 120 * 60_000  # 2 小时后

    store = StateStore(tmp_path / "real_engine_hero_due.db")
    cfg = {
        "hero": {"starUp": True, "heroes": []},
        "antique": {"enabled": True, "upgrade": True, "activate": False},
        "activity": {"weekly": {"enabled": False}},
    }
    acct = store.create_account(
        nickname="real-engine-hero-due",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="real-hero-due",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    engine = RealExecutionEngine(
        sink,
        scheduler_config=RealSchedulerConfig(
            cycle_loop_policy=None,
            factory_wakeup_min_cooldown_s=5.0,
        ),
    )
    rt_state = {
        "cooldowns": {
            "hero.growth:star_up_next_due_at": hero_earlier_due,
            "antique.core:cultivate_next_due_at": antique_later_due,
        }
    }
    modular_ctx = CycleContext(
        account_id=acct["id"],
        epoch="ep-non-quiescent",
        day_key="2026-12-26",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=sink,
        runtime_state=rt_state,
        now_ms_override=sat_22,
    )
    fake_session = SimpleNamespace(
        account_id=acct["id"],
        scheduler=None,
        safety=None,
        modular_ctx=modular_ctx,
        desired_config=cfg,
        runtime_state=rt_state,
        daily_ledger={},
        anchor_stage_completed_at_ms=None,
        farm_stage_completed_at_ms=None,
    )

    _kind, _wmin, _wmax, t_regular, next_wake_at, wake_kind = (
        engine._compute_quiescent_cooldown_window(fake_session, now_ms=sat_22)  # type: ignore[arg-type]
    )
    assert wake_kind == "regular"
    assert t_regular == hero_earlier_due
    assert next_wake_at == hero_earlier_due

