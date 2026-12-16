"""迁移批次 C（#113）：三大需求履约与每日经验收取（5 模块 9 任务）6 项离线契约测试矩阵与高危假阳性防线测试。

覆盖全部 9 个真实注册调度任务单元：
1. `battle.trial:sweep`
2. `welfare.daily:evening_tasks`
3. `welfare.daily:idle_chest`
4. `welfare.daily:redeem_codes`
5. `island.cargo:berth_1`
6. `island.cargo:berth_2`
7. `island.cargo:berth_3`
8. `guild.order:recruit`
9. `island.resident:deliver`

附加专项回归护栏：
- 贸易 3 泊位完整波次经 `PanelBatchSession` 合并进港逐泊位独立裁决，而在 `StandaloneTaskRunner` 单泊位运行时严格隔离绝不触碰兄弟泊位；
- 试炼副本 OCR 空读 / 文案无法分类 / 未开面板，与晚间任务未开面板均绝不写入当日台账而转 `DEGRADED`；
- 挂机宝箱未验真弹窗或领奖无变化绝不写入 5h 冷却；兑换码全部失败绝不虚报 `made_progress=True`。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    EntryVerificationResult,
    FactProvision,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.core.context import CycleContext
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.modules.battle.trial import BattleTrialModule
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.modules.welfare.daily import WelfareDailyModule
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.protocol import EngineSink
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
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

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(
    year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0
) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp()
        * 1000
    )


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _create_sink(
    tmp_path: Path, *, db_name: str, desired_config: Mapping[str, Any] | None = None
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="批次C契约测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="batch-c-contract",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=dict(desired_config or {}),
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


def _install_dynamic_screen_driver(
    harness: ContractTestHarness,
    *,
    state: dict[str, Any],
    screen_frames: Mapping[str, Callable[[], tuple[str, np.ndarray]]],
    on_click: Callable[[float, float, str], None],
) -> dict[str, Any]:
    """在离线测试束上挂接确定性状态机帧源，按点击标签切换画面。"""
    state.setdefault("screen", "hud")
    state.setdefault("capture_count", 0)
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _dynamic_capture() -> CapturedFrame:
        base = orig_capture()
        state["capture_count"] += 1
        cur_screen = str(state["screen"])
        fid, img = screen_frames[cur_screen]()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dynamic_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        on_click(x, y, label)

    harness.bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]
    return state


# ---------------------------------------------------------------------------
# 切片 1：battle.trial:sweep（6 项契约矩阵 + 高危 DAILY 假阳性拦截）
# ---------------------------------------------------------------------------


def _build_trial_harness(
    *,
    mode: str,
    sink: EngineSink | None = None,
    account_id: int = 1,
    preempt_check_fn: Callable[[], bool] | None = None,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_trial_idle = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 52, 72))
    f_trial_congrats = synthesize_non_hud_frame(
        store, with_red_back=True, bg_color_bgr=(115, 130, 155)
    )
    f_stuck_unknown = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    mod = BattleTrialModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod])
    cfg = {"battle": {"trial": {"enabled": True}}}

    trial_state: dict[str, Any] = {
        "screen": "hud",
        "hero_sweeps_left": 2 if mode == "preempt" else (1 if mode == "normal" else 0),
        "sweeps_clicked": 0,
        "preempt_armed": False,
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trial_panel_title":
            if frame_id and frame_id.startswith("trial"):
                return [OcrLine("试炼副本", 0.99)]
            return []
        if roi_name == "trial_congrats_overlay":
            if frame_id == "trial_congrats":
                return [OcrLine("恭喜获得 英雄经验 x1000", 0.99)]
            return []
        if roi_name == "trial_heroExp_sweep_btn":
            if mode == "ocr_empty":
                return []
            if mode == "unclassified":
                return [OcrLine("加载中...", 0.99)]
            if mode == "no_change":
                return [OcrLine("免费扫荡 剩余免费: 1", 0.99)]
            if trial_state["hero_sweeps_left"] > 0:
                return [OcrLine(f"免费扫荡 剩余免费: {trial_state['hero_sweeps_left']}", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_forge_sweep_btn":
            if mode == "ocr_empty":
                return []
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "trial_petExp_sweep_btn":
            if mode == "ocr_empty":
                return []
            return [OcrLine("📺 广告扫荡", 0.99)]
        return []

    def _preempt() -> bool:
        if preempt_check_fn is not None:
            return preempt_check_fn()
        return bool(trial_state["preempt_armed"])

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=account_id,
        preempt_check_fn=_preempt,
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "open_trial_drawer" in label:
            if mode == "entry_not_opened":
                trial_state["screen"] = "hud"
            else:
                trial_state["screen"] = "trial_idle"
        elif "free_sweep_heroExp" in label:
            trial_state["sweeps_clicked"] += 1
            if mode != "no_change":
                trial_state["hero_sweeps_left"] = max(0, trial_state["hero_sweeps_left"] - 1)
                trial_state["screen"] = "trial_congrats"
        elif "dismiss_congrats" in label:
            if mode != "no_change":
                trial_state["screen"] = "trial_idle"
                if mode == "preempt" and trial_state["sweeps_clicked"] >= 1:
                    trial_state["preempt_armed"] = True
        elif "trials:exit" in label or "withdraw_red_back" in label:
            if mode == "dirty_exit_degraded":
                trial_state["screen"] = "trial_dirty_red"
            elif mode == "dirty_exit_breaker":
                trial_state["screen"] = "stuck_unknown"
            else:
                trial_state["screen"] = "hud"
        elif "hud_gate:red_back" in label or "red_back" in label:
            if trial_state["screen"] == "trial_dirty_red":
                trial_state["screen"] = "hud"

    screen_frames = {
        "hud": lambda: ("hud", f_hud),
        "trial_idle": lambda: ("trial_idle", f_trial_idle),
        "trial_congrats": lambda: ("trial_congrats", f_trial_congrats),
        "trial_dirty_red": lambda: ("trial_dirty_red", f_trial_idle),
        "stuck_unknown": lambda: ("stuck_unknown", f_stuck_unknown),
    }
    _install_dynamic_screen_driver(
        harness,
        state=trial_state,
        screen_frames=screen_frames,
        on_click=_on_click,
    )
    return unit, harness, trial_state


def _make_trial_scenario() -> TaskContractScenario:
    def _normal() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.daily_ledger.get("trialsExhausted", {}).get("heroExp") is True
                and h.ctx.daily_ledger.get("trialsExhausted", {}).get("forge") is True
                and h.ctx.daily_ledger.get("trialsExhausted", {}).get("petExp") is True
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="ocr_empty")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, harness, st = _build_trial_harness(mode="preempt")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, r: (
                st["sweeps_clicked"] == 1
                and r.pipeline_report is not None
                and r.pipeline_report.outcome.made_progress is True
            ),
        )

    def _dirty_degraded() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="dirty_exit_degraded")
        return ContractCaseSetup(unit=unit, harness=harness)

    def _dirty_breaker() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="dirty_exit_breaker")
        return ContractCaseSetup(unit=unit, harness=harness, expect_exit_circuit_breaker=True)

    def _hard_interrupt() -> ContractCaseSetup:
        unit, harness, _ = _build_trial_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id="battle.trial:sweep",
        normal_flow=_normal,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_soft_preempt,
        dirty_exit_escalation_degraded=_dirty_degraded,
        dirty_exit_escalation_breaker=_dirty_breaker,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_battle_trial_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_trial_scenario(), case_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_mode", ["ocr_empty", "unclassified", "entry_not_opened", "no_change"])
async def test_battle_trial_false_positive_never_writes_daily_ledger_and_degrades(
    tmp_path: Path, bad_mode: str
) -> None:
    """高危 DAILY 假阳性防线：OCR 空读、文案无法分类、未打开试炼面板或点击无变化绝不写入当日耗尽台账。"""
    store, sink, acc_id = _create_sink(
        tmp_path,
        db_name=f"trial_fp_{bad_mode}.db",
        desired_config={"battle": {"trial": {"enabled": True}}},
    )
    unit, harness, _ = _build_trial_harness(mode=bad_mode, sink=sink, account_id=acc_id)
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.outcome.finish_scope is not FinishScope.DAILY
    assert pipe.outcome.made_progress is False
    if bad_mode in ("ocr_empty", "unclassified", "entry_not_opened"):
        assert pipe.outcome.status is TaskOutcomeStatus.DEGRADED
    persisted = store.get_real_engine_daily_ledger(acc_id, now_ms=harness.ctx.now_ms())
    exhausted = persisted.get("trialsExhausted") or {}
    assert not any(bool(v) for v in exhausted.values()), (
        f"假阳性场景 {bad_mode} 严禁写入当日耗尽台账，实际={exhausted}"
    )


# ---------------------------------------------------------------------------
# 切片 2：welfare.daily 3 任务（evening_tasks / idle_chest / redeem_codes）
# ---------------------------------------------------------------------------


def _build_evening_tasks_harness(
    *,
    mode: str,
    sink: EngineSink | None = None,
    account_id: int = 1,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_daily_before = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 58, 70))
    f_daily_after = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(65, 82, 95))
    f_congrats = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(120, 140, 160))
    f_growth = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(55, 48, 75))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(30, 30, 35))

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:evening_tasks")
    reg = ModuleRegistry([mod])
    cfg = {
        "welfare": {
            "dailyTask": True,
            "dailyActivity": True,
            "weeklyActivity": True,
            "mainTask": True,
        }
    }
    t_2110 = _shanghai_ms(2026, 12, 16, 21, 10)
    ev_state: dict[str, Any] = {
        "screen": "hud",
        "chest_claimed": False,
        "daily_claimed": False,
        "growth_claimed": False,
        "preempt_armed": False,
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if mode == "ocr_empty":
            return []
        if roi_name == "activity_chests":
            if mode == "noop":
                return [OcrLine("日活跃 已领取", 0.99)]
            if mode == "no_change":
                return [OcrLine("日活跃 可领取", 0.99)]
            return [OcrLine("日活跃 已领取" if ev_state["chest_claimed"] else "日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            if mode == "noop":
                return [OcrLine("任务1 已领取", 0.99), OcrLine("任务2 前往", 0.99)]
            if mode == "no_change":
                return [OcrLine("任务1 领取", 0.99)]
            return [OcrLine("任务1 已领取" if ev_state["daily_claimed"] else "任务1 领取", 0.99)]
        if roi_name == "growth_task_list":
            if mode == "noop":
                return [OcrLine("成长1 已领取", 0.99)]
            if mode == "no_change":
                return [OcrLine("成长1 领取", 0.99)]
            return [OcrLine("成长1 已领取" if ev_state["growth_claimed"] else "成长1 领取", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=account_id,
        start_wall_ms=t_2110,
        preempt_check_fn=lambda: bool(ev_state["preempt_armed"]),
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "tasks:daily_tab" in label:
            ev_state["screen"] = "hud" if mode == "entry_not_opened" else "daily_before"
        elif "tasks:claim_chest" in label:
            if mode != "no_change":
                ev_state["chest_claimed"] = True
                ev_state["screen"] = "congrats"
        elif "tasks:chest_congrats" in label:
            if mode != "no_change":
                ev_state["screen"] = "daily_after"
                if mode == "preempt":
                    ev_state["preempt_armed"] = True
        elif "tasks:claim_daily" in label:
            if mode != "no_change":
                ev_state["daily_claimed"] = True
                ev_state["screen"] = "daily_after"
        elif "tasks:growth_tab" in label:
            ev_state["screen"] = "growth"
        elif "tasks:claim_growth" in label:
            if mode != "no_change":
                ev_state["growth_claimed"] = True
                ev_state["screen"] = "daily_after"
        elif "tasks:exit" in label:
            if mode == "dirty_exit_degraded":
                ev_state["screen"] = "dirty_red"
            elif mode == "dirty_exit_breaker":
                ev_state["screen"] = "stuck"
            else:
                ev_state["screen"] = "hud"
        elif "red_back" in label and ev_state["screen"] == "dirty_red":
            ev_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=ev_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "daily_before": lambda: ("daily_before", f_daily_before),
            "daily_after": lambda: ("daily_after", f_daily_after),
            "congrats": lambda: ("congrats", f_congrats),
            "growth": lambda: ("growth", f_growth),
            "dirty_red": lambda: ("dirty_red", f_daily_after),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, ev_state


def _make_evening_tasks_scenario() -> TaskContractScenario:
    return TaskContractScenario(
        task_id="welfare.daily:evening_tasks",
        normal_flow=_evening_normal_setup,
        verified_noop=_evening_noop_setup,
        false_positive=_evening_fp_setup,
        missing_facts=None,
        soft_preempt_and_recovery=_evening_preempt_setup,
        dirty_exit_escalation_degraded=_evening_dirty_deg_setup,
        dirty_exit_escalation_breaker=_evening_dirty_brk_setup,
        hard_interrupt=_evening_hard_interrupt_setup,
    )


def _evening_normal_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="normal")
    return ContractCaseSetup(
        unit=unit,
        harness=harness,
        expected_outcome_status=TaskOutcomeStatus.COMPLETED,
        expected_finish_scope=FinishScope.DAILY,
        expect_made_progress=True,
        expected_post_withdraw_check=lambda h, _r: bool(
            h.ctx.daily_ledger.get("eveningTasksClaimed")
        ),
    )


def _evening_noop_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="noop")
    return ContractCaseSetup(
        unit=unit,
        harness=harness,
        expected_outcome_status=TaskOutcomeStatus.COMPLETED,
        expected_finish_scope=FinishScope.DAILY,
        expect_made_progress=False,
    )


def _evening_fp_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="entry_not_opened")
    return ContractCaseSetup(
        unit=unit,
        harness=harness,
        expect_degraded_on_false_positive=True,
    )


def _evening_preempt_setup() -> ContractCaseSetup:
    unit, harness, st = _build_evening_tasks_harness(mode="preempt")
    return ContractCaseSetup(
        unit=unit,
        harness=harness,
        expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        expected_post_withdraw_check=lambda h, r: (
            st["chest_claimed"] is True
            and not bool(h.ctx.daily_ledger.get("eveningTasksClaimed"))
            and r.pipeline_report is not None
            and r.pipeline_report.outcome.made_progress is True
        ),
    )


def _evening_dirty_deg_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="dirty_exit_degraded")
    return ContractCaseSetup(unit=unit, harness=harness)


def _evening_dirty_brk_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="dirty_exit_breaker")
    return ContractCaseSetup(unit=unit, harness=harness, expect_exit_circuit_breaker=True)


def _evening_hard_interrupt_setup() -> ContractCaseSetup:
    unit, harness, _ = _build_evening_tasks_harness(mode="normal")
    return ContractCaseSetup(
        unit=unit,
        harness=harness,
        trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
    )


def _build_idle_chest_harness(
    *,
    mode: str,
    sink: EngineSink | None = None,
    account_id: int = 1,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_modal_before = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(50, 56, 68))
    _paste_anchor(f_modal_before, store, "hangup_close_x")
    f_congrats = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(120, 145, 165))
    f_modal_after = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(72, 78, 90))
    _paste_anchor(f_modal_after, store, "hangup_close_x")
    f_stage = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 72, 85))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(30, 30, 35))

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:idle_chest")
    reg = ModuleRegistry([mod])
    cfg = {"battle": {"stage": {"afk": {"enabled": True}}}, "welfare": {"otherRewards": True}}
    chest_state: dict[str, Any] = {"screen": "hud", "claimed_clicked": False, "close_frame_ids": []}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "idle_chest_modal":
            if frame_id == "modal_before":
                if mode == "noop":
                    return [OcrLine("挂机时间: 00:00:00 暂无奖励", 0.99)]
                return [OcrLine("挂机时间: 05:20:00 领取奖励", 0.99)]
            if frame_id == "modal_after":
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
        if roi_name == "idle_chest_congrats" and frame_id == "congrats":
            return [OcrLine("恭喜获得 金币 x5000", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=account_id,
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "idle_chest:open_modal" in label:
            chest_state["screen"] = "hud" if mode == "entry_not_opened" else "modal_before"
        elif "idle_chest:claim_reward" in label:
            chest_state["claimed_clicked"] = True
            if mode == "recoverable_error":
                raise RuntimeError("idle_chest_claim_rpc_glitch")
            if mode != "no_change":
                chest_state["screen"] = "congrats"
        elif "idle_chest:dismiss_congrats" in label:
            if mode != "no_change":
                chest_state["screen"] = "modal_after"
        elif "idle_chest:close_modal" in label:
            chest_state["close_frame_ids"].append(chest_state["screen"])
            if mode == "dirty_exit_degraded":
                chest_state["screen"] = "stage_dirty"
            elif mode == "dirty_exit_breaker":
                chest_state["screen"] = "stuck"
            else:
                chest_state["screen"] = "stage"
        elif "idle_chest:return_base" in label:
            if mode == "dirty_exit_degraded":
                chest_state["screen"] = "stage_dirty"
            elif mode == "dirty_exit_breaker":
                chest_state["screen"] = "stuck"
            else:
                chest_state["screen"] = "hud"
        elif "red_back" in label and chest_state["screen"] == "stage_dirty":
            chest_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=chest_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "modal_before": lambda: ("modal_before", f_modal_before),
            "congrats": lambda: ("congrats", f_congrats),
            "modal_after": lambda: ("modal_after", f_modal_after),
            "stage": lambda: ("stage", f_stage),
            "stage_dirty": lambda: ("stage_dirty", f_stage),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, chest_state


def _make_idle_chest_scenario() -> TaskContractScenario:
    def _normal() -> ContractCaseSetup:
        unit, harness, st = _build_idle_chest_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.runtime_state.get("idleChestNextDueAt") is not None
                and st["close_frame_ids"] == ["modal_after"]
            ),
        )

    def _noop() -> ContractCaseSetup:
        unit, harness, _ = _build_idle_chest_harness(mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _fp() -> ContractCaseSetup:
        unit, harness, _ = _build_idle_chest_harness(mode="no_change")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.runtime_state.get("idleChestNextDueAt") is None
            ),
        )

    def _recovery() -> ContractCaseSetup:
        unit, harness, _ = _build_idle_chest_harness(mode="recoverable_error")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
        )

    return TaskContractScenario(
        task_id="welfare.daily:idle_chest",
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_fp,
        missing_facts=None,
        soft_preempt_and_recovery=_recovery,
        dirty_exit_escalation_degraded=lambda: ContractCaseSetup(
            unit=(x := _build_idle_chest_harness(mode="dirty_exit_degraded"))[0],
            harness=x[1],
        ),
        dirty_exit_escalation_breaker=lambda: ContractCaseSetup(
            unit=(x := _build_idle_chest_harness(mode="dirty_exit_breaker"))[0],
            harness=x[1],
            expect_exit_circuit_breaker=True,
        ),
        hard_interrupt=lambda: ContractCaseSetup(
            unit=(x := _build_idle_chest_harness(mode="normal"))[0],
            harness=x[1],
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        ),
    )


def _build_redeem_codes_harness(
    *,
    mode: str,
    sink: EngineSink | None = None,
    account_id: int = 1,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_modal = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(52, 60, 72))
    f_feedback = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(85, 95, 110))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(30, 30, 35))

    mod = WelfareDailyModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "welfare.daily:redeem_codes")
    reg = ModuleRegistry([mod])
    cfg = {"welfare": {"redeemCode": True}}

    pending_codes: tuple[dict[str, Any], ...] = (
        ()
        if mode == "noop"
        else (
            ({"codeId": 1, "code": "VIP100"}, {"codeId": 2, "code": "VIP200"})
            if mode == "preempt"
            else ({"codeId": 1, "code": "VIP100"},)
        )
    )
    rc_state: dict[str, Any] = {"screen": "hud", "confirmed": 0, "preempt_armed": False}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "redeem_panel_title" and frame_id in ("modal", "feedback"):
            return [OcrLine("设置 兑换码", 0.99)]
        if roi_name == "redeem_feedback":
            if mode == "all_failed":
                return [OcrLine("网络繁忙请稍后再试", 0.99)]
            if frame_id == "feedback":
                return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        sink=sink,
        account_id=account_id,
        preempt_check_fn=lambda: bool(rc_state["preempt_armed"]),
    )
    harness.ctx.pending_redeem_codes = pending_codes
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "redeem:open_modal" in label:
            rc_state["screen"] = "hud" if mode == "entry_not_opened" else "modal"
        elif "redeem:confirm_" in label:
            rc_state["confirmed"] += 1
            rc_state["screen"] = "feedback"
        elif "redeem:dismiss_" in label:
            rc_state["screen"] = "modal"
            if mode == "preempt" and rc_state["confirmed"] >= 1:
                rc_state["preempt_armed"] = True
        elif "redeem:exit" in label:
            if mode == "dirty_exit_degraded":
                rc_state["screen"] = "dirty_red"
            elif mode == "dirty_exit_breaker":
                rc_state["screen"] = "stuck"
            else:
                rc_state["screen"] = "hud"
        elif "red_back" in label and rc_state["screen"] == "dirty_red":
            rc_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=rc_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "modal": lambda: ("modal", f_modal),
            "feedback": lambda: ("feedback", f_feedback),
            "dirty_red": lambda: ("dirty_red", f_modal),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, rc_state


def _make_redeem_codes_scenario() -> TaskContractScenario:
    def _normal() -> ContractCaseSetup:
        unit, harness, _ = _build_redeem_codes_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        unit, harness, _ = _build_redeem_codes_harness(mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
            skip_preflight=True,
        )

    def _fp() -> ContractCaseSetup:
        unit, harness, _ = _build_redeem_codes_harness(mode="all_failed")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
        )

    def _preempt() -> ContractCaseSetup:
        unit, harness, st = _build_redeem_codes_harness(mode="preempt")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, r: (
                st["confirmed"] == 1
                and r.pipeline_report is not None
                and r.pipeline_report.outcome.made_progress is True
            ),
        )

    return TaskContractScenario(
        task_id="welfare.daily:redeem_codes",
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_fp,
        missing_facts=None,
        soft_preempt_and_recovery=_preempt,
        dirty_exit_escalation_degraded=lambda: ContractCaseSetup(
            unit=(x := _build_redeem_codes_harness(mode="dirty_exit_degraded"))[0],
            harness=x[1],
        ),
        dirty_exit_escalation_breaker=lambda: ContractCaseSetup(
            unit=(x := _build_redeem_codes_harness(mode="dirty_exit_breaker"))[0],
            harness=x[1],
            expect_exit_circuit_breaker=True,
        ),
        hard_interrupt=lambda: ContractCaseSetup(
            unit=(x := _build_redeem_codes_harness(mode="normal"))[0],
            harness=x[1],
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        ),
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_welfare_evening_tasks_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_evening_tasks_scenario(), case_id)


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_welfare_idle_chest_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_idle_chest_scenario(), case_id)


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_welfare_redeem_codes_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_redeem_codes_scenario(), case_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_mode", ["entry_not_opened", "ocr_empty"])
async def test_welfare_evening_tasks_false_positive_never_writes_daily_ledger(
    tmp_path: Path, bad_mode: str
) -> None:
    """高危 DAILY 假阳性防线：晚间任务未打开面板或三组 OCR 全空绝不写入 eveningTasksClaimed 并转 DEGRADED。"""
    store, sink, acc_id = _create_sink(
        tmp_path,
        db_name=f"evening_fp_{bad_mode}.db",
        desired_config={"welfare": {"dailyTask": True}},
    )
    unit, harness, _ = _build_evening_tasks_harness(mode=bad_mode, sink=sink, account_id=acc_id)
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.outcome.status is TaskOutcomeStatus.DEGRADED
    assert pipe.outcome.finish_scope is not FinishScope.DAILY
    assert pipe.outcome.made_progress is False
    persisted = store.get_real_engine_daily_ledger(acc_id, now_ms=harness.ctx.now_ms())
    assert not bool(persisted.get("eveningTasksClaimed"))


@pytest.mark.asyncio
async def test_welfare_idle_chest_unverified_or_no_change_never_writes_5h_cooldown(
    tmp_path: Path,
) -> None:
    """挂机宝箱弹窗未打开或领奖无变化时绝不写入 5h 冷却或置 made_progress=True。"""
    for bad_mode in ("entry_not_opened", "no_change"):
        store, sink, acc_id = _create_sink(
            tmp_path,
            db_name=f"chest_fp_{bad_mode}.db",
            desired_config={"battle": {"stage": {"afk": {"enabled": True}}}},
        )
        unit, harness, _ = _build_idle_chest_harness(mode=bad_mode, sink=sink, account_id=acc_id)
        report = await harness.runner.run_task_unit(unit, harness.ctx)
        assert report.pipeline_report is not None
        assert report.pipeline_report.outcome.made_progress is False
        rt = store.get_real_engine_runtime_state(acc_id)
        assert rt.get("idleChestNextDueAt") is None


# ---------------------------------------------------------------------------
# 共享轻量前置工厂事实提供者桩（供三大需求履约任务验收不变量④最小依赖闭包）
# ---------------------------------------------------------------------------


class _FactorySnapshotProviderTask(BaseAutonomousTask):
    descriptor = TaskDescriptor(
        task_id="test.factory_stub:collect",
        display_name="测试工厂快照提供者",
        role=TaskRole.BOOTSTRAP,
        default_order=40,
        finish_scope=FinishScope.CYCLE,
        leaves_clean_hud=False,
        provides_facts=(
            FactProvision(
                fact_key="island.factory:snapshot",
                scope=FactScope.WAVE,
                description="工厂库存快照（测试桩）",
            ),
        ),
    )

    def __init__(self, initial_stock: Mapping[str, int] | None = None) -> None:
        self._stock = dict(initial_stock or {})

    async def execute(
        self,
        ctx: Any,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        if self._stock and ctx.ledger is not None:
            merged = dict(ctx.ledger.stock)
            merged.update(self._stock)
            ctx.ledger.set_inventory_snapshot(stock=merged)
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "island.factory:snapshot",
                {"stock": dict(self._stock)},
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="stub_factory_snapshot_ready",
        )


class _FactorySnapshotProviderModule(BaseGameplayModule):
    descriptor = ModuleDescriptor(module_id="test.factory_stub", target_card="工厂")

    def __init__(self, initial_stock: Mapping[str, int] | None = None) -> None:
        self._unit = _FactorySnapshotProviderTask(initial_stock=initial_stock)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._unit,)


def _paint_green(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _paint_red(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 30, 220)


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: Mapping[int, Sequence[str]],
    bg_color: tuple[int, int, int] = (65, 55, 45),
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    berth_y = {1: (412, 455, 492), 2: (823, 866, 903), 3: (1234, 1277, 1314)}
    crate_xs = (240, 378, 515, 653)
    for b_idx, states in berth_crates.items():
        cy, ny1, ny2 = berth_y[b_idx]
        for c_idx, st in enumerate(states):
            cx = crate_xs[c_idx]
            if st == "loaded":
                _paint_green(frame, cx - 28, cy - 28, cx + 28, cy + 28)
            elif st == "ready":
                _paint_green(frame, cx - 18, ny1 + 8, cx + 18, ny2 - 8)
    return frame


def _make_trade_crate_card_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 88, 80), dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    return frame


# ---------------------------------------------------------------------------
# 切片 3：island.cargo:berth_1..3（6 项契约矩阵 + 同面板合并 vs 单泊位隔离）
# ---------------------------------------------------------------------------


def _build_cargo_berth_harness(
    *,
    berth_idx: int,
    mode: str,
    with_factory_provider: bool = False,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)

    if mode == "preempt":
        initial_crates = ["loaded", "loaded", "ready", "ready"]
        after_one_crates = ["loaded", "loaded", "loaded", "ready"]
    elif mode == "noop":
        initial_crates = ["loaded", "loaded", "loaded", "loaded"]
        after_one_crates = ["loaded", "loaded", "loaded", "loaded"]
    else:
        initial_crates = ["loaded", "loaded", "loaded", "ready"]
        after_one_crates = ["loaded", "loaded", "loaded", "loaded"]

    # 兄弟泊位故意全部放 ready，以便验证单跑模式绝不越权点击兄弟泊位
    berth_map_before = {
        b: (list(initial_crates) if b == berth_idx else ["loaded", "loaded", "loaded", "ready"])
        for b in (1, 2, 3)
    }
    berth_map_after = {
        b: (list(after_one_crates) if b == berth_idx else ["loaded", "loaded", "loaded", "ready"])
        for b in (1, 2, 3)
    }
    f_port_before = _make_trade_port_frame(store, berth_crates=berth_map_before)
    f_port_after = _make_trade_port_frame(
        store, berth_crates=berth_map_after, bg_color=(72, 62, 52)
    )
    f_card = _make_trade_crate_card_frame(store)
    f_dirty_red = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 50, 45))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    mod = IslandCargoModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == f"island.cargo:berth_{berth_idx}")
    modules: list[BaseGameplayModule] = [mod]
    if with_factory_provider:
        modules.append(_FactorySnapshotProviderModule(initial_stock={"烤鱼": 10}))
    reg = ModuleRegistry(modules)
    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 20,
            "factory": {"enabled": True, "demandPriority": ["trade"]},
        }
    }
    c_state: dict[str, Any] = {
        "screen": "hud",
        "loaded_count": 0,
        "preempt_armed": False,
        "touched_berths": set(),
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == f"trade_berth_{berth_idx}_btn":
            if mode == "noop":
                return [OcrLine("返回中", 0.99)]
            return [OcrLine("全部交货", 0.99)]
        if roi_name and roi_name.startswith("trade_berth_") and roi_name.endswith("_btn"):
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_crate_detail" and frame_id == "card":
            owned = max(2, 10 - c_state["loaded_count"] * 2)
            return [OcrLine("烤鱼", 0.99), OcrLine(f"需要: {owned}/2", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        preempt_check_fn=lambda: bool(c_state["preempt_armed"]),
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "trade:open_port" in label:
            c_state["screen"] = "hud" if mode == "entry_not_opened" else "port_before"
        elif "trade:open_crate_b" in label:
            for b in (1, 2, 3):
                if f"_b{b}_" in label:
                    c_state["touched_berths"].add(b)
            c_state["screen"] = "card"
        elif "trade:load_crate_b" in label:
            if mode != "no_change":
                c_state["loaded_count"] += 1
                c_state["screen"] = "port_after"
                if mode == "preempt" and c_state["loaded_count"] >= 1:
                    c_state["preempt_armed"] = True
            # mode == "no_change" 时保持停留在 card，验证无变化拦截
        elif "trade:dismiss_crate" in label:
            c_state["screen"] = "port_after" if c_state["loaded_count"] > 0 else "port_before"
        elif "trade:close_port" in label or "withdraw_close_port" in label:
            if mode == "dirty_exit_degraded":
                c_state["screen"] = "dirty_red"
            elif mode == "dirty_exit_breaker":
                c_state["screen"] = "stuck"
            else:
                c_state["screen"] = "hud"
        elif "red_back" in label and c_state["screen"] == "dirty_red":
            c_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=c_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "port_before": lambda: ("port_before", f_port_before),
            "port_after": lambda: ("port_after", f_port_after),
            "card": lambda: ("card", f_card),
            "dirty_red": lambda: ("dirty_red", f_dirty_red),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, c_state


def _make_cargo_berth_scenario(berth_idx: int) -> TaskContractScenario:
    def _normal() -> ContractCaseSetup:
        unit, harness, st = _build_cargo_berth_harness(berth_idx=berth_idx, mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda _h, _r: st["touched_berths"] == {berth_idx},
        )

    def _noop() -> ContractCaseSetup:
        unit, harness, st = _build_cargo_berth_harness(berth_idx=berth_idx, mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
            expected_post_withdraw_check=lambda _h, _r: len(st["touched_berths"]) == 0,
        )

    def _fp() -> ContractCaseSetup:
        unit, harness, _ = _build_cargo_berth_harness(berth_idx=berth_idx, mode="no_change")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
        )

    def _missing_facts() -> ContractCaseSetup:
        unit, harness, _ = _build_cargo_berth_harness(
            berth_idx=berth_idx, mode="normal", with_factory_provider=True
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_missing_facts=("island.factory:snapshot",),
            expected_auto_ran_deps=("test.factory_stub:collect",),
        )

    def _preempt() -> ContractCaseSetup:
        unit, harness, st = _build_cargo_berth_harness(berth_idx=berth_idx, mode="preempt")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, r: (
                st["loaded_count"] == 1
                and st["touched_berths"] == {berth_idx}
                and r.pipeline_report is not None
                and r.pipeline_report.outcome.made_progress is True
            ),
        )

    def _dirty_deg() -> ContractCaseSetup:
        unit, harness, _ = _build_cargo_berth_harness(
            berth_idx=berth_idx, mode="dirty_exit_degraded"
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
        )

    def _dirty_brk() -> ContractCaseSetup:
        unit, harness, _ = _build_cargo_berth_harness(
            berth_idx=berth_idx, mode="dirty_exit_breaker"
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
            expect_exit_circuit_breaker=True,
        )

    def _hard_int() -> ContractCaseSetup:
        unit, harness, _ = _build_cargo_berth_harness(berth_idx=berth_idx, mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
            inject_stock={"烤鱼": 10},
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id=f"island.cargo:berth_{berth_idx}",
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_fp,
        missing_facts=_missing_facts,
        soft_preempt_and_recovery=_preempt,
        dirty_exit_escalation_degraded=_dirty_deg,
        dirty_exit_escalation_breaker=_dirty_brk,
        hard_interrupt=_hard_int,
    )


@pytest.mark.parametrize("berth_idx", [1, 2, 3])
@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_island_cargo_three_berths_contract_matrix(berth_idx: int, case_id: str) -> None:
    run_contract_matrix_case(_make_cargo_berth_scenario(berth_idx), case_id)


@pytest.mark.asyncio
async def test_island_cargo_panel_batch_vs_standalone_single_berth_isolation(
    tmp_path: Path,
) -> None:
    """贸易 3 泊位专项验证：
    1. 完整调度波次（TaskScheduler + PanelBatchSession）一次进港合并处理 3 泊位并逐泊位独立裁决；
    2. StandaloneTaskRunner 单泊位运行（berth_2）严格隔离，绝不触碰 berth_1 与 berth_3！
    """
    store, sink, acc_id = _create_sink(
        tmp_path, db_name="cargo_batch_vs_standalone.db"
    )
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    f_port_1 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "ready"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    f_port_2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "loaded"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
        bg_color=(72, 62, 52),
    )
    f_port_3 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "loaded"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
        bg_color=(80, 70, 60),
    )
    f_card = _make_trade_crate_card_frame(tpl_store)

    # Part 1: 完整调度波次合并进港（仅 1 次 open_port，3 泊位各自独立结案）
    cargo_mod = IslandCargoModule()
    fac_stub = _FactorySnapshotProviderModule(initial_stock={"烤鱼": 10})
    reg = ModuleRegistry([cargo_mod, fac_stub])
    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 20,
            "factory": {"enabled": True, "demandPriority": ["trade"]},
        }
    }
    proj = project_scheduling_config(cfg, module_registry=reg)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    state: dict[str, Any] = {"screen": "hud", "loaded": 0, "open_port_clicks": 0, "berths": set()}

    def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name in ("trade_berth_1_btn", "trade_berth_2_btn"):
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_berth_3_btn":
            return [OcrLine("返回时间: 00:10:00", 0.99)]
        if roi_name == "trade_crate_detail" and frame_id == "card":
            return [OcrLine("烤鱼", 0.99), OcrLine("需要: 6/2", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "trade:open_port" in label:
            state["open_port_clicks"] += 1
            state["screen"] = "port"
        elif "trade:open_crate_b" in label:
            for b in (1, 2, 3):
                if f"_b{b}_" in label:
                    state["berths"].add(b)
            state["screen"] = "card"
        elif "trade:load_crate_b" in label:
            state["loaded"] += 1
            state["screen"] = "port"
        elif "trade:close_port" in label:
            state["screen"] = "hud"

    def _port_frame() -> tuple[str, np.ndarray]:
        if state["loaded"] >= 2:
            return ("port_3", f_port_3)
        if state["loaded"] == 1:
            return ("port_2", f_port_2)
        return ("port_1", f_port_1)

    _install_dynamic_screen_driver(
        harness,
        state=state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "port": _port_frame,
            "card": lambda: ("card", f_card),
        },
        on_click=_on_click,
    )

    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="cargo-batch",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=harness.bundle.ports,
        safety=harness.safety,
        now_ms=harness.bundle.clock.now_ms(),
        clock_fn=harness.bundle.clock.now_ms,
    )
    ctx.post_click_settle_s = 0.0
    ctx.ship_depart_settle_s = 0.0
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    sched = TaskScheduler(registry=reg, ledger=ledger, clock_fn=harness.bundle.clock.now_ms)
    await sched.hydrate(ctx)
    steps = await sched.drain_until_quiescent(ctx)

    # 先跑前置事实 test.factory_stub:collect，再一次合并进港处理全部 3 泊位
    assert state["open_port_clicks"] == 1
    assert state["berths"] == {1, 2}
    assert any(s.task_id == "island.cargo:berth_1" for s in steps)
    assert sched.get_task_view("island.cargo:berth_1").state.value == "finished"
    assert sched.get_task_view("island.cargo:berth_2").state.value == "finished"
    assert sched.get_task_view("island.cargo:berth_3").state.value == "waiting"
    assert sched.get_task_view("island.cargo:berth_3").reason == "waiting_schedule"

    # Part 2: StandaloneTaskRunner 单泊位独立运行 berth_2 -> 严禁触碰 berth_1 与 berth_3
    unit_b2, harness_b2, st_b2 = _build_cargo_berth_harness(berth_idx=2, mode="normal")
    rep_b2 = await harness_b2.runner.run_task_unit(
        unit_b2,
        harness_b2.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {"烤鱼": 10}}},
        inject_stock={"烤鱼": 10},
    )
    assert rep_b2.ok is True
    assert rep_b2.pipeline_report is not None
    assert rep_b2.pipeline_report.peer_reports == {}
    assert st_b2["touched_berths"] == {2}


# ---------------------------------------------------------------------------
# 切片 4：guild.order:recruit（6 项契约矩阵 + 软抢占 + 单槽熔断防 DAILY 假阳性）
# ---------------------------------------------------------------------------


def _paste_scaled_item(
    frame: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    center: tuple[int, int],
    *,
    panel: str,
) -> None:
    tmpl = store.get_item_template(item_name)
    scale = store.calibration.get_panel_scale(panel) / store.calibration.get_panel_scale(
        tmpl.reference_panel
    )
    th, tw = tmpl.image_bgr.shape[:2]
    rtw = max(8, int(round(tw * scale)))
    rth = max(8, int(round(th * scale)))
    resized = cv2.resize(tmpl.image_bgr, (rtw, rth), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x1 = cx - rtw // 2
    y1 = cy - rth // 2
    frame[y1 : y1 + rth, x1 : x1 + rtw] = resized


def _make_alliance_cities_frame(
    store: VisionTemplateStore, *, has_recommended: bool
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (55, 60, 75), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    if has_recommended:
        _paint_green(frame, 63, 580, 103, 620)
    return frame


def _make_guild_recruit_frame(
    store: VisionTemplateStore,
    slots: Sequence[tuple[str, bool]],
    *,
    bg_color: tuple[int, int, int] = (58, 52, 68),
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    slot_xs = (256, 447, 634)
    for idx, (item_name, is_red) in enumerate(slots):
        sx = slot_xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1020), panel="guild")
        if is_red:
            _paint_red(frame, sx - 50, 1085, sx - 10, 1120)
    _paint_green(frame, 380, 1290, 540, 1325)
    return frame


def _build_guild_harness(
    *,
    mode: str,
    with_factory_provider: bool = False,
    daily_limit: int = 2,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_cities_rec = _make_alliance_cities_frame(store, has_recommended=True)
    f_cities_no_rec = _make_alliance_cities_frame(store, has_recommended=False)
    f_recruit_1 = _make_guild_recruit_frame(
        store, [("海藻酒", False), ("衣服", False), ("酒精", False)], bg_color=(58, 52, 68)
    )
    f_recruit_2 = _make_guild_recruit_frame(
        store, [("酒精", False), ("海藻酒", False), ("衣服", False)], bg_color=(72, 66, 82)
    )
    f_recruit_slot_breaker = _make_guild_recruit_frame(
        store, [("海藻酒", True), ("衣服", False), ("酒精", False)], bg_color=(64, 58, 74)
    )
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    mod = GuildOrderModule()
    unit = mod.task_units()[0]
    modules: list[BaseGameplayModule] = [mod]
    if with_factory_provider:
        modules.append(
            _FactorySnapshotProviderModule(
                initial_stock={"海藻酒": 10, "衣服": 10, "酒精": 10}
            )
        )
    reg = ModuleRegistry(modules)
    cfg = {
        "guild": {
            "enabled": True,
            "order": True,
            "orderDailyLimit": daily_limit,
            "orderShortage": "produce",
        },
        "island": {"factory": {"enabled": True, "demandPriority": ["guild"]}},
    }
    g_state: dict[str, Any] = {
        "screen": "hud",
        "submitted": 0,
        "preempt_armed": False,
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "guild_cities_title" and frame_id == "cities":
            return [OcrLine("联盟城市", 0.99)]
        if roi_name == "guild_recommended_badge" and frame_id == "cities":
            return [OcrLine("推荐", 0.99)] if mode != "noop" else []
        if roi_name in ("guild_slot_0", "guild_slot_1", "guild_slot_2"):
            if frame_id == "recruit_slot_breaker":
                return [OcrLine("0/12" if roi_name == "guild_slot_0" else "5/2", 0.99)]
            if mode == "no_change":
                return [OcrLine("5/1", 0.99)]
            rem = max(1, 5 - g_state["submitted"])
            return [OcrLine(f"{rem}/1", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        preempt_check_fn=lambda: bool(g_state["preempt_armed"]),
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "guild:open_cities" in label:
            g_state["screen"] = "hud" if mode == "entry_not_opened" else "cities"
        elif "guild:open_recommended_city" in label:
            if mode == "slot_breaker":
                g_state["screen"] = "recruit_slot_breaker"
            else:
                g_state["screen"] = "recruit_1"
        elif "guild:submit_recruit" in label:
            if mode != "no_change":
                g_state["submitted"] += 1
                g_state["screen"] = "recruit_2" if g_state["submitted"] % 2 == 1 else "recruit_1"
                if mode == "preempt" and g_state["submitted"] >= 1:
                    g_state["preempt_armed"] = True
        elif "guild:exit_alliance" in label or "guild:withdraw_exit" in label:
            if mode == "dirty_exit_degraded":
                g_state["screen"] = "dirty_red"
            elif mode == "dirty_exit_breaker":
                g_state["screen"] = "stuck"
            else:
                g_state["screen"] = "hud"
        elif "red_back" in label and g_state["screen"] == "dirty_red":
            g_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=g_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "cities": lambda: (
                "cities",
                f_cities_no_rec if mode == "noop" else f_cities_rec,
            ),
            "recruit_1": lambda: ("recruit_1", f_recruit_1),
            "recruit_2": lambda: ("recruit_2", f_recruit_2),
            "recruit_slot_breaker": lambda: ("recruit_slot_breaker", f_recruit_slot_breaker),
            "dirty_red": lambda: ("dirty_red", f_cities_rec),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, g_state


def _make_guild_scenario() -> TaskContractScenario:
    base_stock = {"海藻酒": 10, "衣服": 10, "酒精": 10}
    base_facts = {"island.factory:snapshot": {"stock": base_stock}}

    def _normal() -> ContractCaseSetup:
        unit, harness, st = _build_guild_harness(mode="normal", daily_limit=2)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                st["submitted"] == 2 and h.ctx.daily_ledger.get("guildOrdersCompleted") == 2
            ),
        )

    def _noop() -> ContractCaseSetup:
        unit, harness, _ = _build_guild_harness(mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _fp() -> ContractCaseSetup:
        unit, harness, _ = _build_guild_harness(mode="no_change")
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
        )

    def _missing() -> ContractCaseSetup:
        unit, harness, _ = _build_guild_harness(
            mode="normal", with_factory_provider=True, daily_limit=1
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_missing_facts=("island.factory:snapshot",),
            expected_auto_ran_deps=("test.factory_stub:collect",),
        )

    def _preempt() -> ContractCaseSetup:
        unit, harness, st = _build_guild_harness(mode="preempt", daily_limit=3)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, r: (
                st["submitted"] == 1
                and r.pipeline_report is not None
                and r.pipeline_report.outcome.made_progress is True
            ),
        )

    return TaskContractScenario(
        task_id="guild.order:recruit",
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_fp,
        missing_facts=_missing,
        soft_preempt_and_recovery=_preempt,
        dirty_exit_escalation_degraded=lambda: ContractCaseSetup(
            unit=(x := _build_guild_harness(mode="dirty_exit_degraded", daily_limit=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
        ),
        dirty_exit_escalation_breaker=lambda: ContractCaseSetup(
            unit=(x := _build_guild_harness(mode="dirty_exit_breaker", daily_limit=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
            expect_exit_circuit_breaker=True,
        ),
        hard_interrupt=lambda: ContractCaseSetup(
            unit=(x := _build_guild_harness(mode="normal", daily_limit=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        ),
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_guild_order_recruit_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_guild_scenario(), case_id)


@pytest.mark.asyncio
async def test_guild_order_slot_breaker_never_marks_daily_without_positive_daily_cap() -> None:
    """联盟募兵单槽熔断（need > 10）绝不无正向当日上限计数证据直接标 FinishScope.DAILY。"""
    unit, harness, _ = _build_guild_harness(mode="slot_breaker", daily_limit=5)
    report = await harness.runner.run_task_unit(
        unit,
        harness.ctx,
        inject_facts={"island.factory:snapshot": {"stock": {"海藻酒": 10, "衣服": 10, "酒精": 10}}},
        inject_stock={"海藻酒": 10, "衣服": 10, "酒精": 10},
    )
    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.pipeline_report.outcome.finish_scope is FinishScope.CYCLE
    assert report.pipeline_report.outcome.made_progress is False


# ---------------------------------------------------------------------------
# 切片 5：island.resident:deliver（6 项契约矩阵 + 满 40 单正向证据 + 不锁仓校验）
# ---------------------------------------------------------------------------


def _make_resident_panel_frame(
    store: VisionTemplateStore,
    items: Sequence[tuple[str, bool]],
    *,
    green_submit: bool = True,
    bg_color: tuple[int, int, int] = (62, 58, 72),
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    xs_by_cnt = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_by_cnt[len(items)]
    for idx, (item_name, is_red) in enumerate(items):
        sx = xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1320), panel="resident")
        if is_red:
            _paint_red(frame, sx - 45, 1385, sx - 8, 1418)
    if green_submit:
        _paint_green(frame, 360, 1525, 530, 1590)
    return frame


def _build_resident_harness(
    *,
    mode: str,
    with_factory_provider: bool = False,
    daily_cap: int = 2,
    initial_completed: int = 0,
) -> tuple[AutonomousTaskUnit, ContractTestHarness, dict[str, Any]]:
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_res_1 = _make_resident_panel_frame(
        store, [("海藻酒", False)], green_submit=True, bg_color=(62, 58, 72)
    )
    f_res_2 = _make_resident_panel_frame(
        store, [("衣服", False)], green_submit=True, bg_color=(76, 72, 86)
    )
    f_res_blocked = _make_resident_panel_frame(
        store, [("酒精", True)], green_submit=False, bg_color=(56, 52, 64)
    )
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    mod = IslandResidentModule()
    unit = mod.task_units()[0]
    modules: list[BaseGameplayModule] = [mod]
    if with_factory_provider:
        modules.append(
            _FactorySnapshotProviderModule(
                initial_stock={"海藻酒": 10, "衣服": 10}
            )
        )
    reg = ModuleRegistry(modules)
    cfg = {
        "island": {
            "resident": {
                "enabled": True,
                "dailyCap": daily_cap,
                "blockedMaterials": ["酒精"],
                "skipProductionRequiredOrders": False,
            },
            "factory": {"enabled": True, "demandPriority": ["resident"]},
        }
    }
    r_state: dict[str, Any] = {
        "screen": "hud",
        "submitted": 0,
        "preempt_armed": False,
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "resident_slot_count" and frame_id and frame_id.startswith("res"):
            return [OcrLine("1", 0.99)]
        if roi_name == "resident_slot_0":
            if frame_id == "res_blocked":
                return [OcrLine("0/2", 0.99)]
            if mode == "no_change":
                return [OcrLine("5/1", 0.99)]
            rem = max(1, 5 - r_state["submitted"])
            return [OcrLine(f"{rem}/1", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        daily_ledger={"residentOrdersCompleted": initial_completed},
        preempt_check_fn=lambda: bool(r_state["preempt_armed"]),
    )
    harness.bundle.ocr._resolver = _ocr_resolver

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "resident:open_plaza" in label:
            if mode == "entry_not_opened":
                r_state["screen"] = "hud"
            elif mode == "noop":
                r_state["screen"] = "res_blocked"
            else:
                r_state["screen"] = "res_1"
        elif "resident:submit_tab" in label:
            if mode != "no_change":
                r_state["submitted"] += 1
                r_state["screen"] = "res_2" if r_state["submitted"] % 2 == 1 else "res_1"
                if mode == "preempt" and r_state["submitted"] >= 1:
                    r_state["preempt_armed"] = True
        elif "resident:close_plaza" in label:
            if mode == "dirty_exit_degraded":
                r_state["screen"] = "dirty_red"
            elif mode == "dirty_exit_breaker":
                r_state["screen"] = "stuck"
            else:
                r_state["screen"] = "hud"
        elif "red_back" in label and r_state["screen"] == "dirty_red":
            r_state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=r_state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "res_1": lambda: ("res_1", f_res_1),
            "res_2": lambda: ("res_2", f_res_2),
            "res_blocked": lambda: ("res_blocked", f_res_blocked),
            "dirty_red": lambda: ("dirty_red", f_res_1),
            "stuck": lambda: ("stuck", f_stuck),
        },
        on_click=_on_click,
    )
    return unit, harness, r_state


def _make_resident_scenario() -> TaskContractScenario:
    base_stock = {"海藻酒": 10, "衣服": 10}
    base_facts = {"island.factory:snapshot": {"stock": base_stock}}

    def _normal() -> ContractCaseSetup:
        # 从 38 单开始再交 2 单达 40 单满额 -> 命中正向计数证据判 FinishScope.DAILY
        unit, harness, st = _build_resident_harness(
            mode="normal", daily_cap=40, initial_completed=38
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                st["submitted"] == 2
                and h.ctx.daily_ledger.get("residentOrdersCompleted") == 40
                and unit.descriptor.establishes_reservation is False
            ),
        )

    def _noop() -> ContractCaseSetup:
        unit, harness, _ = _build_resident_harness(mode="noop", daily_cap=40)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _fp() -> ContractCaseSetup:
        unit, harness, _ = _build_resident_harness(mode="no_change", daily_cap=40)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
        )

    def _missing() -> ContractCaseSetup:
        unit, harness, _ = _build_resident_harness(
            mode="normal", with_factory_provider=True, daily_cap=1
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            expected_missing_facts=("island.factory:snapshot",),
            expected_auto_ran_deps=("test.factory_stub:collect",),
        )

    def _preempt() -> ContractCaseSetup:
        unit, harness, st = _build_resident_harness(mode="preempt", daily_cap=5)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            inject_facts=base_facts,
            inject_stock=base_stock,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, r: (
                st["submitted"] == 1
                and r.pipeline_report is not None
                and r.pipeline_report.outcome.made_progress is True
            ),
        )

    return TaskContractScenario(
        task_id="island.resident:deliver",
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_fp,
        missing_facts=_missing,
        soft_preempt_and_recovery=_preempt,
        dirty_exit_escalation_degraded=lambda: ContractCaseSetup(
            unit=(x := _build_resident_harness(mode="dirty_exit_degraded", daily_cap=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
        ),
        dirty_exit_escalation_breaker=lambda: ContractCaseSetup(
            unit=(x := _build_resident_harness(mode="dirty_exit_breaker", daily_cap=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
            expect_exit_circuit_breaker=True,
        ),
        hard_interrupt=lambda: ContractCaseSetup(
            unit=(x := _build_resident_harness(mode="normal", daily_cap=1))[0],
            harness=x[1],
            inject_facts=base_facts,
            inject_stock=base_stock,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        ),
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_island_resident_deliver_contract_matrix(case_id: str) -> None:
    run_contract_matrix_case(_make_resident_scenario(), case_id)


def test_batch_c_all_9_tasks_declared_as_first_class_autonomous_units() -> None:
    """确认批次 C 全部 5 模块 9 个真实任务均为一等自治任务单元（非 LegacyModuleTaskAdapter）并自声明 watched_config_paths。"""
    reg = ModuleRegistry(
        [
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
            BattleTrialModule(),
            WelfareDailyModule(),
        ]
    )
    units = reg.all_task_units()
    task_ids = [u.descriptor.task_id for u in units]
    assert task_ids == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
        "guild.order:recruit",
        "island.resident:deliver",
        "battle.trial:sweep",
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
    ]
    for unit in units:
        assert not getattr(unit, "is_legacy_adapter", False), (
            f"{unit.descriptor.task_id} 不应退化为 LegacyModuleTaskAdapter"
        )
        assert len(unit.descriptor.watched_config_paths) >= 1, (
            f"{unit.descriptor.task_id} 必须自声明 watched_config_paths"
        )
        if unit.descriptor.task_id != "welfare.daily:idle_chest":
            assert unit.descriptor.preemptible is True, (
                f"{unit.descriptor.task_id} 应开启 preemptible=True 安全检查点"
            )
        else:
            assert unit.descriptor.preemptible is False


@pytest.mark.asyncio
async def test_panel_group_batch_emits_peer_berth_progress_event_when_primary_berth_has_no_progress() -> None:
    """PR #115 Spec-3 回归：panel_group 批处理绝不吞没兄弟泊位进展事件。

    场景：调度器合批派发 island.cargo:berth_1（主泊位，全缺货无装货 -> made_progress=False）
    与 island.cargo:berth_2（兄弟泊位，装船 1 箱成功发船 -> made_progress=True）。
    断言兄弟泊位 berth_2 的进展事件经 _normalize_task_event 准确发射，绝不被主泊位无进展静默丢弃。
    """
    from backend.engine.core.scheduler import TaskScheduler

    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    # berth_1 缺 2 箱（均缺货），berth_2 缺 1 箱（现货可装），berth_3 已满
    berth_before = {
        1: ["loaded", "loaded", "shortage", "shortage"],
        2: ["loaded", "loaded", "loaded", "ready"],
        3: ["loaded", "loaded", "loaded", "loaded"],
    }
    berth_after = {
        1: ["loaded", "loaded", "shortage", "shortage"],
        2: ["loaded", "loaded", "loaded", "loaded"],
        3: ["loaded", "loaded", "loaded", "loaded"],
    }
    f_port_before = _make_trade_port_frame(store, berth_crates=berth_before)
    f_port_after = _make_trade_port_frame(store, berth_crates=berth_after, bg_color=(72, 62, 52))
    f_card = _make_trade_crate_card_frame(store)

    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 20,
            "factory": {"enabled": True, "demandPriority": ["trade"]},
        }
    }
    state: dict[str, Any] = {
        "screen": "hud",
        "active_berth": 0,
        "loaded_b2": False,
    }

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name and roi_name.startswith("trade_berth_") and roi_name.endswith("_btn"):
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_crate_detail" and frame_id == "card":
            if state["active_berth"] == 2:
                return [OcrLine("烤鱼", 0.99), OcrLine("需要: 10/2", 0.99)]
            # berth_1 缺货：拥有 0 / 需要 5
            return [OcrLine("海藻酒", 0.99), OcrLine("需要: 0/5", 0.99)]
        return []

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
    )
    harness.bundle.ocr._resolver = _ocr_resolver
    harness.fact_store.set_fact("island.factory:snapshot", {"stock": {"烤鱼": 10}}, scope=FactScope.WAVE)
    harness.ledger.observe_live_stock("烤鱼", 10)
    harness.ledger.observe_live_stock("海藻酒", 0)

    def _on_click(_x: float, _y: float, label: str) -> None:
        if "trade:open_port" in label:
            state["screen"] = "port_before"
        elif "trade:open_crate_b2_" in label:
            state["active_berth"] = 2
            state["screen"] = "card"
        elif "trade:open_crate_b1_" in label:
            state["active_berth"] = 1
            state["screen"] = "card"
        elif "trade:load_crate_b2_" in label:
            state["loaded_b2"] = True
            state["screen"] = "port_after"
        elif "trade:dismiss_crate" in label:
            state["screen"] = "port_after" if state["loaded_b2"] else "port_before"
        elif "trade:close_port" in label or "withdraw_close_port" in label:
            state["screen"] = "hud"

    _install_dynamic_screen_driver(
        harness,
        state=state,
        screen_frames={
            "hud": lambda: ("hud", f_hud),
            "port_before": lambda: ("port_before", f_port_before),
            "port_after": lambda: ("port_after", f_port_after),
            "card": lambda: ("card", f_card),
        },
        on_click=_on_click,
    )

    from backend.engine.core.context import CycleContext

    cycle_ctx = CycleContext(
        account_id=harness.ctx.account_id,
        epoch=harness.ctx.epoch,
        day_key=harness.ctx.day_key,
        sink=None,
        desired_config=cfg,
        ports=harness.ctx.ports,
        ledger=harness.ledger,
        fact_store=harness.fact_store,
        projection=harness.ctx.projection,
        post_click_settle_s=0.0,
        ship_depart_settle_s=0.0,
    )
    scheduler = TaskScheduler(
        registry=reg,
        ledger=harness.ledger,
        fact_store=harness.fact_store,
        clock_fn=cycle_ctx.now_ms,
    )
    await scheduler.hydrate(cycle_ctx)
    scheduler.mark_ledger_fresh()
    step = await scheduler.step_once(cycle_ctx)
    assert step is not None
    assert step.task_id == "island.cargo:berth_1"
    assert step.outcome.made_progress is False
    assert "island.cargo:berth_2" in step.outcome.peer_outcomes
    assert step.outcome.peer_outcomes["island.cargo:berth_2"].made_progress is True

    # 兄弟泊位 berth_2 装船成功事件绝不能被主泊位无进展吞没！
    assert step.emitted_event is not None
    assert step.emitted_event["module"] == "贸易港口"
    assert step.emitted_event["meta"]["taskId"] == "island.cargo:berth_2"
    assert "贸易装船 1 箱" in step.emitted_event["desc"]
    assert hasattr(step, "emitted_events")
    assert len(step.emitted_events) == 1
    assert step.emitted_events[0]["meta"]["taskId"] == "island.cargo:berth_2"




