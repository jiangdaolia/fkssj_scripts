"""工单 #111 批次 A（6 模块 7 任务）强制 6 项离线契约测试矩阵与自治契约验证（ADR-0014）。

公共测试接缝：
- `ModuleRegistry` + `StandaloneTaskRunner` + `TaskPipelineExecutor` + `FactStore` + `SharedResourceLedger`
- `tests.helpers.task_contract_matrix`（6 项强制契约不变量）
- 离线六端口 `build_offline_platform_ports`（零 PyObjC、10 类付费硬黑名单零命中）
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    EligibilityView,
    FactScope,
    FinishScope,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.engine.core.fact_store import (
    BUILTIN_HUD_BASELINE_PROVIDER_ID,
    FACT_HUD_BASIC_MATERIALS,
    FACT_HUD_TOP_BAR,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.basic import (
    FACT_BASIC_FIXED_REDUCTION,
    IslandBasicModule,
)
from backend.engine.modules.island.building import (
    FACILITY_BUBBLE_ROI,
    RESOURCE_COLLECTOR_ROI,
    IslandBuildingModule,
)
from backend.engine.modules.island.floater import (
    FLOATER_COOLDOWN_MS,
    IslandFloaterModule,
)
from backend.engine.modules.island.gather import (
    GATHER_AUTO_GEAR_ROI,
    IslandDivingModule,
    IslandFishingModule,
    IslandSalvageModule,
)
from backend.engine.pipeline_types import BasicMaterialStatus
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

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_T0_MS = int(datetime(2026, 12, 16, 10, 35, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


# ---------------------------------------------------------------------------
# 1. island.basic:calibration 契约矩阵与元数据验证
# ---------------------------------------------------------------------------


def _build_basic_calibration_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _clean() -> np.ndarray:
        return synthesize_clean_hud_frame(tpl_store)

    def _panel(color: tuple[int, int, int] = (60, 75, 110)) -> np.ndarray:
        return synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=color)

    def _dirty_no_back() -> np.ndarray:
        return synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(40, 35, 55))

    def _make_unit() -> tuple[IslandBasicModule, AutonomousTaskUnit, ModuleRegistry]:
        mod = IslandBasicModule()
        units = mod.task_units()
        assert len(units) == 1
        reg = ModuleRegistry([mod])
        return mod, units[0], reg

    def _setup_normal() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 帧序：
        # f0: entry_gate(clean) -> 复用给内置 hud.top_bar
        # f1: enter 指挥中心委任(panel)
        # f2: execute 藏品 [i](panel)
        # f3: withdraw 首帧检查(clean，execute 末尾已点返回退回主界面) -> 零点击短路
        # f4: exit_gate(clean)
        harness = build_contract_offline_context(
            frames=[
                ("hud_0", _clean()),
                ("cmd_panel", _panel((60, 75, 110))),
                ("coll_panel", _panel((75, 65, 115))),
                ("hud_after", _clean()),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            ocr_entries={
                ("hud_0", "top_bar"): [OcrLine("24级", 0.99), OcrLine("金币 500万", 0.99)],
                ("cmd_panel", "command_center_appoint"): [OcrLine("生产时间减少 12分钟", 0.98)],
                ("coll_panel", "collection_bonus_info"): [OcrLine("全工厂生产时间减少 10分钟", 0.99)],
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.fact_store.is_fresh(
                    FACT_BASIC_FIXED_REDUCTION,
                    now_ms=h.ctx.now_ms(),
                    day_key=h.ctx.day_key,
                )
                and h.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION).total_fixed_reduction_secs
                == 1320
            ),
        )

    def _setup_verified_noop() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 当日台账已校准缓存命中 -> 零点击复写 FactStore，合法静默完结
        harness = build_contract_offline_context(
            frames=[("hud_0", _clean())],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            daily_ledger={
                "dayKey": "2026-12-16",
                "fixedReductionCalibrated": True,
                "fixedReductionSecs": 1200,
                "reductionProfile": {"commandCenterSecs": 600, "collectionSecs": 600},
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            skip_preflight=True,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 指挥中心委任 OCR 全空 -> 进场验真失败转 DEGRADED，绝不写当日台账与 DAILY 事实
        harness = build_contract_offline_context(
            frames=[
                ("hud_0", _clean()),
                ("cmd_empty", _panel()),
                ("cmd_empty_wd", _panel()),
                ("hud_back", _clean()),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            ocr_entries={
                ("cmd_empty", "command_center_appoint"): [],
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=True,
            expected_post_withdraw_check=lambda h, _r: (
                not bool(h.ctx.daily_ledger.get("fixedReductionCalibrated"))
                and not h.fact_store.is_fresh(FACT_BASIC_FIXED_REDUCTION)
            ),
        )

    def _setup_recoverable_error_and_withdraw() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 指挥中心进场成功后，藏品 OCR 抛可恢复异常 -> 触发幂等 withdraw 点红返回退回干净 HUD 并记 DEGRADED
        def _resolver(_roi_bgr: Any, frame_id: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
            if roi_name == "command_center_appoint" and frame_id == "cmd_panel":
                return [OcrLine("生产时间减少 10分钟", 0.98)]
            if roi_name == "collection_bonus_info":
                raise ValueError("collection_ocr_transient_error")
            return []

        harness = build_contract_offline_context(
            frames=[
                ("hud_0", _clean()),
                ("cmd_panel", _panel()),
                ("coll_panel", _panel()),
                ("coll_panel_wd1", _panel()),
                ("coll_panel_wd2", _panel()),
                ("hud_clean", _clean()),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
        )
        harness.bundle.ocr._resolver = _resolver
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
        )

    def _setup_dirty_exit_degraded() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # withdraw 耗尽内部撤退步数后仍停在带 red_back_btn 的面板 -> exit_gate 补跑 HudGate 收敛并降级 DEGRADED
        harness = build_contract_offline_context(
            frames=[
                ("hud_0", _clean()),
                ("cmd_empty", _panel()),
                ("still_panel_1", _panel()),
                ("still_panel_2", _panel()),
                ("still_panel_3", _panel()),
                ("still_panel_4", _panel()),
                ("still_panel_exit", _panel()),
                ("hud_recovered", _clean()),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(unit=unit, harness=harness, registry=reg)

    def _setup_dirty_exit_breaker() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 无 red_back_btn 未知阻塞遮罩 -> withdraw 与 exit_gate 补跑 HudGate 均无法收敛 -> 穿透 CircuitBreakerTrippedError
        harness = build_contract_offline_context(
            frames=[
                ("hud_0", _clean()),
                ("unknown_modal", _dirty_no_back()),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            repeat_last=True,
        )
        return ContractCaseSetup(unit=unit, harness=harness, registry=reg)

    def _setup_hard_interrupt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        harness = build_contract_offline_context(
            frames=[("hud_0", _clean()), ("cmd_panel", _panel())],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        )

    return TaskContractScenario(
        task_id="island.basic:calibration",
        normal_flow=_setup_normal,
        verified_noop=_setup_verified_noop,
        false_positive=_setup_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_setup_recoverable_error_and_withdraw,
        dirty_exit_escalation_degraded=_setup_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_setup_dirty_exit_breaker,
        hard_interrupt=_setup_hard_interrupt,
    )


def test_basic_calibration_descriptor_and_pure_eligibility() -> None:
    mod = IslandBasicModule()
    units = mod.task_units()
    assert len(units) == 1
    unit = units[0]
    assert isinstance(unit, AutonomousTaskUnit)
    desc = unit.descriptor
    assert desc.task_id == "island.basic:calibration"
    assert desc.leaves_clean_hud is True
    assert ("basic", "hostingTime") in desc.watched_config_paths
    assert any(
        p.fact_key == FACT_BASIC_FIXED_REDUCTION and p.scope is FactScope.DAILY
        for p in desc.provides_facts
    )
    assert any(r.fact_key == FACT_HUD_TOP_BAR and r.hard is False for r in desc.requires_facts)

    # 纯只读资格评估（#193：每日固定减时校准已停用，不再主动进入指挥中心/藏品页）
    view_runnable = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={},
        daily_ledger={},
    )
    elig_default = unit.evaluate_eligibility(view_runnable)
    assert elig_default.status is TaskEligibilityStatus.DISABLED
    assert elig_default.reason == "daily_calibration_retired"

    view_done = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={},
        daily_ledger={"dayKey": "2026-12-16", "fixedReductionCalibrated": True},
    )
    assert unit.evaluate_eligibility(view_done).status is TaskEligibilityStatus.DISABLED


def test_contract_matrix_island_basic_calibration_retired() -> None:
    """#193：island.basic:calibration 停用后，调度器永不执行且零点击指挥中心/藏品页。"""
    import asyncio
    from backend.engine.core.executor import TaskPipelineExecutor

    scenario = _build_basic_calibration_scenario()
    setup = scenario.normal_flow()
    res = asyncio.run(
        TaskPipelineExecutor().run_task_unit(
            setup.unit,
            setup.harness.ctx,
        )
    )
    assert res.outcome.status is TaskOutcomeStatus.COMPLETED
    assert len(setup.harness.bundle.raw_input.clicks) == 0


# ---------------------------------------------------------------------------
# 2. island.building:collector & island.building:facility_bubbles 契约矩阵
# ---------------------------------------------------------------------------


def _paint_roi(
    frame: np.ndarray,
    roi: tuple[int, int, int, int],
    color_bgr: tuple[int, int, int],
) -> np.ndarray:
    out = frame.copy()
    x1, y1, x2, y2 = roi
    out[y1:y2, x1:x2] = color_bgr
    return out


def _build_building_collector_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _clean() -> np.ndarray:
        return synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))

    def _make_unit() -> tuple[IslandBuildingModule, AutonomousTaskUnit, ModuleRegistry]:
        mod = IslandBuildingModule()
        units = mod.task_units()
        unit = next(u for u in units if u.descriptor.task_id == "island.building:collector")
        return mod, unit, ModuleRegistry([mod])

    def _setup_normal() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_before = _paint_roi(_clean(), RESOURCE_COLLECTOR_ROI, (40, 200, 230))
        f_after = _clean()
        harness = build_contract_offline_context(
            frames=[
                ("hud_entry", f_before),
                ("hud_before", f_before),
                ("hud_after", f_after),
                ("hud_exit", f_after),
            ],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            ocr_entries={
                ("hud_before", "resource_collector_bubble"): [OcrLine("可领取", 0.99)],
                ("hud_after", "resource_collector_bubble"): [],
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.get_output("island.building:collector") is not None
                and h.ctx.get_output("island.building:collector").claimed is True
            ),
        )

    def _setup_verified_noop() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_clean = _clean()
        harness = build_contract_offline_context(
            frames=[("hud_0", f_clean)],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            ocr_entries={("hud_0", "resource_collector_bubble"): []},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_static = _paint_roi(_clean(), RESOURCE_COLLECTOR_ROI, (40, 200, 230))
        # 点击前后气泡 OCR 仍在、ROI 画面与库存全无变化 -> 严禁判 made_progress=True
        harness = build_contract_offline_context(
            frames=[("hud_static", f_static)],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
            ocr_entries={("hud_static", "resource_collector_bubble"): [OcrLine("可领取", 0.99)]},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=False,
        )

    def _setup_recoverable_error() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_clean = _clean()
        harness = build_contract_offline_context(
            frames=[("hud_0", f_clean)],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
        )

        def _err_ocr(_roi: Any, _fid: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
            if roi_name == "resource_collector_bubble":
                raise ValueError("collector_ocr_fault")
            return []

        harness.bundle.ocr._resolver = _err_ocr
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.DEGRADED,
        )

    def _setup_hard_interrupt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        harness = build_contract_offline_context(
            frames=[("hud_0", _clean())],
            registry=reg,
            template_store=tpl_store,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        )

    return TaskContractScenario(
        task_id="island.building:collector",
        normal_flow=_setup_normal,
        verified_noop=_setup_verified_noop,
        false_positive=_setup_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_setup_recoverable_error,
        hard_interrupt=_setup_hard_interrupt,
    )


def _build_building_facility_bubbles_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()
    cfg_on = {"island": {"building": {"enabled": True, "collect": True}}}

    def _clean() -> np.ndarray:
        return synthesize_clean_hud_frame(tpl_store, bg_color_bgr=(35, 22, 12))

    def _make_unit() -> tuple[IslandBuildingModule, AutonomousTaskUnit, ModuleRegistry]:
        mod = IslandBuildingModule()
        units = mod.task_units()
        unit = next(u for u in units if u.descriptor.task_id == "island.building:facility_bubbles")
        return mod, unit, ModuleRegistry([mod])

    def _setup_normal() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_before = _paint_roi(_clean(), FACILITY_BUBBLE_ROI, (50, 210, 230))
        f_after = _clean()
        harness = build_contract_offline_context(
            frames=[
                ("hud_entry", f_before),
                ("hud_before", f_before),
                ("hud_after", f_after),
                ("hud_step2", f_after),
                ("hud_exit", f_after),
            ],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
            ocr_entries={
                ("hud_before", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)],
                ("hud_after", "training_smelter_bubble"): [],
                ("hud_step2", "training_smelter_bubble"): [],
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.runtime_state.get("trainingBubbleNextDueAt") is not None
                and int(h.ctx.runtime_state["trainingBubbleNextDueAt"]) > _T0_MS
            ),
        )

    def _setup_verified_noop() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_clean = _clean()
        harness = build_contract_offline_context(
            frames=[("hud_0", f_clean)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
            ocr_entries={("hud_0", "training_smelter_bubble"): []},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_static = _paint_roi(_clean(), FACILITY_BUBBLE_ROI, (50, 210, 230))
        harness = build_contract_offline_context(
            frames=[("hud_static", f_static)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
            ocr_entries={
                ("hud_static", "training_smelter_bubble"): [OcrLine("可领取 经验", 0.99)]
            },
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=False,
        )

    def _setup_soft_preempt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_before = _paint_roi(_clean(), FACILITY_BUBBLE_ROI, (50, 210, 230))
        f_after = _clean()
        # 第 1 步气泡收取并验真后，在安全检查点响应跨档软抢占返回 PREEMPTED（保留已验真进展）
        preempt_armed = {"flag": False}

        harness = build_contract_offline_context(
            frames=[
                ("hud_entry", f_before),
                ("hud_before", f_before),
                ("hud_after", f_after),
                ("hud_exit", f_after),
            ],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
            preempt_check_fn=lambda: preempt_armed["flag"],
        )

        def _ocr_with_preempt(_roi: Any, fid: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
            if roi_name == "training_smelter_bubble" and fid == "hud_before":
                return [OcrLine("可领取 经验", 0.99)]
            if roi_name == "training_smelter_bubble" and fid == "hud_after":
                preempt_armed["flag"] = True
                return []
            return []

        harness.bundle.ocr._resolver = _ocr_with_preempt
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda _h, rep: (
                rep.pipeline_report is not None
                and rep.pipeline_report.outcome.made_progress is True
            ),
        )

    def _setup_hard_interrupt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        harness = build_contract_offline_context(
            frames=[("hud_0", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        )

    return TaskContractScenario(
        task_id="island.building:facility_bubbles",
        normal_flow=_setup_normal,
        verified_noop=_setup_verified_noop,
        false_positive=_setup_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_setup_soft_preempt,
        hard_interrupt=_setup_hard_interrupt,
    )


def test_building_units_descriptors_and_pure_eligibility() -> None:
    mod = IslandBuildingModule()
    units = mod.task_units()
    assert [u.descriptor.task_id for u in units] == [
        "island.building:collector",
        "island.building:facility_bubbles",
    ]
    col_u, bub_u = units
    assert col_u.descriptor.leaves_clean_hud is False
    assert col_u.descriptor.preemptible is False
    assert ("island", "building") in col_u.descriptor.watched_config_paths

    assert bub_u.descriptor.leaves_clean_hud is False
    assert bub_u.descriptor.preemptible is True
    assert ("island", "building") in bub_u.descriptor.watched_config_paths

    # 纯只读资格评估
    view_off = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"island": {"building": {"enabled": False, "collect": True}}},
    )
    assert bub_u.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    view_cd = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"island": {"building": {"enabled": True, "collect": True}}},
        runtime_state={"trainingBubbleNextDueAt": _T0_MS + 3_600_000},
    )
    elig_cd = bub_u.evaluate_eligibility(view_cd)
    assert elig_cd.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_cd.wake_at_ms == _T0_MS + 3_600_000


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_building_collector(case_id: str) -> None:
    scenario = _build_building_collector_scenario()
    run_contract_matrix_case(scenario, case_id)


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_building_facility_bubbles(case_id: str) -> None:
    scenario = _build_building_facility_bubbles_scenario()
    run_contract_matrix_case(scenario, case_id)


# ---------------------------------------------------------------------------
# 3. island.floater:scan 契约矩阵与元数据验证
# ---------------------------------------------------------------------------


def _make_sea_hud_frame(
    tpl_store: VisionTemplateStore,
    *,
    with_floater: bool = False,
    cx: int = 470,
    cy: int = 960,
) -> np.ndarray:
    sea_hsv = np.full((1, 1, 3), (106, 150, 198), dtype=np.uint8)
    sea_bgr_tuple = tuple(int(v) for v in cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)[0, 0])
    frame = synthesize_clean_hud_frame(tpl_store, bg_color_bgr=sea_bgr_tuple)
    if with_floater:
        cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
        cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
        cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


def _make_raw_statuses(*, all_full: bool = False) -> dict[str, BasicMaterialStatus]:
    names = ("鱼", "塑料", "木材", "碎布", "废金属", "玻璃", "海藻")
    return {
        n: BasicMaterialStatus(
            material=n,
            scene="钓鱼" if n == "鱼" else ("拾荒" if n in ("木材", "塑料", "碎布") else "潜水"),
            owned=500 if all_full else 200,
            cap=500,
            ratio=1.0 if all_full else 0.4,
            is_full=all_full,
        )
        for n in names
    }


def _build_floater_scan_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()
    cfg_on = {"gather": {"floater": True, "floaterCollectWhenFull": False}}

    def _make_unit() -> tuple[IslandFloaterModule, AutonomousTaskUnit, ModuleRegistry]:
        mod = IslandFloaterModule()
        units = mod.task_units()
        assert len(units) == 1
        return mod, units[0], ModuleRegistry([mod])

    def _setup_normal() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_with = _make_sea_hud_frame(tpl_store, with_floater=True)
        f_empty = _make_sea_hud_frame(tpl_store, with_floater=False)
        harness = build_contract_offline_context(
            frames=[
                ("hud_entry", f_with),
                ("stream_1", f_with),
                ("stream_after_click", f_empty),
                ("stream_2", f_empty),
                ("hud_exit", f_empty),
            ],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=False)},
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.bundle.window.stream_start_count == 1
                and h.bundle.window.stream_stop_count == 1
                and not h.bundle.window.is_streaming()
                and h.ctx.runtime_state.get("floaterNextDueAt") is not None
            ),
        )

    def _setup_verified_noop() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_empty = _make_sea_hud_frame(tpl_store, with_floater=False)
        harness = build_contract_offline_context(
            frames=[("sea_empty", f_empty)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=False)},
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expected_finish_scope=None,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        # 静态单帧：点击后漂浮物仍在原位且画面/原料均无变化 -> 拦截假阳性，严禁 made_progress=True
        f_static = _make_sea_hud_frame(tpl_store, with_floater=True)
        harness = build_contract_offline_context(
            frames=[("sea_static", f_static)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=False)},
            expect_degraded_on_false_positive=False,
        )

    def _setup_soft_preempt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_with = _make_sea_hud_frame(tpl_store, with_floater=True)
        f_empty = _make_sea_hud_frame(tpl_store, with_floater=False)
        preempt_state = {"armed": False}

        harness = build_contract_offline_context(
            frames=[
                ("hud_entry", f_with),
                ("stream_1", f_with),
                ("stream_after_click", f_empty),
                ("stream_2", f_empty),
                ("hud_exit", f_empty),
            ],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
            preempt_check_fn=lambda: preempt_state["armed"],
        )
        orig_click = harness.bundle.raw_input.click

        def _arm_after_click(x: float, y: float, **kw: Any) -> None:
            orig_click(x, y, **kw)
            preempt_state["armed"] = True

        harness.bundle.raw_input.click = _arm_after_click  # type: ignore[method-assign]
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=False)},
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, rep: (
                h.bundle.window.stream_start_count == 1
                and h.bundle.window.stream_stop_count == 1
                and not h.bundle.window.is_streaming()
                and rep.pipeline_report is not None
                and rep.pipeline_report.outcome.made_progress is True
            ),
        )

    def _setup_hard_interrupt() -> ContractCaseSetup:
        _mod, unit, reg = _make_unit()
        f_with = _make_sea_hud_frame(tpl_store, with_floater=True)
        harness = build_contract_offline_context(
            frames=[("hud_0", f_with)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg_on,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=False)},
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        )

    return TaskContractScenario(
        task_id="island.floater:scan",
        normal_flow=_setup_normal,
        verified_noop=_setup_verified_noop,
        false_positive=_setup_false_positive,
        missing_facts=None,
        soft_preempt_and_recovery=_setup_soft_preempt,
        hard_interrupt=_setup_hard_interrupt,
    )


def test_floater_unit_descriptor_and_pure_eligibility() -> None:
    mod = IslandFloaterModule()
    units = mod.task_units()
    assert len(units) == 1
    unit = units[0]
    desc = unit.descriptor
    assert desc.task_id == "island.floater:scan"
    assert desc.preemptible is True
    assert desc.leaves_clean_hud is False
    assert ("gather", "floater") in desc.watched_config_paths
    assert ("gather", "floaterCollectWhenFull") in desc.watched_config_paths
    assert any(
        r.fact_key == FACT_HUD_BASIC_MATERIALS and r.hard is False for r in desc.requires_facts
    )

    view_off = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"gather": {"floater": False}},
    )
    assert unit.evaluate_eligibility(view_off).status is TaskEligibilityStatus.DISABLED

    view_cd = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"gather": {"floater": True}},
        runtime_state={"floaterNextDueAt": _T0_MS + FLOATER_COOLDOWN_MS},
    )
    assert unit.evaluate_eligibility(view_cd).status is TaskEligibilityStatus.WAITING_SCHEDULE


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_floater_scan(case_id: str) -> None:
    scenario = _build_floater_scan_scenario()
    run_contract_matrix_case(scenario, case_id)


# ---------------------------------------------------------------------------
# 4. 三大主动补采：island.gather.salvage / fishing / diving 契约矩阵与空闲钩子
# ---------------------------------------------------------------------------


def _make_gather_subscene_pair(
    tpl_store: VisionTemplateStore,
    *,
    with_red_back: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    f_a = synthesize_non_hud_frame(
        tpl_store, with_red_back=with_red_back, bg_color_bgr=(70, 95, 120)
    )
    f_b = f_a.copy()
    gx1, gy1, gx2, gy2 = GATHER_AUTO_GEAR_ROI
    f_a[gy1:gy2, gx1:gx2] = (40, 40, 40)
    f_b[gy1:gy2, gx1:gx2] = (220, 220, 220)
    return f_a, f_b


def _build_gather_scenario(kind: str) -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _clean() -> np.ndarray:
        return synthesize_clean_hud_frame(tpl_store)

    def _modal() -> np.ndarray:
        return synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(48, 52, 60))

    def _sub_pair(with_red_back: bool = True) -> tuple[np.ndarray, np.ndarray]:
        return _make_gather_subscene_pair(tpl_store, with_red_back=with_red_back)

    def _make_mod_unit() -> tuple[Any, AutonomousTaskUnit, ModuleRegistry, dict[str, Any]]:
        if kind == "salvage":
            mod = IslandSalvageModule(exit_settle_s=0.0)
            cfg = {"gather": {"salvage": True}}
        elif kind == "fishing":
            mod = IslandFishingModule(exit_settle_s=0.0)
            cfg = {"gather": {"fishing": True}}
        else:
            mod = IslandDivingModule(exit_settle_s=0.0)
            cfg = {"gather": {"diving": True}}
        units = mod.task_units()
        assert len(units) == 1
        return mod, units[0], ModuleRegistry([mod]), cfg

    def _wire_dynamic_world(
        harness: Any,
        *,
        target_mat: str,
        before_qty: int = 300,
        after_qty: int = 500,
        spin_gear: bool = True,
        entry_ok: bool = True,
        stay_dirty_on_back: bool = False,
        dirty_with_red_back: bool = True,
        preempt_on_poll: bool = False,
        preempt_state: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        f_hud = _clean()
        f_mod = _modal()
        f_sub_a, f_sub_b = _sub_pair(with_red_back=dirty_with_red_back)
        f_static = f_sub_a.copy()
        st: dict[str, Any] = {
            "phase": "hud",
            "tick": 0,
            "returned": False,
            "polls": 0,
            "back_clicks": 0,
        }
        orig_cap = harness.bundle.window.capture_frame

        def _dyn_cap() -> Any:
            base = orig_cap()
            ph = st["phase"]
            if ph in ("storage", "go_get"):
                return type(base)(
                    frame_bgr=f_mod,
                    timestamp_s=base.timestamp_s,
                    frame_id=ph,
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if ph == "subscene":
                st["tick"] += 1
                img = (f_sub_a if st["tick"] % 2 == 1 else f_sub_b) if spin_gear else f_static
                return type(base)(
                    frame_bgr=img,
                    timestamp_s=base.timestamp_s,
                    frame_id=f"{kind}_sub_{st['tick']}",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if ph == "dirty_exit":
                return type(base)(
                    frame_bgr=f_sub_a,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_exit",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return type(base)(
                frame_bgr=f_hud,
                timestamp_s=base.timestamp_s,
                frame_id="hud_after" if st["returned"] else "hud_before",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        harness.bundle.window.capture_frame = _dyn_cap  # type: ignore[method-assign]
        orig_click = harness.bundle.raw_input.click

        def _dyn_click(x: float, y: float, **kw: Any) -> None:
            orig_click(x, y, **kw)
            lbl = str(kw.get("label") or "")
            if "open_resource_storage" in lbl:
                st["phase"] = "storage"
            elif "click_storage_get" in lbl:
                st["phase"] = "go_get"
            elif "click_go_get" in lbl:
                st["phase"] = "hud"
            elif "enter_subscene_right_btn" in lbl:
                st["phase"] = "subscene" if entry_ok else "hud"
            elif "red_back" in lbl:
                st["back_clicks"] += 1
                if stay_dirty_on_back and "exit_red_back" in lbl:
                    st["phase"] = "dirty_exit"
                elif stay_dirty_on_back and not dirty_with_red_back:
                    st["phase"] = "dirty_exit"
                else:
                    st["phase"] = "hud"
                    st["returned"] = True

        harness.bundle.raw_input.click = _dyn_click  # type: ignore[method-assign]

        def _ocr(_roi: Any, _fid: str, roi_name: str, _bbox: Any) -> list[OcrLine]:
            if roi_name == "basic_materials_bar":
                qty = after_qty if st["returned"] else before_qty
                rows = []
                for m in ("鱼", "塑料", "木材", "碎布", "废金属", "玻璃", "海藻"):
                    v = qty if m == target_mat else 500
                    rows.append(OcrLine(f"{m} {v}/500", 0.99))
                return rows
            if roi_name == "resource_storage_title":
                return [OcrLine("资源储量", 0.99)] if st["phase"] == "storage" else []
            if roi_name == "go_get_modal_title":
                return [OcrLine("获取途径", 0.99)] if st["phase"] == "go_get" else []
            if roi_name == "go_get_btn":
                return [OcrLine("前往", 0.99)] if st["phase"] == "go_get" else []
            if kind == "salvage":
                if roi_name == "salvage_header":
                    return [OcrLine("拾荒收获", 0.99)] if entry_ok else []
                if roi_name == "salvage_capsules":
                    st["polls"] += 1
                    if preempt_on_poll and preempt_state is not None:
                        preempt_state["armed"] = True
                        return [
                            OcrLine("20", 0.99, bbox=(260, 355, 320, 385)),
                            OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                            OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
                        ]
                    if st["polls"] == 1:
                        return [
                            OcrLine("20", 0.99, bbox=(260, 355, 320, 385)),
                            OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                            OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
                        ]
                    return [
                        OcrLine("满仓", 0.99, bbox=(260, 355, 320, 385)),
                        OcrLine("满仓", 0.99, bbox=(450, 355, 510, 385)),
                        OcrLine("满仓", 0.99, bbox=(620, 355, 680, 385)),
                    ]
            elif kind == "fishing":
                if roi_name == "fishing_bottom":
                    return [OcrLine("图鉴 自动", 0.99)] if entry_ok else []
                if roi_name == "fishing_fish_count":
                    st["polls"] += 1
                    if preempt_on_poll and preempt_state is not None:
                        preempt_state["armed"] = True
                        return [OcrLine("30", 0.99)]
                    if st["polls"] == 1:
                        return [OcrLine("30", 0.99)]
                    return [OcrLine("200", 0.99)]
            else:
                if roi_name == "diving_top_anchor":
                    return [OcrLine("剩余氧气 00:05:00", 0.99)] if entry_ok else []
                if roi_name == "diving_capsules":
                    st["polls"] += 1
                    if preempt_on_poll and preempt_state is not None:
                        preempt_state["armed"] = True
                        return [
                            OcrLine("满仓", 0.99, bbox=(220, 400, 280, 430)),
                            OcrLine("满仓", 0.99, bbox=(450, 400, 510, 430)),
                            OcrLine("25", 0.99, bbox=(650, 400, 710, 430)),
                        ]
                    if st["polls"] == 1:
                        return [
                            OcrLine("满仓", 0.99, bbox=(220, 400, 280, 430)),
                            OcrLine("满仓", 0.99, bbox=(450, 400, 510, 430)),
                            OcrLine("25", 0.99, bbox=(650, 400, 710, 430)),
                        ]
                    return [
                        OcrLine("满仓", 0.99, bbox=(220, 400, 280, 430)),
                        OcrLine("满仓", 0.99, bbox=(450, 400, 510, 430)),
                        OcrLine("满仓", 0.99, bbox=(650, 400, 710, 430)),
                    ]
            return []

        harness.bundle.ocr._resolver = _ocr
        return st

    target_mat = "木材" if kind == "salvage" else ("鱼" if kind == "fishing" else "玻璃")

    def _partial_facts() -> dict[str, Any]:
        statuses = _make_raw_statuses(all_full=True)
        statuses[target_mat] = BasicMaterialStatus(
            material=target_mat,
            scene="拾荒" if kind == "salvage" else ("钓鱼" if kind == "fishing" else "潜水"),
            owned=300,
            cap=500,
            ratio=0.6,
            is_full=False,
        )
        return {FACT_HUD_BASIC_MATERIALS: statuses}

    def _setup_normal() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        harness.ctx.tuning = type(harness.ctx.tuning)(
            post_click_settle_s=0.0,
            module_params={
                "island.gather.poll_interval_s": 0.1,
                "island.gather.max_dwell_s": 5.0,
            },
        )
        _wire_dynamic_world(harness, target_mat=target_mat, before_qty=300, after_qty=500)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get(target_mat) == 500
                and h.fact_store.get_value(FACT_HUD_BASIC_MATERIALS)[target_mat].owned == 500
            ),
        )

    def _setup_verified_noop() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        # 全满仓：skip_preflight=True 验证 enter 阶段满仓零点击短路 -> 合法静默完结
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={FACT_HUD_BASIC_MATERIALS: _make_raw_statuses(all_full=True)},
            skip_preflight=True,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        # 点右圆钮后仍停在干净 HUD（未命中子场景正交锚点）-> enter 验真失败直转 DEGRADED，绝不进入 execute
        _wire_dynamic_world(harness, target_mat=target_mat, entry_ok=False)
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
            expect_degraded_on_false_positive=True,
        )

    def _setup_missing_facts() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        harness.ctx.tuning = type(harness.ctx.tuning)(
            post_click_settle_s=0.0,
            module_params={
                "island.gather.poll_interval_s": 0.1,
                "island.gather.max_dwell_s": 5.0,
            },
        )
        _wire_dynamic_world(harness, target_mat=target_mat, before_qty=300, after_qty=500)
        # 不注入 FACT_HUD_BASIC_MATERIALS：--no-deps 精准拒跑；默认自动补跑 builtin.hud_baseline 零点击补齐
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_missing_facts=(FACT_HUD_BASIC_MATERIALS,),
            expected_auto_ran_deps=(BUILTIN_HUD_BASELINE_PROVIDER_ID,),
        )

    def _setup_soft_preempt() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        preempt_state = {"armed": False}
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
            preempt_check_fn=lambda: preempt_state["armed"],
        )
        harness.ctx.tuning = type(harness.ctx.tuning)(
            post_click_settle_s=0.0,
            module_params={
                "island.gather.poll_interval_s": 0.1,
                "island.gather.max_dwell_s": 5.0,
            },
        )
        _wire_dynamic_world(
            harness,
            target_mat=target_mat,
            before_qty=300,
            after_qty=360,
            preempt_on_poll=True,
            preempt_state=preempt_state,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get(target_mat) == 360
                and h.fact_store.get_value(FACT_HUD_BASIC_MATERIALS)[target_mat].owned == 360
            ),
        )

    def _setup_dirty_exit_degraded() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        harness.ctx.tuning = type(harness.ctx.tuning)(
            post_click_settle_s=0.0,
            module_params={
                "island.gather.poll_interval_s": 0.1,
                "island.gather.max_dwell_s": 5.0,
            },
        )
        _wire_dynamic_world(
            harness,
            target_mat=target_mat,
            stay_dirty_on_back=True,
            dirty_with_red_back=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
        )

    def _setup_dirty_exit_breaker() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        harness.ctx.tuning = type(harness.ctx.tuning)(
            post_click_settle_s=0.0,
            module_params={
                "island.gather.poll_interval_s": 0.1,
                "island.gather.max_dwell_s": 5.0,
            },
        )
        _wire_dynamic_world(
            harness,
            target_mat=target_mat,
            stay_dirty_on_back=True,
            dirty_with_red_back=False,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
        )

    def _setup_hard_interrupt() -> ContractCaseSetup:
        _mod, unit, reg, cfg = _make_mod_unit()
        harness = build_contract_offline_context(
            frames=[("hud", _clean())],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
            start_wall_ms=_T0_MS,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts=_partial_facts(),
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_emergency_stop(),
        )

    return TaskContractScenario(
        task_id=f"island.gather.{kind}:collect",
        normal_flow=_setup_normal,
        verified_noop=_setup_verified_noop,
        false_positive=_setup_false_positive,
        missing_facts=_setup_missing_facts,
        soft_preempt_and_recovery=_setup_soft_preempt,
        dirty_exit_escalation_degraded=_setup_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_setup_dirty_exit_breaker,
        hard_interrupt=_setup_hard_interrupt,
    )


@pytest.mark.parametrize(
    ("mod_cls", "task_id", "cfg_key", "target_mat"),
    [
        (IslandSalvageModule, "island.gather.salvage:collect", "salvage", "木材"),
        (IslandFishingModule, "island.gather.fishing:collect", "fishing", "鱼"),
        (IslandDivingModule, "island.gather.diving:collect", "diving", "玻璃"),
    ],
)
def test_gather_units_descriptors_eligibility_and_has_idle_work(
    mod_cls: type[Any],
    task_id: str,
    cfg_key: str,
    target_mat: str,
) -> None:
    mod = mod_cls()
    units = mod.task_units()
    assert len(units) == 1
    unit = units[0]
    assert isinstance(unit, AutonomousTaskUnit)
    desc = unit.descriptor
    assert desc.task_id == task_id
    assert desc.preemptible is True
    assert desc.min_dwell_s == pytest.approx(15.0)
    assert desc.idle_fill_before_quiescence is True
    assert desc.leaves_clean_hud is True
    assert ("gather", cfg_key) in desc.watched_config_paths
    assert any(
        r.fact_key == FACT_HUD_BASIC_MATERIALS and r.hard is True for r in desc.requires_facts
    )

    # 纯只读资格评估（零窗口副作用）
    v_off = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"gather": {cfg_key: False}},
    )
    assert unit.evaluate_eligibility(v_off).status is TaskEligibilityStatus.DISABLED

    v_on = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=_T0_MS,
        desired_config={"gather": {cfg_key: True}},
    )
    assert unit.evaluate_eligibility(v_on).status is TaskEligibilityStatus.RUNNABLE

    # 标准只读 has_idle_work(ctx) 钩子
    tpl_store = VisionTemplateStore()
    harness = build_contract_offline_context(
        frames=[("hud", synthesize_clean_hud_frame(tpl_store))],
        registry=ModuleRegistry([mod]),
        template_store=tpl_store,
        desired_config={"gather": {cfg_key: True}},
        start_wall_ms=_T0_MS,
    )
    harness.fact_store.set_fact(
        FACT_HUD_BASIC_MATERIALS,
        _make_raw_statuses(all_full=True),
        scope=FactScope.WAVE,
    )
    assert unit.has_idle_work(harness.ctx) is False

    # 账本库存被下游消耗后低于上限 -> has_idle_work 返回 True
    harness.ledger.observe_live_stock(target_mat, 420)
    assert unit.has_idle_work(harness.ctx) is True


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_gather_salvage(case_id: str) -> None:
    run_contract_matrix_case(_build_gather_scenario("salvage"), case_id)


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_gather_fishing(case_id: str) -> None:
    run_contract_matrix_case(_build_gather_scenario("fishing"), case_id)


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_contract_matrix_island_gather_diving(case_id: str) -> None:
    run_contract_matrix_case(_build_gather_scenario("diving"), case_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "mod_cls", "target_mat"),
    [
        ("salvage", IslandSalvageModule, "木材"),
        ("fishing", IslandFishingModule, "鱼"),
        ("diving", IslandDivingModule, "玻璃"),
    ],
)
async def test_gather_subscene_zero_gain_after_polls_converges_no_progress_and_real_gain_emits_event(
    kind: str,
    mod_cls: type[Any],
    target_mat: str,
) -> None:
    """PR #115 Spec-2 回归：三主动补采必须以离场零点击真实库存差额裁决 made_progress 与事件。

    - 进子场景轮询多次但退场零点击复采 0 增产 -> made_progress=False、unmet_goal_without_progress=True、严禁发成功事件；
    - 退场零点击复采真实增产 > 0 -> made_progress=True、携带真实差额证据并发射成功事件。
    """
    from backend.engine.core import TaskPipelineExecutor

    async def _run_case(*, before_qty: int, after_qty: int):
        scenario = _build_gather_scenario(kind)
        setup = scenario.normal_flow()
        # 重写 OCR 中退场后的基础原料数量以精确构造 0 增产 vs 真实增产场景
        orig_ocr = setup.harness.bundle.ocr._resolver

        def _wrapped_ocr(roi_bgr: np.ndarray, fid: str, roi_name: str, bbox: Any):
            orig_lines = orig_ocr(roi_bgr, fid, roi_name, bbox)
            if roi_name == "basic_materials_bar" and orig_lines:
                out_lines: list[OcrLine] = []
                for ln in orig_lines:
                    if ln.text.startswith(f"{target_mat} 500/500"):
                        out_lines.append(
                            OcrLine(f"{target_mat} {after_qty}/500", ln.confidence, bbox=ln.bbox)
                        )
                    else:
                        out_lines.append(ln)
                return out_lines
            return orig_lines

        setup.harness.bundle.ocr._resolver = _wrapped_ocr
        for k, v in setup.inject_facts.items():
            setup.harness.fact_store.set_fact(k, v, scope=FactScope.WAVE)
        setup.harness.ledger.observe_live_stock(target_mat, before_qty)
        report = await TaskPipelineExecutor().run_task_unit(setup.unit, setup.harness.ctx)
        return report, setup.harness

    # 1. 0 增产空转（进场轮询多次但退场零点击复采库存仍为 300）
    rep_zero, harness_zero = await _run_case(before_qty=300, after_qty=300)
    run_zero = harness_zero.ctx.get_output(f"island.gather.{kind}:collect")
    assert run_zero is not None
    assert run_zero.polls_executed >= 1
    assert run_zero.gained == {}
    assert rep_zero.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_zero.outcome.made_progress is False
    assert rep_zero.outcome.event is None
    assert rep_zero.evidence.unmet_goal_without_progress is True

    # 2. 真实增产 +200（300 -> 500）
    rep_gain, harness_gain = await _run_case(before_qty=300, after_qty=500)
    run_gain = harness_gain.ctx.get_output(f"island.gather.{kind}:collect")
    assert run_gain is not None
    assert run_gain.gained.get(target_mat) == 200
    assert rep_gain.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_gain.outcome.made_progress is True
    assert rep_gain.outcome.event is not None
    assert rep_gain.outcome.event.status == "success"
    assert rep_gain.outcome.event.meta.get(f"{kind}Gained", {}).get(target_mat) == 200
    assert any(
        ev.verified and ev.delta == 200 for ev in rep_gain.evidence.action_evidences
    )


@pytest.mark.asyncio
async def test_building_collector_strictly_in_place_no_camera_reset_under_cycle_context() -> None:
    """PR #115 Standards-3 回归：IslandBuildingCollectorTask 声明 leaves_clean_hud=False，
    无论在完整波次 CycleContext 还是独立单跑下都严格原地执行，绝不点击 EQUIP_SHORTCUT_PT / RED_BACK_PT 离场。
    """
    from backend.engine.core import TaskPipelineExecutor
    from backend.engine.core.context import CycleContext, TaskExecutionContext
    from backend.vision.testing import build_offline_platform_ports

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    mod = IslandBuildingModule()
    unit = next(u for u in mod.task_units() if u.descriptor.task_id == "island.building:collector")
    assert unit.descriptor.leaves_clean_hud is False

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=_T0_MS,
        repeat_last=True,
    )
    bundle.ocr._resolver = lambda _r, _f, _rn, _b: []

    cycle_ctx = CycleContext(
        account_id=1,
        epoch="ep-bldg-in-place",
        day_key="2026-12-16",
        sink=None,
        desired_config={"island": {"building": True}},
        projection=None,
        ports=bundle.ports,
        post_click_settle_s=0.0,
    )
    rep = await TaskPipelineExecutor().run_task_unit(unit, cycle_ctx)
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    click_labels = [c.label for c in bundle.raw_input.clicks]
    assert "stage1:equip_camera_reset" not in click_labels
    assert "stage1:equip_reset_back" not in click_labels

    # 与独立单跑模式点击行为完全一致
    bundle_solo = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=_T0_MS,
        repeat_last=True,
    )
    bundle_solo.ocr._resolver = lambda _r, _f, _rn, _b: []
    solo_ctx = TaskExecutionContext.standalone(
        account_id=1,
        ports=bundle_solo.ports,
        desired_config={"island": {"building": True}},
        now_ms=_T0_MS,
    )
    rep_solo = await TaskPipelineExecutor().run_task_unit(unit, solo_ctx)
    assert rep_solo.outcome.status is TaskOutcomeStatus.COMPLETED
    assert [c.label for c in bundle_solo.raw_input.clicks] == click_labels
