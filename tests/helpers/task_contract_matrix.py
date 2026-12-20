"""强制 6 项离线契约测试矩阵基座（ADR-0014 / #110）。

供 `#111` / `#112` / `#113` 及后续全部自治玩法任务单元零冲突直接参数化复用，
基于既有六端口离线测试束（`backend.vision.testing.build_offline_platform_ports`）
统一校验 6 类契约不变量：
  1. 正常进场 → 主体动作 → 实效正交证据 → 退场干净主界面；
  2. 已验真无事可做的合法静默完结（不误报降级与噪音进展）；
  3. 假阳性拦截（面板未开 / OCR 空读 / 点击无变化绝不判 `made_progress=True` 或 `FinishScope.DAILY`）；
  4. 缺失前置事实时最小依赖闭包自动补跑与 `--no-deps` 精准零补跑拒跑；
  5. 内层软抢占与可恢复异常下的幂等规范撤退、退场未净二级升级（`DEGRADED` / `CircuitBreakerTrippedError`）及零点击增量保留；
  6. 外层硬中断（人工退让 / 急停）下的绝对零额外点击（严禁调用 `withdraw`）。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    FinishScope,
    ModuleDescriptor,
    TaskOutcomeStatus,
    TaskPipelineReport,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.core.fact_store import FactStore
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneRunReport, StandaloneTaskRunner
from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.calibration import REF_SIDEBAR_W, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import (
    FrameSpec,
    OfflinePlatformBundle,
    build_offline_platform_ports,
)

CONTRACT_MATRIX_CASE_IDS: tuple[str, ...] = (
    "1_normal_flow",
    "2_verified_noop",
    "3_false_positive",
    "4_missing_facts",
    "5_soft_preempt_and_recovery",
    "6_hard_interrupt",
)


# ---------------------------------------------------------------------------
# 统一离线帧合成与六端口上下文夹具工厂
# ---------------------------------------------------------------------------


def synthesize_clean_hud_frame(
    store: VisionTemplateStore | None = None,
    *,
    expanded_sidebar: bool = False,
    bg_color_bgr: tuple[int, int, int] = (180, 120, 40),
) -> np.ndarray:
    """用真实种子 UI 锚点贴片合成 100% 通过干净 HUD 四锚点门禁的基准帧。"""
    tmpl_store = store if store is not None else VisionTemplateStore()
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color_bgr, dtype=np.uint8)
    for name in tmpl_store.clean_hud_anchor_names:
        anchor = tmpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    if not expanded_sidebar:
        return frame
    full = np.full((REF_WIN_H, REF_WIN_W + REF_SIDEBAR_W, 3), (40, 40, 40), dtype=np.uint8)
    full[:, REF_SIDEBAR_W:] = frame
    return full


def synthesize_non_hud_frame(
    store: VisionTemplateStore | None = None,
    *,
    with_red_back: bool = False,
    bg_color_bgr: tuple[int, int, int] = (50, 45, 65),
) -> np.ndarray:
    """合成非干净主界面子面板/遮挡帧；可选贴入真实 `red_back_btn` 锚点供 `HudGate` P2 消解收敛。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color_bgr, dtype=np.uint8)
    if with_red_back:
        tmpl_store = store if store is not None else VisionTemplateStore()
        anchor = tmpl_store.get_ui_anchor("red_back_btn")
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


@dataclass
class ContractTestHarness:
    """单次契约测试用例隔离的离线六端口与内核句柄集合。"""

    bundle: OfflinePlatformBundle
    ctx: TaskExecutionContext
    safety: SafetyRuntime
    fact_store: FactStore
    ledger: SharedResourceLedger
    executor: TaskPipelineExecutor
    runner: StandaloneTaskRunner
    registry: ModuleRegistry
    template_store: VisionTemplateStore
    demand_table: ModuleDemandTable | None = None


def _wrap_single_unit_registry(unit: AutonomousTaskUnit) -> ModuleRegistry:
    mod_id = unit.descriptor.task_id.split(":", 1)[0]

    class _SingleUnitModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id=mod_id, target_card="资源")

        def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
            return (unit,)

    return ModuleRegistry([_SingleUnitModule()])


def build_contract_offline_context(
    *,
    frames: Sequence[FrameSpec],
    registry: ModuleRegistry | None = None,
    template_store: VisionTemplateStore | None = None,
    desired_config: Mapping[str, Any] | None = None,
    ocr_entries: Mapping[tuple[str, str], Sequence[str]] | None = None,
    ocr_resolver: Callable[..., Sequence[str] | None] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    sink: Any | None = None,
    account_id: int = 1,
    epoch: str = "contract-test",
    start_wall_ms: int = 1_765_598_400_000,
    preempt_check_fn: Callable[[], bool] | None = None,
    pipeline_config: TaskPipelineConfig | None = None,
    repeat_last: bool = True,
) -> ContractTestHarness:
    """构造零 PyObjC、100% 确定性的离线契约测试全套句柄（含 SafetyRuntime 与 10 类硬黑名单）。"""
    store = template_store if template_store is not None else VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        start_wall_ms=start_wall_ms,
        repeat_last=repeat_last,
    )
    if ocr_entries:
        for (fid, roi_name), lines in ocr_entries.items():
            bundle.ocr.register(fid, roi_name, list(lines))
    if ocr_resolver is not None:
        bundle.ocr.set_resolver(ocr_resolver)

    eff_registry = registry if registry is not None else ModuleRegistry()
    cfg = dict(desired_config or {})
    projection = project_scheduling_config(cfg, module_registry=eff_registry)

    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=account_id,
        epoch=epoch,
        account_name="契约测试角色",
        sink=sink,
    )
    fact_store = FactStore.with_builtin_providers(
        epoch=epoch,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    demand_table = ModuleDemandTable(
        registry=eff_registry,
        epoch=epoch,
    )
    ledger = SharedResourceLedger(
        registry=eff_registry,
        projection=projection,
        desired_config=cfg,
        degradation=safety.degradation,
        demand_table=demand_table,
    )
    ctx = TaskExecutionContext.standalone(
        account_id=account_id,
        epoch=epoch,
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        fact_store=fact_store,
        ledger=ledger,
        demand_table=demand_table,
        daily_ledger=daily_ledger,
        runtime_state=runtime_state,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    if preempt_check_fn is not None:
        ctx.bind_task_execution_hooks(
            task_id=None,
            preempt_check_fn=preempt_check_fn,
        )

    executor = TaskPipelineExecutor(config=pipeline_config)
    runner = StandaloneTaskRunner(registry=eff_registry, executor=executor)
    return ContractTestHarness(
        bundle=bundle,
        ctx=ctx,
        safety=safety,
        fact_store=fact_store,
        ledger=ledger,
        executor=executor,
        runner=runner,
        registry=eff_registry,
        template_store=store,
        demand_table=demand_table,
    )


# ---------------------------------------------------------------------------
# 契约场景模型与 6 项独立不变量断言
# ---------------------------------------------------------------------------


@dataclass
class ContractCaseSetup:
    """单条契约用例的独立隔离夹具与预期断言配置。"""

    unit: AutonomousTaskUnit
    harness: ContractTestHarness
    registry: ModuleRegistry | None = None
    inject_stock: Mapping[str, int] | None = None
    inject_demands: Mapping[str, Any] | None = None
    inject_facts: Mapping[str, Any] | None = None
    expected_outcome_status: TaskOutcomeStatus = TaskOutcomeStatus.COMPLETED
    expected_finish_scope: FinishScope | None = None
    expect_made_progress: bool | None = True
    expect_degraded_on_false_positive: bool = False
    expected_missing_facts: tuple[str, ...] = ()
    expected_auto_ran_deps: tuple[str, ...] = ()
    expect_exit_circuit_breaker: bool = False
    expected_post_withdraw_check: Callable[[ContractTestHarness, StandaloneRunReport], bool | None] | None = None
    trigger_hard_interrupt: Callable[[ContractTestHarness], None] | None = None
    skip_preflight: bool = False
    dry_run: bool = False


CaseSetupFactory = Callable[[], ContractCaseSetup]


@dataclass(frozen=True)
class TaskContractScenario:
    """单个自治任务单元接入 6 项强制离线契约测试矩阵的完整场景描述。"""

    task_id: str
    normal_flow: CaseSetupFactory
    verified_noop: CaseSetupFactory
    false_positive: CaseSetupFactory
    soft_preempt_and_recovery: CaseSetupFactory
    hard_interrupt: CaseSetupFactory
    missing_facts: CaseSetupFactory | None = None
    dirty_exit_escalation_degraded: CaseSetupFactory | None = None
    dirty_exit_escalation_breaker: CaseSetupFactory | None = None


def _resolve_runner(setup: ContractCaseSetup) -> StandaloneTaskRunner:
    reg = setup.registry
    if reg is None:
        if setup.harness.registry.get_task_unit(setup.unit.descriptor.task_id) is not None:
            reg = setup.harness.registry
        else:
            reg = _wrap_single_unit_registry(setup.unit)
    return StandaloneTaskRunner(registry=reg, executor=setup.harness.executor)


def _assert_zero_forbidden_clicks(harness: ContractTestHarness) -> None:
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)
    assert len(harness.bundle.humanized_input.interceptions) == 0, (
        f"检测到付费硬黑名单误点尝试: {harness.bundle.humanized_input.interceptions}"
    )


def _assert_clean_exit(report: TaskPipelineReport) -> None:
    assert report.exit_gate_fallback_used is False, (
        f"任务 {report.task_id} 正常退场不应触发 exit_gate HudGate 兜底补跑"
    )
    exit_stages = [st for st in report.stage_timings if st.stage == "exit_gate"]
    assert exit_stages, f"任务 {report.task_id} 缺少 exit_gate 阶段记录"
    assert exit_stages[-1].status == "ok", f"任务 {report.task_id} 出场干净主界面门禁未通过: {exit_stages[-1]}"


def assert_contract_1_normal_flow(setup_fn: CaseSetupFactory) -> StandaloneRunReport:
    """不变量 ①：正常进场 → 动作 → 实效正交证据 → 退场干净主界面。"""
    setup = setup_fn()
    runner = _resolve_runner(setup)
    report = asyncio.run(
        runner.run_task_unit(
            setup.unit,
            setup.harness.ctx,
            dry_run=setup.dry_run,
            inject_stock=setup.inject_stock,
            inject_demands=setup.inject_demands,
            inject_facts=setup.inject_facts,
            skip_preflight=setup.skip_preflight,
        )
    )
    assert report.ok is True, f"不变量①失败：正常流程返回 ok=False ({report.error})"
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.evidence.entry_verified is True, "不变量①失败：进场正交验真必须通过"
    assert pipe.outcome.status is setup.expected_outcome_status, (
        f"不变量①失败：期望状态 {setup.expected_outcome_status}，实际 {pipe.outcome.status}"
    )
    if setup.expected_finish_scope is not None:
        assert pipe.outcome.finish_scope is setup.expected_finish_scope, (
            f"不变量①失败：期望 finish_scope={setup.expected_finish_scope}，实际 {pipe.outcome.finish_scope}"
        )
    if setup.expect_made_progress is True:
        assert pipe.outcome.made_progress is True, "不变量①失败：正常产出必须判 made_progress=True"
        assert any(ev.has_state_transition for ev in pipe.evidence.action_evidences), (
            "不变量①失败：made_progress=True 必须附带至少一条具备状态跃迁的 ActionEvidence"
        )
    elif setup.expect_made_progress is False:
        assert pipe.outcome.made_progress is False
    _assert_clean_exit(pipe)
    _assert_zero_forbidden_clicks(setup.harness)
    if setup.expected_post_withdraw_check is not None:
        res = setup.expected_post_withdraw_check(setup.harness, report)
        if res is not None:
            assert res is True
    return report


def assert_contract_2_verified_noop(setup_fn: CaseSetupFactory) -> StandaloneRunReport:
    """不变量 ②：已验真无事可做的合法静默完结（不误报降级与噪音进展）。"""
    setup = setup_fn()
    runner = _resolve_runner(setup)
    report = asyncio.run(
        runner.run_task_unit(
            setup.unit,
            setup.harness.ctx,
            inject_stock=setup.inject_stock,
            inject_demands=setup.inject_demands,
            inject_facts=setup.inject_facts,
            skip_preflight=setup.skip_preflight,
        )
    )
    assert report.ok is True, f"不变量②失败：已验真无事可做不应报降级或失败 ({report.error})"
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.outcome.status is TaskOutcomeStatus.COMPLETED, (
        f"不变量②失败：期望合法静默 COMPLETED，实际 {pipe.outcome.status}"
    )
    assert pipe.outcome.made_progress is False, "不变量②失败：静默完结严禁虚报 made_progress=True"
    assert pipe.evidence.entry_verified is True, "不变量②失败：静默完结必须基于已验真的目标界面"
    assert pipe.evidence.verified_noop is True, "不变量②失败：必须显式标记 verified_noop=True"
    _assert_clean_exit(pipe)
    _assert_zero_forbidden_clicks(setup.harness)
    return report


def assert_contract_3_false_positive_blocked(setup_fn: CaseSetupFactory) -> StandaloneRunReport:
    """不变量 ③：假阳性拦截（面板未开 / OCR 空读 / 点击无变化绝不判 made_progress=True 或 FinishScope.DAILY）。"""
    setup = setup_fn()
    runner = _resolve_runner(setup)
    report = asyncio.run(
        runner.run_task_unit(
            setup.unit,
            setup.harness.ctx,
            inject_stock=setup.inject_stock,
            inject_demands=setup.inject_demands,
            inject_facts=setup.inject_facts,
            skip_preflight=setup.skip_preflight,
        )
    )
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.outcome.made_progress is False, "不变量③失败：假阳性场景严禁判 made_progress=True"
    assert pipe.outcome.finish_scope is not FinishScope.DAILY, (
        "不变量③失败：假阳性场景严禁判 FinishScope.DAILY（防全天漏跑）"
    )
    if setup.expect_degraded_on_false_positive:
        assert pipe.outcome.status is TaskOutcomeStatus.DEGRADED, (
            f"不变量③失败：高危假阳性应被内核转 DEGRADED，实际 {pipe.outcome.status}"
        )
    else:
        blocked = (
            pipe.outcome.status is TaskOutcomeStatus.DEGRADED
            or not pipe.evidence.entry_verified
            or pipe.evidence.judge_rejected_daily
            or pipe.evidence.judge_rejected_progress
            or pipe.evidence.unmet_goal_without_progress
        )
        assert blocked, f"不变量③失败：假阳性未被内核裁决拦截，evidence={pipe.evidence}"
    _assert_clean_exit(pipe)
    _assert_zero_forbidden_clicks(setup.harness)
    return report


def assert_contract_4_missing_facts_closure_and_no_deps(
    setup_fn: CaseSetupFactory | None,
    *,
    fallback_normal_fn: CaseSetupFactory | None = None,
) -> tuple[StandaloneRunReport, StandaloneRunReport]:
    """不变量 ④：缺失硬前置事实时最小闭包自动补跑与 `--no-deps` 精准零补跑拒跑。"""
    if setup_fn is None:
        if fallback_normal_fn is None:
            raise ValueError("missing_facts 与 fallback_normal_fn 不能同时为空")
        # 无硬前置依赖任务：验证 no_deps=True 与 no_deps=False 均可零依赖独立运行
        s1 = fallback_normal_fn()
        hard_reqs = [r for r in s1.unit.descriptor.requires_facts if r.hard]
        assert not hard_reqs, (
            f"任务 {s1.unit.descriptor.task_id} 声明了硬前置事实 {[r.fact_key for r in hard_reqs]}，"
            "必须提供 missing_facts 场景工厂进行不变量④验收！"
        )
        rep_nd = asyncio.run(
            _resolve_runner(s1).run_task_unit(
                s1.unit,
                s1.harness.ctx,
                no_deps=True,
                inject_stock=s1.inject_stock,
                inject_demands=s1.inject_demands,
                inject_facts=s1.inject_facts,
                skip_preflight=s1.skip_preflight,
            )
        )
        assert rep_nd.ok is True
        s2 = fallback_normal_fn()
        rep_auto = asyncio.run(
            _resolve_runner(s2).run_task_unit(
                s2.unit,
                s2.harness.ctx,
                no_deps=False,
                inject_stock=s2.inject_stock,
                inject_demands=s2.inject_demands,
                inject_facts=s2.inject_facts,
                skip_preflight=s2.skip_preflight,
            )
        )
        assert rep_auto.ok is True
        return rep_nd, rep_auto

    # 1. --no-deps 精准拒跑且严格零补跑、零点击
    setup_nd = setup_fn()
    runner_nd = _resolve_runner(setup_nd)
    rep_no_deps = asyncio.run(
        runner_nd.run_task_unit(
            setup_nd.unit,
            setup_nd.harness.ctx,
            no_deps=True,
            inject_stock=setup_nd.inject_stock,
            inject_demands=setup_nd.inject_demands,
            inject_facts=setup_nd.inject_facts,
            skip_preflight=setup_nd.skip_preflight,
        )
    )
    assert rep_no_deps.ok is False, "不变量④失败：缺失硬前置时 --no-deps 必须拒跑返回 ok=False"
    assert rep_no_deps.missing_dependencies is not None
    assert rep_no_deps.missing_dependencies.no_deps_mode is True
    assert rep_no_deps.auto_ran_dependencies == (), "不变量④失败：--no-deps 严禁自动补跑任何前置"
    assert len(setup_nd.harness.bundle.raw_input.clicks) == 0, "不变量④失败：--no-deps 拒跑应零点击"
    expected_missing = setup_nd.expected_missing_facts or tuple(
        r.fact_key for r in setup_nd.unit.descriptor.requires_facts if r.hard
    )
    for fkey in expected_missing:
        assert fkey in rep_no_deps.missing_dependencies.missing_hard_facts, (
            f"不变量④失败：缺失依赖诊断未包含硬前置 {fkey!r}，实际={rep_no_deps.missing_dependencies}"
        )

    # 2. 默认模式：最小依赖闭包自动补跑并顺利完成目标任务
    setup_auto = setup_fn()
    runner_auto = _resolve_runner(setup_auto)
    rep_auto = asyncio.run(
        runner_auto.run_task_unit(
            setup_auto.unit,
            setup_auto.harness.ctx,
            no_deps=False,
            inject_stock=setup_auto.inject_stock,
            inject_demands=setup_auto.inject_demands,
            inject_facts=setup_auto.inject_facts,
            skip_preflight=setup_auto.skip_preflight,
        )
    )
    assert rep_auto.ok is True, f"不变量④失败：默认模式自动补跑前置后目标任务仍失败 ({rep_auto.error})"
    assert rep_auto.pipeline_report is not None
    assert rep_auto.auto_ran_dependencies or rep_auto.satisfied_builtin_facts, (
        "不变量④失败：自动补跑记录不应为空"
    )
    for dep_id in setup_auto.expected_auto_ran_deps:
        assert dep_id in rep_auto.auto_ran_dependencies, (
            f"不变量④失败：预期自动补跑前置 {dep_id!r}，实际={rep_auto.auto_ran_dependencies}"
        )
    _assert_clean_exit(rep_auto.pipeline_report)
    _assert_zero_forbidden_clicks(setup_auto.harness)
    return rep_no_deps, rep_auto


def assert_contract_5_soft_preempt_and_dirty_exit(
    setup_fn: CaseSetupFactory,
    *,
    dirty_exit_degraded_fn: CaseSetupFactory | None = None,
    dirty_exit_breaker_fn: CaseSetupFactory | None = None,
) -> StandaloneRunReport:
    """不变量 ⑤：内层软抢占/可恢复异常幂等规范撤退、零点击增量保留与退场未净二级升级。"""
    # 5a: 软抢占或可恢复异常 -> 幂等规范撤退 + 干净退场 + 零点击增量保留
    setup = setup_fn()
    runner = _resolve_runner(setup)
    report = asyncio.run(
        runner.run_task_unit(
            setup.unit,
            setup.harness.ctx,
            inject_stock=setup.inject_stock,
            inject_demands=setup.inject_demands,
            inject_facts=setup.inject_facts,
            skip_preflight=setup.skip_preflight,
        )
    )
    assert report.pipeline_report is not None
    pipe = report.pipeline_report
    assert pipe.outcome.status is setup.expected_outcome_status, (
        f"不变量⑤失败：期望状态 {setup.expected_outcome_status}，实际 {pipe.outcome.status}"
    )
    _assert_clean_exit(pipe)
    _assert_zero_forbidden_clicks(setup.harness)
    if setup.expected_post_withdraw_check is not None:
        check_res = setup.expected_post_withdraw_check(setup.harness, report)
        if check_res is not None:
            assert check_res is True, "不变量⑤失败：退场后零点击增量保留校验未通过"

    # 5b: 退场未净二级升级 — 补跑 HudGate 收敛成功 -> 告警 + 本会话任务降级（DEGRADED）
    if dirty_exit_degraded_fn is not None:
        setup_deg = dirty_exit_degraded_fn()
        rep_deg = asyncio.run(
            _resolve_runner(setup_deg).run_task_unit(
                setup_deg.unit,
                setup_deg.harness.ctx,
                inject_stock=setup_deg.inject_stock,
                inject_demands=setup_deg.inject_demands,
                inject_facts=setup_deg.inject_facts,
                skip_preflight=setup_deg.skip_preflight,
            )
        )
        assert rep_deg.pipeline_report is not None
        assert rep_deg.pipeline_report.exit_gate_fallback_used is True, (
            "不变量⑤b失败：退场未净应触发 exit_gate HudGate 兜底补跑"
        )
        assert rep_deg.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED, (
            "不变量⑤b失败：退场未净经 HudGate 补跑收敛后必须降级为 DEGRADED"
        )
        _assert_zero_forbidden_clicks(setup_deg.harness)

    # 5c: 退场未净二级升级 — 补跑 HudGate 仍失败 -> 穿透 CircuitBreakerTrippedError
    if dirty_exit_breaker_fn is not None:
        setup_brk = dirty_exit_breaker_fn()
        with pytest.raises(CircuitBreakerTrippedError):
            asyncio.run(
                _resolve_runner(setup_brk).run_task_unit(
                    setup_brk.unit,
                    setup_brk.harness.ctx,
                    inject_stock=setup_brk.inject_stock,
                    inject_demands=setup_brk.inject_demands,
                    inject_facts=setup_brk.inject_facts,
                    skip_preflight=setup_brk.skip_preflight,
                )
            )
        _assert_zero_forbidden_clicks(setup_brk.harness)

    return report


def assert_contract_6_hard_interrupt_zero_clicks(setup_fn: CaseSetupFactory) -> None:
    """不变量 ⑥：外层硬中断（人工退让 / 急停）下绝对零额外点击，严禁调用 withdraw。"""
    setup = setup_fn()
    harness = setup.harness
    runner = _resolve_runner(setup)

    clicks_at_interrupt: list[int] = []
    drags_at_interrupt: list[int] = []

    orig_trigger = setup.trigger_hard_interrupt
    if orig_trigger is not None:
        # 包装 clock slice hook 或直接触发，以精确捕捉中断触发瞬间的点击基线
        orig_set_slice = harness.bundle.clock.set_slice_hook

        def _wrapped_set_slice(hook: Callable[[], None] | None) -> None:
            if hook is None:
                orig_set_slice(None)
                return

            def _recording_hook(*args: Any, **kwargs: Any) -> None:
                try:
                    hook(*args, **kwargs)
                except TypeError:
                    hook()
                if not clicks_at_interrupt:
                    clicks_at_interrupt.append(len(harness.bundle.raw_input.clicks))
                    drags_at_interrupt.append(len(harness.bundle.raw_input.drags))

            orig_set_slice(_recording_hook)

        harness.bundle.clock.set_slice_hook = _wrapped_set_slice  # type: ignore[method-assign]
        try:
            orig_trigger(harness)
        finally:
            harness.bundle.clock.set_slice_hook = orig_set_slice  # type: ignore[method-assign]
        if not clicks_at_interrupt and harness.safety.check_interrupt() is not None:
            clicks_at_interrupt.append(len(harness.bundle.raw_input.clicks))
            drags_at_interrupt.append(len(harness.bundle.raw_input.drags))
    else:
        harness.bundle.activity_monitor.trigger_emergency_stop()
        clicks_at_interrupt.append(len(harness.bundle.raw_input.clicks))
        drags_at_interrupt.append(len(harness.bundle.raw_input.drags))

    # 监控 withdraw 是否被非法调用
    withdraw_invoked = False
    orig_withdraw = setup.unit.withdraw

    async def _guarded_withdraw(*args: Any, **kwargs: Any) -> None:
        nonlocal withdraw_invoked
        withdraw_invoked = True
        await orig_withdraw(*args, **kwargs)

    # 仅在实例允许动态绑定属性时挂接 withdraw 哨兵
    bound_sentinel = False
    try:
        setattr(setup.unit, "withdraw", _guarded_withdraw)
        bound_sentinel = True
    except Exception:
        bound_sentinel = False

    try:
        with pytest.raises(OperationInterruptedError):
            asyncio.run(
                runner.run_task_unit(
                    setup.unit,
                    harness.ctx,
                    inject_stock=setup.inject_stock,
                    inject_demands=setup.inject_demands,
                    inject_facts=setup.inject_facts,
                    skip_preflight=setup.skip_preflight,
                )
            )
    finally:
        if bound_sentinel:
            try:
                setattr(setup.unit, "withdraw", orig_withdraw)
            except Exception:
                pass

    assert withdraw_invoked is False, "不变量⑥失败：外层硬中断红线严禁调用 withdraw！"
    base_clicks = clicks_at_interrupt[0] if clicks_at_interrupt else 0
    base_drags = drags_at_interrupt[0] if drags_at_interrupt else 0
    assert len(harness.bundle.raw_input.clicks) == base_clicks, (
        f"不变量⑥失败：外层硬中断触发后仍发生了额外点击（前={base_clicks}, 后={len(harness.bundle.raw_input.clicks)}）"
    )
    assert len(harness.bundle.raw_input.drags) == base_drags, (
        f"不变量⑥失败：外层硬中断触发后仍发生了额外拖拽（前={base_drags}, 后={len(harness.bundle.raw_input.drags)}）"
    )
    _assert_zero_forbidden_clicks(harness)


def run_contract_matrix_case(scenario: TaskContractScenario, case_id: str) -> Any:
    """按参数化 `case_id`（`CONTRACT_MATRIX_CASE_IDS`）执行单条契约不变量断言。"""
    if case_id == "1_normal_flow":
        return assert_contract_1_normal_flow(scenario.normal_flow)
    if case_id == "2_verified_noop":
        return assert_contract_2_verified_noop(scenario.verified_noop)
    if case_id == "3_false_positive":
        return assert_contract_3_false_positive_blocked(scenario.false_positive)
    if case_id == "4_missing_facts":
        return assert_contract_4_missing_facts_closure_and_no_deps(
            scenario.missing_facts,
            fallback_normal_fn=scenario.normal_flow,
        )
    if case_id == "5_soft_preempt_and_recovery":
        return assert_contract_5_soft_preempt_and_dirty_exit(
            scenario.soft_preempt_and_recovery,
            dirty_exit_degraded_fn=scenario.dirty_exit_escalation_degraded,
            dirty_exit_breaker_fn=scenario.dirty_exit_escalation_breaker,
        )
    if case_id == "6_hard_interrupt":
        return assert_contract_6_hard_interrupt_zero_clicks(scenario.hard_interrupt)
    raise ValueError(f"未知契约矩阵用例 ID: {case_id!r}，可选: {CONTRACT_MATRIX_CASE_IDS}")


def assert_task_contract_matrix(scenario: TaskContractScenario) -> dict[str, Any]:
    """一键验收指定自治任务单元的全部 6 项强制契约不变量并返回各维度结果字典。"""
    return {
        case_id: run_contract_matrix_case(scenario, case_id)
        for case_id in CONTRACT_MATRIX_CASE_IDS
    }


__all__ = [
    "CONTRACT_MATRIX_CASE_IDS",
    "CaseSetupFactory",
    "ContractCaseSetup",
    "ContractTestHarness",
    "TaskContractScenario",
    "assert_contract_1_normal_flow",
    "assert_contract_2_verified_noop",
    "assert_contract_3_false_positive_blocked",
    "assert_contract_4_missing_facts_closure_and_no_deps",
    "assert_contract_5_soft_preempt_and_dirty_exit",
    "assert_contract_6_hard_interrupt_zero_clicks",
    "assert_task_contract_matrix",
    "build_contract_offline_context",
    "run_contract_matrix_case",
    "synthesize_clean_hud_frame",
    "synthesize_non_hud_frame",
]
