"""ADR-0014 一等自治任务契约、精简执行上下文、六阶段门禁执行器与三档正交证据裁决测试（#108）。"""

from __future__ import annotations

import numpy as np
import pytest

from backend.engine.core.context import (
    CycleContext,
    ExecutionTuningConfig,
    TaskExecutionContext,
)
from backend.engine.core.contracts import (
    ActionEvidence,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FactProvision,
    FactRecord,
    FactRequirement,
    FactScope,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEvidenceReport,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _synthesize_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    """用真实种子 UI 锚点贴片合成通过干净 HUD 四锚点门禁的基准帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


def test_task_descriptor_autonomous_extensions_and_backward_compatibility() -> None:
    """TaskDescriptor 支持 ADR-0014 扩展字段校验，并保持消费类默认预留与非消费类默认不锁仓的向后兼容。"""
    producer_desc = TaskDescriptor(
        task_id="island.farm:replant",
        display_name="农田补种",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        supplies_categories=("crop",),
        watched_config_paths=("island.farm.enabled", ("island", "farm", "cropTargets")),
        requires_facts=(
            "hud.basic_materials",
            FactRequirement(fact_key="island.farm:plots", hard=True),
            FactRequirement(fact_key="island.basic:fixed_reduction", hard=False),
        ),
        provides_facts=(
            FactProvision(fact_key="island.farm:replanted", scope=FactScope.WAVE),
        ),
        panel_group="",
        leaves_clean_hud=True,
        preemptible=True,
    )
    assert producer_desc.establishes_reservation is False
    assert producer_desc.watched_config_paths == (
        ("island", "farm", "enabled"),
        ("island", "farm", "cropTargets"),
    )
    assert len(producer_desc.requires_facts) == 3
    assert producer_desc.requires_facts[0] == FactRequirement("hud.basic_materials", hard=True)
    assert producer_desc.requires_facts[2].hard is False
    assert producer_desc.provides_facts == (
        FactProvision(fact_key="island.farm:replanted", scope=FactScope.WAVE),
    )
    assert producer_desc.leaves_clean_hud is True

    # 消费类任务省略 establishes_reservation 时向后兼容默认为 True；原地任务可设 leaves_clean_hud=False
    consumer_desc = TaskDescriptor(
        task_id="island.cargo:berth_1",
        display_name="贸易泊位 1",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        demand_source="trade",
        panel_group="island.cargo",
        preemptible=True,
    )
    assert consumer_desc.establishes_reservation is True
    assert consumer_desc.panel_group == "island.cargo"

    inplace_desc = TaskDescriptor(
        task_id="island.floater:scan",
        display_name="漂浮物打捞",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        leaves_clean_hud=False,
        preemptible=True,
    )
    assert inplace_desc.leaves_clean_hud is False
    assert inplace_desc.establishes_reservation is False

    # 非法 panel_group（含空白）与非法 FactRequirement（空键）应立即报错
    with pytest.raises(ValueError):
        FactRequirement(fact_key="   ")
    with pytest.raises(ValueError):
        TaskDescriptor(
            task_id="island.cargo:bad",
            display_name="非法分组",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            panel_group="bad group",
        )


def test_task_execution_context_standalone_and_zero_copy_cycle_projection() -> None:
    """TaskExecutionContext 可脱离旧黑板裸字段与数据库独立构造，也可由 CycleContext 零拷贝投影。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(frames=[_synthesize_clean_hud_frame(store)])
    standalone_ctx = TaskExecutionContext.standalone(
        account_id=7,
        epoch="ep-standalone",
        desired_config={"island": {"floater": {"enabled": True}}},
        ports=bundle.ports,
        tuning=ExecutionTuningConfig(
            post_click_settle_s=0.1,
            module_params={"island.floater.scan_frames": 6},
        ),
        now_ms=1_765_598_400_000,
    )
    assert standalone_ctx.account_id == 7
    assert standalone_ctx.day_key == "2025-12-13"
    assert standalone_ctx.get_module_param("island.floater.scan_frames") == 6
    assert standalone_ctx.get_config_slice("island", "floater", "enabled") is True
    assert not hasattr(standalone_ctx, "as_legacy_cycle_context")

    # 独立上下文中无 EngineSink 仍可使用隔离 state_proxy 读写内存日态与冷却
    proxy = standalone_ctx.for_module("island.floater")
    assert proxy.get_daily_state() == {}
    assert proxy.is_cooldown_ready("nextDueAt") == (True, None)

    view = standalone_ctx.to_eligibility_view()
    assert isinstance(view, EligibilityView)
    assert view.get_config_slice("island", "floater", "enabled") is True
    assert view.account_id == 7

    # 单上下文收敛直通：from_cycle_context 直接返回同一核心运行上下文，零拷贝共享全部状态
    class _DummySink:
        store = None

    cfg = {"basic": {"enabled": True}, "island": {"farm": {"enabled": True}}}
    proj = project_scheduling_config(cfg)
    cycle_ctx = CycleContext(
        account_id=9,
        epoch="ep-cycle",
        day_key="2025-12-13",
        desired_config=cfg,
        projection=proj,
        sink=_DummySink(),  # type: ignore[arg-type]
        ports=bundle.ports,
        post_click_settle_s=0.15,
        module_params={"island.floater.scan_frames": 8},
    )
    projected = TaskExecutionContext.from_cycle_context(cycle_ctx, module_id="island.farm")
    assert projected is cycle_ctx
    assert projected.outputs is cycle_ctx.module_outputs
    assert projected.daily_ledger is cycle_ctx.daily_ledger
    assert projected.runtime_state is cycle_ctx.runtime_state
    assert projected.get_module_param("island.floater.scan_frames") == 8
    assert projected.tuning.post_click_settle_s == 0.15

    projected.set_output("island.farm:harvest", {"harvested": 4})
    assert cycle_ctx.get_module_output("island.farm:harvest") == {"harvested": 4}


def test_evidence_and_fact_record_invariants() -> None:
    """正交证据与事实记录维持严格状态跃迁和正向耗尽不变式。"""
    # 1. ActionEvidence：未验真或零差额不构成状态跃迁
    assert ActionEvidence(kind="stock_delta", before=10, after=10, delta=0, verified=True).has_state_transition is False
    assert ActionEvidence(kind="click_only", summary="clicked", verified=False).has_state_transition is False
    assert ActionEvidence(kind="stock_delta", before=10, after=14, delta=4, verified=True).has_state_transition is True
    assert ActionEvidence(kind="ui_state_transition", before="free", after="diamond", verified=True).has_state_transition is True

    # 2. DailyExhaustionEvidence：OCR 空读或无法分类文本均不构成正向耗尽证据
    assert DailyExhaustionEvidence(kind="ocr_read", observed_text="", ocr_empty=True).is_positive_evidence is False
    assert DailyExhaustionEvidence(kind="unknown_text", observed_text="随机杂字", unclassified_text=True).is_positive_evidence is False
    assert DailyExhaustionEvidence(kind="counter_cap", current_count=40, daily_cap=40, verified_on_target=True).is_positive_evidence is True
    assert DailyExhaustionEvidence(kind="paid_substitute_button", observed_text="50钻石扫荡", verified_on_target=True).is_positive_evidence is True

    # 3. FactRecord 与 TaskEvidenceReport 序列化可用
    rec = FactRecord(
        fact_key="hud.top_bar",
        scope=FactScope.WAVE,
        value={"wood": 100},
        producer_task_id="builtin:hud_baseline",
        observed_at_ms=1000,
    )
    assert rec.scope is FactScope.WAVE
    report = TaskEvidenceReport(
        entry_verified=True,
        entry_target="试炼副本",
        action_evidences=(ActionEvidence(kind="counter_delta", before=0, after=1, delta=1),),
    )
    data = report.to_dict()
    assert data["entryVerified"] is True
    assert data["entryTarget"] == "试炼副本"
    assert len(data["actionEvidences"]) == 1
    assert WithdrawReason.PREEMPTED.value == "preempted"
    assert EntryVerificationResult.in_place().skipped_in_place is True
    assert TaskExecutionDraft.completed(finish_scope=FinishScope.CYCLE).status.value == "completed"


# ---------------------------------------------------------------------------
# Slice 2: 六阶段强制门禁执行器（基础流、原地 no-op、entry_gate 熔断、进场验真失败防线）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_executor_six_stage_happy_path_and_in_place_noop() -> None:
    """离场任务完整经过六阶段；原地任务（leaves_clean_hud=False）自动将 enter/withdraw 退化为 no-op。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    dirty_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (30, 30, 50), dtype=np.uint8)

    # 1. 离场任务：entry_gate(clean) -> enter -> execute -> judge -> withdraw(首帧脏需撤退, 撤退后 clean) -> exit_gate(clean)
    bundle = build_offline_platform_ports(
        frames=[clean_frame, dirty_panel, clean_frame, clean_frame]
    )
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        ports=bundle.ports,
        desired_config={"demo": {"enabled": True}},
    )
    calls: list[str] = []

    class _AwayTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.away:run",
            display_name="离场演示任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            calls.append("enter")
            return EntryVerificationResult.ok("演示面板", matched_anchors=("panel_title",))

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            calls.append("execute")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="stock_delta", before=5, after=8, delta=3),
                ),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            calls.append(f"withdraw:{reason.value}")
            task_ctx.ports.input_driver.click(64, 152, label="back_to_hud")  # type: ignore[union-attr]

    executor = TaskPipelineExecutor()
    report = await executor.run_task_unit(_AwayTask(), ctx)
    assert calls == ["enter", "execute", "withdraw:completed"]
    assert report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert report.outcome.made_progress is True
    assert report.withdraw_called is True
    assert report.withdraw_reason is WithdrawReason.COMPLETED
    assert [t.stage for t in report.stage_timings] == [
        "preflight",
        "entry_gate",
        "enter",
        "execute",
        "judge",
        "withdraw",
        "exit_gate",
    ]
    assert len(bundle.raw_input.clicks) == 1

    # 2. 原地任务（leaves_clean_hud=False）：enter 与 withdraw 自动 no-op 不被调用
    bundle_inplace = build_offline_platform_ports(frames=[clean_frame])
    ctx_inplace = TaskExecutionContext.standalone(account_id=1, ports=bundle_inplace.ports)
    inplace_calls: list[str] = []

    class _InPlaceTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.inplace:scan",
            display_name="原地演示任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=False,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            inplace_calls.append("enter")
            return EntryVerificationResult.ok("should_not_run")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            inplace_calls.append(f"execute:in_place={entry.skipped_in_place}")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                verified_noop=True,
                verified_noop_reason="海面无漂浮物",
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            inplace_calls.append("withdraw")

    inplace_report = await executor.run_task_unit(_InPlaceTask(), ctx_inplace)
    assert inplace_calls == ["execute:in_place=True"]
    assert inplace_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert inplace_report.outcome.made_progress is False
    assert inplace_report.withdraw_called is False
    assert inplace_report.entry_result is not None
    assert inplace_report.entry_result.skipped_in_place is True


@pytest.mark.asyncio
async def test_executor_preflight_short_circuits_and_entry_failure_never_executes() -> None:
    """preflight 不满足条件零截帧零点击提前返回；进场验真失败绝不 execute，直转 withdraw 并记 DEGRADED。"""
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        TaskEligibility,
        TaskOutcomeStatus,
    )
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    dirty_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 40, 40), dtype=np.uint8)

    # 1. preflight disabled -> 零截帧零点击直接返回
    bundle_pre = build_offline_platform_ports(frames=[dirty_frame])
    ctx_pre = TaskExecutionContext.standalone(account_id=1, ports=bundle_pre.ports)
    pre_calls: list[str] = []

    class _DisabledTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.disabled:run",
            display_name="已关闭任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
        )

        def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
            return TaskEligibility.disabled("配置关闭")

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            pre_calls.append("enter")
            return EntryVerificationResult.ok("x")

    executor = TaskPipelineExecutor()
    rep_pre = await executor.run_task_unit(_DisabledTask(), ctx_pre)
    assert rep_pre.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_pre.outcome.made_progress is False
    assert pre_calls == []
    assert len(bundle_pre.raw_input.clicks) == 0
    assert [t.stage for t in rep_pre.stage_timings] == ["preflight"]

    # 2. 进场正交验真失败 -> 绝不调用 execute，直转 withdraw，终态 DEGRADED 且登记降级
    bundle_fail = build_offline_platform_ports(
        frames=[clean_frame, dirty_frame, clean_frame, clean_frame]
    )
    safety = SafetyRuntime(ports=bundle_fail.ports, account_id=1, epoch="ep-1")
    ctx_fail = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-1",
        ports=bundle_fail.ports,
        safety=safety,
    )
    fail_calls: list[str] = []

    class _EntryFailTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.entry_fail:run",
            display_name="进场失败任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            fail_calls.append("enter")
            return EntryVerificationResult.failed("未命中目标面板标题锚点", target_name="试炼副本")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            fail_calls.append("execute")
            return TaskExecutionDraft.completed(claimed_made_progress=True)

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            fail_calls.append(f"withdraw:{reason.value}")

    rep_fail = await executor.run_task_unit(_EntryFailTask(), ctx_fail)
    assert fail_calls == ["enter", "withdraw:entry_verification_failed"]
    assert rep_fail.outcome.status is TaskOutcomeStatus.DEGRADED
    assert "未命中目标面板标题锚点" in rep_fail.outcome.error_reason
    assert safety.degradation.is_task_degraded("demo.entry_fail:run") is True


@pytest.mark.asyncio
async def test_executor_entry_gate_trips_circuit_breaker_on_unknown_occlusion() -> None:
    """entry_gate 遇到未知遮挡经 HudGate 消解仍失败时，绝不执行任务并直接穿透 CircuitBreakerTrippedError。"""
    from backend.engine.core.contracts import BaseAutonomousTask
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime

    unknown_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (12, 18, 25), dtype=np.uint8)
    bundle = build_offline_platform_ports(frames=[unknown_modal])
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch="ep-cb")
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-cb",
        ports=bundle.ports,
        safety=safety,
    )
    entered = False

    class _BlockedTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.blocked:run",
            display_name="被遮挡任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            nonlocal entered
            entered = True
            return EntryVerificationResult.ok("x")

    executor = TaskPipelineExecutor()
    with pytest.raises(CircuitBreakerTrippedError):
        await executor.run_task_unit(_BlockedTask(), ctx)
    assert entered is False
    assert len(bundle.raw_input.clicks) == 0


# ---------------------------------------------------------------------------
# Slice 3: 三档正交证据防假阳性硬裁决
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_name,daily_evidence",
    [
        ("missing_evidence", None),
        (
            "ocr_empty",
            DailyExhaustionEvidence(kind="trial_button", observed_text="", ocr_empty=True),
        ),
        (
            "unclassified_text",
            DailyExhaustionEvidence(
                kind="trial_button",
                observed_text="未知乱码按钮",
                unclassified_text=True,
            ),
        ),
        (
            "not_verified_on_target",
            DailyExhaustionEvidence(
                kind="trial_button",
                observed_text="50钻石扫荡",
                verified_on_target=False,
            ),
        ),
    ],
)
async def test_executor_judge_rejects_false_positive_daily_and_never_commits_ledger(
    case_name: str,
    daily_evidence: DailyExhaustionEvidence | None,
) -> None:
    """第一档硬规则：无正向耗尽证据、OCR 空读或无法分类文本均拒绝标 daily，转 DEGRADED 且绝不写入当日台账。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    bundle = build_offline_platform_ports(frames=[clean_frame])
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch="ep-daily")
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-daily",
        ports=bundle.ports,
        safety=safety,
    )
    daily_committed = False

    class _SuspiciousDailyTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id=f"demo.trial:{case_name}",
            display_name="试炼扫荡假阳性测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.DAILY,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("试炼副本")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            def _commit() -> None:
                nonlocal daily_committed
                daily_committed = True

            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                daily_exhaustion=daily_evidence,
                daily_commit_fn=_commit,
            )

    report = await TaskPipelineExecutor().run_task_unit(_SuspiciousDailyTask(), ctx)
    assert report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert report.outcome.finish_scope is None
    assert report.evidence.judge_rejected_daily is True
    assert daily_committed is False
    assert safety.degradation.is_task_degraded(f"demo.trial:{case_name}") is True


@pytest.mark.asyncio
async def test_executor_judge_accepts_positive_daily_and_enforces_transition_and_noop_rules() -> None:
    """正向耗尽证据放行 DAILY 并落盘；无状态跃迁驳回 made_progress=True；已验真无事可做合法静默；有目标无进展归口 no_progress。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    bundle = build_offline_platform_ports(frames=[clean_frame])
    executor = TaskPipelineExecutor()

    # 1. 正向耗尽证据 -> 放行 DAILY 并触发 daily_commit_fn
    daily_committed = False
    ctx1 = TaskExecutionContext.standalone(account_id=1, ports=bundle.ports)

    class _ValidDailyTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.trial:valid_daily",
            display_name="试炼正向耗尽",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.DAILY,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("试炼副本", matched_anchors=("trial_header",))

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            async def _commit() -> None:
                nonlocal daily_committed
                daily_committed = True

            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="modal_confirmation", summary="命中恭喜获得浮层", verified=True),
                ),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="paid_substitute_button",
                    observed_text="50钻石扫荡",
                    remaining=0,
                    verified_on_target=True,
                ),
                daily_commit_fn=_commit,
            )

    rep1 = await executor.run_task_unit(_ValidDailyTask(), ctx1)
    assert rep1.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep1.outcome.finish_scope is FinishScope.DAILY
    assert rep1.outcome.made_progress is True
    assert rep1.evidence.judge_rejected_daily is False
    assert daily_committed is True

    # 2. 第二档：无状态跃迁证据声称 made_progress=True -> 强制驳回为 False
    ctx2 = TaskExecutionContext.standalone(account_id=1, ports=bundle.ports)

    class _BlindClickTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.farm:blind_click",
            display_name="盲点虚报测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("农田")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="stock_delta", before=10, after=10, delta=0, verified=True),
                ),
                no_change_attempts=3,
            )

    rep2 = await executor.run_task_unit(_BlindClickTask(), ctx2)
    assert rep2.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep2.outcome.made_progress is False
    assert rep2.evidence.judge_rejected_progress is True
    assert rep2.evidence.no_change_limit_hit is True

    # 3. 第三档 A：已验真无事可做 -> 静默完结，不误报降级
    ctx3 = TaskExecutionContext.standalone(account_id=1, ports=bundle.ports)

    class _VerifiedNoopTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.building:bubbles_empty",
            display_name="无气泡静默完结",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="所有设施均无到期挂机气泡",
            )

    rep3 = await executor.run_task_unit(_VerifiedNoopTask(), ctx3)
    assert rep3.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep3.outcome.made_progress is False
    assert rep3.evidence.verified_noop is True
    assert rep3.evidence.unmet_goal_without_progress is False

    # 4. 第三档 B：有明确目标/需求缺口但无净增量 -> 证据报告记录 unmet_goal_without_progress（不再触发旧账本 mark_no_progress）
    ctx4 = TaskExecutionContext.standalone(
        account_id=1,
        ports=bundle.ports,
    )

    class _UnmetNoProgressTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.factory:no_delta",
            display_name="排产无增量收敛",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("材料厂")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
            )

    rep4 = await executor.run_task_unit(_UnmetNoProgressTask(), ctx4)
    assert rep4.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep4.outcome.made_progress is False
    assert rep4.evidence.unmet_goal_without_progress is True
    assert rep4.evidence.verified_noop is False


# ---------------------------------------------------------------------------
# Slice 4: 外硬内软中断隔离、幂等规范撤退四规则与 exit_gate 二级升级
# ---------------------------------------------------------------------------


def _synthesize_recoverable_modal_frame(store: VisionTemplateStore) -> np.ndarray:
    """合成一张携带白名单红返回锚点的非干净子界面帧（HudGate 可 1 步收敛回干净主界面）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 55, 70), dtype=np.uint8)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_kind", ["human_input", "manual_pause", "emergency_stop"])
async def test_executor_outer_hard_interrupt_zero_extra_clicks_and_never_withdraws(
    interrupt_kind: str,
) -> None:
    """外层硬中断（人工退让/手动暂停/急停）直接穿透 OperationInterruptedError，绝不调用 withdraw，额外点击严格为 0。"""
    from backend.engine.core.contracts import BaseAutonomousTask
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.vision.ports import OperationInterruptedError

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    bundle = build_offline_platform_ports(frames=[clean_frame])
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch="ep-hard")
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-hard",
        ports=bundle.ports,
        safety=safety,
    )
    withdraw_called = False

    class _InterruptibleTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id=f"demo.hard:{interrupt_kind}",
            display_name="硬中断零点击测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("子界面")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            # 模拟任务执行中途触发外层硬中断，在 50ms 切片检查时立即抛出 OperationInterruptedError
            if interrupt_kind == "human_input":
                bundle.activity_monitor.trigger_human_input("mouse_move")
            elif interrupt_kind == "manual_pause":
                safety.request_pause(source="web")
            else:
                bundle.activity_monitor.trigger_emergency_stop("Ctrl+Shift+Q")
            reason = safety.check_interrupt()
            assert reason is not None
            raise OperationInterruptedError(reason, signal_kind=reason)

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            nonlocal withdraw_called
            withdraw_called = True
            task_ctx.ports.input_driver.click(64, 152, label="forbidden_withdraw_click")  # type: ignore[union-attr]

    with pytest.raises(OperationInterruptedError):
        await TaskPipelineExecutor().run_task_unit(_InterruptibleTask(), ctx)

    assert withdraw_called is False
    assert len(bundle.raw_input.clicks) == 0


@pytest.mark.asyncio
async def test_executor_soft_preempt_and_recoverable_error_idempotent_withdraw_rules() -> None:
    """内层软抢占与可恢复异常严格执行幂等撤退四规则：首帧干净零点击短路、15s 超时告警、零点击 post_withdraw_sync。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    dirty_frame = _synthesize_recoverable_modal_frame(store)

    # 1. 首帧已自动回干净主界面 -> 零点击短路跳过 withdraw 点击，仍保留已产生增量并调用 post_withdraw_sync
    bundle1 = build_offline_platform_ports(frames=[clean_frame])
    ctx1 = TaskExecutionContext.standalone(account_id=1, ports=bundle1.ports)
    events1: list[str] = []

    class _AlreadyCleanPreemptTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.soft:already_clean",
            display_name="已回主界面短路测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
            preemptible=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("子界面")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="stock_delta", before=1, after=3, delta=2),),
                resume_context={"cursor": 2},
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            events1.append(f"withdraw:{reason.value}")
            task_ctx.ports.input_driver.click(64, 152, label="should_be_skipped")  # type: ignore[union-attr]

        async def post_withdraw_sync(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            events1.append(f"post_sync:{reason.value}")

    rep1 = await TaskPipelineExecutor().run_task_unit(_AlreadyCleanPreemptTask(), ctx1)
    assert rep1.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert rep1.outcome.made_progress is True
    assert rep1.outcome.resume_context == {"cursor": 2}
    assert rep1.withdraw_called is False
    assert len(bundle1.raw_input.clicks) == 0
    assert events1 == ["post_sync:preempted"]

    # 2. 可恢复异常 -> 触发 withdraw(RECOVERABLE_ERROR)，撤退超时 > 15s 记录超时告警，回干净主界面且记 DEGRADED
    bundle2 = build_offline_platform_ports(
        frames=[clean_frame, dirty_frame, clean_frame, clean_frame]
    )
    safety2 = SafetyRuntime(ports=bundle2.ports, account_id=1, epoch="ep-err")
    ctx2 = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-err",
        ports=bundle2.ports,
        safety=safety2,
    )
    wd_reasons: list[WithdrawReason] = []

    class _SlowRecoverableErrorTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.err:slow_withdraw",
            display_name="可恢复异常慢撤退测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("子界面")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            raise RuntimeError("OCR 解析偶发失败")

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            wd_reasons.append(reason)
            # 模拟撤退耗时 16 秒超过 15s 预算
            bundle2.clock.advance(16.0)
            task_ctx.ports.input_driver.click(64, 152, label="close_back")  # type: ignore[union-attr]

    rep2 = await TaskPipelineExecutor(
        config=TaskPipelineConfig(withdraw_timeout_s=15.0)
    ).run_task_unit(_SlowRecoverableErrorTask(), ctx2)
    assert wd_reasons == [WithdrawReason.RECOVERABLE_ERROR]
    assert rep2.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep2.withdraw_called is True
    assert rep2.withdraw_timed_out is True
    assert any("15.0s" in w for w in rep2.warnings)
    assert safety2.degradation.is_task_degraded("demo.err:slow_withdraw") is True


@pytest.mark.asyncio
async def test_executor_exit_gate_two_tier_escalation_degraded_and_circuit_breaker() -> None:
    """exit_gate 发现撤退未退净时补跑一次 HudGate：收敛成功告警并降级(DEGRADED)，仍失败直接穿透安全熔断。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import CircuitBreakerTrippedError, SafetyRuntime

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    recoverable_dirty = _synthesize_recoverable_modal_frame(store)
    unrecoverable_dirty = np.full((REF_WIN_H, REF_WIN_W, 3), (15, 20, 25), dtype=np.uint8)

    # 1. withdraw 后仍滞留可恢复红返回子界面 -> exit_gate 自动补跑 HudGate 1 步收敛成功 -> 告警 + DEGRADED
    bundle_ok = build_offline_platform_ports(
        frames=[
            clean_frame,         # entry_gate
            recoverable_dirty,   # withdraw 前首帧检测（未净，调用 withdraw）
            recoverable_dirty,   # exit_gate 检测（仍未净，触发 HudGate 补跑，复用该 initial_frame 点红返回）
            clean_frame,         # HudGate 点击后下一帧恢复干净主界面
        ]
    )
    safety_ok = SafetyRuntime(ports=bundle_ok.ports, account_id=1, epoch="ep-exit-ok")
    ctx_ok = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-exit-ok",
        ports=bundle_ok.ports,
        safety=safety_ok,
    )

    class _LeakyWithdrawTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.exit:leaky",
            display_name="撤退未净测试",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("子界面")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="stock_delta", before=0, after=5, delta=5),),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            # 故意忘记点击关闭，测试内核 exit_gate 兜底
            return None

    rep_ok = await TaskPipelineExecutor().run_task_unit(_LeakyWithdrawTask(), ctx_ok)
    assert rep_ok.exit_gate_fallback_used is True
    assert rep_ok.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep_ok.outcome.made_progress is True
    assert any("HudGate" in w for w in rep_ok.warnings)
    assert safety_ok.degradation.is_task_degraded("demo.exit:leaky") is True
    assert len(bundle_ok.raw_input.clicks) == 1

    # 2. withdraw 后滞留未知遮挡 -> exit_gate 补跑 HudGate 仍失败 -> 直接穿透 CircuitBreakerTrippedError
    bundle_cb = build_offline_platform_ports(
        frames=[
            clean_frame,          # entry_gate
            unrecoverable_dirty,  # withdraw 首帧
            unrecoverable_dirty,  # exit_gate + HudGate 复检仍未知遮挡
            unrecoverable_dirty,
        ]
    )
    safety_cb = SafetyRuntime(ports=bundle_cb.ports, account_id=1, epoch="ep-exit-cb")
    ctx_cb = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-exit-cb",
        ports=bundle_cb.ports,
        safety=safety_cb,
    )
    with pytest.raises(CircuitBreakerTrippedError):
        await TaskPipelineExecutor().run_task_unit(_LeakyWithdrawTask(), ctx_cb)
    assert safety_cb.run_status == "error"


@pytest.mark.asyncio
async def test_executor_exit_gate_does_not_degrade_task_on_cross_day_poster_popup() -> None:
    """复现 2027-01-01 00:00:08 事故：任务正常退回主界面后恰逢 0 点跨天活动海报，HudGate 收起后不误记本会话任务降级且正常落盘日台账。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime
    from backend.vision.ports import OcrLine

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    poster_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (42, 48, 62), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[
            ("entry_clean", clean_frame),
            ("withdraw_probe", poster_frame),
            ("exit_poster", poster_frame),
            ("after_poster_clean", clean_frame),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "exit_poster",
        "cross_day_checkbox",
        [OcrLine("今日不再弹出", 0.96, (100, 70, 260, 100))],
    )

    safety = SafetyRuntime(ports=bundle.ports, account_id=2, epoch="ep-cross-day-exit")
    ctx = TaskExecutionContext.standalone(
        account_id=2,
        epoch="ep-cross-day-exit",
        ports=bundle.ports,
        safety=safety,
    )
    committed: list[str] = []

    class _CleanWithdrawTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="battle.trial:sweep",
            display_name="试炼副本免费扫荡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=True,
        )

        async def enter(
            self, task_ctx: TaskExecutionContext, *, session=None
        ) -> EntryVerificationResult:
            return EntryVerificationResult.ok("试炼副本")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="trial_sweep", before=1, after=0, delta=1),),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="trial_zero",
                    observed_text="剩余次数 0/3",
                    remaining=0,
                    verified_on_target=True,
                ),
                daily_commit_fn=lambda: committed.append("battle.trial:sweep"),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            return None

    rep = await TaskPipelineExecutor().run_task_unit(_CleanWithdrawTask(), ctx)
    assert rep.exit_gate_fallback_used is False
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.DAILY
    assert safety.degradation.is_task_degraded("battle.trial:sweep") is False
    assert committed == ["battle.trial:sweep"]
    assert any(t.detail == "hud_gate_dismissed_external_system_popup" for t in rep.stage_timings)


@pytest.mark.asyncio
async def test_executor_black_screen_during_enter_pardons_degradation_with_bounded_retries() -> None:
    """复现 2027-01-01 12:46:14 事故：任务进场撞上小游戏渲染黑屏并由 SafetyRuntime 自动重载恢复时，
    短路撤退盲点、豁免本会话误降级并安排定时重试；同一任务连续超限时仍按降级兜底，中间一旦正常执行则重置计数。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    black_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    executor = TaskPipelineExecutor(
        config=TaskPipelineConfig(
            max_consecutive_black_screen_retries=2,
            black_screen_retry_delay_s=30.0,
        )
    )

    def _run_case(
        *,
        frames: list[tuple[str, np.ndarray]],
        enter_ok: bool,
        epoch: str = "ep-black-screen-enter",
    ):
        bundle = build_offline_platform_ports(
            frames=frames,
            template_store=store,
            jitter_scale=0.0,
            repeat_last=True,
        )
        safety = SafetyRuntime(
            ports=bundle.ports,
            account_id=2,
            epoch=epoch,
            config=SafetyRuntimeConfig(
                max_black_screen_reloads=3,
                black_screen_menu_settle_s=0.01,
                black_screen_reload_poll_s=0.01,
                black_screen_reload_wait_s=0.05,
                loading_poll_s=0.01,
                reconnect_jitter_ratio=0.0,
            ),
        )
        ctx = TaskExecutionContext.standalone(
            account_id=2,
            epoch=epoch,
            ports=bundle.ports,
            safety=safety,
            now_ms=1_798_778_784_000,
        )
        withdraw_hits: list[str] = []

        class _GuildTask(BaseAutonomousTask):
            descriptor = TaskDescriptor(
                task_id="guild.order:recruit",
                display_name="联盟募兵",
                role=TaskRole.CONSUMER,
                default_tier=PriorityTier.P1,
                demand_source="guild",
                finish_scope=FinishScope.DAILY,
                leaves_clean_hud=True,
            )

            async def enter(
                self, task_ctx: TaskExecutionContext, *, session=None
            ) -> EntryVerificationResult:
                if enter_ok:
                    return EntryVerificationResult.ok("联盟募兵弹窗")
                return EntryVerificationResult.failed("联盟大厅/城市列表未通过正交进场验真")

            async def execute(
                self,
                task_ctx: TaskExecutionContext,
                *,
                entry: EntryVerificationResult,
                session=None,
            ) -> TaskExecutionDraft:
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="当前无可提交募兵订单",
                )

            async def withdraw(
                self,
                task_ctx: TaskExecutionContext,
                *,
                reason: WithdrawReason,
                session=None,
            ) -> None:
                withdraw_hits.append(reason.value)

        return executor.run_task_unit(_GuildTask(), ctx), safety, withdraw_hits, bundle.ports.clock

    black_frames = [
        ("entry_clean", clean_frame),
        ("pre_withdraw_black", black_frame),
        ("exit_black", black_frame),
        ("recheck_black", black_frame),
        ("reload_probe_clean", clean_frame),
        ("post_reload_clean", clean_frame),
    ]

    # 第 1 次黑屏重载：跳过盲点撤退、免降级并安排 30s 后重试
    coro1, safety1, wd1, clock1 = _run_case(frames=black_frames, enter_ok=False)
    rep1 = await coro1
    assert wd1 == []
    assert rep1.withdraw_called is False
    assert rep1.exit_gate_fallback_used is False
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep1.outcome.persistent_schedule is False
    assert rep1.outcome.wake_at_ms == int(clock1.now_ms()) + 30_000
    assert "自动重载恢复" in rep1.outcome.wait_summary
    assert safety1.degradation.is_task_degraded("guild.order:recruit") is False
    assert any(t.detail == "black_screen_short_circuit_to_exit_gate" for t in rep1.stage_timings)
    assert any(
        t.detail == "hud_gate_recovered_black_screen_reload_retry" for t in rep1.stage_timings
    )

    # 第 2 次连续黑屏重载：仍在 2 次容忍预算内，同样免降级
    coro2, safety2, _, _ = _run_case(frames=black_frames, enter_ok=False)
    rep2 = await coro2
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert safety2.degradation.is_task_degraded("guild.order:recruit") is False

    # 中间正常成功一次：连续黑屏计数清零
    coro_ok, safety_ok, _, _ = _run_case(
        frames=[("entry_clean", clean_frame), ("wd_clean", clean_frame), ("exit_clean", clean_frame)],
        enter_ok=True,
    )
    rep_ok = await coro_ok
    assert rep_ok.outcome.status is TaskOutcomeStatus.COMPLETED
    assert safety_ok.degradation.is_task_degraded("guild.order:recruit") is False

    # 清零后再连撞 2 次仍免降级，第 3 次超限后触发正常本会话降级防止死循环
    for _ in range(2):
        coro_r, safety_r, _, _ = _run_case(frames=black_frames, enter_ok=False)
        rep_r = await coro_r
        assert rep_r.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
        assert safety_r.degradation.is_task_degraded("guild.order:recruit") is False

    coro3, safety3, _, _ = _run_case(frames=black_frames, enter_ok=False)
    rep3 = await coro3
    assert rep3.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep3.exit_gate_fallback_used is True
    assert safety3.degradation.is_task_degraded("guild.order:recruit") is True
    assert any(
        t.detail == "hud_gate_black_screen_retry_limit_exceeded" for t in rep3.stage_timings
    )


@pytest.mark.asyncio
async def test_executor_black_screen_after_clean_execute_preserves_daily_commit() -> None:
    """任务主体已完成并拿到正向当日耗尽证据，仅在退场瞬间遇小游戏黑屏且自动重载恢复（含重载后跨天海报）时，
    保留既有 COMPLETED(DAILY) 结果与日台账落盘，绝不误降级。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig
    from backend.vision.ports import OcrLine

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    black_frame = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    poster_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (42, 48, 62), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[
            ("entry_clean", clean_frame),
            ("pre_withdraw_black", black_frame),
            ("exit_black", black_frame),
            ("recheck_black", black_frame),
            ("reload_probe_poster", poster_frame),
            ("post_reload_poster", poster_frame),
            ("after_poster_clean", clean_frame),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register(
        "post_reload_poster",
        "cross_day_checkbox",
        [OcrLine("今日不再弹出", 0.96, (100, 70, 260, 100))],
    )

    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-black-after-execute",
        config=SafetyRuntimeConfig(
            max_black_screen_reloads=3,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )
    ctx = TaskExecutionContext.standalone(
        account_id=2,
        epoch="ep-black-after-execute",
        ports=bundle.ports,
        safety=safety,
    )
    committed: list[str] = []

    class _DailyTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="battle.trial:sweep",
            display_name="试炼副本免费扫荡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=True,
        )

        async def enter(
            self, task_ctx: TaskExecutionContext, *, session=None
        ) -> EntryVerificationResult:
            return EntryVerificationResult.ok("试炼副本")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="trial_sweep", before=1, after=0, delta=1),),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="trial_zero",
                    observed_text="剩余次数 0/3",
                    remaining=0,
                    verified_on_target=True,
                ),
                daily_commit_fn=lambda: committed.append("battle.trial:sweep"),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            return None

    rep = await TaskPipelineExecutor().run_task_unit(_DailyTask(), ctx)
    assert rep.exit_gate_fallback_used is False
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.DAILY
    assert committed == ["battle.trial:sweep"]
    assert safety.degradation.is_task_degraded("battle.trial:sweep") is False
    assert any(t.detail == "hud_gate_recovered_black_screen_reload" for t in rep.stage_timings)


@pytest.mark.asyncio
async def test_executor_exit_gate_zero_click_debounce_settle_does_not_degrade() -> None:
    """退场首帧恰逢短暂过渡动画、HudGate 零点击仅凭防抖复检即确认干净主界面时，不误记本会话任务降级。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    transition_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 102), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[
            ("entry_clean", clean_frame),
            ("withdraw_transition", transition_frame),
            ("exit_transition", transition_frame),
            ("debounce_recheck_clean", clean_frame),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    safety = SafetyRuntime(ports=bundle.ports, account_id=2, epoch="ep-zero-click-debounce")
    ctx = TaskExecutionContext.standalone(
        account_id=2,
        epoch="ep-zero-click-debounce",
        ports=bundle.ports,
        safety=safety,
    )
    committed: list[str] = []

    class _CleanTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.debounce:clean",
            display_name="过渡动画退场任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=True,
        )

        async def enter(
            self, task_ctx: TaskExecutionContext, *, session=None
        ) -> EntryVerificationResult:
            return EntryVerificationResult.ok("演示界面")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="demo_act", before=0, after=1, delta=1),),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="demo_cap",
                    observed_text="0/1",
                    remaining=0,
                    verified_on_target=True,
                ),
                daily_commit_fn=lambda: committed.append("demo.debounce:clean"),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            return None

    rep = await TaskPipelineExecutor().run_task_unit(_CleanTask(), ctx)
    assert rep.exit_gate_fallback_used is False
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.finish_scope is FinishScope.DAILY
    assert committed == ["demo.debounce:clean"]
    assert safety.degradation.is_task_degraded("demo.debounce:clean") is False
    assert any(t.detail == "hud_gate_zero_click_debounce_settled" for t in rep.stage_timings)


@pytest.mark.asyncio
async def test_executor_unknown_modal_reload_still_degrades_task() -> None:
    """反向守门：若任务真实遗留未知非黑屏卡死弹窗，靠 unknown_modal_reload 重载小程序兜底后仍必须降级该任务且禁止落盘日台账。"""
    from backend.engine.core.contracts import BaseAutonomousTask, TaskOutcomeStatus
    from backend.engine.core.executor import TaskPipelineExecutor
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    unknown_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (88, 72, 102), dtype=np.uint8)

    bundle = build_offline_platform_ports(
        frames=[
            ("entry_clean", clean_frame),
            ("withdraw_unknown", unknown_modal),
            ("exit_unknown_1", unknown_modal),
            ("exit_unknown_2", unknown_modal),
            ("reload_probe_clean", clean_frame),
            ("post_reload_clean", clean_frame),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    safety = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-unknown-modal-reload",
        config=SafetyRuntimeConfig(
            max_unknown_modal_reloads=1,
            black_screen_menu_settle_s=0.01,
            black_screen_reload_poll_s=0.01,
            black_screen_reload_wait_s=0.05,
            loading_poll_s=0.01,
            reconnect_jitter_ratio=0.0,
        ),
    )
    ctx = TaskExecutionContext.standalone(
        account_id=2,
        epoch="ep-unknown-modal-reload",
        ports=bundle.ports,
        safety=safety,
    )
    committed: list[str] = []

    class _LeakyUnknownTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.leaky:unknown",
            display_name="遗留未知弹窗任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=True,
        )

        async def enter(
            self, task_ctx: TaskExecutionContext, *, session=None
        ) -> EntryVerificationResult:
            return EntryVerificationResult.ok("未知面板")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="demo_act", before=0, after=1, delta=1),),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="demo_cap",
                    observed_text="0/1",
                    remaining=0,
                    verified_on_target=True,
                ),
                daily_commit_fn=lambda: committed.append("demo.leaky:unknown"),
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            return None

    rep = await TaskPipelineExecutor().run_task_unit(_LeakyUnknownTask(), ctx)
    assert rep.exit_gate_fallback_used is True
    assert rep.outcome.status is TaskOutcomeStatus.DEGRADED
    assert committed == []
    assert safety.degradation.is_task_degraded("demo.leaky:unknown") is True
    assert any(t.detail == "hud_gate_fallback_recovered_and_degraded" for t in rep.stage_timings)


# ---------------------------------------------------------------------------
# Slice 5: dry_run 零业务点击与 panel_group 同面板批处理隔离
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_executor_dry_run_and_panel_group_batch_vs_isolation() -> None:
    """dry_run 仅验真进场后撤退零业务点击；allow_panel_batch=True 合并进场逐个独立 judge；False 严格隔离单任务。"""
    from backend.engine.core.contracts import BaseAutonomousTask
    from backend.engine.core.executor import PanelBatchSession, TaskPipelineExecutor

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    dirty_frame = _synthesize_recoverable_modal_frame(store)

    class _CargoBerthTask(BaseAutonomousTask):
        def __init__(self, idx: int, log: list[str]) -> None:
            self.idx = idx
            self.log = log
            self.descriptor = TaskDescriptor(
                task_id=f"demo.cargo:berth_{idx}",
                display_name=f"贸易泊位 {idx}",
                role=TaskRole.CONSUMER,
                default_tier=PriorityTier.P1,
                demand_source="trade",
                establishes_reservation=True,
                panel_group="demo.cargo",
                leaves_clean_hud=True,
                preemptible=True,
            )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            self.log.append(f"enter:{self.descriptor.task_id}")
            return EntryVerificationResult.ok("贸易港口", panel_session=session)

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: PanelBatchSession | None = None,
        ) -> TaskExecutionDraft:
            self.log.append(f"execute:{self.descriptor.task_id}:peers={session.peer_task_ids if session else ()}")
            task_ctx.ports.input_driver.click(300, 900, label="business_load_crate")  # type: ignore[union-attr]
            peer_drafts: dict[str, TaskExecutionDraft] = {}
            if session is not None and session.allow_panel_batch:
                # 泊位 2 有真实装货进展；泊位 3 假阳性声称 made_progress=True 但无状态跃迁证据
                if "demo.cargo:berth_2" in session.peer_task_ids:
                    peer_drafts["demo.cargo:berth_2"] = TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=True,
                        action_evidences=(ActionEvidence(kind="crate_loaded", before=0, after=1, delta=1),),
                    )
                if "demo.cargo:berth_3" in session.peer_task_ids:
                    peer_drafts["demo.cargo:berth_3"] = TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=True,
                        action_evidences=(),  # 故意缺少状态跃迁证据
                    )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="crate_loaded", before=0, after=2, delta=2),),
                peer_drafts=peer_drafts,
            )

        async def withdraw(
            self,
            task_ctx: TaskExecutionContext,
            *,
            reason: WithdrawReason,
            session=None,
        ) -> None:
            self.log.append(f"withdraw:{reason.value}")

    # 1. dry_run=True -> 进场验真 + 撤退，绝不调用 execute（零业务点击）
    log_dry: list[str] = []
    bundle_dry = build_offline_platform_ports(
        frames=[clean_frame, dirty_frame, clean_frame, clean_frame]
    )
    ctx_dry = TaskExecutionContext.standalone(account_id=1, ports=bundle_dry.ports)
    b1_dry = _CargoBerthTask(1, log_dry)
    rep_dry = await TaskPipelineExecutor().run_task_unit(b1_dry, ctx_dry, dry_run=True)
    assert log_dry == ["enter:demo.cargo:berth_1", "withdraw:dry_run"]
    assert rep_dry.dry_run is True
    assert rep_dry.outcome.made_progress is False
    assert len(bundle_dry.raw_input.clicks) == 0

    # 2. allow_panel_batch=True -> 合并进场 1 次，泊位 1/2/3 逐个独立 judge
    log_batch: list[str] = []
    bundle_batch = build_offline_platform_ports(frames=[clean_frame])
    ctx_batch = TaskExecutionContext.standalone(account_id=1, ports=bundle_batch.ports)
    b1 = _CargoBerthTask(1, log_batch)
    b2 = _CargoBerthTask(2, log_batch)
    b3 = _CargoBerthTask(3, log_batch)
    rep_batch = await TaskPipelineExecutor().run_task_unit(
        b1,
        ctx_batch,
        allow_panel_batch=True,
        peer_units=(b2, b3),
    )
    assert rep_batch.outcome.made_progress is True
    assert set(rep_batch.outcome.peer_outcomes.keys()) == {
        "demo.cargo:berth_2",
        "demo.cargo:berth_3",
    }
    assert rep_batch.outcome.peer_outcomes["demo.cargo:berth_2"].made_progress is True
    # 泊位 3 缺少状态跃迁证据，独立 judge 驳回其 made_progress=True 而不影响泊位 1 和泊位 2
    assert rep_batch.outcome.peer_outcomes["demo.cargo:berth_3"].made_progress is False
    assert rep_batch.peer_reports["demo.cargo:berth_3"].evidence.judge_rejected_progress is True

    # 3. allow_panel_batch=False（单跑隔离模式）-> 即使传入 peer_units 也严格只运行主任务
    log_iso: list[str] = []
    bundle_iso = build_offline_platform_ports(frames=[clean_frame])
    ctx_iso = TaskExecutionContext.standalone(account_id=1, ports=bundle_iso.ports)
    rep_iso = await TaskPipelineExecutor().run_task_unit(
        _CargoBerthTask(1, log_iso),
        ctx_iso,
        allow_panel_batch=False,
        peer_units=(_CargoBerthTask(2, log_iso),),
    )
    assert rep_iso.outcome.peer_outcomes == {}
    assert rep_iso.peer_reports == {}
    assert log_iso == ["enter:demo.cargo:berth_1", "execute:demo.cargo:berth_1:peers=()"]
    assert rep_iso.to_dict()["taskId"] == "demo.cargo:berth_1"


# ---------------------------------------------------------------------------
# Slice 6: 薄宿主注册表、LegacyModuleTaskAdapter 兼容桥与顶层导出
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registry_enforces_native_task_units_and_rejects_legacy_modules() -> None:
    """ModuleRegistry 支持原生薄宿主 task_units()、单任务直接注册、panel_group 索引，并启动期硬拒绝旧形态未实现契约模块。"""
    import backend.engine.core as core_pkg
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.core import (
        AutonomousTaskUnit,
        BaseAutonomousTask,
        BaseGameplayModule,
        ModuleDescriptor,
        ModuleRegistry,
        TaskOutcomeStatus,
        TaskPipelineExecutor,
    )

    assert hasattr(core_pkg, "TaskExecutionContext")
    assert hasattr(core_pkg, "ExecutionTuningConfig")
    assert hasattr(core_pkg, "TaskPipelineExecutor")
    assert hasattr(core_pkg, "FactScope")
    assert not hasattr(core_pkg, "LegacyModuleTaskAdapter")
    assert not hasattr(core_pkg, "CANONICAL_TASK_REGISTRY")
    assert not hasattr(core_pkg, "is_canonical_task_enabled")
    assert not hasattr(core_pkg, "evaluate_canonical_task_eligibility")

    # 1. 薄宿主模块仅声明 descriptor + units + build_card
    class _NativeUnit(BaseAutonomousTask):
        def __init__(self, tid: str, panel_group: str = "") -> None:
            self.descriptor = TaskDescriptor(
                task_id=tid,
                display_name=f"原生任务 {tid}",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                panel_group=panel_group,
                leaves_clean_hud=False,
            )

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="counter_delta", before=0, after=1, delta=1),),
            )

    class _ThinHostModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.thin", target_card="建筑", capability_id="")

        def __init__(self) -> None:
            self.units = (
                _NativeUnit("demo.thin:a", panel_group="demo.panel"),
                _NativeUnit("demo.thin:b", panel_group="demo.panel"),
            )

    reg = ModuleRegistry([_ThinHostModule()])
    unit_a = reg.get_task_unit("demo.thin:a")
    assert isinstance(unit_a, AutonomousTaskUnit)
    assert len(reg.task_units_for_module("demo.thin")) == 2
    assert [u.descriptor.task_id for u in reg.task_units_for_panel_group("demo.panel")] == [
        "demo.thin:a",
        "demo.thin:b",
    ]

    # 跨模块重复使用同一 panel_group 必须拒绝
    class _ConflictingHost(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.other", target_card="建筑", capability_id="")
        units = (_NativeUnit("demo.other:c", panel_group="demo.panel"),)

    with pytest.raises(ValueError, match="panel_group"):
        reg.register(_ConflictingHost())

    # 2. 单任务独立注册并运行
    solo_unit = _NativeUnit("demo.solo:run")
    reg.register_task_unit(solo_unit)
    assert reg.get_task_unit("demo.solo:run") is solo_unit
    rep_solo = await TaskPipelineExecutor().run_task_unit(
        solo_unit,
        TaskExecutionContext.standalone(account_id=1),
    )
    assert rep_solo.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_solo.outcome.made_progress is True

    # 3. 全部已注册玩法模块 42/42 任务均已升级为原生 AutonomousTaskUnit，0 个旧适配器
    default_reg = build_default_module_registry()
    assert len(default_reg) == 33
    all_units = default_reg.all_task_units()
    assert len(all_units) == 42
    assert all(isinstance(u, AutonomousTaskUnit) for u in all_units)
    expected_all_native = {
        "island.basic:calibration",
        "island.building:collector",
        "island.building:facility_bubbles",
        "island.floater:scan",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
        "island.farm:replant",
        "island.factory:produce",
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
        "guild.order:recruit",
        "island.resident:deliver",
        "activity.weekOrder:deliver",
        "island.museum:explore",
        "island.equip:forge",
        "island.pet.breed:breed",
        "island.homeland:workshop",
        "hero.growth:star_up",
        "hero.recruit:free",
        "hero.recruit:paid",
        "antique.recruit:free",
        "antique.recruit:paid",
        "antique.core:cultivate",
        "world.radar",
        "world.treasureLoot:loot",
        "world.treasureLoot:repair",
        "cityWar.core:battle",
        "cityWar.core:prewar_repair",
        "battle.arena:sweep",
        "battle.league:hangup_reward",
        "battle.league:challenge",
        "battle.trial:sweep",
        "battle.trial.adSweep:claim",
        "battle.stage.adAfk:claim",
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
        "welfare.adShop:claim",
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
    }
    native_ids = {u.descriptor.task_id for u in all_units}
    assert native_ids == expected_all_native
    assert len(native_ids) == 42

    # 4. 启动期硬校验：旧形态仅声明 tasks + execute_task 但未实现原生 task_units() 的模块必须立即拒注册
    class _LegacyMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.legacy", target_card="建筑", capability_id="")
        tasks = (
            TaskDescriptor(
                task_id="demo.legacy:work",
                display_name="旧模块任务",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
            ),
        )

        async def execute_task(self, task_id: str, ctx) -> core_pkg.TaskExecutionOutcome:
            return core_pkg.TaskExecutionOutcome.completed(made_progress=True)

    with pytest.raises(TypeError, match="AutonomousTaskUnit"):
        ModuleRegistry([_LegacyMod()])


@pytest.mark.asyncio
async def test_executor_edge_cases_implicit_daily_scope_and_pause_or_disable_withdraw_reason() -> None:
    """覆盖关键边界：描述符默认 DAILY 漏传 scope 仍受第一档拦截、TASK_PAUSED/CONFIG_DISABLED 撤退原因透传、独立上下文内存代理写入。"""
    from backend.engine.core import (
        BaseAutonomousTask,
        TaskOutcomeStatus,
        TaskPipelineExecutor,
    )

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    dirty_frame = _synthesize_recoverable_modal_frame(store)

    # 1. 描述符声明 finish_scope=DAILY，即使 draft.finish_scope=None 也绝不能绕过第一档正向耗尽证据校验
    bundle1 = build_offline_platform_ports(frames=[clean_frame])
    ctx1 = TaskExecutionContext.standalone(account_id=1, ports=bundle1.ports, now_ms=10_000)
    proxy = ctx1.for_module("demo.edge")
    await proxy.update_daily_state({"checked": True})
    await proxy.update_cooldowns({"nextDueAt": 20_000})
    assert proxy.get_daily_state() == {"checked": True}
    assert proxy.is_cooldown_ready("nextDueAt", now_ms=15_000) == (False, 20_000)

    class _ImplicitDailyTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.edge:implicit_daily",
            display_name="隐式当日任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.DAILY,
            leaves_clean_hud=True,
        )

        async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
            return EntryVerificationResult.ok("目标面板")

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            # 故意不传 finish_scope 与 daily_exhaustion
            return TaskExecutionDraft.completed()

    rep1 = await TaskPipelineExecutor().run_task_unit(_ImplicitDailyTask(), ctx1)
    assert rep1.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep1.evidence.judge_rejected_daily is True

    # 2. 单任务暂停 / 配置热关闭透传精确 WithdrawReason 并执行幂等撤退
    for expected_reason in (WithdrawReason.TASK_PAUSED, WithdrawReason.CONFIG_DISABLED):
        seen_reasons: list[WithdrawReason] = []
        bundle2 = build_offline_platform_ports(
            frames=[clean_frame, dirty_frame, clean_frame, clean_frame]
        )
        ctx2 = TaskExecutionContext.standalone(account_id=1, ports=bundle2.ports)

        class _PreemptReasonTask(BaseAutonomousTask):
            descriptor = TaskDescriptor(
                task_id=f"demo.edge:{expected_reason.value}",
                display_name="撤退原因透传测试",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                leaves_clean_hud=True,
                preemptible=True,
            )

            def __init__(self, reason_sink: list[WithdrawReason]) -> None:
                self._reason_sink = reason_sink

            async def enter(self, task_ctx: TaskExecutionContext, *, session=None) -> EntryVerificationResult:
                return EntryVerificationResult.ok("子界面")

            async def execute(
                self,
                task_ctx: TaskExecutionContext,
                *,
                entry: EntryVerificationResult,
                session=None,
            ) -> TaskExecutionDraft:
                return TaskExecutionDraft.preempted()

            async def withdraw(
                self,
                task_ctx: TaskExecutionContext,
                *,
                reason: WithdrawReason,
                session=None,
            ) -> None:
                self._reason_sink.append(reason)

        executor = TaskPipelineExecutor(preempt_reason_fn=lambda _c, r=expected_reason: r)
        rep2 = await executor.run_task_unit(_PreemptReasonTask(seen_reasons), ctx2)
        assert seen_reasons == [expected_reason]
        assert rep2.withdraw_reason is expected_reason
        assert rep2.outcome.status is TaskOutcomeStatus.PREEMPTED


@pytest.mark.asyncio
async def test_daily_commit_fn_deferred_until_exit_gate_passes_and_zero_pollution_on_degrade_or_interrupt() -> None:
    """PR #115 Spec-1 回归：daily_commit_fn 严禁早于 withdraw+exit_gate 落盘。

    - Stage 5 判 DAILY 但 Stage 6 exit_gate 兜底收敛改判 DEGRADED -> 主与兄弟 daily_commit_fn 均绝不调用；
    - Stage 6 exit_gate 失败熔断 -> daily_commit_fn 绝不调用；
    - Stage 6 withdraw 期间发生硬中断 -> daily_commit_fn 绝不调用；
    - 正常 withdraw + exit_gate 通过 -> daily_commit_fn 在 exit_gate 之后落盘。
    """
    from backend.engine.core import (
        BaseAutonomousTask,
        DailyExhaustionEvidence,
        TaskOutcomeStatus,
        TaskPipelineExecutor,
    )
    from backend.engine.safety_runtime import CircuitBreakerTrippedError
    from backend.vision.ports import OperationInterruptedError

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)
    recoverable_dirty = _synthesize_recoverable_modal_frame(store)
    unrecoverable_dirty = np.full((REF_WIN_H, REF_WIN_W, 3), 30, dtype=np.uint8)

    def _make_daily_pair(
        *,
        commits: list[str],
        stage_log: list[str],
        interrupt_in_withdraw: bool = False,
    ) -> tuple[BaseAutonomousTask, BaseAutonomousTask]:
        class _PeerDailyTask(BaseAutonomousTask):
            descriptor = TaskDescriptor(
                task_id="demo.daily:peer",
                display_name="兄弟当日任务",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                finish_scope=FinishScope.DAILY,
                leaves_clean_hud=True,
                panel_group="demo.daily_group",
            )

        class _PrimaryDailyTask(BaseAutonomousTask):
            descriptor = TaskDescriptor(
                task_id="demo.daily:primary",
                display_name="主当日任务",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                finish_scope=FinishScope.DAILY,
                leaves_clean_hud=True,
                panel_group="demo.daily_group",
            )

            async def enter(
                self, task_ctx: TaskExecutionContext, *, session=None
            ) -> EntryVerificationResult:
                return EntryVerificationResult.ok("当日面板")

            async def execute(
                self,
                task_ctx: TaskExecutionContext,
                *,
                entry: EntryVerificationResult,
                session=None,
            ) -> TaskExecutionDraft:
                def _commit_primary() -> None:
                    stage_log.append("commit:primary")
                    commits.append("primary")

                def _commit_peer() -> None:
                    stage_log.append("commit:peer")
                    commits.append("peer")

                peer_draft = TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="peer_daily_zero",
                        observed_text="剩余次数 0/3",
                        remaining=0,
                        verified_on_target=True,
                    ),
                    daily_commit_fn=_commit_peer,
                )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="primary_daily_zero",
                        observed_text="剩余次数 0/3",
                        remaining=0,
                        verified_on_target=True,
                    ),
                    daily_commit_fn=_commit_primary,
                    peer_drafts={"demo.daily:peer": peer_draft},
                )

            async def withdraw(
                self,
                task_ctx: TaskExecutionContext,
                *,
                reason: WithdrawReason,
                session=None,
            ) -> None:
                stage_log.append("withdraw")
                if interrupt_in_withdraw:
                    raise OperationInterruptedError("human_mouse", signal_kind="human_mouse")

        return _PrimaryDailyTask(), _PeerDailyTask()

    # 1. Stage 6 exit_gate 兜底收敛后改判 DEGRADED -> 当日台账零污染
    commits_deg: list[str] = []
    stages_deg: list[str] = []
    primary1, peer1 = _make_daily_pair(commits=commits_deg, stage_log=stages_deg)
    # 帧序列：entry_gate(clean) -> withdraw首帧(dirty) -> exit_gate(dirty) -> HudGate兜底点一次后(clean)
    bundle1 = build_offline_platform_ports(
        frames=[clean_frame, recoverable_dirty, recoverable_dirty, clean_frame],
        template_store=store,
        repeat_last=True,
    )
    ctx1 = TaskExecutionContext.standalone(account_id=1, ports=bundle1.ports)
    rep1 = await TaskPipelineExecutor().run_task_unit(
        primary1,
        ctx1,
        allow_panel_batch=True,
        peer_units=(peer1,),
        stage_observer=stages_deg.append,
    )
    assert rep1.exit_gate_fallback_used is True
    assert rep1.outcome.status is TaskOutcomeStatus.DEGRADED
    assert rep1.outcome.finish_scope is None
    assert commits_deg == []

    # 2. Stage 6 exit_gate 兜底失败触发熔断 -> 当日台账零污染
    commits_cb: list[str] = []
    stages_cb: list[str] = []
    primary2, peer2 = _make_daily_pair(commits=commits_cb, stage_log=stages_cb)
    bundle2 = build_offline_platform_ports(
        frames=[clean_frame, unrecoverable_dirty, unrecoverable_dirty],
        template_store=store,
        repeat_last=True,
    )
    ctx2 = TaskExecutionContext.standalone(account_id=1, ports=bundle2.ports)
    with pytest.raises(CircuitBreakerTrippedError):
        await TaskPipelineExecutor().run_task_unit(
            primary2,
            ctx2,
            allow_panel_batch=True,
            peer_units=(peer2,),
            stage_observer=stages_cb.append,
        )
    assert commits_cb == []

    # 3. Stage 6 withdraw 期间硬中断 -> 当日台账零污染
    commits_int: list[str] = []
    stages_int: list[str] = []
    primary3, peer3 = _make_daily_pair(
        commits=commits_int, stage_log=stages_int, interrupt_in_withdraw=True
    )
    bundle3 = build_offline_platform_ports(
        frames=[clean_frame, recoverable_dirty],
        template_store=store,
        repeat_last=True,
    )
    ctx3 = TaskExecutionContext.standalone(account_id=1, ports=bundle3.ports)
    with pytest.raises(OperationInterruptedError):
        await TaskPipelineExecutor().run_task_unit(
            primary3,
            ctx3,
            allow_panel_batch=True,
            peer_units=(peer3,),
            stage_observer=stages_int.append,
        )
    assert commits_int == []

    # 4. 正常 withdraw + exit_gate 干净通过 -> daily_commit_fn 在 exit_gate 之后落盘
    commits_ok: list[str] = []
    stages_ok: list[str] = []
    primary4, peer4 = _make_daily_pair(commits=commits_ok, stage_log=stages_ok)
    bundle4 = build_offline_platform_ports(
        frames=[clean_frame, recoverable_dirty, clean_frame],
        template_store=store,
        repeat_last=True,
    )
    ctx4 = TaskExecutionContext.standalone(account_id=1, ports=bundle4.ports)
    rep4 = await TaskPipelineExecutor().run_task_unit(
        primary4,
        ctx4,
        allow_panel_batch=True,
        peer_units=(peer4,),
        stage_observer=stages_ok.append,
    )
    assert rep4.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep4.outcome.finish_scope is FinishScope.DAILY
    assert commits_ok == ["primary", "peer"]
    assert stages_ok.index("exit_gate") < stages_ok.index("commit:primary")
    assert stages_ok.index("exit_gate") < stages_ok.index("commit:peer")


@pytest.mark.asyncio
async def test_executor_preflight_blocks_missing_hard_required_facts_zero_capture_zero_click() -> None:
    """PR #115 Spec-5 回归：Stage 1 preflight 必须在零截帧零点击前提下校验 requires_facts 硬前置事实。

    - 缺失非内置硬前置事实 -> Stage 1 直接返回 WAITING_RESOURCE 阻塞报告，0 截帧 0 点击；
    - 缺失内置自动补齐硬前置事实且 auto_fulfill_builtin_facts=False -> 同样在 Stage 1 零截帧拦截；
    - 缺失内置硬前置事实且 auto_fulfill_builtin_facts=True -> 放行至 Stage 2 复用干净 HUD 帧补齐；
    - 缺失软前置事实 (hard=False) -> 不拦截，正常执行；
    - 注入硬前置事实后 -> Stage 1 通过并正常执行。
    """
    from backend.engine.core import (
        BaseAutonomousTask,
        TaskOutcomeStatus,
        TaskPipelineExecutor,
    )
    from backend.engine.assembly import build_default_fact_store
    from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FactStore
    from backend.vision.ports import OcrLine

    store = VisionTemplateStore()
    clean_frame = _synthesize_clean_hud_frame(store)

    class _ExternalFactTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.preflight:external",
            display_name="依赖外部硬前置任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            requires_facts=(
                FactRequirement(fact_key="demo:external_snapshot", hard=True),
                FactRequirement(fact_key="demo:optional_hint", hard=False),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(verified_noop=True)

    # 1. 缺外部硬前置事实 -> Stage 1 零截帧零点击拦截
    stages_1: list[str] = []
    bundle1 = build_offline_platform_ports(frames=[clean_frame], template_store=store)
    fs1 = FactStore()
    ctx1 = TaskExecutionContext.standalone(
        account_id=1, ports=bundle1.ports, fact_store=fs1
    )
    rep1 = await TaskPipelineExecutor().run_task_unit(
        _ExternalFactTask(), ctx1, stage_observer=stages_1.append
    )
    assert stages_1 == ["preflight"]
    assert bundle1.window.capture_count == 0
    assert len(bundle1.raw_input.clicks) == 0
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_FACT
    assert "demo:external_snapshot" in rep1.outcome.wait_summary
    assert rep1.stage_timings[-1].stage == "preflight"
    assert rep1.stage_timings[-1].status == "blocked"

    # 2. 注入硬前置事实（软前置依然缺失）-> Stage 1 通过并正常执行
    fs1.set_fact("demo:external_snapshot", {"ready": True}, scope=FactScope.WAVE)
    stages_2: list[str] = []
    rep2 = await TaskPipelineExecutor().run_task_unit(
        _ExternalFactTask(), ctx1, stage_observer=stages_2.append
    )
    assert "execute" in stages_2
    assert rep2.outcome.status is TaskOutcomeStatus.COMPLETED

    # 3. 缺内置硬前置事实 + auto_fulfill_builtin_facts=False -> Stage 1 零截帧拦截
    class _BuiltinFactTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.preflight:builtin",
            display_name="依赖内置HUD硬前置任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            requires_facts=(
                FactRequirement(fact_key=FACT_HUD_BASIC_MATERIALS, hard=True),
            ),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session=None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(verified_noop=True)

    bundle3 = build_offline_platform_ports(frames=[clean_frame], template_store=store)
    bundle3.ocr._resolver = lambda _r, _f, roi_name, _b: (
        [OcrLine("木材 100/500", 0.99)] if roi_name == "basic_materials_bar" else []
    )
    fs3 = build_default_fact_store()
    ctx3 = TaskExecutionContext.standalone(
        account_id=1, ports=bundle3.ports, fact_store=fs3
    )
    stages_3: list[str] = []
    rep3 = await TaskPipelineExecutor().run_task_unit(
        _BuiltinFactTask(),
        ctx3,
        auto_fulfill_builtin_facts=False,
        stage_observer=stages_3.append,
    )
    assert stages_3 == ["preflight"]
    assert bundle3.window.capture_count == 0
    assert rep3.outcome.status is TaskOutcomeStatus.WAITING_FACT
    assert FACT_HUD_BASIC_MATERIALS in rep3.outcome.wait_summary

    # 4. auto_fulfill_builtin_facts=True -> 放行至 Stage 2 自动补齐内置事实并执行成功
    stages_4: list[str] = []
    rep4 = await TaskPipelineExecutor().run_task_unit(
        _BuiltinFactTask(),
        ctx3,
        auto_fulfill_builtin_facts=True,
        stage_observer=stages_4.append,
    )
    assert "execute" in stages_4
    assert rep4.outcome.status is TaskOutcomeStatus.COMPLETED
    assert fs3.get_value(FACT_HUD_BASIC_MATERIALS) is not None
