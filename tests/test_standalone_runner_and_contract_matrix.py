"""单任务独立运行器、跨进程单窗口互斥锁与强制 6 项离线契约测试矩阵（#110）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.engine.runtime.window_mutex import (
    FakeWindowLockProbe,
    FileWindowLockProbe,
    WindowOccupancyConflictError,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore


# ---------------------------------------------------------------------------
# 切片 1：跨进程单窗口互斥锁与 RealExecutionEngine 双向挂接
# ---------------------------------------------------------------------------


def test_file_window_lock_probe_exclusive_acquire_release_and_sqlite_detection(
    tmp_path: Path,
) -> None:
    """FileWindowLockProbe 通过 fcntl.flock 强互斥，释放后可再次获取；并可探测 SQLite 活跃 wechat_vision 会话。"""
    lock_path = tmp_path / ".wechat_vision_window.lock"
    probe_a = FileWindowLockProbe(lock_path=lock_path)
    probe_b = FileWindowLockProbe(lock_path=lock_path)

    status_idle = probe_a.probe()
    assert status_idle.occupied is False

    handle = probe_a.acquire(owner="real_engine:account:1", metadata={"accountId": 1})
    try:
        status_busy = probe_b.probe()
        assert status_busy.occupied is True
        assert status_busy.source == "flock"
        assert "real_engine:account:1" in status_busy.owner

        with pytest.raises(WindowOccupancyConflictError) as exc_info:
            probe_b.acquire(owner="cli:run-task:island.farm:replant")
        assert exc_info.value.source == "flock"
        assert "real_engine:account:1" in str(exc_info.value)
    finally:
        handle.release()

    # 释放后第二个持有者应可立即获取
    assert probe_b.probe().occupied is False
    with probe_b.acquire(owner="cli:run-task:island.farm:replant") as h2:
        assert h2.released is False
        assert probe_a.probe().occupied is True
    assert probe_a.probe().occupied is False

    # SQLite 活跃 wechat_vision 会话探测（即便无 flock 锁也能拦截）
    db_path = tmp_path / "console.db"
    store = StateStore(db_path)
    assets = load_static_asset_bundle()
    acc = store.create_account(
        nickname="海岛大副",
        channel="微信",
        server_name="碧波1区",
        server_no="S1",
        account_code="acc-mutex-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=assets.clone_default_desired_config(),
        default_card_prefs=assets.default_card_preferences(),
    )
    store.begin_account_start(int(acc["id"]))

    db_probe = FileWindowLockProbe(lock_path=tmp_path / "other.lock", db_path=db_path)
    db_status = db_probe.probe()
    assert db_status.occupied is True
    assert db_status.source == "sqlite"
    assert db_status.account_id == int(acc["id"])
    assert db_status.account_nickname == "海岛大副"

    with pytest.raises(WindowOccupancyConflictError) as db_exc:
        db_probe.acquire(owner="cli:run-task:island.farm:replant")
    assert db_exc.value.source == "sqlite"
    assert db_exc.value.conflicting_account_id == int(acc["id"])


def test_real_execution_engine_acquires_and_releases_window_mutex(tmp_path: Path) -> None:
    """RealExecutionEngine 启动托管时获取跨进程单窗口互斥锁，停止托管时释放；外部已占锁时拒绝启动。"""
    db_path = tmp_path / "engine_mutex.db"
    store = StateStore(db_path)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    acc = store.create_account(
        nickname="主控角色",
        channel="微信",
        server_name="一区",
        server_no="1",
        account_code="real-mutex-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    account_id = int(acc["id"])
    sink = EngineSink(store)

    # 1. 外部 FakeWindowLockProbe 已被占用 -> RealExecutionEngine.start 立即抛出 WindowOccupancyConflictError
    busy_probe = FakeWindowLockProbe(
        occupied=True,
        owner="cli:run-task:island.cargo:berth_1",
        pid=43210,
        reason="命令行单任务调试正在占用窗口",
    )
    engine_blocked = RealExecutionEngine(
        sink,
        auto_bind_platform_ports=False,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0),
        window_lock_probe=busy_probe,
    )
    with pytest.raises(WindowOccupancyConflictError):
        asyncio.run(engine_blocked.start(account_id, cfg, config_revision=1))
    assert engine_blocked.get_run_status(account_id) is None

    # 2. 空闲探针 -> start 持锁，stop 释放锁
    free_probe = FakeWindowLockProbe(occupied=False)
    engine = RealExecutionEngine(
        sink,
        auto_bind_platform_ports=False,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0),
        window_lock_probe=free_probe,
    )

    async def _lifecycle() -> None:
        await engine.start(account_id, cfg, config_revision=1)
        assert free_probe.probe().occupied is True
        assert f"account:{account_id}" in free_probe.probe().owner
        await engine.stop(account_id)
        assert free_probe.probe().occupied is False

    asyncio.run(_lifecycle())


# ---------------------------------------------------------------------------
# 切片 2：StandaloneTaskRunner（单任务隔离、显式注入、最小依赖闭包、no_deps、dry_run）
# ---------------------------------------------------------------------------


def _make_clean_hud_frame(store: Any) -> Any:
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        anchor = store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
    return frame


def test_standalone_runner_panel_group_isolation_and_injections() -> None:
    """单任务独立运行器严格禁用同面板批处理（不触碰兄弟任务），并支持注入库存/需求/前置事实。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactRequirement,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    observed: dict[str, Any] = {"peer_executed": False, "session": None}

    class _BerthTask(BaseAutonomousTask):
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self.descriptor = TaskDescriptor(
                task_id=f"demo.port:berth_{idx}",
                display_name=f"测试泊位 {idx}",
                role=TaskRole.CONSUMER,
                default_tier=PriorityTier.P1,
                demand_source="trade",
                panel_group="demo.port",
                requires_facts=(FactRequirement("demo.port:manifest", hard=True),),
                leaves_clean_hud=True,
                preemptible=True,
            )

        async def enter(self, ctx: TaskExecutionContext, *, session: Any = None) -> EntryVerificationResult:
            observed["session"] = session
            observed["active_peers"] = ctx.active_panel_peers
            assert ctx.ports is not None
            ctx.ports.input_driver.click(300, 600)
            return EntryVerificationResult.ok(target_name=f"port_berth_{self._idx}")

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            if self._idx != 1:
                observed["peer_executed"] = True
            observed["injected_fact"] = ctx.fact_store.get_value("demo.port:manifest")
            observed["injected_stock"] = dict(ctx.ledger.stock)
            observed["active_requests"] = [
                (r.source_id, dict(r.demands)) for r in ctx.demand_table.active_rows()
            ]
            assert ctx.ports is not None
            ctx.ports.input_driver.click(420, 800)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="crate_loaded", before=0, after=1, delta=1),
                ),
            )

        async def withdraw(
            self, ctx: TaskExecutionContext, *, reason: WithdrawReason, session: Any = None
        ) -> None:
            _ = (ctx, reason, session)

    class _PortModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="demo.port",
            target_card="贸易港口",
            demand_source="trade",
        )

        def __init__(self) -> None:
            self._units = (_BerthTask(1), _BerthTask(2))

        def task_units(self) -> tuple[Any, ...]:
            return self._units

    store = VisionTemplateStore()
    clean = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(frames=[("clean", clean)], template_store=store)
    reg = ModuleRegistry([_PortModule()])
    ctx = TaskExecutionContext.standalone(ports=bundle.ports)

    runner = StandaloneTaskRunner(registry=reg)
    report = asyncio.run(
        runner.run_task(
            "demo.port:berth_1",
            ctx,
            inject_stock={"木板": 15},
            inject_demands={"demo.port:berth_1": {"木板": 4}},
            inject_facts={"demo.port:manifest": {"slots": 3}},
        )
    )

    assert report.ok is True
    assert report.task_id == "demo.port:berth_1"
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.made_progress is True
    assert report.pipeline_report.peer_reports == {}
    assert observed["peer_executed"] is False
    assert observed["active_peers"] == ()
    assert observed["session"] is not None
    assert observed["session"].allow_panel_batch is False
    assert observed["session"].peer_task_ids == ()
    assert observed["injected_fact"] == {"slots": 3}
    assert observed["injected_stock"]["木板"] == 15
    assert ("demo.port:berth_1", {"木板": 4}) in observed["active_requests"]
    assert report.action_audit.click_count >= 2
    assert report.action_audit.business_click_count == 1
    assert report.auto_ran_dependencies == ()


def test_standalone_runner_minimal_dependency_closure_no_deps_and_cycle_guard() -> None:
    """缺硬前置时默认按最小依赖闭包自动补跑（含内置零点击提供者），--no-deps 精准拒跑，循环依赖安全阻断。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactProvision,
        FactRequirement,
        FactScope,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    run_log: list[str] = []

    class _ProviderTask(BaseAutonomousTask):
        def __init__(
            self,
            task_id: str,
            *,
            requires: tuple[FactRequirement, ...] = (),
            provides: tuple[FactProvision, ...] = (),
            role: TaskRole = TaskRole.STANDALONE,
        ) -> None:
            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=role,
                default_tier=None if role is TaskRole.BOOTSTRAP else PriorityTier.P2,
                requires_facts=requires,
                provides_facts=provides,
                leaves_clean_hud=False,
            )

        async def execute(
            self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            run_log.append(self.descriptor.task_id)
            for prov in self.descriptor.provides_facts:
                ctx.fact_store.set_fact(
                    prov.fact_key,
                    {"from": self.descriptor.task_id},
                    scope=prov.scope,
                    producer_task_id=self.descriptor.task_id,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="fact_produced", before=0, after=1, delta=1),),
            )

    class _DemoDepModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="demo.dep",
            target_card="资源",
        )

        def __init__(self) -> None:
            self._units = (
                _ProviderTask(
                    "demo.dep:a",
                    requires=(FactRequirement(FACT_HUD_TOP_BAR, hard=True),),
                    provides=(FactProvision("demo.fact:a", FactScope.WAVE),),
                    role=TaskRole.BOOTSTRAP,
                ),
                _ProviderTask(
                    "demo.dep:b",
                    requires=(FactRequirement("demo.fact:a", hard=True),),
                    provides=(FactProvision("demo.fact:b", FactScope.WAVE),),
                    role=TaskRole.STANDALONE,
                ),
                _ProviderTask(
                    "demo.dep:target",
                    requires=(FactRequirement("demo.fact:b", hard=True),),
                    role=TaskRole.STANDALONE,
                ),
                _ProviderTask(
                    "demo.dep:unrelated",
                    provides=(FactProvision("demo.fact:unrelated", FactScope.WAVE),),
                    role=TaskRole.STANDALONE,
                ),
            )

        def task_units(self) -> tuple[Any, ...]:
            return self._units

    from backend.engine.modules.island.hud_facts import HudBaselineFactProvider

    store = VisionTemplateStore()
    clean = _make_clean_hud_frame(store)
    reg = ModuleRegistry([_DemoDepModule()])
    runner = StandaloneTaskRunner(
        registry=reg,
        fact_providers=(HudBaselineFactProvider(),),
    )

    # 1. --no-deps 模式下严格零补跑并返回精准缺失诊断
    bundle_no_deps = build_offline_platform_ports(frames=[("clean", clean)], template_store=store)
    ctx_no_deps = TaskExecutionContext.standalone(ports=bundle_no_deps.ports)
    rep_no_deps = asyncio.run(runner.run_task("demo.dep:target", ctx_no_deps, no_deps=True))
    assert rep_no_deps.ok is False
    assert rep_no_deps.missing_dependencies is not None
    assert "demo.fact:b" in rep_no_deps.missing_dependencies.missing_hard_facts
    assert rep_no_deps.missing_dependencies.no_deps_mode is True
    assert run_log == []
    assert len(bundle_no_deps.raw_input.clicks) == 0

    # 2. 默认模式：自动补跑内置 hud_baseline -> demo.dep:a -> demo.dep:b -> demo.dep:target，不碰 unrelated
    bundle_auto = build_offline_platform_ports(frames=[("clean", clean)], template_store=store)
    bundle_auto.ocr.register("clean", "top_bar", ["金币 1000", "电力 50"])
    ctx_auto = TaskExecutionContext.standalone(ports=bundle_auto.ports)
    rep_auto = asyncio.run(runner.run_task("demo.dep:target", ctx_auto, no_deps=False))
    assert rep_auto.ok is True
    assert run_log == ["demo.dep:a", "demo.dep:b", "demo.dep:target"]
    assert "demo.dep:unrelated" not in run_log
    assert "demo.dep:a" in rep_auto.auto_ran_dependencies
    assert "demo.dep:b" in rep_auto.auto_ran_dependencies
    assert FACT_HUD_TOP_BAR in rep_auto.satisfied_builtin_facts

    # 3. 循环依赖保护（x <-> y）
    class _CycleModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.cyc", target_card="资源")

        def __init__(self) -> None:
            self._units = (
                _ProviderTask(
                    "demo.cyc:x",
                    requires=(FactRequirement("demo.cyc:fy", hard=True),),
                    provides=(FactProvision("demo.cyc:fx", FactScope.WAVE),),
                ),
                _ProviderTask(
                    "demo.cyc:y",
                    requires=(FactRequirement("demo.cyc:fx", hard=True),),
                    provides=(FactProvision("demo.cyc:fy", FactScope.WAVE),),
                ),
            )

        def task_units(self) -> tuple[Any, ...]:
            return self._units

    cyc_runner = StandaloneTaskRunner(registry=ModuleRegistry([_CycleModule()]))
    bundle_cyc = build_offline_platform_ports(frames=[("clean", clean)], template_store=store)
    rep_cyc = asyncio.run(
        cyc_runner.run_task("demo.cyc:x", TaskExecutionContext.standalone(ports=bundle_cyc.ports))
    )
    assert rep_cyc.ok is False
    assert rep_cyc.missing_dependencies is not None
    assert len(rep_cyc.missing_dependencies.cycle_detected) >= 2


def test_standalone_runner_dry_run_verifies_entry_withdraws_with_zero_business_clicks() -> None:
    """dry_run=True 执行 enter 正交验真并走 withdraw(DRY_RUN)，跳过 execute 且业务点击数为 0。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    events: list[str] = []

    class _DryTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.dry:inspect",
            display_name="干跑验真",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(self, ctx: TaskExecutionContext, *, session: Any = None) -> EntryVerificationResult:
            _ = session
            events.append("enter")
            assert ctx.ports is not None
            ctx.ports.input_driver.click(300, 500)
            return EntryVerificationResult.ok(target_name="dry_panel", matched_anchors=("panel_title",))

        async def execute(
            self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            events.append("execute")
            raise AssertionError("dry_run 严禁进入 execute")

        async def withdraw(
            self, ctx: TaskExecutionContext, *, reason: WithdrawReason, session: Any = None
        ) -> None:
            _ = session
            events.append(f"withdraw:{reason.value}")
            assert ctx.ports is not None
            ctx.ports.input_driver.click(60, 1520)

    class _DryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.dry", target_card="建筑")

        def task_units(self) -> tuple[Any, ...]:
            return (_DryTask(),)

    store = VisionTemplateStore()
    clean = _make_clean_hud_frame(store)
    panel = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 40, 60), dtype=np.uint8)
    # 帧序：entry_gate(clean) -> withdraw 首帧检查(panel) -> exit_gate(clean)
    bundle = build_offline_platform_ports(
        frames=[("f0", clean), ("f1", panel), ("f2", clean)],
        template_store=store,
    )
    runner = StandaloneTaskRunner(registry=ModuleRegistry([_DryMod()]))
    report = asyncio.run(
        runner.run_task(
            "demo.dry:inspect",
            TaskExecutionContext.standalone(ports=bundle.ports),
            dry_run=True,
        )
    )
    assert report.ok is True
    assert report.dry_run is True
    assert events == ["enter", "withdraw:dry_run"]
    assert report.action_audit.business_click_count == 0
    assert report.action_audit.click_count == 2
    serialized = report.to_dict()
    assert serialized["dryRun"] is True
    assert serialized["actionAudit"]["businessClickCount"] == 0
    assert any(st["stage"] == "enter" and st["status"] == "ok" for st in serialized["stageTimings"])
    assert any(st["stage"] == "execute" and st["status"] == "skipped" for st in serialized["stageTimings"])


# ---------------------------------------------------------------------------
# 切片 4：强制 6 项离线契约测试矩阵基座（供 #111 / #112 / #113 直接参数化复用）
# ---------------------------------------------------------------------------


def _build_reference_autonomous_scenario():
    """构造覆盖全部 6 项不变量的示范自治任务（带硬前置、日级耗尽、软抢占与退场零点击增量保留）。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        ActionEvidence,
        BaseAutonomousTask,
        BaseGameplayModule,
        DailyExhaustionEvidence,
        EntryVerificationResult,
        FactProvision,
        FactRequirement,
        FactScope,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskOutcomeStatus,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        ContractCaseSetup,
        TaskContractScenario,
        build_contract_offline_context,
        synthesize_clean_hud_frame,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()

    class _PrepFactTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.matrix:prep",
            display_name="前置准备",
            role=TaskRole.BOOTSTRAP,
            provides_facts=(FactProvision("demo.matrix:ready_fact", FactScope.WAVE),),
            leaves_clean_hud=False,
        )

        async def execute(
            self, ctx: TaskExecutionContext, *, entry: EntryVerificationResult, session: Any = None
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            ctx.fact_store.set_fact(
                "demo.matrix:ready_fact",
                {"ready": True},
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=(ActionEvidence(kind="prep_sampled", before=0, after=1, delta=1),),
            )

    class _DemoAutonomousTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.matrix:sweep",
            display_name="示范扫荡任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.DAILY,
            requires_facts=(FactRequirement("demo.matrix:ready_fact", hard=True),),
            leaves_clean_hud=True,
            preemptible=True,
        )

        def __init__(
            self,
            *,
            mode: str = "normal",
            skip_withdraw_click: bool = False,
        ) -> None:
            self._mode = mode
            self._skip_withdraw_click = skip_withdraw_click
            self.withdraw_calls: list[WithdrawReason] = []
            self.post_sync_calls: int = 0

        async def enter(
            self, ctx: TaskExecutionContext, *, session: Any = None
        ) -> EntryVerificationResult:
            _ = session
            assert ctx.ports is not None
            ctx.ports.input_driver.click(300, 620, label="open_sweep_panel")
            if self._mode == "false_positive_panel_not_open":
                return EntryVerificationResult.failed("目标扫荡面板未打开", target_name="sweep_panel")
            return EntryVerificationResult.ok(
                target_name="sweep_panel", matched_anchors=("sweep_title",)
            )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            assert ctx.ports is not None
            if self._mode == "verified_noop":
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="当前暂无可扫荡目标",
                )
            if self._mode == "false_positive_ocr_empty":
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.DAILY,
                    claimed_made_progress=True,
                    daily_exhaustion=DailyExhaustionEvidence(
                        kind="trial_button",
                        observed_text="",
                        ocr_empty=True,
                    ),
                )
            if self._mode == "soft_preempt":
                ctx.ports.input_driver.click(420, 900, label="sweep_step_1")
                ctx.ports.clock.sleep_interruptible(0.05)
                if ctx.should_preempt():
                    return TaskExecutionDraft.preempted(
                        claimed_made_progress=True,
                        action_evidences=(
                            ActionEvidence(kind="sweep_count", before=0, after=1, delta=1),
                        ),
                        resume_context={"nextTab": 2},
                    )
            if self._mode == "hard_interrupt":
                # 切片睡眠中触发外层硬中断，必须零点击直接穿透
                ctx.ports.clock.sleep_interruptible(
                    0.1,
                    interrupt_check=ctx.safety.check_interrupt if ctx.safety is not None else None,
                )
                ctx.ports.input_driver.click(420, 900, label="should_never_happen")

            # normal / dirty_exit 模式
            ctx.ports.input_driver.click(420, 900, label="sweep_action")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(kind="sweep_count", before=0, after=1, delta=1),
                ),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="trial_button",
                    observed_text="今日免费次数已用完",
                    remaining=0,
                    verified_on_target=True,
                ),
            )

        async def withdraw(
            self, ctx: TaskExecutionContext, *, reason: WithdrawReason, session: Any = None
        ) -> None:
            _ = session
            self.withdraw_calls.append(reason)
            if self._skip_withdraw_click:
                return
            assert ctx.ports is not None
            ctx.ports.input_driver.click(60, 1520, label="withdraw_red_back")

        async def post_withdraw_sync(
            self, ctx: TaskExecutionContext, *, reason: WithdrawReason, session: Any = None
        ) -> None:
            _ = (reason, session)
            self.post_sync_calls += 1
            ctx.set_output("zero_click_delta_synced", True)

    def _build_reg(task: _DemoAutonomousTask) -> ModuleRegistry:
        class _Mod(BaseGameplayModule):
            descriptor = ModuleDescriptor(module_id="demo.matrix", target_card="试炼副本")

            def task_units(self):
                return (_PrepFactTask(), task)

        return ModuleRegistry([_Mod()])

    def _clean() -> Any:
        return synthesize_clean_hud_frame(store)

    def _panel() -> Any:
        return synthesize_non_hud_frame(store=store, with_red_back=True)

    def _dirty_modal() -> Any:
        return synthesize_non_hud_frame(store=store, with_red_back=False)

    def _setup_normal() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="normal")
        reg = _build_reg(unit)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel()), ("f2", _clean())],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.DAILY,
            expect_made_progress=True,
        )

    def _setup_noop() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="verified_noop")
        reg = _build_reg(unit)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel()), ("f2", _clean())],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=False,
        )

    def _setup_false_positive() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="false_positive_ocr_empty")
        reg = _build_reg(unit)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel()), ("f2", _clean())],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            expect_degraded_on_false_positive=True,
        )

    def _setup_missing_facts() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="normal")
        reg = _build_reg(unit)
        # 帧序：dep entry_gate(clean) -> dep exit_gate(clean) -> target entry_gate(clean) -> withdraw(panel) -> exit_gate(clean)
        harness = build_contract_offline_context(
            frames=[
                ("f0", _clean()),
                ("f1", _clean()),
                ("f2", _clean()),
                ("f3", _panel()),
                ("f4", _clean()),
            ],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_missing_facts=("demo.matrix:ready_fact",),
            expected_auto_ran_deps=("demo.matrix:prep",),
        )

    def _setup_soft_preempt() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="soft_preempt")
        reg = _build_reg(unit)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel()), ("f2", _clean())],
            registry=reg,
            template_store=store,
            preempt_check_fn=lambda: True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: (
                h.ctx.get_output("zero_click_delta_synced") is True
            ),
        )

    def _setup_dirty_exit_degraded() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="normal", skip_withdraw_click=True)
        reg = _build_reg(unit)
        # entry_gate(clean) -> withdraw 首帧(panel) -> exit_gate 首次检查(panel) -> HudGate 点红返回收敛后(clean)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel()), ("f2", _panel()), ("f3", _clean())],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
        )

    def _setup_dirty_exit_breaker() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="normal", skip_withdraw_click=True)
        reg = _build_reg(unit)
        # entry_gate(clean) -> 永久未知阻塞模态 -> HudGate 补跑仍失败 -> CircuitBreakerTrippedError
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _dirty_modal())],
            registry=reg,
            template_store=store,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            expect_exit_circuit_breaker=True,
        )

    def _setup_hard_interrupt() -> ContractCaseSetup:
        unit = _DemoAutonomousTask(mode="hard_interrupt")
        reg = _build_reg(unit)
        harness = build_contract_offline_context(
            frames=[("f0", _clean()), ("f1", _panel())],
            registry=reg,
            template_store=store,
        )

        def _trigger(h: Any) -> None:
            h.bundle.clock.set_slice_hook(lambda _clk: h.bundle.activity_monitor.trigger_human_input())

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_facts={"demo.matrix:ready_fact": {"ready": True}},
            trigger_hard_interrupt=_trigger,
        )

    return TaskContractScenario(
        task_id="demo.matrix:sweep",
        normal_flow=_setup_normal,
        verified_noop=_setup_noop,
        false_positive=_setup_false_positive,
        missing_facts=_setup_missing_facts,
        soft_preempt_and_recovery=_setup_soft_preempt,
        dirty_exit_escalation_degraded=_setup_dirty_exit_degraded,
        dirty_exit_escalation_breaker=_setup_dirty_exit_breaker,
        hard_interrupt=_setup_hard_interrupt,
    )


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_reference_autonomous_task_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """强制 6 项离线契约测试矩阵基座参数化验证：示范自治任务 6 项不变量全部通过。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    scenario = _build_reference_autonomous_scenario()
    run_contract_matrix_case(scenario, case_id)


def test_assert_task_contract_matrix_all_in_one_helper() -> None:
    """assert_task_contract_matrix 一键入口可完整串联验收全部 6 项契约不变量。"""
    from tests.helpers.task_contract_matrix import assert_task_contract_matrix

    scenario = _build_reference_autonomous_scenario()
    results = assert_task_contract_matrix(scenario)
    assert len(results) == 6


@pytest.mark.asyncio
async def test_standalone_runner_trips_circuit_breaker_when_builtin_fact_hud_gate_fails() -> None:
    """PR #115 Spec-4 回归：StandaloneTaskRunner 补跑内置事实时 HudGate 失败必须强制熔断。

    绝不允许在 gate_res.passed=False 时以 hud_frame=None 继续调用 ensure_fact 污染 FactStore/Ledger。
    """
    from backend.engine.core import (
        AutonomousTaskUnit,
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactRequirement,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        StandaloneTaskRunner,
        TaskDescriptor,
        TaskExecutionContext,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
    from backend.engine.safety_runtime import CircuitBreakerTrippedError
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        build_contract_offline_context,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()
    unrecoverable_dirty = synthesize_non_hud_frame(
        store, with_red_back=False, bg_color_bgr=(30, 30, 35)
    )

    class _NeedsBuiltinFactTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.builtin_dep:work",
            display_name="依赖内置HUD事实的任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            requires_facts=(FactRequirement(fact_key=FACT_HUD_BASIC_MATERIALS, hard=True),),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            return TaskExecutionDraft.completed(verified_noop=True)

    class _Mod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.builtin_dep", target_card="资源")

        def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
            return (_NeedsBuiltinFactTask(),)

    reg = ModuleRegistry([_Mod()])
    harness = build_contract_offline_context(
        frames=[("dirty", unrecoverable_dirty)],
        registry=reg,
        template_store=store,
    )
    # 即使 OCR 在脏画面上也会返回伪造原料文本，熔断后绝不应进入 ensure_fact 污染 FactStore / Ledger
    harness.bundle.ocr._resolver = lambda _r, _f, roi_name, _b: (
        [OcrLine("木材 999/1000", 0.99)] if roi_name == "basic_materials_bar" else []
    )

    runner = StandaloneTaskRunner(registry=reg)
    with pytest.raises(CircuitBreakerTrippedError):
        await runner.run_task("demo.builtin_dep:work", harness.ctx)

    assert harness.fact_store.get_value(FACT_HUD_BASIC_MATERIALS) is None
    assert harness.ledger.stock == {}


# ---------------------------------------------------------------------------
# 切片 5：挑战域激励广告任务（battle.trial.adSweep:claim / battle.stage.adAfk:claim）6 项离线契约矩阵
# ---------------------------------------------------------------------------


def _build_battle_trial_ad_sweep_scenario():
    """构造 `battle.trial.adSweep:claim` 的强制 6 项离线契约测试矩阵场景（含零黑名单校验）。"""
    import cv2
    import numpy as np

    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
    from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        ContractCaseSetup,
        TaskContractScenario,
        build_contract_offline_context,
        synthesize_clean_hud_frame,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()

    def _paint(frame: np.ndarray, rect: tuple[int, int, int, int], hsv: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = rect
        frame[y1:y2, x1:x2] = cv2.cvtColor(np.uint8([[list(hsv)]]), cv2.COLOR_HSV2BGR)[0, 0]

    def _mk_panel(kind: str) -> np.ndarray:
        f = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 52, 72))
        if kind == "ad_purple_ready":
            _paint(f, (674, 610, 860, 685), (105, 190, 200))
            _paint(f, (545, 563, 671, 629), (145, 160, 190))
        elif kind == "diamond_exhausted":
            _paint(f, (674, 610, 860, 685), (105, 190, 200))
        return f

    f_hud = synthesize_clean_hud_frame(store)
    f_purple = _mk_panel("ad_purple_ready")
    f_diamond = _mk_panel("diamond_exhausted")
    f_unknown = _mk_panel("unknown")
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(25, 25, 30))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    def _build_case(mode: str) -> ContractCaseSetup:
        mod = BattleTrialAdSweepModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry([mod])
        cfg = {
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "trialSweep": {"enabled": True},
                }
            }
        }
        st: dict[str, Any] = {
            "screen": "hud",
            "tab": "heroExp",
            "tab_states": {
                "heroExp": "diamond_exhausted" if mode == "noop" else ("unknown" if mode == "false_positive" else "ad_purple_ready"),
                "forge": "ad_purple_ready" if mode == "preempt" else "diamond_exhausted",
                "petExp": "diamond_exhausted",
            },
            "preempt_armed": False,
        }
        harness = build_contract_offline_context(
            frames=[("hud", f_hud)],
            registry=reg,
            template_store=store,
            desired_config=cfg,
            start_wall_ms=1_770_000_000_000,
            preempt_check_fn=lambda: bool(st["preempt_armed"]),
        )
        harness.ctx.set_module_service("welfare.rewarded_ad.ledger", RewardedAdSessionLedger(epoch=f"ep-cm-trial-{mode}"))

        orig_cap = harness.bundle.window.capture_frame
        orig_clk = harness.bundle.ports.input_driver.click

        def _cap():
            base = orig_cap()
            sc = st["screen"]
            if sc == "hud":
                return base
            if sc == "ad":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_ready",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "dirty_red":
                return type(base)(
                    frame_bgr=f_diamond,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "stuck":
                return type(base)(
                    frame_bgr=f_stuck,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            kind = st["tab_states"][st["tab"]]
            img = f_purple if kind == "ad_purple_ready" else (f_diamond if kind == "diamond_exhausted" else f_unknown)
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"trial_{st['tab']}_{kind}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_trial_drawer" in label:
                st["screen"] = "panel"
            elif "select_heroExp" in label:
                st["tab"] = "heroExp"
            elif "select_forge" in label:
                st["tab"] = "forge"
            elif "select_petExp" in label:
                st["tab"] = "petExp"
            elif "click_purple_bubble" in label:
                st["screen"] = "ad"
            elif "rewarded_ad:close" in label:
                st["tab_states"][st["tab"]] = "diamond_exhausted"
                if mode == "preempt":
                    st["preempt_armed"] = True
                st["screen"] = "panel"
            elif ":exit" in label:
                if mode == "dirty_exit_degraded":
                    st["screen"] = "dirty_red"
                elif mode == "dirty_exit_breaker":
                    st["screen"] = "stuck"
                else:
                    st["screen"] = "hud"
            elif "hud_gate:red_back" in label or "red_back" in label:
                if st["screen"] == "dirty_red":
                    st["screen"] = "hud"

        def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if frame_id == "ad_ready":
                if roi_name == "ad_left_pill_mask":
                    return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
                if roi_name == "ad_right_pill_mask":
                    return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
                return []
            if roi_name and roi_name.endswith("_sweep_btn") and frame_id and not frame_id.endswith("_unknown"):
                return [OcrLine("扫荡", 0.95), OcrLine("50", 0.95)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        if mode == "normal":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=True,
                expected_post_withdraw_check=lambda h, _r: (
                    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION) is None
                ),
            )
        if mode == "noop":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=False,
            )
        if mode == "false_positive":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expect_degraded_on_false_positive=True,
            )
        if mode == "preempt":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            )
        if mode == "dirty_exit_degraded":
            return ContractCaseSetup(unit=unit, harness=harness, registry=reg)
        if mode == "dirty_exit_breaker":
            return ContractCaseSetup(
                unit=unit, harness=harness, registry=reg, expect_exit_circuit_breaker=True
            )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id="battle.trial.adSweep:claim",
        normal_flow=lambda: _build_case("normal"),
        verified_noop=lambda: _build_case("noop"),
        false_positive=lambda: _build_case("false_positive"),
        missing_facts=None,
        soft_preempt_and_recovery=lambda: _build_case("preempt"),
        dirty_exit_escalation_degraded=lambda: _build_case("dirty_exit_degraded"),
        dirty_exit_escalation_breaker=lambda: _build_case("dirty_exit_breaker"),
        hard_interrupt=lambda: _build_case("hard_interrupt"),
    )


def _build_battle_stage_ad_afk_scenario():
    """构造 `battle.stage.adAfk:claim` 的强制 6 项离线契约测试矩阵场景（含零黑名单校验）。"""
    import cv2
    import numpy as np

    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.battle.stage_ad_afk import BattleStageAdAfkModule
    from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        ContractCaseSetup,
        TaskContractScenario,
        build_contract_offline_context,
        synthesize_clean_hud_frame,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()

    def _paste_anchor(frame: np.ndarray, name: str) -> None:
        anchor = store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    def _mk_modal(with_bubble: bool) -> np.ndarray:
        f = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(55, 62, 84))
        _paste_anchor(f, "hangup_close_x")
        if with_bubble:
            bgr = cv2.cvtColor(np.uint8([[[145, 160, 190]]]), cv2.COLOR_HSV2BGR)[0, 0]
            f[1251:1315, 675:822] = bgr
        return f

    f_hud = synthesize_clean_hud_frame(store)
    f_stage = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(40, 70, 90))
    f_modal_bubble = _mk_modal(True)
    f_modal_empty = _mk_modal(False)
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(20, 20, 25))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 40))

    def _build_case(mode: str) -> ContractCaseSetup:
        mod = BattleStageAdAfkModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry([mod])
        cfg = {
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "stageAfkBonus": {"enabled": True},
                }
            }
        }
        st: dict[str, Any] = {
            "screen": "hud",
            "bubble_claimed": (mode == "noop"),
        }
        harness = build_contract_offline_context(
            frames=[("hud", f_hud)],
            registry=reg,
            template_store=store,
            desired_config=cfg,
            start_wall_ms=1_770_000_000_000,
            preempt_check_fn=lambda: (mode == "preempt"),
        )
        harness.ctx.set_module_service("welfare.rewarded_ad.ledger", RewardedAdSessionLedger(epoch=f"ep-cm-stage-{mode}"))

        orig_cap = harness.bundle.window.capture_frame
        orig_clk = harness.bundle.ports.input_driver.click
        orig_vclk = harness.bundle.ports.input_driver.click_verified_anchor

        def _cap():
            base = orig_cap()
            sc = st["screen"]
            if sc == "hud":
                return base
            if sc == "stage":
                return type(base)(
                    frame_bgr=f_stage,
                    timestamp_s=base.timestamp_s,
                    frame_id="stage_bg",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "modal":
                img = f_modal_empty if st["bubble_claimed"] else f_modal_bubble
                fid = "modal_empty" if st["bubble_claimed"] else "modal_bubble"
                return type(base)(
                    frame_bgr=img,
                    timestamp_s=base.timestamp_s,
                    frame_id=fid,
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_ready":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_ready",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_settlement":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_settlement",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "dirty_red":
                return type(base)(
                    frame_bgr=f_stage,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return type(base)(
                frame_bgr=f_stuck,
                timestamp_s=base.timestamp_s,
                frame_id="stuck",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_stage" in label:
                st["screen"] = "stage"
            elif "open_hangup_tv" in label:
                st["screen"] = "modal"
            elif "click_2h_ad_bubble" in label:
                st["screen"] = "ad_ready"
            elif "rewarded_ad:close" in label:
                st["bubble_claimed"] = True
                st["screen"] = "ad_settlement"
            elif "rewarded_ad:dismiss" in label:
                st["screen"] = "modal"
            elif ":exit" in label:
                if mode == "dirty_exit_degraded":
                    st["screen"] = "dirty_red"
                elif mode == "dirty_exit_breaker":
                    st["screen"] = "stuck"
                else:
                    st["screen"] = "hud"
            elif "hud_gate:red_back" in label or "red_back" in label:
                if st["screen"] == "dirty_red":
                    st["screen"] = "hud"

        def _vclk(proof: Any, *, safe_radius_px: float | None = None, label: str = "") -> Any:
            res = orig_vclk(proof, safe_radius_px=safe_radius_px, label=label)
            if proof.anchor_name == "hangup_close_x":
                st["screen"] = "stage"
            return res

        def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            if frame_id == "ad_ready":
                if roi_name == "ad_left_pill_mask":
                    return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
                if roi_name == "ad_right_pill_mask":
                    return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
                return []
            if frame_id == "ad_settlement":
                if roi_name == "ad_settlement_footer":
                    return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
                return []
            if frame_id in ("modal_bubble", "modal_empty"):
                if roi_name == "stage_afk_title":
                    return [OcrLine("挂机奖励", 1.0, (30, 14, 218, 67))]
                if roi_name == "stage_afk_timer":
                    if mode == "false_positive":
                        return []
                    return [OcrLine("挂机时间:00:00:05(最多9小时)", 0.9, (18, 14, 550, 55))]
                if roi_name == "stage_afk_2h_bubble" and frame_id == "modal_bubble":
                    return [OcrLine("2小时收益", 1.0, (40, 45, 156, 74))]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click_verified_anchor = _vclk  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        if mode == "normal":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=True,
                expected_post_withdraw_check=lambda h, _r: (
                    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION) is None
                ),
            )
        if mode == "noop":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=False,
            )
        if mode == "false_positive":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expect_degraded_on_false_positive=True,
            )
        if mode == "preempt":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            )
        if mode == "dirty_exit_degraded":
            return ContractCaseSetup(unit=unit, harness=harness, registry=reg)
        if mode == "dirty_exit_breaker":
            return ContractCaseSetup(
                unit=unit, harness=harness, registry=reg, expect_exit_circuit_breaker=True
            )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id="battle.stage.adAfk:claim",
        normal_flow=lambda: _build_case("normal"),
        verified_noop=lambda: _build_case("noop"),
        false_positive=lambda: _build_case("false_positive"),
        missing_facts=None,
        soft_preempt_and_recovery=lambda: _build_case("preempt"),
        dirty_exit_escalation_degraded=lambda: _build_case("dirty_exit_degraded"),
        dirty_exit_escalation_breaker=lambda: _build_case("dirty_exit_breaker"),
        hard_interrupt=lambda: _build_case("hard_interrupt"),
    )


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_battle_trial_ad_sweep_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """`battle.trial.adSweep:claim` 完整通过强制 6 项离线契约测试矩阵与零付费红线校验。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    run_contract_matrix_case(_build_battle_trial_ad_sweep_scenario(), case_id)


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_battle_stage_ad_afk_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """`battle.stage.adAfk:claim` 完整通过强制 6 项离线契约测试矩阵与零付费红线校验。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    run_contract_matrix_case(_build_battle_stage_ad_afk_scenario(), case_id)


# ---------------------------------------------------------------------------
# 切片 6：福利/英雄/藏品激励广告任务（welfare.adShop / hero.adRecruit / antique.adRecruit）6 项离线契约矩阵
# ---------------------------------------------------------------------------


def _build_welfare_ad_shop_scenario():
    """构造 `welfare.adShop:claim` 的强制 6 项离线契约测试矩阵场景（含零黑名单校验）。"""
    import cv2
    import numpy as np

    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.welfare.ad_shop import (
        SHOP_TAB1_ROI,
        SHOP_TAB2_ROI,
        WelfareAdShopModule,
    )
    from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
    from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        ContractCaseSetup,
        TaskContractScenario,
        build_contract_offline_context,
        synthesize_clean_hud_frame,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()

    def _mk_trade_port() -> np.ndarray:
        img = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(70, 75, 85))
        anchor = store.get_ui_anchor("trade_close_x")
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x1 = max(0, cx - tw // 2)
        y1 = max(0, cy - th // 2)
        img[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
        return img

    def _mk_shop_frame(*, tab2_active: bool) -> np.ndarray:
        img = np.full((REF_WIN_H, REF_WIN_W, 3), 200, dtype=np.uint8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        x1, y1, x2, y2 = SHOP_TAB1_ROI
        tx1, ty1, tx2, ty2 = SHOP_TAB2_ROI
        if tab2_active:
            hsv[y1:y2, x1:x2] = (20, 65, 190)
            hsv[ty1:ty2, tx1:tx2] = (20, 155, 220)
        else:
            hsv[y1:y2, x1:x2] = (20, 155, 220)
            hsv[ty1:ty2, tx1:tx2] = (20, 65, 190)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        anchor = store.get_ui_anchor("red_back_btn")
        ah, aw = anchor.image_bgr.shape[:2]
        rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
        return bgr

    f_hud = synthesize_clean_hud_frame(store)
    f_trade = _mk_trade_port()
    f_shop_tab1 = _mk_shop_frame(tab2_active=False)
    f_shop_tab2 = _mk_shop_frame(tab2_active=True)
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(22, 22, 28))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 42))

    def _build_case(mode: str) -> ContractCaseSetup:
        mod = WelfareAdShopModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry([mod])
        selected_items = (
            ["legendHeroShard", "legendSkillBook"]
            if mode == "preempt"
            else ["legendHeroShard"]
        )
        cfg = {
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    "adShop": {"enabled": True, "items": selected_items},
                }
            }
        }
        st: dict[str, Any] = {
            "screen": "hud",
            "sold_out": {"legendHeroShard"} if mode == "noop" else set(),
            "active_item": None,
            "preempt_armed": False,
        }
        harness = build_contract_offline_context(
            frames=[("hud", f_hud)],
            registry=reg,
            template_store=store,
            desired_config=cfg,
            start_wall_ms=1_770_000_000_000,
            preempt_check_fn=lambda: bool(st["preempt_armed"]),
        )
        harness.ctx.set_module_service("welfare.rewarded_ad.ledger", RewardedAdSessionLedger(epoch=f"ep-cm-shop-{mode}"))

        orig_cap = harness.bundle.window.capture_frame
        orig_clk = harness.bundle.ports.input_driver.click
        orig_vclk = harness.bundle.ports.input_driver.click_verified_anchor

        def _cap():
            base = orig_cap()
            sc = st["screen"]
            if sc == "hud":
                return base
            if sc == "trade":
                return type(base)(
                    frame_bgr=f_trade,
                    timestamp_s=base.timestamp_s,
                    frame_id="trade_port",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "shop_tab1":
                return type(base)(
                    frame_bgr=f_shop_tab1,
                    timestamp_s=base.timestamp_s,
                    frame_id="shop_tab1",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "shop_tab2":
                fid = "shop_tab2_unknown" if mode == "false_positive" else f"shop_tab2_{len(st['sold_out'])}"
                return type(base)(
                    frame_bgr=f_shop_tab2,
                    timestamp_s=base.timestamp_s,
                    frame_id=fid,
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_ready":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_ready",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_settlement":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_settlement",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "dirty_red":
                return type(base)(
                    frame_bgr=f_shop_tab1,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return type(base)(
                frame_bgr=f_stuck,
                timestamp_s=base.timestamp_s,
                frame_id="stuck",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_trade_port" in label:
                st["screen"] = "trade"
            elif "click_shop_platform" in label:
                st["screen"] = "shop_tab1"
            elif "tab2_adshop" in label:
                st["screen"] = "shop_tab2"
            elif ":claim_" in label:
                st["active_item"] = label.rsplit(":claim_", 1)[-1]
                st["screen"] = "ad_ready"
            elif "rewarded_ad:close" in label:
                if st["active_item"]:
                    st["sold_out"].add(st["active_item"])
                if mode == "preempt":
                    st["preempt_armed"] = True
                st["screen"] = "ad_settlement"
            elif "rewarded_ad:dismiss" in label:
                st["screen"] = "shop_tab2"
            elif "withdraw_back" in label:
                if mode == "dirty_exit_degraded":
                    st["screen"] = "dirty_red"
                elif mode == "dirty_exit_breaker":
                    st["screen"] = "stuck"
                else:
                    st["screen"] = "hud"
            elif "red_back" in label:
                if st["screen"] == "dirty_red":
                    st["screen"] = "hud"

        def _vclk(proof: Any, *, safe_radius_px: float | None = None, label: str = "") -> Any:
            res = orig_vclk(proof, safe_radius_px=safe_radius_px, label=label)
            if proof.anchor_name == "trade_close_x":
                st["screen"] = "hud"
            return res

        def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            fid = frame_id or ""
            if fid == "ad_ready":
                if roi_name == "ad_left_pill_mask":
                    return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
                if roi_name == "ad_right_pill_mask":
                    return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
                return []
            if fid == "ad_settlement":
                if roi_name == "ad_settlement_footer":
                    return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
                return []
            if fid.startswith("shop_tab2"):
                if roi_name == "ad_shop_tabs_band":
                    return [OcrLine("折扣商店", 0.99), OcrLine("广告商店", 0.99)]
                if roi_name == "ad_shop_footer":
                    return [OcrLine("购买首充礼包或者VIP3以上解锁跳过广告特权", 0.99)]
                if roi_name == "ad_shop_body":
                    return [OcrLine("传说英雄万能碎片", 0.99)]
                if roi_name and roi_name.startswith("ad_shop_slot_"):
                    if fid == "shop_tab2_unknown":
                        return []
                    item_k = roi_name.removeprefix("ad_shop_slot_")
                    if item_k in st["sold_out"]:
                        return [OcrLine("已售完", 0.99)]
                    return [OcrLine("免费", 0.99)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click_verified_anchor = _vclk  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        if mode == "normal":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=True,
                expected_post_withdraw_check=lambda h, _r: (
                    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION) is None
                ),
            )
        if mode == "noop":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=False,
            )
        if mode == "false_positive":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expect_degraded_on_false_positive=True,
            )
        if mode == "preempt":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            )
        if mode == "dirty_exit_degraded":
            return ContractCaseSetup(unit=unit, harness=harness, registry=reg)
        if mode == "dirty_exit_breaker":
            return ContractCaseSetup(
                unit=unit, harness=harness, registry=reg, expect_exit_circuit_breaker=True
            )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id="welfare.adShop:claim",
        normal_flow=lambda: _build_case("normal"),
        verified_noop=lambda: _build_case("noop"),
        false_positive=lambda: _build_case("false_positive"),
        missing_facts=None,
        soft_preempt_and_recovery=lambda: _build_case("preempt"),
        dirty_exit_escalation_degraded=lambda: _build_case("dirty_exit_degraded"),
        dirty_exit_escalation_breaker=lambda: _build_case("dirty_exit_breaker"),
        hard_interrupt=lambda: _build_case("hard_interrupt"),
    )


def _build_ad_recruit_scenario(target: str):
    """共享构造 `hero.adRecruit:claim` 与 `antique.adRecruit:claim` 的强制 6 项离线契约测试矩阵场景。"""
    import cv2
    import numpy as np

    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitModule
    from backend.engine.modules.hero.ad_recruit import (
        ANTIQUE_TAB_ROI,
        HERO_TAB_ROI,
        RECRUIT_TV_ICON_ROI,
        HeroAdRecruitModule,
    )
    from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
    from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from tests.helpers.task_contract_matrix import (
        ContractCaseSetup,
        TaskContractScenario,
        build_contract_offline_context,
        synthesize_clean_hud_frame,
        synthesize_non_hud_frame,
    )

    store = VisionTemplateStore()
    is_hero = target == "hero"
    task_id = "hero.adRecruit:claim" if is_hero else "antique.adRecruit:claim"
    config_subkey = "heroRecruit" if is_hero else "antiqueRecruit"

    def _mk_recruit_frame(*, active: str, has_tv: bool) -> np.ndarray:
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
        if has_tv:
            tx1, ty1, _, _ = RECRUIT_TV_ICON_ROI
            hsv[ty1 + 20 : ty1 + 70, tx1 + 20 : tx1 + 80] = (140, 180, 210)
            hsv[ty1 + 30 : ty1 + 60, tx1 + 30 : tx1 + 70] = (0, 10, 245)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        anchor = store.get_ui_anchor("red_back_btn")
        ah, aw = anchor.image_bgr.shape[:2]
        rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr
        return bgr

    f_hud = synthesize_clean_hud_frame(store)
    f_hero_main = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 70, 85))
    f_rec_tv = _mk_recruit_frame(active=target, has_tv=True)
    f_rec_absent = _mk_recruit_frame(active=target, has_tv=False)
    f_ad = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(22, 22, 28))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 42))

    def _build_case(mode: str) -> ContractCaseSetup:
        mod = HeroAdRecruitModule() if is_hero else AntiqueAdRecruitModule()
        unit = mod.task_units()[0]
        reg = ModuleRegistry([mod])
        cfg = {
            "welfare": {
                "rewardedAd": {
                    "enabled": True,
                    "maxPerWake": 0,
                    config_subkey: {"enabled": True},
                }
            }
        }
        st: dict[str, Any] = {
            "screen": "hud",
            "claimed": 3 if mode == "noop" else (1 if mode == "preempt" else 2),
            "preempt_armed": False,
        }
        harness = build_contract_offline_context(
            frames=[("hud", f_hud)],
            registry=reg,
            template_store=store,
            desired_config=cfg,
            start_wall_ms=1_770_000_000_000,
            preempt_check_fn=lambda: bool(st["preempt_armed"]),
        )
        harness.ctx.set_module_service("welfare.rewarded_ad.ledger", RewardedAdSessionLedger(epoch=f"ep-cm-{target}-{mode}"))

        orig_cap = harness.bundle.window.capture_frame
        orig_clk = harness.bundle.ports.input_driver.click

        def _cap():
            base = orig_cap()
            sc = st["screen"]
            if sc == "hud":
                return base
            if sc == "hero_main":
                return type(base)(
                    frame_bgr=f_hero_main,
                    timestamp_s=base.timestamp_s,
                    frame_id="hero_main",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "recruit":
                if mode == "false_positive":
                    img, fid = f_rec_tv, "recruit_unknown"
                elif st["claimed"] >= 3:
                    img, fid = f_rec_absent, "recruit_absent"
                else:
                    img, fid = f_rec_tv, f"recruit_tv_{st['claimed']}"
                return type(base)(
                    frame_bgr=img,
                    timestamp_s=base.timestamp_s,
                    frame_id=fid,
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_ready":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_ready",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "ad_settlement":
                return type(base)(
                    frame_bgr=f_ad,
                    timestamp_s=base.timestamp_s,
                    frame_id="ad_settlement",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            if sc == "dirty_red":
                return type(base)(
                    frame_bgr=f_hero_main,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return type(base)(
                frame_bgr=f_stuck,
                timestamp_s=base.timestamp_s,
                frame_id="stuck",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
            if "open_hero_tab" in label:
                st["screen"] = "hero_main"
            elif "enter_recruit" in label or f"select_{target}_tab" in label:
                st["screen"] = "recruit"
            elif "click_tv" in label:
                st["screen"] = "ad_ready"
            elif "rewarded_ad:close" in label:
                st["claimed"] = min(3, st["claimed"] + 1)
                if mode == "preempt":
                    st["preempt_armed"] = True
                st["screen"] = "ad_settlement"
            elif "rewarded_ad:dismiss" in label:
                st["screen"] = "recruit"
            elif "withdraw_back" in label:
                if mode == "dirty_exit_degraded":
                    st["screen"] = "dirty_red"
                elif mode == "dirty_exit_breaker":
                    st["screen"] = "stuck"
                else:
                    st["screen"] = "hud"
            elif "red_back" in label:
                if st["screen"] == "dirty_red":
                    st["screen"] = "hud"

        def _ocr(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
            fid = frame_id or ""
            if fid == "hero_main":
                if roi_name == "hero_main_recruit_btn":
                    return [OcrLine("英雄招募", 0.99)]
                return []
            if fid == "ad_ready":
                if roi_name == "ad_left_pill_mask":
                    return [OcrLine("广告 | 已获得奖励", 0.99, (20, 12, 260, 44))]
                if roi_name == "ad_right_pill_mask":
                    return [OcrLine("关闭", 0.99, (30, 12, 90, 44))]
                return []
            if fid == "ad_settlement":
                if roi_name == "ad_settlement_footer":
                    return [OcrLine("点击任意区域关闭", 0.99, (160, 40, 420, 80))]
                return []
            if fid.startswith("recruit_"):
                if roi_name == "recruit_pity_band":
                    txt = "再招募15次必得传说品质英雄" if is_hero else "再搜集8次必得史诗品质藏品"
                    return [OcrLine(txt, 0.99)]
                if roi_name == "recruit_cta_band":
                    txt = "招募10次" if is_hero else "搜集10次"
                    return [OcrLine(txt, 0.99)]
                if roi_name == "recruit_tv_count":
                    if fid == "recruit_unknown" or fid == "recruit_absent":
                        return []
                    action_word = "招募1次" if is_hero else "搜集1次"
                    return [OcrLine(action_word, 0.95), OcrLine(f"({st['claimed']}/3)", 0.95)]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        if mode == "normal":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=True,
                expected_post_withdraw_check=lambda h, _r: (
                    h.bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION) is None
                ),
            )
        if mode == "noop":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
                expected_finish_scope=None,
                expect_made_progress=False,
            )
        if mode == "false_positive":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expect_degraded_on_false_positive=True,
            )
        if mode == "preempt":
            return ContractCaseSetup(
                unit=unit,
                harness=harness,
                registry=reg,
                expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            )
        if mode == "dirty_exit_degraded":
            return ContractCaseSetup(unit=unit, harness=harness, registry=reg)
        if mode == "dirty_exit_breaker":
            return ContractCaseSetup(
                unit=unit, harness=harness, registry=reg, expect_exit_circuit_breaker=True
            )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            trigger_hard_interrupt=lambda h: h.bundle.activity_monitor.trigger_human_input(),
        )

    return TaskContractScenario(
        task_id=task_id,
        normal_flow=lambda: _build_case("normal"),
        verified_noop=lambda: _build_case("noop"),
        false_positive=lambda: _build_case("false_positive"),
        missing_facts=None,
        soft_preempt_and_recovery=lambda: _build_case("preempt"),
        dirty_exit_escalation_degraded=lambda: _build_case("dirty_exit_degraded"),
        dirty_exit_escalation_breaker=lambda: _build_case("dirty_exit_breaker"),
        hard_interrupt=lambda: _build_case("hard_interrupt"),
    )


def _build_hero_ad_recruit_scenario():
    return _build_ad_recruit_scenario("hero")


def _build_antique_ad_recruit_scenario():
    return _build_ad_recruit_scenario("antique")


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_welfare_ad_shop_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """`welfare.adShop:claim` 完整通过强制 6 项离线契约测试矩阵与零付费红线校验。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    run_contract_matrix_case(_build_welfare_ad_shop_scenario(), case_id)


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_hero_ad_recruit_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """`hero.adRecruit:claim` 完整通过强制 6 项离线契约测试矩阵与零付费红线校验。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    run_contract_matrix_case(_build_hero_ad_recruit_scenario(), case_id)


@pytest.mark.parametrize(
    "case_id",
    [
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ],
)
def test_antique_ad_recruit_passes_all_6_contract_matrix_invariants(case_id: str) -> None:
    """`antique.adRecruit:claim` 完整通过强制 6 项离线契约测试矩阵与零付费红线校验。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    run_contract_matrix_case(_build_antique_ad_recruit_scenario(), case_id)


def test_auditing_input_proxy_tracks_humanized_drag_without_double_counting() -> None:
    """TDD 回归（实机问题 3）：
    1) HumanizedInputDriver.drag() 内部经 mouse_down/mouse_move/mouse_up 驱动底层驱动时，
       _AuditingInputProxy 与 StandaloneTaskRunner.actionAudit 必须准确记录 dragCount == 1 及起终点坐标；
    2) 微小位移 (<5px) 的 mouse_down -> mouse_move -> mouse_up 不误计为拖拽；
    3) 直接调用 _AuditingInputProxy.drag()（即使底层 drag 内部调用 mouse_down/move/up）绝不重复计 2 次。
    """
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
        WithdrawReason,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner, _AuditingInputProxy
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import RecordingInputDriver, VirtualClock, build_offline_platform_ports

    # 1. HumanizedInputDriver.drag() 通过 mouse_down/move/up -> 精准记录 1 次拖拽且坐标吻合
    raw = RecordingInputDriver()
    proxy = _AuditingInputProxy(raw, stage_getter=lambda: "enter")
    humanized = HumanizedInputDriver(
        inner=proxy,  # type: ignore[arg-type]
        clock=VirtualClock(),
        config=HumanizedInputConfig(jitter_scale=0.0),
    )
    humanized.drag(680.0, 520.0, 180.0, 1040.0, duration_s=0.65, steps=24, label="drag_to_shop")
    assert len(proxy.drags) == 1
    d0 = proxy.drags[0]
    assert d0["startX"] == 680.0 and d0["startY"] == 520.0
    assert d0["endX"] == 180.0 and d0["endY"] == 1040.0
    assert d0["stage"] == "enter"

    # 2. 位移 < 5px 的按压微抖不计拖拽
    proxy.mouse_down(300.0, 400.0)
    proxy.mouse_move(302.0, 401.0)
    proxy.mouse_up(302.0, 401.0)
    assert len(proxy.drags) == 1

    # 3. 直接调用 proxy.drag()（即使底层实现内部回触发 mouse_down/move/up）只计 1 次，绝不双记
    class _CompositeInner(RecordingInputDriver):
        def drag(
            self,
            start_x: float,
            start_y: float,
            end_x: float,
            end_y: float,
            *,
            duration_s: float | None = None,
            steps: int | None = None,
            label: str = "",
        ) -> None:
            _ = (duration_s, steps, label)
            proxy_direct.mouse_down(start_x, start_y)
            proxy_direct.mouse_move(end_x, end_y)
            proxy_direct.mouse_up(end_x, end_y)

    proxy_direct = _AuditingInputProxy(_CompositeInner(), stage_getter=lambda: "execute")
    proxy_direct.drag(680.0, 520.0, 180.0, 1040.0, duration_s=0.65, label="direct_drag")
    assert len(proxy_direct.drags) == 1
    assert proxy_direct.drags[0]["startX"] == 680.0
    assert proxy_direct.drags[0]["endX"] == 180.0

    # 4. 端到端 StandaloneTaskRunner 审计报告验证 actionAudit.dragCount == 1
    class _DragTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.drag:nav",
            display_name="拖拽审计任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=True,
        )

        async def enter(
            self, ctx: TaskExecutionContext, *, session: Any = None
        ) -> EntryVerificationResult:
            _ = session
            assert ctx.ports is not None
            ctx.ports.input_driver.drag(
                680.0, 520.0, 180.0, 1040.0, duration_s=0.65, steps=24, label="drag_to_shop"
            )
            return EntryVerificationResult.ok(target_name="drag_done")

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="drag_audit_only",
            )

        async def withdraw(
            self, ctx: TaskExecutionContext, *, reason: WithdrawReason, session: Any = None
        ) -> None:
            _ = (ctx, reason, session)

    class _DragMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.drag", target_card="福利")

        def __init__(self) -> None:
            self._units = (_DragTask(),)

        def task_units(self):
            return self._units

    store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    runner = StandaloneTaskRunner(registry=ModuleRegistry((_DragMod(),)))
    ctx = TaskExecutionContext.standalone(ports=bundle.ports)
    rep = asyncio.run(runner.run_task("demo.drag:nav", ctx))
    assert rep.ok is True
    assert rep.action_audit.drag_count == 1
    assert rep.action_audit.drags[0]["startX"] == 680.0
    assert rep.action_audit.drags[0]["startY"] == 520.0
    assert rep.action_audit.drags[0]["endX"] == 180.0
    assert rep.action_audit.drags[0]["endY"] == 1040.0
