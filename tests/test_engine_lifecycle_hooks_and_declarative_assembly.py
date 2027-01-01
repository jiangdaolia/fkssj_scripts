"""工单 #358 契约与端到端回归测试：
1. 单一核心运行上下文（退役 `as_legacy_cycle_context` 与双轨上下文）与命名空间化 `module_params` / `module_services`；
2. 玩法模块与调度任务标准生命周期钩子反转（人工退让清理、任务降级恢复清理、角色卡摘要贡献、独占时间窗）；
3. 基于显式 `ModuleRegistry` 的全量/排除集声明式模块装配（彻底退役 `include_*` 布尔开关）。
"""

from __future__ import annotations

from dataclasses import fields

from backend.engine.core.context import (
    CycleContext,
    ExecutionContext,
    ExecutionTuningConfig,
    TaskExecutionContext,
)
from backend.engine.core.contracts import EligibilityView


def test_single_core_execution_context_retires_legacy_dual_context_and_business_fields() -> None:
    """CycleContext 与 TaskExecutionContext 收敛为单一核心上下文，零业务专属字段，零 as_legacy_cycle_context。"""
    assert CycleContext is ExecutionContext
    assert TaskExecutionContext is ExecutionContext
    assert not hasattr(ExecutionContext, "as_legacy_cycle_context")

    ctx_field_names = {f.name for f in fields(ExecutionContext)}
    tuning_field_names = {f.name for f in fields(ExecutionTuningConfig)}
    elig_field_names = {f.name for f in fields(EligibilityView)}

    forbidden_gameplay_fields = {
        "_cycle_ctx",
        "verify_hud_on_gather_return",
        "gather_poll_interval_s",
        "gather_max_dwell_s",
        "factory_loop_direction",
        "ship_depart_settle_s",
        "floater_scan_frames",
        "factory_progress_store",
        "factory_progress_state",
        "gather_trigger_ratio_threshold",
        "rewarded_ad_ledger",
    }
    assert ctx_field_names.isdisjoint(forbidden_gameplay_fields), (
        f"ExecutionContext 残留业务专属字段: {sorted(ctx_field_names & forbidden_gameplay_fields)}"
    )
    assert tuning_field_names.isdisjoint(forbidden_gameplay_fields), (
        f"ExecutionTuningConfig 残留业务专属字段: {sorted(tuning_field_names & forbidden_gameplay_fields)}"
    )
    assert elig_field_names.isdisjoint(forbidden_gameplay_fields), (
        f"EligibilityView 残留业务专属字段: {sorted(elig_field_names & forbidden_gameplay_fields)}"
    )

    assert "module_params" in ctx_field_names
    assert "module_services" in ctx_field_names
    assert "module_params" in elig_field_names
    assert "module_services" in elig_field_names


def test_execution_context_namespaced_params_services_and_zero_copy_module_binding() -> None:
    """module_params / module_services 支持命名空间读写并透传至 EligibilityView，to_task_context 返回同一上下文对象。"""
    sentinel_service = object()
    ctx = ExecutionContext.standalone(
        account_id=7,
        epoch="ep-single",
        desired_config={"custom": {"enabled": True}},
        tuning=ExecutionTuningConfig(
            post_click_settle_s=0.05,
            module_params={"custom.mod.timeout_s": 12.5},
        ),
        module_params={"custom.mod.retries": 3},
        module_services={"custom.mod.svc": sentinel_service},
        now_ms=1_765_598_400_000,
    )

    assert ctx.get_module_param("custom.mod.retries") == 3
    assert ctx.get_module_param("custom.mod.timeout_s") == 12.5
    assert ctx.get_module_param("custom.mod.missing", "fallback") == "fallback"
    assert ctx.get_module_service("custom.mod.svc") is sentinel_service
    assert ctx.get_module_service("custom.mod.none") is None

    ctx.set_module_param("custom.mod.timeout_s", 20.0)
    assert ctx.get_module_param("custom.mod.timeout_s") == 20.0

    bound = ctx.to_task_context(module_id="custom.mod")
    assert bound is ctx
    assert bound.state_proxy is not None
    assert bound.state_proxy.module_id == "custom.mod"

    # 直接写入 daily_ledger / runtime_state 无需双写同步
    bound.daily_ledger = {"dayKey": "2025-12-13", "hits": 1}
    bound.runtime_state = {"cooldowns": {"custom.mod:due": 12345}}
    assert ctx.daily_ledger["hits"] == 1
    assert ctx.runtime_state["cooldowns"]["custom.mod:due"] == 12345

    view = ctx.to_eligibility_view()
    assert view.get_module_param("custom.mod.retries") == 3
    assert view.get_module_param("custom.mod.timeout_s") == 20.0
    assert view.get_module_service("custom.mod.svc") is sentinel_service


def test_custom_module_lifecycle_hooks_human_yield_degradation_clear_and_role_card() -> None:
    """注入自定义模拟玩法模块：人工退让清理、任务降级恢复清理与角色卡摘要贡献全经标准钩子端到端触发。"""
    from backend.engine.core.card_assembler import CardAssembler
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.scheduler import TaskScheduler

    events: list[tuple[str, str]] = []

    class _MockTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="custom.demo:work",
            display_name="自定义演示任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=10,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=False,
        )

        def on_degradation_cleared(self, ctx: ExecutionContext) -> None:
            events.append(("task_degradation_cleared", self.descriptor.task_id))
            ctx.set_output("custom.demo:failures", 0)

        async def execute(self, ctx, *, entry, session=None):  # type: ignore[override]
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(verified_noop=True)

    class _MockModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="custom.demo",
            target_card="登录与连接",
            capability_id="",
        )

        def __init__(self) -> None:
            self.units = (_MockTask(),)

        def on_human_yield(
            self, ctx: ExecutionContext, *, reason: str = "human_yield"
        ) -> None:
            events.append(("human_yield", reason))
            ctx.set_output("custom.demo:dirty", reason)

        def build_role_card_contribution(
            self, ctx: ExecutionContext
        ) -> dict[str, object] | None:
            return {
                "guildName": f"演示联盟-{ctx.account_id}",
                "worldBossText": "已同步自定义摘要",
            }

    reg = ModuleRegistry((_MockModule(),))
    ctx = ExecutionContext.standalone(
        account_id=42,
        epoch="ep-hooks",
        now_ms=1_765_598_400_000,
    )

    # 1. 人工退让清理钩子
    reg.notify_human_yield(ctx, reason="human_yield")
    assert ("human_yield", "human_yield") in events
    assert ctx.get_output("custom.demo:dirty") == "human_yield"

    # 2. 任务降级恢复清理钩子（经 TaskScheduler.clear_task_degradation 触发）
    sched = TaskScheduler(registry=reg, clock_fn=ctx.now_ms)
    sched.register_slot_for_test = None  # no-op check
    ctx.set_output("custom.demo:failures", 3)
    sched.mark_task_degraded(
        "custom.demo:work",
        reason="模拟降级",
        ctx=ctx,
        now_ms=ctx.now_ms(),
    )
    cleared = sched.clear_task_degradation(
        "custom.demo:work",
        ctx=ctx,
        now_ms=ctx.now_ms(),
    )
    assert cleared == ("custom.demo:work",)
    assert ("task_degradation_cleared", "custom.demo:work") in events
    assert ctx.get_output("custom.demo:failures") == 0

    # 3. 角色卡摘要贡献钩子（CardAssembler 零硬编码聚合）
    assembler = CardAssembler(reg)
    role_card = assembler.build_role_card(ctx, account_row={"serverName": "S99"})
    assert role_card["guildName"] == "演示联盟-42"
    assert role_card["worldBossText"] == "已同步自定义摘要"
    assert role_card["season"] == "S99"


def test_custom_module_exclusive_window_hook_end_to_end_in_policy_coordination_and_driver() -> None:
    """注入自定义独占时间窗模块：压制非归属任务、强制抢占 P0、屏蔽 bootstrap、唤醒对齐 window_end_ms 且阻止定期重载。"""
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        ExclusiveWindowSpec,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.fact_store import FactStore
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.scheduler_coordination import FactWakeupCoordinator
    from backend.engine.core.scheduler_policy import (
        PriorityPreemptionPolicy,
        TaskSlot,
    )
    from backend.engine.runtime.duty_cycle_driver import DutyCycleDriver

    win_start_ms = 1_765_600_000_000
    win_end_ms = win_start_ms + 3_600_000

    class _NoopTask(BaseAutonomousTask):
        def __init__(self, desc: TaskDescriptor) -> None:
            self.descriptor = desc

        async def execute(self, ctx, *, entry, session=None):  # type: ignore[override]
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(verified_noop=True)

    class _ExclusiveBossModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="custom.bossEvent",
            target_card="世界",
            capability_id="",
        )

        def __init__(self) -> None:
            self.units = (
                _NoopTask(
                    TaskDescriptor(
                        task_id="custom.bossEvent:fight",
                        display_name="自定义独占首领战",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P0,
                        default_order=1,
                        finish_scope=FinishScope.CYCLE,
                        leaves_clean_hud=False,
                    )
                ),
            )

        def resolve_exclusive_window(
            self,
            desired_config,
            now_ms: int,
        ) -> ExclusiveWindowSpec | None:
            if not isinstance(desired_config, dict):
                return None
            if not desired_config.get("customBossActive"):
                return None
            if win_start_ms <= int(now_ms) < win_end_ms:
                return ExclusiveWindowSpec(
                    owner_module_id=self.descriptor.module_id,
                    window_end_ms=win_end_ms,
                    block_periodic_reload=True,
                    reason="自定义首领战独占期",
                )
            return None

    class _NormalOtherModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="custom.normal",
            target_card="资源",
            capability_id="",
        )

        def __init__(self) -> None:
            self.units = (
                _NoopTask(
                    TaskDescriptor(
                        task_id="custom.normal:boot",
                        display_name="普通建账",
                        role=TaskRole.BOOTSTRAP,
                        default_tier=None,
                        default_order=1,
                        leaves_clean_hud=False,
                    )
                ),
                _NoopTask(
                    TaskDescriptor(
                        task_id="custom.normal:p0",
                        display_name="普通P0任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P0,
                        default_order=2,
                        preemptible=True,
                        leaves_clean_hud=False,
                    )
                ),
            )

    reg = ModuleRegistry((_ExclusiveBossModule(), _NormalOtherModule()))
    slots = {
        td.task_id: TaskSlot(descriptor=td, reg_order=idx)
        for idx, td in enumerate(reg.all_tasks())
    }
    policy = PriorityPreemptionPolicy(registry=reg)
    cfg = {"customBossActive": True}
    policy.refresh_priorities(cfg)
    coord = FactWakeupCoordinator(registry=reg, fact_store=FactStore(), policy=policy)

    in_window = win_start_ms + 60_000
    after_window = win_end_ms

    # 1. 策略压制非归属任务，仅放行独占拥有者
    assert policy.is_exclusive_window_active(in_window) is True
    assert policy.is_suppressed_by_exclusive_window("custom.normal:p0", in_window) is True
    assert policy.is_suppressed_by_exclusive_window("custom.bossEvent:fight", in_window) is False
    assert policy.is_suppressed_by_exclusive_window("custom.normal:p0", after_window) is False

    ready_in = policy.select_ready_schedulable_slots(slots, in_window)
    assert [s.descriptor.task_id for s in ready_in] == ["custom.bossEvent:fight"]

    # 2. 独占期强制让权正在运行的同档 P0 非归属任务
    running_p0 = slots["custom.normal:p0"]
    running_p0.is_running = True
    assert policy.should_preempt_running(running_p0, (), now_ms=in_window) is True
    assert policy.should_preempt_running(running_p0, (), now_ms=after_window) is False
    running_p0.is_running = False

    # 3. 独占期屏蔽非归属 bootstrap 且 earliest_any_schedule_wake_ms 对齐 window_end_ms
    assert coord.ready_bootstrap_slots(slots, in_window) == []
    assert [s.descriptor.task_id for s in coord.ready_bootstrap_slots(slots, after_window)] == [
        "custom.normal:boot"
    ]
    slots["custom.normal:p0"].wake_at_ms = in_window + 30_000
    assert coord.earliest_p0_schedule_wake_ms(slots, now_ms=in_window) is None
    assert coord.earliest_any_schedule_wake_ms(slots, now_ms=in_window) == win_end_ms

    # 4. DutyCycleDriver 依据标准独占窗钩子阻止定期重载
    assert (
        DutyCycleDriver.should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg,
            now_ms=in_window,
            registry=reg,
        )
        is False
    )
    assert (
        DutyCycleDriver.should_allow_periodic_reload_for_wave(
            initial_drain_mode="full",
            wake_kind="regular",
            desired_config=cfg,
            now_ms=after_window,
            registry=reg,
        )
        is True
    )


def test_declarative_module_assembly_replaces_include_boolean_flags(tmp_path) -> None:
    """撤销 include_* 装配布尔开关：默认声明式全量放行所有已注册新模块，支持显式排除集（含默认排除 collector）。"""
    import inspect

    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine
    from backend.engine.runtime.session import RealSchedulerConfig

    # 1. RealSchedulerConfig.for_single_module_loop 不再暴露任何 include_* 布尔开关
    sig = inspect.signature(RealSchedulerConfig.for_single_module_loop)
    include_params = [name for name in sig.parameters if name.startswith("include_")]
    assert include_params == [], f"残留 include_* 装配布尔开关: {include_params}"

    # 2. create_app 默认使用声明式全量/排除集装配：任意新注册模块自动纳入，默认排除 island.building:collector
    app = create_app(db_path=tmp_path / "decl.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.allowed_module_ids == ()
    assert policy.allowed_task_ids == ()
    assert policy.is_module_allowed("custom.brandNewModule") is True
    assert policy.is_task_allowed("custom.brandNewModule", "custom.brandNewModule:run") is True
    assert policy.is_task_allowed("island.building", "island.building:facility_bubbles") is True
    assert policy.is_task_allowed("island.building", "island.building:collector") is False
    assert policy.is_task_allowed("island.basic", "island.basic:calibration") is False

    # 3. 显式排除集按模块或任务精确屏蔽，其余已注册模块仍自动放行
    excluded_cfg = RealSchedulerConfig.for_single_module_loop(
        excluded_module_ids=("battle.arena",),
        excluded_task_ids=("island.building:collector", "welfare.daily:evening_tasks"),
    )
    ex_pol = excluded_cfg.cycle_loop_policy
    assert ex_pol is not None
    assert ex_pol.is_module_allowed("battle.arena") is False
    assert ex_pol.is_task_allowed("battle.arena", "battle.arena:sweep") is False
    assert ex_pol.is_task_allowed("welfare.daily", "welfare.daily:evening_tasks") is False
    assert ex_pol.is_task_allowed("welfare.daily", "welfare.daily:idle_chest") is True
    assert ex_pol.is_module_allowed("custom.brandNewModule") is True


def test_real_execution_engine_e2e_custom_module_hooks_and_declarative_assembly(tmp_path) -> None:
    """RealExecutionEngine 端到端验证：自定义模拟模块无需硬编码即被声明式装配并触发全部 4 类标准钩子。"""
    import asyncio
    import numpy as np

    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        CardContribution,
        ExclusiveWindowSpec,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskRole,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.real_engine import RealExecutionEngine
    from backend.engine.runtime.session import RealSchedulerConfig
    from backend.engine.display_sleep_guard import NoopDisplaySleepGuard
    from backend.engine.protocol import EngineSink
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    t0_ms = 1_765_600_000_000
    win_start_ms = t0_ms + 300_000
    win_end_ms = win_start_ms + 600_000
    hook_log: list[tuple[str, str]] = []
    ran_tasks: list[str] = []

    class _MockCustomTask(BaseAutonomousTask):
        def __init__(self, task_id: str, *, tier: PriorityTier = PriorityTier.P2) -> None:
            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=TaskRole.STANDALONE,
                default_tier=tier,
                default_order=10,
                finish_scope=FinishScope.CYCLE,
                leaves_clean_hud=False,
            )

        def on_degradation_cleared(self, ctx: ExecutionContext) -> None:
            hook_log.append(("on_degradation_cleared", self.descriptor.task_id))
            ctx.set_output(f"{self.descriptor.task_id}:cleared", True)

        async def execute(self, ctx, *, entry, session=None):  # type: ignore[override]
            _ = (ctx, entry, session)
            ran_tasks.append(self.descriptor.task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
            )

    class _MockExclusiveModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="custom.e2eExclusive",
            target_card="世界",
            capability_id="",
        )

        def __init__(self) -> None:
            self.units = (_MockCustomTask("custom.e2eExclusive:boss", tier=PriorityTier.P0),)

        def on_human_yield(
            self, ctx: ExecutionContext, *, reason: str = "human_yield"
        ) -> None:
            hook_log.append(("on_human_yield", reason))
            ctx.set_output("custom.e2eExclusive:yielded", reason)

        def build_role_card_contribution(
            self, ctx: ExecutionContext
        ) -> dict[str, object] | None:
            return {
                "guildName": f"E2E联盟-{ctx.account_id}",
                "worldBossText": "自定义钩子已生效",
            }

        def resolve_exclusive_window(
            self, desired_config, now_ms: int
        ) -> ExclusiveWindowSpec | None:
            _ = desired_config
            if win_start_ms <= int(now_ms) < win_end_ms:
                return ExclusiveWindowSpec(
                    owner_module_id=self.descriptor.module_id,
                    window_end_ms=win_end_ms,
                    block_periodic_reload=True,
                    reason="E2E自定义独占窗",
                )
            return None

        def build_card(self, ctx: ExecutionContext) -> CardContribution:
            return CardContribution(
                card_name="世界",
                header_stats=[{"label": "状态", "value": "正常"}],
                latest={"ts": ctx.now_ms(), "status": "info", "title": "E2E", "desc": "ok"},
            )

    class _MockPeerModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="custom.e2ePeer",
            target_card="资源",
            capability_id="",
        )

        def __init__(self) -> None:
            self.units = (_MockCustomTask("custom.e2ePeer:collect", tier=PriorityTier.P2),)

    async def _run() -> None:
        assets = load_static_asset_bundle()
        desired = assets.clone_default_desired_config()
        desired["basic"]["hostingTime"] = "00:00-23:59"

        from backend.vision.calibration import REF_WIN_H, REF_WIN_W

        tpl_store = VisionTemplateStore()
        hud_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 145, 165), dtype=np.uint8)
        for name in tpl_store.clean_hud_anchor_names:
            anchor = tpl_store.get_ui_anchor(name)
            th, tw = anchor.image_bgr.shape[:2]
            cx, cy = anchor.roi.center
            x0 = max(0, min(REF_WIN_W - tw, cx - tw // 2))
            y0 = max(0, min(REF_WIN_H - th, cy - th // 2))
            hud_frame[y0 : y0 + th, x0 : x0 + tw] = anchor.image_bgr
        bundle = build_offline_platform_ports(
            frames=[("hud", hud_frame)],
            template_store=tpl_store,
            start_wall_ms=t0_ms,
            repeat_last=True,
        )
        store = StateStore(tmp_path / "e2e_hooks.db", clock=bundle.clock.now_ms)
        sink = EngineSink(store)
        acc = store.create_account(
            nickname="钩子端到端号",
            channel="微信小游戏",
            server_name="1服",
            server_no=1,
            account_code="hooks_e2e_1",
            sort_order=1,
            default_desired_config=desired,
            default_card_prefs={},
            engine_binding={"engineType": "wechat_vision"},
        )
        aid = int(acc["id"])
        reg = ModuleRegistry((_MockExclusiveModule(), _MockPeerModule()))
        engine = RealExecutionEngine(
            sink,
            module_registry=reg,
            platform_ports=bundle.ports,
            clock=bundle.clock.now_ms,
            enable_background_loop=False,
            scheduler_config=RealSchedulerConfig.for_single_module_loop(
                startup_delay_s=0.0,
                resume_delay_s=0.0,
            ),
            display_sleep_guard=NoopDisplaySleepGuard(),
        )
        await engine.start(aid, desired, config_revision=1)
        # 1. 常规时间窗：两个自定义模块均通过声明式全量装配自动执行
        assert await engine.step_duty_cycle(aid) == "cycled"
        assert "custom.e2eExclusive:boss" in ran_tasks
        assert "custom.e2ePeer:collect" in ran_tasks

        # 2. 角色卡摘要贡献钩子已汇入最新快照 roleCard
        snap = store.get_runtime_snapshot(aid)
        assert snap is not None
        assert snap["roleCard"]["guildName"] == f"E2E联盟-{aid}"
        assert snap["roleCard"]["worldBossText"] == "自定义钩子已生效"

        # 3. 任务降级恢复清理钩子经 engine.clear_task_degradation 触发
        session = engine._sessions[aid]
        assert session.scheduler is not None
        assert session.modular_ctx is not None
        session.scheduler.mark_task_degraded(
            "custom.e2eExclusive:boss",
            reason="测试降级",
            ctx=session.modular_ctx,
            now_ms=bundle.clock.now_ms(),
        )
        cleared = await engine.clear_task_degradation(aid, "custom.e2eExclusive:boss")
        assert cleared["cleared"] is True
        assert cleared["clearedTaskIds"] == ["custom.e2eExclusive:boss"]
        assert ("on_degradation_cleared", "custom.e2eExclusive:boss") in hook_log

        # 4. 人工退让清理钩子经外层护栏恢复链路触发
        await engine._apply_guard_recovery_cleanup(
            session, now_ms=bundle.clock.now_ms(), human_interrupted=True
        )
        assert ("on_human_yield", "human_yield") in hook_log

        # 5. 进入自定义独占窗：仅独占拥有者执行，peer 被标准独占窗机制压制
        ran_tasks.clear()
        bundle.clock.advance(300.0)
        assert await engine.step_duty_cycle(aid) == "cycled"
        assert ran_tasks == ["custom.e2eExclusive:boss"]

        await engine.stop(aid)

    asyncio.run(_run())


def test_ast_architecture_guards_zero_legacy_context_include_flags_and_hardcoded_gameplay() -> None:
    """静态 AST 架构守护：零 as_legacy_cycle_context、零 include_* 装配开关、核心编排层零玩法硬编码。"""
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]

    # 1. backend/ 全仓禁止定义或调用 as_legacy_cycle_context
    legacy_hits: list[str] = []
    for py_path in sorted((repo_root / "backend").rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                node.name == "as_legacy_cycle_context"
            ):
                legacy_hits.append(f"{py_path.relative_to(repo_root)}:{node.lineno} def")
            elif isinstance(node, ast.Attribute) and node.attr == "as_legacy_cycle_context":
                legacy_hits.append(f"{py_path.relative_to(repo_root)}:{node.lineno} attr")
    assert legacy_hits == [], f"backend/ 仍残留 as_legacy_cycle_context: {legacy_hits}"

    # 2. backend/app.py 与 backend/engine/runtime/session.py 禁止任何 include_* 参数或关键字实参
    include_hits: list[str] = []
    for rel in ("backend/app.py", "backend/engine/runtime/session.py"):
        py_path = repo_root / rel
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = [
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                ]
                for arg in all_args:
                    if arg.arg.startswith("include_"):
                        include_hits.append(f"{rel}:{node.lineno} param {arg.arg}")
            elif (
                isinstance(node, ast.keyword)
                and node.arg
                and node.arg.startswith("include_")
                and node.arg != "include_in_schema"
            ):
                include_hits.append(f"{rel}:{node.lineno} kwarg {node.arg}")
    assert include_hits == [], f"仍残留 include_* 装配布尔开关: {include_hits}"

    # 3. 核心编排与驱动层零玩法名/专属清理硬编码
    forbidden_names = {
        "CITY_WAR_WINDOW_START_MIN",
        "CITY_WAR_WINDOW_END_MIN",
        "is_within_city_war_window",
        "is_city_war_exclusive_active",
        "current_city_war_window_end_ms",
        "resolve_enabled_city_war_fleet_indices",
        "invalidate_farm_progress_on_human_yield",
        "invalidate_factory_progress_on_human_yield",
        "invalidate_factory_progress_on_restart",
        "_reset_gather_failure_counters",
        "_FARM_REPLANT_TASK_ID",
        "_FACTORY_PRODUCE_TASK_ID",
        "farm_stage_completed_at_ms",
    }
    forbidden_literals = {
        "island.basic",
        "guild.order",
        "island.cargo",
        "battle.arena",
        "battle.league",
        "cityWar.",
        "cityWar",
    }
    checked_files = (
        "backend/engine/core/card_assembler.py",
        "backend/engine/core/scheduler_policy.py",
        "backend/engine/core/scheduler_coordination.py",
        "backend/engine/core/scheduler.py",
        "backend/engine/core/context.py",
        "backend/engine/core/time_window.py",
        "backend/engine/runtime/duty_cycle_driver.py",
        "backend/engine/runtime/wakeup_aggregator.py",
        "backend/engine/runtime/session.py",
        "backend/engine/real_engine.py",
    )
    hardcode_hits: list[str] = []
    for rel in checked_files:
        py_path = repo_root / rel
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in forbidden_names:
                hardcode_hits.append(f"{rel}:{node.lineno} Def({node.name})")
            elif isinstance(node, ast.Name) and node.id in forbidden_names:
                hardcode_hits.append(f"{rel}:{node.lineno} Name({node.id})")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                hardcode_hits.append(f"{rel}:{node.lineno} Attr({node.attr})")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in forbidden_names:
                        hardcode_hits.append(f"{rel}:{node.lineno} Import({alias.name})")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in forbidden_literals
            ):
                hardcode_hits.append(f"{rel}:{node.lineno} Literal({node.value!r})")
    assert hardcode_hits == [], f"核心引擎层仍残留玩法硬编码: {hardcode_hits}"




