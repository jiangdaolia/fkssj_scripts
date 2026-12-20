"""扁平化五态任务调度内核、共享资源需求账本与子任务粒局部降级底座测试（Ticket #76）。"""

from __future__ import annotations

import pytest


def test_task_descriptor_and_module_registry_index_and_fast_fail_validation() -> None:
    """Seam 1: ModuleRegistry 支持 1:N TaskDescriptor 任务级索引（含同模块多泊位共享 demand_source），并对重复 task_id 与非法元数据快速失败，同时保持 CapabilityModuleId 与旧 7 阶段接口零破坏。"""
    from backend.engine.capabilities import ALL_CAPABILITY_MODULE_IDS
    from backend.engine.core import (
        BaseGameplayModule,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskRole,
    )
    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    class CargoMultiBerthModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )

        def __init__(self) -> None:
            self.units = tuple(
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id=f"island.cargo:berth_{idx}",
                        display_name=f"贸易订单·{idx}号泊位",
                        group_display_name="贸易订单",
                        role=TaskRole.CONSUMER,
                        default_tier=PriorityTier.P1,
                        default_order=10 + idx,
                        priority_group="island.cargo",
                        finish_scope=FinishScope.CYCLE,
                        demand_source="trade",
                        establishes_reservation=True,
                        preemptible=True,
                        leaves_clean_hud=False,
                    )
                )
                for idx in (1, 2, 3)
            )

    class FarmSplitModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.farm",
            target_card="农田",
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:harvest",
                    display_name="农田成熟收割",
                    role=TaskRole.BOOTSTRAP,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                )
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田播种补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crop",),
                    preemptible=True,
                    leaves_clean_hud=False,
                )
            ),
        )

    reg = ModuleRegistry([CargoMultiBerthModule(), FarmSplitModule()])

    # 1. 任务级索引查询完整准确
    assert [t.task_id for t in reg.all_tasks()] == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
        "island.farm:harvest",
        "island.farm:replant",
    ]
    assert [t.task_id for t in reg.bootstrap_tasks()] == ["island.farm:harvest"]
    assert [t.task_id for t in reg.tasks_for_module("island.cargo")] == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
    ]
    assert [t.task_id for t in reg.tasks_for_demand_source("trade")] == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
    ]
    assert [t.task_id for t in reg.tasks_for_priority_group("island.cargo")] == [
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
    ]
    berth_2 = reg.get_task("island.cargo:berth_2")
    assert berth_2 is not None and berth_2.group_display_name == "贸易订单"
    assert reg.module_for_task("island.farm:replant") is reg.get("island.farm")

    # 2. CapabilityModuleId 动态推导与扁平任务索引一致性
    caps = reg.derive_capabilities()
    assert set(caps.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
    assert caps["island.cargo"] == "connected"
    assert caps["island.farm"] == "connected"
    assert len(reg.tasks_for_demand_source("trade")) == 3
    assert reg.demand_source_to_module_id()["trade"] == "island.cargo"

    # 3. 非法 TaskDescriptor 元数据快速失败
    with pytest.raises(ValueError, match="bootstrap"):
        TaskDescriptor(
            task_id="island.basic:calibration",
            display_name="每日减时校准",
            role=TaskRole.BOOTSTRAP,
            default_tier=PriorityTier.P1,
        )

    with pytest.raises(ValueError, match="demand_source"):
        TaskDescriptor(
            task_id="guild.order:recruit",
            display_name="联盟募兵",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
        )

    with pytest.raises(ValueError, match="supplies"):
        TaskDescriptor(
            task_id="island.factory:produce",
            display_name="工厂排产",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P2,
        )

    # 4. 注册期全局重复 task_id、跨模块归属不一致或 priority_group 档位冲突快速失败
    class DuplicateTaskIdModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="welfare.daily", target_card="福利")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="冲突任务",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    leaves_clean_hud=False,
                )
            ),
        )

    with pytest.raises(ValueError, match="island.farm:replant"):
        reg.register(DuplicateTaskIdModule())

    class InconsistentGroupModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="welfare.daily", target_card="福利")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:a",
                    display_name="子任务A",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    priority_group="welfare.group",
                    leaves_clean_hud=False,
                )
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:b",
                    display_name="子任务B",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    priority_group="welfare.group",
                    leaves_clean_hud=False,
                )
            ),
        )

    with pytest.raises(ValueError, match="priority_group"):
        reg.register(InconsistentGroupModule())


async def test_five_state_orthogonal_precedence_bootstrap_bypass_and_preemption_rules(
    tmp_path,
) -> None:
    """Seam 2: 五态正交事实派生（manual_paused > degraded > finished(daily) > waiting_schedule > waiting_resource > ready）、按需 bootstrap（非账本 P0 绕过）、严格跨档 should_preempt、15s 防抖（P0 豁免）、超 15s 超时告警与同档 preempted 优先续跑。"""
    from backend.engine.core import (
        BaseGameplayModule,
        CycleContext,
        FactProvision,
        FactRequirement,
        FactScope,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskEligibility,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
        TaskState,
    )
    from tests.helpers.autonomous_stubs import FunctionTaskUnit
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "sched_slice2.db")
    sink = EngineSink(store)
    default_cfg = load_static_asset_bundle().clone_default_desired_config()
    acc = store.create_account(
        nickname="五态调度测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-2",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=default_cfg,
        default_card_prefs={},
    )

    clock_ms = 1_765_800_000_000  # 2025-12-15T20:00:00+08:00
    execution_trace: list[str] = []
    enabled_flags: dict[str, bool] = {
        "island.basic:calibration": True,
        "island.farm:harvest": True,
        "cityWar.core:battle": False,
        "battle.trial:sweep": True,
        "island.floater:scan": True,
        "welfare.daily:DisabledSub": False,
        "island.gather.salvage:collect": True,
        "welfare.daily:redeem_codes": True,
    }

    def _elig_for(tid: str, default: bool = True):
        return lambda _view: (
            TaskEligibility.runnable() if enabled_flags.get(tid, default) else TaskEligibility.disabled()
        )

    def _exec_basic(ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("island.basic:calibration")
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "test.fact:cal",
                True,
                scope=FactScope.DAILY,
                producer_task_id="island.basic:calibration",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(made_progress=True)

    class BootstrapAndStandaloneProbeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.basic", target_card="登录与连接")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.basic:calibration",
                    display_name="每日减时校准",
                    role=TaskRole.BOOTSTRAP,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    provides_facts=(FactProvision("test.fact:cal", FactScope.DAILY),),
                    leaves_clean_hud=False,
                ),
                eligibility_fn=_elig_for("island.basic:calibration", True),
                execute_fn=_exec_basic,
            ),
        )

    def _exec_farm(ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("island.farm:harvest")
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "test.fact:farm",
                True,
                scope=FactScope.WAVE,
                producer_task_id="island.farm:harvest",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(made_progress=True)

    class FarmBootstrapModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:harvest",
                    display_name="农田收割建账",
                    role=TaskRole.BOOTSTRAP,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(FactProvision("test.fact:farm", FactScope.WAVE),),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_farm,
            ),
        )

    def _exec_city_war(_ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("cityWar.core:battle")
        return TaskExecutionOutcome.completed(made_progress=True)

    class CityWarUrgentModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="cityWar.core", target_card="城战")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="cityWar.core:battle",
                    display_name="20:00 联盟城战",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=_elig_for("cityWar.core:battle", False),
                execute_fn=_exec_city_war,
            ),
        )

    def _exec_trial(_ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("battle.trial:sweep")
        return TaskExecutionOutcome.completed(made_progress=True)

    class TrialModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="battle.trial", target_card="试炼副本")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本扫荡",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_trial,
            ),
        )

    def _exec_floater(ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("island.floater:scan")
        return TaskExecutionOutcome.waiting_schedule(
            wake_at_ms=ctx.now_ms() + 900_000,
            persistent=True,
            made_progress=True,
        )

    class FloaterModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.floater", target_card="资源")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.floater:scan",
                    display_name="外海漂浮物",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_floater,
            ),
        )

    def _exec_welfare_factory(tid: str):
        def _fn(_ctx: CycleContext) -> TaskExecutionOutcome:
            execution_trace.append(tid)
            return TaskExecutionOutcome.completed(made_progress=False)

        return _fn

    class WelfareMultiTaskModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="welfare.daily", target_card="福利")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:redeem_codes",
                    display_name="游戏兑换码",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=_elig_for("welfare.daily:redeem_codes", True),
                execute_fn=_exec_welfare_factory("welfare.daily:redeem_codes"),
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:DisabledSub",
                    display_name="已关闭子任务",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=_elig_for("welfare.daily:DisabledSub", False),
                execute_fn=_exec_welfare_factory("welfare.daily:DisabledSub"),
            ),
        )

    preemption_Scenario: dict[str, object] = {}

    def _exec_salvage(ctx: CycleContext) -> TaskExecutionOutcome:
        execution_trace.append("island.gather.salvage:collect")
        hook = preemption_Scenario.get("during_salvage")
        if callable(hook):
            return hook(ctx)
        return TaskExecutionOutcome.completed(made_progress=True)

    class SalvageDwellProbeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.gather.salvage", target_card="资源")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.salvage:collect",
                    display_name="拾荒补采",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=90,
                    finish_scope=FinishScope.CYCLE,
                    requires_facts=(
                        FactRequirement("test.fact:cal"),
                        FactRequirement("test.fact:farm"),
                    ),
                    supplies_categories=("gatherable",),
                    gather_method="拾荒",
                    preemptible=True,
                    min_dwell_s=15.0,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_salvage,
                has_idle_work_fn=lambda _c: True,
            ),
        )

    registry = ModuleRegistry(
        [
            BootstrapAndStandaloneProbeModule(),
            FarmBootstrapModule(),
            CityWarUrgentModule(),
            TrialModule(),
            FloaterModule(),
            WelfareMultiTaskModule(),
            SalvageDwellProbeModule(),
        ]
    )
    proj = project_scheduling_config(default_cfg, module_registry=registry)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice2",
        desired_config=default_cfg,
        projection=proj,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )

    scheduler = TaskScheduler(registry=registry, clock_fn=lambda: clock_ms)
    await scheduler.hydrate(ctx)

    # 1. 开关关闭的任务不进入活跃调度队列（无 disabled 态）
    snap0 = scheduler.build_scheduler_snapshot(now_ms=clock_ms)
    active_ids = [item["taskId"] for item in snap0["tasks"]]
    assert "welfare.daily:DisabledSub" not in active_ids
    assert "cityWar.core:battle" not in active_ids
    assert scheduler.is_quiescent is False

    # 2. 非账本 P0 任务开启后，即使账本处于 stale 也直接绕过 bootstrap 立即执行！
    enabled_flags["cityWar.core:battle"] = True
    await scheduler.refresh_eligibility(ctx)
    step_p0 = await scheduler.step_once(ctx)
    assert step_p0 is not None
    assert step_p0.task_id == "cityWar.core:battle"
    assert execution_trace == ["cityWar.core:battle"]
    assert scheduler.fact_store.is_fresh("test.fact:cal") is False
    assert scheduler.fact_store.is_fresh("test.fact:farm") is False

    # 3. 验证五态正交派生严格优先序：
    #    manual_paused > degraded > finished(daily) > waiting_schedule > waiting_resource > ready
    # 先跑完 trial（进入 finished(daily)）和 floater（进入 waiting_schedule(now + 15m)）
    step_trial = await scheduler.step_once(ctx)
    assert step_trial is not None and step_trial.task_id == "battle.trial:sweep"
    assert scheduler.get_task_view("battle.trial:sweep").state is TaskState.FINISHED
    assert scheduler.get_task_view("battle.trial:sweep").reason == "daily"

    step_floater = await scheduler.step_once(ctx)
    assert step_floater is not None and step_floater.task_id == "island.floater:scan"
    assert scheduler.get_task_view("island.floater:scan").state is TaskState.WAITING
    assert scheduler.get_task_view("island.floater:scan").reason == "waiting_schedule"

    # 对 floater 同时叠加 degraded 与 manual_paused：
    scheduler.mark_task_degraded(
        "island.floater:scan",
        reason="OCR 临时超时",
        ctx=ctx,
    )
    assert scheduler.get_task_view("island.floater:scan").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.floater:scan").reason == "degraded"

    scheduler.set_task_paused("island.floater:scan", True)
    assert scheduler.get_task_view("island.floater:scan").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.floater:scan").reason == "manual_paused"

    # 解除暂停 -> 回退到 degraded；再解除降级 -> 自动恢复未到期的 waiting_schedule 冷却戳，不丢失正交事实！
    scheduler.set_task_paused("island.floater:scan", False)
    assert scheduler.get_task_view("island.floater:scan").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.floater:scan").reason == "degraded"

    scheduler.clear_task_degradation("island.floater:scan", ctx=ctx)
    floater_view = scheduler.get_task_view("island.floater:scan")
    assert floater_view.state is TaskState.WAITING
    assert floater_view.reason == "waiting_schedule"
    assert floater_view.wake_at_ms == clock_ms + 900_000

    # 对已当日完结的 trial 叠加暂停再解除 -> 仍保持 finished(daily)，不重复扫荡！
    scheduler.set_task_paused("battle.trial:sweep", True)
    assert scheduler.get_task_view("battle.trial:sweep").state is TaskState.SUSPENDED
    scheduler.set_task_paused("battle.trial:sweep", False)
    assert scheduler.get_task_view("battle.trial:sweep").state is TaskState.FINISHED
    assert scheduler.get_task_view("battle.trial:sweep").reason == "daily"

    # 禁止暂停 bootstrap 建账任务
    with pytest.raises(ValueError, match="bootstrap"):
        scheduler.set_task_paused("island.basic:calibration", True)

    # 4. 先跑完 P3 非账本 redeem_codes；随后即将派发 requires_fresh_ledger=True 的 salvage 时，
    #    自动先按序排空 2 项 bootstrap 建账任务使账本刷至 fresh！
    step_redeem = await scheduler.step_once(ctx)
    assert step_redeem is not None and step_redeem.task_id == "welfare.daily:redeem_codes"
    assert scheduler.fact_store.is_fresh("test.fact:cal") is False

    # 在 salvage 运行中验证：
    # - 同档 P3 任务重新就绪绝不触发 should_preempt；
    # - 跨档 P2 任务在 15s 防抖窗内（t+5s）被屏蔽，满 15s（t+16s）触发 should_preempt；
    # - 若耗时超过 15s（如再过 16s 才退出）才退回干净 HUD，记录软抢占超时告警；
    # - 被抢占的 salvage 回 ready(preempted=True)，并在 P3 同档优先于配置顺位更靠前的 redeem_codes 续跑！
    def _salvage_first_run(run_ctx: CycleContext) -> TaskExecutionOutcome:
        nonlocal clock_ms
        run_ctx.mark_dwell_started(now_ms=clock_ms)
        # 同档 P3 任务重激活 -> 同大档绝不抢占
        scheduler.reactivate_cycle_task("welfare.daily:redeem_codes")
        assert run_ctx.should_preempt() is False

        # 跨档 P2 任务重激活（例如调大当日上限重新就绪），但在 15s 防抖窗内（+5s）被防抖保护
        scheduler.clear_daily_finished("battle.trial:sweep")
        clock_ms += 5_000
        assert run_ctx.should_preempt() is False

        # 满 15s 防抖窗后（+11s -> 累计 16s），跨档 P2 正式触发软抢占！
        clock_ms += 11_000
        assert run_ctx.should_preempt() is True

        # 模拟撤回耗时 16s（> 15s 预算）触发超时告警
        clock_ms += 16_000
        return TaskExecutionOutcome.preempted(
            made_progress=True,
            resume_context={"collectedSoFar": 120},
        )

    preemption_Scenario["during_salvage"] = _salvage_first_run

    # step_once 将依次推进：calibration -> harvest -> 账本变 fresh -> salvage 执行并让权
    b1 = await scheduler.step_once(ctx)
    b2 = await scheduler.step_once(ctx)
    assert [b1.task_id, b2.task_id] == ["island.basic:calibration", "island.farm:harvest"]
    assert scheduler.fact_store.is_fresh("test.fact:cal") is True
    assert scheduler.fact_store.is_fresh("test.fact:farm") is True

    s1 = await scheduler.step_once(ctx)
    assert s1 is not None
    assert s1.task_id == "island.gather.salvage:collect"
    assert s1.preempt_timed_out is True
    salvage_after_preempt = scheduler.get_task_view("island.gather.salvage:collect")
    assert salvage_after_preempt.state is TaskState.READY
    assert salvage_after_preempt.reason == "preempted"

    # P2 trial 先执行完毕；随后 P3 中同时有 redeem_codes(default_order=20) 和 salvage(default_order=90, preempted=True)
    # 凭 preempted 标记，salvage 必须在同档 P3 优先于 redeem_codes 续跑，且能读取保存的 resume_context！
    resumed_context_seen: dict[str, object] = {}

    def _salvage_second_run(run_ctx: CycleContext) -> TaskExecutionOutcome:
        nonlocal clock_ms
        resumed_context_seen.update(run_ctx.get_task_resume_context())
        run_ctx.mark_dwell_started(now_ms=clock_ms)
        # 验证 P0 强时效事件永远豁免 15s 防抖窗（仅过 1s 即刻抢占！）
        scheduler.clear_daily_finished("cityWar.core:battle")
        clock_ms += 1_000
        assert run_ctx.should_preempt() is True
        clock_ms += 3_000
        return TaskExecutionOutcome.completed(made_progress=True)

    preemption_Scenario["during_salvage"] = _salvage_second_run

    p2_step = await scheduler.step_once(ctx)
    assert p2_step is not None and p2_step.task_id == "battle.trial:sweep"

    s2 = await scheduler.step_once(ctx)
    assert s2 is not None and s2.task_id == "island.gather.salvage:collect"
    assert s2.preempt_timed_out is False
    assert resumed_context_seen == {"collectedSoFar": 120}

    # 跑完剩余的 P0 cityWar 与 P3 redeem_codes 后，所有任务均在 finished 或 waiting_schedule -> 严格队列静止
    rem1 = await scheduler.step_once(ctx)
    rem2 = await scheduler.step_once(ctx)
    assert [rem1.task_id, rem2.task_id] == ["cityWar.core:battle", "welfare.daily:redeem_codes"]
    assert scheduler.is_quiescent is True
    assert await scheduler.step_once(ctx) is None


async def test_subtask_degradation_isolation_card_alert_aggregation_and_cross_day_guard_recovery(
    tmp_path,
) -> None:
    """Seam 4: 子任务粒局部降级不连坐同模块健康任务、触发 recover_to_clean_hud 钩子、由 CardAssembler 聚合同一卡片下所有降级子任务与建筑生成统一 layout.alert，并支持跨 00:00 自动复检与护栏恢复清临时船期。"""
    from backend.engine.core import (
        BaseGameplayModule,
        CardAssembler,
        CardContribution,
        CycleContext,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
        TaskState,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.safety_runtime import DegradedBuildingRecord
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "sched_slice4.db")
    sink = EngineSink(store)
    cfg = load_static_asset_bundle().clone_default_desired_config()
    acc = store.create_account(
        nickname="子任务降级聚合测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-4",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    # 2025-12-15 23:50:00+08:00 (距离 Asia/Shanghai 00:00 仅 10 分钟)
    clock_ms = 1_765_813_800_000
    executed: list[str] = []
    recovered_hooks: list[str] = []

    from backend.engine.core import WithdrawReason
    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _exec_redeem(_ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("welfare.daily:redeem_codes")
        raise RuntimeError("兑换码输入框识别超时")

    def _exec_idle(ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("welfare.daily:idle_chest")
        return TaskExecutionOutcome.waiting_schedule(
            wake_at_ms=ctx.now_ms() + 18_000_000,  # 5 小时持久化长冷却
            persistent=True,
            made_progress=True,
        )

    def _exec_evening(_ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("welfare.daily:evening_tasks")
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.DAILY,
            made_progress=False,
        )

    def _withdraw_welfare_factory(tid: str):
        def _wd(_ctx: CycleContext, reason: WithdrawReason, _session: object) -> None:
            if reason is WithdrawReason.RECOVERABLE_ERROR:
                recovered_hooks.append(tid)

        return _wd

    class WelfareSubtasksModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="welfare.daily", target_card="福利")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:redeem_codes",
                    display_name="游戏兑换码",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=True,
                ),
                execute_fn=_exec_redeem,
                withdraw_fn=_withdraw_welfare_factory("welfare.daily:redeem_codes"),
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="挂机宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_idle,
                withdraw_fn=_withdraw_welfare_factory("welfare.daily:idle_chest"),
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:evening_tasks",
                    display_name="21:00 晚间任务",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=30,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_evening,
                withdraw_fn=_withdraw_welfare_factory("welfare.daily:evening_tasks"),
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="福利",
                header_stats=[{"label": "晚间任务", "value": "今日已核查"}],
                latest={
                    "ts": ctx.now_ms(),
                    "status": "success",
                    "title": "每日福利巡检完成",
                    "desc": "挂机宝箱已领，晚间任务已核查",
                },
            )

    def _exec_berth_1(_ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("island.cargo:berth_1")
        raise RuntimeError("1号泊位货箱模板匹配异常")

    def _exec_berth_2(ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("island.cargo:berth_2")
        return TaskExecutionOutcome.waiting_schedule(
            wake_at_ms=ctx.now_ms() + 1_800_000,
            persistent=False,
            made_progress=True,
        )

    class CargoEphemeralScheduleModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单·1号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    priority_group="island.cargo",
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_berth_1,
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_2",
                    display_name="贸易订单·2号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_berth_2,
            ),
        )

    def _exec_fac_degrade(ctx: CycleContext) -> TaskExecutionOutcome:
        executed.append("island.factory:produce")
        ctx.degradation.mark_degraded(
            DegradedBuildingRecord(
                building_name="材料厂",
                module_card="工厂",
                reason="建筑气泡被遮挡",
                stage="factory_loop",
                recorded_at_ms=ctx.now_ms(),
            )
        )
        raise RuntimeError("建材厂面板切换超时")

    class FactoryWithBuildingAndTaskDegradeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_fac_degrade,
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="工厂",
                header_stats=[{"label": "已巡检", "value": "13/15"}],
            )

    reg = ModuleRegistry(
        [
            CargoEphemeralScheduleModule(),
            FactoryWithBuildingAndTaskDegradeModule(),
            WelfareSubtasksModule(),
        ]
    )
    proj = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice4",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    scheduler = TaskScheduler(registry=reg, clock_fn=lambda: clock_ms)
    await scheduler.hydrate(ctx)
    await scheduler.drain_until_quiescent(ctx)

    # 1. 子任务粒隔离：berth_1 降级不连坐 berth_2；redeem_codes 降级不连坐 idle_chest 与 evening_tasks！
    assert recovered_hooks == ["welfare.daily:redeem_codes"]
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("island.cargo:berth_1").reason == "degraded"
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.WAITING
    assert scheduler.get_task_view("island.cargo:berth_2").reason == "waiting_schedule"

    assert scheduler.get_task_view("welfare.daily:redeem_codes").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("welfare.daily:redeem_codes").reason == "degraded"
    assert scheduler.get_task_view("welfare.daily:idle_chest").state is TaskState.WAITING
    assert scheduler.get_task_view("welfare.daily:idle_chest").reason == "waiting_schedule"
    assert scheduler.get_task_view("welfare.daily:evening_tasks").state is TaskState.FINISHED
    assert scheduler.get_task_view("welfare.daily:evening_tasks").reason == "daily"
    assert ctx.degradation.is_module_degraded("welfare.daily") is False

    # 2. CardAssembler 自动聚合同一业务卡片下全部降级子任务与建筑生成统一 layout.alert 横幅
    #    （即使 island.cargo.build_card 返回 None，仍能生成带降级告警横幅的贸易港口卡片！）
    assembler = CardAssembler(reg)
    cards = assembler.assemble_cards(ctx)

    welfare_alert = cards["福利"]["layout"]["alert"]
    assert welfare_alert["type"] == "warning"
    assert "welfare.daily:redeem_codes" in welfare_alert["message"]
    assert "兑换码输入框识别超时" in welfare_alert["message"]

    factory_alert = cards["工厂"]["layout"]["alert"]
    assert factory_alert["type"] == "warning"
    assert "island.factory:produce" in factory_alert["message"]
    assert "材料厂" in factory_alert["message"]

    cargo_alert = cards["贸易港口"]["layout"]["alert"]
    assert cargo_alert["type"] == "warning"
    assert "island.cargo:berth_1" in cargo_alert["message"]

    # 3. 人工退让恢复清场（clear_ephemeral_schedules=True）：
    #    清除贸易船非持久化内存返航倒计时（berth_2 退回 ready），严格保留 5h 宝箱持久化冷却与未跨日降级/当日完结
    clock_ms += 60_000  # 23:51:00
    scheduler.on_guard_recovered(
        now_ms=clock_ms,
        clear_ephemeral_schedules=True,
        ctx=ctx,
    )
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.READY
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.SUSPENDED
    assert scheduler.get_task_view("welfare.daily:idle_chest").state is TaskState.WAITING
    assert scheduler.get_task_view("welfare.daily:evening_tasks").state is TaskState.FINISHED

    # 4. 跨 Asia/Shanghai 00:00 常规唤醒：自动解除前一日子任务降级与 finished(daily)，但严格保留未到期的 5h 宝箱冷却！
    clock_ms += 20 * 60_000  # 次日 00:11:00+08:00
    scheduler.on_wake_tick(now_ms=clock_ms, is_regular_wake=True, ctx=ctx)
    assert scheduler.get_task_view("welfare.daily:redeem_codes").state is TaskState.READY
    assert scheduler.get_task_view("welfare.daily:evening_tasks").state is TaskState.READY
    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.READY
    assert scheduler.get_task_view("welfare.daily:idle_chest").state is TaskState.WAITING
    assert ctx.degradation.is_task_degraded("welfare.daily:redeem_codes") is False


async def test_hot_reload_config_update_p2_opportunistic_fallback_fifo_tiebreak_and_p0_wake_query(
    tmp_path,
) -> None:
    """Seam 5: 覆盖移出 demandPriority 落入 P2 仅消耗自由库存、受继承产供跨来源顺位排序、FIFO/task_id 兜底序、合并进港 peer_outcomes、活跃期 apply_config_update 热更新抢占与仅 P0 定时唤醒查询。"""
    import copy

    from backend.engine.core import (
        BaseGameplayModule,
        CycleContext,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskEligibility,
        TaskExecutionOutcome,
        TaskRole,
        TaskScheduler,
        TaskState,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "sched_slice5.db")
    sink = EngineSink(store)
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["orderShortageMode"] = "produce"
    # 故意把 resident 从 demandPriority 移除，但保持 resident.enabled = True -> 应自动落入 P2 末尾且不建立刚性拆解
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 0
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "factory"]
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "factory"]

    acc = store.create_account(
        nickname="热更新与边界测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-5",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )

    clock_ms = 1_765_800_000_000
    extra_enabled = {"cityWar.core:battle": False}

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _exec_cargo_merge(ctx: CycleContext) -> TaskExecutionOutcome:
        assert ctx.demand_table is not None
        ctx.demand_table.set_demands("island.cargo:berth_1", {"烤鱼": 1})
        return TaskExecutionOutcome.waiting_schedule(
            wake_at_ms=ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="缺烤鱼×1",
            peer_outcomes={
                "island.cargo:berth_2": TaskExecutionOutcome.waiting_schedule(
                    wake_at_ms=ctx.now_ms() + 600_000,
                    persistent=False,
                    made_progress=True,
                )
            },
        )

    class CargoTwoBerthsMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单·1号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    priority_group="island.cargo",
                    panel_group="island.cargo:port",
                    demand_source="trade",
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_cargo_merge,
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_2",
                    display_name="贸易订单·2号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    panel_group="island.cargo:port",
                    demand_source="trade",
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_cargo_merge,
            ),
        )

    def _exec_guild(ctx: CycleContext) -> TaskExecutionOutcome:
        assert ctx.demand_table is not None
        ctx.demand_table.set_demands("guild.order:recruit", {"布匹": 1})
        return TaskExecutionOutcome.waiting_schedule(
            wake_at_ms=ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="缺布匹×1",
        )

    class GuildMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="guild.order", target_card="联盟", demand_source="guild")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="guild.order:recruit",
                    display_name="联盟募兵",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    demand_source="guild",
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_guild,
            ),
        )

    class ResidentOpportunisticMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.resident",
            target_card="居民需求",
            demand_source="resident",
            establishes_reservation=False,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.resident:deliver",
                    display_name="居民订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=30,
                    demand_source="resident",
                    establishes_reservation=False,
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _c: TaskExecutionOutcome.completed(made_progress=False),
            ),
        )

    class SalvageMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.gather.salvage", target_card="资源")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.salvage:collect",
                    display_name="拾荒补采",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=80,  # default_order 比钓鱼(85)更靠前
                    supplies_categories=("gatherable",),
                    gather_method="拾荒",
                    preemptible=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _c: TaskExecutionOutcome.completed(made_progress=False),
            ),
        )

    class FishingMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.gather.fishing", target_card="资源")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.fishing:collect",
                    display_name="钓鱼补采",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=85,
                    supplies_categories=("gatherable",),
                    gather_method="钓鱼",
                    preemptible=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _c: TaskExecutionOutcome.completed(made_progress=False),
            ),
        )

    async def _exec_a_task(ctx: CycleContext) -> TaskExecutionOutcome:
        # 运行期间热更新开启 P0 城战任务 -> 立即触发跨档软抢占！
        extra_enabled["cityWar.core:battle"] = True
        new_cfg = copy.deepcopy(ctx.desired_config)
        new_proj = project_scheduling_config(new_cfg, module_registry=reg)
        await scheduler.apply_config_update(
            ctx,
            desired_config=new_cfg,
            projection=new_proj,
            changed_task_ids=("welfare.daily:z_task",),
        )
        assert ctx.should_preempt() is True
        return TaskExecutionOutcome.preempted()

    class TieBreakStandaloneMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="welfare.daily", target_card="福利")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:z_task",
                    display_name="同序Z",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=50,
                    preemptible=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _c: TaskExecutionOutcome.completed(made_progress=True),
            ),
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="welfare.daily:a_task",
                    display_name="同序A",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=50,
                    preemptible=True,
                    leaves_clean_hud=False,
                ),
                execute_fn=_exec_a_task,
            ),
        )

    class CityWarP0ScheduleMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="cityWar.core", target_card="城战")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="cityWar.core:battle",
                    display_name="城战定时",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=10,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=lambda _v: (
                    TaskEligibility.runnable()
                    if extra_enabled["cityWar.core:battle"]
                    else TaskEligibility.disabled()
                ),
                execute_fn=lambda c: TaskExecutionOutcome.waiting_schedule(
                    wake_at_ms=c.now_ms() + 180_000,
                    persistent=True,
                ),
            ),
        )

    class FactorySupplyMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _c: TaskExecutionOutcome.completed(made_progress=False),
            ),
        )

    reg = ModuleRegistry(
        [
            CargoTwoBerthsMod(),
            GuildMod(),
            ResidentOpportunisticMod(),
            FactorySupplyMod(),
            SalvageMod(),
            FishingMod(),
            TieBreakStandaloneMod(),
            CityWarP0ScheduleMod(),
        ]
    )
    proj = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-slice5",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"木材": 20}, in_progress={})
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: clock_ms)
    await scheduler.hydrate(ctx)

    # 1. 从 demandPriority 移除但开关仍开的 resident 自动落入 P2 末尾，且绝不触发任何跨模块提权
    res_view = scheduler.get_task_view("island.resident:deliver")
    assert res_view.configured_tier is PriorityTier.P2
    assert scheduler.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P3

    # 2. 执行 berth_1（写模块需求表并顺手通过 peer_outcomes 将 berth_2 置为 waiting_schedule）与 guild.order
    r1 = await scheduler.step_once(ctx)
    assert r1.task_id == "island.cargo:berth_1"
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.WAITING
    assert scheduler.get_task_view("island.cargo:berth_2").reason == "waiting_schedule"
    # P1 的船期定时绝不计入 P0 休眠截断
    assert scheduler.earliest_p0_schedule_wake_ms(now_ms=clock_ms) is None

    r2 = await scheduler.step_once(ctx)
    assert r2.task_id == "guild.order:recruit"

    # 3. ADR-0027 Contract 阶段：零跨模块优先级继承！工厂保持 P2、钓鱼与拾荒保持 P3；
    #    同时 build_scheduler_snapshot 输出按 demandPriority 排序的 moduleDemandTable，无废弃字段。
    snap_mid = scheduler.build_scheduler_snapshot(now_ms=clock_ms)
    assert "ledgerFreshness" not in snap_mid
    assert [row["sourceId"] for row in snap_mid["moduleDemandTable"]] == [
        "island.cargo:berth_1",
        "guild.order:recruit",
    ]
    assert [row["demands"] for row in snap_mid["moduleDemandTable"]] == [
        {"烤鱼": 1},
        {"布匹": 1},
    ]
    p1_ready = [
        t["taskId"]
        for t in snap_mid["tasks"]
        if t["effectiveTier"] == "P1" and t["state"] == "ready"
    ]
    assert p1_ready == []
    assert scheduler.get_task_view("island.factory:produce").effective_tier is PriorityTier.P2
    assert scheduler.get_task_view("island.gather.fishing:collect").effective_tier is PriorityTier.P3
    assert scheduler.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P3

    # 4. 按静态档位顺序依次执行 P2(factory -> resident) 与 P3 前两项(a_task/z_task 待后测，先跑 P2 完结)：
    s_fact = await scheduler.step_once(ctx)
    s_res = await scheduler.step_once(ctx)
    assert [s_fact.task_id, s_res.task_id] == [
        "island.factory:produce",
        "island.resident:deliver",
    ]

    # 此刻 P3 中 a_task 与 z_task (default_order=50) 排在 salvage(80)/fishing(85) 之前，且按 task_id 字典序 a_task 在前
    p3_same_ts = [
        t["taskId"]
        for t in scheduler.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if t["effectiveTier"] == "P3" and t["state"] == "ready"
    ]
    assert p3_same_ts == [
        "welfare.daily:a_task",
        "welfare.daily:z_task",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
    ]

    # 让 a_task 暂停再于 clock_ms + 500 恢复，使 z_task 的 ready_since_ms 更早 -> 按就绪 FIFO z_task 排在 a_task 之前！
    scheduler.set_task_paused("welfare.daily:a_task", True, now_ms=clock_ms)
    clock_ms += 500
    scheduler.set_task_paused("welfare.daily:a_task", False, now_ms=clock_ms)
    p3_fifo = [
        t["taskId"]
        for t in scheduler.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if t["effectiveTier"] == "P3" and t["state"] == "ready"
    ]
    assert p3_fifo == [
        "welfare.daily:z_task",
        "welfare.daily:a_task",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
    ]

    # 先跑 z_task（进入 finished(cycle)），再跑 a_task（运行中热更新开启 P0 城战并重激活 z_task）
    z_step = await scheduler.step_once(ctx)
    assert z_step.task_id == "welfare.daily:z_task"
    assert scheduler.get_task_view("welfare.daily:z_task").state is TaskState.FINISHED

    clock_ms += 1_000
    a_step = await scheduler.step_once(ctx)
    assert a_step.task_id == "welfare.daily:a_task"
    assert a_step.reason_after == "preempted"
    # 热更新后 z_task 已从 finished(cycle) 重激活回 ready，且 P0 城战已在队首！
    assert scheduler.get_task_view("welfare.daily:z_task").state is TaskState.READY

    cw_step = await scheduler.step_once(ctx)
    assert cw_step.task_id == "cityWar.core:battle"
    assert scheduler.earliest_p0_schedule_wake_ms(now_ms=clock_ms) == clock_ms + 180_000


def test_lightweight_shared_resource_ledger_physical_observation_and_snapshot_contract() -> None:
    """Contract 阶段（#207）：SharedResourceLedger 仅保留轻量化会话物理库存/在产/空槽/秒产观测存储，TaskScheduler 快照输出 moduleDemandTable 且零废弃联动字段。"""
    import json

    from backend.engine.core import (
        ModuleDemandTable,
        ModuleRegistry,
        SharedResourceLedger,
        TaskScheduler,
    )

    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(
        stock={"布匹": 5, "木材": 120},
        in_progress={"烤鱼": 2},
        free_slots_by_building={"材料厂": 3},
        seed_stock_cap=50,
        effective_instant_items={"布匹"},
    )
    assert ledger.stock == {"布匹": 5, "木材": 120}
    assert ledger.in_progress == {"烤鱼": 2}
    assert ledger.free_slots_by_building == {"材料厂": 3}
    assert ledger.seed_stock_cap == 50
    assert ledger.effective_instant_items == frozenset({"布匹"})

    # 外部消耗回调与增量/实测覆写
    consumed_callbacks: list[dict[str, int]] = []
    ledger.bind_factory_progress_consumer(lambda consumed: consumed_callbacks.append(dict(consumed)))
    ledger.apply_external_consumption({"布匹": 2})
    assert consumed_callbacks == [{"布匹": 2}]
    assert ledger.stock["布匹"] == 5  # apply_external_consumption 仅同步通知工厂进度账本

    ledger.observe_live_stock("布匹", 10)
    assert ledger.stock["布匹"] == 10
    ledger.record_stock_delta({"木材": -20, "海藻酒": 1})
    assert ledger.stock["木材"] == 100
    assert ledger.stock["海藻酒"] == 1

    # TaskScheduler 快照契约：包含 moduleDemandTable，彻底不包含 ledgerFreshness / inheritedFrom / unmetReasons
    demand_table = ModuleDemandTable()
    demand_table.set_demands("island.cargo:berth_1", {"布匹": 4}, demand_source="trade")
    demand_table.set_demands("guild.order:recruit", {"海藻酒": 2}, demand_source="guild")
    scheduler = TaskScheduler(
        registry=ModuleRegistry(),
        ledger=ledger,
        demand_table=demand_table,
        clock_fn=lambda: 1_700_000_000_000,
    )
    snap = scheduler.build_scheduler_snapshot(now_ms=1_700_000_000_000)
    serialized = json.loads(json.dumps(snap))
    assert "ledgerFreshness" not in serialized
    assert isinstance(serialized["moduleDemandTable"], list)
    assert {r["sourceId"] for r in serialized["moduleDemandTable"]} == {
        "island.cargo:berth_1",
        "guild.order:recruit",
    }
    for task_item in serialized["tasks"]:
        assert "inheritedFrom" not in task_item
        assert "unmetReasons" not in task_item



