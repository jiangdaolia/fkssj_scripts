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
    assert scheduler.ledger_freshness == "stale"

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
    assert scheduler.ledger_freshness == "stale"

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
    assert scheduler.ledger_freshness == "fresh"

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


def test_shared_resource_ledger_four_layer_source_rank_propagation_and_dynamic_recompute() -> None:
    """Seam 3a: 共享资源账本以规范 task_id 为键（三船按少缺箱->紧迫度->泊位号预留）、沿四层配方 DAG 传播最高来源顺位，并在 OCR 真值覆写与 demandPriority 换序时确定性全量重算。"""
    from backend.engine.core import (
        BaseGameplayModule,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskRole,
    )
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    class EconomyContractModuleSet:
        @staticmethod
        def build_registry() -> ModuleRegistry:
            class CargoMod(BaseGameplayModule):
                descriptor = ModuleDescriptor(
                    module_id="island.cargo",
                    target_card="贸易港口",
                    demand_source="trade",
                    establishes_reservation=True,
                )
                units = tuple(
                    FunctionTaskUnit(
                        TaskDescriptor(
                            task_id=f"island.cargo:berth_{i}",
                            display_name=f"贸易订单·{i}号泊位",
                            group_display_name="贸易订单",
                            role=TaskRole.CONSUMER,
                            default_tier=PriorityTier.P1,
                            default_order=10 + i,
                            priority_group="island.cargo",
                            finish_scope=FinishScope.CYCLE,
                            demand_source="trade",
                            establishes_reservation=True,
                            leaves_clean_hud=False,
                        )
                    )
                    for i in (1, 2, 3)
                )

            class GuildMod(BaseGameplayModule):
                descriptor = ModuleDescriptor(
                    module_id="guild.order",
                    target_card="联盟",
                    demand_source="guild",
                    establishes_reservation=True,
                )
                units = (
                    FunctionTaskUnit(
                        TaskDescriptor(
                            task_id="guild.order:recruit",
                            display_name="联盟募兵",
                            role=TaskRole.CONSUMER,
                            default_tier=PriorityTier.P1,
                            default_order=20,
                            finish_scope=FinishScope.DAILY,
                            demand_source="guild",
                            establishes_reservation=True,
                            leaves_clean_hud=False,
                        )
                    ),
                )

            class ResidentMod(BaseGameplayModule):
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
                            finish_scope=FinishScope.DAILY,
                            demand_source="resident",
                            establishes_reservation=False,
                            leaves_clean_hud=False,
                        )
                    ),
                )

            class FarmMod(BaseGameplayModule):
                descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")
                units = (
                    FunctionTaskUnit(
                        TaskDescriptor(
                            task_id="island.farm:replant",
                            display_name="农田补种",
                            role=TaskRole.PRODUCER,
                            default_tier=PriorityTier.P2,
                            default_order=10,
                            supplies_categories=("crop",),
                            leaves_clean_hud=False,
                        )
                    ),
                )

            class FactoryMod(BaseGameplayModule):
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
                        )
                    ),
                )

            return ModuleRegistry([CargoMod(), GuildMod(), ResidentMod(), FarmMod(), FactoryMod()])

    reg = EconomyContractModuleSet.build_registry()
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["orderShortageMode"] = "produce"
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 1
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident", "factory"]

    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    ledger.set_inventory_snapshot(
        stock={"布匹": 3, "烤鱼": 3, "绿洲原种": 2000},
        in_progress={},
    )
    ledger.mark_fresh()

    # berth_2 仅缺 1 箱（优先级高于缺 2 箱的 berth_1），berth_1 缺 2 箱
    ledger.set_task_demands(
        "island.cargo:berth_1",
        {"布匹": 2, "烤鱼": 2},
        require_full_completion=True,
        reservation_rank_key=(2, 600_000, 1),
    )
    ledger.set_task_demands(
        "island.cargo:berth_2",
        {"布匹": 2, "海藻酒": 1},
        require_full_completion=True,
        reservation_rank_key=(1, 900_000, 2),
    )
    ledger.set_task_demands(
        "guild.order:recruit",
        {"布匹": 2, "玉米": 5},
        require_full_completion=True,
    )
    ledger.set_task_demands(
        "island.resident:deliver",
        {"烤鱼": 2},
        require_full_completion=False,
    )

    plan = ledger.gap_plan
    assert plan is not None
    assert plan.evaluated_sources == (
        "island.cargo:berth_2",
        "island.cargo:berth_1",
        "guild.order:recruit",
        "island.resident:deliver",
    )

    # 1. 预留与自由库存铁律：berth_2 锁 2 布匹，berth_1 锁剩余 1 布匹 + 2 烤鱼；
    #    剩余 1 烤鱼受 resident.stockThreshold=1 保护，resident 消费为 0
    assert plan.reservations_by_source["island.cargo:berth_2"] == {"布匹": 2}
    assert plan.reservations_by_source["island.cargo:berth_1"] == {"布匹": 1, "烤鱼": 2}
    assert "guild.order:recruit" not in plan.reservations_by_source
    assert plan.resident_consumed_inventory == {}
    assert ledger.should_wake_consumer("island.cargo:berth_1") is False
    assert ledger.should_wake_consumer("island.cargo:berth_2") is False

    # 2. 四层配方 DAG 来源顺位传播：
    #    海藻酒(rank 0: berth_2) -> 酒精(rank 0) -> 小麦(rank 0, 1 块地) -> 小麦种子(rank 0, 耗 1700 原种，库存 2000 覆盖)
    #    布匹(berth_1 缺 1 + guild 缺 2 -> rank 1: berth_1) -> 碎布 x 60 (继承最高来源顺位 rank 1)
    #    玉米(guild 缺 5 -> rank 2, 1 块地) -> 玉米种子(rank 2) -> 绿洲原种(需 1800 - 剩 300 = 净缺 1500, rank 2)
    assert plan.item_best_source_rank["海藻酒"] == 0
    assert plan.item_best_source_rank["酒精"] == 0
    assert plan.item_best_source_rank["小麦"] == 0
    assert plan.item_best_source_rank["小麦种子"] == 0
    assert plan.item_best_source_rank["海藻"] == 0
    assert plan.item_best_source_rank["玻璃"] == 0
    assert plan.item_sources["小麦种子"] == ("island.cargo:berth_2",)

    assert plan.factory_net_gaps["布匹"] == 3
    assert plan.item_best_source_rank["布匹"] == 1
    assert plan.item_sources["布匹"] == ("island.cargo:berth_1", "guild.order:recruit")
    assert plan.gatherable_net_gaps["碎布"] == 60
    assert plan.item_best_source_rank["碎布"] == 1

    assert plan.restricted_raw_needs == {"绿洲原种": 1500}
    assert plan.item_best_source_rank["绿洲原种"] == 2
    assert plan.item_sources["绿洲原种"] == ("guild.order:recruit",)

    # 3. 实机 OCR owned 真值覆写：读到布匹实有 5 -> berth_2(2) + berth_1(2) 全部锁满，berth_1 整船凑齐可唤醒！
    #    同时布匹剩余缺口仅剩 guild 的 1 匹，来源顺位立即从 rank 1 退回 rank 2 (guild.order:recruit)
    changed = ledger.observe_live_stock("布匹", 5)
    assert changed is True
    plan_after_ocr = ledger.gap_plan
    assert plan_after_ocr.reservations_by_source["island.cargo:berth_1"] == {"布匹": 2, "烤鱼": 2}
    assert plan_after_ocr.reservations_by_source["guild.order:recruit"] == {"布匹": 1}
    assert ledger.should_wake_consumer("island.cargo:berth_1") is True
    assert plan_after_ocr.factory_net_gaps["布匹"] == 1
    assert plan_after_ocr.item_best_source_rank["布匹"] == 2
    assert plan_after_ocr.item_sources["布匹"] == ("guild.order:recruit",)

    # 4. 热更新调整 demandPriority 将 guild 调至 trade 之前 -> 全量重算收回低优预留给 guild
    cfg["island"]["factory"]["demandPriority"] = ["guild", "trade", "resident", "factory"]
    cfg["island"]["farm"]["demandPriority"] = ["guild", "trade", "resident", "factory"]
    proj_swapped = project_scheduling_config(cfg, module_registry=reg)
    ledger.update_projection(proj_swapped, desired_config=cfg)
    plan_swapped = ledger.gap_plan
    assert plan_swapped.reservations_by_source["guild.order:recruit"] == {"布匹": 2}
    assert plan_swapped.reservations_by_source["island.cargo:berth_2"] == {"布匹": 2}
    assert plan_swapped.reservations_by_source["island.cargo:berth_1"] == {"布匹": 1, "烤鱼": 2}
    assert ledger.should_wake_consumer("island.cargo:berth_1") is False


async def test_priority_inheritance_p1_cap_instant_revocation_and_six_deadlock_reason_codes(
    tmp_path,
) -> None:
    """Seam 3b: 纯派生 P1 封顶优先级继承（源冻结/关开关瞬间回落）、P1 消费先于受继承产供及自底向上排序（补采->农田->工厂），以及全部 6 类不可满足原因码静默收敛至队列静止防死锁。"""
    import copy

    from backend.engine.core import (
        BaseGameplayModule,
        CycleContext,
        FinishScope,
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
        UnsatisfiableReason,
    )
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "sched_slice3b.db")
    sink = EngineSink(store)
    base_cfg = load_static_asset_bundle().clone_default_desired_config()
    base_cfg["island"]["cargo"] = True
    base_cfg["guild"]["enabled"] = True
    base_cfg["guild"]["order"] = True
    base_cfg["guild"]["orderShortageMode"] = "produce"
    base_cfg["island"]["resident"]["enabled"] = True
    base_cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    base_cfg["island"]["factory"]["enabled"] = True
    base_cfg["island"]["factory"]["produce"] = True
    base_cfg["island"]["factory"]["demandProduce"] = True
    base_cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    base_cfg["island"]["farm"]["enabled"] = True
    base_cfg["island"]["farm"]["plantingEnabled"] = True
    base_cfg["island"]["farm"]["plantMode"] = "demand"
    base_cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident", "factory"]

    acc = store.create_account(
        nickname="继承与防死锁测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="sched-3b",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=base_cfg,
        default_card_prefs={},
    )

    clock_ms = 1_765_800_000_000
    switches: dict[str, bool] = {
        "island.cargo:berth_1": True,
        "guild.order:recruit": True,
        "island.resident:deliver": True,
        "island.farm:replant": True,
        "island.factory:produce": True,
        "island.gather.salvage:collect": True,
        "island.gather.fishing:collect": True,
        "island.gather.diving:collect": True,
    }
    handlers: dict[str, object] = {}

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _make_module(mod_id: str, card: str, tasks: tuple[TaskDescriptor, ...], ds: str | None = None, res: bool = True):
        built_units = []
        for tdesc in tasks:
            tid = tdesc.task_id

            def _make_exec(bound_tid: str):
                def _exec(ctx: CycleContext) -> TaskExecutionOutcome:
                    fn = handlers.get(bound_tid)
                    if callable(fn):
                        return fn(ctx)
                    return TaskExecutionOutcome.completed(made_progress=False)

                return _exec

            def _make_elig(bound_tid: str):
                return lambda _v: (
                    TaskEligibility.runnable() if switches.get(bound_tid, True) else TaskEligibility.disabled()
                )

            built_units.append(
                FunctionTaskUnit(
                    tdesc,
                    eligibility_fn=_make_elig(tid),
                    execute_fn=_make_exec(tid),
                )
            )

        class _DynamicMod(BaseGameplayModule):
            descriptor = ModuleDescriptor(
                module_id=mod_id,
                target_card=card,
                demand_source=ds,
                establishes_reservation=res,
            )
            units = tuple(built_units)

        return _DynamicMod()

    reg = ModuleRegistry(
        [
            _make_module(
                "island.cargo",
                "贸易港口",
                (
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
                        establishes_reservation=True,
                        leaves_clean_hud=False,
                    ),
                ),
                ds="trade",
                res=True,
            ),
            _make_module(
                "guild.order",
                "联盟",
                (
                    TaskDescriptor(
                        task_id="guild.order:recruit",
                        display_name="联盟募兵",
                        role=TaskRole.CONSUMER,
                        default_tier=PriorityTier.P1,
                        default_order=20,
                        finish_scope=FinishScope.DAILY,
                        demand_source="guild",
                        establishes_reservation=True,
                        leaves_clean_hud=False,
                    ),
                ),
                ds="guild",
                res=True,
            ),
            _make_module(
                "island.resident",
                "居民需求",
                (
                    TaskDescriptor(
                        task_id="island.resident:deliver",
                        display_name="居民订单",
                        role=TaskRole.CONSUMER,
                        default_tier=PriorityTier.P1,
                        default_order=30,
                        finish_scope=FinishScope.DAILY,
                        demand_source="resident",
                        establishes_reservation=False,
                        leaves_clean_hud=False,
                    ),
                ),
                ds="resident",
                res=False,
            ),
            _make_module(
                "island.farm",
                "农田",
                (
                    TaskDescriptor(
                        task_id="island.farm:replant",
                        display_name="农田补种",
                        role=TaskRole.PRODUCER,
                        default_tier=PriorityTier.P2,
                        default_order=10,
                        supplies_categories=("crop",),
                        leaves_clean_hud=False,
                    ),
                ),
            ),
            _make_module(
                "island.factory",
                "工厂",
                (
                    TaskDescriptor(
                        task_id="island.factory:produce",
                        display_name="工厂排产",
                        role=TaskRole.PRODUCER,
                        default_tier=PriorityTier.P2,
                        default_order=20,
                        supplies_categories=("crafted",),
                        leaves_clean_hud=False,
                    ),
                ),
            ),
            _make_module(
                "island.gather.salvage",
                "资源",
                (
                    TaskDescriptor(
                        task_id="island.gather.salvage:collect",
                        display_name="拾荒补采",
                        role=TaskRole.GATHERER,
                        default_tier=PriorityTier.P3,
                        default_order=80,
                        supplies_categories=("gatherable",),
                        gather_method="拾荒",
                        leaves_clean_hud=False,
                    ),
                ),
            ),
            _make_module(
                "island.gather.fishing",
                "资源",
                (
                    TaskDescriptor(
                        task_id="island.gather.fishing:collect",
                        display_name="钓鱼补采",
                        role=TaskRole.GATHERER,
                        default_tier=PriorityTier.P3,
                        default_order=85,
                        supplies_categories=("gatherable",),
                        gather_method="钓鱼",
                        leaves_clean_hud=False,
                    ),
                ),
            ),
            _make_module(
                "island.gather.diving",
                "资源",
                (
                    TaskDescriptor(
                        task_id="island.gather.diving:collect",
                        display_name="潜水补采",
                        role=TaskRole.GATHERER,
                        default_tier=PriorityTier.P3,
                        default_order=90,
                        supplies_categories=("gatherable",),
                        gather_method="潜水",
                        leaves_clean_hud=False,
                    ),
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # Part A: P1 封顶测试（即便源消费任务被玩家显式置入 P0，产供继承上限仍严格封顶 P1；
    #         除非玩家显式把某产供任务自身配置为 P0）
    # ------------------------------------------------------------------
    cfg_p0 = copy.deepcopy(base_cfg)
    cfg_p0["basic"]["taskPriorities"] = {
        "P0": ["island.cargo", "island.gather.fishing:collect"],
        "P1": ["guild.order:recruit", "island.resident:deliver"],
        "P2": ["island.farm:replant", "island.factory:produce"],
        "P3": ["island.gather.salvage:collect", "island.gather.diving:collect"],
    }
    proj_p0 = project_scheduling_config(cfg_p0, module_registry=reg)
    ctx_p0 = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-3b-a",
        desired_config=cfg_p0,
        projection=proj_p0,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    ledger_p0 = SharedResourceLedger(
        registry=reg,
        projection=proj_p0,
        desired_config=cfg_p0,
        degradation=ctx_p0.degradation,
    )
    ledger_p0.set_inventory_snapshot(stock={"小麦种子": 2}, in_progress={})
    scheduler_p0 = TaskScheduler(registry=registry if False else reg, ledger=ledger_p0, clock_fn=lambda: clock_ms)
    await scheduler_p0.hydrate(ctx_p0)
    scheduler_p0.mark_ledger_fresh()

    # 处于 P0 的贸易订单缺少酒精(需小麦3 + 玻璃20[潜水] + 木材20[拾荒])
    ledger_p0.set_task_demands(
        "island.cargo:berth_1",
        {"酒精": 1},
        require_full_completion=True,
    )
    # 拾荒/潜水/农田/工厂均被抬升至 P1 顶部（绝不越过 P0！），且显示 inheritedFrom == "贸易订单"；
    # 而被玩家显式配置在 P0 的钓鱼保持配置的 P0
    for sup_tid, base_t in (
        ("island.gather.salvage:collect", PriorityTier.P3),
        ("island.gather.diving:collect", PriorityTier.P3),
        ("island.farm:replant", PriorityTier.P2),
        ("island.factory:produce", PriorityTier.P2),
    ):
        v = scheduler_p0.get_task_view(sup_tid)
        assert v.configured_tier is base_t
        assert v.effective_tier is PriorityTier.P1
        assert v.inherited_from == "贸易订单"
    assert scheduler_p0.get_task_view("island.gather.fishing:collect").effective_tier is PriorityTier.P0

    # P1 档内顺序验证：先跑就绪的消费任务（guild -> resident）完成缺口汇聚，
    # 再按「来源顺位 -> 供应链自底向上（补采 -> 农田 -> 工厂）」运行受继承产供任务！
    snap_p1_order = [
        item["taskId"]
        for item in scheduler_p0.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if item["effectiveTier"] == "P1" and item["state"] == "ready"
    ]
    assert snap_p1_order == [
        "guild.order:recruit",
        "island.resident:deliver",
        "island.gather.salvage:collect",
        "island.gather.diving:collect",
        "island.farm:replant",
        "island.factory:produce",
    ]

    # 一旦贸易订单进入 manual_paused（或 degraded / 关闭开关），预留与缺口立即撤销，上游优先级继承瞬间回落原档位！
    scheduler_p0.set_task_paused("island.cargo", True)
    assert ledger_p0.gap_plan.factory_net_gaps == {}
    for sup_tid, base_t in (
        ("island.gather.salvage:collect", PriorityTier.P3),
        ("island.gather.diving:collect", PriorityTier.P3),
        ("island.farm:replant", PriorityTier.P2),
        ("island.factory:produce", PriorityTier.P2),
    ):
        v_after = scheduler_p0.get_task_view(sup_tid)
        assert v_after.effective_tier is base_t
        assert v_after.inherited_from is None

    # 恢复暂停后重新登记预留（锁定现有小麦种子/布匹），再测试任务降级与开关关闭即时撤销：
    scheduler_p0.set_task_paused("island.cargo", False)
    ledger_p0.set_inventory_snapshot(stock={"布匹": 1}, in_progress={})
    ledger_p0.set_task_demands("island.cargo:berth_1", {"布匹": 2}, require_full_completion=True)
    assert ledger_p0.gap_plan.reservations_by_source.get("island.cargo:berth_1") == {"布匹": 1}
    assert scheduler_p0.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P1

    scheduler_p0.mark_task_degraded("island.cargo:berth_1", reason="港口面板识别异常", ctx=ctx_p0)
    assert "island.cargo:berth_1" not in ledger_p0.gap_plan.reservations_by_source
    assert scheduler_p0.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P3

    scheduler_p0.clear_task_degradation("island.cargo:berth_1", ctx=ctx_p0)
    ledger_p0.set_task_demands("island.cargo:berth_1", {"布匹": 2}, require_full_completion=True)
    assert scheduler_p0.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P1
    switches["island.cargo:berth_1"] = False
    await scheduler_p0.refresh_eligibility(ctx_p0)
    assert "island.cargo:berth_1" not in ledger_p0.gap_plan.reservations_by_source
    assert scheduler_p0.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P3

    # ------------------------------------------------------------------
    # Part B: 全部 6 类不可满足防死锁原因码端到端收敛验证
    # ------------------------------------------------------------------
    switches["island.cargo:berth_1"] = True
    proj_b = project_scheduling_config(base_cfg, module_registry=reg)
    ctx_b = CycleContext.for_snapshot(
        account_id=acc["id"],
        epoch="ep-3b-b",
        desired_config=base_cfg,
        projection=proj_b,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    ledger_b = SharedResourceLedger(
        registry=reg,
        projection=proj_b,
        desired_config=base_cfg,
        degradation=ctx_b.degradation,
    )
    scheduler_b = TaskScheduler(registry=reg, ledger=ledger_b, clock_fn=lambda: clock_ms)
    await scheduler_b.hydrate(ctx_b)
    scheduler_b.mark_ledger_fresh()

    # 先让常态产供任务完成常规首趟排空进入 finished(cycle)，聚焦验证 6 类原因码绝不错误唤醒上下游
    for tid in (
        "island.farm:replant",
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ):
        handlers[tid] = lambda _ctx: TaskExecutionOutcome.completed(made_progress=False)

    # 1) restricted_raw: 玉米 -> 玉米种子 -> 绿洲原种(0 < 1800)
    # 2) stock_cap: 布匹已达库存上限 50，但订单索要 55
    # 3) queue_full: 海产厨房 free_slots=0 且烤鱼未命中秒产
    # 4) in_long_production: 淡水缺 2 且 in_progress["淡水"] == 2
    # 5) producer_unavailable: 切鱼厂被局部降级跳过（鱼片归属切鱼厂）
    from backend.engine.safety_runtime import DegradedBuildingRecord

    ctx_b.degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="切鱼厂",
            module_card="工厂",
            reason="坐标偏移",
            stage="factory_scan",
            recorded_at_ms=clock_ms,
        )
    )
    ledger_b.set_inventory_snapshot(
        stock={"绿洲原种": 0, "布匹": 50, "鱼": 10, "木材": 50},
        in_progress={"淡水": 2},
        free_slots_by_building={"海产厨房": 0},
        effective_instant_items=set(),
    )

    def _cargo_register_five_blocked(run_ctx: CycleContext) -> TaskExecutionOutcome:
        run_ctx.ledger.set_task_demands(
            "island.cargo:berth_1",
            {
                "玉米": 5,      # restricted_raw
                "布匹": 55,     # stock_cap (预留 50，仍缺 5，但已达上限 50)
                "烤鱼": 1,      # queue_full (海产厨房 0 空槽且非秒产)
                "淡水": 2,      # in_long_production (在产 2 覆盖净缺口)
                "生鱼片": 1,    # producer_unavailable (切鱼厂建筑降级)
            },
            require_full_completion=True,
        )
        return TaskExecutionOutcome.waiting_resource()

    handlers["island.cargo:berth_1"] = _cargo_register_five_blocked
    handlers["guild.order:recruit"] = lambda _ctx: TaskExecutionOutcome.completed(made_progress=False)

    # 6) no_progress: 居民订单首次登记缺口 -> 工厂秒产补出淡水 -> 唤醒居民订单但实机提交 0 单(made_progress=False)
    #    必须立即标为 no_progress 停止无限重唤醒！
    resident_runs = 0

    def _resident_handler(run_ctx: CycleContext) -> TaskExecutionOutcome:
        nonlocal resident_runs
        resident_runs += 1
        if resident_runs == 1:
            run_ctx.ledger.set_task_demands(
                "island.resident:deliver",
                {"塑料": 5},
                require_full_completion=False,
            )
            return TaskExecutionOutcome.waiting_resource(made_progress=False)
        # 第二次被唤醒后模拟缺料弹窗 / 0 单提交无进展
        return TaskExecutionOutcome.waiting_resource(made_progress=False)

    def _salvage_supply_plastic(run_ctx: CycleContext) -> TaskExecutionOutcome:
        if run_ctx.ledger.gap_plan and run_ctx.ledger.gap_plan.gatherable_net_gaps.get("塑料", 0) > 0:
            run_ctx.ledger.record_stock_delta({"塑料": 10})
            return TaskExecutionOutcome.completed(made_progress=True)
        return TaskExecutionOutcome.completed(made_progress=False)

    handlers["island.resident:deliver"] = _resident_handler
    handlers["island.gather.salvage:collect"] = _salvage_supply_plastic

    steps = await scheduler_b.drain_until_quiescent(ctx_b, max_steps=30)
    assert len(steps) < 20
    assert scheduler_b.is_quiescent is True
    assert resident_runs == 2

    cargo_view = scheduler_b.get_task_view("island.cargo:berth_1")
    assert cargo_view.state is TaskState.WAITING
    assert cargo_view.reason == "waiting_resource"
    assert cargo_view.unmet_reasons == {
        "玉米": UnsatisfiableReason.RESTRICTED_RAW.value,
        "布匹": UnsatisfiableReason.STOCK_CAP.value,
        "烤鱼": UnsatisfiableReason.QUEUE_FULL.value,
        "淡水": UnsatisfiableReason.IN_LONG_PRODUCTION.value,
        "生鱼片": UnsatisfiableReason.PRODUCER_UNAVAILABLE.value,
    }
    assert "等待物资：" in cargo_view.wait_summary

    res_view = scheduler_b.get_task_view("island.resident:deliver")
    assert res_view.state is TaskState.WAITING
    assert res_view.reason == "waiting_resource"
    assert res_view.unmet_reasons == {"塑料": UnsatisfiableReason.NO_PROGRESS.value}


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
        FinishScope,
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
        ctx.ledger.set_task_demands("island.cargo:berth_1", {"烤鱼": 1}, require_full_completion=True)
        return TaskExecutionOutcome.waiting_resource(
            peer_outcomes={
                "island.cargo:berth_2": TaskExecutionOutcome.waiting_schedule(
                    wake_at_ms=ctx.now_ms() + 600_000,
                    persistent=False,
                    made_progress=True,
                )
            }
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
        ctx.ledger.set_task_demands("guild.order:recruit", {"布匹": 1}, require_full_completion=True)
        return TaskExecutionOutcome.waiting_resource()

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
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    ledger.set_inventory_snapshot(stock={"木材": 20}, in_progress={})
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: clock_ms)
    await scheduler.hydrate(ctx)
    scheduler.mark_ledger_fresh()

    # 1. 从 demandPriority 移除但开关仍开的 resident 自动落入 P2 末尾，仅消耗自由库存且不拆解排产
    res_view = scheduler.get_task_view("island.resident:deliver")
    assert res_view.configured_tier is PriorityTier.P2
    ledger.set_task_demands("island.resident:deliver", {"塑料": 10}, require_full_completion=False)
    assert ledger.gap_plan.gatherable_net_gaps == {}
    assert scheduler.get_task_view("island.gather.salvage:collect").effective_tier is PriorityTier.P3

    # 2. 执行 berth_1（顺手通过 peer_outcomes 将 berth_2 置为 waiting_schedule）与 guild.order
    r1 = await scheduler.step_once(ctx)
    assert r1.task_id == "island.cargo:berth_1"
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.WAITING
    assert scheduler.get_task_view("island.cargo:berth_2").reason == "waiting_schedule"
    # P1 的船期定时绝不计入 P0 休眠截断
    assert scheduler.earliest_p0_schedule_wake_ms(now_ms=clock_ms) is None

    r2 = await scheduler.step_once(ctx)
    assert r2.task_id == "guild.order:recruit"

    # 3. 此时钓鱼承接 trade(rank 0) 烤鱼缺鱼，工厂同样承接 trade(rank 0) 烤鱼制造，拾荒仅承接 guild(rank 1) 布匹缺碎布：
    #    按「继承最高来源顺位 -> 供应链自底向上（补采->农田->工厂）」，顺序为 fishing(rank0,补采) -> factory(rank0,工厂) -> salvage(rank1,补采)！
    p1_ready = [
        t["taskId"]
        for t in scheduler.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if t["effectiveTier"] == "P1" and t["state"] == "ready"
    ]
    assert p1_ready == [
        "island.gather.fishing:collect",
        "island.factory:produce",
        "island.gather.salvage:collect",
    ]

    # 4. 跑完 P1/P2（fishing 无进展后烤鱼收敛，salvage 自动排到 factory 前面，随后 factory 在 P2 完结）：
    s_fish = await scheduler.step_once(ctx)
    s_salv = await scheduler.step_once(ctx)
    s_fact = await scheduler.step_once(ctx)
    assert [s_fish.task_id, s_salv.task_id, s_fact.task_id] == [
        "island.gather.fishing:collect",
        "island.gather.salvage:collect",
        "island.factory:produce",
    ]

    # 此刻 a_task 与 z_task 拥有完全相同的 default_order=50 与 ready_since_ms -> 按 task_id 字典序 a_task 在前
    p3_same_ts = [
        t["taskId"]
        for t in scheduler.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if t["effectiveTier"] == "P3" and t["state"] == "ready"
    ]
    assert p3_same_ts == ["welfare.daily:a_task", "welfare.daily:z_task"]

    # 让 a_task 暂停再于 clock_ms + 500 恢复，使 z_task 的 ready_since_ms 更早 -> 按就绪 FIFO z_task 排在 a_task 之前！
    scheduler.set_task_paused("welfare.daily:a_task", True, now_ms=clock_ms)
    clock_ms += 500
    scheduler.set_task_paused("welfare.daily:a_task", False, now_ms=clock_ms)
    p3_fifo = [
        t["taskId"]
        for t in scheduler.build_scheduler_snapshot(now_ms=clock_ms)["tasks"]
        if t["effectiveTier"] == "P3" and t["state"] == "ready"
    ]
    assert p3_fifo == ["welfare.daily:z_task", "welfare.daily:a_task"]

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


def test_standalone_scheduler_freshness_uses_ledger_freshness_contract() -> None:
    """无绑定账本模式下，TaskScheduler.ledger_freshness 与快照序列化保持与 LedgerFreshness 枚举值一致。"""
    import json

    from backend.engine.core import (
        LedgerFreshness,
        ModuleRegistry,
        TaskScheduler,
    )

    scheduler = TaskScheduler(registry=ModuleRegistry(), clock_fn=lambda: 1_700_000_000_000)

    assert scheduler.ledger_freshness == LedgerFreshness.STALE.value
    assert type(scheduler.ledger_freshness) is str
    snap_stale = scheduler.build_scheduler_snapshot(now_ms=1_700_000_000_000)
    assert snap_stale["ledgerFreshness"] == "stale"
    assert json.loads(json.dumps(snap_stale))["ledgerFreshness"] == "stale"

    scheduler.mark_ledger_fresh()
    assert scheduler.ledger_freshness == LedgerFreshness.FRESH.value
    assert type(scheduler.ledger_freshness) is str
    snap_fresh = scheduler.build_scheduler_snapshot(now_ms=1_700_000_000_000)
    assert snap_fresh["ledgerFreshness"] == "fresh"
    assert json.loads(json.dumps(snap_fresh))["ledgerFreshness"] == "fresh"

    scheduler.mark_ledger_stale()
    assert scheduler.ledger_freshness == LedgerFreshness.STALE.value
    assert type(scheduler.ledger_freshness) is str


def test_derive_supply_inheritance_resolves_source_descriptors_once_without_lookup() -> None:
    """derive_supply_inheritance 在多缺口共享来源时应单次解析 TaskDescriptor，并正确回退默认档位与展示名。"""
    from backend.engine.core import (
        BaseGameplayModule,
        FinishScope,
        ModuleDescriptor,
        ModuleRegistry,
        PriorityTier,
        SharedResourceLedger,
        TaskDescriptor,
        TaskRole,
    )
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    class CargoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单·1号泊位",
                    group_display_name="贸易订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    finish_scope=FinishScope.CYCLE,
                    demand_source="trade",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                )
            ),
        )

    class GuildMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="guild.order",
            target_card="联盟",
            demand_source="guild",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="guild.order:recruit",
                    display_name="联盟募兵",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    finish_scope=FinishScope.DAILY,
                    demand_source="guild",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                )
            ),
        )

    class FactoryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.factory",
            target_card="生产建筑",
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="生产建筑排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                )
            ),
        )

    class CountingRegistry(ModuleRegistry):
        def __init__(self, modules: list[BaseGameplayModule]) -> None:
            super().__init__(modules)
            self.get_task_calls: list[str] = []

        def get_task(self, task_id: str) -> TaskDescriptor | None:
            self.get_task_calls.append(task_id)
            return super().get_task(task_id)

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["orderShortageMode"] = "produce"
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "factory"]
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "factory"]

    registry = CountingRegistry([CargoMod(), GuildMod(), FactoryMod()])
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger(registry=registry, projection=projection, desired_config=cfg)
    ledger.set_inventory_snapshot(
        stock={"木材": 50, "塑料": 50, "碎布": 50, "鱼": 50, "海藻": 50, "玻璃": 50},
        in_progress={},
    )
    ledger.mark_fresh()
    # berth_1 同时需求 2 项由工厂生产的制品，guild 需求 1 项制品
    ledger.set_task_demands(
        "island.cargo:berth_1",
        {"海藻酒": 2, "烤鱼": 2},
        require_full_completion=True,
    )
    ledger.set_task_demands(
        "guild.order:recruit",
        {"布匹": 2},
        require_full_completion=False,
    )

    factory_desc = registry.get_task("island.factory:produce")
    assert factory_desc is not None

    # 1. 不传 consumer_tier_lookup 时，每个唯一活跃来源仅查询一次 registry.get_task
    registry.get_task_calls.clear()
    inh_default = ledger.derive_supply_inheritance(factory_desc)
    assert inh_default is not None
    assert inh_default.best_source_task_id == "island.cargo:berth_1"
    assert inh_default.source_display_name == "贸易订单"
    assert inh_default.best_source_tier is PriorityTier.P1
    assert inh_default.best_source_order_rank == 0
    assert set(inh_default.demanded_items) == {"海藻酒", "酒精", "烤鱼", "布匹"}
    assert len(registry.get_task_calls) == 2
    assert set(registry.get_task_calls) == {"island.cargo:berth_1", "guild.order:recruit"}

    # 2. 传入 consumer_tier_lookup 将 guild 抬至 P0 时，仅在最终取标签时查询 1 次获胜来源
    registry.get_task_calls.clear()
    lookup_calls: list[str] = []

    def _custom_lookup(tid: str) -> PriorityTier:
        lookup_calls.append(tid)
        return PriorityTier.P0 if tid == "guild.order:recruit" else PriorityTier.P1

    inh_override = ledger.derive_supply_inheritance(
        factory_desc,
        consumer_tier_lookup=_custom_lookup,
    )
    assert inh_override is not None
    assert inh_override.best_source_task_id == "guild.order:recruit"
    assert inh_override.source_display_name == "联盟募兵"
    assert inh_override.best_source_tier is PriorityTier.P0
    assert len(lookup_calls) == 2
    assert registry.get_task_calls == ["guild.order:recruit"]






