"""PR #209 双轴代码审查全部发现（Must Fix #1~#3、Note #4~#6 与代码质量收口）回归测试套件。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from backend.engine.core import demand_table as demand_table_mod
from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FactScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.demand_table import (
    FARM_DEMAND_SOURCE,
    ModuleDemandTable,
    OrderedDemandRow,
)
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.fact_store import FactStore
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.core.task_control import build_static_scheduler_snapshot
from backend.engine.factory_production_planner import compute_factory_demand_plan
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    should_skip_factory_visit,
)
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island._fulfillment_helpers import (
    compute_consumer_forbidden_items,
)
from backend.engine.modules.island.cargo import (
    _PORT_CALIBRATED_OUTPUT_KEY,
    IslandCargoBerthTask,
    IslandCargoModule,
)
from backend.engine.modules.island.factory import build_seed_factory_three_tier_plan
from backend.engine.modules.island.factory_unified.skip_gate import (
    evaluate_produce_skip_decision,
    extract_farm_seed_demands,
    resolve_active_demand_rows as skip_gate_resolve_active_demand_rows,
)
from backend.engine.modules.island.farm import _compute_farm_crop_demands_from_table
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    TradeBerthSnapshot,
    TradeFulfillmentResult,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.task_contract_matrix import build_contract_offline_context
from tests.test_module_demand_fulfillment import (
    _build_template_store_with_extra_items,
    _clone_default_desired_config,
    _install_panel_queue_driver,
    _make_alliance_cities_frame,
    _make_clean_hud_frame,
    _make_guild_recruit_frame,
    _make_resident_panel_frame,
)
from tests.test_trade_port_two_phase_load_all import _create_sink, _shanghai_ms


# ===========================================================================
# Must Fix #1：消除选种厂种子需求双倍叠加
# ===========================================================================


def test_must_fix_1_seed_factory_demand_no_double_counting_when_trade_and_farm_coexist() -> None:
    """trade={"小麦": 10}（展开 2 块地=2 颗小麦种子）+ farm={"小麦种子": 2}：
    - 库存 0、在产 0 时，选种厂净需小麦种子精确等于 2（绝不是 4）；
    - 库存 0、在产 2 时，选种厂净需精确等于 0，三层规划不重复排产，进厂门禁直接 0 点击跳过。
    """
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"小麦": 10},
        ),
        OrderedDemandRow(
            source_id="island.farm:replant",
            demand_source=FARM_DEMAND_SOURCE,
            module_id="island.farm",
            priority_rank=1,
            demands={"小麦种子": 2},
        ),
    )

    # 场景 A：库存 0、在产 0 -> 净需精确等于 2（绝不是 4）
    plan_zero = compute_factory_demand_plan(
        rows,
        raw_inventory={},
        in_progress_by_item={},
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    assert plan_zero.crafted_net_demands.get("小麦种子") == 2
    assert plan_zero.crafted_by_building.get("选种厂", {}).get("小麦种子") == 2

    # 场景 B：库存 0、在产 2 -> 净需精确等于 0
    plan_in_prog = compute_factory_demand_plan(
        rows,
        raw_inventory={},
        in_progress_by_item={"小麦种子": 2},
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    assert plan_in_prog.crafted_net_demands.get("小麦种子", 0) == 0
    assert plan_in_prog.crafted_by_building.get("选种厂", {}).get("小麦种子", 0) == 0

    # 场景 C：存在直接点名种子的非 farm 行时，按 direct_non_farm + max(farm, crop_derived) 合并
    rows_with_direct_seed = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"小麦": 10, "小麦种子": 1},
        ),
        OrderedDemandRow(
            source_id="island.farm:replant",
            demand_source=FARM_DEMAND_SOURCE,
            module_id="island.farm",
            priority_rank=1,
            demands={"小麦种子": 2},
        ),
    )
    plan_direct = compute_factory_demand_plan(
        rows_with_direct_seed,
        raw_inventory={},
        in_progress_by_item={},
        recipes=DEFAULT_RECIPE_CATALOG,
    )
    assert plan_direct.crafted_net_demands.get("小麦种子") == 3

    # 场景 D：联动选种厂三层规划器 + skip_gate 0 点击跳过门禁
    cfg = _clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["disabledFactories"] = ["选种厂", "兵工厂"]
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["seedStockMin"] = 0
    cfg["island"]["factory"]["demandPriority"] = ["trade", "farm", "factory"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["cargo"] = True

    proj = project_scheduling_config(cfg)
    now_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    dt = ModuleDemandTable(day_key="2026-12-20")
    dt.set_demands("island.cargo:berth_1", {"小麦": 10}, demand_source="trade", module_id="island.cargo")
    dt.set_demands("island.farm:replant", {"小麦种子": 2}, demand_source=FARM_DEMAND_SOURCE, module_id="island.farm")

    ledger_mf1 = SharedResourceLedger()
    ledger_mf1.set_inventory_snapshot(
        stock={"绿洲原种": 100_000, "小麦": 0, "小麦种子": 0},
        in_progress={"小麦种子": 2},
    )
    ctx = CycleContext(
        account_id=1,
        epoch="ep-mf1",
        day_key="2026-12-20",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        ledger=ledger_mf1,
        demand_table=dt,
        fact_store=FactStore(),
        clock_fn=lambda: now_ms,
    )
    task_ctx = ctx.to_task_context(module_id="island.factory")

    # 0 库存、0 在产时，三层规划精确排产 2 颗（绝不是 4 颗）
    farm_seeds_zero = extract_farm_seed_demands(rows, plan_zero, DEFAULT_RECIPE_CATALOG)
    sf_plan_zero = build_seed_factory_three_tier_plan(
        task_ctx,
        seed_stock={"绿洲原种": 100_000, "小麦种子": 0},
        seed_in_production={},
        farm_seed_demands=farm_seeds_zero,
        factory_seed_gaps=dict(plan_zero.crafted_by_building.get("选种厂", {})),
        unlocked_seeds=("小麦种子",),
        item_best_source_rank=dict(plan_zero.item_best_priority_rank),
        demand_rows=rows,
        max_queue_slots=6,
        instant_seeds=(),
        is_queue_empty=True,
        available_oasis=100_000,
        daily_known_durations_s={"小麦种子": 60.0},
        max_batch_seconds=300.0,
    )
    assert sf_plan_zero.quantities_by_seed() == {"小麦种子": 2}

    # 0 库存、2 在产时，三层规划净需精确为 0（空计划）
    farm_seeds_in_prog = extract_farm_seed_demands(rows, plan_in_prog, DEFAULT_RECIPE_CATALOG)
    sf_plan_in_prog = build_seed_factory_three_tier_plan(
        task_ctx,
        seed_stock={"绿洲原种": 100_000, "小麦种子": 0},
        seed_in_production={"小麦种子": 2},
        farm_seed_demands=farm_seeds_in_prog,
        factory_seed_gaps=dict(plan_in_prog.crafted_by_building.get("选种厂", {})),
        unlocked_seeds=("小麦种子",),
        item_best_source_rank=dict(plan_in_prog.item_best_priority_rank),
        demand_rows=rows,
        max_queue_slots=4,
        instant_seeds=(),
        is_queue_empty=False,
        available_oasis=100_000,
        daily_known_durations_s={"小麦种子": 60.0},
        max_batch_seconds=300.0,
    )
    assert sf_plan_in_prog.entries == ()

    # 校准态进厂跳过门禁：选种厂已在产 2 颗小麦种子且未到领取时间 -> 应直接 0 点击跳过进厂
    state = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(
            day_key="2026-12-20",
            unlocked_items_by_building={"选种厂": ("小麦种子",)},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            dirty_reason=None,
            stock={"绿洲原种": 100_000, "小麦": 0, "小麦种子": 0},
            buildings={
                "选种厂": BuildingQueueState(
                    official_name="选种厂",
                    queue_slots=("小麦种子", "小麦种子"),
                    slot1_remaining_s=600.0,
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + 600_000,
                )
            },
        ),
    )
    ctx.fact_store.set_fact(
        "island.factory:snapshot",
        {
            "factories": {
                "选种厂": FactoryBuildingSnapshot(
                    official_name="选种厂",
                    short_name="种子厂",
                    queue_occupied=2,
                    free_slots=4,
                    in_progress={"小麦种子": 2},
                    stock={"小麦种子": 0, "绿洲原种": 100_000},
                )
            }
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=now_ms,
    )

    skip_res = evaluate_produce_skip_decision(task_ctx, state, proj=proj)
    assert skip_res.should_skip is True, f"在产 2 颗已完全满足时不应重复进厂: {skip_res}"

    # 同时校验 factory_progress_ledger.should_skip_factory_visit 不对同一种子双倍计需
    ledger_decision = should_skip_factory_visit(
        state,
        now_ms=now_ms,
        target_items_by_building={"选种厂": ("小麦种子",)},
        stock_targets={"小麦种子": 2},
        available_inventory={"绿洲原种": 100_000, "小麦种子": 0},
        recipes=DEFAULT_RECIPE_CATALOG,
        reserve_free_slots=0,
        respect_next_claim_at=True,
        check_ingredients=True,
        demand_rows=rows,
        demand_produce_enabled=True,
    )
    assert ledger_decision.should_skip is True


# ===========================================================================
# Must Fix #2：贸易 0 点击短路不得复活跨 0 点 / 暂停 / 降级清空后的过期 net_deficits
# ===========================================================================


@pytest.mark.asyncio
async def test_must_fix_2_cargo_zero_click_short_circuit_never_revives_cleared_demands_across_pause_degrade_and_midnight(
    tmp_path: Path,
) -> None:
    """跨 0 点 / 暂停恢复 / 降级解除清空 demand_table 后：
    - `_can_zero_click_short_circuit` 必须返回 False 强制进港实机重建需求表；
    - 即使进入短路分支，也绝不能用过期 `prev_b.net_deficits` 复活重写 `demand_table`。
    """
    tpl_store = _build_template_store_with_extra_items(tmp_path / "tpl_cargo_mf2", ("木板",))
    f_hud = _make_clean_hud_frame(tpl_store)

    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]
    start_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    _, sink, acc_id = _create_sink(tmp_path, db_name="cargo_mf2.db", desired_config=cfg)

    cargo_mod = IslandCargoModule()
    reg = ModuleRegistry([cargo_mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    ctx = harness.ctx
    assert ctx.demand_table is not None

    task = IslandCargoBerthTask(1)
    hud_frame = CapturedFrame(
        frame_bgr=f_hud,
        timestamp_s=start_ms / 1000.0,
        frame_id="hud-clean",
    )

    # 模拟此前已建账的 1 号泊位（在港缺木板 4，已写入 demand_table）
    ctx.set_output(_PORT_CALIBRATED_OUTPUT_KEY, True)
    ctx.set_output("_trade_port_baseline_day_key", "2026-12-20")
    ctx.set_module_output(
        "island.cargo",
        TradeFulfillmentResult(
            enabled=True,
            berths=(
                TradeBerthSnapshot(
                    berth_index=1,
                    state="docked",
                    missing_crates=1,
                    net_deficits={"木板": 4},
                ),
            ),
        ),
    )
    ctx.ledger.set_inventory_snapshot(stock={"木板": 0})
    ctx.demand_table.set_demands("island.cargo:berth_1", {"木板": 4}, demand_source="trade")

    task_ctx = ctx

    # 基线：同日、未清空 demand_table、库存不足且无 GO! 绿勾 -> 允许 0 点击短路
    can_skip_ok, _ = task._can_zero_click_short_circuit(
        task_ctx, target_berths={1}, hud_frame=hud_frame
    )
    assert can_skip_ok is True

    # 场景 1：暂停恢复或降级解除清空了 demand_table 中的 berth_1 行 -> 必须返回 False 强制进港！
    ctx.demand_table.clear_source("island.cargo:berth_1")
    can_skip_after_clear, _ = task._can_zero_click_short_circuit(
        task_ctx, target_berths={1}, hud_frame=hud_frame
    )
    assert can_skip_after_clear is False

    # 纵深防御：即使被外部强制带 short_circuited=True 进入 execute，也绝不能复活重写 demand_table！
    entry = EntryVerificationResult.ok(
        target_name="贸易港口",
        matched_anchors=("go_badge_absent_noop",),
        panel_session={"short_circuited": True, "short_circuit_reason": "test"},
    )
    await task.execute(task_ctx, entry=entry)
    assert not ctx.demand_table.has_source("island.cargo:berth_1")

    # 场景 2：跨 0 点（ctx.day_key 变为次日，即使泊位是 returning 或表内有残留）-> 必须返回 False 强制进港！
    ctx.demand_table.set_demands("island.cargo:berth_1", {"木板": 4}, demand_source="trade")
    ctx.day_key = "2026-12-21"
    can_skip_next_day, _ = task._can_zero_click_short_circuit(
        ctx, target_berths={1}, hud_frame=hud_frame
    )
    assert can_skip_next_day is False


# ===========================================================================
# Must Fix #3：运行中任务被暂停或降级后退场写表的防饿死清表竞态 + 纵深防御
# ===========================================================================


class _MidFlightRaceTask(BaseAutonomousTask):
    """测试专用：在 execute 运行途中触发外部暂停或降级，并在退场前向 demand_table 写表。"""

    def __init__(self, *, task_id: str, on_mid_flight: Any) -> None:
        self._on_mid_flight = on_mid_flight
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name="竞态测试任务",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P2,
            default_order=10,
            demand_source="trade",
            priority_group="race.mod",
        )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        _ = view
        return TaskEligibility.runnable()

    async def enter(
        self, ctx: TaskExecutionContext, *, session: Any = None
    ) -> EntryVerificationResult:
        _ = (ctx, session)
        return EntryVerificationResult.ok(target_name="竞态测试面板", matched_anchors=("ok",))

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self._on_mid_flight()
        assert ctx.demand_table is not None
        # 模拟任务尚未感知到已被暂停/降级，退场前刚刚把需求写入 demand_table
        ctx.demand_table.set_demands(
            self.descriptor.task_id,
            {"木板": 5},
            demand_source="trade",
            module_id="race.mod",
        )
        return TaskExecutionDraft.waiting_schedule(
            ctx.now_ms() + 300_000,
            persistent=False,
            wait_summary="缺货重检",
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (ctx, reason, session)


class _MidFlightRaceModule(BaseGameplayModule):
    descriptor = ModuleDescriptor(
        module_id="race.mod",
        domain="island",
        target_card="竞态测试",
        priority=10,
        demand_source="trade",
    )

    def __init__(self, unit: _MidFlightRaceTask) -> None:
        self._unit = unit
        self.tasks = (unit.descriptor,)

    def task_units(self) -> tuple[_MidFlightRaceTask, ...]:
        return (self._unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return CardContribution(card_name="竞态测试", module_id="race.mod", updated_at=ctx.now_ms())


@pytest.mark.asyncio
async def test_must_fix_3_running_task_paused_or_degraded_mid_flight_clears_demand_table_on_exit() -> None:
    """运行中收到 set_task_paused(True) 或 mark_task_degraded 后，即使退场前写入需求表，退场后也必须被彻底清除。"""
    now_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "resident"]

    for mode in ("paused", "degraded"):
        dt = ModuleDemandTable(day_key="2026-12-20")
        scheduler_ref: list[TaskScheduler] = []

        def _trigger(
            m: str = mode,
            s_ref: list[TaskScheduler] = scheduler_ref,
        ) -> None:
            sched = s_ref[0]
            if m == "paused":
                sched.set_task_paused("race.mod:run", True, now_ms=now_ms)
            else:
                sched.mark_task_degraded("race.mod:run", reason="运行中途异常降级", now_ms=now_ms)

        unit = _MidFlightRaceTask(task_id="race.mod:run", on_mid_flight=_trigger)
        mod = _MidFlightRaceModule(unit)
        reg = ModuleRegistry([mod])
        dt.bind_registry(reg)
        scheduler = TaskScheduler(
            registry=reg,
            executor=TaskPipelineExecutor(),
            demand_table=dt,
            clock_fn=lambda: now_ms,
        )
        scheduler_ref.append(scheduler)

        ctx = CycleContext(
            account_id=1,
            epoch=f"ep-race-{mode}",
            day_key="2026-12-20",
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            sink=None,  # type: ignore[arg-type]
            ledger=SharedResourceLedger(),
            demand_table=dt,
            clock_fn=lambda: now_ms,
        )
        await scheduler.hydrate(ctx)
        step = await scheduler.step_once(ctx)
        assert step is not None
        assert not dt.has_source("race.mod:run"), (
            f"运行中 {mode} 竞态写表后，退场未能清空 demand_table 残留行！"
        )


def test_must_fix_3_defense_in_depth_paused_tasks_in_runtime_state_hidden_across_all_readers() -> None:
    """纵深防御：即使 demand_table 尚存在某行，只要 runtime_state['pausedTasks'] 标记了该任务或分组，
    所有消费/工厂/农田读表点均自动透传 paused_task_ids 使其不可见。
    """
    now_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "resident", "factory"]
    proj = project_scheduling_config(cfg)

    reg = ModuleRegistry([IslandCargoModule(), IslandResidentModule()])
    dt = ModuleDemandTable(registry=reg, day_key="2026-12-20")
    dt.set_demands("island.cargo:berth_1", {"小麦": 10, "木板": 5}, demand_source="trade", module_id="island.cargo")

    ledger_depth = SharedResourceLedger()
    ledger_depth.set_inventory_snapshot(stock={"木板": 5, "小麦": 0})
    ctx = CycleContext(
        account_id=1,
        epoch="ep-paused-depth",
        day_key="2026-12-20",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        runtime_state={"pausedTasks": ["island.cargo"]},
        ledger=ledger_depth,
        demand_table=dt,
        clock_fn=lambda: now_ms,
    )
    task_ctx = ctx.to_task_context(module_id="island.resident")

    # 1. 消费侧按表礼让不可见已暂停的 trade 行
    forbidden = compute_consumer_forbidden_items(
        task_ctx,
        demand_source="resident",
        source_id="island.resident:deliver",
    )
    assert "木板" not in forbidden
    assert "小麦" not in forbidden

    # 2. 工厂 skip_gate 读表不可见已暂停的 trade 行
    fac_rows = skip_gate_resolve_active_demand_rows(task_ctx, proj=proj)
    assert fac_rows == ()

    # 3. 农田读表不可见已暂停的 trade 行
    rigid_gaps, _ = _compute_farm_crop_demands_from_table(
        task_ctx,
        proj,
        crop_stock={"小麦": 0},
        growing_yield={},
        yield_per_plot=5,
    )
    assert rigid_gaps == {}


# ===========================================================================
# Note #4：prune_for_projection & active_rows 覆盖「已移出 demandPriority 后关闭开关」
# ===========================================================================


def test_note_4_demand_table_prunes_and_filters_disabled_sources_removed_from_demand_priority() -> None:
    """消费源已从 demandPriority 移出（不在 dropped_demand_sources 中）且开关关闭时，
    active_rows 必须过滤且 prune_for_projection 必须清除。
    """
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = False
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = False
    cfg["guild"]["order"] = False
    cfg["island"]["factory"]["enabled"] = True
    # demandPriority 里只放 factory，trade / resident / guild 均不在列表里，因此不会进入 dropped_demand_sources
    cfg["island"]["factory"]["demandPriority"] = ["factory"]
    cfg["island"]["farm"]["demandPriority"] = ["factory"]
    proj = project_scheduling_config(cfg)
    assert all(
        ds not in {"trade", "resident", "guild"}
        for ds, _ in proj.dropped_demand_sources
    )
    assert not proj.trade.enabled
    assert not proj.resident.enabled
    assert not proj.guild_recruitment.enabled

    dt = ModuleDemandTable(day_key="2026-12-20")
    dt.set_demands("island.cargo:berth_1", {"木板": 4}, demand_source="trade", module_id="island.cargo")
    dt.set_demands("island.resident:deliver", {"面包": 2}, demand_source="resident", module_id="island.resident")
    dt.set_demands("guild.order:recruit", {"烤鱼": 3}, demand_source="guild", module_id="guild.order")

    # active_rows 必须自动排除三个已关闭开关的来源
    assert dt.active_rows(projection=proj) == ()

    # prune_for_projection 必须彻底清掉三行
    removed = dt.prune_for_projection(proj)
    assert set(removed) == {
        "island.cargo:berth_1",
        "island.resident:deliver",
        "guild.order:recruit",
    }
    assert len(dt) == 0


# ===========================================================================
# Note #5：消费模块关闭写表后的 wait_summary 与卡片文案不误报「已登记模块需求表」
# ===========================================================================


@pytest.mark.asyncio
async def test_note_5_resident_and_guild_wait_summary_accurate_when_demand_write_disabled(
    tmp_path: Path,
) -> None:
    """resident（skipProductionRequiredOrders=True）与 guild（orderShortageMode='aid'）未写表进入定时重检时，
    wait_summary 不得误报「已登记模块需求表」，而应明确提示未启用需求写表。
    """
    tpl_store = _build_template_store_with_extra_items(tmp_path / "tpl_note5", ("木板",))
    f_hud = _make_clean_hud_frame(tpl_store)
    f_res_short = _make_resident_panel_frame(tpl_store, [("木板", True)], green_submit_btn=False)

    # --- 1) 居民订单：开启 skipProductionRequiredOrders=True ---
    cfg_res = _clone_default_desired_config()
    cfg_res["basic"]["reconnectInterval"] = 180_000
    cfg_res["island"]["resident"]["enabled"] = True
    cfg_res["island"]["resident"]["skipProductionRequiredOrders"] = True
    cfg_res["island"]["resident"]["stockThreshold"] = 0
    cfg_res["island"]["factory"]["enabled"] = True

    res_mod = IslandResidentModule()
    start_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    _, sink_res, acc_res = _create_sink(tmp_path, db_name="note5_res.db", desired_config=cfg_res)
    h_res = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([res_mod]),
        template_store=tpl_store,
        desired_config=cfg_res,
        sink=sink_res,
        account_id=acc_res,
        start_wall_ms=start_ms,
    )
    h_res.ctx.post_click_settle_s = 0.0
    h_res.ctx.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"木板": 1}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=start_ms,
    )
    _install_panel_queue_driver(
        h_res.bundle,
        f_hud,
        [
            ("r_t0", f_res_short),
            ("r_t1", f_res_short),
            ("r_t2", f_res_short),
            ("r_t3", f_res_short),
        ],
    )
    for fid in ("r_t0", "r_t1", "r_t2", "r_t3"):
        h_res.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
    h_res.bundle.ocr.register("r_t0", "resident_slot_0", [OcrLine("1/5", 0.99)])
    for fid in ("r_t1", "r_t2", "r_t3"):
        h_res.bundle.ocr.register(fid, "resident_slot_0", [])

    executor = TaskPipelineExecutor()
    rep_res = await executor.run_task_unit(res_mod.task_units()[0], h_res.ctx)
    assert rep_res.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert h_res.ctx.demand_table is not None
    assert not h_res.ctx.demand_table.has_source("island.resident:deliver")
    assert "已登记模块需求表" not in rep_res.outcome.wait_summary
    assert "冷却" in rep_res.outcome.wait_summary or "重检间隔" in rep_res.outcome.wait_summary

    # --- 2) 联盟募兵：orderShortageMode="aid"（decompose_shortage_to_factory=False） ---
    f_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_recruit_short = _make_guild_recruit_frame(
        tpl_store, [("木板", True), ("木板", True), ("木板", True)]
    )
    cfg_guild = _clone_default_desired_config()
    cfg_guild["basic"]["reconnectInterval"] = 180_000
    cfg_guild["guild"]["enabled"] = True
    cfg_guild["guild"]["order"] = True
    cfg_guild["guild"]["orderShortage"] = "aid"
    cfg_guild["island"]["factory"]["enabled"] = True

    guild_mod = GuildOrderModule()
    _, sink_g, acc_g = _create_sink(tmp_path, db_name="note5_guild.db", desired_config=cfg_guild)
    h_guild = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=ModuleRegistry([guild_mod]),
        template_store=tpl_store,
        desired_config=cfg_guild,
        sink=sink_g,
        account_id=acc_g,
        start_wall_ms=start_ms,
    )
    h_guild.ctx.post_click_settle_s = 0.0
    h_guild.ctx.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"木板": 1}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=start_ms,
    )
    _install_panel_queue_driver(
        h_guild.bundle,
        f_hud,
        [("cities", f_cities), ("guild_panel", f_recruit_short)],
    )
    h_guild.bundle.ocr.register("guild_panel", "guild_slot_0", [OcrLine("1/5", 0.99)])
    h_guild.bundle.ocr.register("guild_panel", "guild_slot_1", [OcrLine("1/5", 0.99)])
    h_guild.bundle.ocr.register("guild_panel", "guild_slot_2", [OcrLine("1/5", 0.99)])

    rep_guild = await executor.run_task_unit(guild_mod.task_units()[0], h_guild.ctx)
    assert rep_guild.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert h_guild.ctx.demand_table is not None
    assert not h_guild.ctx.demand_table.has_source("guild.order:recruit")
    assert "已登记模块需求表" not in rep_guild.outcome.wait_summary
    assert "未启用需求写表" in rep_guild.outcome.wait_summary
    guild_card_ctx = CycleContext(
        account_id=acc_g,
        epoch="note5-guild",
        day_key="2026-12-20",
        desired_config=cfg_guild,
        projection=h_guild.ctx.projection,
        sink=sink_g,
        daily_ledger=h_guild.ctx.daily_ledger,
        module_outputs={"guild.order": h_guild.ctx.get_module_output("guild.order")},
        clock_fn=lambda: start_ms,
    )
    card = guild_mod.build_card(guild_card_ctx)
    assert card.sections
    assert "已登记模块需求表" not in str(card.sections[0].get("status", ""))


# ===========================================================================
# Note #6：task_control.py 静态调度快照过滤 degraded_reasons 中的降级任务
# ===========================================================================


def test_note_6_static_scheduler_snapshot_filters_degraded_task_ids_from_demand_table() -> None:
    """build_static_scheduler_snapshot 传入 degraded_reasons 时，moduleDemandTable 必须排除已降级任务行。"""
    now_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]

    reg = ModuleRegistry([IslandCargoModule(), GuildOrderModule()])
    dt = ModuleDemandTable(registry=reg, day_key="2026-12-20")
    dt.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade", module_id="island.cargo")
    dt.set_demands("guild.order:recruit", {"烤鱼": 3}, demand_source="guild", module_id="guild.order")

    snap = build_static_scheduler_snapshot(
        desired_config=cfg,
        daily_ledger={},
        runtime_state={},
        now_ms=now_ms,
        registry=reg,
        degraded_reasons={"guild.order:recruit": "联盟面板异常降级"},
        demand_table=dt,
    )
    source_ids = [row["sourceId"] for row in snap["moduleDemandTable"]]
    assert "island.cargo:berth_1" in source_ids
    assert "guild.order:recruit" not in source_ids


# ===========================================================================
# Smell 收口：HigherPriorityForbiddenCache 惰性求值缓存不重复计算
# ===========================================================================


def test_smell_higher_priority_forbidden_cache_evaluates_lazily_once_per_rank() -> None:
    """HigherPriorityForbiddenCache 对同一 rank 多次查询仅调用一次底层展开，彻底杜绝 setdefault 急切求值 bug。"""
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"面包": 3},
        ),
    )
    cache_cls = getattr(demand_table_mod, "HigherPriorityForbiddenCache")
    cache = cache_cls(rows, recipes=DEFAULT_RECIPE_CATALOG)
    with patch.object(
        demand_table_mod,
        "compute_higher_priority_forbidden_items",
        wraps=demand_table_mod.compute_higher_priority_forbidden_items,
    ) as spy:
        first = cache.for_rank(1)
        second = cache.for_rank(1)
        third = cache.for_restock()
        assert first == second == third
        assert "面包" in first
        assert spy.call_count == 1
