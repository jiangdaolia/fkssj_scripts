"""工厂进度账本与闲时补库任务 0 点击短路/次轮 0 点格集成测试（ADR-0016）。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.idle_restock_planner import resolve_idle_restock_targets
from backend.engine.modules.island import factory as factory_mod
from backend.engine.recipe_dag import normalize_factory_to_official
from backend.vision.ports import OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from tests.test_factory_idle_restock_contract import _build_idle_restock_ring_harness


def _seed_calibrated_full_state(harness: Any, *, stock_override: dict[str, int] | None = None) -> AccountFactoryProgressState:
    """为全部常规目标建筑播种已校准且库存达标的状态，令 `should_skip_factory_visit` 可短路。"""
    proj = harness.ctx.projection
    targets = resolve_idle_restock_targets(proj, harness.ctx.recipes)
    daily = FactoryDailyCalibration(harness.ctx.day_key)
    dyn = FactoryDynamicProgress(calibrated=True)
    now_ms = harness.ctx.now_ms()
    for item_name, target in targets.items():
        node = harness.ctx.recipes.get(item_name)
        building = normalize_factory_to_official(node.building_official) if node is not None else ""
        dyn.stock[item_name] = int((stock_override or {}).get(item_name, target))
        if building and building not in dyn.buildings:
            dyn.buildings[building] = BuildingQueueState(
                building, (), recorded_at_ms=now_ms - 1_000_000
            )
    state = AccountFactoryProgressState(harness.ctx.account_id, daily, dyn)
    harness.ctx.factory_progress_state = state
    return state


def test_idle_restock_calibrated_full_factory_zero_click_short_circuit() -> None:
    """已校准且全厂未到期/无空槽缺口时：0 点击直接 verified_noop 完成并记录 nextWakeupMs/skippedReason。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_idle_restock_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 1000, "布匹": 20},
        keep_stock=20,
        instant_items={"布匹"},
    )
    _seed_calibrated_full_state(harness, stock_override={"布匹": 20})

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is False
    assert rep.pipeline_report.evidence.verified_noop is True

    # 进厂前短路：零业务点击、零导航点击（连镜头归位/打开工厂面板都未发生）
    assert len(harness.bundle.raw_input.clicks) == 0

    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    assert "skippedReason" in out
    assert "nextWakeupMs" in out
    assert out["rounds_executed"] == 0


def test_idle_restock_second_round_reconciles_queue_without_inspect_clicks() -> None:
    """次轮 0 点格：沿 < 路过厂不点配方格，以 6 槽差值结算完工入库并刷新动态账本。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_idle_restock_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 2000, "布匹": 0},
        keep_stock=20,
        instant_items={"布匹"},
    )
    daily = FactoryDailyCalibration(harness.ctx.day_key)
    dyn = FactoryDynamicProgress(
        calibrated=True,
        stock={"碎布": 2000, "布匹": 0},
        buildings={
            "材料厂": BuildingQueueState(
                "材料厂",
                ("布匹",),
                recorded_at_ms=harness.ctx.now_ms() - 1_000_000,
            )
        },
    )
    harness.ctx.factory_progress_state = AccountFactoryProgressState(
        harness.ctx.account_id, daily, dyn
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "布匹": 0},
        )
    )
    assert rep.ok is True

    # 次轮绝不逐格点击配方详情卡
    inspect_clicks = [
        c for c in harness.bundle.raw_input.clicks if "inspect_recipe" in c.label
    ]
    assert inspect_clicks == []

    state = harness.ctx.factory_progress_state
    # 差值结算：上轮队列 (布匹,) -> 本轮空队列 => 完工入库 1 件
    assert state.dynamic.buildings["材料厂"].queue_slots == ()
    assert state.dynamic.stock.get("布匹", 0) >= 1


@pytest.mark.asyncio
async def test_factory_execute_guard_invalidates_dynamic_on_human_yield() -> None:
    """人工退让硬中断穿透 execute 时：清空动态账本、保留当日静态校准。"""
    ctx = TaskExecutionContext.standalone(account_id=1, now_ms=1_765_872_000_000)
    state = resolve_factory_progress_state(ctx)
    state.daily.fixed_reduction_secs = 1800.0
    state.daily.base_durations_s["布匹"] = 1200.0
    state.dynamic.calibrated = True
    state.dynamic.stock["布匹"] = 5
    state.dynamic.buildings["材料厂"] = BuildingQueueState("材料厂", ("布匹",))

    class _Probe:
        async def _body(self, ctx, *, entry, session=None):
            raise OperationInterruptedError("human_input", signal_kind="human_input")

    guarded = factory_mod._factory_execute_guard(_Probe._body)
    with pytest.raises(OperationInterruptedError):
        await guarded(_Probe(), ctx, entry=None)

    assert state.daily.fixed_reduction_secs == 1800.0
    assert state.daily.base_durations_s["布匹"] == 1200.0
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}
    assert state.dynamic.buildings == {}
