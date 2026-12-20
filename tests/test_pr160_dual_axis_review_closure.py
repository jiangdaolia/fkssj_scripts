"""PR #160 双轴代码审查闭环专项回归测试（Spec 轴 + Standards 轴全覆盖）。"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.engine import factory_production_planner as planner_mod
from backend.engine import factory_progress_ledger as ledger_mod
from backend.engine.core.contracts import FactScope
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_production_planner import (
    plan_empty_building_cycle,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
    FactoryProgressStore,
    reconcile_building_visit_queue_delta,
    should_skip_factory_visit,
)
from backend.engine.modules.island import factory as factory_mod
from backend.engine.modules.island._factory_unified_produce import (
    evaluate_produce_skip_decision,
)
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
)
from backend.engine.real_engine import RealExecutionEngine, _RealAccountSession
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.schema.assets import load_static_asset_bundle
from tests.helpers.task_contract_matrix import build_contract_offline_context
from tests.test_factory_unified_produce import _build_unified_produce_sim


# ══════════════════════════════════════════════════════════════════════════
# Spec 轴回归测试
# ══════════════════════════════════════════════════════════════════════════


def test_spec1_warm_known_blocked_deducts_elapsed_and_never_pushes_back_next_claim() -> None:
    """Spec #1：t=0 时 A 厂剩余 600s（next_claim=600s），t=200s 因 B 厂到期绕经 A 厂（此时 A 厂尚余
    ~400s > 300s，不触发非空厂 <5 分钟续排），A 厂的 next_claim_at_ms 必须保持 t0+600_000
    （绝不推迟到 t0+800_000），且 slot1_remaining_s 约为 400s。
    """
    ring = [("材料厂", 2), ("建材厂", 1)]
    init_stock = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "布匹": 50,
        "长绳": 10,
        "木板": 10,
    }
    unit, reg, harness, sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 200.0},
        initial_queues={
            "材料厂": [("长绳", 600.0)],
            "建材厂": [("木板", 200.0)],
        },
        keep_stock=50,
    )
    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.daily.observed_effective_durations_s["长绳"] = 600.0
    fp.daily.observed_effective_durations_s["木板"] = 200.0
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=600.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 600_000,
        ),
        "建材厂": BuildingQueueState(
            "建材厂",
            ("木板",),
            slot1_remaining_s=200.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 200_000,
        ),
    }

    # 时钟推进 200s：B 厂（建材厂）到期，A 厂（材料厂）尚余 ~400s（> 300s）且处于 warm_known_blocked
    harness.bundle.clock.advance(200.0)
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": ("材料厂", "建材厂"),
            "free_slots_by_building": {"材料厂": 5, "建材厂": 6},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True

    a_state = fp.dynamic.buildings["材料厂"]
    assert a_state.next_claim_at_ms == t0_ms + 600_000
    assert a_state.slot1_remaining_s is not None
    assert 395.0 <= a_state.slot1_remaining_s <= 405.0


def test_spec2a_reconcile_preserves_or_recomputes_next_claim_at_ms() -> None:
    """Spec #2A：`reconcile_building_visit_queue_delta` 省略 next_claim_at_ms 时绝不无脑清成 None。"""
    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration(
            "2026-12-18",
            observed_effective_durations_s={"食盐": 600.0},
            daily_non_instant_items={"食盐"},
        ),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"食盐": 2},
            buildings={
                "海水提取厂": BuildingQueueState(
                    "海水提取厂",
                    ("食盐", "食盐"),
                    slot1_remaining_s=500.0,
                    recorded_at_ms=100_000,
                    next_claim_at_ms=600_000,
                )
            },
        ),
    )

    # 1) 队列未变且未到期、未传 next_claim_at_ms -> 保留原 next_claim_at_ms=600_000
    reconcile_building_visit_queue_delta(
        state,
        building="海水提取厂",
        observed_queue_slots=("食盐", "食盐"),
        slot1_remaining_s=400.0,
        now_ms=200_000,
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms == 600_000

    # 2) 队列出队 1 槽仍非空、未传 next_claim_at_ms -> 自动调用 compute_queue_next_claim_at_ms 重算，不为 None
    reconcile_building_visit_queue_delta(
        state,
        building="海水提取厂",
        observed_queue_slots=("食盐",),
        slot1_remaining_s=550.0,
        now_ms=610_000,
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms == 610_000 + 550_000

    # 3) 显式传入 None -> 按传入值清空为 None
    reconcile_building_visit_queue_delta(
        state,
        building="海水提取厂",
        observed_queue_slots=("食盐",),
        slot1_remaining_s=500.0,
        now_ms=620_000,
        next_claim_at_ms=None,
    )
    assert state.dynamic.buildings["海水提取厂"].next_claim_at_ms is None


def test_spec2a_produce_zero_click_skip_and_preserves_next_claim() -> None:
    """Spec #2A：动态层干净、全厂未到期且无可造工作时，`FactoryProduceTask` 0 点击跳过并保留 next_claim_at_ms。"""
    ring = [("材料厂", 2)]
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 50, "长绳": 10}
    prod_unit, reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        keep_stock=50,
    )
    assert prod_unit is not None

    t0_ms = harness.ctx.now_ms()
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {"材料厂": ("布匹", "长绳")}
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 600.0
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState(
            "材料厂",
            ("长绳",),
            slot1_remaining_s=600.0,
            recorded_at_ms=t0_ms,
            next_claim_at_ms=t0_ms + 600_000,
        )
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(prod_unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True
    assert len(harness.bundle.raw_input.clicks) == 0
    assert fp.dynamic.buildings["材料厂"].next_claim_at_ms == t0_ms + 600_000


def test_spec2b_zero_click_skip_filters_missing_ingredient_uncraftable_items_and_allows_instant_cascade() -> None:
    """Spec #2B：空厂唯一缺口项缺少不可产基础原料/农作物时 0 点击跳过；上游空厂秒产可供料时绝不误跳过。"""
    now_ms = 1_000_000

    # (A) 空厂材料厂唯一缺口项「长绳」缺基础原料海藻（海藻=0），建材厂未到期 -> 0 点击跳过并返回建材厂唤醒点
    ring = [("材料厂", 2), ("建材厂", 1)]
    init_stock = {
        "碎布": 500,
        "海藻": 0,  # 缺基础原料海藻 -> 长绳 1 件都造不了！
        "木材": 500,
        "布匹": 50,  # 已满水位
        "长绳": 0,  # 低于水位但缺料不可造
        "木板": 10,
    }
    _unit, _reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0, "木板": 600.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.unlocked_items_by_building = {
        "材料厂": ("布匹", "长绳"),
        "建材厂": ("木板",),
    }
    fp.daily.daily_non_instant_items.update({"长绳", "木板"})
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = dict(init_stock)
    fp.dynamic.buildings = {
        "材料厂": BuildingQueueState("材料厂", (), recorded_at_ms=now_ms),
        "建材厂": BuildingQueueState(
            "建材厂",
            ("木板",),
            slot1_remaining_s=600.0,
            recorded_at_ms=harness.ctx.now_ms(),
            next_claim_at_ms=harness.ctx.now_ms() + 600_000,
        ),
    }
    skip = evaluate_produce_skip_decision(
        harness.ctx, fp, proj=harness.ctx.projection
    )
    assert skip.should_skip is True
    assert skip.next_wakeup_ms == harness.ctx.now_ms() + 600_000

    # (B) 纯函数层验证：空厂海水提取厂有秒产淡水（木材+塑料充足，即使当前淡水=0），金属厂铜锭需废金属+玻璃+淡水 -> 级联可造，不误跳过！
    cascade_state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration(
            "2026-12-18",
            daily_non_instant_items={"铜锭"},
        ),
        FactoryDynamicProgress(
            calibrated=True,
            stock={"木材": 200, "塑料": 200, "废金属": 500, "玻璃": 500, "淡水": 0, "铜锭": 0},
            buildings={
                "海水提取厂": BuildingQueueState("海水提取厂", (), recorded_at_ms=now_ms),
                "金属厂": BuildingQueueState("金属厂", (), recorded_at_ms=now_ms),
            },
        ),
        permanent=FactoryPermanentCalibration(permanent_instant_items={"淡水"}),
    )
    dec_cascade = should_skip_factory_visit(
        cascade_state,
        now_ms=now_ms,
        target_items_by_building={"海水提取厂": (), "金属厂": ("铜锭",)},
        stock_targets={"铜锭": 10},
        recipes=DEFAULT_RECIPE_CATALOG,
        check_ingredients=True,
    )
    assert dec_cascade.should_skip is False
    assert "金属厂" in dec_cascade.buildings_needing_visit


def test_spec3_engine_restart_and_non_factory_human_yield_clear_dynamic_keep_permanent_and_daily(
    tmp_path: Path,
) -> None:
    """Spec #3：引擎重启与非工厂期间人工退让恢复必须清空动态层（含 next_claim_at_ms），保留永久层与当日层。"""
    state_dir = tmp_path / "runtime_cache"
    store = FactoryProgressStore(state_dir)
    cfg = load_static_asset_bundle().clone_default_desired_config()
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[],
        registry=reg,
        desired_config=cfg,
        account_id=7,
    )
    day_key = harness.ctx.day_key
    seeded = AccountFactoryProgressState(
        account_id=7,
        daily=FactoryDailyCalibration(
            day_key=day_key,
            observed_effective_durations_s={"食盐": 420.0, "淡水": 0.0},
            daily_non_instant_items={"食盐"},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"淡水": 50, "食盐": 5},
            buildings={
                "海水提取厂": BuildingQueueState(
                    "海水提取厂",
                    ("食盐",),
                    slot1_remaining_s=420.0,
                    recorded_at_ms=100_000,
                    next_claim_at_ms=520_000,
                )
            },
        ),
        permanent=FactoryPermanentCalibration(permanent_instant_items={"淡水", "布匹"}),
    )
    store.save(seeded)

    # (A) 模拟脚本重启：新建引擎会话并绑定工厂进度账本 -> 动态层清空并落盘，永久/当日层完整保留
    dummy_sink = MagicMock()
    dummy_sink.store = MagicMock()
    dummy_sink.store.db_path = tmp_path / "dummy.db"
    engine = RealExecutionEngine(
        sink=dummy_sink,
        factory_progress_state_dir=state_dir,
    )
    session = _RealAccountSession(
        account_id=7,
        account_name="测试角色",
        epoch="ep-restart",
        desired_config=cfg,
        projection=harness.ctx.projection,
        config_revision=1,
        projection_version=1,
        run_status="running",
        started_at_ms=100_000,
        ledger=harness.ledger,
        modular_ctx=harness.ctx,  # type: ignore[arg-type]
    )
    engine._bind_factory_progress_ledger(session, harness.ctx)  # type: ignore[arg-type]

    reloaded_restart = store.load(7, current_day_key=harness.ctx.day_key)
    assert reloaded_restart.dynamic.calibrated is False
    assert reloaded_restart.dynamic.buildings == {}
    assert reloaded_restart.dynamic.dirty_reason == "engine_restart"
    assert reloaded_restart.permanent.permanent_instant_items == {"淡水", "布匹"}
    assert reloaded_restart.daily.observed_effective_durations_s["食盐"] == 420.0

    # (B) 模拟运行中已完成校准，随后在冷却/非工厂期间发生人工退让并恢复 -> _apply_guard_recovery_cleanup 清动态层
    fp = resolve_factory_progress_state(harness.ctx)
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.buildings["海水提取厂"] = BuildingQueueState(
        "海水提取厂",
        ("食盐",),
        slot1_remaining_s=300.0,
        recorded_at_ms=200_000,
        next_claim_at_ms=500_000,
    )
    store.save(fp)

    # 准备最小 _refresh_context_for_snapshot 与 scheduler stub 验证 _apply_guard_recovery_cleanup
    session.scheduler = MagicMock()
    session.scheduler.on_guard_recovered = MagicMock()
    async def _noop_async(*_a: Any, **_kw: Any) -> None:
        return None
    session.scheduler.refresh_eligibility = _noop_async
    harness.ctx.hydrate_persisted_state = _noop_async  # type: ignore[method-assign]
    engine._refresh_context_for_snapshot = lambda _s, now_ms: (harness.ctx, None)  # type: ignore[method-assign]

    asyncio.run(
        engine._apply_guard_recovery_cleanup(
            session, now_ms=250_000, human_interrupted=True
        )
    )

    reloaded_yield = store.load(7, current_day_key=harness.ctx.day_key)
    assert reloaded_yield.dynamic.calibrated is False
    assert reloaded_yield.dynamic.buildings == {}
    assert reloaded_yield.dynamic.dirty_reason == "human_yield"
    assert reloaded_yield.permanent.permanent_instant_items == {"淡水", "布匹"}
    assert reloaded_yield.daily.observed_effective_durations_s["食盐"] == 420.0


def test_spec4_step3_same_building_instant_fill_gated_by_consumption() -> None:
    """Spec #4：第 3 步空厂排完非秒产后，仅在消耗了本厂秒产且低于水位时才用剩余空位补本厂秒产。"""
    inv = {
        "碎布": 2000,
        "海藻": 2000,
        "木材": 2000,
        "废金属": 2000,
        "塑料": 2000,
        "橡胶": 50,
        "防水漆": 50,
        "布匹": 40,  # 低于目标 50，但长绳不消耗布匹！
        "长绳": 10,
        "木板": 40,  # 低于目标 50，且防水地板消耗木板！
        "防水地板": 10,
    }

    # (A) 材料厂排长绳（消耗碎布+海藻，不消耗本厂秒产布匹）-> 绝不往空位补布匹！
    plan_no_consume = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"材料厂": ["布匹", "长绳"]},
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"布匹"},
        daily_known_durations_s={"长绳": 600.0},
    )
    assert [s.item for s in plan_no_consume.steps] == ["长绳"]
    assert plan_no_consume.same_building_instant_fills == ()
    assert plan_no_consume.total_occupied_slots == 1

    # (B) 建材厂排防水地板（消耗本厂秒产木板 20 + 材料厂秒产防水漆 3）->
    # 新契约下非空厂队尾不再补本厂秒产（same_building_instant_fills=()），
    # 但若材料厂仍空着则仍精准触发跨厂空队列秒产定向回补
    plan_consumed = plan_empty_building_cycle(
        "建材厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"建材厂": ["木板", "防水地板"], "材料厂": ["防水漆"]},
        keep_stock=50,
        raw_inventory=inv,
        permanent_instant_items={"木板", "防水漆"},
        daily_known_durations_s={"防水地板": 600.0},
        empty_buildings=["建材厂", "材料厂"],
    )
    assert [s.item for s in plan_consumed.steps] == ["防水地板"]
    assert plan_consumed.same_building_instant_fills == ()
    assert plan_consumed.total_occupied_slots == 1
    assert plan_consumed.other_empty_buildings_to_refill == {"材料厂": ("防水漆",)}


def test_spec5_collect_pingpong_removed_and_produce_writes_wakeup_cooldown() -> None:
    """Spec #5：清理旧乒乓常量与独立收货任务，且 produce 第 4 步收工同步 nextClaimAt 唤醒点。"""
    assert not hasattr(factory_mod, "MAX_IDLE_INSTANT_PINGPONG_ROUNDS")
    assert not hasattr(factory_mod, "FactoryCollectTask")

    ring = [("材料厂", 2)]
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 50, "长绳": 10}
    unit, reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"布匹": 0.0, "长绳": 600.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    fp.daily.daily_non_instant_items.add("长绳")
    fp.daily.observed_effective_durations_s["长绳"] = 600.0

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(unit, harness.ctx, no_deps=True, inject_stock=init_stock)
    )
    assert rep.ok is True

    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["nextWakeupMs"] is not None
    cds = harness.ctx.get_module_cooldowns("island.factory")
    assert cds.get("nextClaimAt") == out["nextWakeupMs"]


# ══════════════════════════════════════════════════════════════════════════
# Standards 轴回归测试
# ══════════════════════════════════════════════════════════════════════════


def test_standards1_special_building_sync_never_inflates_unrelated_raw_inventory() -> None:
    """Standards #1（规范 #2）：无关物品 raw=3 < reserved=10 经过选种厂/兵工厂服务后，raw_inventory 严禁被虚增回 10。"""
    from backend.engine.modules.island.factory_unified.special_buildings import (
        sync_free_stock_delta_to_raw,
    )

    raw_inventory = {"木板": 3, "绿洲原种": 100, "小麦种子": 2}
    reserved_inventory = {"木板": 10, "绿洲原种": 20, "小麦种子": 0}
    before_free = {
        k: max(0, raw_inventory.get(k, 0) - reserved_inventory.get(k, 0))
        for k in (set(raw_inventory) | set(reserved_inventory))
    }
    assert before_free == {"木板": 0, "绿洲原种": 80, "小麦种子": 2}

    # 模拟选种厂消耗 10 绿洲原种、产出 1 小麦种子；无关物品木板完全未动
    after_free = dict(before_free)
    after_free["绿洲原种"] -= 10
    after_free["小麦种子"] += 1

    sync_free_stock_delta_to_raw(before_free, after_free, raw_inventory)

    assert raw_inventory["木板"] == 3  # 绝不被虚增成 10！
    assert raw_inventory["绿洲原种"] == 90
    assert raw_inventory["小麦种子"] == 3


def test_standards2_subpackage_structure_single_source_constant_and_immutable_planner() -> None:
    """Standards #2（规范 #3）：子包拆解达标、常量单源导入、移除死参数、frozen dataclass 映射真正不可变。"""
    pkg_dir = Path("backend/engine/modules/island/factory_unified")
    expected_files = (
        "__init__.py",
        "skip_gate.py",
        "click_ops.py",
        "special_buildings.py",
        "runtime.py",
        "instant_ops.py",
        "finalize.py",
        "loop.py",
    )
    for fname in expected_files:
        fpath = pkg_dir / fname
        assert fpath.is_file(), f"缺少拆包模块: {fpath}"
        line_count = len(fpath.read_text(encoding="utf-8").splitlines())
        assert line_count < 1500, f"{fpath} 行数超标: {line_count}"

    assert (
        planner_mod.DEFAULT_MIN_BATCH_DURATION_S
        is ledger_mod.DEFAULT_MIN_BATCH_DURATION_S
    )

    # 死参数 daily_non_instant_items 已清理
    assert "daily_non_instant_items" not in inspect.signature(
        select_next_item_for_empty_building
    ).parameters
    assert "daily_non_instant_items" not in inspect.signature(
        plan_empty_building_cycle
    ).parameters

    # frozen dataclass 中的映射字段真正不可变
    plan = plan_empty_building_cycle(
        "材料厂",
        recipes=DEFAULT_RECIPE_CATALOG,
        unlocked_items_by_building={"材料厂": ["长绳"]},
        keep_stock=10,
        raw_inventory={"碎布": 500, "海藻": 500},
        daily_known_durations_s={"长绳": 600.0},
    )
    with pytest.raises(TypeError):
        plan.consumed_ingredients["碎布"] = 999  # type: ignore[index]
    with pytest.raises(TypeError):
        plan.projected_raw_inventory["碎布"] = 999  # type: ignore[index]


def test_standards3_reserved_yield_never_calls_report_shortage_modal() -> None:
    """Standards #3（规范 #1 / ADR-0027）：按表品名级礼让返回独立状态 priority_yield，绝不调用 ctx.report_shortage_modal 伪造缺料弹窗。"""
    ring = [("金属厂", 2)]
    # 铜锭需 废金属 80 + 玻璃 60 + 淡水 7；物理淡水=10（游戏不缺料），但高优模块在需求表中需要淡水 -> 命中按表品名级礼让
    init_stock = {"废金属": 500, "玻璃": 500, "淡水": 10, "粗铁": 50, "铜锭": 0}
    unit, reg, harness, _sim = _build_unified_produce_sim(
        ring=ring,
        initial_stock=init_stock,
        item_real_durations_s={"粗铁": 0.0, "铜锭": 600.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("粗铁")
    fp.daily.daily_non_instant_items.add("铜锭")
    fp.daily.observed_effective_durations_s["铜锭"] = 600.0

    # 验证按表礼让返回独立状态 priority_yield，绝不调用 ctx.report_shortage_modal 伪造缺料弹窗
    shortage_modal_calls: list[str | None] = []
    orig_report = harness.ctx.report_shortage_modal

    def _spy_report(item: str | None = None, *, task_id: str | None = None) -> None:
        shortage_modal_calls.append(item)
        orig_report(item, task_id=task_id)

    harness.ctx.report_shortage_modal = _spy_report  # type: ignore[method-assign]

    from backend.engine.modules.island.factory_unified.click_ops import (
        _click_queue_single_no_probe,
    )

    harness.bundle.raw_input.click(0, 0, label="open_start_factory")
    node = harness.ctx.recipes["铜锭"]
    outcome, _rem, _ev, _f = _click_queue_single_no_probe(
        harness.ctx,
        fp,
        official_name="金属厂",
        node=node,
        slot_fallback_idx=1,
        ordered_recipes=factory_mod.ordered_recipes_for_building(
            harness.ctx.recipes, "金属厂"
        ),
        scroll_state={"row3": False},
        already_selected=False,
        raw_inventory=dict(init_stock),
        forbidden_ingredients=frozenset({"淡水"}),
        live_calibrated_items=set(),
        allow_instant_promotion=False,
    )
    assert outcome == "priority_yield"
    assert shortage_modal_calls == []


def test_standards3_refill_stalled_buildings_distinguishes_transient_vs_unrecoverable() -> None:
    """Standards #3（规范 #1）：refill_stalled_buildings 仅记录缺不可产基础原料/农作物的建筑；
    因暂缺上游次级制作材料或已达上限而 crafted_cnt==0 时仅当步跳过，后续恢复后仍可正常回补。
    """
    from backend.engine.modules.island.factory_unified.loop import (
        _has_unrecoverable_base_shortage,
    )

    # 长绳需要 碎布(base raw) + 海藻(base raw)：海藻=0 属于不可产基础原料缺失 -> 不可恢复
    rope_node = DEFAULT_RECIPE_CATALOG["长绳"]
    assert _has_unrecoverable_base_shortage(
        rope_node, {"碎布": 500, "海藻": 0}, DEFAULT_RECIPE_CATALOG
    ) is True

    # 铜锭需要 废金属(base raw) + 玻璃(base raw) + 淡水(crafted)：基础原料充足、仅淡水=0 -> 可产次级制作材料暂缺，绝非不可恢复！
    copper_node = DEFAULT_RECIPE_CATALOG["铜锭"]
    assert _has_unrecoverable_base_shortage(
        copper_node, {"废金属": 500, "玻璃": 500, "淡水": 0}, DEFAULT_RECIPE_CATALOG
    ) is False

    # 若废金属也缺 -> 不可恢复
    assert _has_unrecoverable_base_shortage(
        copper_node, {"废金属": 0, "玻璃": 500, "淡水": 100}, DEFAULT_RECIPE_CATALOG
    ) is True


def test_standards4_factory_card_uses_glossary_term_xian_shi_bu_ku() -> None:
    """Standards #4（规范 #4）：工厂卡片文案对齐 GLOSSARY.md 规范术语「闲时补库」，不再出现「备货补库」。"""
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit, _, harness, _ = _build_unified_produce_sim(
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 2000, "布匹": 45},
        item_real_durations_s={"布匹": 0.0},
        keep_stock=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "布匹": 45},
        )
    )
    assert rep.ok is True

    card = mod.build_card(harness.ctx)  # type: ignore[arg-type]
    assert any(kv["label"] == "闲时补库" and "5" in kv["value"] for kv in card.kv_list)
    assert not any("备货补库" in kv["label"] for kv in card.kv_list)
    latest_title = str((card.latest or {}).get("title") or "")
    assert "备货补库" not in latest_title
    assert "闲时补库" in latest_title
