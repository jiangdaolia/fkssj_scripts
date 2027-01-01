"""Issue #170 专项单测：工厂最早到期驱动主循环静止冷却与高优定时事件提前唤醒。"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskRole,
)
from backend.engine.assembly import build_default_fact_store
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import DegradedBuildingRecord
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from tests.helpers.autonomous_stubs import FunctionTaskUnit

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


class _DummyModule:
    def __init__(
        self,
        module_id: str,
        tasks: tuple[FunctionTaskUnit, ...],
        *,
        target_card: str = "登录与连接",
    ) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
        )
        self._tasks = tasks

    def task_units(self) -> tuple[FunctionTaskUnit, ...]:
        return self._tasks

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return tuple(u.descriptor for u in self._tasks)

    def build_cards(self, ctx: CycleContext) -> dict[str, dict[str, Any]]:
        _ = ctx
        return {}


def _make_stub_unit(
    task_id: str,
    *,
    role: TaskRole = TaskRole.STANDALONE,
    tier: PriorityTier | None = PriorityTier.P2,
    order: int = 10,
    supplies_categories: tuple[str, ...] = (),
) -> FunctionTaskUnit:
    desc = TaskDescriptor(
        task_id=task_id,
        display_name=task_id,
        role=role,
        default_tier=None if role is TaskRole.BOOTSTRAP else tier,
        default_order=order,
        finish_scope=FinishScope.CYCLE,
        supplies_categories=supplies_categories,
    )
    return FunctionTaskUnit(
        desc,
        eligibility_fn=lambda _v: TaskEligibility.runnable(),
        execute_fn=lambda _ctx: TaskExecutionDraft.completed(FinishScope.CYCLE),
    )


def _build_scheduler_for_priority_tests(
    tmp_path: Path,
    now_ms: int,
) -> tuple[TaskScheduler, CycleContext]:
    reg = ModuleRegistry()
    reg.register(
        _DummyModule(
            "test.bootstrap",
            (_make_stub_unit("test.bootstrap:init", role=TaskRole.BOOTSTRAP, tier=None),),
        )
    )
    reg.register(
        _DummyModule(
            "test.p0",
            (_make_stub_unit("test.p0:event", role=TaskRole.STANDALONE, tier=PriorityTier.P0),),
        )
    )
    reg.register(
        _DummyModule(
            "test.p1a",
            (_make_stub_unit("test.p1a:cargo", role=TaskRole.STANDALONE, tier=PriorityTier.P1),),
        )
    )
    reg.register(
        _DummyModule(
            "test.p1b",
            (_make_stub_unit("test.p1b:radar", role=TaskRole.STANDALONE, tier=PriorityTier.P1),),
        )
    )
    reg.register(
        _DummyModule(
            "test.p2ref",
            (
                _make_stub_unit(
                    "test.p2ref:factory",
                    role=TaskRole.PRODUCER,
                    tier=PriorityTier.P2,
                    supplies_categories=("crafted",),
                ),
            ),
        )
    )
    reg.register(
        _DummyModule(
            "test.p2peer",
            (_make_stub_unit("test.p2peer:peer", role=TaskRole.STANDALONE, tier=PriorityTier.P2),),
        )
    )
    reg.register(
        _DummyModule(
            "test.p3",
            (_make_stub_unit("test.p3:floater", role=TaskRole.STANDALONE, tier=PriorityTier.P3),),
        )
    )
    desired_cfg: dict[str, Any] = {"basic": {"hostingTime": "00:00-24:00"}}
    proj = project_scheduling_config(desired_cfg, module_registry=reg)
    ledger = SharedResourceLedger()
    fact_store = build_default_fact_store(clock_fn=lambda: now_ms)
    sched = TaskScheduler(
        registry=reg,
        ledger=ledger,
        fact_store=fact_store,
        clock_fn=lambda: now_ms,
    )
    store = StateStore(tmp_path / "prio.db", clock=lambda: now_ms)
    sink = EngineSink(store)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="test-epoch",
        desired_config=desired_cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        clock_fn=lambda: now_ms,
        ledger=ledger,
        fact_store=fact_store,
    )
    return sched, ctx


async def _build_real_engine_session(
    tmp_path: Path,
    *,
    now_ms: int,
    factory_enabled: bool = True,
    factory_produce: bool | None = None,
    demand_produce: bool = False,
    disabled_factories: list[str] | None = None,
    task_priorities: dict[str, list[str]] | None = None,
    scheduler_config: RealSchedulerConfig | None = None,
) -> tuple[RealExecutionEngine, int, Any]:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    if task_priorities is not None:
        cfg["basic"]["taskPriorities"] = copy.deepcopy(task_priorities)
    cfg["island"]["factory"]["enabled"] = factory_enabled
    cfg["island"]["factory"]["produce"] = (
        factory_enabled if factory_produce is None else factory_produce
    )
    cfg["island"]["factory"]["gain"] = factory_enabled
    cfg["island"]["factory"]["demandProduce"] = demand_produce
    cfg["island"]["factory"]["disabledFactories"] = list(disabled_factories or [])
    cfg["island"]["cargo"] = True
    cfg["gather"]["floater"] = True
    cfg["world"]["radar"]["enabled"] = True

    store = StateStore(tmp_path / "console.db", clock=lambda: now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="工厂唤醒测试号",
        channel="微信小游戏",
        server_name="S1",
        server_no="1",
        account_code="acc-factory-wake-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    engine = RealExecutionEngine(
        sink,
        module_registry=build_default_module_registry(),
        clock=lambda: now_ms,
        auto_bind_platform_ports=False,
        enable_background_loop=False,
        scheduler_config=scheduler_config or RealSchedulerConfig(startup_delay_s=0.0),
    )
    await engine.start(aid, cfg, config_revision=1)
    session = engine._sessions[aid]
    assert session.scheduler is not None
    assert session.modular_ctx is not None
    return engine, aid, session


def _make_factory_progress_state(
    *,
    account_id: int,
    now_ms: int,
    buildings: dict[str, BuildingQueueState],
    calibrated: bool = True,
    dirty_reason: str | None = None,
) -> AccountFactoryProgressState:
    return AccountFactoryProgressState(
        account_id=account_id,
        daily=FactoryDailyCalibration(day_key="2026-12-18"),
        dynamic=FactoryDynamicProgress(
            calibrated=calibrated,
            buildings=buildings,
            last_full_calibration_ms=now_ms,
            dirty_reason=dirty_reason,
        ),
    )


# ---------------------------------------------------------------------------
# 1. TaskScheduler.earliest_higher_priority_schedule_wake_ms 单元测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_earliest_higher_priority_schedule_wake_ms_filters_by_tier_and_state(
    tmp_path: Path,
) -> None:
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    sched, ctx = _build_scheduler_for_priority_tests(tmp_path, now_ms)
    await sched.hydrate(ctx)

    # 初始无定时等待任务 -> None
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.p2ref:factory", now_ms=now_ms
        )
        is None
    )
    # 不存在的参考任务或 BOOTSTRAP 参考任务 -> None
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="nonexistent:task", now_ms=now_ms
        )
        is None
    )
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.bootstrap:init", now_ms=now_ms
        )
        is None
    )

    # 设置各档位 WAITING_SCHEDULE：P0(5m), P1a(18m), P1b(12m), P2peer(7m), P3(6m)
    sched._slots["test.p0:event"].wake_at_ms = now_ms + 5 * 60_000
    sched._slots["test.p1a:cargo"].wake_at_ms = now_ms + 18 * 60_000
    sched._slots["test.p1b:radar"].wake_at_ms = now_ms + 12 * 60_000
    sched._slots["test.p2peer:peer"].wake_at_ms = now_ms + 7 * 60_000
    sched._slots["test.p3:floater"].wake_at_ms = now_ms + 6 * 60_000

    # include_p0=False（默认）：跳过 P0、排除 P2/P3，取 P1 中最小值 12m
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.p2ref:factory", now_ms=now_ms
        )
        == now_ms + 12 * 60_000
    )

    # include_p0=True：纳入 P0，取 min(5m, 12m, 18m) = 5m
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.p2ref:factory", now_ms=now_ms, include_p0=True
        )
        == now_ms + 5 * 60_000
    )

    # P1b 被暂停后，仅剩 P1a(18m)
    sched.set_task_paused("test.p1b:radar", True, now_ms=now_ms)
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.p2ref:factory", now_ms=now_ms
        )
        == now_ms + 18 * 60_000
    )

    # 参考任务不在 _slots 但传入 fallback_tier=P2 时，仍按 fallback_tier 比较并命中 P1a(18m)
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="nonexistent:task",
            now_ms=now_ms,
            fallback_tier=PriorityTier.P2,
        )
        == now_ms + 18 * 60_000
    )

    # P1a 过期（<= now_ms）时忽略，仅剩 P2/P3 均不高于 P2 -> 返回 None
    sched._slots["test.p1a:cargo"].wake_at_ms = now_ms
    assert (
        sched.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="test.p2ref:factory", now_ms=now_ms
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. RealExecutionEngine 工厂到期驱动与高优提前唤醒回归矩阵
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quiescent_cooldown_aligns_to_factory_due_without_upper_cap(tmp_path: Path) -> None:
    """场景 1：工厂最早到期在 45 分钟后 -> 直接睡满 45 分钟，不被 5~10 分钟截断。"""
    cfg = RealSchedulerConfig()
    assert cfg.quiescent_cooldown_min_s == 300.0
    assert cfg.quiescent_cooldown_max_s == 600.0
    assert cfg.factory_wakeup_min_cooldown_s == 10.0

    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000
    engine, aid, session = await _build_real_engine_session(tmp_path, now_ms=now_ms)
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                slot1_remaining_s=2700.0,
                recorded_at_ms=now_ms,
                next_claim_at_ms=factory_due,
            )
        },
    ))

    tier, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert tier == "quiescent"
    assert wake_min == factory_due
    assert wake_max == factory_due
    assert t_reg == factory_due
    assert next_wake == factory_due
    assert wake_kind == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_takes_min_of_enabled_factories_ignoring_disabled(
    tmp_path: Path,
) -> None:
    """场景 2：多工厂队列取未禁用厂 min(next_claim_at_ms)，禁用厂更早时间戳不干扰；且不混入未过滤的 produce_view.wake_at_ms。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        disabled_factories=["服装厂"],  # 网页简称「服装厂」应规范化为官方建筑名「服装作坊」
    )
    disabled_earlier = now_ms + 10 * 60_000
    enabled_earliest = now_ms + 30 * 60_000
    enabled_later = now_ms + 50 * 60_000

    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "服装作坊": BuildingQueueState(
                official_name="服装作坊",
                queue_slots=("皮衣",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=disabled_earlier,
            ),
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=enabled_later,
            ),
            "金属厂": BuildingQueueState(
                official_name="金属厂",
                queue_slots=("铁锭",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=enabled_earliest,
            ),
        },
    ))

    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == wake_max == t_reg == next_wake == enabled_earliest
    assert wake_kind == "regular"

    # 若所有未禁用建筑均未记录未来 next_claim_at_ms，即使 island.factory:produce 自身持有 WAITING_SCHEDULE
    # 也绝不混入未经过禁用/降级过滤的 produce_view.wake_at_ms，而是安全回退默认 5~10 分钟窗口
    sched_wake = now_ms + 22 * 60_000
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=None,
            )
        },
    ))
    session.scheduler._slots["island.factory:produce"].wake_at_ms = sched_wake
    assert [
        c
        for c in engine._collect_registered_module_wakeups(
            session, now_ms=now_ms, independent_module_loops=False
        )
        if c.module_id == "island.factory"
    ] == []
    _, wake_min2, wake_max2, t_reg2, next_wake2, wake_kind2 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min2 == now_ms + 300_000
    assert wake_max2 == now_ms + 600_000
    assert wake_min2 <= t_reg2 <= wake_max2
    assert next_wake2 == t_reg2
    assert wake_kind2 == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_skips_expired_and_enforces_debounce_floor(
    tmp_path: Path,
) -> None:
    """场景 3：过期时间戳自动跳过/回退 5~10 分钟防死循环；极近未来（3s 后）受 10s 防抖底线保护。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    engine, aid, session = await _build_real_engine_session(tmp_path, now_ms=now_ms)

    # 仅存在过期时间戳（<= now_ms）-> 返回 None，回退 5~10 分钟
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms - 60_000,
                next_claim_at_ms=now_ms - 1_000,
            ),
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms,
            ),
        },
    ))
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == now_ms + 300_000
    assert wake_max == now_ms + 600_000
    assert wake_min <= t_reg <= wake_max
    assert next_wake == t_reg
    assert wake_kind == "regular"

    # 极近未来（3s 后）-> 受默认 10s 防抖底线保护，不 0~3s 死循环
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=now_ms + 3_000,
            )
        },
    ))
    _, wake_min2, wake_max2, t_reg2, next_wake2, wake_kind2 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min2 == wake_max2 == t_reg2 == next_wake2 == now_ms + 10_000
    assert wake_kind2 == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_p0_lightweight_truncation_preserves_factory_regular_wake(
    tmp_path: Path,
) -> None:
    """场景 4：P0 定时唤醒更早（8m）-> next_wake_at == p0_due, wake_kind == 'p0_schedule', regular_wake_at_ms == factory_due。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000
    p0_due = now_ms + 8 * 60_000

    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        task_priorities={"P0": ["world.radar"]},
    )
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=factory_due,
            )
        },
    ))
    session.scheduler._slots["world.radar"].wake_at_ms = p0_due

    await engine._enter_quiescent_cooling(session, now_ms=now_ms, increment_cycle=True)
    assert session.run_status == "cooling"
    assert session.next_wake_at == p0_due
    assert session.next_wake_kind == "p0_schedule"
    assert session.regular_wake_at_ms == factory_due
    assert session.next_wake_min_at == factory_due
    assert session.next_wake_max_at == factory_due

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_higher_priority_p1_wakes_early_while_p2_p3_do_not(
    tmp_path: Path,
) -> None:
    """场景 5 & 6：P1 定时唤醒更早（12m 贸易订单货轮）提前唤醒；P2/P3（6m 漂浮物/挂机宝箱）不打断工厂 45m 睡眠。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000
    p3_floater_due = now_ms + 6 * 60_000
    p2_radar_due = now_ms + 9 * 60_000
    p1_cargo_due = now_ms + 12 * 60_000

    engine, aid, session = await _build_real_engine_session(tmp_path, now_ms=now_ms)
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=factory_due,
            )
        },
    ))

    # 先仅设置 P3 漂浮物（6m）与默认 P2 联盟情报（9m）-> 均不高于工厂（P2），不打断 45m 睡眠
    session.scheduler._slots["island.floater:scan"].wake_at_ms = p3_floater_due
    session.scheduler._slots["world.radar"].wake_at_ms = p2_radar_due
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == wake_max == t_reg == next_wake == factory_due
    assert wake_kind == "regular"

    # 再设置 P1 贸易订单货轮返航（12m，严格高于工厂 P2）-> 提前唤醒至 12m
    session.scheduler._slots["island.cargo:berth_1"].wake_at_ms = p1_cargo_due
    _, wake_min2, wake_max2, t_reg2, next_wake2, wake_kind2 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min2 == wake_max2 == t_reg2 == next_wake2 == p1_cargo_due
    assert wake_kind2 == "regular"

    # 若 P1 贸易订单货轮返航晚于工厂到期（如 60m > 45m）-> 仍按工厂 45m 唤醒
    session.scheduler._slots["island.cargo:berth_1"].wake_at_ms = now_ms + 60 * 60_000
    _, wake_min3, wake_max3, t_reg3, next_wake3, wake_kind3 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min3 == wake_max3 == t_reg3 == next_wake3 == factory_due
    assert wake_kind3 == "regular"

    # 若 P1 定时事件在极近未来（3s）-> 同样受 10s 最小防抖底线约束
    session.scheduler._slots["island.cargo:berth_1"].wake_at_ms = now_ms + 3_000
    _, wake_min4, wake_max4, t_reg4, next_wake4, wake_kind4 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min4 == wake_max4 == t_reg4 == next_wake4 == now_ms + 10_000
    assert wake_kind4 == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case_name",
    [
        "factory_disabled",
        "produce_paused",
        "produce_degraded",
        "state_missing",
        "not_calibrated",
        "dirty_human_yield",
        "empty_queues",
    ],
)
async def test_quiescent_cooldown_falls_back_to_default_window_when_factory_ineligible(
    tmp_path: Path,
    case_name: str,
) -> None:
    """场景 7：工厂关闭/暂停/降级/动态层未校准或标脏/无队列 -> 自动回退 5~10 分钟默认冷却窗口。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000

    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        factory_enabled=(case_name != "factory_disabled"),
    )

    if case_name == "state_missing":
        session.modular_ctx.set_module_service("island.factory.progress_state", None)
    elif case_name == "empty_queues":
        session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
            account_id=aid,
            now_ms=now_ms,
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=(),
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=factory_due,
                )
            },
        ))
    else:
        session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
            account_id=aid,
            now_ms=now_ms,
            calibrated=(case_name != "not_calibrated"),
            dirty_reason="human_yield" if case_name == "dirty_human_yield" else None,
            buildings={
                "材料厂": BuildingQueueState(
                    official_name="材料厂",
                    queue_slots=("绳子",),
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=factory_due,
                )
            },
        ))

    if case_name == "produce_paused":
        session.scheduler.set_task_paused("island.factory:produce", True, now_ms=now_ms)
    elif case_name == "produce_degraded":
        session.scheduler.mark_task_degraded(
            "island.factory:produce",
            reason="模拟当日降级",
            ctx=session.modular_ctx,
            now_ms=now_ms,
        )

    assert [
        c
        for c in engine._collect_registered_module_wakeups(
            session, now_ms=now_ms, independent_module_loops=False
        )
        if c.module_id == "island.factory"
    ] == []
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == now_ms + 300_000
    assert wake_max == now_ms + 600_000
    assert wake_min <= t_reg <= wake_max
    assert next_wake == t_reg
    assert wake_kind == "regular"

    await engine.stop(aid)


# ---------------------------------------------------------------------------
# 3. PR #172 双轴审查边界回归：produce 关闭、优先级继承、单建筑降级
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quiescent_cooldown_p1_wakes_early_when_factory_enabled_but_produce_slot_missing(
    tmp_path: Path,
) -> None:
    """回归 1：ADR-0024 下 factory_enabled=True & legacy produce=False 仍强锁定启用槽位；且即使 produce 槽位缺失，P1 定时事件仍按 fallback_tier=P2 提前截断 45m 睡眠。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000
    p1_cargo_due = now_ms + 12 * 60_000
    p2_radar_due = now_ms + 8 * 60_000

    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        factory_enabled=True,
        factory_produce=False,
    )
    # ADR-0024 强锁定：旧档案 produce=False 在总开关开启时仍自动矫正启用
    assert "island.factory:produce" in session.scheduler._slots
    # 模拟槽位缺失场景，验证 fallback_tier=P2 兜底不退化
    session.scheduler._slots.pop("island.factory:produce")
    assert "island.factory:produce" not in session.scheduler._slots

    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=factory_due,
            )
        },
    ))
    # P2 同档定时不截断，P1 贸易订单货轮返航应截断 45m 睡眠
    session.scheduler._slots["world.radar"].wake_at_ms = p2_radar_due
    _, wake_min0, wake_max0, t_reg0, next_wake0, wake_kind0 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min0 == wake_max0 == t_reg0 == next_wake0 == factory_due
    assert wake_kind0 == "regular"

    session.scheduler._slots["island.cargo:berth_1"].wake_at_ms = p1_cargo_due
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == wake_max == t_reg == next_wake == p1_cargo_due
    assert wake_kind == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_p1_wakes_early_over_p2_factory_with_active_demands(
    tmp_path: Path,
) -> None:
    """回归 2：ADR-0027 退役跨模块优先级继承后，即便模块需求表存在高优订单，island.factory:produce 始终保持静态 P2，不吞掉其他 P1 定时唤醒。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    factory_due = now_ms + 45 * 60_000
    p1_berth2_due = now_ms + 12 * 60_000

    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        demand_produce=True,
    )
    assert session.ledger is not None and session.demand_table is not None
    session.ledger.set_inventory_snapshot(
        stock={"木材": 100, "废金属": 100, "塑料": 100},
        in_progress={},
    )
    # 1 号泊位贸易订单写入模块需求表 -> 工厂保持静态配置 P2，绝不发生跨模块动态提权
    session.demand_table.set_demands(
        "island.cargo:berth_1",
        {"木板": 1},
        demand_source="trade",
    )
    produce_view = session.scheduler.get_task_view("island.factory:produce", now_ms=now_ms)
    assert produce_view.configured_tier is PriorityTier.P2
    assert produce_view.effective_tier is PriorityTier.P2

    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=factory_due,
            )
        },
    ))
    # 2 号泊位贸易订单货轮在 12m 后返航（P1）
    session.scheduler._slots["island.cargo:berth_2"].wake_at_ms = p1_berth2_due

    assert (
        session.scheduler.earliest_higher_priority_schedule_wake_ms(
            reference_task_id="island.factory:produce",
            now_ms=now_ms,
            include_p0=False,
        )
        == p1_berth2_due
    )
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == wake_max == t_reg == next_wake == p1_berth2_due
    assert wake_kind == "regular"

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_quiescent_cooldown_excludes_degraded_building_and_unfiltered_produce_wake(
    tmp_path: Path,
) -> None:
    """回归 3：单建筑降级过滤（降级建筑更早 next_claim_at_ms 与 produce_view.wake_at_ms 均被排除，仅取未降级未禁用建筑的最早时间）。"""
    now_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    degraded_earlier = now_ms + 8 * 60_000
    disabled_earlier = now_ms + 10 * 60_000
    produce_slot_earlier = now_ms + 9 * 60_000
    healthy_earliest = now_ms + 32 * 60_000
    healthy_later = now_ms + 50 * 60_000

    engine, aid, session = await _build_real_engine_session(
        tmp_path,
        now_ms=now_ms,
        disabled_factories=["服装厂"],
    )
    # 标记「建材厂」单建筑降级，同时在 produce 槽写入来自已降级/禁用建筑的更早 wake_at_ms
    session.modular_ctx.degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="建材厂",
            module_card="工厂",
            reason="模拟单建筑定位失败降级",
            stage="factory_enter",
            recorded_at_ms=now_ms,
        )
    )
    session.scheduler._slots["island.factory:produce"].wake_at_ms = produce_slot_earlier
    session.modular_ctx.set_module_service("island.factory.progress_state", _make_factory_progress_state(
        account_id=aid,
        now_ms=now_ms,
        buildings={
            "建材厂": BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=degraded_earlier,
            ),
            "服装作坊": BuildingQueueState(
                official_name="服装作坊",
                queue_slots=("皮衣",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=disabled_earlier,
            ),
            "金属厂": BuildingQueueState(
                official_name="金属厂",
                queue_slots=("铁锭",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=healthy_earliest,
            ),
            "材料厂": BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                recorded_at_ms=now_ms,
                next_claim_at_ms=healthy_later,
            ),
        },
    ))

    fac_cands = [
        c
        for c in engine._collect_registered_module_wakeups(
            session, now_ms=now_ms, independent_module_loops=False
        )
        if c.module_id == "island.factory"
    ]
    assert len(fac_cands) == 1 and fac_cands[0].wake_at_ms == healthy_earliest
    _, wake_min, wake_max, t_reg, next_wake, wake_kind = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now_ms)
    )
    assert wake_min == wake_max == t_reg == next_wake == healthy_earliest
    assert wake_kind == "regular"

    await engine.stop(aid)
