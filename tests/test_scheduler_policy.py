"""`PriorityPreemptionPolicy` 优先级排序、城战压制、同面板组汇聚与抢占裁决纯单元测试（Spec #330 / #350）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleLoopPolicy,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskRole,
    TaskState,
    WithdrawReason,
)
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_policy import (
    ConfiguredTaskPriority,
    PriorityPreemptionPolicy,
    TaskSlot,
    derive_slot_state,
    resolve_configured_task_priorities,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


class _DummyTask(BaseAutonomousTask):
    def __init__(self, descriptor: TaskDescriptor) -> None:
        self._descriptor = descriptor

    @property
    def descriptor(self) -> TaskDescriptor:
        return self._descriptor

    async def enter(self, ctx: TaskExecutionContext) -> EntryVerificationResult:
        _ = ctx
        return EntryVerificationResult.ok()

    async def execute(self, ctx: TaskExecutionContext) -> TaskExecutionDraft:
        _ = ctx
        return TaskExecutionDraft.completed()

    async def withdraw(
        self, ctx: TaskExecutionContext, reason: WithdrawReason
    ) -> None:
        _ = (ctx, reason)


class _DummyModule(BaseGameplayModule):
    def __init__(self, module_id: str, descriptors: tuple[TaskDescriptor, ...]) -> None:
        self._desc = ModuleDescriptor(
            module_id=module_id,
            target_card="测试卡片",
            domain="demo",
        )
        self._units = tuple(_DummyTask(d) for d in descriptors)

    @property
    def descriptor(self) -> ModuleDescriptor:
        return self._desc

    def task_units(self) -> tuple[BaseAutonomousTask, ...]:
        return self._units


def _make_registry(*descs: TaskDescriptor) -> ModuleRegistry:
    grouped: dict[str, list[TaskDescriptor]] = {}
    for d in descs:
        mod_id = d.task_id.split(":", 1)[0]
        grouped.setdefault(mod_id, []).append(d)
    reg = ModuleRegistry()
    for mod_id, items in grouped.items():
        reg.register(_DummyModule(mod_id, tuple(items)))
    return reg


def _make_slots(registry: ModuleRegistry, *, now_ms: int = 1_000_000) -> dict[str, TaskSlot]:
    return {
        tdesc.task_id: TaskSlot(descriptor=tdesc, reg_order=idx, ready_since_ms=now_ms)
        for idx, tdesc in enumerate(registry.all_tasks())
    }


def test_resolve_configured_priorities_explicit_demand_and_tail_buckets() -> None:
    """`basic.taskPriorities` 覆盖优先、`demandPriority` 决定消费单排序与移除降档、采集/尾任务落入尾桶。"""
    t_cons_a = TaskDescriptor(
        task_id="demo.cons_a:run",
        display_name="消费A",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=10,
        demand_source="cons_a",
    )
    t_cons_b = TaskDescriptor(
        task_id="demo.cons_b:run",
        display_name="消费B",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        demand_source="cons_b",
    )
    t_cons_removed = TaskDescriptor(
        task_id="demo.cons_c:run",
        display_name="消费C",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=30,
        demand_source="cons_c",
    )
    t_gather = TaskDescriptor(
        task_id="demo.gather:run",
        display_name="补采",
        role=TaskRole.GATHERER,
        default_tier=PriorityTier.P2,
        default_order=5,
        supplies_categories=("gatherable",),
    )
    reg = _make_registry(t_cons_a, t_cons_b, t_cons_removed, t_gather)

    cfg: dict[str, Any] = {
        "basic": {"taskPriorities": {"P0": ["demo.gather:run"]}},
        "island": {"factory": {"demandPriority": ["cons_b", "cons_a"]}},
    }
    resolved = resolve_configured_task_priorities(reg, cfg)

    assert resolved["demo.gather:run"] == ConfiguredTaskPriority(
        configured_tier=PriorityTier.P0,
        intra_tier_order=(0, 0, 5),
    )
    assert resolved["demo.cons_b:run"].configured_tier is PriorityTier.P1
    assert resolved["demo.cons_a:run"].configured_tier is PriorityTier.P1
    assert resolved["demo.cons_b:run"].intra_tier_order < resolved["demo.cons_a:run"].intra_tier_order
    assert resolved["demo.cons_c:run"].configured_tier is PriorityTier.P2
    assert resolved["demo.cons_c:run"].removed_from_demand_priority is True


def test_dispatch_sort_key_stage_order_p0_jump_and_custom_priority_override() -> None:
    """阶段序模式下 P0/P1 非阶段任务可插队至阶段前；用户自定义 `basic.taskPriorities` 后退出阶段序按档位排。"""
    t_stage0 = TaskDescriptor(
        task_id="demo.s0:run",
        display_name="阶段0",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=10,
        supplies_categories=("crafted",),
    )
    t_stage1 = TaskDescriptor(
        task_id="demo.s1:run",
        display_name="阶段1",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=20,
        supplies_categories=("crafted",),
    )
    t_p0 = TaskDescriptor(
        task_id="demo.event:p0",
        display_name="强时效P0",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=30,
    )
    t_p2_extra = TaskDescriptor(
        task_id="demo.extra:p2",
        display_name="额外P2",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        default_order=5,
    )
    reg = _make_registry(t_stage0, t_stage1, t_p0, t_p2_extra)
    slots = _make_slots(reg)
    loop_policy = CycleLoopPolicy(
        ordered_task_stages=(("demo.s0:run",), ("demo.s1:run",)),
    )
    policy = PriorityPreemptionPolicy(registry=reg, cycle_loop_policy=loop_policy)
    policy.refresh_priorities({})

    assert policy.should_use_stage_order() is True
    ordered = [s.descriptor.task_id for s in policy.sort_schedulable_slots(slots.values(), slots)]
    assert ordered == ["demo.event:p0", "demo.s0:run", "demo.s1:run", "demo.extra:p2"]

    # 用户自定义 taskPriorities 后不再使用阶段序，按档位与自定义顺位严格排序
    policy.refresh_priorities({"basic": {"taskPriorities": {"P1": ["demo.s1:run"]}}})
    assert policy.has_custom_task_priorities() is True
    assert policy.should_use_stage_order() is False
    ordered_custom = [
        s.descriptor.task_id for s in policy.sort_schedulable_slots(slots.values(), slots)
    ]
    assert ordered_custom[:2] == ["demo.event:p0", "demo.s1:run"]


def test_dispatch_sort_key_rewarded_ad_same_tier_rotation() -> None:
    """激励广告同档位任务按账本 `rotation_rank` 跨波次公平轮转，不破坏用户跨档排序。"""
    t_ad1 = TaskDescriptor(
        task_id="demo.ad1:claim",
        display_name="广告1",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=10,
    )
    t_ad2 = TaskDescriptor(
        task_id="demo.ad2:claim",
        display_name="广告2",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=20,
    )
    reg = _make_registry(t_ad1, t_ad2)
    slots = _make_slots(reg)

    class _FakeAdLedger:
        task_order = ("demo.ad1:claim", "demo.ad2:claim")
        rotation_offset = 1
        has_rotation_yield = False

        def effective_max_per_wake(self, _cfg: Any) -> int:
            return 2

        def rotation_rank(self, task_id: str) -> int:
            return 0 if task_id == "demo.ad2:claim" else 1

    policy = PriorityPreemptionPolicy(registry=reg, rewarded_ad_ledger=_FakeAdLedger())
    policy.refresh_priorities({})
    ordered = [s.descriptor.task_id for s in policy.sort_schedulable_slots(slots.values(), slots)]
    assert ordered == ["demo.ad2:claim", "demo.ad1:claim"]


def test_city_war_exclusive_window_suppresses_non_city_war_and_preempts_p0() -> None:
    """城战独占窗（19:58–21:00）压制所有非 `cityWar.*` 候选任务，并强制让权正在运行的 P0 非城战任务。"""
    t_p0_other = TaskDescriptor(
        task_id="world.other:loot",
        display_name="非城战P0",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=10,
        preemptible=True,
    )
    t_city_war = TaskDescriptor(
        task_id="cityWar.core:battle",
        display_name="联盟城战",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=20,
    )
    reg = _make_registry(t_p0_other, t_city_war)
    slots = _make_slots(reg)
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({"world": {"cityWar": {"enabled": True, "online": True}}})

    in_window_ms = _shanghai_ms(2026, 6, 1, 20, 15)
    after_window_ms = _shanghai_ms(2026, 6, 1, 21, 0)

    assert policy.is_suppressed_by_city_war("world.other:loot", in_window_ms) is True
    assert policy.is_suppressed_by_city_war("cityWar.core:battle", in_window_ms) is False
    assert policy.is_suppressed_by_city_war("world.other:loot", after_window_ms) is False

    ready_in = policy.select_ready_schedulable_slots(slots, in_window_ms)
    assert [s.descriptor.task_id for s in ready_in] == ["cityWar.core:battle"]

    running = slots["world.other:loot"]
    running.is_running = True
    assert policy.should_preempt_running(running, (), now_ms=in_window_ms) is True
    assert policy.should_preempt_running(running, (), now_ms=after_window_ms) is False


def test_should_preempt_running_tier_dwell_manual_trigger_and_bootstrap_boundaries() -> None:
    """校验同档不抢占、跨档抢占、min_dwell_s 防抖与 P0 豁免、手动直启抢占以及 bootstrap 仅被无缺事实 P0 抢占。"""
    t_boot = TaskDescriptor(
        task_id="demo.boot:cal",
        display_name="建账",
        role=TaskRole.BOOTSTRAP,
        default_tier=None,
        default_order=1,
        preemptible=True,
    )
    t_p0 = TaskDescriptor(
        task_id="demo.p0:urgent",
        display_name="P0事件",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=10,
        preemptible=True,
    )
    t_p1 = TaskDescriptor(
        task_id="demo.p1:order",
        display_name="P1订单",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        demand_source="order",
    )
    t_p2_dwell = TaskDescriptor(
        task_id="demo.p2:gather",
        display_name="P2补采",
        role=TaskRole.GATHERER,
        default_tier=PriorityTier.P2,
        default_order=30,
        supplies_categories=("gatherable",),
        preemptible=True,
        min_dwell_s=15.0,
    )
    t_p2_peer = TaskDescriptor(
        task_id="demo.p2:peer",
        display_name="P2兄弟",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        default_order=35,
    )
    reg = _make_registry(t_boot, t_p0, t_p1, t_p2_dwell, t_p2_peer)
    slots = _make_slots(reg)
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({})

    t0 = 10_000_000
    running_p2 = slots["demo.p2:gather"]
    running_p2.is_running = True
    running_p2.running_started_at_ms = t0
    running_p2.dwell_started_at_ms = t0

    # 同档位不抢占
    assert policy.should_preempt_running(running_p2, [slots["demo.p2:peer"]], now_ms=t0 + 20_000) is False

    # 跨档 P1 在 15s 最小驻留窗内被屏蔽，满 15s 后放行
    assert policy.should_preempt_running(running_p2, [slots["demo.p1:order"]], now_ms=t0 + 5_000) is False
    assert policy.should_preempt_running(running_p2, [slots["demo.p1:order"]], now_ms=t0 + 15_000) is True

    # P0 永久豁免 15s 最小驻留窗
    assert policy.should_preempt_running(running_p2, [slots["demo.p0:urgent"]], now_ms=t0 + 1_000) is True

    # 手动直启豁免 15s 防抖且可打断非 P0（即便同档）
    slots["demo.p2:peer"].manual_trigger_pending = True
    assert policy.should_preempt_running(running_p2, [slots["demo.p2:peer"]], now_ms=t0 + 1_000) is True

    # 手动直启的 P2 不可打断正在运行的 P0
    running_p2.is_running = False
    running_p0 = slots["demo.p0:urgent"]
    running_p0.is_running = True
    assert policy.should_preempt_running(running_p0, [slots["demo.p2:peer"]], now_ms=t0 + 20_000) is False
    slots["demo.p2:peer"].manual_trigger_pending = False
    running_p0.is_running = False

    # BOOTSTRAP 仅在 P0 且无前置事实依赖时才允许抢占
    running_boot = slots["demo.boot:cal"]
    running_boot.is_running = True
    assert policy.should_preempt_running(running_boot, [slots["demo.p1:order"]], now_ms=t0) is False
    assert (
        policy.should_preempt_running(
            running_boot,
            [slots["demo.p0:urgent"]],
            now_ms=t0,
            has_fact_prerequisite_fn=lambda _slot, _ts: True,
        )
        is False
    )
    assert (
        policy.should_preempt_running(
            running_boot,
            [slots["demo.p0:urgent"]],
            now_ms=t0,
            has_fact_prerequisite_fn=lambda _slot, _ts: False,
        )
        is True
    )


def test_should_preempt_running_protects_hard_fact_provider_and_inherits_rank() -> None:
    """运行中任务正在产出未新鲜硬前置事实时：依赖方不可反抢占，且提供者临时继承依赖方高档位抵御中档抢占。"""
    t_provider = TaskDescriptor(
        task_id="demo.prov:scan",
        display_name="事实提供者",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P3,
        default_order=10,
        supplies_categories=("crafted",),
        preemptible=True,
        provides_facts=(FactProvision(fact_key="fact.alpha", scope=FactScope.WAVE),),
    )
    t_dependent_p0 = TaskDescriptor(
        task_id="demo.dep:p0",
        display_name="依赖方P0",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P0,
        default_order=10,
        demand_source="dep",
        requires_facts=(FactRequirement(fact_key="fact.alpha", hard=True),),
    )
    t_bystander_p1 = TaskDescriptor(
        task_id="demo.other:p1",
        display_name="旁观P1",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P1,
        default_order=20,
    )
    reg = _make_registry(t_provider, t_dependent_p0, t_bystander_p1)
    slots = _make_slots(reg)
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({})

    fact_store = FactStore()
    running = slots["demo.prov:scan"]
    running.is_running = True
    now_ms = _shanghai_ms(2026, 6, 1, 12, 0)

    # 仅依赖方就绪 -> 不可反向抢占正在产事实的提供者
    assert (
        policy.should_preempt_running(
            running,
            [slots["demo.dep:p0"]],
            now_ms=now_ms,
            fact_store=fact_store,
        )
        is False
    )

    # 依赖方 P0 与旁观者 P1 同时就绪 -> 提供者继承 P0 档位，P1 旁观者不可打断
    assert (
        policy.should_preempt_running(
            running,
            [slots["demo.dep:p0"], slots["demo.other:p1"]],
            now_ms=now_ms,
            fact_store=fact_store,
        )
        is False
    )

    # 事实已产出并新鲜后 -> 正常允许高档位 P1 抢占 P3 提供者
    fact_store.set_fact(
        "fact.alpha",
        {"ok": True},
        scope=FactScope.WAVE,
        observed_at_ms=now_ms,
        day_key="2026-06-01",
    )
    assert (
        policy.should_preempt_running(
            running,
            [slots["demo.other:p1"]],
            now_ms=now_ms,
            fact_store=fact_store,
        )
        is True
    )


def test_collect_ready_panel_group_peers_and_earliest_higher_priority_wake() -> None:
    """同面板组仅汇聚就绪且无缺事实阻塞的兄弟任务；`earliest_higher_priority_schedule_wake_ms` 严格按大档过滤。"""
    t_primary = TaskDescriptor(
        task_id="demo.panel:a",
        display_name="面板A",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=10,
        demand_source="panel_a",
        panel_group="shared_panel",
    )
    t_peer_ready = TaskDescriptor(
        task_id="demo.panel:b",
        display_name="面板B",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        demand_source="panel_b",
        panel_group="shared_panel",
    )
    t_peer_fact_blocked = TaskDescriptor(
        task_id="demo.panel:c",
        display_name="面板C",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=15,
        demand_source="panel_c",
        panel_group="shared_panel",
        requires_facts=(FactRequirement(fact_key="fact.x", hard=True),),
    )
    t_p0 = TaskDescriptor(
        task_id="demo.p0:wake",
        display_name="P0唤醒",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=5,
    )
    t_p2_ref = TaskDescriptor(
        task_id="demo.p2:ref",
        display_name="P2参考",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=30,
        supplies_categories=("crafted",),
    )
    reg = _make_registry(t_primary, t_peer_ready, t_peer_fact_blocked, t_p0, t_p2_ref)
    slots = _make_slots(reg)
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({})

    now_ms = _shanghai_ms(2026, 6, 1, 12, 0)
    peers = policy.collect_ready_panel_group_peers(
        slots["demo.panel:a"],
        slots,
        now_ms,
        has_fact_prerequisite_fn=lambda s, _ts: s.descriptor.task_id == "demo.panel:c",
    )
    assert [u.descriptor.task_id for u in peers] == ["demo.panel:b"]

    slots["demo.p0:wake"].wake_at_ms = now_ms + 30_000
    slots["demo.panel:b"].wake_at_ms = now_ms + 60_000
    assert (
        policy.earliest_higher_priority_schedule_wake_ms(
            slots,
            reference_task_id="demo.p2:ref",
            now_ms=now_ms,
            include_p0=False,
        )
        == now_ms + 60_000
    )
    assert (
        policy.earliest_higher_priority_schedule_wake_ms(
            slots,
            reference_task_id="demo.p2:ref",
            now_ms=now_ms,
            include_p0=True,
        )
        == now_ms + 30_000
    )
    assert derive_slot_state(slots["demo.p0:wake"], now_ms)[0] is TaskState.WAITING
