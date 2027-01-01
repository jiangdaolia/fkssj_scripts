"""`FactWakeupCoordinator` 前置事实依赖、干净 HUD 早醒与独立循环组唤醒协调纯单元测试（Spec #330 / #350）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleLoopPolicy,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
    TaskState,
    WaitingReason,
    WithdrawReason,
)
from backend.engine.core.fact_store import CallableFactProvider, FactStore
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler_coordination import FactWakeupCoordinator
from backend.engine.core.scheduler_policy import PriorityPreemptionPolicy, TaskSlot
from backend.engine.scheduling_projector import project_scheduling_config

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


class _CleanHudWakeTask(_DummyTask):
    def __init__(self, descriptor: TaskDescriptor, *, wake_on_token: str = "WAKE") -> None:
        super().__init__(descriptor)
        self._wake_on_token = wake_on_token

    def should_wake_from_clean_hud(self, ctx: TaskExecutionContext, hud_frame: Any) -> bool:
        _ = ctx
        return hud_frame == self._wake_on_token


class _DummyModule(BaseGameplayModule):
    def __init__(self, module_id: str, units: tuple[BaseAutonomousTask, ...]) -> None:
        self._desc = ModuleDescriptor(
            module_id=module_id,
            target_card="测试卡片",
            domain="demo",
        )
        self._units = units

    @property
    def descriptor(self) -> ModuleDescriptor:
        return self._desc

    def task_units(self) -> tuple[BaseAutonomousTask, ...]:
        return self._units


def _make_registry_from_units(*units: BaseAutonomousTask) -> ModuleRegistry:
    grouped: dict[str, list[BaseAutonomousTask]] = {}
    for u in units:
        mod_id = u.descriptor.task_id.split(":", 1)[0]
        grouped.setdefault(mod_id, []).append(u)
    reg = ModuleRegistry()
    for mod_id, items in grouped.items():
        reg.register(_DummyModule(mod_id, tuple(items)))
    return reg


def _make_slots(registry: ModuleRegistry, *, now_ms: int = 1_000_000) -> dict[str, TaskSlot]:
    return {
        tdesc.task_id: TaskSlot(descriptor=tdesc, reg_order=idx, ready_since_ms=now_ms)
        for idx, tdesc in enumerate(registry.all_tasks())
    }


def _make_seq_counter() -> tuple[list[int], Any]:
    counter = [0]

    def _next() -> int:
        counter[0] += 1
        return counter[0]

    return counter, _next


def _make_ctx(now_ms: int) -> CycleContext:
    return CycleContext(
        account_id=1,
        epoch="ep-test",
        day_key="2026-06-01",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=None,  # type: ignore[arg-type]
        now_ms_override=now_ms,
    )


def test_sync_fact_dependencies_hard_blocks_soft_never_blocks_and_recovers() -> None:
    """硬依赖缺失且提供者暂停/降级时阻塞为 `WAITING_FACT`；软依赖绝不阻塞；提供者恢复后自动解锁。"""
    t_prov = TaskDescriptor(
        task_id="demo.prov:run",
        display_name="提供者",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=10,
        supplies_categories=("crafted",),
        provides_facts=(FactProvision(fact_key="fact.stock", scope=FactScope.WAVE),),
    )
    t_hard = TaskDescriptor(
        task_id="demo.hard:run",
        display_name="硬依赖",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        demand_source="hard_ds",
        requires_facts=(FactRequirement(fact_key="fact.stock", hard=True),),
    )
    t_soft = TaskDescriptor(
        task_id="demo.soft:run",
        display_name="软依赖",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=30,
        demand_source="soft_ds",
        requires_facts=(FactRequirement(fact_key="fact.stock", hard=False),),
    )
    reg = _make_registry_from_units(_DummyTask(t_prov), _DummyTask(t_hard), _DummyTask(t_soft))
    slots = _make_slots(reg)
    fact_store = FactStore()
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({})
    coord = FactWakeupCoordinator(registry=reg, fact_store=fact_store, policy=policy)

    now_ms = _shanghai_ms(2026, 6, 1, 10, 0)
    _, next_seq = _make_seq_counter()

    # 提供者暂停 -> 硬依赖被阻塞并给出中文摘要；软依赖不阻塞
    slots["demo.prov:run"].manual_paused = True
    coord.sync_fact_dependencies(slots, now_ms, next_ready_seq_fn=next_seq)
    assert coord.derive_slot_state(slots["demo.hard:run"], now_ms) == (
        TaskState.WAITING,
        WaitingReason.WAITING_FACT.value,
    )
    assert slots["demo.hard:run"].fact_block_reasons == {"fact.stock": "fact_provider_paused"}
    assert "提供者已暂停" in slots["demo.hard:run"].fact_wait_summary
    assert coord.derive_slot_state(slots["demo.soft:run"], now_ms)[0] is TaskState.READY

    # 提供者恢复 READY -> 硬依赖自动解除阻塞并刷新 ready_seq
    slots["demo.prov:run"].manual_paused = False
    coord.sync_fact_dependencies(slots, now_ms + 1_000, next_ready_seq_fn=next_seq)
    assert coord.derive_slot_state(slots["demo.hard:run"], now_ms + 1_000)[0] is TaskState.READY
    assert slots["demo.hard:run"].ready_seq == 1


def test_resolve_fact_prerequisite_transitive_builtin_skip_and_strict_stage_soft_facts() -> None:
    """前置槽位解析支持传递闭包、内置 FactProvider 免调度跳过，以及 `strict_stage_soft_facts` 阶段约束。"""
    t_boot_root = TaskDescriptor(
        task_id="demo.boot_root:cal",
        display_name="根建账",
        role=TaskRole.BOOTSTRAP,
        default_tier=None,
        default_order=1,
        provides_facts=(FactProvision(fact_key="fact.root", scope=FactScope.WAVE),),
    )
    t_boot_mid = TaskDescriptor(
        task_id="demo.boot_mid:cal",
        display_name="中建账",
        role=TaskRole.BOOTSTRAP,
        default_tier=None,
        default_order=2,
        requires_facts=(FactRequirement(fact_key="fact.root", hard=True),),
        provides_facts=(FactProvision(fact_key="fact.mid", scope=FactScope.WAVE),),
    )
    t_stage0 = TaskDescriptor(
        task_id="demo.stage0:work",
        display_name="阶段0任务",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P2,
        default_order=10,
        demand_source="s0",
        requires_facts=(
            FactRequirement(fact_key="fact.mid", hard=False),
            FactRequirement(fact_key="fact.builtin", hard=True),
        ),
    )
    reg = _make_registry_from_units(
        _DummyTask(t_boot_root),
        _DummyTask(t_boot_mid),
        _DummyTask(t_stage0),
    )
    slots = _make_slots(reg)

    async def _fake_provide(_ctx: Any) -> dict[str, Any]:
        return {"fact.builtin": True}

    fact_store = FactStore(
        providers=(
            CallableFactProvider(
                provider_id="builtin.demo",
                provides=(FactProvision(fact_key="fact.builtin", scope=FactScope.WAVE),),
                fn=_fake_provide,
            ),
        )
    )
    now_ms = _shanghai_ms(2026, 6, 1, 10, 0)

    # 1) 传递闭包：stage0 软依赖 boot_mid，boot_mid 硬依赖 boot_root -> 应返回最深前置 boot_root
    policy_no_stage = PriorityPreemptionPolicy(registry=reg)
    policy_no_stage.refresh_priorities({})
    coord = FactWakeupCoordinator(registry=reg, fact_store=fact_store, policy=policy_no_stage)
    prereq = coord.resolve_fact_prerequisite_slot(slots["demo.stage0:work"], slots, now_ms)
    assert prereq is not None and prereq.descriptor.task_id == "demo.boot_root:cal"

    # 2) strict_stage_soft_facts：当 boot_mid 处于更后阶段（stage 1 > stage 0）时，不拉起后阶段软依赖提供者
    loop_policy = CycleLoopPolicy(
        ordered_task_stages=(("demo.stage0:work",), ("demo.boot_mid:cal",)),
        strict_stage_soft_facts=True,
    )
    policy_stage = PriorityPreemptionPolicy(registry=reg, cycle_loop_policy=loop_policy)
    policy_stage.refresh_priorities({})
    coord_stage = FactWakeupCoordinator(
        registry=reg,
        fact_store=fact_store,
        policy=policy_stage,
        cycle_loop_policy=loop_policy,
    )
    assert coord_stage.resolve_fact_prerequisite_slot(slots["demo.stage0:work"], slots, now_ms) is None


def test_clean_hud_early_wakeup_probe_and_schedule_wake_queries() -> None:
    """干净 HUD 早醒仅在存在覆写探针且命中时提前唤醒；P0 与全量唤醒查询遵守城战独占窗与跨日规则。"""
    t_wake = TaskDescriptor(
        task_id="demo.wake:probe",
        display_name="可早醒任务",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        default_order=10,
    )
    t_p0 = TaskDescriptor(
        task_id="demo.p0:evt",
        display_name="P0事件",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=5,
    )
    from backend.engine.modules.city_war.task import CityWarModule

    reg = _make_registry_from_units(_CleanHudWakeTask(t_wake, wake_on_token="CLEAN_HIT"), _DummyTask(t_p0))
    reg.register(CityWarModule())
    slots = _make_slots(reg)
    fact_store = FactStore()
    policy = PriorityPreemptionPolicy(registry=reg)
    policy.refresh_priorities({"world": {"cityWar": {"enabled": True, "online": True}}})
    coord = FactWakeupCoordinator(registry=reg, fact_store=fact_store, policy=policy)

    now_ms = _shanghai_ms(2026, 6, 1, 12, 0)
    slots["demo.wake:probe"].wake_at_ms = now_ms + 120_000
    slots["demo.p0:evt"].wake_at_ms = now_ms + 60_000

    assert coord.earliest_p0_schedule_wake_ms(slots, now_ms=now_ms) == now_ms + 60_000
    assert coord.earliest_any_schedule_wake_ms(slots, now_ms=now_ms) == now_ms + 60_000

    # 城战独占窗内非城战任务被屏蔽，earliest_any 返回 21:00 城战结束时刻
    cw_now_ms = _shanghai_ms(2026, 6, 1, 20, 10)
    slots["demo.p0:evt"].wake_at_ms = cw_now_ms + 60_000
    assert coord.earliest_p0_schedule_wake_ms(slots, now_ms=cw_now_ms) is None
    assert coord.earliest_any_schedule_wake_ms(slots, now_ms=cw_now_ms) == _shanghai_ms(2026, 6, 1, 21, 0)

    # 干净 HUD 探针未命中不唤醒，命中后唤醒并清空 wake_at_ms
    ctx = _make_ctx(now_ms)
    _, next_seq = _make_seq_counter()
    assert (
        coord.wake_scheduled_tasks_from_clean_hud(
            slots, ctx, "OTHER_FRAME", now_ms=now_ms, next_ready_seq_fn=next_seq
        )
        == []
    )
    assert (
        coord.wake_scheduled_tasks_from_clean_hud(
            slots, ctx, "CLEAN_HIT", now_ms=now_ms, next_ready_seq_fn=next_seq
        )
        == ["demo.wake:probe"]
    )
    assert slots["demo.wake:probe"].wake_at_ms is None
    assert coord.derive_slot_state(slots["demo.wake:probe"], now_ms)[0] is TaskState.READY


def test_independent_group_finalization_post_triggers_and_manual_trigger_isolation() -> None:
    """独立循环组全部成员完成后按解析器落定冷却并武装后置任务；有降级成员时不武装后置；手动直启仅重算单槽位。"""
    t_g1 = TaskDescriptor(
        task_id="demo.grp:a",
        display_name="组A",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=10,
        supplies_categories=("crafted",),
    )
    t_g2 = TaskDescriptor(
        task_id="demo.grp:b",
        display_name="组B",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=20,
        supplies_categories=("crafted",),
    )
    t_post = TaskDescriptor(
        task_id="demo.post:gather",
        display_name="后置补采",
        role=TaskRole.GATHERER,
        default_tier=PriorityTier.P2,
        default_order=30,
        supplies_categories=("gatherable",),
    )
    reg = _make_registry_from_units(_DummyTask(t_g1), _DummyTask(t_g2), _DummyTask(t_post))
    slots = _make_slots(reg)
    slots["demo.post:gather"].finish_scope = FinishScope.CYCLE

    loop_policy = CycleLoopPolicy(
        independent_module_loops=True,
        independent_loop_groups=(("grp_main", ("demo.grp:a", "demo.grp:b")),),
        post_completion_triggers=(("grp_main", ("demo.post:gather",)),),
        post_completion_invalidate_facts=("fact.hud.raw",),
        fallback_cooldown_s=300.0,
    )
    now_ms = _shanghai_ms(2026, 6, 1, 14, 0)
    fact_store = FactStore()
    fact_store.set_fact(
        "fact.hud.raw",
        {"wood": 10},
        scope=FactScope.WAVE,
        observed_at_ms=now_ms,
        day_key="2026-06-01",
    )
    policy = PriorityPreemptionPolicy(registry=reg, cycle_loop_policy=loop_policy)
    policy.refresh_priorities({})
    coord = FactWakeupCoordinator(
        registry=reg,
        fact_store=fact_store,
        policy=policy,
        cycle_loop_policy=loop_policy,
        group_wakeup_resolver=lambda gid, _ctx, ts: (ts + 600_000, f"{gid}_10m"),
    )
    ctx = _make_ctx(now_ms)
    _, next_seq = _make_seq_counter()

    # 仅完成组内第一个任务时，组尚未收口、后置任务保持未武装
    slots["demo.grp:a"].finish_scope = FinishScope.CYCLE
    coord.finalize_independent_group_if_complete(
        slots,
        "demo.grp:a",
        TaskExecutionOutcome.completed(),
        ctx=ctx,
        now_ms=now_ms,
        next_ready_seq_fn=next_seq,
    )
    assert coord.is_group_completed_this_wave("demo.grp:a") is False
    assert coord.is_unarmed_post_trigger("demo.post:gather") is True

    # 第二个任务也完成 -> 整组统一挂起至 +10m、失效声明事实并武装后置任务
    slots["demo.grp:b"].finish_scope = FinishScope.CYCLE
    coord.finalize_independent_group_if_complete(
        slots,
        "demo.grp:b",
        TaskExecutionOutcome.completed(),
        ctx=ctx,
        now_ms=now_ms,
        next_ready_seq_fn=next_seq,
    )
    assert coord.is_group_completed_this_wave("demo.grp:a") is True
    assert slots["demo.grp:a"].wake_at_ms == now_ms + 600_000
    assert slots["demo.grp:b"].wake_at_ms == now_ms + 600_000
    assert slots["demo.grp:a"].wait_summary == "grp_main_10m"
    assert fact_store.is_fresh("fact.hud.raw", now_ms=now_ms, day_key="2026-06-01") is False
    assert coord.is_unarmed_post_trigger("demo.post:gather") is False
    assert coord.derive_slot_state(slots["demo.post:gather"], now_ms)[0] is TaskState.READY

    # 手动直启收尾仅重算单槽位冷却，不覆写同组其他槽位
    slots["demo.grp:a"].wake_at_ms = None
    slots["demo.grp:a"].finish_scope = FinishScope.CYCLE
    slots["demo.grp:b"].wake_at_ms = now_ms + 999_000
    coord.finalize_manual_triggered_slot(
        slots["demo.grp:a"],
        TaskExecutionOutcome.completed(),
        ctx=ctx,
        now_ms=now_ms + 5_000,
    )
    assert slots["demo.grp:a"].wake_at_ms == now_ms + 605_000
    assert slots["demo.grp:b"].wake_at_ms == now_ms + 999_000


def test_independent_group_degraded_member_suppresses_post_trigger_and_uses_fallback_cooldown() -> None:
    """独立循环组内存在降级成员时，仍落定兜底冷却但不武装后置任务；跨日只读预测正确解锁当日完结 P0。"""
    t_g1 = TaskDescriptor(
        task_id="demo.grp2:a",
        display_name="组2A",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=10,
        supplies_categories=("crafted",),
    )
    t_post = TaskDescriptor(
        task_id="demo.post2:gather",
        display_name="后置2",
        role=TaskRole.GATHERER,
        default_tier=PriorityTier.P2,
        default_order=20,
        supplies_categories=("gatherable",),
    )
    t_p0 = TaskDescriptor(
        task_id="demo.p0day:evt",
        display_name="当日P0",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=5,
    )
    reg = _make_registry_from_units(_DummyTask(t_g1), _DummyTask(t_post), _DummyTask(t_p0))
    slots = _make_slots(reg)
    slots["demo.post2:gather"].finish_scope = FinishScope.CYCLE
    slots["demo.p0day:evt"].finish_scope = FinishScope.DAILY
    slots["demo.p0day:evt"].finished_day_key = "2026-06-01"

    loop_policy = CycleLoopPolicy(
        independent_module_loops=True,
        independent_loop_groups=(("grp2", ("demo.grp2:a",)),),
        post_completion_triggers=(("grp2", ("demo.post2:gather",)),),
        fallback_cooldown_s=300.0,
    )
    policy = PriorityPreemptionPolicy(registry=reg, cycle_loop_policy=loop_policy)
    policy.refresh_priorities({})
    coord = FactWakeupCoordinator(
        registry=reg,
        fact_store=FactStore(),
        policy=policy,
        cycle_loop_policy=loop_policy,
        group_wakeup_resolver=None,
    )

    now_ms = _shanghai_ms(2026, 6, 1, 23, 55)
    ctx = _make_ctx(now_ms)
    _, next_seq = _make_seq_counter()

    # 组内唯一成员降级完结 -> 落定 300s fallback_5m 冷却，但绝不武装后置任务
    slots["demo.grp2:a"].finish_scope = FinishScope.CYCLE
    coord.finalize_independent_group_if_complete(
        slots,
        "demo.grp2:a",
        TaskExecutionOutcome.degraded("simulated_error"),
        ctx=ctx,
        now_ms=now_ms,
        next_ready_seq_fn=next_seq,
    )
    assert slots["demo.grp2:a"].wake_at_ms == now_ms + 300_000
    assert slots["demo.grp2:a"].wait_summary == "fallback_5m"
    assert coord.is_unarmed_post_trigger("demo.post2:gather") is True

    # 同日内 P0 已 DAILY 完结 -> has_due_or_ready_p0 为 False；跨到次日 00:01 -> 自动解锁返回 True
    assert coord.has_due_or_ready_p0(slots, now_ms=now_ms, current_day_key="2026-06-01") is False
    next_day_ms = _shanghai_ms(2026, 6, 2, 0, 1)
    assert coord.has_due_or_ready_p0(slots, now_ms=next_day_ms, current_day_key="2026-06-01") is True
    assert (
        coord.would_have_ready_after_guard_recovery(
            slots,
            now_ms=next_day_ms,
            current_day_key="2026-06-01",
        )
        is True
    )
