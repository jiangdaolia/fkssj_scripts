"""激励广告调度内核（单任务软抢占超时覆盖、会话级广告池/波次限流账本、外跳熔断透传与 CLI --max-ads）测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    BaseGameplayModule,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskRole,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore


class _VirtualClock:
    def __init__(self, initial_ms: int = 1_770_000_000_000) -> None:
        self.now_ms = int(initial_ms)

    def __call__(self) -> int:
        return self.now_ms

    def advance(self, delta_ms: int) -> None:
        self.now_ms += int(delta_ms)


class _DummyPreemptibleTask(BaseAutonomousTask):
    def __init__(
        self,
        descriptor: TaskDescriptor,
        *,
        clock: _VirtualClock,
        withdrawal_delay_ms: int,
        trigger_p0_callback: Any = None,
    ) -> None:
        self.descriptor = descriptor
        self._clock = clock
        self._withdrawal_delay_ms = int(withdrawal_delay_ms)
        self._trigger_p0_callback = trigger_p0_callback

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        _ = view
        return TaskEligibility.runnable()

    def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        if callable(self._trigger_p0_callback):
            self._trigger_p0_callback()
        # 触发调度器记录 preempt_requested_at_ms
        assert ctx.should_preempt() is True
        self._clock.advance(self._withdrawal_delay_ms)
        return TaskExecutionDraft.preempted(claimed_made_progress=False)


class _SimpleP0Task(BaseAutonomousTask):
    def __init__(self, task_id: str, *, wake_at_ms: int) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name="高优定时任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P0,
            default_order=1,
            leaves_clean_hud=False,
        )
        self._wake_at_ms = int(wake_at_ms)

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        if view.now_ms < self._wake_at_ms:
            return TaskEligibility.waiting_schedule(self._wake_at_ms, reason="wait_p0")
        return TaskEligibility.runnable()

    def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        return TaskExecutionDraft.completed(finish_scope=FinishScope.CYCLE)


class _StubModule(BaseGameplayModule):
    def __init__(self, module_id: str, units: tuple[BaseAutonomousTask, ...], *, target_card: str = "福利") -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
            capability_id="",
        )
        self._units = units

    def task_units(self) -> tuple[BaseAutonomousTask, ...]:
        return self._units


def _make_cycle_ctx(tmp_path: Path, clock: _VirtualClock, registry: ModuleRegistry) -> CycleContext:
    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "console.db")
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()
    acc = store.create_account(
        nickname="测试角色",
        channel="微信",
        server_name="S1",
        server_no="1",
        account_code="test-175",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    proj = project_scheduling_config(cfg, module_registry=registry)
    return CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-175-1",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=clock(),
        clock_fn=clock,
    )


def test_task_descriptor_preempt_withdrawal_timeout_ms_validation() -> None:
    td_default = TaskDescriptor(
        task_id="welfare.adShop:claim",
        display_name="广告商店",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
    )
    assert td_default.preempt_withdrawal_timeout_ms is None

    td_custom = TaskDescriptor(
        task_id="welfare.adShop:claim",
        display_name="广告商店",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        preemptible=True,
        preempt_withdrawal_timeout_ms=90_000,
    )
    assert td_custom.preempt_withdrawal_timeout_ms == 90_000

    for bad_val in (0, -1, -5000, True, False, 12.5):
        with pytest.raises(ValueError, match="preempt_withdrawal_timeout_ms"):
            TaskDescriptor(
                task_id="welfare.adShop:claim",
                display_name="广告商店",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                preempt_withdrawal_timeout_ms=bad_val,  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
async def test_scheduler_respects_per_task_preempt_withdrawal_timeout_override(
    tmp_path: Path,
) -> None:
    # 1. 90_000ms 覆盖任务：60s 完成撤退 -> 不报超时
    clock_ok = _VirtualClock(1_770_000_000_000)
    p0_wake = clock_ok() + 1_000
    p0_task = _SimpleP0Task("test.p0:urgent", wake_at_ms=p0_wake)
    ad_task_ok = _DummyPreemptibleTask(
        TaskDescriptor(
            task_id="welfare.adShop:claim",
            display_name="广告商店激励广告",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            preemptible=True,
            preempt_withdrawal_timeout_ms=90_000,
            leaves_clean_hud=False,
        ),
        clock=clock_ok,
        withdrawal_delay_ms=60_000,
        trigger_p0_callback=lambda: clock_ok.advance(1_000),
    )
    reg_ok = ModuleRegistry(
        [
            _StubModule("test.p0", (p0_task,)),
            _StubModule("welfare.adShop", (ad_task_ok,)),
        ]
    )
    sched_ok = TaskScheduler(registry=reg_ok, clock_fn=clock_ok)
    ctx_ok = _make_cycle_ctx(tmp_path / "case1", clock_ok, reg_ok)
    await sched_ok.hydrate(ctx_ok)

    rec_ok = await sched_ok.step_once(ctx_ok)
    assert rec_ok is not None
    assert rec_ok.task_id == "welfare.adShop:claim"
    assert rec_ok.preempt_withdrawal_ms == 60_000
    assert rec_ok.preempt_timed_out is False
    assert sched_ok.preemption_timeouts == ()

    # 2. 90_000ms 覆盖任务：95s 才撤退 -> 报超时且告警体现 90s 预算
    clock_slow = _VirtualClock(1_770_000_000_000)
    p0_task_2 = _SimpleP0Task("test.p0:urgent", wake_at_ms=clock_slow() + 1_000)
    ad_task_slow = _DummyPreemptibleTask(
        TaskDescriptor(
            task_id="welfare.adShop:claim",
            display_name="广告商店激励广告",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            preemptible=True,
            preempt_withdrawal_timeout_ms=90_000,
            leaves_clean_hud=False,
        ),
        clock=clock_slow,
        withdrawal_delay_ms=95_000,
        trigger_p0_callback=lambda: clock_slow.advance(1_000),
    )
    reg_slow = ModuleRegistry(
        [
            _StubModule("test.p0", (p0_task_2,)),
            _StubModule("welfare.adShop", (ad_task_slow,)),
        ]
    )
    sched_slow = TaskScheduler(registry=reg_slow, clock_fn=clock_slow)
    ctx_slow = _make_cycle_ctx(tmp_path / "case2", clock_slow, reg_slow)
    await sched_slow.hydrate(ctx_slow)

    rec_slow = await sched_slow.step_once(ctx_slow)
    assert rec_slow is not None
    assert rec_slow.preempt_withdrawal_ms == 95_000
    assert rec_slow.preempt_timed_out is True
    assert len(sched_slow.preemption_timeouts) == 1
    assert "90s" in sched_slow.preemption_timeouts[0]["desc"]

    # 3. 未配置覆盖的普通任务：20s 撤退仍严格触发默认 15s 超时
    clock_def = _VirtualClock(1_770_000_000_000)
    p0_task_3 = _SimpleP0Task("test.p0:urgent", wake_at_ms=clock_def() + 1_000)
    normal_task = _DummyPreemptibleTask(
        TaskDescriptor(
            task_id="normal.mod:work",
            display_name="普通任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            preemptible=True,
            leaves_clean_hud=False,
        ),
        clock=clock_def,
        withdrawal_delay_ms=20_000,
        trigger_p0_callback=lambda: clock_def.advance(1_000),
    )
    reg_def = ModuleRegistry(
        [
            _StubModule("test.p0", (p0_task_3,)),
            _StubModule("normal.mod", (normal_task,)),
        ]
    )
    sched_def = TaskScheduler(registry=reg_def, clock_fn=clock_def)
    ctx_def = _make_cycle_ctx(tmp_path / "case3", clock_def, reg_def)
    await sched_def.hydrate(ctx_def)

    rec_def = await sched_def.step_once(ctx_def)
    assert rec_def is not None
    assert rec_def.preempt_withdrawal_ms == 20_000
    assert rec_def.preempt_timed_out is True
    assert len(sched_def.preemption_timeouts) == 1
    assert "15s" in sched_def.preemption_timeouts[0]["desc"]


def test_module_registry_still_enforces_single_module_panel_group_invariant() -> None:
    clock = _VirtualClock()
    hero_unit = _DummyPreemptibleTask(
        TaskDescriptor(
            task_id="hero.adRecruit:claim",
            display_name="英雄视频招募",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            panel_group="hero_recruit_panel",
            leaves_clean_hud=False,
        ),
        clock=clock,
        withdrawal_delay_ms=0,
    )
    antique_unit = _DummyPreemptibleTask(
        TaskDescriptor(
            task_id="antique.adRecruit:claim",
            display_name="藏品视频搜集",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            panel_group="hero_recruit_panel",
            leaves_clean_hud=False,
        ),
        clock=clock,
        withdrawal_delay_ms=0,
    )
    reg = ModuleRegistry()
    reg.register(_StubModule("hero.adRecruit", (hero_unit,)))
    with pytest.raises(ValueError, match="panel_group"):
        reg.register(_StubModule("antique.adRecruit", (antique_unit,)))


# ---------------------------------------------------------------------------
# Slice B: 会话级广告池连败冷却、maxPerWake 波次限流、公平轮转与调度挂载
# ---------------------------------------------------------------------------


def test_rewarded_ad_ledger_three_tier_failure_cooldown_pool_and_degrade() -> None:
    from enum import Enum

    from backend.engine.rewarded_ad_ledger import (
        AD_POOL_COOLDOWN_MS,
        AD_POOL_FAILURE_THRESHOLD,
        AD_TASK_DEGRADE_THRESHOLD,
        AD_UNAVAILABLE_TASK_COOLDOWN_MS,
        REWARDED_AD_MODULE_IDS,
        REWARDED_AD_TASK_IDS,
        RewardedAdSessionLedger,
    )

    class _FakeStatus(str, Enum):
        REWARDED_COMPLETED = "REWARDED_COMPLETED"
        AD_FREE_SHORTCUT = "AD_FREE_SHORTCUT"
        AD_UNAVAILABLE = "AD_UNAVAILABLE"
        ABORTED_EARLY = "ABORTED_EARLY"
        FAILED_TIMEOUT = "FAILED_TIMEOUT"

    assert REWARDED_AD_TASK_IDS == (
        "welfare.adShop:claim",
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
        "battle.trial.adSweep:claim",
        "battle.stage.adAfk:claim",
    )
    assert REWARDED_AD_MODULE_IDS == (
        "welfare.adShop",
        "hero.adRecruit",
        "antique.adRecruit",
        "battle.trial.adSweep",
        "battle.stage.adAfk",
    )
    assert AD_UNAVAILABLE_TASK_COOLDOWN_MS == 15 * 60 * 1000
    assert AD_POOL_COOLDOWN_MS == 30 * 60 * 1000
    assert AD_POOL_FAILURE_THRESHOLD == 3
    assert AD_TASK_DEGRADE_THRESHOLD == 3

    ledger = RewardedAdSessionLedger(epoch="ep-1")
    t0 = 1_770_000_000_000

    # 1. 任务 A 遭遇 AD_UNAVAILABLE -> 15m 非持久退避，其他任务不受阻
    d1 = ledger.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=t0)
    assert d1.consumed_budget is False
    assert d1.should_degrade is False
    assert d1.task_cooldown_until_ms == t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS
    assert d1.pool_cooldown_until_ms is None
    assert d1.effective_wake_at_ms == t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS
    assert d1.pool_unavailable_streak == 1
    assert d1.task_failure_streak == 1

    elig_a = ledger.check_task_eligibility("welfare.adShop:claim", now_ms=t0 + 1_000)
    assert elig_a is not None
    assert elig_a.status.value == "waiting_schedule"
    assert elig_a.persistent_schedule is False
    assert elig_a.wake_at_ms == t0 + AD_UNAVAILABLE_TASK_COOLDOWN_MS
    assert ledger.check_task_eligibility("hero.adRecruit:claim", now_ms=t0 + 1_000) is None

    # 2. 任务 B 与 C 连续 AD_UNAVAILABLE（跨任务累计 3 次）-> 激活 30m 共享广告池冷却
    d2 = ledger.record_outcome("hero.adRecruit:claim", _FakeStatus.AD_UNAVAILABLE, now_ms=t0 + 2_000)
    assert d2.pool_unavailable_streak == 2
    assert d2.pool_cooldown_until_ms is None

    d3 = ledger.record_outcome("antique.adRecruit:claim", "AD_UNAVAILABLE", now_ms=t0 + 3_000)
    assert d3.pool_unavailable_streak == 3
    assert d3.pool_cooldown_until_ms == t0 + 3_000 + AD_POOL_COOLDOWN_MS
    assert d3.effective_wake_at_ms == t0 + 3_000 + AD_POOL_COOLDOWN_MS

    # 池冷却窗内全部 5 个任务查询账本均获知共享池冷却截止时刻
    for tid in REWARDED_AD_TASK_IDS:
        elig = ledger.check_task_eligibility(tid, now_ms=t0 + 10_000)
        assert elig is not None
        assert elig.status.value == "waiting_schedule"
        assert elig.persistent_schedule is False
        assert elig.wake_at_ms == t0 + 3_000 + AD_POOL_COOLDOWN_MS

    # 3. 任一广告成功（支持 Enum 与 str；免广短路也算成功）立即清零跨任务连败与共享池冷却
    t_after = t0 + 3_000 + AD_POOL_COOLDOWN_MS + 1_000
    d_ok = ledger.record_outcome("welfare.adShop:claim", _FakeStatus.AD_FREE_SHORTCUT, now_ms=t_after)
    assert d_ok.pool_unavailable_streak == 0
    assert d_ok.task_failure_streak == 0
    assert d_ok.pool_cooldown_until_ms is None
    assert d_ok.consumed_budget is False
    assert ledger.pool_unavailable_streak == 0
    assert ledger.pool_cooldown_until_ms is None

    # 4. 单任务自身连续失败 3 次（含 AD_UNAVAILABLE / ABORTED_EARLY / FAILED_TIMEOUT）-> 返回降级信号
    ledger.record_outcome("battle.trial.adSweep:claim", _FakeStatus.ABORTED_EARLY, now_ms=t_after + 1_000)
    assert ledger.task_failure_streak("battle.trial.adSweep:claim") == 1
    d_fail2 = ledger.record_outcome(
        "battle.trial.adSweep:claim", _FakeStatus.FAILED_TIMEOUT, now_ms=t_after + 2_000
    )
    assert d_fail2.should_degrade is False
    assert d_fail2.task_failure_streak == 2
    d_fail3 = ledger.record_outcome(
        "battle.trial.adSweep:claim", "AD_UNAVAILABLE", now_ms=t_after + 3_000
    )
    assert d_fail3.should_degrade is True
    assert d_fail3.task_failure_streak == 3
    assert "连续失败" in d_fail3.degrade_reason


def test_rewarded_ad_ledger_wave_budget_shortcut_and_fair_rotation() -> None:
    from backend.engine.rewarded_ad_ledger import (
        REWARDED_AD_TASK_IDS,
        WAVE_AD_BUDGET_EXHAUSTED_REASON,
        RewardedAdSessionLedger,
    )

    t0 = 1_770_000_000_000
    cfg_unlimited = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 0}}}
    cfg_two = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 2}}}

    # 1. maxPerWake == 0：无限排空
    unlimited = RewardedAdSessionLedger(epoch="ep-unlim")
    for idx in range(5):
        dec = unlimited.record_outcome(
            "welfare.adShop:claim",
            "REWARDED_COMPLETED",
            now_ms=t0 + idx * 1_000,
            desired_config=cfg_unlimited,
        )
        assert dec.budget_exhausted is False
    assert unlimited.check_task_eligibility(
        "hero.adRecruit:claim", now_ms=t0 + 6_000, desired_config=cfg_unlimited
    ) is None

    # 2. maxPerWake == 2：仅 REWARDED_COMPLETED 扣预算，免广短路与失败不扣
    limited = RewardedAdSessionLedger(epoch="ep-lim")
    dec_vip = limited.record_outcome(
        "welfare.adShop:claim", "AD_FREE_SHORTCUT", now_ms=t0, desired_config=cfg_two
    )
    assert dec_vip.consumed_budget is False
    assert limited.wave_watched_count == 0

    dec_ab = limited.record_outcome(
        "welfare.adShop:claim", "ABORTED_EARLY", now_ms=t0 + 1_000, desired_config=cfg_two
    )
    assert dec_ab.consumed_budget is False
    assert limited.wave_watched_count == 0

    dec_1 = limited.record_outcome(
        "welfare.adShop:claim", "REWARDED_COMPLETED", now_ms=t0 + 2_000, desired_config=cfg_two
    )
    assert dec_1.consumed_budget is True
    assert dec_1.budget_exhausted is False
    assert limited.wave_watched_count == 1

    dec_2 = limited.record_outcome(
        "welfare.adShop:claim", "REWARDED_COMPLETED", now_ms=t0 + 3_000, desired_config=cfg_two
    )
    assert dec_2.consumed_budget is True
    assert dec_2.budget_exhausted is True
    assert dec_2.budget_reason == WAVE_AD_BUDGET_EXHAUSTED_REASON
    assert limited.wave_watched_count == 2

    # 预算耗尽后检查资格 -> FinishScope.CYCLE（绝不误判 FINISHED_DAILY）
    elig_yield = limited.check_task_eligibility(
        "hero.adRecruit:claim", now_ms=t0 + 4_000, desired_config=cfg_two
    )
    assert elig_yield is not None
    assert elig_yield.status.value == "finished_cycle"
    assert elig_yield.reason == WAVE_AD_BUDGET_EXHAUSTED_REASON

    # 3. 下一波 reset_wave_budget() 后游标从 hero.adRecruit:claim 续跑防饥饿
    limited.reset_wave_budget()
    assert limited.wave_watched_count == 0
    assert limited.ordered_tasks_for_wave() == (
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
        "battle.trial.adSweep:claim",
        "battle.stage.adAfk:claim",
        "welfare.adShop:claim",
    )
    assert limited.should_defer_for_rotation(
        "welfare.adShop:claim",
        ready_task_ids=REWARDED_AD_TASK_IDS,
    ) is True
    assert limited.should_defer_for_rotation(
        "hero.adRecruit:claim",
        ready_task_ids=REWARDED_AD_TASK_IDS,
    ) is False

    # 4. override_max_ads 与 exempt_wave_budget（CLI run-task 语义）
    exempt = RewardedAdSessionLedger(epoch="ep-cli", exempt_wave_budget=True)
    for idx in range(4):
        dec = exempt.record_outcome(
            "welfare.adShop:claim", "REWARDED_COMPLETED", now_ms=t0 + idx, desired_config=cfg_two
        )
        assert dec.budget_exhausted is False

    capped = RewardedAdSessionLedger(epoch="ep-cli-1", override_max_ads=1)
    dec_cap = capped.record_outcome(
        "welfare.adShop:claim", "REWARDED_COMPLETED", now_ms=t0, desired_config=cfg_unlimited
    )
    assert dec_cap.budget_exhausted is True
    assert dec_cap.wave_budget_limit == 1


@pytest.mark.asyncio
async def test_scheduler_wave_budget_reset_on_regular_wake_and_p0_isolation(
    tmp_path: Path,
) -> None:
    from backend.engine.rewarded_ad_ledger import (
        REWARDED_AD_TASK_IDS,
        WAVE_AD_BUDGET_EXHAUSTED_REASON,
        RewardedAdSessionLedger,
    )

    clock = _VirtualClock(1_770_000_000_000)
    ad_ledger = RewardedAdSessionLedger(epoch="ep-sched-1")
    executed_log: list[str] = []

    class _FakeAdTask(BaseAutonomousTask):
        def __init__(self, task_id: str, order: int) -> None:
            self.descriptor = TaskDescriptor(
                task_id=task_id,
                display_name=task_id,
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                default_order=order,
                preemptible=True,
                preempt_withdrawal_timeout_ms=90_000,
                leaves_clean_hud=False,
            )

        def evaluate_eligibility(self, view: Any) -> TaskEligibility:
            ledger = view.get_module_service("welfare.rewarded_ad.ledger")
            if ledger is not None:
                blocked = ledger.check_task_eligibility(
                    self.descriptor.task_id,
                    now_ms=view.now_ms,
                    desired_config=view.desired_config,
                )
                if blocked is not None:
                    return blocked
            return TaskEligibility.runnable()

        def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            ledger = ctx.get_module_service("welfare.rewarded_ad.ledger")
            assert ledger is not None
            if ledger.is_wave_budget_exhausted(ctx.desired_config):
                ledger.mark_yielded_for_budget(self.descriptor.task_id)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON,
                )
            executed_log.append(self.descriptor.task_id)
            dec = ledger.record_outcome(
                self.descriptor.task_id,
                "REWARDED_COMPLETED",
                now_ms=ctx.now_ms(),
                desired_config=ctx.desired_config,
            )
            if dec.budget_exhausted:
                ledger.mark_yielded_for_budget(self.descriptor.task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
            )

    units = [
        _FakeAdTask(tid, 110 + idx * 10)
        for idx, tid in enumerate(REWARDED_AD_TASK_IDS[:3])
    ]
    p0_wake = clock() + 60_000
    p0_task = _SimpleP0Task("test.p0:urgent", wake_at_ms=p0_wake)
    reg = ModuleRegistry(
        [
            _StubModule("test.p0", (p0_task,)),
            _StubModule("welfare.adShop", (units[0],)),
            _StubModule("hero.adRecruit", (units[1],)),
            _StubModule("antique.adRecruit", (units[2],)),
        ]
    )
    ctx = _make_cycle_ctx(tmp_path, clock, reg)
    ctx.desired_config["welfare"]["rewardedAd"] = {"enabled": True, "maxPerWake": 2}
    ctx.set_module_service("welfare.rewarded_ad.ledger", ad_ledger)

    sched = TaskScheduler(registry=reg, clock_fn=clock, rewarded_ad_ledger=ad_ledger)
    await sched.hydrate(ctx)

    # Wave 1：maxPerWake=2 -> 前 2 个广告任务各看 1 条，第 3 个因预算耗尽以 CYCLE 让出
    await sched.drain_until_quiescent(ctx)
    assert executed_log == ["welfare.adShop:claim", "hero.adRecruit:claim"]
    assert ad_ledger.wave_watched_count == 2
    for tid in REWARDED_AD_TASK_IDS[:3]:
        v = sched.get_task_view(tid)
        assert v.state.value == "finished"
        assert v.reason == FinishScope.CYCLE.value

    # P0 轻唤醒（is_regular_wake=False）：绝不重置波次预算，也不唤醒 P3 广告任务
    clock.advance(60_000)
    sched.on_wake_tick(now_ms=clock(), is_regular_wake=False, ctx=ctx)
    assert ad_ledger.wave_watched_count == 2
    assert sched.get_task_view("test.p0:urgent").state.value == "ready"
    assert sched.get_task_view("antique.adRecruit:claim").state.value == "finished"

    # P0 升级常规唤醒：同步清零预算并唤醒 P3 广告任务，按公平轮转先跑 antique.adRecruit:claim
    sched.upgrade_lightweight_wake_to_regular(
        now_ms=clock(),
        executed_task_ids=("test.p0:urgent",),
        ctx=ctx,
    )
    assert ad_ledger.wave_watched_count == 0
    assert sched.get_task_view("antique.adRecruit:claim").state.value == "ready"

    executed_log.clear()
    await sched.drain_until_quiescent(ctx)
    assert executed_log == ["antique.adRecruit:claim", "welfare.adShop:claim"]

    # 常规唤醒 on_wake_tick(is_regular_wake=True)：清零预算并继续轮转，下波从 hero.adRecruit:claim 起跑
    clock.advance(300_000)
    sched.on_wake_tick(now_ms=clock(), is_regular_wake=True, ctx=ctx)
    assert ad_ledger.wave_watched_count == 0
    executed_log.clear()
    await sched.drain_until_quiescent(ctx)
    assert executed_log == ["hero.adRecruit:claim", "antique.adRecruit:claim"]


def test_rewarded_ad_welfare_card_section_and_composite_assembly(tmp_path: Path) -> None:
    from backend.engine.core.card_assembler import CardAssembler
    from backend.engine.rewarded_ad_ledger import (
        RewardedAdSessionLedger,
        build_rewarded_ad_card_contribution,
        build_rewarded_ad_card_section,
    )

    clock = _VirtualClock(1_770_000_000_000)
    ad_ledger = RewardedAdSessionLedger(epoch="ep-card-1")
    ad_ledger.record_task_progress(
        "welfare.adShop:claim",
        claimed_today=3,
        daily_limit=6,
        exhausted_today=False,
        status_text="已领 3/6",
    )
    ad_ledger.record_task_progress(
        "hero.adRecruit:claim",
        claimed_today=3,
        daily_limit=3,
        exhausted_today=True,
        status_text="今日已耗尽",
    )
    ad_ledger.record_outcome(
        "welfare.adShop:claim",
        "REWARDED_COMPLETED",
        now_ms=clock(),
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 2}}},
    )

    sec = build_rewarded_ad_card_section(
        ad_ledger,
        now_ms=clock(),
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 2}}},
    )
    assert sec["id"] == "rewarded_ad"
    assert sec["title"] == "激励广告"
    assert sec["todayClaimedTotal"] == 6
    assert len(sec["rows"]) == 5
    by_task = {r["taskId"]: r for r in sec["rows"]}
    assert by_task["welfare.adShop:claim"]["claimedToday"] == 3
    assert by_task["hero.adRecruit:claim"]["exhausted"] is True

    # 验证与 CardAssembler 复合组装时全部落入「福利」卡片
    class _FakeAdModule(BaseGameplayModule):
        def __init__(self, mod_id: str) -> None:
            self.descriptor = ModuleDescriptor(
                module_id=mod_id,
                target_card="福利",
                capability_id="welfare.daily",
            )

        def build_card(self, ctx: CycleContext) -> Any:
            return build_rewarded_ad_card_contribution(
                ctx,
                module_id=self.descriptor.module_id,
            )

    reg = ModuleRegistry([_FakeAdModule("welfare.adShop"), _FakeAdModule("hero.adRecruit")])
    ctx = _make_cycle_ctx(tmp_path, clock, reg)
    ctx.desired_config["welfare"]["rewardedAd"] = {"enabled": True, "maxPerWake": 2}
    ctx.set_module_service("welfare.rewarded_ad.ledger", ad_ledger)
    ctx.degradation.mark_task_degraded(
        "antique.adRecruit:claim",
        module_id="antique.adRecruit",
        module_card="福利",
        display_name="藏品视频搜集",
        reason="连续失败 3 次",
        recorded_at_ms=clock(),
        day_key=ctx.day_key,
    )

    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    assert list(cards.keys()) == ["福利"]
    welfare_layout = cards["福利"]["layout"]
    sections = welfare_layout["overview"]["sections"]
    assert len(sections) == 1
    assert sections[0]["id"] == "rewarded_ad"
    antique_row = next(r for r in sections[0]["rows"] if r["taskId"] == "antique.adRecruit:claim")
    assert antique_row["degraded"] is True
    assert "layout" in cards["福利"] and "alert" in welfare_layout


def test_welfare_card_shows_12h_recheck_cooldown_and_clears_when_expired() -> None:
    """福利卡片在 12 小时复检冷却期内展示「冷却复检 · 下次复检 HH:MM」，到期后回归「待巡检」。"""
    from backend.engine.rewarded_ad_ledger import (
        AD_EXHAUSTED_RECHECK_COOLDOWN_KEY,
        AD_EXHAUSTED_RECHECK_COOLDOWN_MS,
        build_rewarded_ad_card_section,
    )

    t0 = 1_797_700_000_000 + 30 * 60 * 1000  # 2026-12-20 01:36:40+08:00（后半小时）
    due_ms = t0 + AD_EXHAUSTED_RECHECK_COOLDOWN_MS
    cfg = {"welfare": {"rewardedAd": {"enabled": True}}}
    daily_ledger = {
        "moduleStates": {
            "hero.adRecruit": {
                "dailyCompleted": True,
                "exhaustedToday": True,
                "claimedCount": 0,
                "dailyLimit": 3,
                "recheckDueAtMs": due_ms,
            }
        }
    }
    rt_state = {"cooldowns": {f"hero.adRecruit:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}": due_ms}}

    sec_cooling = build_rewarded_ad_card_section(
        None,
        now_ms=t0 + 60_000,
        desired_config=cfg,
        daily_ledger=daily_ledger,
        runtime_state=rt_state,
    )
    hero_cooling = next(r for r in sec_cooling["rows"] if r["taskId"] == "hero.adRecruit:claim")
    assert hero_cooling["state"] == "冷却复检"
    assert "下次复检" in hero_cooling["detail"]
    assert hero_cooling["exhausted"] is True

    sec_expired = build_rewarded_ad_card_section(
        None,
        now_ms=due_ms + 1_000,
        desired_config=cfg,
        daily_ledger=daily_ledger,
        runtime_state=rt_state,
    )
    hero_expired = next(r for r in sec_expired["rows"] if r["taskId"] == "hero.adRecruit:claim")
    assert hero_expired["state"] == "待巡检"
    assert hero_expired["exhausted"] is False


# ---------------------------------------------------------------------------
# Slice C: AD_EXTERNAL_JUMP 零点击熔断透传、RealEngine 会话账本与 CLI --max-ads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ad_external_jump_trips_circuit_breaker_zero_click_without_withdraw(
    tmp_path: Path,
) -> None:
    from enum import Enum

    from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
    from backend.engine.safety_runtime import (
        CircuitBreakerTrippedError,
        SafetyRuntime,
    )
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame
    from backend.vision.templates import VisionTemplateStore

    class _FakeFault(str, Enum):
        AD_EXTERNAL_JUMP = "AD_EXTERNAL_JUMP"

    class _FakeExternalJumpError(RuntimeError):
        def __init__(self, fault_code: Any, msg: str = "广告外跳出微信") -> None:
            super().__init__(msg)
            self.fault_code = fault_code

    tpl_store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(tpl_store)

    for fault_val in ("AD_EXTERNAL_JUMP", _FakeFault.AD_EXTERNAL_JUMP):
        bundle = build_offline_platform_ports(
            frames=[("hud_0", clean_hud)],
            template_store=tpl_store,
        )
        withdraw_called = False

        class _JumpingAdTask(BaseAutonomousTask):
            descriptor = TaskDescriptor(
                task_id="welfare.adShop:claim",
                display_name="广告商店激励广告",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P3,
                preemptible=True,
                preempt_withdrawal_timeout_ms=90_000,
                leaves_clean_hud=True,
            )

            def __init__(self, expected_fault: Any) -> None:
                self._expected_fault = expected_fault

            def enter(self, ctx: TaskExecutionContext, *, session: Any = None) -> EntryVerificationResult:
                _ = (ctx, session)
                return EntryVerificationResult.ok("广告商店")

            def execute(
                self,
                ctx: TaskExecutionContext,
                *,
                entry: EntryVerificationResult,
                session: Any = None,
            ) -> TaskExecutionDraft:
                _ = (ctx, entry, session)
                raise _FakeExternalJumpError(self._expected_fault)

            def withdraw(self, ctx: TaskExecutionContext, *, reason: Any, session: Any = None) -> None:
                nonlocal withdraw_called
                _ = (ctx, reason, session)
                withdraw_called = True

        store = StateStore(tmp_path / f"jump_{str(fault_val)}.db")
        sink = EngineSink(store)
        assets = load_static_asset_bundle()
        cfg = assets.clone_default_desired_config()
        acc = store.create_account(
            nickname="外跳测试角色",
            channel="微信",
            server_name="S1",
            server_no="1",
            account_code=f"jump-{str(fault_val)}",
            sort_order=1,
            engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
            default_desired_config=cfg,
            default_card_prefs=assets.default_card_preferences(),
        )
        acc_id = int(acc["id"])
        await sink.activate_epoch(acc_id, "ep-jump")
        safety = SafetyRuntime(
            ports=bundle.ports,
            account_id=acc_id,
            epoch="ep-jump",
            account_name="外跳测试角色",
            sink=sink,
        )
        executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True))
        unit = _JumpingAdTask(fault_val)
        reg = ModuleRegistry([_StubModule("welfare.adShop", (unit,))])
        ctx = CycleContext.for_snapshot(
            account_id=acc_id,
            epoch="ep-jump",
            desired_config=cfg,
            projection=project_scheduling_config(cfg, module_registry=reg),
            sink=sink,
            ports=bundle.ports,
            safety=safety,
        )
        sched = TaskScheduler(registry=reg, executor=executor)
        await sched.hydrate(ctx)

        with pytest.raises(CircuitBreakerTrippedError) as exc_info:
            await sched.step_once(ctx)

        assert withdraw_called is False
        assert len(bundle.raw_input.clicks) == 0
        breaker = exc_info.value.breaker
        assert breaker is not None
        assert getattr(breaker.fault_code, "value", str(breaker.fault_code)) == "AD_EXTERNAL_JUMP"
        # 不得降级该任务，必须直通全局熔断
        assert safety.degradation.is_task_degraded("welfare.adShop:claim") is False
        assert safety.run_status == "error"


def test_cli_run_task_max_ads_parsing_exemption_and_external_jump_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from backend.engine.runtime.window_mutex import FileWindowLockProbe
    from backend.cli import main as cli_main
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame

    tpl_store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(tpl_store)

    observed_limits: list[tuple[bool, int | None, int]] = []

    class _InspectLedgerTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="welfare.adShop:claim",
            display_name="广告商店激励广告",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=False,
        )

        def evaluate_eligibility(self, view: Any) -> TaskEligibility:
            _ = view
            return TaskEligibility.runnable()

        def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            ledger = ctx.get_module_service("welfare.rewarded_ad.ledger")
            assert ledger is not None
            probe_cfg = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 2}}}
            observed_limits.append(
                (
                    ledger.exempt_wave_budget,
                    ledger.override_max_ads,
                    ledger.effective_max_per_wake(probe_cfg),
                )
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
            )

    reg = ModuleRegistry([_StubModule("welfare.adShop", (_InspectLedgerTask(),))])
    lock_probe = FileWindowLockProbe(lock_path=tmp_path / "cli.lock", check_sqlite=False)

    # 1. 未传 --max-ads：默认豁免波次预算（effective == 0，即便配置 maxPerWake=2）
    bundle1 = build_offline_platform_ports(frames=[("h0", clean_hud)], template_store=tpl_store)
    rc1 = cli_main(
        ["run-task", "welfare.adShop:claim", "--json"],
        ports=bundle1.ports,
        window_lock_probe=lock_probe,
        registry=reg,
    )
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is True
    assert observed_limits[-1] == (True, None, 0)

    # 2. 传入 --max-ads 3：覆盖限流为 3
    bundle2 = build_offline_platform_ports(frames=[("h0", clean_hud)], template_store=tpl_store)
    rc2 = cli_main(
        ["run-task", "welfare.adShop:claim", "--max-ads", "3", "--json"],
        ports=bundle2.ports,
        window_lock_probe=lock_probe,
        registry=reg,
    )
    assert rc2 == 0
    capsys.readouterr()
    assert observed_limits[-1] == (False, 3, 3)

    # 3. 传入 --max-ads 0：显式不限（0）
    bundle3 = build_offline_platform_ports(frames=[("h0", clean_hud)], template_store=tpl_store)
    rc3 = cli_main(
        ["run-task", "welfare.adShop:claim", "--max-ads", "0", "--json"],
        ports=bundle3.ports,
        window_lock_probe=lock_probe,
        registry=reg,
    )
    assert rc3 == 0
    capsys.readouterr()
    assert observed_limits[-1] == (False, 0, 0)

    # 4. 传入负数 --max-ads -1：参数校验拒跑返回 2
    rc4 = cli_main(
        ["run-task", "welfare.adShop:claim", "--max-ads", "-1", "--json"],
        ports=bundle3.ports,
        window_lock_probe=lock_probe,
        registry=reg,
    )
    assert rc4 == 2
    out4 = json.loads(capsys.readouterr().out)
    assert out4["errorCode"] == "INVALID_ARGS"

    # 5. AD_EXTERNAL_JUMP 在 run-task 下直接触发熔断退出码 6 且 faultCode == AD_EXTERNAL_JUMP
    class _JumpErr(RuntimeError):
        fault_code = "AD_EXTERNAL_JUMP"

    class _CliJumpTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="welfare.adShop:claim",
            display_name="广告商店激励广告",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            leaves_clean_hud=False,
        )

        def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            raise _JumpErr("CLI 外跳拦截")

    reg_jump = ModuleRegistry([_StubModule("welfare.adShop", (_CliJumpTask(),))])
    bundle5 = build_offline_platform_ports(frames=[("h0", clean_hud)], template_store=tpl_store)
    rc5 = cli_main(
        ["run-task", "welfare.adShop:claim", "--json"],
        ports=bundle5.ports,
        window_lock_probe=lock_probe,
        registry=reg_jump,
    )
    assert rc5 == 6
    out5 = json.loads(capsys.readouterr().out)
    assert out5["errorCode"] == "CIRCUIT_BREAKER"
    assert out5["faultCode"] == "AD_EXTERNAL_JUMP"


@pytest.mark.asyncio
async def test_real_engine_mounts_epoch_scoped_rewarded_ad_ledger_and_resets_on_new_epoch(
    tmp_path: Path,
) -> None:
    from backend.engine.runtime.window_mutex import FileWindowLockProbe
    from backend.engine.real_engine import RealExecutionEngine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame

    assets = load_static_asset_bundle()
    store = StateStore(tmp_path / "real_engine_175.db")
    sink = EngineSink(store)
    cfg = assets.clone_default_desired_config()
    acc = store.create_account(
        nickname="会话账本角色",
        channel="微信",
        server_name="S1",
        server_no="1",
        account_code="epoch-175",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    acc_id = int(acc["id"])
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("h0", synthesize_clean_hud_frame(tpl_store))],
        template_store=tpl_store,
    )
    engine = RealExecutionEngine(
        sink,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        window_lock_probe=FileWindowLockProbe(lock_path=tmp_path / "eng.lock", check_sqlite=False),
    )

    await engine.start(acc_id, cfg, 1)
    ledger_1 = engine.get_rewarded_ad_ledger(acc_id)
    sched_1 = engine.get_task_scheduler(acc_id)
    assert ledger_1 is not None
    assert sched_1 is not None
    assert sched_1.rewarded_ad_ledger is ledger_1
    assert ledger_1.epoch == engine.get_active_epoch(acc_id)

    ledger_1.record_outcome("welfare.adShop:claim", "AD_UNAVAILABLE", now_ms=1_770_000_000_000)
    assert ledger_1.pool_unavailable_streak == 1

    # 停止并重新启动新 epoch：会话账本必须随新 epoch 彻底重置
    await engine.stop(acc_id)
    await engine.start(acc_id, cfg, 2)
    ledger_2 = engine.get_rewarded_ad_ledger(acc_id)
    assert ledger_2 is not None
    assert ledger_2 is not ledger_1
    assert ledger_2.epoch == engine.get_active_epoch(acc_id)
    assert ledger_2.pool_unavailable_streak == 0
    await engine.stop(acc_id)
