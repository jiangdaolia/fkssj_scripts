"""三模块受控循环（农作物 -> 工厂 -> 基础原料采补）、工厂最短生成时间唤醒（保底 5 分钟）与防熄屏守护测试。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from backend.app import create_app
from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    BaseAutonomousTask,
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
    TaskExecutionContext,
    TaskExecutionDraft,
    TaskRole,
    TaskScheduler,
)
from backend.engine.display_sleep_guard import MacOSDisplaySleepGuard, NoopDisplaySleepGuard
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import BuildingQueueState
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.rewarded_ad_ledger import (
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.core.contracts import CycleLoopPolicy, WakeupQueryView
from backend.engine.core.loop_policy import (
    CORE_ECONOMY_ALLOWED_MODULE_IDS,
    CORE_ECONOMY_ORDERED_STAGES,
    CORE_ECONOMY_WITH_REWARDED_AD_ALLOWED_MODULE_IDS,
    DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    build_single_module_loop_policy,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import IslandFarmModule
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


@dataclass
class _StubTaskSpec:
    task_id: str
    role: TaskRole
    default_tier: PriorityTier | None
    default_order: int = 50
    provides_facts: tuple[FactProvision, ...] = ()
    requires_facts: tuple[FactRequirement, ...] = ()
    supplies_categories: tuple[str, ...] = ()
    demand_source: str | None = None
    idle_fill_before_quiescence: bool = False


class _StubTaskUnit(BaseAutonomousTask):
    def __init__(
        self,
        spec: _StubTaskSpec,
        log: list[str],
        *,
        on_execute: Any = None,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=spec.task_id,
            display_name=spec.task_id,
            role=spec.role,
            default_tier=spec.default_tier,
            default_order=spec.default_order,
            finish_scope=FinishScope.CYCLE,
            provides_facts=spec.provides_facts,
            requires_facts=spec.requires_facts,
            supplies_categories=spec.supplies_categories,
            demand_source=spec.demand_source,
            idle_fill_before_quiescence=spec.idle_fill_before_quiescence,
            leaves_clean_hud=False,
        )
        self._log = log
        self._on_execute = on_execute
        self.idle_check_calls = 0

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        _ = view
        return TaskEligibility.runnable()

    def has_idle_work(self, ctx: TaskExecutionContext) -> bool:
        _ = ctx
        self.idle_check_calls += 1
        return True

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: Any = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self._log.append(self.descriptor.task_id)
        if self._on_execute is not None:
            self._on_execute(ctx, self.descriptor.task_id)
        for prov in self.descriptor.provides_facts:
            if ctx.fact_store is not None:
                ctx.fact_store.set_fact(
                    prov.fact_key,
                    {"from": self.descriptor.task_id},
                    scope=prov.scope,
                    producer_task_id=self.descriptor.task_id,
                    observed_at_ms=ctx.now_ms(),
                    day_key=ctx.day_key,
                    epoch=ctx.epoch,
                )
        if self.descriptor.task_id == "island.farm:replant":
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=ctx.now_ms() + 300_000,
                persistent=True,
                wait_summary="stub_farm_5m",
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="stub ok",
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="stub ok",
        )


class _StubModule(BaseGameplayModule):
    def __init__(
        self,
        module_id: str,
        units: tuple[_StubTaskUnit, ...],
        *,
        wakeup_delegate: Any = None,
    ) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card="工厂",
            domain="island",
        )
        self.units = units
        self._wakeup_delegate = wakeup_delegate

    def resolve_next_wakeup(self, view: Any) -> Any:
        if self._wakeup_delegate is not None:
            return self._wakeup_delegate.resolve_next_wakeup(view)
        return super().resolve_next_wakeup(view)


class _SpyDisplaySleepGuard(NoopDisplaySleepGuard):
    def __init__(self) -> None:
        super().__init__()
        self.acquire_count = 0
        self.release_count = 0

    def acquire(self) -> bool:
        self.acquire_count += 1
        return super().acquire()

    def release(self) -> None:
        self.release_count += 1
        super().release()


def _build_stub_registry(
    log: list[str],
    *,
    on_execute: Any = None,
) -> tuple[ModuleRegistry, list[_StubTaskUnit]]:
    farm_replant = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.farm:replant",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P3,
            default_order=100,
            supplies_categories=("crop",),
            provides_facts=(FactProvision("island.farm:plots", scope=FactScope.WAVE),),
            requires_facts=(FactRequirement("island.factory:snapshot", hard=False),),
        ),
        log,
        on_execute=on_execute,
    )
    factory_produce = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.factory:produce",
            role=TaskRole.PRODUCER,
            # 与真实 factory.py 一致：默认 P2 高于 farm:replant 的 P3，且直接提供波次级工厂快照
            default_tier=PriorityTier.P2,
            default_order=20,
            supplies_categories=("crafted",),
            provides_facts=(
                FactProvision("island.factory:snapshot", scope=FactScope.WAVE),
            ),
        ),
        log,
        on_execute=on_execute,
    )
    salvage = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.gather.salvage:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=100,
            supplies_categories=("gatherable",),
            idle_fill_before_quiescence=True,
        ),
        log,
        on_execute=on_execute,
    )
    fishing = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.gather.fishing:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=110,
            supplies_categories=("gatherable",),
            idle_fill_before_quiescence=True,
        ),
        log,
        on_execute=on_execute,
    )
    diving = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.gather.diving:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=120,
            supplies_categories=("gatherable",),
            idle_fill_before_quiescence=True,
        ),
        log,
        on_execute=on_execute,
    )
    # 其余不应被执行的模块（即使优先级为 P0/P1）
    world_radar = _StubTaskUnit(
        _StubTaskSpec(
            task_id="world.radar",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P0,
            default_order=1,
        ),
        log,
        on_execute=on_execute,
    )
    cargo = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.cargo:berth_1",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=10,
            demand_source="trade",
        ),
        log,
        on_execute=on_execute,
    )
    floater = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.floater:scan",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P2,
            default_order=50,
            supplies_categories=("gatherable",),
        ),
        log,
        on_execute=on_execute,
    )
    collector = _StubTaskUnit(
        _StubTaskSpec(
            task_id="island.building:collector",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P2,
            default_order=40,
            supplies_categories=("gatherable",),
        ),
        log,
        on_execute=on_execute,
    )

    reg = ModuleRegistry(
        (
            _StubModule("world.radar", (world_radar,)),
            _StubModule("island.cargo", (cargo,)),
            _StubModule("island.floater", (floater,)),
            _StubModule("island.building", (collector,)),
            _StubModule("island.farm", (farm_replant,), wakeup_delegate=IslandFarmModule()),
            _StubModule("island.factory", (factory_produce,), wakeup_delegate=IslandFactoryModule()),
            _StubModule("island.gather.salvage", (salvage,)),
            _StubModule("island.gather.fishing", (fishing,)),
            _StubModule("island.gather.diving", (diving,)),
        )
    )
    return reg, [salvage, fishing, diving]


@pytest.mark.asyncio
async def test_three_module_policy_runs_only_three_modules_in_strict_stage_order() -> None:
    """三模块策略下仅运行农作物、工厂、主动补采三件套，且严格按 农作物 -> 工厂 -> 采补 顺序执行。"""
    log: list[str] = []
    reg, gather_units = _build_stub_registry(log)
    policy = build_single_module_loop_policy(
        allowed_module_ids=CORE_ECONOMY_ALLOWED_MODULE_IDS
    )

    now_ms = 1_766_000_000_000
    scheduler = TaskScheduler(
        registry=reg,
        clock_fn=lambda: now_ms,
        cycle_loop_policy=policy,
    )
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="test-three-loop",
        desired_config={},
        projection=project_scheduling_config({}),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    await scheduler.hydrate(ctx)
    await scheduler.drain_until_quiescent(ctx)

    expected_order = [
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
        "island.farm:replant",
    ]
    assert log == expected_order

    # 静止前不再触发额外 idle_fill_before_quiescence 重扫
    rechecked = await scheduler.recheck_idle_fill_before_quiescence(
        ctx, rechecked_task_ids=set(), now_ms=now_ms
    )
    assert rechecked == []
    assert all(u.idle_check_calls == 0 for u in gather_units)

    # 模拟阶段 0 工厂运行期间，阶段 1 采补（P3）不得抢占工厂（P2）
    scheduler.on_wake_tick(now_ms=now_ms + 360_000, is_regular_wake=True, ctx=ctx)
    fac_slot = scheduler._slots["island.factory:produce"]
    fac_slot.is_running = True
    assert scheduler.should_preempt_running(now_ms=now_ms + 360_000) is False
    fac_slot.is_running = False


def test_factory_shortest_wakeup_covers_all_boundaries() -> None:
    """工厂最短生成时间唤醒计算覆盖短于5分钟、长于5分钟、采补期间刚到期、无在产兜底与过期防死循环。"""
    base = 1_766_000_000_000
    factory_mod = IslandFactoryModule()
    cfg = {"island": {"factory": {"enabled": True, "gain": True, "produce": True}}}
    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
        fallback_cooldown_s=DEFAULT_LOOP_FALLBACK_COOLDOWN_S,
    )

    def _resolve_factory_shortest(
        earliest_production_ms: int | None,
        *,
        anchor_stage_completed_at_ms: int | None = None,
    ) -> tuple[int, str]:
        ctx = CycleContext.for_snapshot(
            account_id=1,
            epoch="ep_fac_boundaries",
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            sink=None,  # type: ignore[arg-type]
            now_ms=base,
            daily_ledger={},
            runtime_state={},
        )
        if earliest_production_ms is not None:
            ctx.set_module_service("island.factory.progress_state", AccountFactoryProgressState(
                account_id=1,
                daily=FactoryDailyCalibration(day_key="2026-12-22"),
                dynamic=FactoryDynamicProgress(
                    calibrated=True,
                    last_full_calibration_ms=anchor_stage_completed_at_ms or base,
                    buildings={
                        "材料厂": BuildingQueueState(
                            official_name="材料厂",
                            queue_slots=("绳子",),
                            recorded_at_ms=anchor_stage_completed_at_ms or base,
                            next_claim_at_ms=earliest_production_ms,
                        )
                    },
                ),
            ))
        cand = factory_mod.resolve_next_wakeup(
            WakeupQueryView.from_context(
                ctx,
                now_ms=base,
                cycle_loop_policy=shortest_policy,
                independent_module_loops=False,
                anchor_stage_completed_at_ms=anchor_stage_completed_at_ms,
            )
        )
        if cand is None:
            return base + int(DEFAULT_LOOP_FALLBACK_COOLDOWN_S * 1000), "fallback_5m"
        return cand.wake_at_ms, cand.source

    # 1. 短于 5 分钟（90 秒）：严格按 90 秒唤醒，不被 5 分钟拉长
    assert _resolve_factory_shortest(base + 90_000) == (base + 90_000, "factory_shortest")

    # 2. 长于 5 分钟（18 分钟）：严格按 18 分钟唤醒
    assert _resolve_factory_shortest(base + 18 * 60_000) == (
        base + 18 * 60_000,
        "factory_shortest",
    )

    # 3. 无在产 / 拿不到最短时间：严格保底 5 分钟（300 秒）
    assert _resolve_factory_shortest(None) == (
        base + int(DEFAULT_LOOP_FALLBACK_COOLDOWN_S * 1000),
        "fallback_5m",
    )

    # 4. 工厂在 t=base-60s 结束时排了个 30s 后完工的制品，采补耗了 60s 到 t=base 时刚到期 -> 立刻唤醒
    assert _resolve_factory_shortest(
        base - 30_000, anchor_stage_completed_at_ms=base - 60_000
    ) == (base, "factory_due_now")

    # 5. 工厂在 t=base-60s 结束时该时间戳就已经过期（t=base-90s 未消化，如满仓卡住）-> 保底 5 分钟防 0ms 空转
    assert _resolve_factory_shortest(
        base - 90_000, anchor_stage_completed_at_ms=base - 60_000
    ) == (base + 300_000, "fallback_5m")


def _make_clean_hud_frame(tpl_store: VisionTemplateStore) -> Any:
    import numpy as np

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 145, 165), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x0 = max(0, min(REF_WIN_W - tw, cx - tw // 2))
        y0 = max(0, min(REF_WIN_H - th, cy - th // 2))
        frame[y0 : y0 + th, x0 : x0 + tw] = anchor.image_bgr
    return frame


@pytest.mark.asyncio
async def test_real_engine_three_module_loop_tracks_factory_shortest_and_fallback_and_sleep_guard(
    tmp_path: Path,
) -> None:
    """端到端验收：RealExecutionEngine 按 农作物->工厂->采补 循环，间隔取工厂最短生成时间（无在产保底5分钟）并全程持有防熄屏。"""
    assets = load_static_asset_bundle()
    desired = assets.clone_default_desired_config()
    desired["basic"]["hostingTime"] = "00:00-23:59"
    desired["island"]["factory"]["enabled"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        start_wall_ms=1_766_000_000_000,
        repeat_last=True,
    )
    store = StateStore(tmp_path / "loop.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="三模块循环测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no=1,
        account_code="three_loop_1",
        sort_order=1,
        default_desired_config=desired,
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision"},
    )
    aid = int(acc["id"])

    log: list[str] = []
    round_state: dict[str, Any] = {"round": 0}

    def _on_execute(ctx: TaskExecutionContext, task_id: str) -> None:
        if task_id != "island.factory:produce":
            return
        round_state["round"] += 1
        r = round_state["round"]
        state = resolve_factory_progress_state(ctx)
        state.dynamic.buildings.clear()
        now = ctx.now_ms()
        if r == 1:
            # 第 1 轮：两个工厂在产，最短 90 秒（短于 5 分钟）
            state.dynamic.buildings["建材厂"] = BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                next_claim_at_ms=now + 90_000,
            )
            state.dynamic.buildings["食品厂"] = BuildingQueueState(
                official_name="食品厂",
                queue_slots=("面包",),
                next_claim_at_ms=now + 420_000,
            )
        elif r == 2:
            # 第 2 轮：无任何在产队列 -> 应触发保底 5 分钟（300 秒）
            pass
        else:
            # 第 3 轮：工厂最短 12 分钟（720 秒，长于 5 分钟）
            state.dynamic.buildings["纺织厂"] = BuildingQueueState(
                official_name="纺织厂",
                queue_slots=("棉布",),
                next_claim_at_ms=now + 720_000,
            )

    reg, _ = _build_stub_registry(log, on_execute=_on_execute)
    sleep_guard = _SpyDisplaySleepGuard()
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            allowed_module_ids=CORE_ECONOMY_ALLOWED_MODULE_IDS,
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
        display_sleep_guard=sleep_guard,
    )

    assert sleep_guard.is_active is False
    await engine.start(aid, desired, config_revision=1)
    assert sleep_guard.is_active is True
    assert sleep_guard.acquire_count == 1

    # 第 1 轮（首轮建账）：工厂（最短 90s）+ 后置采补 + 农场（无在田 -> 保底 300s），取 min(300s, 90s) = 90s
    assert await engine.step_duty_cycle(aid) == "cycled"
    expected_first_round = [
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
        "island.farm:replant",
    ]
    expected_factory_round = [
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ]
    expected_farm_round = [
        "island.farm:replant",
    ]
    assert log == expected_first_round
    rt1 = store.get_real_engine_runtime_state(aid)
    assert rt1["nextWakeAt"] - rt1["updatedAt"] == 90_000
    assert sleep_guard.is_active is True

    # 等待 60 秒（未到 90 秒）仍处于 cooling_wait 且不熄屏
    bundle.clock.advance(60.0)
    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert sleep_guard.is_active is True

    # 再推进 30 秒达到 90 秒 -> 仅工厂到期（农场还剩 210s），只跑工厂+后置采补；工厂无在产保底 300s -> 下次由农场 210s 先唤醒
    bundle.clock.advance(30.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert log == expected_first_round + expected_factory_round
    rt2 = store.get_real_engine_runtime_state(aid)
    assert rt2["nextWakeAt"] - rt2["updatedAt"] == 210_000

    # 推进 210 秒达到 t=300s -> 仅农场到期（工厂还剩 90s），只跑农场，不跑工厂也不触发采补
    bundle.clock.advance(210.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert log == expected_first_round + expected_factory_round + expected_farm_round
    rt3 = store.get_real_engine_runtime_state(aid)
    assert rt3["nextWakeAt"] - rt3["updatedAt"] == 90_000

    # 再推进 90 秒达到 t=390s -> 工厂到期，跑完排 12 分钟（720s），此时农场剩余 210s 先到期
    bundle.clock.advance(90.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert (
        log
        == expected_first_round
        + expected_factory_round
        + expected_farm_round
        + expected_factory_round
    )
    rt4 = store.get_real_engine_runtime_state(aid)
    assert rt4["nextWakeAt"] - rt4["updatedAt"] == 210_000

    # 停止托管后立刻释放防熄屏守护
    await engine.stop(aid)
    assert sleep_guard.is_active is False
    assert sleep_guard.release_count >= 1


@pytest.mark.asyncio
async def test_real_engine_three_module_loop_wakes_immediately_when_factory_matures_during_gather(
    tmp_path: Path,
) -> None:
    """工厂排完短耗时制品后在采补阶段恰好到期时，应立即唤醒开下一轮而非倒退保底 5 分钟。"""
    assets = load_static_asset_bundle()
    desired = assets.clone_default_desired_config()
    desired["basic"]["hostingTime"] = "00:00-23:59"
    desired["island"]["factory"]["enabled"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        start_wall_ms=1_766_000_000_000,
        repeat_last=True,
    )
    store = StateStore(tmp_path / "due_during_gather.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="采补期间到期号",
        channel="微信小游戏",
        server_name="1服",
        server_no=1,
        account_code="due_during_gather_1",
        sort_order=1,
        default_desired_config=desired,
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision"},
    )
    aid = int(acc["id"])

    log: list[str] = []

    def _on_execute(ctx: TaskExecutionContext, task_id: str) -> None:
        if task_id == "island.factory:produce":
            state = resolve_factory_progress_state(ctx)
            state.dynamic.buildings["材料厂"] = BuildingQueueState(
                official_name="材料厂",
                queue_slots=("绳子",),
                next_claim_at_ms=ctx.now_ms() + 30_000,
            )
        elif task_id == "island.gather.salvage:collect":
            # 拾荒耗时 60 秒 -> 采补结束后材料厂 30 秒制品已到期
            bundle.clock.advance(60.0)

    reg, _ = _build_stub_registry(log, on_execute=_on_execute)
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            allowed_module_ids=CORE_ECONOMY_ALLOWED_MODULE_IDS,
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
        display_sleep_guard=_SpyDisplaySleepGuard(),
    )
    await engine.start(aid, desired, config_revision=1)
    assert await engine.step_duty_cycle(aid) == "cycled"
    rt = store.get_real_engine_runtime_state(aid)
    assert rt["nextWakeAt"] == rt["updatedAt"]
    await engine.stop(aid)


def test_factory_resolve_next_wakeup_reads_fallback_outputs_and_cooldowns() -> None:
    """无工厂动态账本状态时可兜底读取排产输出或模块冷却中的 nextClaimAt。"""
    cfg = {"island": {"factory": {"enabled": True, "gain": True, "produce": True}}}
    proj = project_scheduling_config(cfg)
    fac_mod = IslandFactoryModule()
    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
    )
    now_ms = 1_766_000_000_000
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
    )
    assert (
        fac_mod.resolve_next_wakeup(
            WakeupQueryView.from_context(
                ctx, now_ms=now_ms, cycle_loop_policy=shortest_policy
            )
        )
        is None
    )

    ctx.set_output("island.factory:produce", {"nextWakeupMs": 1_766_000_120_000})
    cand1 = fac_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx, now_ms=now_ms, cycle_loop_policy=shortest_policy
        )
    )
    assert cand1 is not None and cand1.wake_at_ms == 1_766_000_120_000

    ctx2 = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep2",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={"moduleCooldowns": {"island.factory": {"nextClaimAt": 1_766_000_240_000}}},
    )
    cand2 = fac_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(
            ctx2, now_ms=now_ms, cycle_loop_policy=shortest_policy
        )
    )
    assert cand2 is not None and cand2.wake_at_ms == 1_766_000_240_000


def test_macos_display_sleep_guard_uses_caffeinate_bound_to_owner_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MacOSDisplaySleepGuard 使用 `caffeinate -d -i -s -u -w <pid>` 且 acquire/release 幂等安全并支持异常退出自愈。"""
    spawned: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd
            self.terminated = False
            self.waited = False
            self.exit_code: int | None = None

        def poll(self) -> int | None:
            if self.exit_code is not None:
                return self.exit_code
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            self.waited = True
            return 0

    procs: list[_FakeProc] = []

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        spawned.append(list(cmd))
        p = _FakeProc(cmd)
        procs.append(p)
        return p

    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("subprocess.Popen", _fake_popen)

    guard = MacOSDisplaySleepGuard(caffeinate_bin="/usr/bin/caffeinate", owner_pid=42424)
    assert guard.is_active is False
    assert guard.acquire() is True
    assert guard.acquire() is True  # 幂等不重复拉起
    assert guard.is_active is True
    assert spawned == [["/usr/bin/caffeinate", "-d", "-i", "-s", "-u", "-w", "42424"]]

    # 模拟 caffeinate 子进程意外退出：is_active 立即感知并在下次 acquire 自动重拉
    procs[0].exit_code = 1
    assert guard.is_active is False
    assert guard.acquire() is True
    assert guard.is_active is True
    assert len(spawned) == 2
    assert spawned[1] == ["/usr/bin/caffeinate", "-d", "-i", "-s", "-u", "-w", "42424"]

    guard.release()
    assert guard.is_active is False
    assert procs[1].terminated is True
    assert procs[1].waited is True
    guard.release()  # 二次释放幂等无异常


def test_create_app_defaults_to_three_module_loop_while_preserving_full_capabilities(
    tmp_path: Path,
) -> None:
    """create_app() 默认真实主引擎装配「三模块循环 + 5 个激励广告任务」+ 防熄屏，同时完整保留全量模块能力声明。"""
    app = create_app(db_path=tmp_path / "app.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.allowed_module_ids == ()
    for mod_id in (
        *CORE_ECONOMY_WITH_REWARDED_AD_ALLOWED_MODULE_IDS,
        "island.museum",
        "island.equip",
        "island.pet.breed",
        "world.treasureLoot",
        "hero.recruit",
        "antique.recruit",
        "antique.core",
        "hero.growth",
        "battle.league",
        "battle.arena",
        "island.homeland",
        "world.radar",
        "island.floater",
        "cityWar.core",
        "battle.trial",
        "island.cargo",
        "island.resident",
        "guild.order",
        "activity.weekOrder",
    ):
        assert policy.is_module_allowed(mod_id) is True
    assert policy.ordered_task_stages == CORE_ECONOMY_ORDERED_STAGES
    assert policy.fallback_cooldown_s == DEFAULT_LOOP_FALLBACK_COOLDOWN_S
    assert policy.use_shortest_production_wakeup is True
    assert policy.independent_module_loops is True
    assert policy.module_params.get("island.gather.trigger_ratio_threshold") == 0.80
    assert real_eng._scheduler_config.prevent_display_sleep is True

    # 显式子集白名单仍可严格限制在 5 个基地经济模块
    pure_policy = RealSchedulerConfig.for_single_module_loop(
        allowed_module_ids=CORE_ECONOMY_ALLOWED_MODULE_IDS
    ).cycle_loop_policy
    assert pure_policy is not None
    assert pure_policy.allowed_module_ids == CORE_ECONOMY_ALLOWED_MODULE_IDS

    # 模块注册表仍包含全部已注册模块，不破坏能力声明与卡片契约
    assert set(real_eng.module_registry.module_ids) == set(
        build_default_module_registry().module_ids
    )


class _StubRewardedAdTaskUnit(BaseAutonomousTask):
    """测试用激励广告任务桩：支持开关控制、DAILY 完成态与 maxPerWake 波次预算耗尽。"""

    def __init__(
        self,
        task_id: str,
        log: list[str],
        *,
        finish_daily_on_run: bool = True,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=task_id,
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=120,
            finish_scope=FinishScope.DAILY,
            preemptible=True,
            preempt_withdrawal_timeout_ms=90_000,
            leaves_clean_hud=False,
        )
        self._log = log
        self._finish_daily_on_run = finish_daily_on_run

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        welfare = view.desired_config.get("welfare") or {}
        rad = welfare.get("rewardedAd") or {}
        if not bool(rad.get("enabled", False)):
            return TaskEligibility.disabled("rewarded_ad_disabled")
        from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger

        ledger = get_rewarded_ad_ledger(view)
        if ledger is not None:
            elig = ledger.check_task_eligibility(
                self.descriptor.task_id,
                now_ms=view.now_ms,
                desired_config=view.desired_config,
            )
            if elig is not None:
                return elig
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: Any,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger

        ledger = get_rewarded_ad_ledger(ctx)
        if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
            ledger.mark_yielded_for_budget(self.descriptor.task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON,
            )
        self._log.append(self.descriptor.task_id)
        if ledger is not None:
            ledger.record_outcome(
                self.descriptor.task_id,
                "rewarded_completed",
                now_ms=ctx.now_ms(),
                desired_config=ctx.desired_config,
            )
        if self._finish_daily_on_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
        )


@pytest.mark.asyncio
async def test_three_module_with_rewarded_ad_runs_after_three_modules_and_skips_once_daily_done() -> None:
    """控制台模式（三模块 + 激励广告）：
    1. 未开开关时 5 个广告任务均不运行；
    2. 开启开关后严格排在 农田 -> 工厂 -> 补采 之后执行；
    3. 当日已完成或检测到已看完（FinishScope.DAILY）后，当日后续所有波次零再跑，次日 00:00 后才重新恢复。
    """
    log: list[str] = []
    base_reg, _ = _build_stub_registry(log)
    ad_shop = _StubRewardedAdTaskUnit("welfare.adShop:claim", log, finish_daily_on_run=True)
    hero_ad = _StubRewardedAdTaskUnit("hero.adRecruit:claim", log, finish_daily_on_run=True)
    reg = ModuleRegistry(
        (
            *base_reg.modules,
            _StubModule("welfare.adShop", (ad_shop,)),
            _StubModule("hero.adRecruit", (hero_ad,)),
        )
    )
    policy = build_single_module_loop_policy(
        extra_allowed_module_ids=REWARDED_AD_ALLOWED_MODULE_IDS,
    )

    # 2026-06-15 10:00:00+08:00
    day1_ms = 1_781_488_800_000
    now_box = [day1_ms]
    ad_ledger = RewardedAdSessionLedger(epoch="ep-console-daily")
    scheduler = TaskScheduler(
        registry=reg,
        clock_fn=lambda: now_box[0],
        cycle_loop_policy=policy,
        rewarded_ad_ledger=ad_ledger,
    )

    # 1. 默认关闭 welfare.rewardedAd.enabled -> 仅跑三模块，广告零执行
    cfg_off: dict[str, Any] = {"welfare": {"rewardedAd": {"enabled": False, "maxPerWake": 0}}}
    ctx_off = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-console-daily",
        desired_config=cfg_off,
        projection=project_scheduling_config(cfg_off),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_box[0],
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_box[0],
        module_services={"welfare.rewarded_ad.ledger": ad_ledger},
    )
    await scheduler.hydrate(ctx_off)
    await scheduler.drain_until_quiescent(ctx_off)
    three_module_order = [
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
        "island.farm:replant",
    ]
    assert log == three_module_order

    # 2. 开启激励广告：第 1 波严格在三模块之后跑完并写入 FinishScope.DAILY
    log.clear()
    now_box[0] += 300_000
    cfg_on: dict[str, Any] = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 0}}}
    ctx_on = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-console-daily",
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_box[0],
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_box[0],
        module_services={"welfare.rewarded_ad.ledger": ad_ledger},
    )
    scheduler.on_wake_tick(now_ms=now_box[0], is_regular_wake=True, ctx=ctx_on)
    await scheduler.refresh_eligibility(ctx_on)
    await scheduler.drain_until_quiescent(ctx_on)
    assert log == [*three_module_order, "welfare.adShop:claim", "hero.adRecruit:claim"]

    # 3. 当日第 2 波常规唤醒：广告任务已 DAILY，严禁再次进入
    log.clear()
    now_box[0] += 300_000
    scheduler.on_wake_tick(now_ms=now_box[0], is_regular_wake=True, ctx=ctx_on)
    await scheduler.refresh_eligibility(ctx_on)
    await scheduler.drain_until_quiescent(ctx_on)
    assert log == three_module_order

    # 4. 跨至次日（+24 小时）：DAILY 复位，次日激励广告再次在三模块之后执行
    log.clear()
    now_box[0] += 86_400_000
    scheduler.on_wake_tick(now_ms=now_box[0], is_regular_wake=True, ctx=ctx_on)
    await scheduler.refresh_eligibility(ctx_on)
    await scheduler.drain_until_quiescent(ctx_on)
    assert log == [*three_module_order, "welfare.adShop:claim", "hero.adRecruit:claim"]


@pytest.mark.asyncio
async def test_three_module_with_rewarded_ad_supports_max_per_wake_fair_rotation() -> None:
    """三模块 + 激励广告模式下配置 maxPerWake=1 时，每波末尾仅跑 1 个广告并跨波次公平轮转，不饥饿。"""
    log: list[str] = []
    base_reg, _ = _build_stub_registry(log)
    ad_shop = _StubRewardedAdTaskUnit("welfare.adShop:claim", log, finish_daily_on_run=False)
    hero_ad = _StubRewardedAdTaskUnit("hero.adRecruit:claim", log, finish_daily_on_run=False)
    antique_ad = _StubRewardedAdTaskUnit("antique.adRecruit:claim", log, finish_daily_on_run=False)
    reg = ModuleRegistry(
        (
            *base_reg.modules,
            _StubModule("welfare.adShop", (ad_shop,)),
            _StubModule("hero.adRecruit", (hero_ad,)),
            _StubModule("antique.adRecruit", (antique_ad,)),
        )
    )
    policy = build_single_module_loop_policy(
        extra_allowed_module_ids=REWARDED_AD_ALLOWED_MODULE_IDS,
    )

    now_box = [1_781_488_800_000]
    ad_ledger = RewardedAdSessionLedger(epoch="ep-console-rotation")
    scheduler = TaskScheduler(
        registry=reg,
        clock_fn=lambda: now_box[0],
        cycle_loop_policy=policy,
        rewarded_ad_ledger=ad_ledger,
    )
    cfg: dict[str, Any] = {"welfare": {"rewardedAd": {"enabled": True, "maxPerWake": 1}}}
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-console-rotation",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_box[0],
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_box[0],
        module_services={"welfare.rewarded_ad.ledger": ad_ledger},
    )
    await scheduler.hydrate(ctx)

    ad_runs_by_wave: list[list[str]] = []
    for wave_idx in range(3):
        log.clear()
        if wave_idx > 0:
            now_box[0] += 300_000
            scheduler.on_wake_tick(now_ms=now_box[0], is_regular_wake=True, ctx=ctx)
            await scheduler.refresh_eligibility(ctx)
        await scheduler.drain_until_quiescent(ctx)
        assert log[:4] == [
            "island.factory:produce",
            "island.gather.salvage:collect",
            "island.gather.fishing:collect",
            "island.gather.diving:collect",
        ]
        assert "island.farm:replant" in log[4:]
        ad_runs_by_wave.append([tid for tid in log[4:] if tid != "island.farm:replant"])

    assert ad_runs_by_wave == [
        ["welfare.adShop:claim"],
        ["hero.adRecruit:claim"],
        ["antique.adRecruit:claim"],
    ]
