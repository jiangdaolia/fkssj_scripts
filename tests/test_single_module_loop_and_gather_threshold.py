"""单模块独立循环（农场/工厂独立唤醒）与工厂后置 < 80% 滞回低水位补采测试（ADR-0024）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core import (
    FACT_HUD_BASIC_MATERIALS,
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleContext,
    EntryVerificationResult,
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
from backend.engine.display_sleep_guard import NoopDisplaySleepGuard
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import BuildingQueueState
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island.gather.diving import IslandDivingModule
from backend.engine.modules.island.gather.fishing import IslandFishingModule
from backend.engine.modules.island.gather.salvage import IslandSalvageModule
from backend.engine.modules.island.gather.subscene import (
    DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    DIVING_NAV_SPEC,
    FISHING_NAV_SPEC,
    SALVAGE_NAV_SPEC,
    should_trigger_gather_for_spec,
)
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.three_module_loop import (
    build_single_module_loop_policy,
    compute_factory_independent_wake_at_ms,
    compute_farm_independent_wake_at_ms,
)
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _make_clean_hud_frame(tpl_store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 145, 165), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        x0 = max(0, min(REF_WIN_W - tw, cx - tw // 2))
        y0 = max(0, min(REF_WIN_H - th, cy - th // 2))
        frame[y0 : y0 + th, x0 : x0 + tw] = anchor.image_bgr
    return frame


def _make_subscene_frame(
    bg: tuple[int, int, int] = (55, 75, 95),
    *,
    gear_val: int = 100,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg, dtype=np.uint8)
    frame[1455:1545, 730:850] = (gear_val, gear_val, gear_val)
    return frame


@dataclass
class _StubSpec:
    task_id: str
    role: TaskRole
    default_tier: PriorityTier | None
    default_order: int = 50
    provides_facts: tuple[FactProvision, ...] = ()
    requires_facts: tuple[FactRequirement, ...] = ()
    supplies_categories: tuple[str, ...] = ()
    leaves_clean_hud: bool = False


class _StubUnit(BaseAutonomousTask):
    def __init__(
        self,
        spec: _StubSpec,
        log: list[str],
        *,
        on_execute: Any = None,
        enabled_fn: Any = None,
        degrade_on_execute: bool = False,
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
            leaves_clean_hud=spec.leaves_clean_hud,
        )
        self._log = log
        self._on_execute = on_execute
        self._enabled_fn = enabled_fn
        self._degrade_on_execute = degrade_on_execute

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        if self._enabled_fn is not None and not self._enabled_fn(view.desired_config):
            return TaskEligibility.disabled("disabled_in_test")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = (ctx, session)
        return EntryVerificationResult.ok(target_name=self.descriptor.task_id)

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: Any,
        entry: Any = None,
        session: Any = None,
    ) -> bool:
        _ = (ctx, reason, entry, session)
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
        if self._degrade_on_execute:
            raise RuntimeError("simulated recoverable factory failure")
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
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="stub ok",
        )


class _StubMod(BaseGameplayModule):
    def __init__(self, module_id: str, units: tuple[_StubUnit, ...], card: str = "工厂") -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=card,
            domain="island",
        )
        self.units = units


def _build_single_loop_stub_registry(
    log: list[str],
    *,
    on_execute: Any = None,
    degrade_factory_produce: bool = False,
) -> ModuleRegistry:
    farm_harvest = _StubUnit(
        _StubSpec(
            task_id="island.farm:harvest",
            role=TaskRole.BOOTSTRAP,
            default_tier=None,
            default_order=30,
            provides_facts=(FactProvision("island.farm:plots", scope=FactScope.WAVE),),
        ),
        log,
        on_execute=on_execute,
        enabled_fn=lambda cfg: bool(((cfg.get("island") or {}).get("farm") or {}).get("enabled", True)),
    )
    farm_replant = _StubUnit(
        _StubSpec(
            task_id="island.farm:replant",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P3,
            default_order=100,
            supplies_categories=("crop",),
            requires_facts=(
                FactRequirement("island.farm:plots", hard=True),
                FactRequirement("island.factory:snapshot", hard=False),
            ),
        ),
        log,
        on_execute=on_execute,
        enabled_fn=lambda cfg: bool(((cfg.get("island") or {}).get("farm") or {}).get("enabled", True)),
    )
    factory_collect = _StubUnit(
        _StubSpec(
            task_id="island.factory:collect",
            role=TaskRole.BOOTSTRAP,
            default_tier=None,
            default_order=40,
            provides_facts=(FactProvision("island.factory:snapshot", scope=FactScope.WAVE),),
        ),
        log,
        on_execute=on_execute,
        enabled_fn=lambda cfg: bool(((cfg.get("island") or {}).get("factory") or {}).get("enabled", True)),
    )
    factory_produce = _StubUnit(
        _StubSpec(
            task_id="island.factory:produce",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P2,
            default_order=20,
            supplies_categories=("crafted",),
            requires_facts=(
                FactRequirement("island.factory:snapshot", hard=True),
                FactRequirement("island.farm:plots", hard=False),
            ),
        ),
        log,
        on_execute=on_execute,
        enabled_fn=lambda cfg: bool(((cfg.get("island") or {}).get("factory") or {}).get("enabled", True)),
        degrade_on_execute=degrade_factory_produce,
    )
    salvage = _StubUnit(
        _StubSpec(
            task_id="island.gather.salvage:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=100,
            supplies_categories=("gatherable",),
        ),
        log,
        on_execute=on_execute,
    )
    fishing = _StubUnit(
        _StubSpec(
            task_id="island.gather.fishing:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=110,
            supplies_categories=("gatherable",),
        ),
        log,
        on_execute=on_execute,
    )
    diving = _StubUnit(
        _StubSpec(
            task_id="island.gather.diving:collect",
            role=TaskRole.GATHERER,
            default_tier=PriorityTier.P3,
            default_order=120,
            supplies_categories=("gatherable",),
        ),
        log,
        on_execute=on_execute,
    )
    return ModuleRegistry(
        (
            _StubMod("island.farm", (farm_harvest, farm_replant), card="农作物"),
            _StubMod("island.factory", (factory_collect, factory_produce), card="工厂"),
            _StubMod("island.gather.salvage", (salvage,), card="资源"),
            _StubMod("island.gather.fishing", (fishing,), card="资源"),
            _StubMod("island.gather.diving", (diving,), card="资源"),
        )
    )


def _create_test_account(store: StateStore, desired: dict[str, Any], code: str) -> int:
    acc = store.create_account(
        nickname=f"单模块测试_{code}",
        channel="微信小游戏",
        server_name="1服",
        server_no=1,
        account_code=code,
        sort_order=1,
        default_desired_config=desired,
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision"},
    )
    return int(acc["id"])


# ---------------------------------------------------------------------------
# 1. 纯领域契约：80% 有理数精确边界、未知上限兜底与单模块独立唤醒计算
# ---------------------------------------------------------------------------


def test_should_trigger_gather_for_spec_80_percent_and_unknown_cap_boundaries() -> None:
    """严格验证 `< 80%` 精确有理数门槛、按子场景任一原料触发、满仓跳过与未知上限兜底。"""
    assert DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD == 0.80

    # 1. 恰好 80.0%（3040 / 3800）：不触发 -> above_threshold（零浮点误差）
    exact_80 = {
        "鱼": BasicMaterialStatus("鱼", "钓鱼", owned=3040, cap=3800, ratio=0.8, is_full=False),
        "木材": BasicMaterialStatus("木材", "拾荒", owned=3040, cap=3800, ratio=0.8, is_full=False),
        "塑料": BasicMaterialStatus("塑料", "拾荒", owned=3500, cap=3800, ratio=0.92, is_full=False),
        "碎布": BasicMaterialStatus("碎布", "拾荒", owned=3800, cap=3800, ratio=1.0, is_full=True),
    }
    assert should_trigger_gather_for_spec(
        FISHING_NAV_SPEC, exact_80, trigger_ratio_threshold=0.80
    ) == (False, "above_threshold")
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC, exact_80, trigger_ratio_threshold=0.80
    ) == (False, "above_threshold")

    # 2. 严格小于 80%（3039 / 3800）：即使同场景另两料满仓，只要任一 < 80% 就触发
    just_below_80 = {
        **exact_80,
        "木材": BasicMaterialStatus("木材", "拾荒", owned=3039, cap=3800, ratio=3039 / 3800, is_full=False),
    }
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC, just_below_80, trigger_ratio_threshold=0.80
    ) == (True, "")
    assert should_trigger_gather_for_spec(
        FISHING_NAV_SPEC, just_below_80, trigger_ratio_threshold=0.80
    ) == (False, "above_threshold")

    # 3. 全满仓优先返回 warehouse_full
    all_full = {
        "鱼": BasicMaterialStatus("鱼", "钓鱼", owned=3800, cap=3800, ratio=1.0, is_full=True),
    }
    assert should_trigger_gather_for_spec(
        FISHING_NAV_SPEC, all_full, trigger_ratio_threshold=0.80
    ) == (False, "warehouse_full")

    # 4. cap 未知且未见满仓红条 -> 保守允许进场（由子场景第 0 秒满仓短路兜底）
    unknown_cap_not_full = {
        "废金属": BasicMaterialStatus("废金属", "潜水", owned=3500, cap=3800, ratio=0.92, is_full=False),
        "玻璃": BasicMaterialStatus("玻璃", "潜水", owned=1200, cap=None, ratio=None, is_full=False),
        "海藻": BasicMaterialStatus("海藻", "潜水", owned=3600, cap=3800, ratio=0.95, is_full=False),
    }
    assert should_trigger_gather_for_spec(
        DIVING_NAV_SPEC, unknown_cap_not_full, trigger_ratio_threshold=0.80
    ) == (True, "")

    # 5. cap 未知但命中满仓红条 -> 跳过
    unknown_cap_red_full = {
        "废金属": BasicMaterialStatus("废金属", "潜水", owned=3500, cap=3800, ratio=0.92, is_full=False),
        "玻璃": BasicMaterialStatus("玻璃", "潜水", owned=3800, cap=None, ratio=None, is_full=True),
        "海藻": BasicMaterialStatus("海藻", "潜水", owned=3600, cap=3800, ratio=0.95, is_full=False),
    }
    assert should_trigger_gather_for_spec(
        DIVING_NAV_SPEC, unknown_cap_red_full, trigger_ratio_threshold=0.80
    ) == (False, "above_threshold")


def test_independent_farm_and_factory_wakeup_calculators() -> None:
    """验证农场（成熟+2m/保底5m）与工厂（max(最早完工,5m底线)/保底5m）独立唤醒计算。"""
    now = 1_800_000_000_000
    assert compute_farm_independent_wake_at_ms(
        now_ms=now, earliest_farm_ms=now + 180_000
    ) == (now + 300_000, "farm_shortest")
    assert compute_farm_independent_wake_at_ms(
        now_ms=now, earliest_farm_ms=None
    ) == (now + 300_000, "farm_fallback_5m")

    assert compute_factory_independent_wake_at_ms(
        now_ms=now,
        earliest_production_ms=now + 120_000,
        factory_min_next_visit_at_ms=now + 300_000,
    ) == (now + 300_000, "factory_shortest")
    assert compute_factory_independent_wake_at_ms(
        now_ms=now, earliest_production_ms=now + 600_000
    ) == (now + 600_000, "factory_shortest")
    assert compute_factory_independent_wake_at_ms(
        now_ms=now, earliest_production_ms=None
    ) == (now + 300_000, "factory_fallback_5m")


# ---------------------------------------------------------------------------
# 2. 单模块独立循环：农场独立唤醒、工厂独立唤醒、同窗撞车与工厂关闭/暂停/降级隔离
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_module_loop_decouples_farm_and_factory_and_never_runs_gather_after_farm(
    tmp_path: Path,
) -> None:
    """农场先到期时只跑农场（零工厂、零采补）；工厂先到期时只跑工厂+后置采补（零农场）。"""
    assets = load_static_asset_bundle()
    desired = assets.clone_default_desired_config()
    desired["basic"]["hostingTime"] = "00:00-23:59"
    desired["island"]["farm"]["enabled"] = True
    desired["island"]["factory"]["enabled"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        start_wall_ms=1_800_000_000_000,
        repeat_last=True,
    )
    store = StateStore(tmp_path / "single_decouple.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid = _create_test_account(store, desired, "decouple_1")

    log: list[str] = []
    counts = {"farm": 0, "factory": 0}

    def _on_execute(ctx: TaskExecutionContext, task_id: str) -> None:
        now = ctx.now_ms()
        if task_id == "island.farm:replant":
            counts["farm"] += 1
            if counts["farm"] == 1:
                # 首轮农场：3 分钟后成熟 -> +2 分钟延迟 = 5 分钟（300s）后唤醒
                ctx.set_output(FARM_WAVE_STATE_KEY, {"next_mature_at_ms": now + 180_000})
            else:
                # 第 2 轮农场：20 分钟后成熟 -> +2 分钟延迟 = 22 分钟（1320s）后唤醒
                ctx.set_output(FARM_WAVE_STATE_KEY, {"next_mature_at_ms": now + 1_200_000})
        elif task_id == "island.factory:produce":
            counts["factory"] += 1
            state = resolve_factory_progress_state(ctx)
            state.dynamic.buildings.clear()
            # 工厂：15 分钟（900s）后完工
            state.dynamic.buildings["建材厂"] = BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                next_claim_at_ms=now + 900_000,
            )

    reg = _build_single_loop_stub_registry(log, on_execute=_on_execute)
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
        display_sleep_guard=NoopDisplaySleepGuard(),
    )
    await engine.start(aid, desired, config_revision=1)

    # 第 1 轮（冷启动首轮）：农场 + 工厂 + 工厂后置采补全部建账；min(farm=300s, factory=900s) = 300s
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert log == [
        "island.farm:harvest",
        "island.farm:replant",
        "island.factory:collect",
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ]
    rt1 = store.get_real_engine_runtime_state(aid)
    assert rt1["nextWakeAt"] - rt1["updatedAt"] == 300_000

    # 推进 5 分钟（t=300s）：仅农场到期 -> 只执行农场，严禁触发工厂或采补；下次唤醒 = 工厂剩余 10 分钟（600s）
    log.clear()
    bundle.clock.advance(300.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert log == ["island.farm:harvest", "island.farm:replant"]
    rt2 = store.get_real_engine_runtime_state(aid)
    assert rt2["nextWakeAt"] - rt2["updatedAt"] == 600_000

    # 再推进 10 分钟（t=900s）：仅工厂到期 -> 只执行工厂 + 后置采补，严禁执行农场（农场还剩 12 分钟）
    log.clear()
    bundle.clock.advance(600.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert log == [
        "island.factory:collect",
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ]
    rt3 = store.get_real_engine_runtime_state(aid)
    assert rt3["nextWakeAt"] - rt3["updatedAt"] == 720_000

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_single_module_loop_same_window_collision_wakes_farm_during_gather(
    tmp_path: Path,
) -> None:
    """工厂后置采补执行期间若农田到期，则在本次亮屏窗口内无缝接续执行农田，无需退回休眠。"""
    assets = load_static_asset_bundle()
    desired = assets.clone_default_desired_config()
    desired["basic"]["hostingTime"] = "00:00-23:59"
    desired["island"]["farm"]["enabled"] = True
    desired["island"]["factory"]["enabled"] = True

    tpl_store = VisionTemplateStore()
    hud_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        start_wall_ms=1_800_000_000_000,
        repeat_last=True,
    )
    store = StateStore(tmp_path / "collision.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid = _create_test_account(store, desired, "collision_1")

    log: list[str] = []
    round_box = {"factory_runs": 0}

    def _on_execute(ctx: TaskExecutionContext, task_id: str) -> None:
        now = ctx.now_ms()
        if task_id == "island.farm:replant":
            # 农场：4 分钟成熟 + 2 分钟 = 6 分钟（360s）后唤醒
            ctx.set_output(FARM_WAVE_STATE_KEY, {"next_mature_at_ms": now + 240_000})
        elif task_id == "island.factory:produce":
            round_box["factory_runs"] += 1
            state = resolve_factory_progress_state(ctx)
            state.dynamic.buildings.clear()
            # 工厂第 1 轮排 300s（先于农场 60s 到期），第 2 轮排 900s
            delay = 300_000 if round_box["factory_runs"] == 1 else 900_000
            state.dynamic.buildings["建材厂"] = BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                next_claim_at_ms=now + delay,
            )
        elif task_id == "island.gather.salvage:collect" and round_box["factory_runs"] == 2:
            # 第 2 轮工厂后拾荒耗时 90s（时钟从 300s -> 390s，越过农场 360s 到期点）
            bundle.clock.advance(90.0)

    reg = _build_single_loop_stub_registry(log, on_execute=_on_execute)
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
        ),
        display_sleep_guard=NoopDisplaySleepGuard(),
    )
    await engine.start(aid, desired, config_revision=1)
    assert await engine.step_duty_cycle(aid) == "cycled"

    # 推进 300s 到工厂到期点：工厂跑完后拾荒耗时 90s 跨越农场 360s 到期点 -> 农场在本轮同窗内直接接续执行！
    log.clear()
    bundle.clock.advance(300.0)
    assert await engine.step_duty_cycle(aid) == "cycled"
    assert "island.factory:produce" in log
    assert "island.gather.salvage:collect" in log
    assert "island.farm:harvest" in log
    assert "island.farm:replant" in log
    assert log.index("island.gather.salvage:collect") < log.index("island.farm:harvest")

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_factory_disabled_paused_or_degraded_never_triggers_gather() -> None:
    """工厂关闭、手动暂停或局部降级时，即使采补开关开启也绝不触发基础原料采补。"""
    now_ms = 1_800_000_000_000

    # 场景 A：工厂总开关关闭，仅农场开启 -> 跑完农场后采补零执行
    log_a: list[str] = []
    reg_a = _build_single_loop_stub_registry(log_a)
    cfg_a = {"island": {"farm": {"enabled": True}, "factory": {"enabled": False}}}
    sched_a = TaskScheduler(
        registry=reg_a,
        clock_fn=lambda: now_ms,
        cycle_loop_policy=build_single_module_loop_policy(),
    )
    ctx_a = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_a",
        desired_config=cfg_a,
        projection=project_scheduling_config(cfg_a),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    await sched_a.hydrate(ctx_a)
    await sched_a.drain_until_quiescent(ctx_a)
    assert log_a == ["island.farm:harvest", "island.farm:replant"]

    # 场景 B：工厂被手动暂停 -> 跑完农场后采补零执行
    log_b: list[str] = []
    reg_b = _build_single_loop_stub_registry(log_b)
    cfg_b = {"island": {"farm": {"enabled": True}, "factory": {"enabled": True}}}
    sched_b = TaskScheduler(
        registry=reg_b,
        clock_fn=lambda: now_ms,
        cycle_loop_policy=build_single_module_loop_policy(),
    )
    ctx_b = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_b",
        desired_config=cfg_b,
        projection=project_scheduling_config(cfg_b),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    await sched_b.hydrate(ctx_b, paused_targets=("island.factory:produce",))
    await sched_b.drain_until_quiescent(ctx_b)
    assert log_b == ["island.farm:harvest", "island.farm:replant"]

    # 场景 C：工厂 produce 发生可恢复异常局部降级 -> 不触发采补
    log_c: list[str] = []
    reg_c = _build_single_loop_stub_registry(log_c, degrade_factory_produce=True)
    sched_c = TaskScheduler(
        registry=reg_c,
        clock_fn=lambda: now_ms,
        cycle_loop_policy=build_single_module_loop_policy(),
    )
    ctx_c = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_c",
        desired_config=cfg_b,
        projection=project_scheduling_config(cfg_b),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    await sched_c.hydrate(ctx_c)
    await sched_c.drain_until_quiescent(ctx_c)
    assert "island.factory:produce" in log_c
    assert not any(t.startswith("island.gather.") for t in log_c)


@pytest.mark.asyncio
async def test_guard_recovery_resets_ephemeral_loops_without_pre_arming_gather() -> None:
    """护栏恢复（人工退让/托管休息）清场后首轮农场与工厂均重新就绪，但采补仍严禁先于工厂单独触发。"""
    now_ms = 1_800_000_000_000
    log: list[str] = []
    reg = _build_single_loop_stub_registry(log)
    cfg = {"island": {"farm": {"enabled": True}, "factory": {"enabled": True}}}
    sched = TaskScheduler(
        registry=reg,
        clock_fn=lambda: now_ms,
        cycle_loop_policy=build_single_module_loop_policy(),
    )
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_guard",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        now_ms=now_ms,
        daily_ledger={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    await sched.hydrate(ctx)
    await sched.drain_until_quiescent(ctx)
    assert len(log) == 7

    # 模拟护栏恢复（clear_ephemeral_schedules=False 也应重置单模块非持久化定时以建账，且采补仍未武装）
    log.clear()
    sched.on_guard_recovered(now_ms=now_ms + 30_000, clear_ephemeral_schedules=False, ctx=ctx)
    assert sched.would_have_ready_after_guard_recovery(
        now_ms=now_ms + 30_000, clear_ephemeral_schedules=False
    ) is True
    # 恢复瞬间采补处于 FINISHED(cycle) 未就绪，仅农场与工厂就绪
    assert sched.get_task_view("island.gather.salvage:collect", now_ms=now_ms + 30_000).state.value == "finished"
    assert sched.get_task_view("island.farm:replant", now_ms=now_ms + 30_000).state.value == "ready"
    assert sched.get_task_view("island.factory:produce", now_ms=now_ms + 30_000).state.value == "ready"

    await sched.drain_until_quiescent(ctx)
    assert log == [
        "island.farm:harvest",
        "island.farm:replant",
        "island.factory:collect",
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
    ]


# ---------------------------------------------------------------------------
# 3. 端到端闭环：工厂消耗刷新 HUD 后，仅进入 < 80% 子场景并滞回补满，>= 80% 零点击跳过
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_factory_gather_refreshes_hud_and_only_enters_subscenes_below_80_percent(
    tmp_path: Path,
) -> None:
    """接入真实拾荒/钓鱼/潜水模块：工厂消耗木材至 76.3% 后仅进拾荒补满，钓鱼(89.5%)与潜水(84.2%)零点击跳过。"""
    assets = load_static_asset_bundle()
    desired = assets.clone_default_desired_config()
    desired["basic"]["hostingTime"] = "00:00-23:59"
    desired["island"]["farm"]["enabled"] = False
    desired["island"]["factory"]["enabled"] = True
    desired["gather"]["salvage"] = True
    desired["gather"]["fishing"] = True
    desired["gather"]["diving"] = True

    tpl_store = VisionTemplateStore()
    f_hud_pre = _make_clean_hud_frame(tpl_store)
    f_hud_post_factory = _make_clean_hud_frame(tpl_store)
    f_storage = _make_subscene_frame((60, 62, 70))
    f_go_get = _make_subscene_frame((64, 66, 74))
    f_centered = _make_clean_hud_frame(tpl_store)
    f_salvage_entry = _make_subscene_frame((70, 90, 110), gear_val=100)
    f_salvage_spin = _make_subscene_frame((70, 90, 110), gear_val=120)
    f_salvage_poll_85 = _make_subscene_frame((70, 90, 110), gear_val=140)
    f_salvage_poll_full = _make_subscene_frame((70, 90, 110), gear_val=160)
    f_wd_pre = _make_subscene_frame((70, 90, 110), gear_val=160)
    f_hud_after_salvage = _make_clean_hud_frame(tpl_store)

    # 帧序列对齐：
    # 1. SafetyRuntime + factory:collect (entry/exit) + factory:produce (entry): f_hud_pre_0..3（全 92%）
    # 2. factory:produce (withdraw/exit) + salvage entry_gate: f_hud_post_factory_0..2（木材跌至 76.3%）
    # 3. salvage 4 步导航 + MAD + 2 轮询 + 退场
    bundle = build_offline_platform_ports(
        frames=[
            ("f_hud_pre_0", f_hud_pre),
            ("f_hud_pre_1", f_hud_pre),
            ("f_hud_pre_2", f_hud_pre),
            ("f_hud_pre_3", f_hud_pre),
            ("f_hud_post_factory_0", f_hud_post_factory),
            ("f_hud_post_factory_1", f_hud_post_factory),
            ("f_hud_post_factory_2", f_hud_post_factory),
            ("f_storage", f_storage),
            ("f_go_get", f_go_get),
            ("f_centered", f_centered),
            ("f_salvage_entry", f_salvage_entry),
            ("f_salvage_spin", f_salvage_spin),
            ("f_salvage_poll_85", f_salvage_poll_85),
            ("f_salvage_poll_full", f_salvage_poll_full),
            ("f_wd_pre", f_wd_pre),
            ("f_wd_cur", f_wd_pre),
            ("f_hud_after_salvage", f_hud_after_salvage),
        ],
        template_store=tpl_store,
        start_wall_ms=1_800_000_000_000,
        jitter_scale=0.0,
        repeat_last=True,
    )

    # 工厂前：7 类原料全部 3500/3800（92% >= 80%）
    pre_bar_lines = [
        OcrLine("鱼: 3500/3800", 0.99),
        OcrLine("塑料: 3500/3800", 0.99),
        OcrLine("木材: 3500/3800", 0.99),
        OcrLine("碎布: 3500/3800", 0.99),
        OcrLine("废金属: 3500/3800", 0.99),
        OcrLine("玻璃: 3500/3800", 0.99),
        OcrLine("海藻: 3500/3800", 0.99),
    ]
    for fid in ("f_hud_pre_0", "f_hud_pre_1", "f_hud_pre_2", "f_hud_pre_3"):
        bundle.ocr.register(fid, "basic_materials_bar", pre_bar_lines)
    # 工厂后：木材被消耗到 2900/3800（76.3% < 80%），鱼 89.5% 与深海三料 84.2% 均 >= 80%
    post_factory_bar_lines = [
        OcrLine("鱼: 3400/3800", 0.99),
        OcrLine("塑料: 3500/3800", 0.99),
        OcrLine("木材: 2900/3800", 0.99),
        OcrLine("碎布: 3500/3800", 0.99),
        OcrLine("废金属: 3200/3800", 0.99),
        OcrLine("玻璃: 3200/3800", 0.99),
        OcrLine("海藻: 3200/3800", 0.99),
    ]
    for fid in ("f_hud_post_factory_0", "f_hud_post_factory_1", "f_hud_post_factory_2"):
        bundle.ocr.register(fid, "basic_materials_bar", post_factory_bar_lines)
    # 拾荒导航与子场景：第 1 次轮询木材增至 3200/3800（84% > 80%）不得提前撤回，直到第 2 次全满仓才退出
    bundle.ocr.register("f_storage", "resource_storage_title", [OcrLine("资源储量", 0.99)])
    bundle.ocr.register("f_go_get", "go_get_modal_title", [OcrLine("获取途径", 0.99)])
    bundle.ocr.register("f_go_get", "go_get_btn", [OcrLine("前往", 0.99)])
    bundle.ocr.register("f_salvage_entry", "salvage_header", [OcrLine("拾荒收获", 0.99)])
    bundle.ocr.register(
        "f_salvage_entry",
        "salvage_capsules",
        [
            OcrLine("0", 0.99, bbox=(260, 355, 320, 385)),
            OcrLine("0", 0.99, bbox=(450, 355, 510, 385)),
            OcrLine("0", 0.99, bbox=(640, 355, 700, 385)),
        ],
    )
    bundle.ocr.register(
        "f_salvage_poll_85",
        "salvage_capsules",
        [
            OcrLine("300", 0.99, bbox=(260, 355, 320, 385)),  # 木材预计 3200/3800 (84%)，未满继续采
            OcrLine("100", 0.99, bbox=(450, 355, 510, 385)),
            OcrLine("100", 0.99, bbox=(640, 355, 700, 385)),
        ],
    )
    bundle.ocr.register("f_salvage_poll_full", "salvage_center", [OcrLine("全部满仓 返航", 0.99)])
    bundle.ocr.register(
        "f_hud_after_salvage",
        "basic_materials_bar",
        [
            OcrLine("鱼: 3400/3800", 0.99),
            OcrLine("塑料: 3800/3800", 0.99),
            OcrLine("木材: 3800/3800", 0.99),
            OcrLine("碎布: 3800/3800", 0.99),
            OcrLine("废金属: 3200/3800", 0.99),
            OcrLine("玻璃: 3200/3800", 0.99),
            OcrLine("海藻: 3200/3800", 0.99),
        ],
    )

    store = StateStore(tmp_path / "post_factory_80.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid = _create_test_account(store, desired, "post_factory_80")

    log: list[str] = []

    def _on_factory_exec(ctx: TaskExecutionContext, task_id: str) -> None:
        if task_id == "island.factory:produce":
            # 模拟工厂跑完前 FACT_HUD_BASIC_MATERIALS 曾被旧帧（全部 92%）填满，随后工厂退回干净主界面
            state = resolve_factory_progress_state(ctx)
            state.dynamic.buildings["建材厂"] = BuildingQueueState(
                official_name="建材厂",
                queue_slots=("木板",),
                next_claim_at_ms=ctx.now_ms() + 600_000,
            )

    factory_collect = _StubUnit(
        _StubSpec(
            task_id="island.factory:collect",
            role=TaskRole.BOOTSTRAP,
            default_tier=None,
            default_order=40,
            provides_facts=(FactProvision("island.factory:snapshot", scope=FactScope.WAVE),),
            leaves_clean_hud=False,
        ),
        log,
    )
    factory_produce = _StubUnit(
        _StubSpec(
            task_id="island.factory:produce",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P2,
            default_order=20,
            supplies_categories=("crafted",),
            requires_facts=(FactRequirement("island.factory:snapshot", hard=True),),
            leaves_clean_hud=True,
        ),
        log,
        on_execute=_on_factory_exec,
    )
    salvage_mod = IslandSalvageModule(exit_settle_s=0.01)
    fishing_mod = IslandFishingModule(exit_settle_s=0.01)
    diving_mod = IslandDivingModule(exit_settle_s=0.01)

    reg = ModuleRegistry(
        (
            _StubMod("island.factory", (factory_collect, factory_produce), card="工厂"),
            salvage_mod,
            fishing_mod,
            diving_mod,
        )
    )
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        platform_ports=bundle.ports,
        clock=bundle.clock.now_ms,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            gather_poll_interval_s=0.01,
        ),
        display_sleep_guard=NoopDisplaySleepGuard(),
    )

    await engine.start(aid, desired, config_revision=1)
    assert await engine.step_duty_cycle(aid) == "cycled"

    session = engine._sessions[aid]
    assert session.modular_ctx is not None
    # 1. 拾荒因木材 76.3% < 80% 进场，经历 84% 未提前停，最终满仓退出并入库 +900 木材
    salvage_run = session.modular_ctx.get_module_output("island.gather.salvage")
    assert salvage_run is not None
    assert salvage_run.entered is True
    assert salvage_run.stop_reason == "full"
    assert salvage_run.polls_executed >= 2
    assert salvage_run.gained.get("木材") == 900

    # 2. 钓鱼(89.5%)与潜水(84.2%)均 >= 80%，零点击跳过 above_threshold（未进场）
    fishing_run = session.modular_ctx.get_module_output("island.gather.fishing")
    diving_run = session.modular_ctx.get_module_output("island.gather.diving")
    assert fishing_run is not None and fishing_run.entered is False
    assert fishing_run.skipped_reason == "above_threshold"
    assert diving_run is not None and diving_run.entered is False
    assert diving_run.skipped_reason == "above_threshold"

    # 3. 确认资源卡片文案与 FACT_HUD_BASIC_MATERIALS 已同步最新满仓水位
    fishing_card = fishing_mod.build_card(session.modular_ctx)
    assert any("≥80%" in str(item.get("value", "")) for item in fishing_card.kv_list)
    fact_mats = session.fact_store.get_value(FACT_HUD_BASIC_MATERIALS) if session.fact_store else {}
    assert fact_mats["木材"].owned == 3800

    await engine.stop(aid)
