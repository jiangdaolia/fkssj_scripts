"""模块与调度任务标准只读唤醒契约及引擎统一汇聚接缝回归测试（ADR-0039 / #342）。

测试接缝：
1. 契约层公开接缝（`backend.engine.core.contracts`）：
   - `WakeupQueryView` 只读视图构造与辅助查询；
   - `WakeupCandidate` 结构化元数据与校验；
   - `BaseAutonomousTask.resolve_next_wakeup` 默认返回 `None`；
   - `BaseGameplayModule.resolve_next_wakeup` 默认遍历所有 `task_units()`，
     跳过未通过策略白名单/暂停/降级门禁的子任务，对有效唤醒候选严格取 `min(...)`。
2. 引擎高层会话接缝（`RealExecutionEngine` + `ModuleRegistry` + `StateStore`）：
   - 向注册表注入未出现在引擎或旧唤醒清单中的自定义模拟 `GameplayModule`，
     经真实 `start()` + `step_duty_cycle()` 进入轮间冷却，验证其更早唤醒时刻自动参与
     `min(...)` 汇总、支持暂停门禁屏蔽，并与既有唤醒源平滑融合。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from backend.engine.core import (
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleLoopPolicy,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    TaskDescriptor,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
)
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame


class _StubWakeupTask(BaseAutonomousTask):
    """测试专用轻量自治任务：按预设回调返回只读唤醒候选。"""

    def __init__(
        self,
        task_id: str,
        *,
        wakeup_result: WakeupCandidate | int | None = None,
        mutate_probe: list[str] | None = None,
    ) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=task_id,
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=10,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=False,
        )
        self._wakeup_result = wakeup_result
        self._mutate_probe = mutate_probe

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if self._mutate_probe is not None:
            self._mutate_probe.append(self.descriptor.task_id)
        if self._wakeup_result is None:
            return None
        if isinstance(self._wakeup_result, WakeupCandidate):
            return self._wakeup_result
        return WakeupCandidate(
            wake_at_ms=int(self._wakeup_result),
            source=f"{self.descriptor.task_id}:due",
            reason=f"stub wakeup for {self.descriptor.task_id}",
            task_id=self.descriptor.task_id,
        )

    async def execute(
        self,
        ctx: Any,
        *,
        entry: Any,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            verified_noop=True,
            verified_noop_reason="stub_noop",
        )


class _NoopDefaultTask(BaseAutonomousTask):
    """未覆写 `resolve_next_wakeup` 的默认任务。"""

    def __init__(self, task_id: str) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=task_id,
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=20,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=False,
        )

    async def execute(
        self,
        ctx: Any,
        *,
        entry: Any,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            verified_noop=True,
            verified_noop_reason="default_noop",
        )


class _MultiTaskTestModule(BaseGameplayModule):
    """使用 `BaseGameplayModule` 默认聚合逻辑的多任务模块。"""

    def __init__(self, module_id: str, units: tuple[BaseAutonomousTask, ...]) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card="测试卡片",
            capability_id="",
        )
        self.units = units


def test_base_task_and_module_default_wakeup_returns_none_and_is_readonly() -> None:
    """默认未覆写唤醒接口的任务与模块均返回 `None`，且不产生副作用。"""
    now_ms = 1_765_600_000_000
    raw_cfg: dict[str, Any] = {"custom": {"enabled": True}}
    raw_rt: dict[str, Any] = {"moduleCooldowns": {"custom.empty": {"nextDueAt": now_ms + 60_000}}}
    cfg_before = copy.deepcopy(raw_cfg)
    rt_before = copy.deepcopy(raw_rt)

    view = WakeupQueryView(
        now_ms=now_ms,
        desired_config=raw_cfg,
        runtime_state=raw_rt,
    )
    default_task = _NoopDefaultTask("custom.empty:noop")
    mod = _MultiTaskTestModule("custom.empty", (default_task,))

    assert default_task.resolve_next_wakeup(view) is None
    assert mod.resolve_next_wakeup(view) is None
    assert raw_cfg == cfg_before
    assert raw_rt == rt_before


def test_gameplay_module_default_aggregates_multiple_task_units_taking_min() -> None:
    """`BaseGameplayModule.resolve_next_wakeup` 默认遍历所有下属任务并严格取最早有效未来时刻。"""
    now_ms = 1_765_600_000_000
    t_late = _StubWakeupTask(
        "custom.multi:late",
        wakeup_result=WakeupCandidate(
            wake_at_ms=now_ms + 420_000,
            source="late_due",
            reason="较晚到期任务",
        ),
    )
    t_earliest = _StubWakeupTask(
        "custom.multi:earliest",
        wakeup_result=WakeupCandidate(
            wake_at_ms=now_ms + 95_000,
            source="earliest_due",
            reason="最早到期任务",
        ),
    )
    t_expired = _StubWakeupTask(
        "custom.multi:expired",
        wakeup_result=WakeupCandidate(
            wake_at_ms=now_ms - 5_000,
            source="expired_due",
            reason="已过期应忽略",
        ),
    )
    t_none = _NoopDefaultTask("custom.multi:none")

    mod = _MultiTaskTestModule(
        "custom.multi",
        (t_late, t_expired, t_none, t_earliest),
    )
    view = WakeupQueryView(now_ms=now_ms)

    winner = mod.resolve_next_wakeup(view)
    assert winner is not None
    assert winner.wake_at_ms == now_ms + 95_000
    assert winner.source == "earliest_due"
    assert winner.reason == "最早到期任务"
    assert winner.module_id == "custom.multi"
    assert winner.task_id == "custom.multi:earliest"


def test_gameplay_module_default_aggregation_respects_pause_degrade_and_policy_gates() -> None:
    """模块默认聚合自动跳过已暂停、已降级及策略白名单之外的子任务，同时支持 `allow_immediate`。"""
    now_ms = 1_765_600_000_000
    probed: list[str] = []
    t_paused = _StubWakeupTask(
        "custom.gated:paused",
        wakeup_result=now_ms + 30_000,
        mutate_probe=probed,
    )
    t_degraded = _StubWakeupTask(
        "custom.gated:degraded",
        wakeup_result=now_ms + 45_000,
        mutate_probe=probed,
    )
    t_active = _StubWakeupTask(
        "custom.gated:active",
        wakeup_result=now_ms + 180_000,
        mutate_probe=probed,
    )
    mod = _MultiTaskTestModule("custom.gated", (t_paused, t_degraded, t_active))

    view = WakeupQueryView(
        now_ms=now_ms,
        paused_task_ids=frozenset({"custom.gated:paused"}),
        degraded_task_ids=frozenset({"custom.gated:degraded"}),
    )
    winner = mod.resolve_next_wakeup(view)
    assert winner is not None
    assert winner.wake_at_ms == now_ms + 180_000
    assert winner.task_id == "custom.gated:active"
    assert probed == ["custom.gated:active"]

    # 策略白名单不允许任何任务时返回 None
    blocked_view = WakeupQueryView(
        now_ms=now_ms,
        cycle_loop_policy=CycleLoopPolicy(allowed_module_ids=("other.module",)),
    )
    assert mod.resolve_next_wakeup(blocked_view) is None

    # 显式 allow_immediate=True 允许刚到期候选钳制到 now_ms 并参与取 min
    t_immediate = _StubWakeupTask(
        "custom.gated:immediate",
        wakeup_result=WakeupCandidate(
            wake_at_ms=now_ms - 1_000,
            source="just_due",
            reason="阶段结束后刚到期",
            allow_immediate=True,
        ),
    )
    mod_imm = _MultiTaskTestModule("custom.gated", (t_active, t_immediate))
    winner_imm = mod_imm.resolve_next_wakeup(WakeupQueryView(now_ms=now_ms))
    assert winner_imm is not None
    assert winner_imm.wake_at_ms == now_ms
    assert winner_imm.source == "just_due"
    assert winner_imm.allow_immediate is True


def test_wakeup_candidate_rejects_invalid_timestamps() -> None:
    """`WakeupCandidate` 拒绝 bool 或非正数时间戳。"""
    with pytest.raises(ValueError):
        WakeupCandidate(wake_at_ms=0)
    with pytest.raises(ValueError):
        WakeupCandidate(wake_at_ms=-100)
    with pytest.raises(ValueError):
        WakeupCandidate(wake_at_ms=True)  # type: ignore[arg-type]


def test_wakeup_query_view_readonly_helpers() -> None:
    """`WakeupQueryView` 只读辅助方法可准确读取配置切片、冷却、日状态、输出与建筑降级标记。"""
    now_ms = 1_765_600_000_000
    view = WakeupQueryView(
        now_ms=now_ms,
        desired_config={"custom": {"enabled": True, "nested": {"cap": 5}}},
        runtime_state={
            "moduleCooldowns": {"custom.mod": {"nextDueAt": now_ms + 60_000}},
            "cooldowns": {"custom.mod:flat_due": now_ms + 90_000},
        },
        daily_ledger={"moduleStates": {"custom.mod": {"doneCount": 3}}},
        degraded_buildings=frozenset({"材料厂"}),
    )

    assert view.get_config_slice("custom", "enabled") is True
    assert view.get_config_slice("custom", "missing", default="fallback") == "fallback"
    assert view.get_module_cooldowns("custom.mod") == {"nextDueAt": now_ms + 60_000}
    assert view.get_flat_cooldown("custom.mod:flat_due") == now_ms + 90_000
    assert view.get_flat_cooldown("custom.mod:missing") is None
    assert view.get_module_daily_state("custom.mod") == {"doneCount": 3}
    assert view.is_building_degraded("材料厂") is True
    assert view.is_building_degraded("建材厂") is False


class _ModuleLevelOverrideWakeupModule(BaseGameplayModule):
    """直接覆写模块级 `resolve_next_wakeup` 的自定义玩法模块。"""

    def __init__(self, module_id: str, wake_at_ms: int) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card="模块级唤醒卡",
            capability_id="",
        )
        self.units = (_NoopDefaultTask(f"{module_id}:run"),)
        self._wake_at_ms = wake_at_ms

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        _ = view
        return WakeupCandidate(
            wake_at_ms=self._wake_at_ms,
            source=f"{self.descriptor.module_id}_direct",
            reason="模块级直接申报唤醒时刻",
        )


@pytest.mark.asyncio
async def test_real_engine_aggregates_multiple_custom_modules_with_module_level_override(
    tmp_path: Path,
) -> None:
    """多个自定义已注册模块（含任务级默认聚合与模块级直接覆写）同时参与引擎轮间冷却时严格取 `min(...)`。"""
    t0_ms = 1_765_640_000_000
    wake_a = t0_ms + 150_000
    wake_b = t0_ms + 60_000

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"

    db = StateStore(tmp_path / "multi_custom.db", clock=bundle.clock.now_ms)
    sink = EngineSink(db)
    acc = db.create_account(
        nickname="多插件唤醒号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="WAKE_MULTI_01",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    mod_a = _CustomPluginWakeupModule({"wake_at_ms": wake_a})
    mod_b = _ModuleLevelOverrideWakeupModule("custom.direct_mod", wake_at_ms=wake_b)

    engine = RealExecutionEngine(
        sink,
        module_registry=ModuleRegistry([mod_a, mod_b]),
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            factory_wakeup_min_cooldown_s=10.0,
            cycle_loop_policy=CycleLoopPolicy(independent_module_loops=True),
        ),
    )
    db.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    db.complete_account_start_sync(aid)
    await engine.step_duty_cycle(aid)

    assert engine.get_run_status(aid) == "cooling"
    assert db.get_real_engine_runtime_state(aid)["nextWakeAt"] == wake_b
    await engine.stop(aid)


class _DynamicWakeupPluginTask(BaseAutonomousTask):
    """未在引擎或旧唤醒清单硬编码的模拟任务：执行后直接周期完成，仅靠标准唤醒接口回报下次唤醒。"""

    def __init__(self, task_id: str, next_wake_holder: dict[str, int | None]) -> None:
        self.descriptor = TaskDescriptor(
            task_id=task_id,
            display_name="自定义模拟唤醒探测",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            default_order=50,
            finish_scope=FinishScope.CYCLE,
            leaves_clean_hud=False,
        )
        self._next_wake_holder = next_wake_holder
        self.observed_views: list[WakeupQueryView] = []

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        self.observed_views.append(view)
        ts = self._next_wake_holder.get("wake_at_ms")
        if ts is None:
            return None
        return WakeupCandidate(
            wake_at_ms=ts,
            source="custom_plugin_probe_due",
            reason="模拟插件模块申报最早唤醒",
            task_id=self.descriptor.task_id,
        )

    async def execute(
        self,
        ctx: Any,
        *,
        entry: Any,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            verified_noop=True,
            verified_noop_reason="custom_plugin_cycle_done",
        )


class _CustomPluginWakeupModule(BaseGameplayModule):
    """仅通过 `ModuleRegistry` 注册的自定义模拟玩法模块（零引擎硬编码）。"""

    def __init__(self, next_wake_holder: dict[str, int | None]) -> None:
        self.descriptor = ModuleDescriptor(
            module_id="custom.plugin_probe",
            target_card="测试插件卡",
            capability_id="",
        )
        self.task = _DynamicWakeupPluginTask(
            "custom.plugin_probe:scan", next_wake_holder
        )
        self.units = (self.task,)


async def _run_quiescent_cycle_and_read_next_wake(
    tmp_path: Path,
    *,
    db_name: str,
    now_ms: int,
    custom_wake_at_ms: int | None,
    resident_due_ms: int | None,
    policy: CycleLoopPolicy | None,
    pause_custom_task: bool = False,
) -> tuple[int | None, _CustomPluginWakeupModule]:
    """通过 `RealExecutionEngine.start` + `step_duty_cycle` 走完完整队列静止轮间冷却并读取持久化 `nextWakeAt`。"""
    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=now_ms,
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["resident"]["enabled"] = resident_due_ms is not None

    db = StateStore(tmp_path / db_name, clock=bundle.clock.now_ms)
    sink = EngineSink(db)
    acc = db.create_account(
        nickname="唤醒汇聚测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code=f"WAKE_AGG_{db_name}",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    if resident_due_ms is not None:
        db.update_module_cooldowns(
            aid,
            "island.resident",
            {"refresh_next_due_at": resident_due_ms},
            now_ms=now_ms,
        )

    wake_holder: dict[str, int | None] = {"wake_at_ms": custom_wake_at_ms}
    custom_mod = _CustomPluginWakeupModule(wake_holder)
    modules: list[BaseGameplayModule] = [custom_mod]
    if resident_due_ms is not None:
        modules.append(IslandResidentModule())

    engine = RealExecutionEngine(
        sink,
        module_registry=ModuleRegistry(modules),
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            factory_wakeup_min_cooldown_s=10.0,
            cycle_loop_policy=policy,
        ),
    )

    db.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    db.complete_account_start_sync(aid)

    if pause_custom_task:
        await engine.set_task_paused(aid, "custom.plugin_probe:scan", paused=True)

    await engine.step_duty_cycle(aid)
    assert engine.get_run_status(aid) == "cooling"
    rt_state = db.get_real_engine_runtime_state(aid)
    await engine.stop(aid)
    return rt_state.get("nextWakeAt"), custom_mod


@pytest.mark.asyncio
async def test_real_engine_independent_loops_aggregates_custom_registered_module_min_wakeup(
    tmp_path: Path,
) -> None:
    """`independent_module_loops=True`：自定义已注册模块自动参与轮间冷却 `min(...)` 汇总且受暂停门禁约束。"""
    t0_ms = 1_765_620_000_000
    resident_due = t0_ms + 180_000
    earlier_custom = t0_ms + 75_000
    later_custom = t0_ms + 360_000

    # 1. 自定义模块更早 -> 自动胜出
    next_wake_early, custom_mod = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="indep_early.db",
        now_ms=t0_ms,
        custom_wake_at_ms=earlier_custom,
        resident_due_ms=resident_due,
        policy=CycleLoopPolicy(independent_module_loops=True),
    )
    assert next_wake_early == earlier_custom
    assert custom_mod.task.observed_views
    assert custom_mod.task.observed_views[-1].independent_module_loops is True

    # 2. 自定义模块更晚 -> 保留更早的居民订单唤醒，不被覆盖
    next_wake_late, _ = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="indep_late.db",
        now_ms=t0_ms,
        custom_wake_at_ms=later_custom,
        resident_due_ms=resident_due,
        policy=CycleLoopPolicy(independent_module_loops=True),
    )
    assert next_wake_late == resident_due

    # 3. 暂停自定义任务后，其更早唤醒被自动屏蔽，回退到居民订单唤醒
    next_wake_paused, paused_mod = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="indep_paused.db",
        now_ms=t0_ms,
        custom_wake_at_ms=earlier_custom,
        resident_due_ms=resident_due,
        policy=CycleLoopPolicy(independent_module_loops=True),
        pause_custom_task=True,
    )
    assert next_wake_paused == resident_due
    assert paused_mod.task.observed_views == []


@pytest.mark.asyncio
async def test_real_engine_shortest_production_and_default_branches_aggregate_custom_module(
    tmp_path: Path,
) -> None:
    """`use_shortest_production_wakeup=True` 与默认休眠分支均无缝汇聚自定义已注册模块唤醒时刻。"""
    t0_ms = 1_765_630_000_000
    earlier_custom = t0_ms + 75_000
    long_custom = t0_ms + 480_000  # 8 分钟（大于 5 分钟保底）
    resident_due = t0_ms + 120_000

    # 1. use_shortest_production_wakeup=True：自定义更早胜出
    next_wake_sp_early, _ = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="sp_early.db",
        now_ms=t0_ms,
        custom_wake_at_ms=earlier_custom,
        resident_due_ms=resident_due,
        policy=CycleLoopPolicy(
            independent_module_loops=False,
            use_shortest_production_wakeup=True,
            fallback_cooldown_s=300.0,
        ),
    )
    assert next_wake_sp_early == earlier_custom

    # 2. use_shortest_production_wakeup=True：仅自定义模块有 8 分钟候选时，不被 5 分钟保底截断
    next_wake_sp_long, _ = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="sp_long.db",
        now_ms=t0_ms,
        custom_wake_at_ms=long_custom,
        resident_due_ms=None,
        policy=CycleLoopPolicy(
            independent_module_loops=False,
            use_shortest_production_wakeup=True,
            fallback_cooldown_s=300.0,
        ),
    )
    assert next_wake_sp_long == long_custom

    # 3. use_shortest_production_wakeup=True：既有居民订单更早时保留更早者
    next_wake_sp_min, _ = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="sp_min.db",
        now_ms=t0_ms,
        custom_wake_at_ms=long_custom,
        resident_due_ms=resident_due,
        policy=CycleLoopPolicy(
            independent_module_loops=False,
            use_shortest_production_wakeup=True,
            fallback_cooldown_s=300.0,
        ),
    )
    assert next_wake_sp_min == resident_due

    # 4. 默认休眠分支（cycle_loop_policy=None）：自定义模块更早候选生效
    next_wake_default, _ = await _run_quiescent_cycle_and_read_next_wake(
        tmp_path,
        db_name="default_branch.db",
        now_ms=t0_ms,
        custom_wake_at_ms=earlier_custom,
        resident_due_ms=None,
        policy=None,
    )
    assert next_wake_default == earlier_custom

