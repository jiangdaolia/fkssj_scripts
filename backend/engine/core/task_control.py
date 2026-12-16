"""扁平调度任务标准目录、单任务暂停/解除降级目标解析与冷启动/静态调度快照构建（ADR-0012）。"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    EligibilityView,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskRole,
    TaskState,
    WaitingReason,
    SuspendedReason,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import resolve_configured_task_priorities
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.scheduling_projector import (
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    SchedulingProjection,
    is_demand_source_switch_enabled,
)

DEFAULT_RESIDENT_DAILY_LIMIT = 40
_TRIAL_KEYS: tuple[str, ...] = ("heroExp", "forge", "petExp")


def _safe_dict(val: Any) -> Mapping[str, Any]:
    return val if isinstance(val, Mapping) else {}


def is_canonical_task_enabled(task_id: str, desired_config: Mapping[str, Any] | None) -> bool:
    """按期望配置判断标准 13 模块拆解出的单个调度任务是否开启（已关闭玩法绝不进入活跃队列）。"""
    cfg = _safe_dict(desired_config)
    island = _safe_dict(cfg.get("island"))
    gather = _safe_dict(cfg.get("gather"))
    welfare = _safe_dict(cfg.get("welfare"))
    battle = _safe_dict(cfg.get("battle"))

    if task_id == "island.basic:calibration":
        return True
    if task_id == "island.building:collector":
        return True
    if task_id == "island.farm:harvest":
        farm = _safe_dict(island.get("farm"))
        return bool(farm.get("enabled", False)) and bool(farm.get("harvest", True))
    if task_id == "island.factory:collect":
        factory = _safe_dict(island.get("factory"))
        return bool(factory.get("enabled", False)) and bool(factory.get("gain", True))

    if task_id.startswith("island.cargo:"):
        return is_demand_source_switch_enabled("trade", cfg)
    if task_id == "guild.order:recruit":
        return is_demand_source_switch_enabled("guild", cfg)
    if task_id == "island.resident:deliver":
        return is_demand_source_switch_enabled("resident", cfg)
    if task_id == "island.farm:replant":
        farm = _safe_dict(island.get("farm"))
        return bool(farm.get("enabled", False)) and bool(farm.get("plantingEnabled", False))
    if task_id == "island.factory:produce":
        factory = _safe_dict(island.get("factory"))
        return bool(factory.get("enabled", False)) and bool(factory.get("produce", True))
    if task_id == "battle.trial:sweep":
        trial = _safe_dict(battle.get("trial"))
        return bool(trial.get("enabled", False))
    if task_id == "welfare.daily:evening_tasks":
        return any(
            bool(welfare.get(k, False))
            for k in ("dailyTask", "dailyActivity", "weeklyActivity", "mainTask")
        )
    if task_id == "welfare.daily:idle_chest":
        stage = _safe_dict(battle.get("stage"))
        afk = _safe_dict(stage.get("afk"))
        return bool(afk.get("enabled", False)) or bool(welfare.get("otherRewards", False))
    if task_id == "island.building:facility_bubbles":
        building = _safe_dict(island.get("building"))
        return bool(building.get("enabled", False)) and bool(building.get("collect", True))
    if task_id == "welfare.daily:redeem_codes":
        return bool(welfare.get("redeemCode", True))
    if task_id == "island.floater:scan":
        return bool(gather.get("floater", False))
    if task_id == "island.gather.salvage:collect":
        return bool(gather.get("salvage", False))
    if task_id == "island.gather.fishing:collect":
        return bool(gather.get("fishing", False))
    if task_id == "island.gather.diving:collect":
        return bool(gather.get("diving", False))
    return True


def evaluate_canonical_task_eligibility(
    task_id: str,
    *,
    desired_config: Mapping[str, Any] | None,
    projection: SchedulingProjection | None,
    daily_ledger: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
    now_ms: int,
) -> TaskEligibility:
    """结合期望配置开关、SQLite 每日台账（未跨日 finished(daily)）与持久化长冷却（waiting_schedule）评估资格。"""
    if not is_canonical_task_enabled(task_id, desired_config):
        return TaskEligibility.disabled("期望配置开关未开启")

    daily = _safe_dict(daily_ledger)
    rt = _safe_dict(runtime_state)
    today_key = format_shanghai_day(int(now_ms))
    ledger_day = str(daily.get("dayKey") or "")
    same_day = (not ledger_day) or (ledger_day == today_key)

    if same_day:
        if task_id == "island.basic:calibration" and bool(
            daily.get("fixedReductionCalibrated", False)
        ):
            return TaskEligibility.finished_daily("今日已完成减时校准")
        if task_id == "welfare.daily:evening_tasks" and bool(
            daily.get("eveningTasksClaimed", False)
        ):
            return TaskEligibility.finished_daily("今日晚间任务已领取")
        if task_id == "battle.trial:sweep":
            trials = _safe_dict(daily.get("trialsExhausted"))
            if all(bool(trials.get(k, False)) for k in _TRIAL_KEYS):
                return TaskEligibility.finished_daily("今日试炼免费扫荡已耗尽")
        if task_id == "guild.order:recruit":
            completed = int(daily.get("guildOrdersCompleted", 0) or 0)
            limit = (
                int(projection.guild_recruitment.effective_daily_limit)
                if projection is not None
                else DEFAULT_GUILD_ORDER_DAILY_LIMIT
            )
            if limit > 0 and completed >= limit:
                return TaskEligibility.finished_daily("今日联盟募兵已达上限")
        if task_id == "island.resident:deliver":
            completed = int(daily.get("residentOrdersCompleted", 0) or 0)
            if completed >= DEFAULT_RESIDENT_DAILY_LIMIT:
                return TaskEligibility.finished_daily("今日居民订单已满 40 单")

    cooldown_ts: int | None = None
    cooldown_reason = ""
    if task_id == "welfare.daily:idle_chest":
        raw_due = rt.get("idleChestNextDueAt")
        if raw_due is not None:
            cooldown_ts = int(raw_due)
            cooldown_reason = "挂机宝箱冷却中"
    elif task_id == "island.building:facility_bubbles":
        raw_due = rt.get("trainingBubbleNextDueAt")
        if raw_due is not None:
            cooldown_ts = int(raw_due)
            cooldown_reason = "基地经验气泡冷却中"
    elif task_id == "island.floater:scan":
        raw_due = rt.get("floaterNextDueAt")
        if raw_due is not None:
            cooldown_ts = int(raw_due)
            cooldown_reason = "外海漂浮物冷却中"

    if cooldown_ts is None:
        raw_cds = _safe_dict(rt.get("cooldowns"))
        direct_cd = raw_cds.get(task_id)
        if direct_cd is not None:
            cooldown_ts = int(direct_cd)
            cooldown_reason = "定时冷却等待中"

    if cooldown_ts is not None and cooldown_ts > int(now_ms):
        return TaskEligibility.waiting_schedule(
            cooldown_ts,
            reason=cooldown_reason,
            persistent=True,
        )

    return TaskEligibility.runnable()


class _CanonicalCatalogModule(BaseGameplayModule):
    """标准 13 模块任务目录占位模块（供尚未迁移 task_descriptors 的过渡期与 MockEngine 复用）。"""

    def __init__(
        self,
        *,
        module_id: str,
        target_card: str,
        tasks: tuple[TaskDescriptor, ...],
        demand_source: str | None = None,
        establishes_reservation: bool = True,
    ) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
            demand_source=demand_source,
            establishes_reservation=establishes_reservation,
        )
        self.tasks = tasks

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        return evaluate_canonical_task_eligibility(
            task_id,
            desired_config=ctx.desired_config,
            projection=ctx.projection,
            daily_ledger=ctx.daily_ledger,
            runtime_state=ctx.runtime_state,
            now_ms=ctx.now_ms(),
        )


def build_canonical_task_registry() -> ModuleRegistry:
    """构建 Spec #75 规定的标准 4 项 bootstrap + 16 项常态可排档任务目录注册表。"""
    modules: tuple[BaseGameplayModule, ...] = (
        _CanonicalCatalogModule(
            module_id="island.basic",
            target_card="登录与连接",
            tasks=(
                TaskDescriptor(
                    task_id="island.basic:calibration",
                    display_name="每日减时校准",
                    role=TaskRole.BOOTSTRAP,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.building",
            target_card="建筑",
            tasks=(
                TaskDescriptor(
                    task_id="island.building:collector",
                    display_name="资源收集器",
                    role=TaskRole.BOOTSTRAP,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                ),
                TaskDescriptor(
                    task_id="island.building:facility_bubbles",
                    display_name="基地经验气泡",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=90,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.farm",
            target_card="农田",
            tasks=(
                TaskDescriptor(
                    task_id="island.farm:harvest",
                    display_name="农田收割",
                    role=TaskRole.BOOTSTRAP,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                ),
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=40,
                    requires_fresh_ledger=True,
                    supplies_categories=("crop",),
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.factory",
            target_card="工厂",
            tasks=(
                TaskDescriptor(
                    task_id="island.factory:collect",
                    display_name="工厂收货",
                    role=TaskRole.BOOTSTRAP,
                    default_order=40,
                    finish_scope=FinishScope.CYCLE,
                ),
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=50,
                    requires_fresh_ledger=True,
                    supplies_categories=("crafted",),
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
            tasks=(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单 · 1号泊位",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    priority_group="island.cargo",
                    group_display_name="贸易订单",
                    finish_scope=FinishScope.CYCLE,
                    requires_fresh_ledger=True,
                    demand_source="trade",
                    establishes_reservation=True,
                ),
                TaskDescriptor(
                    task_id="island.cargo:berth_2",
                    display_name="贸易订单 · 2号泊位",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=11,
                    priority_group="island.cargo",
                    group_display_name="贸易订单",
                    finish_scope=FinishScope.CYCLE,
                    requires_fresh_ledger=True,
                    demand_source="trade",
                    establishes_reservation=True,
                ),
                TaskDescriptor(
                    task_id="island.cargo:berth_3",
                    display_name="贸易订单 · 3号泊位",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=12,
                    priority_group="island.cargo",
                    group_display_name="贸易订单",
                    finish_scope=FinishScope.CYCLE,
                    requires_fresh_ledger=True,
                    demand_source="trade",
                    establishes_reservation=True,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="guild.order",
            target_card="联盟",
            demand_source="guild",
            establishes_reservation=True,
            tasks=(
                TaskDescriptor(
                    task_id="guild.order:recruit",
                    display_name="联盟募兵",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    finish_scope=FinishScope.DAILY,
                    requires_fresh_ledger=True,
                    demand_source="guild",
                    establishes_reservation=True,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.resident",
            target_card="居民需求",
            demand_source="resident",
            establishes_reservation=False,
            tasks=(
                TaskDescriptor(
                    task_id="island.resident:deliver",
                    display_name="居民订单",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=30,
                    finish_scope=FinishScope.DAILY,
                    requires_fresh_ledger=True,
                    demand_source="resident",
                    establishes_reservation=False,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="battle.trial",
            target_card="试炼副本",
            tasks=(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=60,
                    finish_scope=FinishScope.DAILY,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="welfare.daily",
            target_card="福利",
            tasks=(
                TaskDescriptor(
                    task_id="welfare.daily:evening_tasks",
                    display_name="晚间任务领奖",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=70,
                    finish_scope=FinishScope.DAILY,
                ),
                TaskDescriptor(
                    task_id="welfare.daily:idle_chest",
                    display_name="挂机宝箱",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=80,
                    finish_scope=FinishScope.CYCLE,
                ),
                TaskDescriptor(
                    task_id="welfare.daily:redeem_codes",
                    display_name="兑换码领奖",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=100,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.floater",
            target_card="资源",
            tasks=(
                TaskDescriptor(
                    task_id="island.floater:scan",
                    display_name="外海漂浮物",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=110,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.gather.salvage",
            target_card="资源",
            tasks=(
                TaskDescriptor(
                    task_id="island.gather.salvage:collect",
                    display_name="海上拾荒",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=120,
                    requires_fresh_ledger=True,
                    supplies_categories=("gatherable",),
                    gather_method="拾荒",
                    preemptible=True,
                    min_dwell_s=15.0,
                    idle_fill_before_quiescence=True,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.gather.fishing",
            target_card="资源",
            tasks=(
                TaskDescriptor(
                    task_id="island.gather.fishing:collect",
                    display_name="海上钓鱼",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=130,
                    requires_fresh_ledger=True,
                    supplies_categories=("gatherable",),
                    gather_method="钓鱼",
                    preemptible=True,
                    min_dwell_s=15.0,
                    idle_fill_before_quiescence=True,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
        _CanonicalCatalogModule(
            module_id="island.gather.diving",
            target_card="资源",
            tasks=(
                TaskDescriptor(
                    task_id="island.gather.diving:collect",
                    display_name="深海潜水",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=140,
                    requires_fresh_ledger=True,
                    supplies_categories=("gatherable",),
                    gather_method="潜水",
                    preemptible=True,
                    min_dwell_s=15.0,
                    idle_fill_before_quiescence=True,
                    finish_scope=FinishScope.CYCLE,
                ),
            ),
        ),
    )
    return ModuleRegistry(modules)


CANONICAL_TASK_REGISTRY: ModuleRegistry = build_canonical_task_registry()


def resolve_effective_task_registry(registry: ModuleRegistry | None) -> ModuleRegistry:
    """当主注册表所有已注册内置模块均已声明 TaskDescriptor 时直接使用主注册表；
    过渡期对尚未迁移 task_descriptors 的内置模块自动以标准任务目录补齐，避免漏项。"""
    if registry is None:
        return CANONICAL_TASK_REGISTRY

    all_tasks = registry.all_tasks()
    if not all_tasks:
        return CANONICAL_TASK_REGISTRY

    # 检查是否存在已注册但尚未迁移 task_descriptors 的内置标准模块（如 #77 与 #78 分批合入的过渡态）
    missing_canonical_mods = [
        mod.descriptor.module_id
        for mod in registry.modules
        if not registry.tasks_for_module(mod.descriptor.module_id)
        and CANONICAL_TASK_REGISTRY.get(mod.descriptor.module_id) is not None
    ]
    if not missing_canonical_mods:
        return registry

    merged_modules = []
    missing_set = set(missing_canonical_mods)
    for mod in registry.modules:
        mod_id = mod.descriptor.module_id
        if mod_id in missing_set:
            fallback_mod = CANONICAL_TASK_REGISTRY.get(mod_id)
            if fallback_mod is not None:
                merged_modules.append(fallback_mod)
                continue
        merged_modules.append(mod)
    return ModuleRegistry(merged_modules)


def resolve_pause_target(
    registry: ModuleRegistry | None, target_id: str
) -> tuple[str, tuple[TaskDescriptor, ...]]:
    """解析单任务暂停/恢复目标（贸易按 island.cargo 折叠分组联动；严禁暂停 bootstrap 任务）。"""
    clean_target = str(target_id or "").strip()
    if not clean_target:
        raise ValueError("target_id 不能为空")

    eff_reg = resolve_effective_task_registry(registry)
    direct_task = eff_reg.get_task(clean_target)
    if direct_task is not None and direct_task.role is TaskRole.BOOTSTRAP:
        raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

    group_tasks = eff_reg.tasks_for_priority_group(clean_target)
    canonical_key = clean_target
    if not group_tasks and direct_task is not None and direct_task.priority_group:
        sibling_group = eff_reg.tasks_for_priority_group(direct_task.priority_group)
        if len(sibling_group) > 1:
            group_tasks = sibling_group
            canonical_key = direct_task.priority_group

    if group_tasks:
        matched = group_tasks
        canonical_key = matched[0].priority_group or canonical_key
    elif direct_task is not None:
        matched = (direct_task,)
        canonical_key = direct_task.priority_group or direct_task.task_id
    else:
        raise ValueError(f"未知的调度任务或优先级分组: {clean_target!r}")

    if any(t.role is TaskRole.BOOTSTRAP for t in matched):
        raise ValueError(f"前置建账任务（bootstrap）禁止暂停: {clean_target!r}")

    return canonical_key, matched


def resolve_clear_degradation_target(
    registry: ModuleRegistry | None, task_id: str
) -> tuple[str, tuple[TaskDescriptor, ...]]:
    """解析解除任务降级目标（支持精确子任务、单个贸易泊位、整组一键解除及 bootstrap 任务）。"""
    clean_target = str(task_id or "").strip()
    if not clean_target:
        raise ValueError("task_id 不能为空")

    eff_reg = resolve_effective_task_registry(registry)
    direct_task = eff_reg.get_task(clean_target)
    if direct_task is not None:
        return clean_target, (direct_task,)

    group_tasks = eff_reg.tasks_for_priority_group(clean_target)
    if group_tasks:
        return clean_target, group_tasks

    raise ValueError(f"未知的调度任务或分组: {clean_target!r}")


def apply_paused_target_mutation(
    current_paused: Iterable[str],
    registry: ModuleRegistry | None,
    target_id: str,
    paused: bool,
) -> tuple[str, tuple[str, ...], list[str]]:
    """计算持久化 `paused_tasks_json` 集合变更，返回 `(canonical_key, affected_task_ids, next_paused_list)`。"""
    canonical_key, matched = resolve_pause_target(registry, target_id)
    affected_ids = tuple(t.task_id for t in matched)
    affected_set = set(affected_ids)

    next_set = {str(x).strip() for x in current_paused if str(x).strip()}
    if paused:
        # 折叠分组统一以 canonical_key 落盘，移除成员散键保持简洁幂等
        for tid in affected_set:
            if tid != canonical_key:
                next_set.discard(tid)
        next_set.add(canonical_key)
    else:
        next_set.discard(canonical_key)
        for tid in affected_set:
            next_set.discard(tid)

    return canonical_key, affected_ids, sorted(next_set)


def build_static_scheduler_snapshot(
    *,
    desired_config: Mapping[str, Any] | None,
    daily_ledger: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
    now_ms: int,
    queue_state: str = "idle",
    registry: ModuleRegistry | None = None,
    projection: SchedulingProjection | None = None,
    next_wake_at_ms: int | None = None,
    next_wake_kind: str | None = None,
    running_task_id: str | None = None,
    degraded_reasons: Mapping[str, str] | None = None,
    ledger_freshness: str = "stale",
) -> dict[str, Any]:
    """纯只读同步构造 `evt-state.scheduler` 载荷（供停机态预设、MockEngine 与历史无快照兜底使用）。"""
    eff_reg = resolve_effective_task_registry(registry)
    cfg_priorities = resolve_configured_task_priorities(
        eff_reg,
        desired_config,
        projection,
    )
    rt = _safe_dict(runtime_state)
    paused_set = {
        str(x).strip()
        for x in (rt.get("pausedTasks") or [])
        if str(x).strip()
    }
    deg_map = dict(degraded_reasons or {})

    schedulable_entries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    bootstrap_entries: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    running_display_name: str | None = None

    elig_view = EligibilityView(
        account_id=0,
        day_key=format_shanghai_day(int(now_ms)),
        now_ms=int(now_ms),
        desired_config=desired_config or {},
        projection=projection,
        daily_ledger=daily_ledger or {},
        runtime_state=runtime_state or {},
    )

    for reg_idx, tdesc in enumerate(eff_reg.all_tasks()):
        unit = eff_reg.get_task_unit(tdesc.task_id)
        if unit is not None and not getattr(unit, "is_legacy_adapter", False):
            elig = unit.evaluate_eligibility(elig_view)
        else:
            elig = evaluate_canonical_task_eligibility(
                tdesc.task_id,
                desired_config=desired_config,
                projection=projection,
                daily_ledger=daily_ledger,
                runtime_state=runtime_state,
                now_ms=now_ms,
            )
        if elig.status.value == "disabled":
            continue

        is_boot = tdesc.role is TaskRole.BOOTSTRAP
        is_paused = (not is_boot) and (
            tdesc.task_id in paused_set
            or (bool(tdesc.priority_group) and tdesc.priority_group in paused_set)
        )
        is_degraded = tdesc.task_id in deg_map
        is_running = (running_task_id is not None and running_task_id == tdesc.task_id)

        wake_at_ms = (
            elig.wake_at_ms
            if (elig.wake_at_ms is not None and elig.wake_at_ms > now_ms)
            else None
        )
        wait_summary = ""
        if is_running:
            state = TaskState.RUNNING.value
            reason = ""
            running_display_name = tdesc.display_name
        elif is_paused:
            state = TaskState.SUSPENDED.value
            reason = SuspendedReason.MANUAL_PAUSED.value
        elif is_degraded:
            state = TaskState.SUSPENDED.value
            reason = SuspendedReason.DEGRADED.value
            wait_summary = str(deg_map[tdesc.task_id] or "子任务局部降级")
        elif elig.status.value == "finished_daily":
            state = TaskState.FINISHED.value
            reason = FinishScope.DAILY.value
            wait_summary = elig.reason
        elif wake_at_ms is not None:
            state = TaskState.WAITING.value
            reason = WaitingReason.WAITING_SCHEDULE.value
            wait_summary = elig.reason
        elif elig.status.value == "finished_cycle":
            state = TaskState.FINISHED.value
            reason = FinishScope.CYCLE.value
        else:
            state = TaskState.READY.value
            reason = ""

        if is_boot:
            item = {
                "taskId": tdesc.task_id,
                "displayName": tdesc.display_name,
                "state": state,
                "reason": reason,
                "waitSummary": wait_summary,
                "canPause": False,
                "canClearDegraded": is_degraded,
            }
            bootstrap_entries.append(((tdesc.default_order, reg_idx, tdesc.task_id), item))
        else:
            cfg_p = cfg_priorities.get(tdesc.task_id)
            cfg_tier = (
                cfg_p.configured_tier
                if cfg_p is not None
                else (tdesc.default_tier or PriorityTier.P3)
            )
            intra_order = cfg_p.intra_tier_order if cfg_p is not None else (1, tdesc.default_order, 0)
            item = {
                "taskId": tdesc.task_id,
                "groupId": tdesc.priority_group or tdesc.task_id,
                "displayName": tdesc.display_name,
                "state": state,
                "reason": reason,
                "configuredTier": cfg_tier.value,
                "effectiveTier": cfg_tier.value,
                "inheritedFrom": None,
                "waitSummary": wait_summary,
                "wakeAtMs": wake_at_ms,
                "canPause": True,
                "canClearDegraded": is_degraded,
            }
            schedulable_entries.append(((cfg_tier.rank, 0, 1, intra_order, reg_idx, tdesc.task_id), item))

    schedulable_entries.sort(key=lambda pair: pair[0])
    bootstrap_entries.sort(key=lambda pair: pair[0])

    return {
        "queueState": queue_state,
        "runningTaskId": running_task_id if running_display_name is not None else None,
        "runningDisplayName": running_display_name,
        "ledgerFreshness": ledger_freshness,
        "nextWakeAtMs": next_wake_at_ms,
        "nextWakeKind": next_wake_kind,
        "tasks": [item for _, item in schedulable_entries],
        "bootstrapTasks": [item for _, item in bootstrap_entries],
    }


__all__ = [
    "CANONICAL_TASK_REGISTRY",
    "DEFAULT_RESIDENT_DAILY_LIMIT",
    "apply_paused_target_mutation",
    "build_canonical_task_registry",
    "build_static_scheduler_snapshot",
    "evaluate_canonical_task_eligibility",
    "is_canonical_task_enabled",
    "resolve_clear_degradation_target",
    "resolve_effective_task_registry",
    "resolve_pause_target",
]
