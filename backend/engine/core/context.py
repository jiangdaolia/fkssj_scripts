"""真实执行引擎单一核心运行上下文 `ExecutionContext`（别名 `CycleContext` / `TaskExecutionContext`）与按 `module_id` 隔离的台账/冷却读写代理（ADR-0009 / ADR-0014 / ADR-0040）。

已彻底退役历史双轨上下文包装与 `as_legacy_cycle_context()` 双写同步：
- `ExecutionContext`（`CycleContext is TaskExecutionContext is ExecutionContext`）为全仓唯一运行上下文；
- 调度内核不再持有任何具体玩法专属调优字段或业务服务字段，全部迁入命名空间化 `module_params` / `module_services` 扩展槽；
- 所有玩法模块统一通过 `ExecutionContext`、`outputs`、`SharedResourceLedger` 与 `FactStore` 协作。
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from backend.engine.core.contracts import EligibilityView
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.time_window import format_shanghai_day
from backend.engine.protocol import EngineSink
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG, RecipeNode
from backend.engine.safety_runtime import (
    EpochDegradationRegistry,
    EpochMaterialCapCache,
    SafetyRuntime,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import PlatformPorts

# 单任务一键直接启动上下文标志键（仅在手动单跑目标任务及其前置建账期间置 True）
SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY: str = "_scheduler_manual_trigger"


@dataclass(frozen=True)
class ExecutionTuningConfig:
    """不可变通用任务执行调优参数（玩法专属调优参数一律存放于命名空间化 `module_params`）。"""

    post_click_settle_s: float = 0.20
    module_params: Mapping[str, Any] = field(default_factory=dict)

    def get_param(self, key: str, default: Any = None) -> Any:
        clean = str(key or "").strip()
        if not clean:
            return default
        return self.module_params.get(clean, default)


class ModuleStateProxy:
    """绑定单个 `module_id` 命名空间的每日状态（`module_states_json`）与跨轮冷却（`cooldowns_json`）读写代理。"""

    def __init__(self, ctx: ExecutionContext, module_id: str) -> None:
        self._ctx = ctx
        self._module_id = str(module_id or "").strip()
        if not self._module_id:
            raise ValueError("module_id 不能为空")

    @property
    def module_id(self) -> str:
        return self._module_id

    def get_daily_state(self) -> dict[str, Any]:
        return self._ctx.get_module_daily_state(self._module_id)

    async def update_daily_state(
        self,
        patch: Mapping[str, Any],
        *,
        replace: bool = False,
    ) -> dict[str, Any]:
        return await self._ctx.update_module_daily_state(
            self._module_id,
            patch,
            replace=replace,
        )

    def get_cooldowns(self) -> dict[str, int]:
        return self._ctx.get_module_cooldowns(self._module_id)

    async def update_cooldowns(
        self,
        patch: Mapping[str, int | None],
        *,
        replace: bool = False,
    ) -> dict[str, int]:
        return await self._ctx.update_module_cooldowns(
            self._module_id,
            patch,
            replace=replace,
        )

    def is_cooldown_ready(
        self,
        key: str = "nextDueAt",
        *,
        now_ms: int | None = None,
    ) -> tuple[bool, int | None]:
        cur_ms = self._ctx.now_ms() if now_ms is None else int(now_ms)
        due_at = self.get_cooldowns().get(key)
        if due_at is None or cur_ms >= int(due_at):
            return True, due_at
        return False, int(due_at)


def _derive_effective_instant_items(
    *,
    daily_ledger: Mapping[str, Any] | None,
    fact_store: Any,
    ledger: Any,
) -> frozenset[str]:
    """从 `FactStore`、`SharedResourceLedger` 与当日持久化台账统一派生当前有效秒产物品集合。"""
    items: set[str] = set()
    if isinstance(daily_ledger, Mapping):
        for x in daily_ledger.get("observedInstantItems") or ():
            clean = str(x or "").strip()
            if clean:
                items.add(clean)
    if ledger is not None:
        raw_ledger_items = getattr(ledger, "effective_instant_items", None)
        if raw_ledger_items is None:
            raw_ledger_items = getattr(ledger, "_effective_instant_items", None)
        if raw_ledger_items:
            for x in raw_ledger_items:
                clean = str(x or "").strip()
                if clean:
                    items.add(clean)
    if fact_store is not None and hasattr(fact_store, "snapshot_records"):
        for rec in fact_store.snapshot_records().values():
            val = getattr(rec, "value", None)
            if val is None:
                continue
            cal_eff = getattr(val, "effective_instant_items", None)
            if cal_eff is not None:
                for x in cal_eff:
                    clean = str(x or "").strip()
                    if clean:
                        items.add(clean)
            elif isinstance(val, Mapping):
                for key in (
                    "predicted_instant_items",
                    "observed_instant_items",
                    "predictedInstantItems",
                    "observedInstantItems",
                ):
                    for x in val.get(key) or ():
                        clean = str(x or "").strip()
                        if clean:
                            items.add(clean)
    return frozenset(items)


@dataclass
class ExecutionContext:
    """单一核心运行上下文：承载六端口、安全护栏、配置投影、双通道账本、命名空间扩展槽与调度钩子。

    `CycleContext` 与 `TaskExecutionContext` 均为本类的同义别名，彻底消除双轨上下文投影与双写同步。
    """

    account_id: int
    epoch: str
    day_key: str
    desired_config: Mapping[str, Any] = field(default_factory=dict)
    projection: SchedulingProjection | None = None
    sink: EngineSink | None = None
    ports: PlatformPorts | None = None
    safety: SafetyRuntime | None = None
    config_revision: int = 1
    projection_version: int = 1
    run_status: str = "running"
    window_title: str = ""
    recipes: Mapping[str, RecipeNode] = field(default_factory=lambda: DEFAULT_RECIPE_CATALOG)
    tuning: ExecutionTuningConfig = field(default_factory=ExecutionTuningConfig)
    rng: random.Random = field(default_factory=lambda: random.Random(20261214))
    clock_fn: Callable[[], int] | None = None
    now_ms_override: int | None = None

    # 持久化快照缓存（周期启动与检查点前自动同步）
    daily_ledger: dict[str, Any] = field(default_factory=dict)
    runtime_state: dict[str, Any] = field(default_factory=dict)
    pending_redeem_codes: tuple[dict[str, Any], ...] = ()
    standalone_degradation: EpochDegradationRegistry | None = None
    standalone_material_cap_cache: EpochMaterialCapCache | None = None
    registered_module_ids: frozenset[str] = field(default_factory=frozenset)

    # 通用命名空间输出槽、扩展参数/服务槽、跳过原因与会话级唤醒信息
    outputs: dict[str, Any] = field(default_factory=dict)
    module_params: dict[str, Any] = field(default_factory=dict)
    module_services: dict[str, Any] = field(default_factory=dict)
    skipped_modules: dict[str, str] = field(default_factory=dict)
    executed_modules: list[str] = field(default_factory=list)
    executed_tasks: list[str] = field(default_factory=list)
    completed_cycles: int = 0
    last_cooldown_tier: str = ""
    next_wake_min_at: int | None = None
    next_wake_max_at: int | None = None
    next_wake_at: int | None = None
    last_checkpoint: str = "init"

    # 扁平化单核调度双通道账本与协作软抢占钩子
    current_task_id: str | None = None
    active_panel_peers: tuple[str, ...] = ()
    ledger: Any = None
    demand_table: ModuleDemandTable | None = None
    fact_store: Any = None
    state_proxy: ModuleStateProxy | None = None
    dry_run: bool = False
    last_clean_hud_frame: Any = None
    _preempt_check_fn: Callable[[], bool] | None = field(default=None, repr=False)
    _dwell_start_fn: Callable[[int | None], None] | None = field(default=None, repr=False)
    _resume_ctx_fn: Callable[[str | None], dict[str, Any]] | None = field(
        default=None, repr=False
    )

    @property
    def post_click_settle_s(self) -> float:
        return float(self.tuning.post_click_settle_s)

    @post_click_settle_s.setter
    def post_click_settle_s(self, value: float) -> None:
        self.tuning = ExecutionTuningConfig(
            post_click_settle_s=float(value),
            module_params=dict(self.tuning.module_params),
        )

    @property
    def module_outputs(self) -> dict[str, Any]:
        return self.outputs

    @module_outputs.setter
    def module_outputs(self, value: dict[str, Any]) -> None:
        self.outputs = value

    @classmethod
    def for_snapshot(
        cls,
        *,
        account_id: int,
        epoch: str,
        desired_config: Mapping[str, Any],
        projection: SchedulingProjection,
        sink: EngineSink,
        now_ms: int | None = None,
        config_revision: int = 1,
        projection_version: int = 1,
        run_status: str = "running",
        window_title: str = "",
        ports: PlatformPorts | None = None,
        safety: SafetyRuntime | None = None,
        degradation: EpochDegradationRegistry | None = None,
        daily_ledger: Mapping[str, Any] | None = None,
        runtime_state: Mapping[str, Any] | None = None,
        pending_redeem_codes: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
        completed_cycles: int = 0,
        last_cooldown_tier: str = "",
        next_wake_min_at: int | None = None,
        next_wake_max_at: int | None = None,
        next_wake_at: int | None = None,
        registered_module_ids: Iterable[str] = (),
        clock_fn: Callable[[], int] | None = None,
        ledger: Any = None,
        demand_table: ModuleDemandTable | None = None,
        fact_store: Any = None,
        tuning: ExecutionTuningConfig | None = None,
        module_params: Mapping[str, Any] | None = None,
        module_services: Mapping[str, Any] | None = None,
    ) -> ExecutionContext:
        ts = (
            int(now_ms)
            if now_ms is not None
            else (ports.clock.now_ms() if ports is not None else int(time.time() * 1000))
        )
        day_key = format_shanghai_day(ts)
        resolved_daily = (
            dict(daily_ledger)
            if daily_ledger is not None
            else sink.store.get_real_engine_daily_ledger(account_id, day_key=day_key, now_ms=ts)
        )
        resolved_runtime = (
            dict(runtime_state)
            if runtime_state is not None
            else sink.store.get_real_engine_runtime_state(account_id)
        )
        return cls(
            account_id=int(account_id),
            epoch=str(epoch),
            day_key=day_key,
            desired_config=copy.deepcopy(dict(desired_config)),
            projection=projection,
            sink=sink,
            ports=ports,
            safety=safety,
            config_revision=int(config_revision),
            projection_version=int(projection_version),
            run_status=str(run_status),
            window_title=str(window_title),
            tuning=tuning if tuning is not None else ExecutionTuningConfig(),
            clock_fn=clock_fn,
            now_ms_override=ts if (ports is None and clock_fn is None) else None,
            daily_ledger=resolved_daily,
            runtime_state=resolved_runtime,
            pending_redeem_codes=tuple(dict(c) for c in pending_redeem_codes),
            standalone_degradation=degradation if safety is None else None,
            registered_module_ids=frozenset(
                str(m).strip() for m in registered_module_ids if str(m).strip()
            ),
            completed_cycles=int(completed_cycles),
            last_cooldown_tier=str(last_cooldown_tier),
            next_wake_min_at=next_wake_min_at,
            next_wake_max_at=next_wake_max_at,
            next_wake_at=next_wake_at,
            ledger=ledger,
            demand_table=demand_table,
            fact_store=fact_store,
            module_params=dict(module_params or {}),
            module_services={
                str(k).strip(): v
                for k, v in (module_services or {}).items()
                if str(k).strip() and v is not None
            },
        )

    @classmethod
    def standalone(
        cls,
        *,
        account_id: int = 1,
        epoch: str = "standalone",
        desired_config: Mapping[str, Any] | None = None,
        projection: SchedulingProjection | None = None,
        sink: EngineSink | None = None,
        ports: PlatformPorts | None = None,
        safety: SafetyRuntime | None = None,
        fact_store: Any = None,
        ledger: Any = None,
        demand_table: ModuleDemandTable | None = None,
        tuning: ExecutionTuningConfig | None = None,
        daily_ledger: Mapping[str, Any] | None = None,
        runtime_state: Mapping[str, Any] | None = None,
        pending_redeem_codes: Iterable[Mapping[str, Any]] = (),
        now_ms: int | None = None,
        clock_fn: Callable[[], int] | None = None,
        module_id: str | None = None,
        window_title: str = "",
        dry_run: bool = False,
        module_params: Mapping[str, Any] | None = None,
        module_services: Mapping[str, Any] | None = None,
    ) -> ExecutionContext:
        """独立轻量构造运行上下文（供单测与 StandaloneTaskRunner 使用）。"""
        ts = (
            int(now_ms)
            if now_ms is not None
            else (
                int(clock_fn())
                if clock_fn is not None
                else (
                    int(ports.clock.now_ms())
                    if ports is not None
                    else int(time.time() * 1000)
                )
            )
        )
        day_key = format_shanghai_day(ts)
        ctx = cls(
            account_id=int(account_id),
            epoch=str(epoch or "standalone"),
            day_key=day_key,
            desired_config=copy.deepcopy(dict(desired_config or {})),
            projection=projection,
            sink=sink,
            ports=ports,
            safety=safety,
            tuning=tuning if tuning is not None else ExecutionTuningConfig(),
            clock_fn=clock_fn,
            now_ms_override=(
                int(now_ms)
                if (now_ms is not None and ports is None and clock_fn is None)
                else None
            ),
            fact_store=fact_store,
            ledger=ledger,
            demand_table=demand_table,
            daily_ledger=dict(daily_ledger or {}),
            runtime_state=dict(runtime_state or {}),
            pending_redeem_codes=tuple(dict(c) for c in pending_redeem_codes),
            window_title=str(window_title or ""),
            dry_run=bool(dry_run),
            module_params=dict(module_params or {}),
            module_services={
                str(k).strip(): v
                for k, v in (module_services or {}).items()
                if str(k).strip() and v is not None
            },
        )
        if module_id:
            ctx.state_proxy = ctx.for_module(module_id)
        return ctx

    @classmethod
    def from_cycle_context(
        cls,
        cycle_ctx: ExecutionContext,
        *,
        module_id: str | None = None,
    ) -> ExecutionContext:
        """单上下文收敛直通：直接绑定 `state_proxy` 并返回同一上下文实例（零拷贝、零双写）。"""
        if module_id:
            cycle_ctx.state_proxy = cycle_ctx.for_module(module_id)
        return cycle_ctx

    def to_task_context(self, *, module_id: str | None = None) -> ExecutionContext:
        """单上下文收敛直通：按需绑定 `state_proxy` 并返回 `self` 本身（零拷贝、零双写）。"""
        if module_id:
            self.state_proxy = self.for_module(module_id)
        return self

    def now_ms(self) -> int:
        if self.now_ms_override is not None:
            return int(self.now_ms_override)
        if self.clock_fn is not None:
            return int(self.clock_fn())
        if self.ports is not None:
            return int(self.ports.clock.now_ms())
        return int(time.time() * 1000)

    @property
    def degradation(self) -> EpochDegradationRegistry:
        if self.safety is not None:
            return self.safety.degradation
        if self.standalone_degradation is None:
            self.standalone_degradation = EpochDegradationRegistry(self.epoch)
        return self.standalone_degradation

    @property
    def material_cap_cache(self) -> EpochMaterialCapCache:
        if self.safety is not None:
            self.safety.material_cap_cache.ensure_epoch(self.epoch)
            return self.safety.material_cap_cache
        if self.standalone_material_cap_cache is None:
            self.standalone_material_cap_cache = EpochMaterialCapCache(self.epoch)
        self.standalone_material_cap_cache.ensure_epoch(self.epoch)
        return self.standalone_material_cap_cache

    @property
    def projection_summary(self) -> dict[str, Any]:
        if self.projection is None:
            return {}
        return self.projection.to_summary_dict()

    @property
    def effective_demand_priority(self) -> tuple[str, ...]:
        if self.projection is None:
            return ()
        return self.projection.factory.active_demand_priority

    @property
    def effective_instant_items(self) -> frozenset[str]:
        return _derive_effective_instant_items(
            daily_ledger=self.daily_ledger,
            fact_store=self.fact_store,
            ledger=self.ledger,
        )

    def get_config_slice(self, *keys: str, default: Any = None) -> Any:
        """按层级路径只读读取角色期望配置切片（返回深拷贝防止意外原地修改）。"""
        cur: Any = self.desired_config
        for key in keys:
            if not isinstance(cur, Mapping) or key not in cur:
                return default
            cur = cur[key]
        return copy.deepcopy(cur)

    def for_module(self, module_id: str) -> ModuleStateProxy:
        return ModuleStateProxy(self, module_id)

    # ------------------------------------------------------------------
    # Namespaced Module Params & Session Services Extension Slots
    # ------------------------------------------------------------------

    def get_module_param(self, key: str, default: Any = None) -> Any:
        """按命名空间键读取玩法专属调优参数（优先上下文覆写，其次 `tuning.module_params`）。"""
        clean = str(key or "").strip()
        if not clean:
            return default
        if clean in self.module_params:
            return self.module_params[clean]
        if clean in self.tuning.module_params:
            return self.tuning.module_params[clean]
        return default

    def set_module_param(self, key: str, value: Any) -> None:
        clean = str(key or "").strip()
        if clean:
            self.module_params[clean] = value

    def update_module_params(self, params: Mapping[str, Any] | None) -> None:
        if not params:
            return
        for key, value in params.items():
            clean = str(key or "").strip()
            if clean:
                self.module_params[clean] = value

    def get_module_service(self, key: str, default: Any = None) -> Any:
        """按命名空间键读取玩法专属会话服务句柄。"""
        clean = str(key or "").strip()
        if not clean:
            return default
        return self.module_services.get(clean, default)

    def set_module_service(self, key: str, service: Any) -> None:
        clean = str(key or "").strip()
        if not clean:
            return
        if service is None:
            self.module_services.pop(clean, None)
        else:
            self.module_services[clean] = service

    async def hydrate_persisted_state(self) -> None:
        """从 EngineSink 同步当前自然日台账、跨轮运行态与待核销兑换码。"""
        if self.sink is None:
            return
        ts = self.now_ms()
        self.day_key = format_shanghai_day(ts)
        self.daily_ledger = await self.sink.get_daily_ledger(
            self.account_id, day_key=self.day_key, now_ms=ts
        )
        self.runtime_state = await self.sink.get_runtime_state(self.account_id)
        pending = await self.sink.list_pending_redeem_codes(
            self.account_id,
            include_failed=True,
        )
        self.pending_redeem_codes = tuple(dict(c) for c in pending)

    def refresh_snapshot_view(
        self,
        *,
        now_ms: int,
        run_status: str,
        config_revision: int,
        projection_version: int,
        desired_config: Mapping[str, Any],
        projection: SchedulingProjection,
        window_title: str,
        daily_ledger: Mapping[str, Any],
        runtime_state: Mapping[str, Any],
        pending_redeem_codes: tuple[dict[str, Any], ...] | list[dict[str, Any]],
        completed_cycles: int,
        last_cooldown_tier: str,
        next_wake_min_at: int | None,
        next_wake_max_at: int | None,
        next_wake_at: int | None,
        registered_module_ids: Iterable[str] | None = None,
        module_services: Mapping[str, Any] | None = None,
    ) -> None:
        self.now_ms_override = (
            int(now_ms) if (self.ports is None and self.clock_fn is None) else None
        )
        self.day_key = format_shanghai_day(int(now_ms))
        self.run_status = str(run_status)
        self.config_revision = int(config_revision)
        self.projection_version = int(projection_version)
        self.desired_config = copy.deepcopy(dict(desired_config))
        self.projection = projection
        self.window_title = str(window_title)
        self.daily_ledger = dict(daily_ledger)
        self.runtime_state = dict(runtime_state)
        self.pending_redeem_codes = tuple(dict(c) for c in pending_redeem_codes)
        if registered_module_ids is not None:
            self.registered_module_ids = frozenset(
                str(m).strip() for m in registered_module_ids if str(m).strip()
            )
        self.completed_cycles = int(completed_cycles)
        self.last_cooldown_tier = str(last_cooldown_tier)
        self.next_wake_min_at = next_wake_min_at
        self.next_wake_max_at = next_wake_max_at
        self.next_wake_at = next_wake_at
        if module_services:
            for k, v in module_services.items():
                if v is not None:
                    self.set_module_service(k, v)

    # ------------------------------------------------------------------
    # Module-Isolated Daily State & Cross-Cycle Cooldowns
    # ------------------------------------------------------------------

    def get_module_daily_state(self, module_id: str) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
        if self.sink is not None and getattr(self.sink, "store", None) is not None:
            ts = self.now_ms()
            cur_day = format_shanghai_day(ts)
            state = self.sink.store.get_module_daily_state(
                self.account_id,
                clean_id,
                day_key=cur_day,
                now_ms=ts,
            )
            mod_states = dict(self.daily_ledger.get("moduleStates") or {})
            mod_states[clean_id] = copy.deepcopy(state)
            self.daily_ledger["moduleStates"] = mod_states
            return state
        mod_states = self.daily_ledger.get("moduleStates")
        if isinstance(mod_states, Mapping) and isinstance(mod_states.get(clean_id), Mapping):
            return copy.deepcopy(dict(mod_states[clean_id]))
        return {}

    async def update_module_daily_state(
        self,
        module_id: str,
        patch: Mapping[str, Any],
        *,
        replace: bool = False,
    ) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
        if self.sink is not None:
            ts = self.now_ms()
            cur_day = format_shanghai_day(ts)
            updated = await self.sink.update_module_daily_state(
                self.account_id,
                clean_id,
                patch,
                day_key=cur_day,
                now_ms=ts,
                replace=replace,
            )
            self.day_key = cur_day
            self.daily_ledger = await self.sink.get_daily_ledger(
                self.account_id, day_key=cur_day, now_ms=ts
            )
            return updated
        mod_states = dict(self.daily_ledger.get("moduleStates") or {})
        base = {} if replace else dict(mod_states.get(clean_id) or {})
        base.update(copy.deepcopy(dict(patch)))
        mod_states[clean_id] = base
        self.daily_ledger["moduleStates"] = mod_states
        return copy.deepcopy(base)

    def get_module_cooldowns(self, module_id: str) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        if self.sink is not None and getattr(self.sink, "store", None) is not None:
            return self.sink.store.get_module_cooldowns(self.account_id, clean_id)
        raw_cds = self.runtime_state.get("moduleCooldowns")
        if isinstance(raw_cds, Mapping) and isinstance(raw_cds.get(clean_id), Mapping):
            return {str(k): int(v) for k, v in raw_cds[clean_id].items() if v is not None}
        return {}

    async def update_module_cooldowns(
        self,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        replace: bool = False,
    ) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        if self.sink is not None:
            ts = self.now_ms()
            updated = await self.sink.update_module_cooldowns(
                self.account_id,
                clean_id,
                patch,
                now_ms=ts,
                replace=replace,
            )
            self.runtime_state = await self.sink.get_runtime_state(self.account_id)
            return updated
        raw_cds = dict(self.runtime_state.get("moduleCooldowns") or {})
        base = {} if replace else dict(raw_cds.get(clean_id) or {})
        for k, v in patch.items():
            if v is None:
                base.pop(str(k), None)
            else:
                base[str(k)] = int(v)
        raw_cds[clean_id] = base
        self.runtime_state["moduleCooldowns"] = raw_cds
        return dict(base)

    # ------------------------------------------------------------------
    # Module Execution, Skip Reasons & Outputs
    # ------------------------------------------------------------------

    def set_output(self, key: str, value: Any) -> None:
        self.outputs[str(key).strip()] = value

    def get_output(self, key: str, default: Any = None) -> Any:
        return self.outputs.get(str(key).strip(), default)

    def set_module_output(self, module_id: str, output: Any) -> None:
        self.set_output(module_id, output)

    def get_module_output(self, module_id: str, default: Any = None) -> Any:
        return self.get_output(module_id, default)

    @property
    def is_manual_trigger(self) -> bool:
        """当前任务是否由控制台活跃调度队列一键直接启动触发（仅对本次执行生效）。"""
        return bool(self.get_output(SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY, False))

    def record_module_skipped(
        self,
        module_id: str,
        reason: str,
    ) -> None:
        clean_id = str(module_id or "").strip()
        clean_reason = str(reason or "条件未满足，本轮跳过").strip()
        self.skipped_modules[clean_id] = clean_reason

    def clear_module_skipped(self, module_id: str) -> None:
        self.skipped_modules.pop(str(module_id).strip(), None)

    # ------------------------------------------------------------------
    # Flat Task Scheduler Checkpoint & Live Ledger Truth Hooks
    # ------------------------------------------------------------------

    def bind_task_execution_hooks(
        self,
        *,
        task_id: str | None,
        preempt_check_fn: Callable[[], bool] | None = None,
        dwell_start_fn: Callable[[int | None], None] | None = None,
        resume_ctx_fn: Callable[[str | None], dict[str, Any]] | None = None,
    ) -> None:
        self.current_task_id = task_id
        self._preempt_check_fn = preempt_check_fn
        self._dwell_start_fn = dwell_start_fn
        self._resume_ctx_fn = resume_ctx_fn

    def should_preempt(self) -> bool:
        """内层协作软抢占查询（仅在模块安全检查点调用，与外层 SafetyRuntime.check_interrupt 严格分离）。"""
        if self._preempt_check_fn is None:
            return False
        return bool(self._preempt_check_fn())

    def mark_dwell_started(self, *, now_ms: int | None = None) -> None:
        """长耗时子场景完成进场开启「自动」后打点最小驻留防抖窗起点。"""
        if self._dwell_start_fn is not None:
            self._dwell_start_fn(now_ms)

    def get_task_resume_context(self, task_id: str | None = None) -> dict[str, Any]:
        """读取被抢占任务返回 ready(preempted=True) 时暂存的业务续跑上下文拷贝。"""
        if self._resume_ctx_fn is None:
            return {}
        return self._resume_ctx_fn(task_id or self.current_task_id)

    def observe_live_stock(self, item: str, owned_qty: int) -> bool:
        """实机界面 OCR 读到最新库存 owned 时覆写真值并触发共享账本重算。"""
        clean_item = str(item or "").strip()
        if not clean_item:
            return False
        new_qty = max(0, int(owned_qty))
        if self.ledger is not None and hasattr(self.ledger, "observe_live_stock"):
            return bool(self.ledger.observe_live_stock(clean_item, new_qty))
        return False

    def to_eligibility_view(self) -> EligibilityView:
        return EligibilityView.from_context(self)


_raw_execution_context_init = ExecutionContext.__init__


def _execution_context_init(
    self: ExecutionContext,
    *args: Any,
    post_click_settle_s: float | None = None,
    module_outputs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> None:
    _raw_execution_context_init(self, *args, **kwargs)
    if post_click_settle_s is not None:
        self.post_click_settle_s = float(post_click_settle_s)
    if module_outputs is not None:
        self.outputs = module_outputs


ExecutionContext.__init__ = _execution_context_init  # type: ignore[method-assign]

CycleContext = ExecutionContext
TaskExecutionContext = ExecutionContext

__all__ = [
    "CycleContext",
    "ExecutionContext",
    "ExecutionTuningConfig",
    "ModuleStateProxy",
    "SCHEDULER_MANUAL_TRIGGER_OUTPUT_KEY",
    "TaskExecutionContext",
]
