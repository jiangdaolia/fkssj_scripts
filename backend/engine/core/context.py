"""真实执行引擎单轮共享黑板 `CycleContext` 与按 `module_id` 隔离的台账/冷却读写代理（ADR-0009）。"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from backend.engine.core.contracts import (
    StageEventContribution,
    StageSlot,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    CollectorSnapshot,
    FacilityBubbleResult,
    FactoryBuildingSnapshot,
    FactoryPass2BuildingResult,
    FarmHarvestSnapshot,
    FarmReplantResult,
    FixedReductionCalibration,
    FloaterScanResult,
    GatherSceneRun,
    TopBarObservation,
)
from backend.engine.protocol import EngineSink
from backend.engine.recipe_dag import (
    DEFAULT_RECIPE_CATALOG,
    NON_RESERVATION_DEMAND_SOURCES,
    CropNetGap,
    RecipeNode,
    TopologicalGapPlan,
    compute_topological_net_gaps,
)
from backend.engine.safety_runtime import (
    EpochDegradationRegistry,
    EpochMaterialCapCache,
    SafetyRuntime,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import PlatformPorts


class ModuleStateProxy:
    """绑定单个 `module_id` 命名空间的每日状态（`module_states_json`）与跨轮冷却（`cooldowns_json`）读写代理。"""

    def __init__(self, ctx: CycleContext, module_id: str) -> None:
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


@dataclass
class CycleContext:
    """单轮巡检共享黑板：统一承载六端口、安全护栏、配置切片、经济账本、局部降级与命名空间台账代理。"""

    account_id: int
    epoch: str
    day_key: str
    desired_config: Mapping[str, Any]
    projection: SchedulingProjection
    sink: EngineSink
    ports: PlatformPorts | None = None
    safety: SafetyRuntime | None = None
    config_revision: int = 1
    projection_version: int = 1
    run_status: str = "running"
    window_title: str = ""
    recipes: Mapping[str, RecipeNode] = field(default_factory=lambda: DEFAULT_RECIPE_CATALOG)
    rng: random.Random = field(default_factory=lambda: random.Random(20261214))
    clock_fn: Callable[[], int] | None = None
    now_ms_override: int | None = None

    # 调度执行参数
    post_click_settle_s: float = 0.20
    ship_depart_settle_s: float = 2.0
    floater_scan_frames: int = 12
    verify_hud_on_gather_return: bool = True
    gather_poll_interval_s: float = 60.0
    gather_max_dwell_s: float = 300.0
    factory_loop_direction: str = "prev"

    # 持久化快照缓存（周期启动与检查点前自动同步）
    daily_ledger: dict[str, Any] = field(default_factory=dict)
    runtime_state: dict[str, Any] = field(default_factory=dict)
    pending_redeem_codes: tuple[dict[str, Any], ...] = ()
    standalone_degradation: EpochDegradationRegistry | None = None
    standalone_material_cap_cache: EpochMaterialCapCache | None = None

    # 阶段 0 & 1：校准与收货建账共享观测
    top_bar: TopBarObservation | None = None
    calibration: FixedReductionCalibration | None = None
    predicted_instant_items: set[str] = field(default_factory=set)
    observed_instant_items: set[str] = field(default_factory=set)
    farm_harvest: FarmHarvestSnapshot | None = None
    factories: dict[str, FactoryBuildingSnapshot] = field(default_factory=dict)
    visited_buildings: tuple[str, ...] = ()
    collector: CollectorSnapshot | None = None
    stock: dict[str, int] = field(default_factory=dict)
    in_progress: dict[str, int] = field(default_factory=dict)
    free_slots_by_building: dict[str, int] = field(default_factory=dict)

    # 阶段 2：跨优先级需求履约、库存预留与四层 DAG 拓扑净缺口账本
    free_inventory: dict[str, int] = field(default_factory=dict)
    fulfillment_ledger_initialized: bool = False
    reservations_by_source: dict[str, dict[str, int]] = field(default_factory=dict)
    reserved_inventory: dict[str, int] = field(default_factory=dict)
    consumed_inventory_by_source: dict[str, dict[str, int]] = field(default_factory=dict)
    shortages_for_dag: dict[str, dict[str, int]] = field(default_factory=dict)
    skipped_demand_sources: dict[str, str] = field(default_factory=dict)
    guild_orders_completed_today_hint: int | None = None
    guild_has_recommended_city_hint: bool = True
    guild_allow_non_recommended_fallback_hint: bool | None = None
    gap_plan: TopologicalGapPlan | None = None
    instant_craft_gaps: dict[str, int] = field(default_factory=dict)
    instant_craft_gaps_by_building: dict[str, dict[str, int]] = field(default_factory=dict)
    long_craft_gaps: dict[str, int] = field(default_factory=dict)
    long_craft_gaps_by_building: dict[str, dict[str, int]] = field(default_factory=dict)
    farm_crop_gaps: dict[str, CropNetGap] = field(default_factory=dict)
    gatherable_net_gaps: dict[str, int] = field(default_factory=dict)
    restricted_raw_needs: dict[str, int] = field(default_factory=dict)

    # 阶段 3、4、5、6：采集、补种/二趟排产、轻量回溯与外围低频结果槽
    material_statuses: dict[str, BasicMaterialStatus] = field(default_factory=dict)
    material_statuses_sampled: bool = False
    gather_scene_runs: tuple[GatherSceneRun, ...] = ()
    gather_scenes_entered: tuple[str, ...] = ()
    gained_materials: dict[str, int] = field(default_factory=dict)
    all_raw_full: bool = False
    farm_replant: FarmReplantResult | None = None
    factory_pass2_buildings: dict[str, FactoryPass2BuildingResult] = field(default_factory=dict)
    pass2_short_circuited: bool = False
    instant_crafted_totals: dict[str, int] = field(default_factory=dict)
    long_queued_totals: dict[str, int] = field(default_factory=dict)
    pending_unmet_gaps: dict[str, int] = field(default_factory=dict)
    backtrack_triggered: bool = False
    backtrack_results: dict[str, Any] = field(default_factory=dict)
    floater_result: FloaterScanResult | None = None
    facility_bubbles: FacilityBubbleResult | None = None
    registered_module_ids: frozenset[str] = field(default_factory=frozenset)

    # 通用模块执行记录、跳过原因、阶段事件与会话级唤醒信息
    module_outputs: dict[str, Any] = field(default_factory=dict)
    skipped_modules: dict[str, str] = field(default_factory=dict)
    skipped_modules_by_stage: dict[tuple[StageSlot, str], str] = field(default_factory=dict)
    executed_modules: list[str] = field(default_factory=list)
    executed_stage_modules: list[tuple[StageSlot, str]] = field(default_factory=list)
    stage_events: dict[StageSlot, list[StageEventContribution]] = field(default_factory=dict)
    explicit_busy_work: bool = False
    completed_cycles: int = 0
    last_cooldown_tier: str = ""
    next_wake_min_at: int | None = None
    next_wake_max_at: int | None = None
    next_wake_at: int | None = None
    last_checkpoint: str = "init"

    # 扁平化单核调度运行时钩子（与 SafetyRuntime 外层硬中断双通道隔离）
    current_task_id: str | None = None
    ledger: Any = None
    _preempt_check_fn: Callable[[], bool] | None = field(default=None, repr=False)
    _dwell_start_fn: Callable[[int | None], None] | None = field(default=None, repr=False)
    _resume_ctx_fn: Callable[[str | None], dict[str, Any]] | None = field(
        default=None, repr=False
    )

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
    ) -> CycleContext:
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
        )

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
        return self.projection.to_summary_dict()

    @property
    def effective_demand_priority(self) -> tuple[str, ...]:
        return self.projection.factory.active_demand_priority

    @property
    def effective_instant_items(self) -> frozenset[str]:
        cal_items = (
            self.calibration.effective_instant_items
            if self.calibration is not None
            else frozenset()
        )
        ledger_items = frozenset(
            str(x).strip()
            for x in (self.daily_ledger.get("observedInstantItems") or ())
            if str(x).strip()
        )
        return frozenset(
            self.predicted_instant_items
            | self.observed_instant_items
            | cal_items
            | ledger_items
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

    async def hydrate_persisted_state(self) -> None:
        """从 EngineSink 同步当前自然日台账、跨轮运行态与待核销兑换码。"""
        ts = self.now_ms()
        self.day_key = format_shanghai_day(ts)
        self.daily_ledger = await self.sink.get_daily_ledger(
            self.account_id, day_key=self.day_key, now_ms=ts
        )
        self.runtime_state = await self.sink.get_runtime_state(self.account_id)
        pending = await self.sink.list_pending_redeem_codes(self.account_id)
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

    # ------------------------------------------------------------------
    # Module-Isolated Daily State & Cross-Cycle Cooldowns
    # ------------------------------------------------------------------

    def get_module_daily_state(self, module_id: str) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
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

    async def update_module_daily_state(
        self,
        module_id: str,
        patch: Mapping[str, Any],
        *,
        replace: bool = False,
    ) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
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

    def get_module_cooldowns(self, module_id: str) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        return self.sink.store.get_module_cooldowns(self.account_id, clean_id)

    async def update_module_cooldowns(
        self,
        module_id: str,
        patch: Mapping[str, int | None],
        *,
        replace: bool = False,
    ) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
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

    # ------------------------------------------------------------------
    # Economy Reservation & Topological Net-Gap Coordination
    # ------------------------------------------------------------------

    def prepare_fulfillment_ledger(self) -> None:
        if not self.fulfillment_ledger_initialized:
            self.free_inventory = {
                str(k): max(0, int(v)) for k, v in self.stock.items()
            }
            self.skipped_demand_sources = dict(self.projection.dropped_demand_sources)
            self.fulfillment_ledger_initialized = True

    def available_free_stock(self, item: str, *, stock_threshold: int = 0) -> int:
        self.prepare_fulfillment_ledger()
        avail = self.free_inventory.get(str(item), 0)
        return max(0, avail - max(0, int(stock_threshold)))

    def reserve_inventory(self, source: str, item: str, qty: int) -> int:
        """为高优先级未完结需求源锁定当前自由库存额度，低优需求源不可动用。"""
        self.prepare_fulfillment_ledger()
        clean_src = str(source).strip()
        clean_item = str(item).strip()
        need = max(0, int(qty))
        if not clean_src or not clean_item or need <= 0:
            return 0
        avail = self.free_inventory.get(clean_item, 0)
        allocated = min(avail, need)
        if allocated > 0:
            self.free_inventory[clean_item] = avail - allocated
            src_map = self.reservations_by_source.setdefault(clean_src, {})
            src_map[clean_item] = src_map.get(clean_item, 0) + allocated
            self.reserved_inventory[clean_item] = (
                self.reserved_inventory.get(clean_item, 0) + allocated
            )
        return allocated

    def consume_free_inventory(
        self,
        source: str,
        item: str,
        qty: int,
        *,
        stock_threshold: int = 0,
    ) -> int:
        """从扣除高优库存预留后的自由库存中实际交付扣减物资（同步扣减 stock 与 free_inventory）。"""
        self.prepare_fulfillment_ledger()
        clean_src = str(source).strip()
        clean_item = str(item).strip()
        need = max(0, int(qty))
        if not clean_src or not clean_item or need <= 0:
            return 0
        avail = self.available_free_stock(clean_item, stock_threshold=stock_threshold)
        consumed = min(avail, need)
        if consumed > 0:
            self.free_inventory[clean_item] = max(
                0, self.free_inventory.get(clean_item, 0) - consumed
            )
            self.stock[clean_item] = max(0, self.stock.get(clean_item, 0) - consumed)
            src_map = self.consumed_inventory_by_source.setdefault(clean_src, {})
            src_map[clean_item] = src_map.get(clean_item, 0) + consumed
        return consumed

    def record_unmet_demands(self, source: str, demands: Mapping[str, int]) -> None:
        """登记某需求源在扣除已交付与已预留库存后的净短缺，供阶段 2 末尾四层 DAG 拆解。"""
        self.prepare_fulfillment_ledger()
        clean_src = str(source).strip()
        if not clean_src:
            return
        src_map = self.shortages_for_dag.setdefault(clean_src, {})
        for raw_item, raw_qty in demands.items():
            item = str(raw_item).strip()
            qty = max(0, int(raw_qty))
            if item and qty > 0:
                src_map[item] = src_map.get(item, 0) + qty

    def submit_gross_demands(
        self,
        source: str,
        demands: Mapping[str, int],
        *,
        establishes_reservation: bool | None = None,
        stock_threshold: int = 0,
        allow_decompose: bool = True,
    ) -> dict[str, int]:
        """声明式提交某活跃需求源的毛需求：自动分配自由库存（高优预留 vs 自由消费）并将净缺口记入 DAG 待拆解账本。"""
        self.prepare_fulfillment_ledger()
        clean_src = str(source).strip()
        if clean_src not in self.effective_demand_priority:
            self.skipped_demand_sources.setdefault(clean_src, "unimplemented")
            return {}

        if establishes_reservation is None:
            res_set = (
                frozenset(self.projection.reservation_demand_sources)
                if self.projection.reservation_demand_sources is not None
                else frozenset(
                    s
                    for s in self.effective_demand_priority
                    if s not in NON_RESERVATION_DEMAND_SOURCES
                )
            )
            should_reserve = clean_src in res_set
        else:
            should_reserve = bool(establishes_reservation)

        allocated_map: dict[str, int] = {}
        unmet_map: dict[str, int] = {}
        for raw_item, raw_qty in demands.items():
            item = str(raw_item).strip()
            qty = max(0, int(raw_qty))
            if not item or qty <= 0:
                continue
            if should_reserve:
                alloc = self.reserve_inventory(clean_src, item, qty)
            else:
                alloc = self.consume_free_inventory(
                    clean_src, item, qty, stock_threshold=stock_threshold
                )
            if alloc > 0:
                allocated_map[item] = alloc
            rem = qty - alloc
            if rem > 0 and allow_decompose:
                unmet_map[item] = rem

        if unmet_map:
            self.record_unmet_demands(clean_src, unmet_map)
        return allocated_map

    def finalize_fulfillment_and_compute_gaps(self) -> TopologicalGapPlan:
        """在阶段 2 全部消费履约模块完成后，统一运行四层配方 DAG 拓扑净缺口拆解并拆分秒产/长耗时缺口。"""
        self.prepare_fulfillment_ledger()
        inventory_for_dag = dict(self.free_inventory)
        for src_needs in self.shortages_for_dag.values():
            for top_item in src_needs:
                inventory_for_dag[top_item] = 0

        guild_done = (
            self.guild_orders_completed_today_hint
            if self.guild_orders_completed_today_hint is not None
            else int(self.daily_ledger.get("guildOrdersCompleted", 0))
        )
        plan = compute_topological_net_gaps(
            self.projection,
            demands_by_source=self.shortages_for_dag,
            inventory=inventory_for_dag,
            in_production=self.in_progress,
            guild_orders_completed_today=guild_done,
            guild_has_recommended_city=self.guild_has_recommended_city_hint,
            guild_allow_non_recommended_fallback=self.guild_allow_non_recommended_fallback_hint,
            recipes=self.recipes,
        )

        # 合并显式预留账本与 DAG 预留结果
        merged_res_by_src = {k: dict(v) for k, v in self.reservations_by_source.items()}
        for src, rmap in plan.reservations_by_source.items():
            target = merged_res_by_src.setdefault(src, {})
            for it, q in rmap.items():
                target[it] = target.get(it, 0) + q
        merged_total_res: dict[str, int] = {}
        for rmap in merged_res_by_src.values():
            for it, q in rmap.items():
                merged_total_res[it] = merged_total_res.get(it, 0) + q

        merged_skipped = dict(self.skipped_demand_sources)
        merged_skipped.update(plan.skipped_sources)

        merged_resident_consumed = dict(
            self.consumed_inventory_by_source.get("resident", {})
        )
        for it, q in plan.resident_consumed_inventory.items():
            merged_resident_consumed[it] = merged_resident_consumed.get(it, 0) + q

        final_plan = TopologicalGapPlan(
            evaluated_sources=plan.evaluated_sources,
            skipped_sources=merged_skipped,
            reservations_by_source=merged_res_by_src,
            total_reserved=merged_total_res,
            remaining_free_inventory=dict(plan.remaining_free_inventory),
            factory_net_gaps=dict(plan.factory_net_gaps),
            factory_gaps_by_building={
                b: dict(m) for b, m in plan.factory_gaps_by_building.items()
            },
            farm_crop_gaps=dict(plan.farm_crop_gaps),
            gatherable_net_gaps=dict(plan.gatherable_net_gaps),
            restricted_raw_needs=dict(plan.restricted_raw_needs),
            resident_consumed_inventory=merged_resident_consumed,
        )
        self.reservations_by_source = merged_res_by_src
        self.reserved_inventory = merged_total_res
        self.skipped_demand_sources = merged_skipped
        self.gap_plan = final_plan

        instant_set = self.effective_instant_items
        inst_gaps: dict[str, int] = {}
        inst_by_bldg: dict[str, dict[str, int]] = {}
        long_gaps: dict[str, int] = {}
        long_by_bldg: dict[str, dict[str, int]] = {}
        for bldg, bldg_gaps in final_plan.factory_gaps_by_building.items():
            for item_name, qty in bldg_gaps.items():
                if item_name in instant_set:
                    inst_gaps[item_name] = inst_gaps.get(item_name, 0) + qty
                    bmap = inst_by_bldg.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty
                else:
                    long_gaps[item_name] = long_gaps.get(item_name, 0) + qty
                    bmap = long_by_bldg.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty

        self.instant_craft_gaps = inst_gaps
        self.instant_craft_gaps_by_building = inst_by_bldg
        self.long_craft_gaps = long_gaps
        self.long_craft_gaps_by_building = long_by_bldg
        self.farm_crop_gaps = dict(final_plan.farm_crop_gaps)
        self.gatherable_net_gaps = dict(final_plan.gatherable_net_gaps)
        self.restricted_raw_needs = dict(final_plan.restricted_raw_needs)
        return final_plan

    # ------------------------------------------------------------------
    # Module Execution, Skip Reasons, Outputs & Stage Events
    # ------------------------------------------------------------------

    def set_module_output(self, module_id: str, output: Any) -> None:
        self.module_outputs[str(module_id).strip()] = output

    def get_module_output(self, module_id: str, default: Any = None) -> Any:
        return self.module_outputs.get(str(module_id).strip(), default)

    def record_module_skipped(
        self,
        module_id: str,
        reason: str,
        *,
        stage: StageSlot | None = None,
    ) -> None:
        clean_id = str(module_id).strip()
        clean_reason = str(reason or "条件未满足，本轮跳过").strip()
        self.skipped_modules[clean_id] = clean_reason
        if stage is not None:
            self.skipped_modules_by_stage[(stage, clean_id)] = clean_reason

    def clear_module_skipped(self, module_id: str) -> None:
        self.skipped_modules.pop(str(module_id).strip(), None)

    def record_stage_event(
        self,
        stage: StageSlot,
        event: StageEventContribution | Mapping[str, Any],
        *,
        default_priority: int = 100,
    ) -> None:
        if isinstance(event, StageEventContribution):
            contrib = event
        else:
            contrib = StageEventContribution(
                module=str(event.get("module") or "登录与连接"),
                title=str(event.get("title") or ""),
                desc=str(event.get("desc") or ""),
                status=str(event.get("status") or "success"),
                wait_reason=str(event.get("waitReason") or event.get("wait_reason") or ""),
                error_reason=str(event.get("errorReason") or event.get("error_reason") or ""),
                meta=dict(event.get("meta") or {}),
                priority=int(event.get("priority", default_priority)),
            )
        if not contrib.title and not contrib.desc:
            return
        self.stage_events.setdefault(stage, []).append(contrib)

    def mark_busy_work(self) -> None:
        self.explicit_busy_work = True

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
        if self.ledger is not None:
            changed = bool(self.ledger.observe_live_stock(clean_item, new_qty))
            self.stock[clean_item] = new_qty
            return changed
        old_qty = self.stock.get(clean_item)
        self.stock[clean_item] = new_qty
        return old_qty != new_qty

    def report_shortage_modal(
        self,
        item: str | None = None,
        *,
        task_id: str | None = None,
    ) -> None:
        """提交或排产意外弹出缺料提示框时打标 no_progress，防止盲目死循环重试。"""
        if self.ledger is not None:
            self.ledger.mark_no_progress(
                item=item,
                task_id=task_id or self.current_task_id,
            )

    def compute_has_active_work_for_busy_cooldown(self) -> bool:
        if self.explicit_busy_work:
            return True
        if self.pending_unmet_gaps:
            return True
        if self.long_queued_totals or self.instant_crafted_totals:
            return True
        if self.farm_replant is not None and self.farm_replant.planted_records:
            return True
        if self.gather_scenes_entered:
            return True
        if self.backtrack_triggered:
            return True
        if self.shortages_for_dag:
            return True
        if any(qty > 0 for qty in self.in_progress.values()):
            return True
        return False


__all__ = [
    "CycleContext",
    "ModuleStateProxy",
]
