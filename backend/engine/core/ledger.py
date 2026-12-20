"""共享资源需求账本 `SharedResourceLedger`：双态新鲜度、按 `task_id` 动态全量重算预留、纯派生 `P1` 封顶优先级继承与 6 类防死锁原因码（ADR-0012）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence

from backend.engine.core.contracts import PriorityTier, TaskDescriptor, TaskRole
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.registry import ModuleRegistry
from backend.engine.recipe_dag import (
    DEFAULT_RECIPE_CATALOG,
    NON_RESERVATION_DEMAND_SOURCES,
    RecipeNode,
    TopologicalGapPlan,
    _compute_item_depth,
    compute_topological_net_gaps,
)
from backend.engine.safety_runtime import EpochDegradationRegistry
from backend.engine.scheduling_projector import SchedulingProjection

if TYPE_CHECKING:
    from backend.engine.core.scheduler import TaskScheduler


class LedgerFreshness(str, Enum):
    """会话内共享资源账本新鲜度双态生命周期。"""

    STALE = "stale"
    FRESH = "fresh"


class UnsatisfiableReason(str, Enum):
    """本波次不可推进的 6 类防死锁/防空转原因码（ADR-0012）。"""

    RESTRICTED_RAW = "restricted_raw"
    PRODUCER_UNAVAILABLE = "producer_unavailable"
    STOCK_CAP = "stock_cap"
    QUEUE_FULL = "queue_full"
    IN_LONG_PRODUCTION = "in_long_production"
    NO_PROGRESS = "no_progress"


UNSATISFIABLE_REASON_LABELS: dict[str, str] = {
    UnsatisfiableReason.RESTRICTED_RAW.value: "受限原料不足",
    UnsatisfiableReason.PRODUCER_UNAVAILABLE.value: "上游产供不可用",
    UnsatisfiableReason.STOCK_CAP.value: "已达库存上限",
    UnsatisfiableReason.QUEUE_FULL.value: "生产队列已满",
    UnsatisfiableReason.IN_LONG_PRODUCTION.value: "在产或生长中",
    UnsatisfiableReason.NO_PROGRESS.value: "本波尝试无净增量",
    "awaiting_supply": "等待上游补齐",
}


@dataclass(frozen=True)
class SupplyInheritanceInfo:
    """上游产供任务经共享资源账本纯函数派生的优先级继承信息。"""

    best_source_task_id: str
    source_display_name: str
    best_source_tier: PriorityTier
    best_source_order_rank: int
    demanded_items: tuple[str, ...]


@dataclass(frozen=True)
class ResourceRequestView:
    """统一资源请求队列中的只读排队与生效优先级视图（ADR-0014）。"""

    task_id: str
    demand_source: str | None
    demands: dict[str, int]
    establishes_reservation: bool
    own_tier: PriorityTier
    effective_tier: PriorityTier
    inherited_from: str | None = None
    queue_rank: int = 0


@dataclass
class _TaskDemandDeclaration:
    task_id: str
    demand_source: str | None
    demands: dict[str, int]
    establishes_reservation: bool
    require_full_completion: bool = False
    reservation_rank_key: tuple[int, ...] = ()
    wake_bundles: tuple[dict[str, int], ...] = ()
    decl_seq: int = 0
    explicit_priority_tier: PriorityTier | None = None
    explicit_inherited_tier: PriorityTier | None = None
    pending_baseline_deficits: dict[str, int] = field(default_factory=dict)
    unobserved_positive_deltas: dict[str, int] = field(default_factory=dict)


class SharedResourceLedger:
    """单角色会话内共享资源需求账本（按规范 `task_id` 动态全量重算预留、自由库存与四层 DAG 净缺口）。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        projection: SchedulingProjection,
        desired_config: Mapping[str, Any] | None = None,
        recipes: Mapping[str, RecipeNode] | None = None,
        degradation: EpochDegradationRegistry | None = None,
        demand_table: ModuleDemandTable | None = None,
    ) -> None:
        self._registry = registry
        self._projection = projection
        self._desired_config: dict[str, Any] = dict(desired_config or {})
        self._recipes: Mapping[str, RecipeNode] = (
            DEFAULT_RECIPE_CATALOG if recipes is None else recipes
        )
        self._degradation = degradation
        self._demand_table: ModuleDemandTable | None = demand_table
        self._scheduler: TaskScheduler | None = None
        self._factory_progress_consumer: Callable[[Mapping[str, int]], None] | None = None

        self._freshness: LedgerFreshness = LedgerFreshness.STALE
        self._stock: dict[str, int] = {}
        self._observed_stock_items: set[str] = set()
        self._in_progress: dict[str, int] = {}
        self._free_slots_by_building: dict[str, int] = {}
        self._seed_stock_cap: int | None = None
        self._effective_instant_items: set[str] = set()
        self._raw_full_items: set[str] = set()
        self._stock_capped_items: set[str] = set()
        self._long_queued_items: set[str] = set()
        self._no_progress_items: set[str] = set()
        self._no_progress_tasks: set[str] = set()

        self._guild_orders_completed_today: int = 0
        self._guild_has_recommended_city: bool = True
        self._guild_allow_non_recommended_fallback: bool | None = None

        self._declarations: dict[str, _TaskDemandDeclaration] = {}
        self._decl_counter: int = 0
        self._gap_plan: TopologicalGapPlan | None = None
        self._item_block_reasons: dict[str, UnsatisfiableReason] = {}
        self._active_requests_snapshot: tuple[ResourceRequestView, ...] = ()
        self._inherited_request_tiers: dict[str, tuple[PriorityTier, str, int]] = {}
        self._depth_memo: dict[str, int] = {}
        for item_name in self._recipes:
            _compute_item_depth(item_name, self._recipes, self._depth_memo, set())

        self.recompute()

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    @property
    def freshness(self) -> LedgerFreshness:
        return self._freshness

    @property
    def stock(self) -> dict[str, int]:
        return dict(self._stock)

    @property
    def in_progress(self) -> dict[str, int]:
        return dict(self._in_progress)

    @property
    def free_slots_by_building(self) -> dict[str, int]:
        return dict(self._free_slots_by_building)

    @property
    def seed_stock_cap(self) -> int | None:
        return self._seed_stock_cap

    def set_seed_stock_cap(self, seed_stock_cap: int | None) -> TopologicalGapPlan:
        """同步选种厂实测动态种子库存上限并立即重算空闲满仓缺口与全量账本。"""
        normalized = (
            max(1, int(seed_stock_cap))
            if (seed_stock_cap is not None and int(seed_stock_cap) > 0)
            else None
        )
        if self._seed_stock_cap == normalized and self._gap_plan is not None:
            return self._gap_plan
        self._seed_stock_cap = normalized
        return self.recompute()

    @property
    def gap_plan(self) -> TopologicalGapPlan | None:
        return self._gap_plan

    @property
    def item_block_reasons(self) -> dict[str, str]:
        return {k: v.value for k, v in self._item_block_reasons.items()}

    @property
    def demand_table(self) -> ModuleDemandTable | None:
        return self._demand_table

    def bind_demand_table(self, demand_table: ModuleDemandTable | None) -> None:
        """绑定过渡期被动模块需求表以启用单向镜像桥接（ADR-0027 Expand 阶段）。"""
        self._demand_table = demand_table

    def _mirror_declaration_to_demand_table(self, decl: _TaskDemandDeclaration) -> None:
        if self._demand_table is None:
            return
        mod = self._registry.module_for_task(decl.task_id)
        mod_id = mod.descriptor.module_id if mod is not None else None
        self._demand_table.set_demands_from_mirror(
            decl.task_id,
            decl.demands,
            demand_source=decl.demand_source,
            module_id=mod_id,
        )

    def bind_scheduler(self, scheduler: TaskScheduler | None) -> None:
        self._scheduler = scheduler

    def bind_factory_progress_consumer(
        self,
        consumer: Callable[[Mapping[str, int]], None] | None,
    ) -> None:
        """绑定工厂进度账本库存扣减同步回调（ADR-0016 跨模块消耗同步）。"""
        self._factory_progress_consumer = consumer

    def _sync_factory_progress_consumption(
        self,
        consumed_items: Mapping[str, int],
    ) -> None:
        if self._factory_progress_consumer is None:
            return
        cleaned = {
            str(k).strip(): int(v)
            for k, v in consumed_items.items()
            if str(k).strip() and int(v) > 0
        }
        if not cleaned:
            return
        self._factory_progress_consumer(cleaned)

    def bind_degradation(self, degradation: EpochDegradationRegistry | None) -> None:
        self._degradation = degradation
        self.recompute()

    def mark_stale(self, *, clear_demands: bool = False) -> None:
        self._freshness = LedgerFreshness.STALE
        self._observed_stock_items.clear()
        self._no_progress_items.clear()
        self._no_progress_tasks.clear()
        self._long_queued_items.clear()
        if clear_demands:
            self._declarations.clear()
            if self._demand_table is not None:
                self._demand_table.clear_mirrored_entries()
        self.recompute()

    def is_stock_observed(self, item: str) -> bool:
        """判断指定物品在本波次是否已有实机物理库存真值观测（用于未观测净缺口基线校准，ADR-0022）。"""
        clean_item = str(item or "").strip()
        return bool(clean_item) and clean_item in self._observed_stock_items

    def _calibrate_pending_deficits_for_item(self, item: str, live_owned: int) -> bool:
        """当上游首次回写某未观测物品的物理库存时，将待校准净缺口一次性对齐为 `initial_owned + deficit`。"""
        calibrated = False
        safe_owned = max(0, int(live_owned))
        for decl in self._declarations.values():
            if item not in decl.pending_baseline_deficits:
                continue
            deficit = decl.pending_baseline_deficits.pop(item)
            pos_delta = decl.unobserved_positive_deltas.pop(item, 0)
            initial_owned = max(0, safe_owned - max(0, int(pos_delta)))
            decl.demands[item] = initial_owned + deficit
            self._mirror_declaration_to_demand_table(decl)
            calibrated = True
        return calibrated

    def mark_fresh(self) -> None:
        self._freshness = LedgerFreshness.FRESH
        self.recompute()

    def set_inventory_snapshot(
        self,
        *,
        stock: Mapping[str, int] | None = None,
        in_progress: Mapping[str, int] | None = None,
        free_slots_by_building: Mapping[str, int] | None = None,
        effective_instant_items: Iterable[str] | None = None,
        raw_full_items: Iterable[str] | None = None,
        stock_capped_items: Iterable[str] | None = None,
        seed_stock_cap: int | None = None,
        notify_factory_progress: bool = True,
    ) -> TopologicalGapPlan:
        if stock is not None:
            cleaned_stock = {
                str(k).strip(): max(0, int(v)) for k, v in stock.items() if str(k).strip()
            }
            consumed: dict[str, int] = {}
            for item, new_val in cleaned_stock.items():
                old_val = self._stock.get(item)
                if old_val is not None and new_val < old_val:
                    consumed[item] = old_val - new_val
            self._stock = cleaned_stock
            for item, new_val in cleaned_stock.items():
                self._observed_stock_items.add(item)
                self._calibrate_pending_deficits_for_item(item, new_val)
            if notify_factory_progress:
                self._sync_factory_progress_consumption(consumed)
        if in_progress is not None:
            self._in_progress = {
                str(k).strip(): max(0, int(v)) for k, v in in_progress.items() if str(k).strip()
            }
        if free_slots_by_building is not None:
            self._free_slots_by_building = {
                str(k).strip(): max(0, int(v))
                for k, v in free_slots_by_building.items()
                if str(k).strip()
            }
        if effective_instant_items is not None:
            self._effective_instant_items = {
                str(x).strip() for x in effective_instant_items if str(x).strip()
            }
        if raw_full_items is not None:
            self._raw_full_items = {str(x).strip() for x in raw_full_items if str(x).strip()}
        if stock_capped_items is not None:
            self._stock_capped_items = {
                str(x).strip() for x in stock_capped_items if str(x).strip()
            }
        if seed_stock_cap is not None and int(seed_stock_cap) > 0:
            self._seed_stock_cap = max(1, int(seed_stock_cap))
        return self.recompute()

    def _discard_ancestors_no_progress(self, child_item: str) -> None:
        """当子原料获得正库存增量时，沿配方边向上级联清除依赖该原料的父产物 no_progress 标记。"""
        if not self._no_progress_items:
            return
        queue = [child_item]
        visited = {child_item}
        while queue:
            cur = queue.pop()
            for parent_name, node in self._recipes.items():
                if parent_name in visited:
                    continue
                if any(ing == cur for ing, _qty in node.ingredients):
                    visited.add(parent_name)
                    self._no_progress_items.discard(parent_name)
                    queue.append(parent_name)

    def is_raw_item_full(self, item: str) -> bool:
        return str(item or "").strip() in self._raw_full_items

    def observe_live_stock(self, item: str, owned_qty: int) -> bool:
        """实机界面 OCR 读到最新库存 owned 时立即覆写真值、完成待校准净缺口基线对齐并触发全量重算。"""
        clean_item = str(item or "").strip()
        if not clean_item:
            return False
        new_val = max(0, int(owned_qty))
        self._observed_stock_items.add(clean_item)
        calibrated = self._calibrate_pending_deficits_for_item(clean_item, new_val)
        prev_val = self._stock.get(clean_item)
        if prev_val == new_val:
            if calibrated:
                self.recompute()
                return True
            return False
        self._stock[clean_item] = new_val
        node = self._recipes.get(clean_item)
        if node is not None and node.stock_cap > 0 and new_val < node.stock_cap:
            self._stock_capped_items.discard(clean_item)
        if prev_val is not None and new_val < prev_val:
            self._raw_full_items.discard(clean_item)
        if prev_val is None or new_val > prev_val:
            self._no_progress_items.discard(clean_item)
            self._discard_ancestors_no_progress(clean_item)
        self.recompute()
        return True

    def record_stock_delta(
        self,
        deltas: Mapping[str, int],
        *,
        in_progress_deltas: Mapping[str, int] | None = None,
        free_slots_patch: Mapping[str, int] | None = None,
        long_queued_items: Iterable[str] = (),
        notify_factory_progress: bool = True,
    ) -> TopologicalGapPlan:
        """波次内任务完成生产/种植/补采/交付后增量回写库存与在产，并立即重算账本。"""
        consumed_items: dict[str, int] = {}
        for raw_item, raw_delta in deltas.items():
            item = str(raw_item or "").strip()
            if not item:
                continue
            delta = int(raw_delta)
            new_qty = max(0, self._stock.get(item, 0) + delta)
            self._stock[item] = new_qty
            if delta > 0:
                self._no_progress_items.discard(item)
                self._discard_ancestors_no_progress(item)
                for decl in self._declarations.values():
                    if item in decl.pending_baseline_deficits:
                        decl.unobserved_positive_deltas[item] = (
                            decl.unobserved_positive_deltas.get(item, 0) + delta
                        )
            elif delta < 0:
                consumed_items[item] = consumed_items.get(item, 0) + (-delta)
                self._raw_full_items.discard(item)
                node = self._recipes.get(item)
                if node is not None and node.stock_cap > 0 and new_qty < node.stock_cap:
                    self._stock_capped_items.discard(item)
        if notify_factory_progress:
            self._sync_factory_progress_consumption(consumed_items)
        if in_progress_deltas:
            for raw_item, raw_delta in in_progress_deltas.items():
                item = str(raw_item or "").strip()
                if not item:
                    continue
                delta = int(raw_delta)
                new_ip = max(0, self._in_progress.get(item, 0) + delta)
                self._in_progress[item] = new_ip
        if free_slots_patch:
            for bldg, slots in free_slots_patch.items():
                clean_bldg = str(bldg or "").strip()
                if clean_bldg:
                    self._free_slots_by_building[clean_bldg] = max(0, int(slots))
        for raw_lq in long_queued_items:
            clean_lq = str(raw_lq or "").strip()
            if clean_lq:
                self._long_queued_items.add(clean_lq)
        return self.recompute()

    def mark_stock_capped(self, item: str, *, is_raw_full: bool = False) -> None:
        clean_item = str(item or "").strip()
        if not clean_item:
            return
        if is_raw_full:
            self._raw_full_items.add(clean_item)
        else:
            self._stock_capped_items.add(clean_item)
        self.recompute()

    def mark_no_progress(
        self,
        *,
        item: str | None = None,
        task_id: str | None = None,
    ) -> None:
        if item is not None and str(item).strip():
            self._no_progress_items.add(str(item).strip())
        if task_id is not None and str(task_id).strip():
            clean_tid = str(task_id).strip()
            self._no_progress_tasks.add(clean_tid)
            decl = self._declarations.get(clean_tid)
            if decl is not None:
                for it in decl.demands:
                    if self._gap_plan is not None and it in self._gap_plan.unmet_by_source.get(clean_tid, {}):
                        self._no_progress_items.add(it)
        self.recompute()

    def clear_no_progress(
        self,
        *,
        item: str | None = None,
        task_id: str | None = None,
    ) -> None:
        """在有界级联补出上游紧缺物资（如选种厂秒产补出农田急缺种子）时清除目标项的 no_progress 阻塞标记并重算。"""
        changed = False
        if item is not None and str(item).strip():
            clean_item = str(item).strip()
            if clean_item in self._no_progress_items:
                self._no_progress_items.discard(clean_item)
                changed = True
        if task_id is not None and str(task_id).strip():
            clean_tid = str(task_id).strip()
            if clean_tid in self._no_progress_tasks:
                self._no_progress_tasks.discard(clean_tid)
                changed = True
        if changed:
            self.recompute()

    def mark_supply_task_no_progress(self, tdesc: TaskDescriptor) -> None:
        """上游产供任务针对当前缺口进场尝试但 delta_stock <= 0 时，将对应缺口标记为 no_progress 防死循环。"""
        if self._gap_plan is None:
            return
        for item in self._matching_gap_items_for_supply_task(tdesc, include_blocked=False):
            self._no_progress_items.add(item)
        self.recompute()

    def update_guild_context(
        self,
        *,
        orders_completed_today: int | None = None,
        has_recommended_city: bool | None = None,
        allow_non_recommended_fallback: bool | None = None,
    ) -> TopologicalGapPlan:
        if orders_completed_today is not None:
            self._guild_orders_completed_today = max(0, int(orders_completed_today))
        if has_recommended_city is not None:
            self._guild_has_recommended_city = bool(has_recommended_city)
        if allow_non_recommended_fallback is not None:
            self._guild_allow_non_recommended_fallback = bool(allow_non_recommended_fallback)
        return self.recompute()

    def update_projection(
        self,
        projection: SchedulingProjection,
        *,
        desired_config: Mapping[str, Any] | None = None,
    ) -> TopologicalGapPlan:
        self._projection = projection
        if desired_config is not None:
            self._desired_config = dict(desired_config)
        return self.recompute()

    def has_active_declaration(self, task_id: str) -> bool:
        return str(task_id or "").strip() in self._declarations

    def declaration_seq(self, task_id: str) -> int | None:
        decl = self._declarations.get(str(task_id or "").strip())
        return decl.decl_seq if decl is not None else None

    def active_resource_requests(self) -> tuple[ResourceRequestView, ...]:
        """返回按当前有效优先度（含 P1 封顶优先级继承插队）排列的活跃资源请求快照。"""
        return self._active_requests_snapshot

    def submit_resource_request(
        self,
        task_id: str,
        demands: Mapping[str, int],
        *,
        establishes_reservation: bool = False,
        require_full_completion: bool = False,
        reservation_rank_key: tuple[int, ...] = (),
        wake_bundles: Sequence[Mapping[str, int]] | None = None,
        priority_tier: PriorityTier | None = None,
        inherited_tier: PriorityTier | None = None,
    ) -> TopologicalGapPlan:
        """任意调度任务向共享资源账本登记或更新统一资源请求（默认不锁仓，支持优先级继承插队）。"""
        return self.set_task_demands(
            task_id,
            demands,
            establishes_reservation=bool(establishes_reservation),
            require_full_completion=require_full_completion,
            reservation_rank_key=reservation_rank_key,
            wake_bundles=wake_bundles,
            priority_tier=priority_tier,
            inherited_tier=inherited_tier,
        )

    def revoke_resource_request(self, task_id: str) -> TopologicalGapPlan:
        """撤销指定 `task_id` 的统一资源请求并立即重算全量账本。"""
        return self.revoke_task_demands(task_id)

    def _register_task_declaration(
        self,
        task_id: str,
        resolved_demands: Mapping[str, int],
        *,
        establishes_reservation: bool | None = None,
        require_full_completion: bool = False,
        reservation_rank_key: tuple[int, ...] = (),
        wake_bundles: Sequence[Mapping[str, int]] | None = None,
        priority_tier: PriorityTier | None = None,
        inherited_tier: PriorityTier | None = None,
        pending_baseline_deficits: Mapping[str, int] | None = None,
    ) -> TopologicalGapPlan:
        clean_tid = str(task_id or "").strip()
        tdesc = self._registry.get_task(clean_tid)
        if tdesc is None:
            raise ValueError(f"仅已注册的调度任务可声明账本资源请求: {clean_tid!r}")
        if tdesc.role is TaskRole.BOOTSTRAP:
            raise ValueError(f"前置建账任务(bootstrap)禁止声明资源请求: {clean_tid!r}")
        cleaned_demands = {
            str(k).strip(): int(v)
            for k, v in resolved_demands.items()
            if str(k).strip() and int(v) > 0
        }
        if not cleaned_demands:
            return self.revoke_task_demands(clean_tid)

        should_res = (
            bool(tdesc.establishes_reservation)
            if establishes_reservation is None
            else bool(establishes_reservation)
        )
        norm_bundles: tuple[dict[str, int], ...] = ()
        if wake_bundles:
            norm_bundles = tuple(
                {str(k).strip(): int(v) for k, v in b.items() if str(k).strip() and int(v) > 0}
                for b in wake_bundles
                if b
            )
            norm_bundles = tuple(b for b in norm_bundles if b)

        resolved_own_tier = (
            priority_tier
            if (priority_tier is None or isinstance(priority_tier, PriorityTier))
            else PriorityTier(str(priority_tier))
        )
        resolved_inh_tier = (
            inherited_tier
            if (inherited_tier is None or isinstance(inherited_tier, PriorityTier))
            else PriorityTier(str(inherited_tier))
        )

        self._decl_counter += 1
        self._no_progress_tasks.discard(clean_tid)
        decl = _TaskDemandDeclaration(
            task_id=clean_tid,
            demand_source=tdesc.demand_source,
            demands=cleaned_demands,
            establishes_reservation=should_res,
            require_full_completion=bool(require_full_completion),
            reservation_rank_key=tuple(int(x) for x in reservation_rank_key),
            wake_bundles=norm_bundles,
            decl_seq=self._decl_counter,
            explicit_priority_tier=resolved_own_tier,
            explicit_inherited_tier=resolved_inh_tier,
            pending_baseline_deficits=dict(pending_baseline_deficits or {}),
            unobserved_positive_deltas={},
        )
        self._declarations[clean_tid] = decl
        self._mirror_declaration_to_demand_table(decl)
        return self.recompute()

    def set_task_demands(
        self,
        task_id: str,
        demands: Mapping[str, int],
        *,
        establishes_reservation: bool | None = None,
        require_full_completion: bool = False,
        reservation_rank_key: tuple[int, ...] = (),
        wake_bundles: Sequence[Mapping[str, int]] | None = None,
        priority_tier: PriorityTier | None = None,
        inherited_tier: PriorityTier | None = None,
    ) -> TopologicalGapPlan:
        """以规范 `task_id` 为 `source_key` 登记或更新资源请求，立即触发确定性全量重算。"""
        return self._register_task_declaration(
            task_id,
            demands,
            establishes_reservation=establishes_reservation,
            require_full_completion=require_full_completion,
            reservation_rank_key=reservation_rank_key,
            wake_bundles=wake_bundles,
            priority_tier=priority_tier,
            inherited_tier=inherited_tier,
        )

    def set_task_net_deficits(
        self,
        task_id: str,
        net_deficits: Mapping[str, int],
        *,
        establishes_reservation: bool | None = None,
        require_full_completion: bool = False,
        reservation_rank_key: tuple[int, ...] = (),
        priority_tier: PriorityTier | None = None,
        inherited_tier: PriorityTier | None = None,
    ) -> TopologicalGapPlan:
        """按实机缺口弹窗回报的精确净缺口登记需求：统一按当前物理库存折算 `stock + deficit` 防冲抵，未观测品待首次实测自动重校准基线（ADR-0022）。"""
        cleaned_deficits = {
            str(k).strip(): int(v)
            for k, v in net_deficits.items()
            if str(k).strip() and int(v) > 0
        }
        resolved_demands: dict[str, int] = {}
        pending_baseline: dict[str, int] = {}
        for item, deficit in cleaned_deficits.items():
            # 无论是否已观测，均先垫上当前 _stock 防止跨波次旧库存或先行 delta 冲抵至 unmet=0；
            # 若尚未观测，则同时写入 pending_baseline，待首次 observe_live_stock 用真值一次性重校准。
            current_stock = max(0, int(self._stock.get(item, 0)))
            resolved_demands[item] = current_stock + deficit
            if item not in self._observed_stock_items:
                pending_baseline[item] = deficit

        return self._register_task_declaration(
            task_id,
            resolved_demands,
            establishes_reservation=establishes_reservation,
            require_full_completion=require_full_completion,
            reservation_rank_key=reservation_rank_key,
            priority_tier=priority_tier,
            inherited_tier=inherited_tier,
            pending_baseline_deficits=pending_baseline,
        )

    def has_higher_priority_reservation(
        self,
        task_id: str,
        *,
        demand_source: str | None = None,
        include_peer_group: bool = True,
        reservation_rank_key: tuple[int, ...] | None = None,
    ) -> bool:
        """判断当前是否存在严格排在指定任务之前（更高优需求源或同组更先序）的已生效库存预留（ADR-0022）。"""
        plan = self._gap_plan
        if plan is None or not plan.reservations_by_source:
            return False
        clean_tid = str(task_id or "").strip()
        tdesc = self._registry.get_task(clean_tid)
        my_ds = demand_source if demand_source is not None else (tdesc.demand_source if tdesc else None)
        my_group = tdesc.priority_group if tdesc is not None else ""
        active_dp = self._projection.factory.active_demand_priority
        my_ds_rank = active_dp.index(my_ds) if (my_ds and my_ds in active_dp) else 10_000
        my_own_tier = self._resolve_task_own_tier(clean_tid)
        my_decl = self._declarations.get(clean_tid)
        my_rank_key: tuple[int, ...] = (
            tuple(int(x) for x in reservation_rank_key)
            if reservation_rank_key is not None
            else (my_decl.reservation_rank_key if my_decl is not None else ())
        )

        for other_tid, rmap in plan.reservations_by_source.items():
            if other_tid == clean_tid:
                continue
            if not any(int(qty) > 0 for qty in rmap.values()):
                continue
            other_desc = self._registry.get_task(other_tid)
            other_group = other_desc.priority_group if other_desc is not None else ""
            if not include_peer_group and my_group and other_group == my_group:
                continue
            other_tier = self._resolve_task_own_tier(other_tid)
            if other_tier.rank < my_own_tier.rank:
                return True
            if other_tier.rank > my_own_tier.rank:
                continue
            other_ds = other_desc.demand_source if other_desc is not None else None
            other_ds_rank = (
                active_dp.index(other_ds) if (other_ds and other_ds in active_dp) else 10_000
            )
            if other_ds_rank < my_ds_rank:
                return True
            if include_peer_group and other_ds_rank == my_ds_rank:
                other_decl = self._declarations.get(other_tid)
                other_rank_key = other_decl.reservation_rank_key if other_decl is not None else ()
                # 同源泊位仅当对方严格更优先（rank_key 更小，相等时 task_id 更先）才触发单箱回退
                if other_rank_key and my_rank_key:
                    if (other_rank_key, other_tid) < (my_rank_key, clean_tid):
                        return True
                elif other_tid < clean_tid:
                    return True
        return False

    def revoke_task_demands(self, task_id: str) -> TopologicalGapPlan:
        """立即撤销指定 `task_id` 在共享账本中的库存预留与需求缺口，并重算全量账本。"""
        clean_tid = str(task_id or "").strip()
        self._no_progress_tasks.discard(clean_tid)
        self._declarations.pop(clean_tid, None)
        if self._demand_table is not None:
            self._demand_table.clear_source_from_mirror(clean_tid)
        return self.recompute()

    def _resolve_task_own_tier(
        self,
        task_id: str,
        decl: _TaskDemandDeclaration | None = None,
        *,
        explicit_dp_set: set[str] | None = None,
        has_explicit_dp: bool = False,
    ) -> PriorityTier:
        if decl is not None and decl.explicit_priority_tier is not None:
            return decl.explicit_priority_tier
        if self._scheduler is not None:
            tier_fn = getattr(self._scheduler, "get_configured_tier", None)
            if callable(tier_fn):
                resolved = tier_fn(task_id)
                if isinstance(resolved, PriorityTier):
                    return resolved

        tdesc = self._registry.get_task(task_id)
        basic = self._desired_config.get("basic")
        raw_tp = basic.get("taskPriorities") if isinstance(basic, Mapping) else None
        if isinstance(raw_tp, Mapping) and tdesc is not None:
            for tier_name in ("P0", "P1", "P2", "P3"):
                entries = raw_tp.get(tier_name)
                if not isinstance(entries, (list, tuple)):
                    continue
                clean_entries = {str(x).strip() for x in entries if str(x).strip()}
                if tdesc.priority_group in clean_entries or tdesc.task_id in clean_entries:
                    return PriorityTier(tier_name)

        if (
            tdesc is not None
            and tdesc.role is TaskRole.CONSUMER
            and tdesc.demand_source
            and has_explicit_dp
            and explicit_dp_set is not None
            and tdesc.demand_source not in explicit_dp_set
        ):
            return PriorityTier.P2

        if tdesc is not None and tdesc.default_tier is not None:
            return tdesc.default_tier
        return PriorityTier.P2

    def _ordered_active_declarations(
        self,
        *,
        inherited_tiers: Mapping[str, tuple[PriorityTier, str, int]] | None = None,
    ) -> tuple[
        list[_TaskDemandDeclaration],
        set[str],
        set[str],
        dict[str, tuple[PriorityTier, PriorityTier, str | None]],
    ]:
        """按生效优先度（含 P1 封顶优先级继承插队）+ `demandPriority` + 同源细排排列活跃资源请求。"""
        active_dp = self._projection.factory.active_demand_priority
        dp_index = {ds: idx for idx, ds in enumerate(active_dp)}

        island = self._desired_config.get("island")
        fac_cfg = island.get("factory") if isinstance(island, Mapping) else None
        raw_dp = fac_cfg.get("demandPriority") if isinstance(fac_cfg, Mapping) else None
        has_explicit_dp = isinstance(raw_dp, (list, tuple))
        explicit_dp_set = (
            {str(x).strip() for x in raw_dp if str(x).strip()}
            if has_explicit_dp
            else set(active_dp)
        )

        inh_map = inherited_tiers or {}
        opportunistic_tasks: set[str] = set()
        universal_tasks: set[str] = set()
        valid_decls: list[_TaskDemandDeclaration] = []
        tier_meta: dict[str, tuple[PriorityTier, PriorityTier, str | None]] = {}

        for decl in self._declarations.values():
            if self._scheduler is not None:
                try:
                    view = self._scheduler.get_task_view(decl.task_id)
                    if view.state.value == "suspended":
                        continue
                except KeyError:
                    continue
            if decl.demand_source is None:
                universal_tasks.add(decl.task_id)
            elif decl.demand_source not in dp_index:
                if decl.demand_source not in explicit_dp_set:
                    opportunistic_tasks.add(decl.task_id)
                else:
                    continue

            own_tier = self._resolve_task_own_tier(
                decl.task_id,
                decl,
                explicit_dp_set=explicit_dp_set,
                has_explicit_dp=has_explicit_dp,
            )
            eff_rank = own_tier.rank
            inh_from: str | None = None

            if decl.explicit_inherited_tier is not None:
                capped_exp = max(PriorityTier.P1.rank, decl.explicit_inherited_tier.rank)
                if capped_exp < eff_rank:
                    eff_rank = capped_exp
                    inh_from = "explicit_inheritance"

            inh_entry = inh_map.get(decl.task_id)
            if inh_entry is not None:
                inh_tier, src_tid, _src_rank = inh_entry
                capped_inh = max(PriorityTier.P1.rank, inh_tier.rank)
                if capped_inh < eff_rank:
                    eff_rank = capped_inh
                    inh_from = src_tid
                elif capped_inh == eff_rank and eff_rank == PriorityTier.P1.rank and inh_from is None:
                    inh_from = src_tid

            eff_tier = PriorityTier(f"P{eff_rank}")
            tier_meta[decl.task_id] = (own_tier, eff_tier, inh_from)
            valid_decls.append(decl)

        def _sort_key(d: _TaskDemandDeclaration) -> tuple[Any, ...]:
            _own_tier, eff_tier, _inh_from = tier_meta[d.task_id]
            in_active_dp = d.demand_source is not None and d.demand_source in dp_index
            if in_active_dp:
                role_bucket = 0
                source_rank = dp_index[d.demand_source]  # type: ignore[index]
            elif d.establishes_reservation:
                role_bucket = 1
                inh_entry = inh_map.get(d.task_id)
                source_rank = inh_entry[2] if inh_entry is not None else 10_000
            else:
                role_bucket = 2
                inh_entry = inh_map.get(d.task_id)
                source_rank = inh_entry[2] if inh_entry is not None else 10_000
            tdesc = self._registry.get_task(d.task_id)
            default_ord = tdesc.default_order if tdesc is not None else 100
            sub_key = d.reservation_rank_key if d.reservation_rank_key else (default_ord,)
            return (
                eff_tier.rank,
                role_bucket,
                source_rank,
                sub_key,
                default_ord,
                d.decl_seq,
                d.task_id,
            )

        valid_decls.sort(key=_sort_key)
        return valid_decls, opportunistic_tasks, universal_tasks, tier_meta

    def _is_supply_task_available(self, tdesc: TaskDescriptor) -> bool:
        if self._degradation is not None and self._degradation.is_task_degraded(tdesc.task_id):
            return False
        if self._scheduler is not None:
            try:
                view = self._scheduler.get_task_view(tdesc.task_id)
            except KeyError:
                return False
            if view.state.value == "suspended":
                return False
        return True

    def _does_supply_task_cover_item(self, tdesc: TaskDescriptor, item: str, node: RecipeNode) -> bool:
        if tdesc.role not in (TaskRole.PRODUCER, TaskRole.GATHERER):
            return False
        if tdesc.supplies_items:
            return item in tdesc.supplies_items
        if node.category not in tdesc.supplies_categories:
            return False
        if tdesc.gather_method and node.gather_method != tdesc.gather_method:
            return False
        return True

    def _is_item_producer_available(self, item: str, node: RecipeNode) -> bool:
        if node.category == "crafted":
            fac = self._projection.factory
            if not (fac.enabled and fac.produce_enabled and fac.demand_produce_enabled):
                return False
            bldg = node.building_official
            if bldg == "选种厂":
                sf = fac.seed_factory
                if not (sf.farm_on_demand_seed_enabled or sf.regular_cap_restock_enabled):
                    return False
            elif bldg and bldg in fac.disabled_factories_official:
                return False
            if self._degradation is not None and bldg and self._degradation.is_building_degraded(bldg):
                return False
        elif node.category == "crop":
            frm = self._projection.farm
            if not (frm.enabled and frm.planting_enabled):
                return False

        sched_supply = [
            t
            for t in self._registry.schedulable_tasks()
            if self._does_supply_task_cover_item(t, item, node)
        ]
        if not sched_supply:
            return False
        return any(self._is_supply_task_available(t) for t in sched_supply)

    def _compute_item_block_reasons(self, plan: TopologicalGapPlan) -> dict[str, UnsatisfiableReason]:
        reasons: dict[str, UnsatisfiableReason] = {}
        candidate_items: set[str] = (
            set(plan.factory_net_gaps.keys())
            | set(plan.farm_crop_gaps.keys())
            | set(plan.gatherable_net_gaps.keys())
            | set(plan.restricted_raw_needs.keys())
            | set(plan.in_prod_covered_items.keys())
        )
        for src_unmet in plan.unmet_by_source.values():
            candidate_items.update(src_unmet.keys())

        for it in candidate_items:
            if it not in self._depth_memo:
                _compute_item_depth(it, self._recipes, self._depth_memo, set())

        ordered_items = sorted(
            candidate_items,
            key=lambda it: (self._depth_memo.get(it, 0), it),
        )

        for item in ordered_items:
            node = self._recipes.get(item)
            if node is None:
                reasons[item] = UnsatisfiableReason.RESTRICTED_RAW
                continue

            if node.category == "restricted_raw":
                if plan.restricted_raw_needs.get(item, 0) > 0 or self._stock.get(item, 0) <= 0:
                    reasons[item] = UnsatisfiableReason.RESTRICTED_RAW
                continue

            if item in self._no_progress_items:
                reasons[item] = UnsatisfiableReason.NO_PROGRESS
                continue

            if item in self._stock_capped_items or item in self._raw_full_items:
                reasons[item] = UnsatisfiableReason.STOCK_CAP
                continue
            if node.category == "crafted" and node.stock_cap > 0 and self._stock.get(item, 0) >= node.stock_cap:
                reasons[item] = UnsatisfiableReason.STOCK_CAP
                continue

            net_gap = 0
            if node.category == "crafted":
                net_gap = plan.factory_net_gaps.get(item, 0)
            elif node.category == "crop":
                cgap = plan.farm_crop_gaps.get(item)
                net_gap = cgap.net_gap if cgap is not None else 0
            elif node.category == "gatherable":
                net_gap = plan.gatherable_net_gaps.get(item, 0)

            if item in self._long_queued_items or (
                net_gap <= 0 and plan.in_prod_covered_items.get(item, 0) > 0
            ):
                reasons[item] = UnsatisfiableReason.IN_LONG_PRODUCTION
                continue

            if not self._is_item_producer_available(item, node):
                reasons[item] = UnsatisfiableReason.PRODUCER_UNAVAILABLE
                continue

            if net_gap <= 0:
                # 顶层存在未满足缺口但被配置策略禁止拆解排产（如 resident 跳过需生产订单 / guild 仅请求援助 / 移出 demandPriority）
                if any(item in m for m in plan.unmet_by_source.values()):
                    reasons[item] = UnsatisfiableReason.PRODUCER_UNAVAILABLE
                continue

            if node.category == "crafted":
                bldg = node.building_official
                if (
                    bldg in self._free_slots_by_building
                    and self._free_slots_by_building[bldg] <= 0
                    and item not in self._effective_instant_items
                ):
                    reasons[item] = UnsatisfiableReason.QUEUE_FULL
                    continue

            # 自底向上传递子原料不可满足原因码（仅当现有自由库存连 1 批/1 块地都无法启动且子原料已不可推进时阻塞）
            for child_item, per_batch_qty in node.ingredients:
                child_reason = reasons.get(child_item)
                if child_reason is None:
                    continue
                unreserved_child = max(
                    0,
                    self._stock.get(child_item, 0) - plan.total_reserved.get(child_item, 0),
                )
                if unreserved_child < per_batch_qty:
                    reasons[item] = child_reason
                    break

        return reasons

    def _derive_request_queue_inheritance(
        self,
        plan: TopologicalGapPlan,
        ordered_decls: Sequence[_TaskDemandDeclaration],
        tier_meta: Mapping[str, tuple[PriorityTier, PriorityTier, str | None]],
    ) -> dict[str, tuple[PriorityTier, str, int]]:
        """从本轮 DAG 活跃净缺口中派生各排队产供请求的 P1 封顶优先级继承（支持多跳链式传递与防自环）。"""
        if not ordered_decls:
            return {}
        rank_map = {src: idx for idx, src in enumerate(plan.evaluated_sources)}
        active_gap_items: list[tuple[str, RecipeNode]] = []
        seen_items: set[str] = set()
        for item, qty in plan.factory_net_gaps.items():
            if qty > 0 and item not in seen_items:
                node = self._recipes.get(item)
                if node is not None:
                    seen_items.add(item)
                    active_gap_items.append((item, node))
        for item, cgap in plan.farm_crop_gaps.items():
            if cgap.net_gap > 0 and item not in seen_items:
                node = self._recipes.get(item)
                if node is not None:
                    seen_items.add(item)
                    active_gap_items.append((item, node))
        for item, qty in plan.gatherable_net_gaps.items():
            if qty > 0 and item not in seen_items:
                node = self._recipes.get(item)
                if node is not None:
                    seen_items.add(item)
                    active_gap_items.append((item, node))

        if not active_gap_items:
            return {}

        eff_ranks: dict[str, int] = {
            d.task_id: tier_meta[d.task_id][1].rank
            for d in ordered_decls
            if d.task_id in tier_meta
        }
        inherited: dict[str, tuple[PriorityTier, str, int]] = {}

        decl_descs: dict[str, TaskDescriptor] = {}
        for d in ordered_decls:
            td = self._registry.get_task(d.task_id)
            if td is not None and td.role in (TaskRole.PRODUCER, TaskRole.GATHERER):
                decl_descs[d.task_id] = td

        if not decl_descs:
            return {}

        max_iters = max(1, len(ordered_decls))
        for _ in range(max_iters):
            changed = False
            for tid, tdesc in decl_descs.items():
                best_cand: tuple[int, int, str] | None = None
                for item, node in active_gap_items:
                    if not self._does_supply_task_cover_item(tdesc, item, node):
                        continue
                    for src_tid in plan.item_sources.get(item, ()):
                        if src_tid == tid or src_tid not in eff_ranks:
                            continue
                        capped_rank = max(PriorityTier.P1.rank, eff_ranks[src_tid])
                        src_order_rank = rank_map.get(src_tid, 999_999)
                        cand = (capped_rank, src_order_rank, src_tid)
                        if best_cand is None or cand < best_cand:
                            best_cand = cand
                if best_cand is None:
                    continue
                best_rank, best_src_rank, best_src_tid = best_cand
                prev_inh = inherited.get(tid)
                new_inh = (PriorityTier(f"P{best_rank}"), best_src_tid, best_src_rank)
                if prev_inh is None or (best_rank, best_src_rank, best_src_tid) < (
                    prev_inh[0].rank,
                    prev_inh[2],
                    prev_inh[1],
                ):
                    inherited[tid] = new_inh
                    if best_rank < eff_ranks.get(tid, PriorityTier.P3.rank):
                        eff_ranks[tid] = best_rank
                    changed = True
            if not changed:
                break
        return inherited

    def _run_gap_plan(
        self,
        ordered_decls: Sequence[_TaskDemandDeclaration],
        opportunistic_tasks: set[str],
        universal_tasks: set[str],
    ) -> TopologicalGapPlan:
        demands_map = {d.task_id: dict(d.demands) for d in ordered_decls}
        priority_order = [d.task_id for d in ordered_decls]
        source_to_ds = {
            d.task_id: d.demand_source
            for d in ordered_decls
            if d.demand_source is not None
        }
        res_keys = {
            d.task_id
            for d in ordered_decls
            if d.establishes_reservation
            and (d.demand_source is None or d.demand_source not in NON_RESERVATION_DEMAND_SOURCES)
            and d.task_id not in opportunistic_tasks
        }
        return compute_topological_net_gaps(
            self._projection,
            demands_by_source=demands_map,
            inventory=self._stock,
            in_production=self._in_progress,
            guild_orders_completed_today=self._guild_orders_completed_today,
            guild_has_recommended_city=self._guild_has_recommended_city,
            guild_allow_non_recommended_fallback=self._guild_allow_non_recommended_fallback,
            recipes=self._recipes,
            source_priority_order=priority_order,
            source_to_demand_source=source_to_ds,
            reservation_sources_override=res_keys,
            opportunistic_free_only_sources=opportunistic_tasks,
            universal_request_sources=universal_tasks,
            seed_stock_cap=self._seed_stock_cap,
        )

    def recompute(self) -> TopologicalGapPlan:
        """确定性全量重算库存预留、自由库存、优先级继承插队、四层 DAG 净缺口及 6 类不可满足阻塞原因。"""
        ordered_decls, opportunistic_tasks, universal_tasks, tier_meta = (
            self._ordered_active_declarations()
        )
        plan = self._run_gap_plan(ordered_decls, opportunistic_tasks, universal_tasks)
        inherited_tiers = self._derive_request_queue_inheritance(plan, ordered_decls, tier_meta)
        if inherited_tiers:
            reordered_decls, opp2, univ2, tier_meta2 = self._ordered_active_declarations(
                inherited_tiers=inherited_tiers
            )
            if [d.task_id for d in reordered_decls] != [d.task_id for d in ordered_decls]:
                ordered_decls = reordered_decls
                opportunistic_tasks = opp2
                universal_tasks = univ2
                tier_meta = tier_meta2
                plan = self._run_gap_plan(ordered_decls, opportunistic_tasks, universal_tasks)
            else:
                tier_meta = tier_meta2

        self._inherited_request_tiers = dict(inherited_tiers)
        self._active_requests_snapshot = tuple(
            ResourceRequestView(
                task_id=d.task_id,
                demand_source=d.demand_source,
                demands=dict(d.demands),
                establishes_reservation=bool(
                    d.establishes_reservation
                    and (
                        d.demand_source is None
                        or d.demand_source not in NON_RESERVATION_DEMAND_SOURCES
                    )
                    and d.task_id not in opportunistic_tasks
                ),
                own_tier=tier_meta[d.task_id][0],
                effective_tier=tier_meta[d.task_id][1],
                inherited_from=tier_meta[d.task_id][2],
                queue_rank=idx,
            )
            for idx, d in enumerate(ordered_decls)
        )
        self._gap_plan = plan
        self._item_block_reasons = self._compute_item_block_reasons(plan)
        if self._scheduler is not None:
            self._scheduler.sync_waiting_state_from_ledger()
        return plan

    def should_wake_requester(self, task_id: str) -> bool:
        """判断处于 `waiting_resource` 的任意资源请求任务当前是否已满足唤醒条件（整批凑齐 vs 单笔自由库存可达）。"""
        clean_tid = str(task_id or "").strip()
        decl = self._declarations.get(clean_tid)
        if decl is None or self._gap_plan is None:
            return False
        if clean_tid in self._no_progress_tasks:
            return False

        plan = self._gap_plan
        unmet = plan.unmet_by_source.get(clean_tid, {})
        if decl.require_full_completion:
            return len(unmet) == 0 and clean_tid in plan.evaluated_sources

        if decl.wake_bundles:
            # 多单面板：只要任意一笔未过滤子订单可由分配到的库存足额覆盖即可唤醒
            allocated = (
                plan.reservations_by_source.get(clean_tid, {})
                if decl.establishes_reservation
                else plan.consumed_by_source.get(clean_tid, {})
            )
            for bundle in decl.wake_bundles:
                if all(allocated.get(it, 0) >= qty for it, qty in bundle.items()):
                    return True
            return False

        if decl.establishes_reservation:
            return len(unmet) == 0 and clean_tid in plan.evaluated_sources

        consumed = plan.consumed_by_source.get(clean_tid, {})
        return any(consumed.get(it, 0) >= qty for it, qty in decl.demands.items())

    def should_wake_consumer(self, task_id: str) -> bool:
        """`should_wake_requester` 向后兼容别名。"""
        return self.should_wake_requester(task_id)

    def requester_unmet_reasons(self, task_id: str) -> dict[str, str]:
        """返回任意资源请求任务各未满足物品的原因码（6 类不可满足原因码或 `awaiting_supply`）。"""
        clean_tid = str(task_id or "").strip()
        if self._gap_plan is None:
            return {}
        unmet = self._gap_plan.unmet_by_source.get(clean_tid, {})
        if not unmet and clean_tid in self._no_progress_tasks:
            decl = self._declarations.get(clean_tid)
            if decl is not None:
                return {
                    item: UnsatisfiableReason.NO_PROGRESS.value
                    for item in decl.demands
                }
        out: dict[str, str] = {}
        for item in unmet:
            if clean_tid in self._no_progress_tasks:
                out[item] = UnsatisfiableReason.NO_PROGRESS.value
            elif item in self._item_block_reasons:
                out[item] = self._item_block_reasons[item].value
            else:
                out[item] = "awaiting_supply"
        if clean_tid in self._no_progress_tasks:
            decl = self._declarations.get(clean_tid)
            if decl is not None:
                for item in decl.demands:
                    if item in self._no_progress_items:
                        out.setdefault(item, UnsatisfiableReason.NO_PROGRESS.value)
        return out

    def consumer_unmet_reasons(self, task_id: str) -> dict[str, str]:
        """`requester_unmet_reasons` 向后兼容别名。"""
        return self.requester_unmet_reasons(task_id)

    def is_requester_deadlocked_for_wave(self, task_id: str) -> bool:
        """判断任意资源请求任务当前全部未满足缺口是否均已落入 6 类本波不可满足原因码。"""
        reasons = self.requester_unmet_reasons(task_id)
        return bool(reasons) and all(code != "awaiting_supply" for code in reasons.values())

    def is_consumer_deadlocked_for_wave(self, task_id: str) -> bool:
        """`is_requester_deadlocked_for_wave` 向后兼容别名。"""
        return self.is_requester_deadlocked_for_wave(task_id)

    def format_requester_wait_summary(self, task_id: str) -> str:
        clean_tid = str(task_id or "").strip()
        if self._gap_plan is None:
            return ""
        unmet = dict(self._gap_plan.unmet_by_source.get(clean_tid, {}))
        if not unmet and clean_tid in self._no_progress_tasks:
            decl = self._declarations.get(clean_tid)
            if decl is not None:
                unmet = dict(decl.demands)
        if not unmet:
            return ""
        reasons = self.requester_unmet_reasons(clean_tid)
        parts: list[str] = []
        for item, qty in unmet.items():
            code = reasons.get(item, "awaiting_supply")
            label = UNSATISFIABLE_REASON_LABELS.get(code, code)
            parts.append(f"{item}×{qty}（{label}）")
        return "等待物资：" + "、".join(parts)

    def format_consumer_wait_summary(self, task_id: str) -> str:
        """`format_requester_wait_summary` 向后兼容别名。"""
        return self.format_requester_wait_summary(task_id)

    def _matching_gap_items_for_supply_task(
        self,
        tdesc: TaskDescriptor,
        *,
        include_blocked: bool = False,
    ) -> list[str]:
        if self._gap_plan is None or tdesc.role not in (TaskRole.PRODUCER, TaskRole.GATHERER):
            return []
        plan = self._gap_plan
        candidate_gaps: dict[str, int] = {}
        for it, q in plan.factory_net_gaps.items():
            if q > 0:
                candidate_gaps[it] = q
        for it, cgap in plan.farm_crop_gaps.items():
            if cgap.net_gap > 0:
                candidate_gaps[it] = cgap.net_gap
        for it, q in plan.gatherable_net_gaps.items():
            if q > 0:
                candidate_gaps[it] = q

        matched: list[str] = []
        for item in candidate_gaps:
            if not include_blocked and item in self._item_block_reasons:
                continue
            node = self._recipes.get(item)
            if node is None:
                continue
            if self._does_supply_task_cover_item(tdesc, item, node):
                matched.append(item)
        matched.sort(key=lambda it: (plan.item_best_source_rank.get(it, 999_999), it))
        return matched

    def has_satisfiable_supply_work_for_task(self, tdesc: TaskDescriptor) -> bool:
        return len(self._matching_gap_items_for_supply_task(tdesc, include_blocked=False)) > 0

    def derive_supply_inheritance(
        self,
        tdesc: TaskDescriptor,
        *,
        consumer_tier_lookup: Callable[[str], PriorityTier] | None = None,
    ) -> SupplyInheritanceInfo | None:
        """纯函数实时派生上游产供任务所承接的可推进活跃缺口最高来源优先度与来源顺位。"""
        if self._gap_plan is None:
            return None
        items = self._matching_gap_items_for_supply_task(tdesc, include_blocked=False)
        if not items:
            return None

        plan = self._gap_plan
        rank_map = {src: idx for idx, src in enumerate(plan.evaluated_sources)}
        active_source_ids: list[str] = []
        seen_sources: set[str] = set()
        for item in items:
            for src_tid in plan.item_sources.get(item, ()):
                if src_tid == tdesc.task_id:
                    continue
                if src_tid in self._declarations and src_tid not in seen_sources:
                    seen_sources.add(src_tid)
                    active_source_ids.append(src_tid)

        if not active_source_ids:
            return None

        src_descs: dict[str, TaskDescriptor | None] = {}

        def _resolve_source_desc(task_id: str) -> TaskDescriptor | None:
            if task_id not in src_descs:
                src_descs[task_id] = self._registry.get_task(task_id)
            return src_descs[task_id]

        best_tuple: tuple[int, int, str] | None = None
        for src_tid in active_source_ids:
            if consumer_tier_lookup is not None:
                src_tier = consumer_tier_lookup(src_tid) or PriorityTier.P1
            else:
                src_desc = _resolve_source_desc(src_tid)
                src_tier = (
                    src_desc.default_tier
                    if src_desc is not None and src_desc.default_tier is not None
                    else PriorityTier.P1
                )
            inh_entry = self._inherited_request_tiers.get(src_tid)
            if inh_entry is not None and inh_entry[0].rank < src_tier.rank:
                src_tier = inh_entry[0]
            order_rank = rank_map.get(src_tid, 999_999)
            cand = (src_tier.rank, order_rank, src_tid)
            if best_tuple is None or cand < best_tuple:
                best_tuple = cand

        if best_tuple is None:
            return None

        best_tier_rank, best_order_rank, best_src_tid = best_tuple
        best_src_desc = _resolve_source_desc(best_src_tid)
        src_label = (
            (best_src_desc.group_display_name or best_src_desc.display_name)
            if best_src_desc is not None
            else best_src_tid
        )
        return SupplyInheritanceInfo(
            best_source_task_id=best_src_tid,
            source_display_name=src_label,
            best_source_tier=PriorityTier(f"P{best_tier_rank}"),
            best_source_order_rank=best_order_rank,
            demanded_items=tuple(items),
        )


__all__ = [
    "LedgerFreshness",
    "ResourceRequestView",
    "SharedResourceLedger",
    "SupplyInheritanceInfo",
    "UNSATISFIABLE_REASON_LABELS",
    "UnsatisfiableReason",
]
