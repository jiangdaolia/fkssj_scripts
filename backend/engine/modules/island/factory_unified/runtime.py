"""统一工厂排产会话内运行时状态容器与计数/队列维护 helper。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.core.demand_table import (
    OrderedDemandRow,
    PriorityDeductedDemandPlan,
)
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    collect_consumed_instant_refills,
    compute_factory_demand_plan,
    plan_empty_building_instant_topups,
)
from backend.engine.factory_progress_ledger import AccountFactoryProgressState
from backend.engine.modules.island.factory_unified.skip_gate import (
    extract_farm_seed_demands,
    resolve_active_demand_rows,
    resolve_disabled_regular_factories,
    resolve_regular_targets_from_projection,
)
from backend.engine.pipeline_types import FactoryPass2BuildingResult
from backend.engine.recipe_dag import (
    normalize_factory_to_official,
    normalize_factory_to_short,
)
from backend.engine.scheduling_projector import SchedulingProjection


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


class UnifiedProduceRuntime:
    """统一 4 步工厂排产闭环的会话内状态容器与账本/结果累加器。"""

    def __init__(
        self,
        ctx: TaskExecutionContext,
        *,
        proj: SchedulingProjection,
        state: AccountFactoryProgressState,
        task_id: str,
    ) -> None:
        fac = _fac_module()
        self.ctx = ctx
        self.proj = proj
        self.fac_proj = proj.factory
        self.state = state
        self.task_id = task_id

        self.stage1_factories = fac._resolve_factory_snapshots_fac(ctx)
        _, self.prior_observed, self.effective_instant_items = (
            fac._resolve_effective_instant_items(ctx)
        )
        fac._enrich_instant_items_from_daily_fac(ctx, state, self.effective_instant_items)
        self.newly_observed_instant: set[str] = set()

        self.raw_inventory: dict[str, int] = dict(state.dynamic.stock)
        for b_snap in self.stage1_factories.values():
            for it, qty in b_snap.stock.items():
                self.raw_inventory.setdefault(it, max(0, int(qty)))
        if ctx.ledger is not None:
            for it, qty in ctx.ledger.stock.items():
                self.raw_inventory[it] = max(0, int(qty))
        fac._merge_hud_basic_materials_into_inventory_fac(ctx, self.raw_inventory)

        self.in_progress_by_item: dict[str, int] = (
            dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
        )
        self.demand_rows: tuple[OrderedDemandRow, ...] = resolve_active_demand_rows(
            ctx, proj=proj
        )
        init_plan = self.current_demand_plan()
        self.order_demands: dict[str, int] = dict(init_plan.crafted_net_demands)
        self.order_item_priority: dict[str, int] = dict(init_plan.item_best_priority_rank)
        self.farm_seed_demands: dict[str, int] = extract_farm_seed_demands(
            self.demand_rows, init_plan, ctx.recipes
        )
        self.disabled_factories = resolve_disabled_regular_factories(
            proj, degradation=ctx.degradation
        )
        self.disabled_set = set(self.disabled_factories)

        self.prev_produce_out = ctx.get_module_output("island.factory:produce")
        prev_buildings_map = (
            self.prev_produce_out.get("buildings")
            if isinstance(self.prev_produce_out, Mapping)
            and isinstance(self.prev_produce_out.get("buildings"), Mapping)
            else {}
        )
        self.buildings_out: dict[str, FactoryPass2BuildingResult] = dict(
            prev_buildings_map
        )
        self.visited_order: list[str] = []
        self.visited_set: set[str] = set()
        self.instant_crafted_this_run: dict[str, int] = {}
        self.long_queued_this_run: dict[str, int] = {}
        self.instant_restocked_this_run: dict[str, int] = {}
        self.long_restocked_this_run: dict[str, int] = {}
        self.stock_capped_hit: set[str] = set()
        self.long_queued_items_hit: set[str] = set()
        self.shortage_items_hit: set[str] = set()
        self.shortage_modal_items_hit: set[str] = set()
        self.live_calibrated_items: set[str] = set()
        self.action_evidences: list[ActionEvidence] = []
        self.any_claimed_freed = False
        self.preempted_now = False
        self.consecutive_no_change = 0
        self.no_change_attempts = 0
        self.no_change_limit_hit = False
        self.seed_factory_plan_out: dict[str, Any] | None = None
        self.seed_factory_queued_out: dict[str, int] = {}

        self.empty_buildings: set[str] = set()
        self.non_empty_buildings: set[str] = set()
        self.slot1_blocked_buildings: set[str] = set()
        self.free_slots_by_building: dict[str, int] = {
            b: max(0, int(s.free_slots)) for b, s in self.stage1_factories.items()
        }
        self.queue_slots_by_building: dict[str, list[str]] = {}
        self.building_levels: dict[str, int] = {
            b: int(s.level)
            for b, s in self.stage1_factories.items()
            if s.level is not None
        }
        self.building_stock_by_building: dict[str, dict[str, int]] = {
            b: dict(s.stock) for b, s in self.stage1_factories.items() if s.stock
        }
        self.building_stock_cap: dict[str, int] = {
            b: int(s.stock_cap)
            for b, s in self.stage1_factories.items()
            if s.stock_cap is not None and int(s.stock_cap) > 0
        }
        self.unlocked_by_building: dict[str, set[str]] = {
            b: set(items)
            for b, items in fac._resolve_unlocked_items_by_building_fac(ctx).items()
        }
        for b, items in state.daily.unlocked_items_by_building.items():
            if b not in self.unlocked_by_building and items:
                self.unlocked_by_building[b] = set(items)

        self.pending_refill_empty_buildings: set[str] = set()
        # 仅记录因直接缺少不可产基础原料/农作物、实机缺料弹窗或连续无变化/复核上限而本轮不可恢复的回补厂（CODING_STANDARDS #1）
        self.refill_stalled_buildings: set[str] = set()
        self.instant_shortage_items_this_run: set[str] = set()

        self.first_pass_uncalibrated = (not state.dynamic.calibrated) or (
            state.dynamic.dirty_reason is not None
        )
        self.has_fresh_snapshot = fac._get_fresh_factory_snapshot_fac(ctx) is not None

    def record_no_change(self) -> bool:
        self.consecutive_no_change += 1
        self.no_change_attempts += 1
        if self.consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
            self.no_change_limit_hit = True
            return True
        return False

    def current_unlocked_map(self) -> dict[str, frozenset[str]]:
        out: dict[str, frozenset[str]] = {}
        for b, items in self.unlocked_by_building.items():
            if items:
                out[b] = frozenset(items)
        if self.visited_set:
            for node in self.ctx.recipes.values():
                if node.category != "crafted":
                    continue
                b = normalize_factory_to_official(node.building_official)
                if (
                    b
                    and b not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                    and b not in self.visited_set
                    and b not in out
                ):
                    out[b] = frozenset()
        return out

    def current_demand_plan(self) -> PriorityDeductedDemandPlan:
        """基于当前实时物理库存与在产，按 `demandPriority` 逐行抵扣模块需求表。"""
        return compute_factory_demand_plan(
            self.demand_rows,
            raw_inventory=self.raw_inventory,
            in_progress_by_item=self.in_progress_by_item,
            recipes=self.ctx.recipes,
        )

    def current_order_demands(self) -> dict[str, int]:
        if not self.fac_proj.demand_produce_enabled or not self.demand_rows:
            return {}
        return dict(self.current_demand_plan().crafted_net_demands)

    def current_farm_seed_demands(self) -> dict[str, int]:
        if not self.demand_rows:
            return {}
        return extract_farm_seed_demands(
            self.demand_rows, self.current_demand_plan(), self.ctx.recipes
        )

    def current_regular_targets(self) -> dict[str, int]:
        return resolve_regular_targets_from_projection(
            self.proj,
            self.ctx.recipes,
            unlocked_items_by_building=self.current_unlocked_map() or None,
            degradation=self.ctx.degradation,
        )

    def record_building_stock_snapshot(
        self,
        bldg: str,
        stock_map: Mapping[str, int] | None = None,
        stock_cap: int | None = None,
    ) -> None:
        """记录单座生产建筑的最新观测库存与上限，供收工独立发布波次级 `FACT_FACTORY_SNAPSHOT`。"""
        if stock_map:
            bucket = self.building_stock_by_building.setdefault(bldg, {})
            for item_name, qty in stock_map.items():
                clean_q = max(0, int(qty))
                bucket[str(item_name)] = clean_q
        if stock_cap is not None and int(stock_cap) > 0:
            prev = self.building_stock_cap.get(bldg)
            if prev is None or int(stock_cap) > prev:
                self.building_stock_cap[bldg] = int(stock_cap)

    def ensure_building_result(self, bldg: str) -> FactoryPass2BuildingResult:
        res = self.buildings_out.get(bldg)
        if res is None:
            res = FactoryPass2BuildingResult(
                official_name=bldg,
                short_name=normalize_factory_to_short(bldg),
                free_slots_after=self.free_slots_by_building.get(
                    bldg, DEFAULT_QUEUE_CAPACITY
                ),
            )
            self.buildings_out[bldg] = res
        return res

    def update_building_result(
        self, bldg: str, **changes: Any
    ) -> FactoryPass2BuildingResult:
        res = self.ensure_building_result(bldg)
        updated = replace(res, **changes)
        self.buildings_out[bldg] = updated
        return updated

    def record_instant_production(
        self, bldg: str, item_name: str, produced_qty: int
    ) -> None:
        if produced_qty <= 0:
            return
        b_res = self.ensure_building_result(bldg)
        mand_take = min(produced_qty, max(0, self.order_demands.get(item_name, 0)))
        idle_take = max(0, produced_qty - mand_take)
        if mand_take > 0:
            self.order_demands[item_name] = max(
                0, self.order_demands.get(item_name, 0) - mand_take
            )
            b_res.instant_mandatory_crafted[item_name] = (
                b_res.instant_mandatory_crafted.get(item_name, 0) + mand_take
            )
        if idle_take > 0:
            b_res.instant_idle_crafted[item_name] = (
                b_res.instant_idle_crafted.get(item_name, 0) + idle_take
            )
            self.instant_restocked_this_run[item_name] = (
                self.instant_restocked_this_run.get(item_name, 0) + idle_take
            )
        self.instant_crafted_this_run[item_name] = (
            self.instant_crafted_this_run.get(item_name, 0) + produced_qty
        )

    def record_long_queue(
        self,
        bldg: str,
        item_name: str,
        queued_qty: int,
        *,
        is_order: bool,
    ) -> None:
        if queued_qty <= 0:
            return
        b_res = self.ensure_building_result(bldg)
        if is_order or self.order_demands.get(item_name, 0) > 0:
            mand_take = (
                min(queued_qty, self.order_demands.get(item_name, 0))
                if self.order_demands.get(item_name, 0) > 0
                else queued_qty
            )
            idle_take = max(0, queued_qty - mand_take)
            if mand_take > 0:
                self.order_demands[item_name] = max(
                    0, self.order_demands.get(item_name, 0) - mand_take
                )
                b_res.long_mandatory_queued[item_name] = (
                    b_res.long_mandatory_queued.get(item_name, 0) + mand_take
                )
            if idle_take > 0:
                b_res.long_idle_queued[item_name] = (
                    b_res.long_idle_queued.get(item_name, 0) + idle_take
                )
                self.long_restocked_this_run[item_name] = (
                    self.long_restocked_this_run.get(item_name, 0) + idle_take
                )
        else:
            b_res.long_idle_queued[item_name] = (
                b_res.long_idle_queued.get(item_name, 0) + queued_qty
            )
            self.long_restocked_this_run[item_name] = (
                self.long_restocked_this_run.get(item_name, 0) + queued_qty
            )
        self.long_queued_this_run[item_name] = (
            self.long_queued_this_run.get(item_name, 0) + queued_qty
        )
        self.long_queued_items_hit.add(item_name)

    def enqueue_consumed_other_empty_refills(
        self,
        consumed: Mapping[str, int],
        *,
        current_building: str,
    ) -> tuple[str, ...]:
        if not consumed:
            return ()
        refill_plan = collect_consumed_instant_refills(
            consumed,
            current_building=current_building,
            current_inventory=self.raw_inventory,
            in_progress_by_item=self.in_progress_by_item,
            targets=self.current_regular_targets(),
            permanent_instant_items=self.effective_instant_items,
            empty_buildings=self.empty_buildings,
            recipes=self.ctx.recipes,
            disabled_factories=self.disabled_factories,
        )
        added: list[str] = []
        for other_b in refill_plan.other_empty_building_names:
            if other_b not in self.refill_stalled_buildings:
                self.pending_refill_empty_buildings.add(other_b)
                added.append(other_b)
        return tuple(added)

    def enqueue_unlocked_downstream_empty_instants(
        self,
        produced_items: Mapping[str, int],
        *,
        current_building: str,
    ) -> None:
        """若本厂新产出某项秒产，检查是否解锁了其他已访问空厂的下游已知秒产（跨厂级联秒产）。"""
        if not produced_items:
            return
        produced_keys = {k for k, v in produced_items.items() if v > 0}
        if not produced_keys:
            return
        # 若上游新产出了某项原料，解除本轮依赖该原料的秒产缺料跳过标记（CODING_STANDARDS #1）
        for blocked_it in list(self.instant_shortage_items_this_run):
            b_node = self.ctx.recipes.get(blocked_it)
            if b_node is not None and any(
                ing in produced_keys for ing, qty in b_node.ingredients if qty > 0
            ):
                self.instant_shortage_items_this_run.discard(blocked_it)
                src_b = normalize_factory_to_official(b_node.building_official)
                if src_b:
                    self.refill_stalled_buildings.discard(src_b)
        regular_targets = self.current_regular_targets()
        unlocked_map = self.current_unlocked_map() or None
        for other_b in list(self.empty_buildings):
            if (
                other_b == current_building
                or other_b in self.disabled_set
                or other_b in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                or other_b in self.refill_stalled_buildings
            ):
                continue
            acts = plan_empty_building_instant_topups(
                other_b,
                recipes=self.ctx.recipes,
                targets=regular_targets,
                raw_inventory=self.raw_inventory,
                in_progress_by_item=self.in_progress_by_item,
                permanent_instant_items=self.effective_instant_items,
                unlocked_items_by_building=unlocked_map,
                disabled_factories=self.disabled_factories,
                is_building_empty=True,
                stock_cap=self.proj.native_stock_cap,
                demand_rows=self.demand_rows,
                demand_produce_enabled=self.fac_proj.demand_produce_enabled,
            )
            for act in acts:
                node = self.ctx.recipes.get(act.item)
                if node is not None and any(
                    ing in produced_keys for ing, qty in node.ingredients if qty > 0
                ):
                    self.pending_refill_empty_buildings.add(other_b)
                    break
