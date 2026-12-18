"""统一常规生产建筑 4 步执行闭环与选种厂/兵工厂协同执行子模块（Issue #158 / ADR-0020）。

职责边界：
- 承载 `island.factory:produce` 的核心排产执行逻辑，合并原订单刚性排产与闲时全厂补库为单一闭环；
- 第 0 步：动态账本干净时基于 `should_skip_factory_visit(..., reserve_free_slots=0,
  respect_next_claim_at=True, fill_non_empty_instant_slots=True)` 执行 0 点击预判，
  核查选种厂/兵工厂无待排工作后直接返回全厂 `min(next_claim_at_ms)` 定点唤醒；
- 第 1 步：一圈单向 `<` 遍历（收可见「可领取」气泡 -> 选种厂三层/兵工厂 6 项专属处理 ->
  常规非空厂绝不取消原队、0 等待读已知队首或 5s 观察未知队首、记录 `next_claim_at_ms` 并在剩余空位
  补本厂秒产至 6/6 -> 常规空厂立即补满已知秒产并按详情卡同步成品与配方原料真值）；
- 第 2 步：按本次实际生产消耗原料，通过 `collect_consumed_instant_refills` 精准定向回补仍为空队列
  且低于目标水位的其他空厂秒产（未消耗秒产或仍够水位 0 额外绕厂）；
- 第 3 步：按 `order_empty_buildings_for_production` 排序空厂，单厂内动态重算排产直至
  `accumulated_s > 300s`、6/6 满槽、第 2~6 槽遇未知耗时即停或无更多可排项（第 1 槽未知等 5s：
  出队转永久秒产原地补满并按消耗回补他厂秒产后继续，仍在队列则 `remaining_s + 5.0` 入当日耗时表；
  已知耗时 0 等待直接排入），单厂收尾记录 `next_claim_at_ms`、剩余空位补本厂秒产至 6/6、
  消耗其他空厂秒产则立刻定向回补；
- 第 4 步：收工前顺手收 1 下可见「可领取」气泡、落盘三层进度账本、同步共享账本与快照并返回全厂最早唤醒点。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    EntryVerificationResult,
    FactScope,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.factory_production_planner import (
    DEFAULT_MIN_BATCH_DURATION_S,
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    collect_consumed_instant_refills,
    order_empty_buildings_for_production,
    plan_empty_building_instant_topups,
    plan_non_empty_building_instant_slot_fill,
    resolve_regular_factory_targets,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_bridge import (
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    apply_detail_card_truth_sync,
    compute_queue_next_claim_at_ms,
    record_building_action_mutation,
    should_skip_factory_visit,
)
from backend.engine.modules.island._factory_slot1_drain import (
    DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    DEFAULT_SLOT1_PROBE_POLL_S,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    live_now_ms,
    ocr_roi,
    parse_duration_seconds,
    parse_named_counts,
    raise_if_interrupted,
    sleep_interruptible,
)
from backend.engine.modules.island._vision_helpers import sleep_preemptible
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FactoryPass2BuildingResult,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    RecipeNode,
    normalize_factory_to_official,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class ProduceSkipCheckResult:
    """第 0 步 0 点击跳过预判结果。"""

    should_skip: bool
    reason: str
    next_wakeup_ms: int | None
    short_circuit_kind: Literal["none", "progress_skip", "full_slots"] = "none"


def resolve_disabled_regular_factories(
    proj: SchedulingProjection,
    *,
    degradation: Any = None,
) -> tuple[str, ...]:
    """返回配置禁用或会话降级的常规生产建筑官方名集合。"""
    disabled: set[str] = set()
    for policy in proj.factory.buildings:
        if policy.special_mode != "regular":
            continue
        if policy.is_disabled_for_regular_restock or not policy.produce_enabled:
            disabled.add(policy.official_name)
    if degradation is not None:
        for policy in proj.factory.buildings:
            if policy.special_mode == "regular" and degradation.is_building_degraded(
                policy.official_name
            ):
                disabled.add(policy.official_name)
    return tuple(sorted(disabled))


def resolve_regular_targets_from_projection(
    proj: SchedulingProjection,
    recipes: Mapping[str, RecipeNode],
    *,
    unlocked_items_by_building: Mapping[str, Collection[str]] | None = None,
    degradation: Any = None,
) -> dict[str, int]:
    """将 `SchedulingProjection` 桥接至 `resolve_regular_factory_targets` 单源计算常规厂目标水位。"""
    if not proj.factory.enabled or not proj.factory.produce_enabled:
        return {}
    disabled = resolve_disabled_regular_factories(proj, degradation=degradation)
    fw_stock = (
        int(proj.factory.fresh_water.effective_stock)
        if proj.factory.fresh_water.enabled
        else 0
    )
    return resolve_regular_factory_targets(
        recipes,
        unlocked_items_by_building=unlocked_items_by_building,
        disabled_factories=disabled,
        keep_stock=proj.factory.effective_keep_stock,
        fresh_water_stock=fw_stock,
        stock_cap=proj.native_stock_cap,
    )


def extract_order_demands_and_priorities(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """从共享需求账本提取 `(order_demands, order_item_priority, farm_seed_demands)`。"""
    order_demands: dict[str, int] = {}
    order_item_priority: dict[str, int] = {}
    farm_seed_demands: dict[str, int] = {}
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        plan = ctx.ledger.gap_plan
        for bldg_gaps in plan.factory_gaps_by_building.values():
            for item_name, qty in bldg_gaps.items():
                if int(qty) > 0:
                    order_demands[item_name] = order_demands.get(item_name, 0) + int(qty)
        for item_name, rank in plan.item_best_source_rank.items():
            order_item_priority[str(item_name)] = int(rank)
        farm_seed_demands = {
            gap.seed_item: gap.plots_needed
            for gap in plan.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }
    return order_demands, order_item_priority, farm_seed_demands


def compute_earliest_factory_wakeup_ms(
    state: AccountFactoryProgressState,
    *,
    extra_wakeups_ms: Sequence[int | None] = (),
) -> int | None:
    """汇总全厂所有非空队列的 `next_claim_at_ms` 及外部等待源，严格取 `min(...)`（CODING_STANDARDS #5）。"""
    candidates: list[int] = []
    for bldg in state.dynamic.buildings.values():
        if bldg.queue_slots and bldg.next_claim_at_ms is not None:
            candidates.append(int(bldg.next_claim_at_ms))
    for w in extra_wakeups_ms:
        if w is not None:
            candidates.append(int(w))
    return min(candidates) if candidates else None


def _has_special_building_pending_work(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
    stage1_factories: Mapping[str, FactoryBuildingSnapshot],
    raw_inventory: Mapping[str, int],
    reserved_inventory: Mapping[str, int],
    in_progress_by_item: Mapping[str, int],
    order_demands: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    now_ms: int,
) -> bool:
    """检查选种厂与兵工厂是否存在待排工作（有空槽且有计划动作，或已到 `next_claim_at_ms`）。"""
    from backend.engine.modules.island import factory as fac

    free_inv = {
        k: max(0, raw_inventory.get(k, 0) - reserved_inventory.get(k, 0))
        for k in (set(raw_inventory.keys()) | set(reserved_inventory.keys()))
    }

    for special_name in EXCLUDED_REGULAR_FACTORY_BUILDINGS:
        if ctx.degradation.is_building_degraded(special_name):
            continue
        policy = proj.factory.get_building(special_name)
        if policy is not None and not policy.produce_enabled:
            continue
        bldg_dyn = state.dynamic.buildings.get(special_name)
        bldg_snap = stage1_factories.get(special_name)
        if bldg_dyn is None and bldg_snap is None:
            continue
        if (
            bldg_dyn is not None
            and bldg_dyn.queue_slots
            and bldg_dyn.next_claim_at_ms is not None
            and now_ms >= bldg_dyn.next_claim_at_ms
        ):
            return True
        if bldg_dyn is not None:
            free_slots = max(0, bldg_dyn.queue_capacity - len(bldg_dyn.queue_slots))
        else:
            assert bldg_snap is not None
            free_slots = max(0, int(bldg_snap.free_slots))
        if free_slots <= 0:
            continue

        if special_name == "选种厂":
            unlocked_map = fac._resolve_unlocked_items_by_building_fac(ctx)
            unlocked_seeds = unlocked_map.get("选种厂") or state.daily.unlocked_items_by_building.get(
                "选种厂"
            )
            seed_gaps = {
                k: v
                for k, v in order_demands.items()
                if v > 0
                and ctx.recipes.get(k) is not None
                and ctx.recipes[k].building_official == "选种厂"
            }
            seed_plan = fac.build_seed_factory_three_tier_plan(
                ctx,
                seed_stock=free_inv,
                seed_in_production=in_progress_by_item,
                farm_seed_demands=farm_seed_demands,
                factory_seed_gaps=seed_gaps,
                unlocked_seeds=unlocked_seeds,
            )
            if any(entry.quantity > 0 for entry in seed_plan.entries):
                return True
        elif special_name == "兵工厂":
            arsenal_order = any(
                v > 0
                and ctx.recipes.get(k) is not None
                and ctx.recipes[k].building_official == "兵工厂"
                for k, v in order_demands.items()
            )
            if arsenal_order:
                return True
            arsenal_plan = plan_arsenal_factory_restock(
                proj,
                inventory=free_inv,
                in_production=in_progress_by_item,
            )
            if any(v > 0 for v in arsenal_plan.values()):
                return True

    return False


def evaluate_produce_skip_decision(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
) -> ProduceSkipCheckResult:
    """第 0 步：0 点击跳过预判（动态账本干净时 6/6 无预留 + `next_claim_at_ms` + 选种/兵工厂核查）。"""
    from backend.engine.modules.island import factory as fac

    now_ms = ctx.now_ms()
    stage1_factories = fac._resolve_factory_snapshots_fac(ctx)
    _, _, eff_instant = fac._resolve_effective_instant_items(ctx)
    fac._enrich_instant_items_from_daily_fac(ctx, state, eff_instant)
    order_demands, _, farm_seed_demands = extract_order_demands_and_priorities(ctx)
    reserved_inv = fac._reserved_inventory_fac(ctx)

    raw_inv: dict[str, int] = dict(state.dynamic.stock)
    for b_snap in stage1_factories.values():
        for it, qty in b_snap.stock.items():
            raw_inv.setdefault(it, max(0, int(qty)))
    if ctx.ledger is not None:
        for it, qty in ctx.ledger.stock.items():
            raw_inv[it] = max(0, int(qty))
    fac._merge_hud_basic_materials_into_inventory_fac(ctx, raw_inv)

    in_prog: dict[str, int] = (
        dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
    )
    for b_state in state.dynamic.buildings.values():
        if b_state.queue_slots:
            counts: dict[str, int] = {}
            for s_it in b_state.queue_slots:
                counts[s_it] = counts.get(s_it, 0) + 1
            for s_it, cnt in counts.items():
                in_prog[s_it] = max(in_prog.get(s_it, 0), cnt)

    # 1. 动态账本已校准且未标脏：走 #156 升级的 should_skip_factory_visit 精确预判
    if state.dynamic.calibrated and state.dynamic.dirty_reason is None:
        unlocked_map: dict[str, Collection[str]] | None = None
        if state.daily.unlocked_items_by_building:
            unlocked_map = {
                b: tuple(items)
                for b, items in state.daily.unlocked_items_by_building.items()
            }
        regular_targets = resolve_regular_targets_from_projection(
            proj,
            ctx.recipes,
            unlocked_items_by_building=unlocked_map,
            degradation=ctx.degradation,
        )
        merged_targets: dict[str, int] = dict(regular_targets)
        if proj.factory.demand_produce_enabled:
            disabled_set = set(
                resolve_disabled_regular_factories(proj, degradation=ctx.degradation)
            )
            for item_name, need_qty in order_demands.items():
                if need_qty <= 0:
                    continue
                node = ctx.recipes.get(item_name)
                if node is None or node.category != "crafted":
                    continue
                bldg = normalize_factory_to_official(node.building_official)
                if (
                    not bldg
                    or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                    or bldg in disabled_set
                ):
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else proj.native_stock_cap
                )
                cur_total = raw_inv.get(item_name, 0) + in_prog.get(item_name, 0)
                order_target = min(cap, cur_total + need_qty)
                if order_target > merged_targets.get(item_name, 0):
                    merged_targets[item_name] = order_target

        target_items_by_building: dict[str, list[str]] = {}
        for item_name in sorted(merged_targets):
            node = ctx.recipes.get(item_name)
            bldg = (
                normalize_factory_to_official(node.building_official)
                if node is not None
                else ""
            )
            if bldg:
                target_items_by_building.setdefault(bldg, []).append(item_name)
        # 确保已记录的非空常规厂也被检查 next_claim_at_ms，即使当前 targets 恰好全满足
        disabled_set = set(
            resolve_disabled_regular_factories(proj, degradation=ctx.degradation)
        )
        for bldg_name, b_state in state.dynamic.buildings.items():
            if (
                bldg_name not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                and bldg_name not in disabled_set
                and bldg_name not in target_items_by_building
                and b_state.queue_slots
            ):
                target_items_by_building[bldg_name] = []

        decision = should_skip_factory_visit(
            state,
            now_ms=now_ms,
            target_items_by_building={
                b: tuple(items) for b, items in target_items_by_building.items()
            },
            stock_targets=merged_targets,
            available_inventory=raw_inv,
            recipes=ctx.recipes,
            observed_instant_items=eff_instant,
            reserve_free_slots=0,
            respect_next_claim_at=True,
            fill_non_empty_instant_slots=True,
        )
        if decision.should_skip and not _has_special_building_pending_work(
            ctx,
            state,
            proj=proj,
            stage1_factories=stage1_factories,
            raw_inventory=raw_inv,
            reserved_inventory=reserved_inv,
            in_progress_by_item=in_prog,
            order_demands=order_demands,
            farm_seed_demands=farm_seed_demands,
            now_ms=now_ms,
        ):
            earliest_wake = compute_earliest_factory_wakeup_ms(
                state, extra_wakeups_ms=(decision.next_wakeup_ms,)
            )
            return ProduceSkipCheckResult(
                should_skip=True,
                reason=decision.reason,
                next_wakeup_ms=earliest_wake,
                short_circuit_kind="progress_skip",
            )
        return ProduceSkipCheckResult(
            should_skip=False,
            reason=decision.reason,
            next_wakeup_ms=decision.next_wakeup_ms,
            short_circuit_kind="none",
        )

    # 2. 兼容未校准动态账本的满槽 0 点击短路（全厂 6/6 满槽、无待领、且无订单秒产缺口）
    schedulable_snaps = [
        snap
        for name, snap in stage1_factories.items()
        if (not ctx.degradation.is_building_degraded(name))
        and (
            (proj.factory.get_building(name) is None)
            or proj.factory.get_building(name).produce_enabled  # type: ignore[union-attr]
        )
    ]
    has_mandatory_instant_gaps = any(
        qty > 0 and item_name in eff_instant
        for item_name, qty in order_demands.items()
    )
    if (
        schedulable_snaps
        and all(snap.free_slots == 0 for snap in schedulable_snaps)
        and not any(snap.claimed_finished for snap in schedulable_snaps)
        and not has_mandatory_instant_gaps
    ):
        earliest_wake = compute_earliest_factory_wakeup_ms(state)
        return ProduceSkipCheckResult(
            should_skip=True,
            reason="all_factories_full_6_of_6",
            next_wakeup_ms=earliest_wake,
            short_circuit_kind="full_slots",
        )

    return ProduceSkipCheckResult(
        should_skip=False,
        reason="calibration_required",
        next_wakeup_ms=None,
        short_circuit_kind="none",
    )


class _FactoryRingNavigator:
    """工厂单向 `<`（或配置方向）环状导航共享封装（去重切厂、收气泡与标题解析）。"""

    def __init__(
        self,
        ctx: TaskExecutionContext,
        *,
        initial_frame: CapturedFrame,
        initial_building: str | None,
        initial_level: int | None,
        initial_raw_title: str,
        loop_direction: str,
        proj: SchedulingProjection,
    ) -> None:
        self.ctx = ctx
        self.frame: CapturedFrame = initial_frame
        self.building: str | None = initial_building
        self.level: int | None = initial_level
        self.raw_title: str = initial_raw_title
        self.loop_direction = loop_direction
        self.proj = proj
        self.preempted: bool = False

    def _collect_allowed_for(self, building: str | None) -> bool:
        if not building:
            return bool(self.proj.factory.gain_enabled)
        policy = self.proj.factory.get_building(building)
        if policy is not None:
            return bool(policy.collect_enabled)
        return bool(self.proj.factory.gain_enabled)

    def claim_visible_bubble(self) -> None:
        from backend.engine.modules.island import factory as fac

        if self.building is None:
            return
        updated = fac._claim_visible_bubble_before_leave_fac(
            self.ctx,
            self.frame,
            official_name=self.building,
            collect_allowed=self._collect_allowed_for(self.building),
            label_prefix="task_produce",
        )
        if updated is not None:
            self.frame = updated

    def step_once(self, *, stage_prefix: str = "task_produce", claim_before_leave: bool = True) -> bool:
        from backend.engine.modules.island import factory as fac

        raise_if_interrupted(self.ctx)  # type: ignore[arg-type]
        if self.ctx.should_preempt():
            self.preempted = True
            return False
        if claim_before_leave:
            self.claim_visible_bubble()
        if not fac._step_factory_ring_common(
            self.ctx,
            self.loop_direction,
            frame=self.frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            return False
        nxt_frame = capture_frame(self.ctx)  # type: ignore[arg-type]
        fac._dismiss_shortage_modal_fac(
            self.ctx, nxt_frame, label="stage3_6_shortage_modal_close"
        )
        title_lines = ocr_roi(
            self.ctx, nxt_frame, fac.FACTORY_TITLE_ROI, roi_name="factory_title"  # type: ignore[arg-type]
        )
        official_name, level, raw_title = fac.parse_factory_title(title_lines)
        self.frame = nxt_frame
        self.building = official_name
        self.level = level
        self.raw_title = raw_title
        return True

    def navigate_to(
        self,
        target_building: str,
        *,
        ring_size_hint: int = 15,
        stage_prefix: str = "task_produce",
    ) -> bool:
        from backend.engine.modules.island import factory as fac

        if self.building == target_building:
            return True
        max_steps = max(fac.MAX_FACTORY_LOOP_STEPS, max(1, ring_size_hint) + 2)
        for _ in range(max_steps):
            if not self.step_once(stage_prefix=stage_prefix, claim_before_leave=True):
                return False
            if self.building == target_building:
                return True
        return self.building == target_building


def _read_monotonic_s(ctx: TaskExecutionContext) -> float | None:
    ports = getattr(ctx, "ports", None)
    clock = getattr(ports, "clock", None) if ports is not None else None
    mono_fn = getattr(clock, "monotonic", None)
    if callable(mono_fn):
        try:
            return float(mono_fn())
        except Exception:
            return None
    return None


def _read_detail_card_truth(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    node: RecipeNode,
    *,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
) -> tuple[int | None, dict[str, int], int | None]:
    """读取当前已选配方格的 `FACTORY_DETAIL_ROI` + `FACTORY_INGREDIENTS_ROI`，同步物理真值。

    返回 `(observed_stock, observed_ingredients, observed_cap)`。
    """
    from backend.engine.modules.island import factory as fac

    detail_lines = ocr_roi(
        ctx, frame, fac.FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail"  # type: ignore[arg-type]
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx, frame, fac.FACTORY_DETAIL_ROI, roi_name="factory_detail"  # type: ignore[arg-type]
        )
    obs_stock = fac.parse_detail_stock_quantity(detail_lines)
    obs_cap = fac.parse_detail_stock_cap(detail_lines)

    ing_lines = ocr_roi(
        ctx, frame, fac.FACTORY_INGREDIENTS_ROI, roi_name="factory_recipe_ingredients"  # type: ignore[arg-type]
    )
    obs_ings = fac.parse_recipe_ingredient_stocks(ing_lines, node)

    if obs_stock is not None:
        clean_s = max(0, int(obs_stock))
        raw_inventory[node.item] = clean_s
        if ctx.ledger is not None:
            ctx.observe_live_stock(node.item, clean_s)
    if obs_ings:
        for ing_name, qty in obs_ings.items():
            clean_q = max(0, int(qty))
            raw_inventory[ing_name] = clean_q
            if ctx.ledger is not None:
                ctx.observe_live_stock(ing_name, clean_q)
    if obs_stock is not None or obs_ings:
        if obs_stock is not None:
            apply_detail_card_truth_sync(
                state,
                item=node.item,
                observed_stock=obs_stock,
                observed_ingredients=obs_ings or None,
            )
        else:
            for ing_name, qty in obs_ings.items():
                state.dynamic.stock[ing_name] = max(0, int(qty))

    return obs_stock, obs_ings, obs_cap


def _observe_building_panel_queue(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    official_name: str,
    ordered_recipes: Sequence[RecipeNode],
    level: int | None,
    first_pass_inspect_cells: bool,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
) -> tuple[
    CapturedFrame,
    list[tuple[str, Any, Any]],
    set[str],
    list[str | None] | None,
    dict[str, int],
    int,
    float | None,
    dict[str, int],
    int | None,
]:
    """观测当前常规厂面板的已解锁绿格、自匹配模板、6 槽在产队列与第 1 槽倒计时。"""
    from backend.engine.modules.island import factory as fac

    green_cells = fac.detect_unlocked_green_recipe_cells(frame.frame_bgr)
    templates: list[tuple[str, Any, Any]] = []
    bldg_unlocked: set[str] = set()
    bldg_stock: dict[str, int] = {}
    bldg_stock_cap: int | None = None
    latest_frame = frame

    if green_cells and ordered_recipes:
        for r, c, _gr in green_cells:
            slot_idx = r * 5 + c
            if slot_idx >= len(ordered_recipes):
                continue
            rec_node = ordered_recipes[slot_idx]
            bldg_unlocked.add(rec_node.item)
            cell_img = frame.frame_bgr[
                fac.FACTORY_RECIPE_ROW_Y1S[r] : fac.FACTORY_RECIPE_ROW_Y2S[r],
                fac.FACTORY_RECIPE_COL_X1S[c] : fac.FACTORY_RECIPE_COL_X2S[c],
            ]
            extracted = fac.extract_degreened_recipe_template(cell_img)
            if extracted is not None:
                templates.append((rec_node.item, extracted[0], extracted[1]))

            if first_pass_inspect_cells:
                fac.click_factory_recipe_slot(
                    ctx,
                    c,
                    r,
                    label=f"task_produce:inspect_recipe:{official_name}:{rec_node.item}",
                )
                det_frame = capture_frame(ctx)  # type: ignore[arg-type]
                latest_frame = det_frame
                obs_s, _obs_ings, obs_cap = _read_detail_card_truth(
                    ctx,
                    det_frame,
                    rec_node,
                    state=state,
                    raw_inventory=raw_inventory,
                )
                if obs_s is not None:
                    bldg_stock[rec_node.item] = obs_s
                if obs_cap is not None and (bldg_stock_cap is None or obs_cap > bldg_stock_cap):
                    bldg_stock_cap = obs_cap
    else:
        for rec_node in ordered_recipes:
            if rec_node.unlock_level is None or (
                level is not None and rec_node.unlock_level <= level
            ):
                bldg_unlocked.add(rec_node.item)
        detail_lines = ocr_roi(
            ctx, latest_frame, fac.FACTORY_DETAIL_ROI, roi_name="factory_detail"  # type: ignore[arg-type]
        )
        parsed_det = fac.parse_factory_detail_stock(detail_lines)
        for item_name, qty in parsed_det.items():
            clean_q = max(0, int(qty))
            bldg_stock[item_name] = clean_q
            raw_inventory[item_name] = clean_q
            state.dynamic.stock[item_name] = clean_q
            if ctx.ledger is not None:
                ctx.observe_live_stock(item_name, clean_q)
        obs_cap = fac.parse_detail_stock_cap(detail_lines)
        if obs_cap is not None:
            bldg_stock_cap = obs_cap

    slot_items: list[str | None] | None = None
    bldg_in_progress: dict[str, int] = {}
    if templates:
        slot_items = fac.identify_queue_slots_self_referenced(
            latest_frame.frame_bgr, templates
        )
        for s_it in slot_items:
            if s_it is not None:
                bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
    else:
        queue_lines = ocr_roi(
            ctx, latest_frame, fac.FACTORY_QUEUE_ROI, roi_name="factory_queue"  # type: ignore[arg-type]
        )
        bldg_in_progress = parse_named_counts(queue_lines)

    matched_cnt = sum(bldg_in_progress.values())
    queue_occupied = min(
        DEFAULT_QUEUE_CAPACITY,
        max(matched_cnt, fac._observed_queue_occupied_fac(ctx, latest_frame)),
    )

    slot1_remaining_s: float | None = None
    if queue_occupied > 0:
        cd_text = " ".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,
                latest_frame,
                fac.FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
            )
        )
        cd_raw = parse_duration_seconds(cd_text) if cd_text.strip() else 0
        if cd_raw > 0:
            slot1_remaining_s = float(cd_raw)

    return (
        latest_frame,
        templates,
        bldg_unlocked,
        slot_items,
        bldg_in_progress,
        queue_occupied,
        slot1_remaining_s,
        bldg_stock,
        bldg_stock_cap,
    )


def _expand_queue_slots(
    slot_items: Sequence[str | None] | None,
    bldg_in_progress: Mapping[str, int],
    *,
    queue_occupied: int = 0,
) -> tuple[str, ...]:
    target_occ = min(DEFAULT_QUEUE_CAPACITY, max(0, int(queue_occupied)))
    if slot_items is not None:
        resolved = [str(s) for s in slot_items if s is not None]
        if resolved:
            while len(resolved) < target_occ:
                resolved.append("__unknown__")
            return tuple(resolved[:DEFAULT_QUEUE_CAPACITY])
    expanded: list[str] = []
    for item_name, qty in bldg_in_progress.items():
        expanded.extend([str(item_name)] * max(0, int(qty)))
    while len(expanded) < target_occ:
        expanded.append("__unknown__")
    return tuple(expanded[:DEFAULT_QUEUE_CAPACITY])


def _click_and_probe_slot1_unknown(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    already_selected: bool,
    raw_inventory: dict[str, int],
    reserved_inventory: Mapping[str, int],
    live_calibrated_items: set[str],
    probe_timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_interval_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> tuple[
    Literal[
        "crafted_instant",
        "queued_long",
        "queue_full",
        "stock_cap",
        "shortage",
        "already_satisfied",
        "no_change",
        "preempted",
    ],
    float | None,
    float | None,
    ActionEvidence | None,
    CapturedFrame,
]:
    """空厂第 1 槽未知耗时探测：点 1 下后最多等 5 秒。

    - 5 秒内出队（队列归零 / 印刷体库存增长 / ≤5s 倒计时）→ 返回 `("crafted_instant", 0.0, None, ev, frame)`；
    - 5 秒后仍在队列 → 读倒计时算出单件真实耗时 `remaining_s + waited_s`（缺失按配方原始耗时或 300s 兜底），
      写入 `daily.observed_effective_durations_s` 并标记当日非秒产，返回 `("queued_long", unit_dur_s, rem_s, ev, frame)`；
    - 严禁依赖「可领取」气泡判秒产，保持 50ms 软抢占与人工退让硬中断。
    """
    from backend.engine.modules.island import factory as fac

    fac._select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", None, None, None, detail_frame

    pre_obs_stock, _pre_ings, _pre_cap = _read_detail_card_truth(
        ctx, detail_frame, node, state=state, raw_inventory=raw_inventory
    )
    gate = fac.check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=raw_inventory,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    if gate in ("already_satisfied", "stock_cap", "shortage"):
        return gate, None, None, None, detail_frame

    # 详情卡真值同步后再次核对自由可用库存（防扣预留后原料不足）
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        free_avail = max(
            0, raw_inventory.get(ing_name, 0) - reserved_inventory.get(ing_name, 0)
        )
        if free_avail < int(req_qty):
            return "shortage", None, None, None, detail_frame

    pre_detail_qty, pre_detail_fracs = fac._extract_detail_fingerprint_fac(
        ctx, detail_frame
    )
    if pre_detail_qty is None:
        pre_detail_qty = pre_obs_stock
    pre_visual_slots = fac.count_visual_occupied_queue_slots(detail_frame.frame_bgr)
    pre_queue_count = fac._observed_queue_occupied_fac(ctx, detail_frame)

    fac._safe_click_fac(
        ctx,
        fac.FACTORY_PRODUCE_BTN_PT[0],
        fac.FACTORY_PRODUCE_BTN_PT[1],
        label=f"stage4:produce:{official_name}:{node.item}",
        safe_radius_px=6.0,
        settle_s=0.0,
    )
    safe_settle = fac._post_click_settle_s_fac(ctx)
    if safe_settle > 0.0:
        sleep_interruptible(ctx, safe_settle)  # type: ignore[arg-type]

    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, post_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", None, None, None, post_frame

    toast_text = "".join(
        line.text
        for line in ocr_roi(
            ctx, post_frame, fac.FACTORY_TOAST_ROI, roi_name="factory_toast"  # type: ignore[arg-type]
        )
    )
    if "队列已满" in toast_text:
        return "queue_full", None, None, None, post_frame
    if "库存已达上限" in toast_text or "已达上限" in toast_text:
        return "stock_cap", None, None, None, post_frame

    def _inspect_probe_frame(
        f: CapturedFrame,
    ) -> tuple[int, int, int | None, tuple[tuple[int, int], ...], str, bool]:
        s1_text = " ".join(
            line.text.strip()
            for line in ocr_roi(
                ctx, f, fac.FACTORY_SLOT1_COUNTDOWN_ROI, roi_name="factory_slot1_countdown"  # type: ignore[arg-type]
            )
        )
        r_secs = parse_duration_seconds(s1_text) if s1_text else 0
        q_cnt = fac._observed_queue_occupied_fac(ctx, f)
        d_qty, d_fracs = fac._extract_detail_fingerprint_fac(ctx, f)
        c_text = "".join(
            line.text
            for line in ocr_roi(
                ctx, f, fac.FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
            )
        )
        has_claim = ("可领取" in c_text) or ("领取" in c_text)
        return r_secs, q_cnt, d_qty, d_fracs, s1_text, has_claim

    rem_secs, post_q_cnt, post_detail_qty, post_detail_fracs, slot1_text, has_claim_ui = (
        _inspect_probe_frame(post_frame)
    )
    post_visual_slots = fac.count_visual_occupied_queue_slots(post_frame.frame_bgr)
    queue_increased = post_q_cnt > pre_queue_count or post_visual_slots > pre_visual_slots
    post_stock_increased = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty > pre_detail_qty
    )
    is_short_cd = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    has_long_cd = rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    detail_changed = (
        (
            pre_detail_qty is not None
            and post_detail_qty is not None
            and post_detail_qty != pre_detail_qty
        )
        or (
            bool(pre_detail_fracs)
            and bool(post_detail_fracs)
            and post_detail_fracs != pre_detail_fracs
        )
    )

    def _finish_instant(
        ev_frame: CapturedFrame,
        *,
        short_rem: int,
        has_claim: bool,
        before_txt: str,
    ) -> tuple[
        Literal["crafted_instant"],
        float,
        None,
        ActionEvidence,
        CapturedFrame,
    ]:
        if short_rem > 0 and not has_claim and not post_stock_increased:
            sleep_interruptible(ctx, float(short_rem))  # type: ignore[arg-type]
        final_f = ev_frame
        if has_claim:
            fac._click_verified_fac(
                ctx,
                ev_frame,
                anchor_name="factory_claimable",
                expected_pt=fac.FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"stage4:instant_claim:{official_name}:{node.item}",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
            final_f = capture_frame(ctx)  # type: ignore[arg-type]
        produced = max(1, node.yield_per_batch)
        fac._confirm_instant_permanent_fac(ctx, state, node.item)
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=produced,
            observed_queue_slots=(),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "crafted_instant",
            0.0,
            None,
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 第 1 槽探测确认秒产 {node.item}×{produced}",
                before=before_txt or "idle",
                after="instant_confirmed",
                delta=produced,
                frame_id=final_f.frame_id,
            ),
            final_f,
        )

    # 即时确认秒产（短倒计时或自身印刷体库存增长，严禁仅靠可领取气泡）
    if pre_queue_count == 0 and (post_stock_increased or is_short_cd):
        return _finish_instant(
            post_frame, short_rem=rem_secs, has_claim=has_claim_ui, before_txt=slot1_text
        )

    if not (has_long_cd or queue_increased or detail_changed):
        return "no_change", None, None, None, post_frame

    # 第 1 槽未知耗时等待最多 5.0 秒探测（仅在开启探测/真机节奏时等待；离线无探测直接判非秒产）
    waited_s = 0.0
    latest_f = post_frame
    final_rem_secs = rem_secs
    final_q_cnt = max(post_q_cnt, 1 if rem_secs > 0 else 0)

    if fac._is_instant_probe_enabled_fac(ctx):
        timeout = max(0.0, float(probe_timeout_s))
        step_poll = max(0.1, float(poll_interval_s))
        start_mono = _read_monotonic_s(ctx)
        slept_acc = 0.0
        while True:
            now_mono = _read_monotonic_s(ctx) if start_mono is not None else None
            real_elapsed = (
                max(0.0, now_mono - start_mono)
                if (start_mono is not None and now_mono is not None)
                else 0.0
            )
            effective_elapsed = max(real_elapsed, slept_acc)
            remaining_wait = timeout - effective_elapsed
            if remaining_wait <= 1e-6:
                waited_s = timeout
                break
            step_s = min(step_poll, remaining_wait)
            if sleep_preemptible(ctx, step_s):
                return "preempted", None, None, None, latest_f
            slept_acc += step_s
            waited_s = max(real_elapsed, slept_acc)

            poll_f = capture_frame(ctx)  # type: ignore[arg-type]
            latest_f = poll_f
            if fac._dismiss_shortage_modal_fac(
                ctx, poll_f, label="stage3_6_shortage_modal_close"
            ):
                return "shortage", None, None, None, poll_f

            (
                p_rem,
                p_q_cnt,
                p_detail_qty,
                _p_fracs,
                p_slot1_text,
                p_has_claim,
            ) = _inspect_probe_frame(poll_f)
            eff_p_q = max(p_q_cnt, 1 if p_rem > 0 else 0)
            p_stock_inc = (
                pre_detail_qty is not None
                and p_detail_qty is not None
                and p_detail_qty > pre_detail_qty
            )
            p_is_short = 0 < p_rem <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
            p_emptied = eff_p_q == 0

            if p_emptied or p_stock_inc or p_is_short:
                post_stock_increased = p_stock_inc
                return _finish_instant(
                    poll_f,
                    short_rem=p_rem if p_is_short else 0,
                    has_claim=p_has_claim,
                    before_txt=p_slot1_text,
                )

            final_rem_secs = p_rem
            final_q_cnt = eff_p_q

    # 5 秒后仍在队列（或离线无探测模式）-> 确认非秒产，算单件真实耗时写入当日表
    if final_rem_secs > 0:
        unit_duration_s = float(final_rem_secs) + waited_s
        rem_out_s: float | None = float(final_rem_secs)
    elif node.duration_seconds is not None and node.duration_seconds > 0:
        unit_duration_s = float(node.duration_seconds)
        rem_out_s = unit_duration_s
    else:
        unit_duration_s = float(DEFAULT_MISSING_COUNTDOWN_FALLBACK_S)
        rem_out_s = unit_duration_s

    fac._confirm_long_non_instant_fac(ctx, state, node.item, unit_duration_s)
    produced = max(1, node.yield_per_batch)
    record_building_action_mutation(
        state,
        building=official_name,
        item=node.item,
        is_instant=False,
        now_ms=ctx.now_ms(),
        slot1_remaining_s=rem_out_s,
        recipes=ctx.recipes,
        ingredients=dict(node.ingredients),
    )
    persist_factory_progress_state(ctx, state)
    return (
        "queued_long",
        unit_duration_s,
        rem_out_s,
        ActionEvidence(
            kind="factory_long_queued",
            summary=f"{official_name} 第 1 槽探测确认非秒产入队 {node.item}×{produced}（单件 {unit_duration_s:.0f}s）",
            before=pre_queue_count,
            after=final_q_cnt,
            delta=produced,
            frame_id=latest_f.frame_id,
        ),
        latest_f,
    )


def _click_queue_single_no_probe(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    already_selected: bool,
    raw_inventory: dict[str, int],
    reserved_inventory: Mapping[str, int],
    live_calibrated_items: set[str],
    allow_instant_promotion: bool = False,
) -> tuple[
    Literal[
        "crafted_instant",
        "queued_long",
        "queue_full",
        "stock_cap",
        "shortage",
        "already_satisfied",
        "no_change",
        "preempted",
    ],
    float | None,
    ActionEvidence | None,
    CapturedFrame,
]:
    """零探测等待单次排入 1 件（用于已知耗时非秒产、第 2~6 槽未知项、非空厂空位补秒产）。"""
    from backend.engine.modules.island import factory as fac

    fac._select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", None, None, detail_frame

    pre_obs_stock, _pre_ings, _pre_cap = _read_detail_card_truth(
        ctx, detail_frame, node, state=state, raw_inventory=raw_inventory
    )
    gate = fac.check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=raw_inventory,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    if gate in ("already_satisfied", "stock_cap", "shortage"):
        return gate, None, None, detail_frame

    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        free_avail = max(
            0, raw_inventory.get(ing_name, 0) - reserved_inventory.get(ing_name, 0)
        )
        if free_avail < int(req_qty):
            return "shortage", None, None, detail_frame

    pre_detail_qty, pre_detail_fracs = fac._extract_detail_fingerprint_fac(
        ctx, detail_frame
    )
    if pre_detail_qty is None:
        pre_detail_qty = pre_obs_stock
    pre_visual_slots = fac.count_visual_occupied_queue_slots(detail_frame.frame_bgr)
    pre_queue_count = fac._observed_queue_occupied_fac(ctx, detail_frame)

    fac._safe_click_fac(
        ctx,
        fac.FACTORY_PRODUCE_BTN_PT[0],
        fac.FACTORY_PRODUCE_BTN_PT[1],
        label=f"stage4:produce:{official_name}:{node.item}",
        safe_radius_px=6.0,
        settle_s=0.0,
    )
    safe_settle = fac._post_click_settle_s_fac(ctx)
    if safe_settle > 0.0:
        sleep_interruptible(ctx, safe_settle)  # type: ignore[arg-type]

    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, post_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", None, None, post_frame

    toast_text = "".join(
        line.text
        for line in ocr_roi(
            ctx, post_frame, fac.FACTORY_TOAST_ROI, roi_name="factory_toast"  # type: ignore[arg-type]
        )
    )
    if "队列已满" in toast_text:
        return "queue_full", None, None, post_frame
    if "库存已达上限" in toast_text or "已达上限" in toast_text:
        return "stock_cap", None, None, post_frame

    slot1_text = " ".join(
        line.text.strip()
        for line in ocr_roi(
            ctx, post_frame, fac.FACTORY_SLOT1_COUNTDOWN_ROI, roi_name="factory_slot1_countdown"  # type: ignore[arg-type]
        )
    )
    rem_secs = parse_duration_seconds(slot1_text) if slot1_text else 0
    post_q_cnt = fac._observed_queue_occupied_fac(ctx, post_frame)
    post_visual_slots = fac.count_visual_occupied_queue_slots(post_frame.frame_bgr)
    post_detail_qty, post_detail_fracs = fac._extract_detail_fingerprint_fac(
        ctx, post_frame
    )

    queue_increased = post_q_cnt > pre_queue_count or post_visual_slots > pre_visual_slots
    post_stock_increased = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty > pre_detail_qty
    )
    is_short_cd = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    has_long_cd = rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    detail_changed = (
        (
            pre_detail_qty is not None
            and post_detail_qty is not None
            and post_detail_qty != pre_detail_qty
        )
        or (
            bool(pre_detail_fracs)
            and bool(post_detail_fracs)
            and post_detail_fracs != pre_detail_fracs
        )
    )

    if allow_instant_promotion and pre_queue_count == 0 and (post_stock_increased or is_short_cd):
        produced = max(1, node.yield_per_batch)
        fac._confirm_instant_permanent_fac(ctx, state, node.item)
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=produced,
            observed_queue_slots=(),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "crafted_instant",
            0.0,
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 秒产瞬领 {node.item}×{produced}",
                before=slot1_text or "idle",
                after="claimed",
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
            post_frame,
        )

    if has_long_cd or queue_increased or detail_changed:
        produced = max(1, node.yield_per_batch)
        rem_float = float(rem_secs) if rem_secs > 0 else None
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=False,
            now_ms=ctx.now_ms(),
            slot1_remaining_s=rem_float,
            recipes=ctx.recipes,
            ingredients=dict(node.ingredients),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "queued_long",
            rem_float,
            ActionEvidence(
                kind="factory_long_queued",
                summary=f"{official_name} 排入队列 {node.item}×{produced}",
                before=pre_queue_count,
                after=max(post_q_cnt, post_visual_slots, pre_queue_count + 1),
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
            post_frame,
        )

    return "no_change", None, None, post_frame


async def execute_unified_factory_produce(
    ctx: TaskExecutionContext,
    *,
    entry: EntryVerificationResult,
    task_id: str,
) -> TaskExecutionDraft:
    """执行统一 4 步工厂排产闭环（常规厂统一规划 + 选种厂三层 + 兵工厂 6 项水位）。"""
    from backend.engine.modules.island import factory as fac

    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    proj = fac._resolve_projection_fac(ctx)
    fac_proj = proj.factory
    state = resolve_factory_progress_state(ctx)
    fac._sync_factory_daily_calibration_fac(ctx, state)

    ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
    short_circuit_kind = str(ps.get("short_circuit") or "")

    # ── 第 0 步：0 点击跳过分支 ──────────────────────────────────────────
    if short_circuit_kind in ("progress_skip", "full_slots"):
        next_wakeup_ms = ps.get("next_wakeup_ms")
        skipped_reason = str(ps.get("skipped_reason") or short_circuit_kind)
        _, _, eff_instant = fac._resolve_effective_instant_items(ctx)
        order_demands, _, _ = extract_order_demands_and_priorities(ctx)
        pending_long = {
            k: v for k, v in order_demands.items() if v > 0 and k not in eff_instant
        }
        if ctx.ledger is not None:
            free_map = {
                b_name: max(0, b_state.queue_capacity - len(b_state.queue_slots))
                for b_name, b_state in state.dynamic.buildings.items()
            }
            if not free_map:
                for snap in ps.get("schedulable_snaps") or ():
                    free_map[snap.official_name] = snap.free_slots
            ctx.ledger.set_inventory_snapshot(
                free_slots_by_building=free_map or None,
                effective_instant_items=eff_instant,
            )
            if ctx.ledger.has_active_declaration(task_id):
                ctx.ledger.revoke_resource_request(task_id)
        ctx.set_module_output(
            "island.factory:produce",
            {
                "pass2_short_circuited": True,
                "instant_crafted": {},
                "long_queued": {},
                "instant_restocked": {},
                "long_restocked": {},
                "total_restocked": 0,
                "pending_unmet_gaps": dict(pending_long),
                "nextWakeupMs": next_wakeup_ms,
                "skippedReason": skipped_reason,
            },
        )
        now_ms = ctx.now_ms()
        if (
            short_circuit_kind == "progress_skip"
            and next_wakeup_ms is not None
            and int(next_wakeup_ms) > now_ms
        ):
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=int(next_wakeup_ms),
                persistent=False,
                wait_summary=f"全厂未到下次领取时间且无待排空厂，0 点击定点等待（{skipped_reason}）",
                claimed_made_progress=False,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason=(
                f"工厂进度账本推算全厂未到期且无待排工作，0 点击跳过（{skipped_reason}）"
                if short_circuit_kind == "progress_skip"
                else "全部可排产工厂 6 槽已满且无秒产缺口，零点击短路跳过"
            ),
        )

    # ── 初始化工作态（严格区分物理总库存 raw_inventory 与高优预留 reserved_inventory） ──
    stage1_factories = fac._resolve_factory_snapshots_fac(ctx)
    _, prior_observed, effective_instant_items = fac._resolve_effective_instant_items(ctx)
    fac._enrich_instant_items_from_daily_fac(ctx, state, effective_instant_items)
    newly_observed_instant: set[str] = set()

    reserved_inventory: dict[str, int] = fac._reserved_inventory_fac(ctx)
    raw_inventory: dict[str, int] = dict(state.dynamic.stock)
    for b_snap in stage1_factories.values():
        for it, qty in b_snap.stock.items():
            raw_inventory.setdefault(it, max(0, int(qty)))
    if ctx.ledger is not None:
        for it, qty in ctx.ledger.stock.items():
            raw_inventory[it] = max(0, int(qty))
    fac._merge_hud_basic_materials_into_inventory_fac(ctx, raw_inventory)

    in_progress_by_item: dict[str, int] = (
        dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
    )
    order_demands, order_item_priority, farm_seed_demands = (
        extract_order_demands_and_priorities(ctx)
    )
    disabled_factories = resolve_disabled_regular_factories(
        proj, degradation=ctx.degradation
    )
    disabled_set = set(disabled_factories)

    prev_produce_out = ctx.get_module_output("island.factory:produce")
    prev_buildings_map = (
        prev_produce_out.get("buildings")
        if isinstance(prev_produce_out, Mapping)
        and isinstance(prev_produce_out.get("buildings"), Mapping)
        else {}
    )
    buildings_out: dict[str, FactoryPass2BuildingResult] = dict(prev_buildings_map)
    visited_order: list[str] = []
    visited_set: set[str] = set()
    instant_crafted_this_run: dict[str, int] = {}
    long_queued_this_run: dict[str, int] = {}
    instant_restocked_this_run: dict[str, int] = {}
    long_restocked_this_run: dict[str, int] = {}
    stock_capped_hit: set[str] = set()
    long_queued_items_hit: set[str] = set()
    shortage_items_hit: set[str] = set()
    live_calibrated_items: set[str] = set()
    action_evidences: list[ActionEvidence] = []
    any_claimed_freed = False
    preempted_now = False
    consecutive_no_change = 0
    no_change_attempts = 0
    no_change_limit_hit = False
    seed_factory_plan_out: dict[str, Any] | None = None
    seed_factory_queued_out: dict[str, int] = {}

    # 建筑级运行时跟踪
    empty_buildings: set[str] = set()
    non_empty_buildings: set[str] = set()
    slot1_blocked_buildings: set[str] = set()
    free_slots_by_building: dict[str, int] = {
        b: max(0, int(s.free_slots)) for b, s in stage1_factories.items()
    }
    queue_slots_by_building: dict[str, list[str]] = {}
    building_levels: dict[str, int] = {
        b: int(s.level) for b, s in stage1_factories.items() if s.level is not None
    }
    unlocked_by_building: dict[str, set[str]] = {
        b: set(items) for b, items in fac._resolve_unlocked_items_by_building_fac(ctx).items()
    }
    for b, items in state.daily.unlocked_items_by_building.items():
        if b not in unlocked_by_building and items:
            unlocked_by_building[b] = set(items)

    pending_refill_empty_buildings: set[str] = set()
    refill_stalled_buildings: set[str] = set()

    first_pass_uncalibrated = (not state.dynamic.calibrated) or (
        state.dynamic.dirty_reason is not None
    )
    has_fresh_snapshot = fac._get_fresh_factory_snapshot_fac(ctx) is not None

    def _record_no_change() -> bool:
        nonlocal consecutive_no_change, no_change_attempts, no_change_limit_hit
        consecutive_no_change += 1
        no_change_attempts += 1
        if consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
            no_change_limit_hit = True
            return True
        return False

    def _current_unlocked_map() -> dict[str, frozenset[str]]:
        out: dict[str, frozenset[str]] = {}
        for b, items in unlocked_by_building.items():
            if items:
                out[b] = frozenset(items)
        # 未在当前环中出现的常规厂（如未建造）在已完成首圈后映射为空集
        if visited_set:
            for node in ctx.recipes.values():
                if node.category != "crafted":
                    continue
                b = normalize_factory_to_official(node.building_official)
                if (
                    b
                    and b not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                    and b not in visited_set
                    and b not in out
                ):
                    out[b] = frozenset()
        return out

    def _current_regular_targets() -> dict[str, int]:
        return resolve_regular_targets_from_projection(
            proj,
            ctx.recipes,
            unlocked_items_by_building=_current_unlocked_map() or None,
            degradation=ctx.degradation,
        )

    def _ensure_building_result(bldg: str) -> FactoryPass2BuildingResult:
        res = buildings_out.get(bldg)
        if res is None:
            res = FactoryPass2BuildingResult(
                official_name=bldg,
                short_name=normalize_factory_to_short(bldg),
                free_slots_after=free_slots_by_building.get(
                    bldg, DEFAULT_QUEUE_CAPACITY
                ),
            )
            buildings_out[bldg] = res
        return res

    def _update_building_result(bldg: str, **changes: Any) -> FactoryPass2BuildingResult:
        res = _ensure_building_result(bldg)
        updated = replace(res, **changes)
        buildings_out[bldg] = updated
        return updated

    def _record_instant_production(
        bldg: str,
        item_name: str,
        produced_qty: int,
    ) -> None:
        if produced_qty <= 0:
            return
        b_res = _ensure_building_result(bldg)
        mand_take = min(produced_qty, max(0, order_demands.get(item_name, 0)))
        idle_take = max(0, produced_qty - mand_take)
        if mand_take > 0:
            order_demands[item_name] = max(0, order_demands.get(item_name, 0) - mand_take)
            b_res.instant_mandatory_crafted[item_name] = (
                b_res.instant_mandatory_crafted.get(item_name, 0) + mand_take
            )
        if idle_take > 0:
            b_res.instant_idle_crafted[item_name] = (
                b_res.instant_idle_crafted.get(item_name, 0) + idle_take
            )
            instant_restocked_this_run[item_name] = (
                instant_restocked_this_run.get(item_name, 0) + idle_take
            )
        instant_crafted_this_run[item_name] = (
            instant_crafted_this_run.get(item_name, 0) + produced_qty
        )

    def _record_long_queue(
        bldg: str,
        item_name: str,
        queued_qty: int,
        *,
        is_order: bool,
    ) -> None:
        if queued_qty <= 0:
            return
        b_res = _ensure_building_result(bldg)
        if is_order or order_demands.get(item_name, 0) > 0:
            mand_take = (
                min(queued_qty, order_demands.get(item_name, 0))
                if order_demands.get(item_name, 0) > 0
                else queued_qty
            )
            idle_take = max(0, queued_qty - mand_take)
            if mand_take > 0:
                order_demands[item_name] = max(
                    0, order_demands.get(item_name, 0) - mand_take
                )
                b_res.long_mandatory_queued[item_name] = (
                    b_res.long_mandatory_queued.get(item_name, 0) + mand_take
                )
            if idle_take > 0:
                b_res.long_idle_queued[item_name] = (
                    b_res.long_idle_queued.get(item_name, 0) + idle_take
                )
                long_restocked_this_run[item_name] = (
                    long_restocked_this_run.get(item_name, 0) + idle_take
                )
        else:
            b_res.long_idle_queued[item_name] = (
                b_res.long_idle_queued.get(item_name, 0) + queued_qty
            )
            long_restocked_this_run[item_name] = (
                long_restocked_this_run.get(item_name, 0) + queued_qty
            )
        long_queued_this_run[item_name] = (
            long_queued_this_run.get(item_name, 0) + queued_qty
        )
        long_queued_items_hit.add(item_name)

    def _enqueue_consumed_other_empty_refills(
        consumed: Mapping[str, int],
        *,
        current_building: str,
    ) -> tuple[str, ...]:
        if not consumed:
            return ()
        refill_plan = collect_consumed_instant_refills(
            consumed,
            current_building=current_building,
            current_inventory=raw_inventory,
            in_progress_by_item=in_progress_by_item,
            targets=_current_regular_targets(),
            permanent_instant_items=effective_instant_items,
            empty_buildings=empty_buildings,
            recipes=ctx.recipes,
            disabled_factories=disabled_factories,
        )
        added: list[str] = []
        for other_b in refill_plan.other_empty_building_names:
            if other_b not in refill_stalled_buildings:
                pending_refill_empty_buildings.add(other_b)
                added.append(other_b)
        return tuple(added)

    def _enqueue_unlocked_downstream_empty_instants(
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
        regular_targets = _current_regular_targets()
        unlocked_map = _current_unlocked_map() or None
        for other_b in list(empty_buildings):
            if (
                other_b == current_building
                or other_b in disabled_set
                or other_b in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                or other_b in refill_stalled_buildings
            ):
                continue
            acts = plan_empty_building_instant_topups(
                other_b,
                recipes=ctx.recipes,
                targets=regular_targets,
                raw_inventory=raw_inventory,
                in_progress_by_item=in_progress_by_item,
                permanent_instant_items=effective_instant_items,
                unlocked_items_by_building=unlocked_map,
                disabled_factories=disabled_factories,
                is_building_empty=True,
                stock_cap=proj.native_stock_cap,
                order_demands=order_demands if fac_proj.demand_produce_enabled else None,
            )
            for act in acts:
                node = ctx.recipes.get(act.item)
                if node is not None and any(
                    ing in produced_keys for ing, qty in node.ingredients if qty > 0
                ):
                    pending_refill_empty_buildings.add(other_b)
                    break

    def _top_up_empty_building_instants(
        official_name: str,
        navigator: _FactoryRingNavigator,
        *,
        scroll_state: dict[str, bool] | None = None,
        already_selected_item: str | None = None,
    ) -> tuple[int, dict[str, int], dict[str, int]]:
        """在当前已打开的空队列常规厂内，调用 `plan_empty_building_instant_topups` 原地补满已知秒产。

        返回 `(总产出件数, 实际消耗原料映射, 实际产出明细映射)`。
        """
        nonlocal preempted_now, consecutive_no_change, no_change_attempts, no_change_limit_hit

        if official_name not in empty_buildings or official_name in slot1_blocked_buildings:
            return 0, {}, {}

        bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, official_name)
        local_scroll = scroll_state if scroll_state is not None else {"row3": False}
        total_crafted = 0
        consumed_total: dict[str, int] = {}
        produced_total: dict[str, int] = {}
        attempted_items: set[str] = set()
        cur_selected = already_selected_item

        for _ in range(max(1, len(bldg_ordered)) + 2):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if preempted_now or no_change_limit_hit or ctx.should_preempt():
                if ctx.should_preempt():
                    preempted_now = True
                break
            if official_name in slot1_blocked_buildings or official_name not in empty_buildings:
                break

            regular_targets = _current_regular_targets()
            actions = plan_empty_building_instant_topups(
                official_name,
                recipes=ctx.recipes,
                targets=regular_targets,
                raw_inventory=raw_inventory,
                in_progress_by_item=in_progress_by_item,
                permanent_instant_items=effective_instant_items,
                unlocked_items_by_building=_current_unlocked_map() or None,
                disabled_factories=disabled_factories,
                is_building_empty=True,
                stock_cap=proj.native_stock_cap,
                order_demands=order_demands if fac_proj.demand_produce_enabled else None,
            )
            next_action = next(
                (a for a in actions if a.item not in attempted_items and a.quantity > 0),
                None,
            )
            if next_action is None:
                break

            attempted_items.add(next_action.item)
            node = ctx.recipes.get(next_action.item)
            if node is None:
                continue
            slot_idx = fac.resolve_recipe_slot_index(
                node, ordered_recipes=bldg_ordered, fallback_idx=0
            )
            cap = (
                min(node.stock_cap, proj.native_stock_cap)
                if node.stock_cap > 0
                else proj.native_stock_cap
            )
            target_cap = min(cap, max(next_action.target, 1))

            # 先选格（若已选中同品则 0 额外选格）并试读详情卡，判断走定拍稳点批量模式还是极简离线逐次模式
            fac._select_recipe_slot_fac(
                ctx,
                official_name=official_name,
                node=node,
                slot_fallback_idx=slot_idx,
                is_instant_mode=True,
                ordered_recipes=bldg_ordered,
                scroll_state=local_scroll,
                already_selected=(cur_selected == node.item),
            )
            cur_selected = node.item
            det_frame = capture_frame(ctx)  # type: ignore[arg-type]
            navigator.frame = det_frame
            obs_stock, _obs_ings, _obs_cap = _read_detail_card_truth(
                ctx, det_frame, node, state=state, raw_inventory=raw_inventory
            )

            # 按详情卡最新物理真值同步订单净缺口（防止库存覆写已满足订单时仍盲点生产）
            if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
                live_order_gap = max(
                    0, int(ctx.ledger.gap_plan.factory_net_gaps.get(node.item, 0))
                )
                if node.item in order_demands and live_order_gap < order_demands[node.item]:
                    order_demands[node.item] = live_order_gap

            # 按详情卡最新物理真值与最新订单净缺口重算当前净缺口
            cur_raw = raw_inventory.get(node.item, 0)
            base_t = min(max(0, int(regular_targets.get(node.item, 0))), cap)
            ord_t = (
                min(cap, cur_raw + order_demands.get(node.item, 0))
                if (fac_proj.demand_produce_enabled and order_demands.get(node.item, 0) > 0)
                else 0
            )
            target_cap = max(base_t, ord_t)
            fresh_need = max(0, target_cap - cur_raw)
            if fresh_need <= 0:
                if cur_raw >= cap:
                    stock_capped_hit.add(node.item)
                continue

            if obs_stock is not None:
                local_instant_out: dict[str, int] = {}
                b_delta, b_outcome, b_frame, b_preempt = (
                    fac._batch_instant_craft_in_place_fac(
                        ctx,
                        state,
                        official_name=official_name,
                        node=node,
                        cap=target_cap,
                        target_need=fresh_need,
                        act_idx=slot_idx,
                        already_selected=True,
                        ordered_recipes=bldg_ordered,
                        scroll_state=local_scroll,
                        total_locked={},
                        working_inventory=raw_inventory,
                        free_slots_by_building=free_slots_by_building,
                        slot1_blocked_buildings=slot1_blocked_buildings,
                        live_calibrated_items=live_calibrated_items,
                        instant_restocked=local_instant_out,
                        action_evidences=action_evidences,
                        effective_instant_items=effective_instant_items,
                        prior_observed=prior_observed,
                        newly_observed_instant=newly_observed_instant,
                        label_prefix="task_produce",
                    )
                )
                if b_frame is not None:
                    navigator.frame = b_frame
                if b_delta > 0:
                    consecutive_no_change = 0
                    total_crafted += b_delta
                    produced_total[node.item] = produced_total.get(node.item, 0) + b_delta
                    _record_instant_production(official_name, node.item, b_delta)
                    effective_instant_items.update(state.permanent.permanent_instant_items)
                    for ing_name, req_qty in node.ingredients:
                        if req_qty > 0:
                            consumed_total[ing_name] = (
                                consumed_total.get(ing_name, 0) + b_delta * int(req_qty)
                            )
                if b_preempt or b_outcome == "preempted":
                    preempted_now = True
                    break
                if b_outcome in ("demoted_long", "slot1_blocked"):
                    empty_buildings.discard(official_name)
                    non_empty_buildings.add(official_name)
                    slot1_blocked_buildings.add(official_name)
                    break
                if b_outcome == "stock_cap":
                    stock_capped_hit.add(node.item)
                    raw_inventory[node.item] = max(raw_inventory.get(node.item, 0), target_cap)
                elif b_outcome == "shortage":
                    shortage_items_hit.add(node.item)
                elif b_outcome == "no_change":
                    if _record_no_change():
                        break
            else:
                # 极简离线夹具（详情卡无数字）：逐件安全点击秒产并严格校验正交证据
                yield_per = max(1, node.yield_per_batch)
                clicks_needed = math.ceil(fresh_need / yield_per)
                already_sel = True
                for _ in range(clicks_needed):
                    if preempted_now or no_change_limit_hit or ctx.should_preempt():
                        if ctx.should_preempt():
                            preempted_now = True
                        break
                    if fac._compute_max_affordable_fac(node, raw_inventory, {}) < 1:
                        break
                    outcome, obs_flag, ev = fac._try_click_produce_once_fac(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=slot_idx,
                        is_instant_mode=True,
                        ordered_recipes=bldg_ordered,
                        scroll_state=local_scroll,
                        live_calibrated_items=live_calibrated_items,
                        working_stock=raw_inventory,
                        working_stock_is_raw=True,
                        already_selected=already_sel,
                    )
                    already_sel = True
                    if outcome == "preempted":
                        preempted_now = True
                        break
                    if outcome == "already_satisfied":
                        break
                    if outcome == "shortage":
                        shortage_items_hit.add(node.item)
                        break
                    if outcome == "queue_full":
                        free_slots_by_building[official_name] = 0
                        empty_buildings.discard(official_name)
                        non_empty_buildings.add(official_name)
                        break
                    if outcome == "stock_cap":
                        stock_capped_hit.add(node.item)
                        break
                    if outcome == "no_change":
                        if _record_no_change():
                            break
                        continue
                    consecutive_no_change = 0
                    if ev is not None:
                        action_evidences.append(ev)
                    fac._deduct_ingredients_fac(node, raw_inventory)
                    for ing_name, req_qty in node.ingredients:
                        if req_qty > 0:
                            consumed_total[ing_name] = (
                                consumed_total.get(ing_name, 0) + int(req_qty)
                            )
                    produced = max(1, node.yield_per_batch)
                    if outcome == "crafted_instant":
                        raw_inventory[node.item] = raw_inventory.get(node.item, 0) + produced
                        total_crafted += produced
                        produced_total[node.item] = (
                            produced_total.get(node.item, 0) + produced
                        )
                        _record_instant_production(official_name, node.item, produced)
                        if obs_flag and node.item not in prior_observed:
                            effective_instant_items.add(node.item)
                            newly_observed_instant.add(node.item)
                            b_res_inst = _ensure_building_result(official_name)
                            if node.item not in b_res_inst.newly_observed_instant_items:
                                _update_building_result(
                                    official_name,
                                    newly_observed_instant_items=(
                                        *b_res_inst.newly_observed_instant_items,
                                        node.item,
                                    ),
                                )
                    else:
                        # 意外入队变为非空厂
                        in_progress_by_item[node.item] = (
                            in_progress_by_item.get(node.item, 0) + produced
                        )
                        q_list = queue_slots_by_building.setdefault(official_name, [])
                        q_list.append(node.item)
                        free_slots_by_building[official_name] = max(
                            0, DEFAULT_QUEUE_CAPACITY - len(q_list)
                        )
                        empty_buildings.discard(official_name)
                        non_empty_buildings.add(official_name)
                        _record_long_queue(official_name, node.item, produced, is_order=False)
                        break

        return total_crafted, consumed_total, produced_total

    def _fill_non_empty_building_instant_slots(
        official_name: str,
        navigator: _FactoryRingNavigator,
        *,
        scroll_state: dict[str, bool] | None = None,
    ) -> dict[str, int]:
        """非空厂利用剩余空位（直到 6/6）补排本厂低于水位的已知秒产，绝不取消原队。"""
        nonlocal preempted_now, consecutive_no_change, no_change_attempts, no_change_limit_hit

        cur_slots = queue_slots_by_building.setdefault(official_name, [])
        occupied = len(cur_slots)
        if occupied <= 0 or occupied >= DEFAULT_QUEUE_CAPACITY:
            return {}

        regular_targets = _current_regular_targets()
        fill_actions = plan_non_empty_building_instant_slot_fill(
            official_name,
            occupied_slots=occupied,
            recipes=ctx.recipes,
            targets=regular_targets,
            raw_inventory=raw_inventory,
            reserved_inventory=reserved_inventory,
            in_progress_by_item=in_progress_by_item,
            permanent_instant_items=effective_instant_items,
            unlocked_items_by_building=_current_unlocked_map() or None,
            disabled_factories=disabled_factories,
            queue_capacity=DEFAULT_QUEUE_CAPACITY,
            stock_cap=proj.native_stock_cap,
        )
        if not fill_actions:
            return {}

        bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, official_name)
        local_scroll = scroll_state if scroll_state is not None else {"row3": False}
        consumed: dict[str, int] = {}

        for action in fill_actions:
            if (
                preempted_now
                or no_change_limit_hit
                or len(cur_slots) >= DEFAULT_QUEUE_CAPACITY
            ):
                break
            node = ctx.recipes.get(action.item)
            if node is None:
                continue
            slot_idx = fac.resolve_recipe_slot_index(
                node, ordered_recipes=bldg_ordered, fallback_idx=0
            )
            already_sel = False
            for _ in range(action.quantity):
                if (
                    preempted_now
                    or no_change_limit_hit
                    or len(cur_slots) >= DEFAULT_QUEUE_CAPACITY
                ):
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                outcome, _rem_s, ev, post_f = _click_queue_single_no_probe(
                    ctx,
                    state,
                    official_name=official_name,
                    node=node,
                    slot_fallback_idx=slot_idx,
                    ordered_recipes=bldg_ordered,
                    scroll_state=local_scroll,
                    already_selected=already_sel,
                    raw_inventory=raw_inventory,
                    reserved_inventory=reserved_inventory,
                    live_calibrated_items=live_calibrated_items,
                    allow_instant_promotion=False,
                )
                navigator.frame = post_f
                already_sel = True
                if outcome == "preempted":
                    preempted_now = True
                    break
                if outcome == "queue_full":
                    free_slots_by_building[official_name] = 0
                    break
                if outcome in ("stock_cap", "shortage", "already_satisfied"):
                    if outcome == "stock_cap":
                        stock_capped_hit.add(node.item)
                    elif outcome == "shortage":
                        shortage_items_hit.add(node.item)
                    break
                if outcome == "no_change":
                    if _record_no_change():
                        break
                    continue

                consecutive_no_change = 0
                if ev is not None:
                    action_evidences.append(ev)
                fac._deduct_ingredients_fac(node, raw_inventory)
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        consumed[ing_name] = consumed.get(ing_name, 0) + int(req_qty)
                produced = max(1, node.yield_per_batch)
                in_progress_by_item[node.item] = (
                    in_progress_by_item.get(node.item, 0) + produced
                )
                cur_slots.append(node.item)
                free_slots_by_building[official_name] = max(
                    0, DEFAULT_QUEUE_CAPACITY - len(cur_slots)
                )
                _record_long_queue(official_name, node.item, produced, is_order=False)

        # 同步非空厂空位补排后的队列快照（秒产在 compute_queue_next_claim_at_ms 中耗时 0，不拉长 next_claim_at_ms）
        prev_b = state.dynamic.buildings.get(official_name)
        slot1_rem = prev_b.slot1_remaining_s if prev_b is not None else None
        prev_next_claim = prev_b.next_claim_at_ms if prev_b is not None else None
        recomputed_claim = (
            prev_next_claim
            if prev_next_claim is not None
            else compute_queue_next_claim_at_ms(
                now_ms=ctx.now_ms(),
                queue_slots=tuple(cur_slots),
                slot1_remaining_s=slot1_rem,
                daily=state.daily,
                permanent_instant_items=effective_instant_items,
                recipes=ctx.recipes,
            )
        )
        state.dynamic.buildings[official_name] = BuildingQueueState(
            official_name=official_name,
            queue_slots=tuple(cur_slots),
            slot1_remaining_s=slot1_rem,
            recorded_at_ms=ctx.now_ms(),
            queue_capacity=DEFAULT_QUEUE_CAPACITY,
            level=building_levels.get(official_name),
            next_claim_at_ms=recomputed_claim,
        )
        persist_factory_progress_state(ctx, state)
        _update_building_result(
            official_name,
            free_slots_after=free_slots_by_building.get(official_name, 0),
        )
        return consumed

    def _drain_consumed_empty_instant_refills(
        navigator: _FactoryRingNavigator,
    ) -> None:
        """按消耗精准定向回补仍为空队列且低于目标水位的其他空厂秒产（无消耗 0 点击）。"""
        nonlocal preempted_now

        max_refill_hops = max(12, 3 * max(1, len(visited_order)))
        for _ in range(max_refill_hops):
            if preempted_now or no_change_limit_hit or not pending_refill_empty_buildings:
                break
            # 过滤出仍然为空、未停滞、且当前确实有低于水位秒产可补的厂
            regular_targets = _current_regular_targets()
            eligible_refills: list[str] = []
            for cand_b in list(pending_refill_empty_buildings):
                if (
                    cand_b not in empty_buildings
                    or cand_b in disabled_set
                    or cand_b in refill_stalled_buildings
                ):
                    pending_refill_empty_buildings.discard(cand_b)
                    continue
                plan_acts = plan_empty_building_instant_topups(
                    cand_b,
                    recipes=ctx.recipes,
                    targets=regular_targets,
                    raw_inventory=raw_inventory,
                    in_progress_by_item=in_progress_by_item,
                    permanent_instant_items=effective_instant_items,
                    unlocked_items_by_building=_current_unlocked_map() or None,
                    disabled_factories=disabled_factories,
                    is_building_empty=True,
                    stock_cap=proj.native_stock_cap,
                    order_demands=order_demands if fac_proj.demand_produce_enabled else None,
                )
                if plan_acts:
                    eligible_refills.append(cand_b)
                else:
                    pending_refill_empty_buildings.discard(cand_b)

            if not eligible_refills:
                break

            # 若当前正好在某个待回补厂，0 步切厂优先处理；否则按环上顺序选最近的
            if navigator.building in eligible_refills:
                target_bldg = navigator.building
            else:
                cur_pos = (
                    visited_order.index(navigator.building)
                    if navigator.building in visited_order
                    else 0
                )
                n_ring = max(1, len(visited_order))
                eligible_refills.sort(
                    key=lambda b: (
                        (visited_order.index(b) - cur_pos) % n_ring
                        if b in visited_order
                        else 999,
                        b,
                    )
                )
                target_bldg = eligible_refills[0]

            pending_refill_empty_buildings.discard(target_bldg)
            if not navigator.navigate_to(
                target_bldg,
                ring_size_hint=len(visited_order),
                stage_prefix="task_produce_refill",
            ):
                if navigator.preempted:
                    preempted_now = True
                break

            # 到达后复核队列是否仍空
            obs_occ = fac._observed_queue_occupied_fac(ctx, navigator.frame)
            if obs_occ > 0:
                empty_buildings.discard(target_bldg)
                non_empty_buildings.add(target_bldg)
                slot1_blocked_buildings.add(target_bldg)
                free_slots_by_building[target_bldg] = max(
                    0, DEFAULT_QUEUE_CAPACITY - obs_occ
                )
                continue

            crafted_cnt, sub_consumed, sub_produced = _top_up_empty_building_instants(
                target_bldg, navigator
            )
            if crafted_cnt <= 0:
                refill_stalled_buildings.add(target_bldg)
            else:
                _enqueue_consumed_other_empty_refills(
                    sub_consumed, current_building=target_bldg
                )
                _enqueue_unlocked_downstream_empty_instants(
                    sub_produced, current_building=target_bldg
                )

    def _service_special_building(
        official_name: str,
        navigator: _FactoryRingNavigator,
        *,
        claimed_freed: bool,
        free_slots: int,
        shortage_dismissed_init: int = 0,
    ) -> None:
        """选种厂（三层护绿洲原种）与兵工厂（6 项独立水位）保持现有专属排产逻辑不变。"""
        nonlocal preempted_now, consecutive_no_change, no_change_attempts, no_change_limit_hit
        nonlocal seed_factory_plan_out, seed_factory_queued_out

        bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, official_name)
        bldg_scroll = {"row3": False}
        free_working_stock = {
            k: max(0, raw_inventory.get(k, 0) - reserved_inventory.get(k, 0))
            for k in (set(raw_inventory.keys()) | set(reserved_inventory.keys()))
        }
        shortage_dismissed = shortage_dismissed_init

        if official_name == "选种厂":
            if "绿洲原种" not in free_working_stock and bldg_ordered:
                ing_lines = ocr_roi(
                    ctx,
                    navigator.frame,
                    fac.FACTORY_INGREDIENTS_ROI,
                    roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                )
                obs_ing = fac.parse_recipe_ingredient_stocks(ing_lines, bldg_ordered[0])
                if "绿洲原种" in obs_ing:
                    raw_inventory["绿洲原种"] = max(0, int(obs_ing["绿洲原种"]))
                    fac.sync_live_free_working_stock(
                        ctx, "绿洲原种", obs_ing["绿洲原种"], free_working_stock
                    )
            unlocked_seeds = unlocked_by_building.get("选种厂") or None
            seed_order_gaps = {
                k: v
                for k, v in order_demands.items()
                if v > 0
                and ctx.recipes.get(k) is not None
                and ctx.recipes[k].building_official == "选种厂"
            }
            seed_plan = fac.build_seed_factory_three_tier_plan(
                ctx,
                seed_stock=free_working_stock,
                seed_in_production=in_progress_by_item,
                farm_seed_demands=farm_seed_demands,
                factory_seed_gaps=seed_order_gaps,
                unlocked_seeds=unlocked_seeds,
            )
            seed_factory_plan_out = seed_plan.to_dict()
            bldg_inst_seed_gaps = {
                k: v for k, v in seed_order_gaps.items() if k in effective_instant_items
            }
            bldg_long_seed_gaps = {
                k: v for k, v in seed_order_gaps.items() if k not in effective_instant_items
            }
            sf_exec = fac.execute_seed_factory_three_tier_plan(
                ctx,
                plan=seed_plan,
                free_slots=free_slots,
                working_stock=free_working_stock,
                working_in_progress=in_progress_by_item,
                action_evidences=action_evidences,
                allow_idle=True,
                effective_instant_items=effective_instant_items,
                prior_observed_instant=prior_observed,
                live_calibrated_items=live_calibrated_items,
                remaining_long_gaps=bldg_long_seed_gaps,
                remaining_instant_gaps=bldg_inst_seed_gaps,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                consecutive_no_change=consecutive_no_change,
                max_consecutive_no_change=DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
            )
            # 同步自由工作库存变化回物理总库存（严禁双扣预留）
            for k_s, fv in free_working_stock.items():
                raw_inventory[k_s] = max(0, int(fv) + reserved_inventory.get(k_s, 0))
            free_slots = sf_exec.free_slots_after
            free_slots_by_building[official_name] = free_slots
            consecutive_no_change = sf_exec.consecutive_no_change
            no_change_attempts += sf_exec.no_change_attempts
            if sf_exec.no_change_limit_hit:
                no_change_limit_hit = True
            if sf_exec.preempted:
                preempted_now = True
            shortage_dismissed += sf_exec.shortage_modal_dismissed
            stock_capped_hit.update(sf_exec.stock_capped_items)
            long_queued_items_hit.update(sf_exec.long_queued_items)
            for s_k, s_v in sf_exec.instant_mandatory_crafted.items():
                order_demands[s_k] = max(0, order_demands.get(s_k, 0) - s_v)
                instant_crafted_this_run[s_k] = instant_crafted_this_run.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.instant_idle_crafted.items():
                instant_crafted_this_run[s_k] = instant_crafted_this_run.get(s_k, 0) + s_v
                instant_restocked_this_run[s_k] = (
                    instant_restocked_this_run.get(s_k, 0) + s_v
                )
            for s_k, s_v in sf_exec.long_mandatory_queued.items():
                order_demands[s_k] = max(0, order_demands.get(s_k, 0) - s_v)
                long_queued_this_run[s_k] = long_queued_this_run.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.long_idle_queued.items():
                long_queued_this_run[s_k] = long_queued_this_run.get(s_k, 0) + s_v
                long_restocked_this_run[s_k] = long_restocked_this_run.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.queued_total.items():
                seed_factory_queued_out[s_k] = seed_factory_queued_out.get(s_k, 0) + s_v
            newly_observed_instant.update(sf_exec.newly_observed_instant_items)
            buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                claimed_freed_storage=claimed_freed,
                instant_mandatory_crafted=dict(sf_exec.instant_mandatory_crafted),
                instant_idle_crafted=dict(sf_exec.instant_idle_crafted),
                long_mandatory_queued=dict(sf_exec.long_mandatory_queued),
                long_idle_queued=dict(sf_exec.long_idle_queued),
                newly_observed_instant_items=tuple(sf_exec.newly_observed_instant_items),
                free_slots_after=free_slots,
                shortage_modal_dismissed=shortage_dismissed,
            )
            return

        # 兵工厂：订单刚性缺口 + 6 项专属军工水位保护
        b_res = _ensure_building_result(official_name)
        _update_building_result(
            official_name,
            claimed_freed_storage=b_res.claimed_freed_storage or claimed_freed,
        )
        queue_full_hit = free_slots <= 0

        arsenal_candidates: list[tuple[str, int, bool]] = []
        if fac_proj.demand_produce_enabled:
            for item_name, need_qty in list(order_demands.items()):
                if need_qty <= 0:
                    continue
                node = ctx.recipes.get(item_name)
                if node is not None and node.building_official == "兵工厂":
                    arsenal_candidates.append((item_name, need_qty, True))
        planned_arsenal = plan_arsenal_factory_restock(
            proj,
            inventory=free_working_stock,
            in_production=in_progress_by_item,
        )
        for item_name, need_qty in planned_arsenal.items():
            if need_qty > 0:
                arsenal_candidates.append((item_name, need_qty, False))

        for idx_item, (item_name, need_qty, is_order) in enumerate(arsenal_candidates):
            if preempted_now or no_change_limit_hit or queue_full_hit:
                break
            node = ctx.recipes.get(item_name)
            if node is None:
                continue
            is_inst = item_name in effective_instant_items
            already_sel = False
            for _ in range(need_qty):
                if (not is_inst and free_slots <= 0) or preempted_now or no_change_limit_hit:
                    break
                if not fac._has_ingredients_fac(node, free_working_stock):
                    break
                outcome, obs_flag, ev = fac._try_click_produce_once_fac(
                    ctx,
                    official_name=official_name,
                    node=node,
                    slot_fallback_idx=idx_item,
                    is_instant_mode=is_inst,
                    ordered_recipes=bldg_ordered,
                    scroll_state=bldg_scroll,
                    live_calibrated_items=live_calibrated_items,
                    working_stock=free_working_stock,
                    already_selected=already_sel,
                )
                already_sel = True
                if outcome == "preempted":
                    preempted_now = True
                    break
                if outcome == "shortage":
                    shortage_dismissed += 1
                    shortage_items_hit.add(item_name)
                    break
                if outcome == "queue_full":
                    free_slots = 0
                    queue_full_hit = True
                    break
                if outcome in ("stock_cap", "already_satisfied"):
                    if outcome == "stock_cap":
                        stock_capped_hit.add(item_name)
                    break
                if outcome == "no_change":
                    if _record_no_change():
                        break
                    continue

                consecutive_no_change = 0
                if ev is not None:
                    action_evidences.append(ev)
                fac._deduct_ingredients_fac(node, free_working_stock)
                for k_s, fv in free_working_stock.items():
                    raw_inventory[k_s] = max(0, int(fv) + reserved_inventory.get(k_s, 0))
                produced = max(1, node.yield_per_batch)
                if outcome == "crafted_instant":
                    free_working_stock[item_name] = (
                        free_working_stock.get(item_name, 0) + produced
                    )
                    raw_inventory[item_name] = (
                        free_working_stock[item_name] + reserved_inventory.get(item_name, 0)
                    )
                    _record_instant_production(official_name, item_name, produced)
                    if obs_flag and item_name not in prior_observed:
                        effective_instant_items.add(item_name)
                        newly_observed_instant.add(item_name)
                else:
                    in_progress_by_item[item_name] = (
                        in_progress_by_item.get(item_name, 0) + produced
                    )
                    free_slots = max(0, free_slots - 1)
                    _record_long_queue(official_name, item_name, produced, is_order=is_order)
                if ctx.should_preempt():
                    preempted_now = True
                    break

        free_slots_by_building[official_name] = free_slots
        cur_arsenal_res = _ensure_building_result(official_name)
        _update_building_result(
            official_name,
            free_slots_after=free_slots,
            shortage_modal_dismissed=(
                cur_arsenal_res.shortage_modal_dismissed + shortage_dismissed
            ),
        )

    # ── 启动导航器 ───────────────────────────────────────────────────────
    initial_entry_p: tuple[CapturedFrame, str | None, int | None, str] | None = ps.get(
        "initial_entry"
    )
    if initial_entry_p is None:
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="工厂排产未获取到进场面板会话",
        )

    navigator = _FactoryRingNavigator(
        ctx,
        initial_frame=initial_entry_p[0],
        initial_building=initial_entry_p[1],
        initial_level=initial_entry_p[2],
        initial_raw_title=initial_entry_p[3],
        loop_direction=fac._factory_loop_direction(ctx),
        proj=proj,
    )

    # ══════════════════════════════════════════════════════════════════════
    # 第 1 步：一圈遍历（收成品 + 非空厂接管 + 空厂初始秒产补满 + 选种/兵工厂）
    # ══════════════════════════════════════════════════════════════════════
    start_official: str | None = None
    for step_idx in range(fac.MAX_FACTORY_LOOP_STEPS):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if step_idx > 0:
            if not navigator.step_once(stage_prefix="task_produce", claim_before_leave=True):
                if navigator.preempted:
                    preempted_now = True
                break

        official_name = navigator.building
        parsed_level = navigator.level
        frame = navigator.frame

        if official_name is None:
            if start_official is None and step_idx == 0:
                break
            continue

        if start_official is None:
            start_official = official_name
        elif official_name == start_official and len(visited_order) >= 1:
            break
        if official_name in visited_set:
            break

        visited_order.append(official_name)
        visited_set.add(official_name)
        if parsed_level is not None:
            building_levels[official_name] = parsed_level

        if ctx.degradation.is_building_degraded(official_name):
            buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                skipped_reason="building_degraded",
            )
            continue

        policy = fac_proj.get_building(official_name)
        collect_allowed = (
            policy.collect_enabled if policy is not None else fac_proj.gain_enabled
        )
        produce_allowed = (
            policy.produce_enabled if policy is not None else fac_proj.produce_enabled
        )

        # (1.1) 看到「可领取」气泡顺手点 1 下收掉（纯 UI 动作，严禁判秒产）
        claimed_freed = False
        claim_lines = ocr_roi(
            ctx, frame, fac.FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
        )
        claim_text = "".join(line.text for line in claim_lines)
        if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
            pre_claim_detail = fac.parse_factory_detail_stock(
                ocr_roi(ctx, frame, fac.FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
            )
            pre_claim_total = sum(pre_claim_detail.values())
            clicked_claim = fac._click_verified_fac(
                ctx,
                frame,
                anchor_name="factory_claimable",
                expected_pt=fac.FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"task_produce:claim_freed:{official_name}",
                safe_radius_px=4.0,
            )
            if clicked_claim:
                post_claim_frame = capture_frame(ctx)  # type: ignore[arg-type]
                navigator.frame = post_claim_frame
                frame = post_claim_frame
                post_claim_text = "".join(
                    line.text
                    for line in ocr_roi(
                        ctx,
                        post_claim_frame,
                        fac.FACTORY_CLAIMABLE_ROI,
                        roi_name="factory_claimable",  # type: ignore[arg-type]
                    )
                )
                post_claim_detail = fac.parse_factory_detail_stock(
                    ocr_roi(
                        ctx,
                        post_claim_frame,
                        fac.FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",  # type: ignore[arg-type]
                    )
                )
                stock_delta = max(0, sum(post_claim_detail.values()) - pre_claim_total)
                bubble_cleared = (
                    ("可领取" not in post_claim_text) and ("领取" not in post_claim_text)
                )
                if bubble_cleared or stock_delta > 0:
                    claimed_freed = True
                    any_claimed_freed = True
                    action_evidences.append(
                        ActionEvidence(
                            kind="factory_produce_claim_freed",
                            summary=f"{official_name} 排产前顺手收取待领成品",
                            before=pre_claim_total if stock_delta > 0 else claim_text,
                            after=(
                                sum(post_claim_detail.values())
                                if stock_delta > 0
                                else (post_claim_text or "cleared")
                            ),
                            delta=stock_delta if stock_delta > 0 else 1,
                            frame_id=post_claim_frame.frame_id,
                        )
                    )

        # (1.2) 选种厂 & 兵工厂保持专属逻辑
        if official_name in EXCLUDED_REGULAR_FACTORY_BUILDINGS:
            snap1 = stage1_factories.get(official_name)
            cur_free = (
                snap1.free_slots if snap1 is not None else DEFAULT_QUEUE_CAPACITY
            )
            if claimed_freed:
                cur_free = min(DEFAULT_QUEUE_CAPACITY, cur_free + 1)
            if not produce_allowed:
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    claimed_freed_storage=claimed_freed,
                    free_slots_after=cur_free,
                    skipped_reason="produce_disabled",
                )
                continue
            _service_special_building(
                official_name,
                navigator,
                claimed_freed=claimed_freed,
                free_slots=cur_free,
            )
            if preempted_now or no_change_limit_hit:
                break
            continue

        # (1.3) 常规生产建筑：观测解锁格、在产队列与第 1 槽倒计时
        bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, official_name)
        need_inspect_cells = first_pass_uncalibrated and not has_fresh_snapshot
        # 次轮已校准热路过优化：若账本已知该厂非空、队首为当日非秒产且当前视觉占槽数未变、
        # 并且本厂无需首遍逐格扫描，则免冗余模板重匹配与 5s 探测，0 等待保留账本队列继续。
        prev_dyn_bldg = state.dynamic.buildings.get(official_name)
        warm_known_blocked = (
            state.dynamic.calibrated
            and state.dynamic.dirty_reason is None
            and not claimed_freed
            and prev_dyn_bldg is not None
            and bool(prev_dyn_bldg.queue_slots)
            and prev_dyn_bldg.queue_slots[0] in state.daily.daily_non_instant_items
        )
        if warm_known_blocked and prev_dyn_bldg is not None:
            vis_occ_now = fac._observed_queue_occupied_fac(ctx, frame)
            if vis_occ_now == len(prev_dyn_bldg.queue_slots):
                obs_frame = frame
                templates = []
                bldg_unlocked = set(
                    state.daily.unlocked_items_by_building.get(official_name, ())
                )
                slot_items = list(prev_dyn_bldg.queue_slots)
                bldg_in_progress = {}
                for s_it in prev_dyn_bldg.queue_slots:
                    bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
                queue_occupied = len(prev_dyn_bldg.queue_slots)
                slot1_remaining_s = prev_dyn_bldg.slot1_remaining_s
                bldg_stock = {}
            else:
                warm_known_blocked = False

        if not warm_known_blocked:
            (
                obs_frame,
                templates,
                bldg_unlocked,
                slot_items,
                bldg_in_progress,
                queue_occupied,
                slot1_remaining_s,
                bldg_stock,
                _bldg_stock_cap,
            ) = _observe_building_panel_queue(
                ctx,
                frame,
                official_name=official_name,
                ordered_recipes=bldg_ordered,
                level=parsed_level,
                first_pass_inspect_cells=need_inspect_cells,
                state=state,
                raw_inventory=raw_inventory,
            )
        navigator.frame = obs_frame
        if bldg_unlocked:
            unlocked_by_building[official_name] = set(bldg_unlocked)
            state.daily.unlocked_items_by_building[official_name] = tuple(
                sorted(bldg_unlocked)
            )
        # 若本轮有新鲜快照但未观测到队列（如离线测试只注入 snap.free_slots 而 OCR 未填队列），兼容对齐
        snap1 = stage1_factories.get(official_name)
        if queue_occupied == 0 and snap1 is not None and snap1.queue_occupied > 0 and not templates:
            # 仅当本帧未通过视觉/OCR 观测到空队列且未收货清空时，沿用快照队列
            if not claimed_freed and snap1.in_progress:
                bldg_in_progress = dict(snap1.in_progress)
                queue_occupied = min(DEFAULT_QUEUE_CAPACITY, snap1.queue_occupied)

        if state.dynamic.calibrated and official_name in state.dynamic.buildings:
            obs_tuple_pre = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            fac._reconcile_queue_delta_and_credit_stock_fac(
                ctx,
                state,
                building=official_name,
                observed_queue_slots=obs_tuple_pre,
                slot1_remaining_s=slot1_remaining_s,
                claimed_finished=claimed_freed,
                working_inventory=raw_inventory,
            )

        b_res = _ensure_building_result(official_name)
        b_res = _update_building_result(
            official_name,
            claimed_freed_storage=b_res.claimed_freed_storage or claimed_freed,
        )

        if not produce_allowed:
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - queue_occupied)
            free_slots_by_building[official_name] = free_now
            _update_building_result(
                official_name,
                free_slots_after=free_now,
                skipped_reason="produce_disabled",
            )
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=ctx.now_ms(),
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=(
                    compute_queue_next_claim_at_ms(
                        now_ms=ctx.now_ms(),
                        queue_slots=obs_tuple,
                        slot1_remaining_s=slot1_remaining_s,
                        daily=state.daily,
                        permanent_instant_items=effective_instant_items,
                        recipes=ctx.recipes,
                    )
                    if obs_tuple
                    else None
                ),
            )
            continue

        # (1.4) 非空厂接管（含玩家手排）：绝不取消原队
        if queue_occupied > 0:
            slot1_item = (
                slot_items[0]
                if (slot_items and slot_items[0] is not None)
                else next(iter(bldg_in_progress.keys()), "")
            )
            # 队首已知非秒产 -> 0 等待；队首未知 -> 走 5s probe_and_drain_non_empty_slot1
            slot1_known_non_instant = bool(slot1_item) and (
                slot1_item in state.daily.daily_non_instant_items
            )
            if (not slot1_known_non_instant) and fac._is_instant_probe_enabled_fac(ctx):
                drain_res = fac._probe_and_drain_non_empty_slot1_fac(
                    ctx,
                    state,
                    frame=obs_frame,
                    templates=templates,
                    initial_slot1_item=slot1_item or "",
                    initial_queue_occupied=queue_occupied,
                    initial_slot_items=slot_items,
                    initial_bldg_in_progress=bldg_in_progress,
                    initial_slot1_remaining_s=slot1_remaining_s,
                    effective_instant_items=effective_instant_items,
                    prior_observed=prior_observed,
                    newly_observed_instant=newly_observed_instant,
                )
                navigator.frame = drain_res.latest_frame
                if drain_res.preempted:
                    preempted_now = True
                    break
                if drain_res.queue_changed:
                    # 5 秒放行期间自然出队的成品实时入库，避免被放行前读到的详情卡旧库存覆盖
                    for pre_it, pre_cnt in bldg_in_progress.items():
                        after_cnt = drain_res.bldg_in_progress.get(pre_it, 0)
                        dequeued_n = max(0, int(pre_cnt) - int(after_cnt))
                        if dequeued_n > 0:
                            node_d = ctx.recipes.get(pre_it)
                            cap_d = (
                                node_d.stock_cap
                                if (node_d is not None and node_d.stock_cap > 0)
                                else proj.native_stock_cap
                            )
                            new_qty = min(
                                cap_d, raw_inventory.get(pre_it, 0) + dequeued_n
                            )
                            raw_inventory[pre_it] = new_qty
                            state.dynamic.stock[pre_it] = new_qty
                            if ctx.ledger is not None:
                                ctx.observe_live_stock(pre_it, new_qty)
                slot1_item = drain_res.slot1_item
                queue_occupied = drain_res.queue_occupied
                slot_items = drain_res.slot_items
                bldg_in_progress = dict(drain_res.bldg_in_progress)
                slot1_remaining_s = drain_res.slot1_remaining_s

        # 经过非空 5s 探测后，若清空则自然落入标准空厂分支；仍非空则接管并补排本厂秒产空位
        if queue_occupied > 0:
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            queue_slots_by_building[official_name] = list(obs_tuple)
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - len(obs_tuple))
            free_slots_by_building[official_name] = free_now
            non_empty_buildings.add(official_name)
            empty_buildings.discard(official_name)
            slot1_blocked_buildings.add(official_name)
            for it_k, it_cnt in bldg_in_progress.items():
                in_progress_by_item[it_k] = max(in_progress_by_item.get(it_k, 0), it_cnt)

            next_claim_ms = compute_queue_next_claim_at_ms(
                now_ms=ctx.now_ms(),
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                daily=state.daily,
                permanent_instant_items=effective_instant_items,
                recipes=ctx.recipes,
            )
            state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=ctx.now_ms(),
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=next_claim_ms,
            )
            persist_factory_progress_state(ctx, state)
            _update_building_result(official_name, free_slots_after=free_now)

            # 剩余空位（直到 6/6）顺手补排本厂低于水位的已知秒产
            if free_now > 0 and not preempted_now and not no_change_limit_hit:
                fill_consumed = _fill_non_empty_building_instant_slots(
                    official_name, navigator
                )
                _enqueue_consumed_other_empty_refills(
                    fill_consumed, current_building=official_name
                )
        else:
            # (1.5) 空厂：记录为空厂并立即补满本厂已知秒产
            queue_slots_by_building[official_name] = []
            free_slots_by_building[official_name] = DEFAULT_QUEUE_CAPACITY
            empty_buildings.add(official_name)
            non_empty_buildings.discard(official_name)
            slot1_blocked_buildings.discard(official_name)
            state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=(),
                slot1_remaining_s=None,
                recorded_at_ms=ctx.now_ms(),
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=None,
            )
            _update_building_result(
                official_name, free_slots_after=DEFAULT_QUEUE_CAPACITY
            )

            _crafted_cnt, step_consumed, step_produced = _top_up_empty_building_instants(
                official_name, navigator
            )
            _enqueue_consumed_other_empty_refills(
                step_consumed, current_building=official_name
            )
            _enqueue_unlocked_downstream_empty_instants(
                step_produced, current_building=official_name
            )

        if preempted_now or no_change_limit_hit or ctx.should_preempt():
            if ctx.should_preempt():
                preempted_now = True
            break

    # ══════════════════════════════════════════════════════════════════════
    # 第 2 步：全岛空厂秒产补满 — 按消耗精准触发（未消耗 0 绕厂）
    # ══════════════════════════════════════════════════════════════════════
    if not preempted_now and not no_change_limit_hit and pending_refill_empty_buildings:
        _drain_consumed_empty_instant_refills(navigator)

    # ══════════════════════════════════════════════════════════════════════
    # 第 3 步：空厂动态选品循环（>5 分钟 / 已知 0 等待 / 首次等 5s / 空位补秒产）
    # ══════════════════════════════════════════════════════════════════════
    if not preempted_now and not no_change_limit_hit and empty_buildings:
        candidate_empty = [
            b
            for b in empty_buildings
            if b not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            and b not in disabled_set
            and not ctx.degradation.is_building_degraded(b)
        ]
        ordered_empty = order_empty_buildings_for_production(
            candidate_empty,
            recipes=ctx.recipes,
            permanent_instant_items=effective_instant_items,
            unlocked_items_by_building=_current_unlocked_map() or None,
            disabled_factories=disabled_factories,
            targets=_current_regular_targets(),
            order_demands=order_demands if fac_proj.demand_produce_enabled else None,
            raw_inventory=raw_inventory,
            in_progress_by_item=in_progress_by_item,
            building_visit_order=visited_order,
        )

        fw_stock_cfg = (
            int(fac_proj.fresh_water.effective_stock)
            if fac_proj.fresh_water.enabled
            else 0
        )

        for bldg in ordered_empty:
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if preempted_now or no_change_limit_hit or ctx.should_preempt():
                if ctx.should_preempt():
                    preempted_now = True
                break
            if bldg not in empty_buildings:
                continue

            # 0 点击预判该空厂当前是否有任何可排项，没有则不绕厂
            known_durs_pre = {
                k: float(v)
                for k, v in state.daily.observed_effective_durations_s.items()
                if v is not None and float(v) > 0.0
            }
            pre_decision = select_next_item_for_empty_building(
                bldg,
                recipes=ctx.recipes,
                unlocked_items_by_building=_current_unlocked_map() or None,
                disabled_factories=disabled_factories,
                keep_stock=fac_proj.effective_keep_stock,
                fresh_water_stock=fw_stock_cfg,
                stock_cap=proj.native_stock_cap,
                demand_produce_enabled=fac_proj.demand_produce_enabled,
                raw_inventory=raw_inventory,
                reserved_inventory=reserved_inventory,
                in_progress_by_item=in_progress_by_item,
                order_demands=order_demands if fac_proj.demand_produce_enabled else None,
                order_item_priority=order_item_priority,
                permanent_instant_items=effective_instant_items,
                daily_known_durations_s=known_durs_pre,
                daily_non_instant_items=state.daily.daily_non_instant_items,
            )
            if pre_decision is None:
                continue

            if not navigator.navigate_to(
                bldg,
                ring_size_hint=len(visited_order),
                stage_prefix="task_produce_cycle",
            ):
                if navigator.preempted:
                    preempted_now = True
                break

            bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, bldg)
            bldg_scroll = {"row3": False}
            accumulated_s = 0.0
            occupied_slots = 0
            queued_slots_this_bldg: list[str] = []
            slot1_rem_this_bldg: float | None = None
            bldg_consumed: dict[str, int] = {}
            bldg_skipped_items: set[str] = set()
            last_selected_item: str | None = None
            stopped_on_unknown_slot = False

            for _cycle_iter in range(20):
                raise_if_interrupted(ctx)  # type: ignore[arg-type]
                if preempted_now or no_change_limit_hit or ctx.should_preempt():
                    if ctx.should_preempt():
                        preempted_now = True
                    break
                if (
                    occupied_slots >= DEFAULT_QUEUE_CAPACITY
                    or accumulated_s > DEFAULT_MIN_BATCH_DURATION_S
                    or stopped_on_unknown_slot
                ):
                    break

                # 构建排除当圈跳过项的临时解锁映射（遵守 CODING_STANDARDS #1：仅当圈跳过）
                temp_unlocked = _current_unlocked_map()
                if bldg_skipped_items:
                    cur_b_items = set(
                        temp_unlocked.get(
                            bldg, frozenset(r.item for r in bldg_ordered)
                        )
                    )
                    temp_unlocked[bldg] = frozenset(cur_b_items - bldg_skipped_items)

                known_durs_now = {
                    k: float(v)
                    for k, v in state.daily.observed_effective_durations_s.items()
                    if v is not None and float(v) > 0.0
                }
                decision = select_next_item_for_empty_building(
                    bldg,
                    recipes=ctx.recipes,
                    unlocked_items_by_building=temp_unlocked or None,
                    disabled_factories=disabled_factories,
                    keep_stock=fac_proj.effective_keep_stock,
                    fresh_water_stock=fw_stock_cfg,
                    stock_cap=proj.native_stock_cap,
                    demand_produce_enabled=fac_proj.demand_produce_enabled,
                    raw_inventory=raw_inventory,
                    reserved_inventory=reserved_inventory,
                    in_progress_by_item=in_progress_by_item,
                    order_demands=order_demands if fac_proj.demand_produce_enabled else None,
                    order_item_priority=order_item_priority,
                    permanent_instant_items=effective_instant_items,
                    daily_known_durations_s=known_durs_now,
                    daily_non_instant_items=state.daily.daily_non_instant_items,
                )
                if decision is None:
                    break

                node = ctx.recipes.get(decision.item)
                if node is None:
                    bldg_skipped_items.add(decision.item)
                    continue
                slot_idx = fac.resolve_recipe_slot_index(
                    node, ordered_recipes=bldg_ordered, fallback_idx=0
                )
                already_sel = last_selected_item == decision.item

                # 分支 3A：第 1 槽且耗时未知 → 点 1 个等 5 秒
                if occupied_slots == 0 and not decision.is_known_duration:
                    outcome, unit_dur_s, rem_s, ev, post_f = _click_and_probe_slot1_unknown(
                        ctx,
                        state,
                        official_name=bldg,
                        node=node,
                        slot_fallback_idx=slot_idx,
                        ordered_recipes=bldg_ordered,
                        scroll_state=bldg_scroll,
                        already_selected=already_sel,
                        raw_inventory=raw_inventory,
                        reserved_inventory=reserved_inventory,
                        live_calibrated_items=live_calibrated_items,
                    )
                    navigator.frame = post_f
                    last_selected_item = decision.item

                    if outcome == "preempted":
                        preempted_now = True
                        break
                    if outcome in ("stock_cap", "shortage", "already_satisfied"):
                        if outcome == "stock_cap":
                            stock_capped_hit.add(decision.item)
                        elif outcome == "shortage":
                            shortage_items_hit.add(decision.item)
                        bldg_skipped_items.add(decision.item)
                        continue
                    if outcome == "queue_full":
                        free_slots_by_building[bldg] = 0
                        break
                    if outcome == "no_change":
                        if _record_no_change():
                            break
                        continue

                    consecutive_no_change = 0
                    if ev is not None:
                        action_evidences.append(ev)
                    fac._deduct_ingredients_fac(node, raw_inventory)
                    step_cons: dict[str, int] = {}
                    for ing_name, req_qty in node.ingredients:
                        if req_qty > 0:
                            step_cons[ing_name] = step_cons.get(ing_name, 0) + int(req_qty)
                            bldg_consumed[ing_name] = (
                                bldg_consumed.get(ing_name, 0) + int(req_qty)
                            )
                    produced = max(1, node.yield_per_batch)

                    if outcome == "crafted_instant":
                        # 5 秒内出队 → 永久秒产（含向上/同厂向短传播），原地立刻补满
                        raw_inventory[decision.item] = (
                            raw_inventory.get(decision.item, 0) + produced
                        )
                        _record_instant_production(bldg, decision.item, produced)
                        effective_instant_items.add(decision.item)
                        effective_instant_items.update(
                            state.permanent.permanent_instant_items
                        )
                        if decision.item not in prior_observed:
                            newly_observed_instant.add(decision.item)
                            b_res_cur = _ensure_building_result(bldg)
                            if decision.item not in b_res_cur.newly_observed_instant_items:
                                _update_building_result(
                                    bldg,
                                    newly_observed_instant_items=(
                                        *b_res_cur.newly_observed_instant_items,
                                        decision.item,
                                    ),
                                )
                        # 原地补满该秒产（以及同厂新传播晋升的秒产；复用已选配方格 0 额外选格）
                        _top_cnt, top_cons, top_prod = _top_up_empty_building_instants(
                            bldg,
                            navigator,
                            scroll_state=bldg_scroll,
                            already_selected_item=decision.item,
                        )
                        for ing_k, ing_v in top_cons.items():
                            step_cons[ing_k] = step_cons.get(ing_k, 0) + ing_v
                            bldg_consumed[ing_k] = bldg_consumed.get(ing_k, 0) + ing_v
                        top_prod[decision.item] = top_prod.get(decision.item, 0) + produced
                        _enqueue_unlocked_downstream_empty_instants(
                            top_prod, current_building=bldg
                        )

                        # 若消耗其他空厂秒产 → 先定向回补它们，再回到本厂继续循环
                        added_refills = _enqueue_consumed_other_empty_refills(
                            step_cons, current_building=bldg
                        )
                        if added_refills and not preempted_now and not no_change_limit_hit:
                            _drain_consumed_empty_instant_refills(navigator)
                            if preempted_now or no_change_limit_hit:
                                break
                            if not navigator.navigate_to(
                                bldg,
                                ring_size_hint=len(visited_order),
                                stage_prefix="task_produce_return",
                            ):
                                if navigator.preempted:
                                    preempted_now = True
                                break
                            last_selected_item = None
                            bldg_scroll = {"row3": False}
                        continue

                    # 5 秒后仍在队列 → 确认为非秒产，记录单件真实耗时并累加
                    eff_dur = (
                        float(unit_dur_s)
                        if (unit_dur_s is not None and unit_dur_s > 0)
                        else float(DEFAULT_MISSING_COUNTDOWN_FALLBACK_S)
                    )
                    accumulated_s += eff_dur
                    occupied_slots += 1
                    queued_slots_this_bldg.append(decision.item)
                    slot1_rem_this_bldg = rem_s if rem_s is not None else eff_dur
                    in_progress_by_item[decision.item] = (
                        in_progress_by_item.get(decision.item, 0) + produced
                    )
                    _record_long_queue(
                        bldg,
                        decision.item,
                        produced,
                        is_order=decision.is_order_demand,
                    )
                    continue

                # 分支 3B（已知非秒产，0 等待） & 分支 3C（第 2~6 槽未知，排 1 个即停）
                outcome, rem_s, ev, post_f = _click_queue_single_no_probe(
                    ctx,
                    state,
                    official_name=bldg,
                    node=node,
                    slot_fallback_idx=slot_idx,
                    ordered_recipes=bldg_ordered,
                    scroll_state=bldg_scroll,
                    already_selected=already_sel,
                    raw_inventory=raw_inventory,
                    reserved_inventory=reserved_inventory,
                    live_calibrated_items=live_calibrated_items,
                    allow_instant_promotion=(occupied_slots == 0),
                )
                navigator.frame = post_f
                last_selected_item = decision.item

                if outcome == "preempted":
                    preempted_now = True
                    break
                if outcome in ("stock_cap", "shortage", "already_satisfied"):
                    if outcome == "stock_cap":
                        stock_capped_hit.add(decision.item)
                    elif outcome == "shortage":
                        shortage_items_hit.add(decision.item)
                    bldg_skipped_items.add(decision.item)
                    continue
                if outcome == "queue_full":
                    free_slots_by_building[bldg] = 0
                    break
                if outcome == "no_change":
                    if _record_no_change():
                        break
                    continue

                consecutive_no_change = 0
                if ev is not None:
                    action_evidences.append(ev)
                fac._deduct_ingredients_fac(node, raw_inventory)
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        bldg_consumed[ing_name] = (
                            bldg_consumed.get(ing_name, 0) + int(req_qty)
                        )
                produced = max(1, node.yield_per_batch)

                if outcome == "crafted_instant":
                    raw_inventory[decision.item] = (
                        raw_inventory.get(decision.item, 0) + produced
                    )
                    _record_instant_production(bldg, decision.item, produced)
                    effective_instant_items.add(decision.item)
                    effective_instant_items.update(state.permanent.permanent_instant_items)
                    if decision.item not in prior_observed:
                        newly_observed_instant.add(decision.item)
                        b_res_cur2 = _ensure_building_result(bldg)
                        if decision.item not in b_res_cur2.newly_observed_instant_items:
                            _update_building_result(
                                bldg,
                                newly_observed_instant_items=(
                                    *b_res_cur2.newly_observed_instant_items,
                                    decision.item,
                                ),
                            )
                    continue

                occupied_slots += 1
                queued_slots_this_bldg.append(decision.item)
                in_progress_by_item[decision.item] = (
                    in_progress_by_item.get(decision.item, 0) + produced
                )
                _record_long_queue(
                    bldg,
                    decision.item,
                    produced,
                    is_order=decision.is_order_demand,
                )

                if decision.is_known_duration and decision.known_duration_s is not None:
                    accumulated_s += float(decision.known_duration_s)
                    if occupied_slots == 1:
                        slot1_rem_this_bldg = (
                            rem_s
                            if (rem_s is not None and rem_s > 0)
                            else float(decision.known_duration_s)
                        )
                else:
                    # 第 2~6 槽遇未知耗时：不拉长 accumulated_s，立刻停手
                    stopped_on_unknown_slot = True
                    break

            # ── 本厂排完收尾 ─────────────────────────────────────────────
            if occupied_slots > 0:
                empty_buildings.discard(bldg)
                non_empty_buildings.add(bldg)
                slot1_blocked_buildings.add(bldg)
                queue_slots_by_building[bldg] = list(queued_slots_this_bldg)
                free_slots_by_building[bldg] = max(
                    0, DEFAULT_QUEUE_CAPACITY - occupied_slots
                )
                _update_building_result(
                    bldg, free_slots_after=free_slots_by_building[bldg]
                )

                now_end_ms = ctx.now_ms()
                if accumulated_s > 0:
                    bldg_next_claim_ms: int | None = now_end_ms + int(
                        round(accumulated_s * 1000)
                    )
                else:
                    bldg_next_claim_ms = compute_queue_next_claim_at_ms(
                        now_ms=now_end_ms,
                        queue_slots=tuple(queued_slots_this_bldg),
                        slot1_remaining_s=slot1_rem_this_bldg,
                        daily=state.daily,
                        permanent_instant_items=effective_instant_items,
                        recipes=ctx.recipes,
                    )
                state.dynamic.buildings[bldg] = BuildingQueueState(
                    official_name=bldg,
                    queue_slots=tuple(queued_slots_this_bldg),
                    slot1_remaining_s=slot1_rem_this_bldg,
                    recorded_at_ms=now_end_ms,
                    queue_capacity=DEFAULT_QUEUE_CAPACITY,
                    level=building_levels.get(bldg),
                    next_claim_at_ms=bldg_next_claim_ms,
                )
                persist_factory_progress_state(ctx, state)

                # 若本厂还有剩余空位（直到 6/6）且消耗了本厂秒产（低于水位）→ 顺手补本厂秒产
                if (
                    occupied_slots < DEFAULT_QUEUE_CAPACITY
                    and not preempted_now
                    and not no_change_limit_hit
                ):
                    tail_fill_consumed = _fill_non_empty_building_instant_slots(
                        bldg, navigator, scroll_state=bldg_scroll
                    )
                    for ing_k, ing_v in tail_fill_consumed.items():
                        bldg_consumed[ing_k] = bldg_consumed.get(ing_k, 0) + ing_v

                # 若消耗了其他仍空着厂的秒产（低于水位）→ 立刻定向去回补那些空厂
                added_other = _enqueue_consumed_other_empty_refills(
                    bldg_consumed, current_building=bldg
                )
                if added_other and not preempted_now and not no_change_limit_hit:
                    _drain_consumed_empty_instant_refills(navigator)

    # ══════════════════════════════════════════════════════════════════════
    # 第 4 步：收工退出与定点唤醒
    # ══════════════════════════════════════════════════════════════════════
    if not preempted_now:
        navigator.claim_visible_bubble()

    if newly_observed_instant:
        await fac._append_observed_instant_items(ctx, sorted(newly_observed_instant))

    # 同步最新物理库存与校准标记并原子落盘三层进度账本
    state.dynamic.stock.update(
        {str(k): max(0, int(v)) for k, v in raw_inventory.items()}
    )
    if not preempted_now and visited_order:
        if first_pass_uncalibrated:
            state.dynamic.calibrated = True
            state.dynamic.dirty_reason = None
            state.dynamic.last_full_calibration_ms = ctx.now_ms()
    persist_factory_progress_state(ctx, state)

    next_wakeup_ms = compute_earliest_factory_wakeup_ms(state)

    final_pending_gaps: dict[str, int] = {
        k: v for k, v in order_demands.items() if v > 0
    }
    res_inv_final = fac._reserved_inventory_fac(ctx)
    free_working_final: dict[str, int] = {
        k: max(0, raw_inventory.get(k, 0) - res_inv_final.get(k, 0))
        for k in (set(raw_inventory.keys()) | set(res_inv_final.keys()))
    }

    updated_free_slots: dict[str, int] = (
        dict(ctx.ledger.free_slots_by_building) if ctx.ledger is not None else {}
    )
    updated_free_slots.update(free_slots_by_building)
    updated_factories: dict[str, FactoryBuildingSnapshot] = dict(stage1_factories)
    for b_name, b_res in buildings_out.items():
        updated_free_slots[b_name] = b_res.free_slots_after
        if b_name in updated_factories:
            old_snap = updated_factories[b_name]
            merged_b_in_prog = dict(old_snap.in_progress)
            if b_name in queue_slots_by_building:
                merged_b_in_prog = {}
                for q_it in queue_slots_by_building[b_name]:
                    merged_b_in_prog[q_it] = merged_b_in_prog.get(q_it, 0) + 1
            else:
                for q_item, q_cnt in b_res.long_mandatory_queued.items():
                    merged_b_in_prog[q_item] = merged_b_in_prog.get(q_item, 0) + int(q_cnt)
                for q_item, q_cnt in b_res.long_idle_queued.items():
                    merged_b_in_prog[q_item] = merged_b_in_prog.get(q_item, 0) + int(q_cnt)
            updated_factories[b_name] = FactoryBuildingSnapshot(
                official_name=old_snap.official_name,
                short_name=old_snap.short_name,
                level=old_snap.level,
                claimed_finished=old_snap.claimed_finished or b_res.claimed_freed_storage,
                stock={k: raw_inventory.get(k, v) for k, v in old_snap.stock.items()},
                in_progress=merged_b_in_prog,
                queue_occupied=max(0, old_snap.queue_capacity - b_res.free_slots_after),
                queue_capacity=old_snap.queue_capacity,
                free_slots=b_res.free_slots_after,
                observed_instant_items=old_snap.observed_instant_items,
                stock_cap=old_snap.stock_cap,
            )

    merged_instant: dict[str, int] = (
        dict(prev_produce_out.get("instant_crafted") or {})
        if isinstance(prev_produce_out, Mapping)
        else {}
    )
    for k, v in instant_crafted_this_run.items():
        merged_instant[k] = merged_instant.get(k, 0) + v
    merged_long: dict[str, int] = (
        dict(prev_produce_out.get("long_queued") or {})
        if isinstance(prev_produce_out, Mapping)
        else {}
    )
    for k, v in long_queued_this_run.items():
        merged_long[k] = merged_long.get(k, 0) + v

    merged_inst_restocked: dict[str, int] = (
        dict(prev_produce_out.get("instant_restocked") or {})
        if isinstance(prev_produce_out, Mapping)
        else {}
    )
    for k, v in instant_restocked_this_run.items():
        merged_inst_restocked[k] = merged_inst_restocked.get(k, 0) + v
    merged_long_restocked: dict[str, int] = (
        dict(prev_produce_out.get("long_restocked") or {})
        if isinstance(prev_produce_out, Mapping)
        else {}
    )
    for k, v in long_restocked_this_run.items():
        merged_long_restocked[k] = merged_long_restocked.get(k, 0) + v
    total_restocked = sum(merged_inst_restocked.values()) + sum(
        merged_long_restocked.values()
    )

    if ctx.fact_store is not None and updated_factories:
        prev_snap_raw = ctx.fact_store.get_value(fac.FACT_FACTORY_SNAPSHOT)
        prev_unlocked = (
            dict(prev_snap_raw.get("unlocked_items_by_building") or {})
            if isinstance(prev_snap_raw, Mapping)
            else {}
        )
        for b_name, u_items in unlocked_by_building.items():
            if u_items:
                prev_unlocked[b_name] = frozenset(u_items)
        prev_caps = (
            dict(prev_snap_raw.get("stock_cap_by_building") or {})
            if isinstance(prev_snap_raw, Mapping)
            else {}
        )
        for b_name, f_snap in updated_factories.items():
            if f_snap.stock_cap is not None and b_name not in prev_caps:
                prev_caps[b_name] = f_snap.stock_cap
        ctx.fact_store.set_fact(
            fac.FACT_FACTORY_SNAPSHOT,
            {
                "factories": updated_factories,
                "visited_buildings": tuple(visited_order or updated_factories.keys()),
                "observed_instant_items": frozenset(
                    prior_observed | newly_observed_instant
                ),
                "free_slots_by_building": dict(updated_free_slots),
                "unlocked_items_by_building": prev_unlocked,
                "stock_cap_by_building": prev_caps,
                "seed_stock_cap": prev_caps.get("选种厂"),
            },
            scope=FactScope.WAVE,
            producer_task_id=task_id,
            observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            day_key=ctx.day_key,
            epoch=ctx.epoch,
        )

    ctx.set_module_output(
        "island.factory:produce",
        {
            "pass2_short_circuited": False,
            "instant_crafted": merged_instant,
            "long_queued": merged_long,
            "instant_crafted_last_run": dict(instant_crafted_this_run),
            "long_queued_last_run": dict(long_queued_this_run),
            "instant_restocked": merged_inst_restocked,
            "long_restocked": merged_long_restocked,
            "total_restocked": total_restocked,
            "pending_unmet_gaps": dict(final_pending_gaps),
            "buildings": buildings_out,
            "seed_factory_plan": seed_factory_plan_out,
            "seed_factory_queued": dict(seed_factory_queued_out),
            "visited_buildings": list(visited_order),
            "nextWakeupMs": next_wakeup_ms,
        },
    )

    # 汇总缺料型刚性缺口的非受限上游原料需求（走账本统一资源请求与自动唤醒）
    missing_ingredients: dict[str, int] = {}
    wake_bundles: list[dict[str, int]] = []
    if not preempted_now and not no_change_limit_hit:
        for rem_item, rem_qty in final_pending_gaps.items():
            if rem_qty <= 0 or rem_item in stock_capped_hit:
                continue
            node = ctx.recipes.get(rem_item)
            if node is None or not node.ingredients:
                continue
            if (
                fac._has_ingredients_fac(node, free_working_final)
                and rem_item not in shortage_items_hit
            ):
                continue
            batches = max(1, math.ceil(rem_qty / max(1, node.yield_per_batch)))
            bundle: dict[str, int] = {}
            has_restricted_blocker = False
            for ing_name, per_batch in node.ingredients:
                ing_node = ctx.recipes.get(ing_name)
                if ing_node is not None and ing_node.category == "restricted_raw":
                    if free_working_final.get(ing_name, 0) < per_batch:
                        has_restricted_blocker = True
                    continue
                if ctx.ledger is not None and ctx.ledger.is_raw_item_full(ing_name):
                    continue
                avail = max(0, int(free_working_final.get(ing_name, 0)))
                need_total = batches * int(per_batch)
                shortfall = max(0, need_total - avail)
                if shortfall > 0:
                    missing_ingredients[ing_name] = (
                        missing_ingredients.get(ing_name, 0) + shortfall
                    )
                elif rem_item in shortage_items_hit:
                    missing_ingredients[ing_name] = (
                        missing_ingredients.get(ing_name, 0) + int(per_batch)
                    )
                bundle[ing_name] = int(per_batch)
            if bundle and not has_restricted_blocker:
                wake_bundles.append(bundle)

    enter_waiting_resource = False
    wait_summary = ""

    if ctx.ledger is not None:
        ctx.ledger.set_inventory_snapshot(
            stock=raw_inventory,
            in_progress=in_progress_by_item,
            free_slots_by_building=updated_free_slots,
            effective_instant_items=effective_instant_items,
            notify_factory_progress=False,
        )
        for capped_item in stock_capped_hit:
            ctx.ledger.mark_stock_capped(capped_item)
        if long_queued_items_hit:
            ctx.ledger.record_stock_delta(
                {},
                long_queued_items=sorted(long_queued_items_hit),
                notify_factory_progress=False,
            )
        for short_item in shortage_items_hit:
            ctx.report_shortage_modal(short_item)

        if not preempted_now and not no_change_limit_hit:
            plan_after = ctx.ledger.gap_plan
            blocked_after = ctx.ledger.item_block_reasons
            for rem_item, rem_qty in final_pending_gaps.items():
                if rem_qty <= 0 or rem_item in blocked_after:
                    continue
                node = ctx.recipes.get(rem_item)
                waiting_unblocked_upstream = False
                if node is not None and plan_after is not None:
                    for child_it, _per_b in node.ingredients:
                        if child_it in blocked_after:
                            continue
                        if plan_after.gatherable_net_gaps.get(child_it, 0) > 0 or (
                            child_it in plan_after.farm_crop_gaps
                            and plan_after.farm_crop_gaps[child_it].net_gap > 0
                        ):
                            waiting_unblocked_upstream = True
                            break
                if not waiting_unblocked_upstream:
                    ctx.ledger.mark_no_progress(item=rem_item)

            if missing_ingredients:
                ctx.ledger.submit_resource_request(
                    task_id,
                    missing_ingredients,
                    establishes_reservation=False,
                    wake_bundles=wake_bundles or None,
                )
                if not ctx.ledger.should_wake_requester(task_id):
                    enter_waiting_resource = True
                    wait_summary = ctx.ledger.format_requester_wait_summary(task_id)
            elif ctx.ledger.has_active_declaration(task_id):
                ctx.ledger.revoke_resource_request(task_id)

    instant_total = sum(instant_crafted_this_run.values())
    long_total = sum(long_queued_this_run.values())
    made_progress = bool(action_evidences)

    parts: list[str] = []
    if instant_total > 0:
        parts.append(f"原地连搓秒产 {instant_total} 件")
    if long_total > 0:
        parts.append(f"长耗时入队 {long_total} 槽")
    if any_claimed_freed and not parts:
        parts.append("顺手收取待领成品")

    event = (
        TaskEventContribution(
            module="工厂",
            status="success",
            title="生产建筑排产完成",
            desc=" · ".join(parts),
            meta={
                "instantCrafted": dict(instant_crafted_this_run),
                "longQueued": dict(long_queued_this_run),
                "nextWakeupMs": next_wakeup_ms,
            },
        )
        if made_progress
        else None
    )

    if preempted_now:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=made_progress,
            action_evidences=action_evidences,
            resume_context={"visited_buildings": list(visited_order)},
            event=event,
        )

    if enter_waiting_resource:
        return TaskExecutionDraft.waiting_resource(
            wait_summary=wait_summary or "等待工厂排产上游原料补齐",
            claimed_made_progress=made_progress,
            action_evidences=action_evidences,
            event=event,
        )

    unmet_no_progress = bool(no_change_limit_hit and not made_progress)
    is_verified_noop = (not made_progress) and (not unmet_no_progress)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=made_progress,
        action_evidences=action_evidences,
        verified_noop=is_verified_noop,
        verified_noop_reason=(
            "已巡检常驻工厂，当前无需新增排产" if is_verified_noop else ""
        ),
        unmet_goal_without_progress=unmet_no_progress,
        no_change_attempts=no_change_attempts,
        event=event,
    )


__all__ = [
    "ProduceSkipCheckResult",
    "compute_earliest_factory_wakeup_ms",
    "evaluate_produce_skip_decision",
    "execute_unified_factory_produce",
    "extract_order_demands_and_priorities",
    "resolve_disabled_regular_factories",
    "resolve_regular_targets_from_projection",
]
