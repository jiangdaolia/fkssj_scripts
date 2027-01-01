"""第 2 波：纯内存离线规划、按预计时长从短到长零回头执行与本轮结束非空保证（ADR-0024）。

核心契约：
1. 在已打开的工厂面板内不退回 HUD，调用 `#181` 的 `plan_wave2_buildings` 纯内存离线规划并按从短到长排序；
2. 仅访问本波有货要排的常规厂，每厂最多访问 1 次，彻底移除第 2 波内跨厂回头补他厂秒产循环；
3. 到达空厂后先原地补满本厂当前缺口的已知秒产（全点完 0 气泡 -> 等队空 -> OCR 复核有界闭环），再按统一
   `<= 5 分钟` 上限（空厂单件 `> 5 分钟` 排 1 件即停）排货；
4. 严格落实 Spec #179 补充评论全部 4 条本轮结束非空执行层保障：
   - 保障 1：空厂实机详情卡遇到真实缺料/满仓时，原地动态回退挑选本厂下一个可造且未满库存的非秒产直至入队；
   - 保障 2：空厂第 1 槽探测晋升新秒产并原地补满后，继续选本厂下一个未满库存非秒产入队；
   - 保障 3：Wave 1 记为短剩余（`< 5 分钟`）的非空厂在到达时（或规划后流逝期间）若原队列已自然完工清空，
     自动切换为空厂逻辑（先补本厂秒产、再按空厂规则排货）；
   - 保障 4：结合离线规划与实时库存兜底，绝不因跨厂共享原料保守估算把仍有可造替代项的空厂整座丢弃。
"""

from __future__ import annotations

from backend.engine.modules.island.factory.vision import (
    ordered_recipes_for_building,
    resolve_recipe_slot_index,
)
from backend.engine.modules.island.factory.ledger_sync import (
    _deduct_ingredients_fac,
    _reconcile_queue_delta_and_credit_stock_fac,
)

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Literal

from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    compute_higher_priority_forbidden_items,
    compute_restock_forbidden_items,
    resolve_cycle_overshoot_policy,
    resolve_regular_factory_targets,
    select_next_item_for_empty_building,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    compute_queue_next_claim_at_ms,
    estimate_queue_known_remaining_s,
    needs_daily_slot1_duration_refresh,
    project_building_progress,
)
from backend.engine.factory_wave2_planner import (
    Wave2BuildingPlan,
    Wave2BuildingSnapshot,
    compute_ring_shortest_distance,
    plan_wave2_buildings,
)
from backend.engine.shared.vision_io import raise_if_interrupted
from backend.engine.modules.island.factory.collect_ops import _FactoryRingNavigator
from backend.engine.modules.island.factory.click_ops import (
    _click_and_probe_slot1_unknown,
    _click_queue_single_no_probe,
    _expand_queue_slots,
    _observe_building_panel_queue,
    resolve_entry_queue_under_5s,
)
from backend.engine.modules.island.factory.instant_ops import (
    drain_consumed_empty_instant_refills,
    empty_building_needs_instant_refill,
    top_up_empty_building_instants,
)
from backend.engine.modules.island.factory.runtime import UnifiedProduceRuntime

_DURATION_EPSILON_S: float = 1e-9




@dataclass(frozen=True)
class _ProjectedQueueSnapshot:
    remaining_slots: tuple[str, ...]
    slot1_remaining_s: float | None
    known_remaining_s: float
    has_unknown_slot: bool


def _project_non_empty_queue_at(
    runtime: UnifiedProduceRuntime,
    bldg: str,
    now_ms: int,
) -> _ProjectedQueueSnapshot | None:
    """按 `now_ms` 使用多槽时间推进投影非空厂当前真实队列与已知剩余总时长。"""
    dyn = runtime.state.dynamic.buildings.get(bldg)
    existing_slots = tuple(
        runtime.queue_slots_by_building.get(bldg)
        or (dyn.queue_slots if dyn is not None else ())
    )
    if not existing_slots:
        return None
    if dyn is not None:
        base_state = (
            dyn
            if tuple(dyn.queue_slots) == existing_slots
            else BuildingQueueState(
                official_name=bldg,
                queue_slots=existing_slots,
                slot1_remaining_s=dyn.slot1_remaining_s,
                recorded_at_ms=dyn.recorded_at_ms,
                queue_capacity=dyn.queue_capacity,
                level=dyn.level,
                next_claim_at_ms=dyn.next_claim_at_ms,
            )
        )
        proj = project_building_progress(
            base_state,
            runtime.state.daily,
            now_ms=now_ms,
            recipes=runtime.ctx.recipes,
            observed_instant_items=runtime.effective_instant_items,
            permanent_instant_items=runtime.state.permanent.permanent_instant_items,
        )
        rem_slots = tuple(proj.predicted_remaining_slots)
        adj_slot1_rem = (
            max(0.0, (int(proj.next_completion_ms) - int(now_ms)) / 1000.0)
            if proj.next_completion_ms is not None
            else None
        )
    else:
        rem_slots = existing_slots
        adj_slot1_rem = None
    rem_s, has_unknown = estimate_queue_known_remaining_s(
        queue_slots=rem_slots,
        slot1_remaining_s=adj_slot1_rem,
        daily=runtime.state.daily,
        permanent_instant_items=runtime.effective_instant_items,
        recipes=runtime.ctx.recipes,
    )
    return _ProjectedQueueSnapshot(
        remaining_slots=rem_slots,
        slot1_remaining_s=adj_slot1_rem,
        known_remaining_s=rem_s,
        has_unknown_slot=has_unknown,
    )


def _collect_short_non_empty_buildings(
    runtime: UnifiedProduceRuntime,
    *,
    exclude_buildings: Collection[str] = (),
) -> list[str]:
    """筛出整队已知剩余总时长严格 < 5 分钟、不含未知槽且仍有空槽的非空常规厂（按巡检序）。"""
    now_ms = runtime.ctx.now_ms()
    excluded = set(exclude_buildings)
    order_hint = list(runtime.visited_order) + [
        b for b in sorted(runtime.non_empty_buildings) if b not in runtime.visited_order
    ]
    out: list[str] = []
    for bldg in order_hint:
        if (
            bldg in excluded
            or bldg not in runtime.non_empty_buildings
            or bldg in runtime.empty_buildings
            or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or bldg in runtime.disabled_set
            or runtime.ctx.degradation.is_building_degraded(bldg)
        ):
            continue
        snap = _project_non_empty_queue_at(runtime, bldg, now_ms)
        if (
            snap is None
            or not snap.remaining_slots
            or len(snap.remaining_slots) >= DEFAULT_QUEUE_CAPACITY
        ):
            continue
        if snap.has_unknown_slot or snap.known_remaining_s >= runtime.cycle_seconds:
            continue
        out.append(bldg)
    return out


def _is_projected_effectively_empty(snap: _ProjectedQueueSnapshot | None) -> bool:
    if snap is None or not snap.remaining_slots:
        return True
    return (not snap.has_unknown_slot) and (
        snap.known_remaining_s < DEFAULT_ENTRY_EMPTY_THRESHOLD_S
    )


def _build_wave2_snapshots(
    runtime: UnifiedProduceRuntime,
    *,
    exclude_buildings: Collection[str] = (),
) -> list[Wave2BuildingSnapshot]:
    """冻结当前全部可调度常规厂的 Wave 2 队列状态快照（自动将自然清空的短剩余非空厂转为空厂）。"""
    now_ms = runtime.ctx.now_ms()
    excluded = set(exclude_buildings)
    candidates: list[str] = []
    seen: set[str] = set()
    for bldg in list(runtime.visited_order) + sorted(
        runtime.empty_buildings | runtime.non_empty_buildings
    ):
        if (
            not bldg
            or bldg in seen
            or bldg in excluded
            or bldg in EXCLUDED_REGULAR_FACTORY_BUILDINGS
            or bldg in runtime.disabled_set
            or runtime.ctx.degradation.is_building_degraded(bldg)
        ):
            continue
        if bldg not in runtime.empty_buildings and bldg not in runtime.non_empty_buildings:
            continue
        seen.add(bldg)
        candidates.append(bldg)

    snaps: list[Wave2BuildingSnapshot] = []
    for bldg in candidates:
        if bldg in runtime.empty_buildings:
            snaps.append(Wave2BuildingSnapshot(building=bldg, is_empty=True))
            continue
        proj_snap = _project_non_empty_queue_at(runtime, bldg, now_ms)
        if _is_projected_effectively_empty(proj_snap):
            # 保障 #3：规划前推算已自然清空的短剩余非空厂直接转为空厂规划
            runtime.empty_buildings.add(bldg)
            runtime.non_empty_buildings.discard(bldg)
            runtime.slot1_blocked_buildings.discard(bldg)
            runtime.queue_slots_by_building[bldg] = []
            runtime.free_slots_by_building[bldg] = DEFAULT_QUEUE_CAPACITY
            snaps.append(Wave2BuildingSnapshot(building=bldg, is_empty=True))
            continue
        assert proj_snap is not None
        snaps.append(
            Wave2BuildingSnapshot(
                building=bldg,
                is_empty=False,
                occupied_slots=len(proj_snap.remaining_slots),
                known_remaining_s=proj_snap.known_remaining_s,
                has_unknown_slot=proj_snap.has_unknown_slot,
            )
        )
    return snaps


def _pop_next_wave2_plan(
    remaining: list[Wave2BuildingPlan],
    *,
    ring_order: list[str],
    current_building: str | None,
) -> Wave2BuildingPlan:
    """严守离线规划依赖层与因果序：仅在队首连续同依赖层同档同长平局组内按实时双向环距破平。"""
    head = remaining[0]
    head_tier = (head.dependency_rank, head.sort_bucket, round(head.sort_duration_s, 6))
    best_idx = 0
    best_key: tuple[int, str] | None = None
    for idx, plan in enumerate(remaining):
        if (
            plan.dependency_rank,
            plan.sort_bucket,
            round(plan.sort_duration_s, 6),
        ) != head_tier:
            break
        dist = compute_ring_shortest_distance(ring_order, current_building, plan.building)
        key = (dist, plan.building)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx
    return remaining.pop(best_idx)


def _dispatch_wave2_click_outcome(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    bldg: str,
    decision: Any,
    node: Any,
    bldg_scroll: dict[str, bool],
    bldg_skipped_items: set[str],
    outcome: str,
    ev: Any,
    post_frame: Any,
) -> tuple[Literal["continue", "continue_reset_sel", "break", "return", "queued"], int]:
    """统一分发 Wave 2 分支 A（未知第 1 槽探测）与分支 B（已知非秒产直排）的点击 outcome。

    集中处理抢占、预留礼让、缺料/满仓动态回退、队满、无变化及 `crafted_instant` 晋升后原地补秒产；
    补秒产后同步校验 `slot1_blocked_buildings` / `empty_buildings`，若他项触发自愈降级塞住队首则
    立即返回 `"return"` 退出空厂续排，保留动态账本槽 1。
    """
    navigator.frame = post_frame

    if outcome == "preempted":
        runtime.preempted_now = True
        return "break", 0
    if outcome == "priority_yield":
        bldg_skipped_items.add(decision.item)
        return "continue", 0
    if outcome in (
        "stock_cap",
        "shortage_modal",
        "shortage",
        "already_satisfied",
    ):
        if outcome == "stock_cap":
            runtime.stock_capped_hit.add(decision.item)
        elif outcome == "shortage_modal":
            runtime.shortage_items_hit.add(decision.item)
            runtime.shortage_modal_items_hit.add(decision.item)
        elif outcome == "shortage":
            runtime.shortage_items_hit.add(decision.item)
        # 保障 #1：绝不放弃整厂，跳过该品动态回退挑选下一个可造非秒产
        bldg_skipped_items.add(decision.item)
        return "continue", 0
    if outcome == "queue_full":
        runtime.free_slots_by_building[bldg] = 0
        return "break", 0
    if outcome == "no_change":
        if runtime.record_no_change():
            return "break", 0
        return "continue", 0

    runtime.consecutive_no_change = 0
    if ev is not None:
        runtime.action_evidences.append(ev)
    _deduct_ingredients_fac(node, runtime.raw_inventory)
    produced = max(1, node.yield_per_batch)

    if outcome == "crafted_instant":
        runtime.raw_inventory[decision.item] = (
            runtime.raw_inventory.get(decision.item, 0) + produced
        )
        runtime.record_instant_production(bldg, decision.item, produced)
        runtime.effective_instant_items.add(decision.item)
        runtime.effective_instant_items.update(
            runtime.state.permanent.permanent_instant_items
        )
        if decision.item not in runtime.prior_observed:
            runtime.newly_observed_instant.add(decision.item)
            b_res_cur = runtime.ensure_building_result(bldg)
            if decision.item not in b_res_cur.newly_observed_instant_items:
                runtime.update_building_result(
                    bldg,
                    newly_observed_instant_items=(
                        *b_res_cur.newly_observed_instant_items,
                        decision.item,
                    ),
                )
        # 保障 #2：晋升永久秒产后原地补满本厂秒产（0 气泡、0 跨厂回头）
        _p_cnt, _p_cons, p_prod, _p_unrec = top_up_empty_building_instants(
            runtime,
            bldg,
            navigator,
            scroll_state=bldg_scroll,
            already_selected_item=decision.item,
        )
        all_prod = dict(p_prod)
        all_prod[decision.item] = all_prod.get(decision.item, 0) + produced
        runtime.enqueue_unlocked_downstream_empty_instants(
            all_prod, current_building=bldg
        )
        # 若补秒产期间他项触发自愈降级或阻塞队首，立即按非空/受阻态退出，保留账本槽 1（不以 occupied_slots=0 续排）
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or bldg in runtime.slot1_blocked_buildings
            or bldg not in runtime.empty_buildings
        ):
            return "return", produced
        return "continue_reset_sel", produced

    return "queued", produced


def _execute_single_wave2_building(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    bldg: str,
    planned_is_empty: bool,
) -> None:
    """进入单座常规厂完成第 2 波执行（每厂最多进 1 次，0 跨厂折返，严守 4 条非空不变量）。"""
    if not navigator.navigate_to(
        bldg,
        ring_size_hint=len(runtime.visited_order),
        stage_prefix="task_produce_wave2",
    ):
        if navigator.preempted:
            runtime.preempted_now = True
        return

    bldg_ordered = ordered_recipes_for_building(runtime.ctx.recipes, bldg)
    bldg_scroll = {"row3": False}
    fw_stock_cfg = (
        int(runtime.fac_proj.fresh_water.effective_stock)
        if runtime.fac_proj.fresh_water.enabled
        else 0
    )

    # ── 到达现场判定空厂 vs 非空厂（保障 #3：短剩余非空厂自然清空则自动切换为空厂逻辑） ──
    is_empty_target = bool(planned_is_empty)
    queued_slots_this_bldg: list[str] = []
    slot1_rem_this_bldg: float | None = None
    slot1_anchor_ms: int | None = None
    accumulated_s = 0.0

    (
        obs_frame,
        templates,
        _obs_unlocked,
        obs_slot_items,
        obs_in_progress,
        obs_occ,
        obs_slot1_rem_s,
        obs_bldg_stock,
        obs_bldg_cap,
    ) = _observe_building_panel_queue(
        runtime.ctx,
        navigator.frame,
        official_name=bldg,
        ordered_recipes=bldg_ordered,
        level=runtime.building_levels.get(bldg),
        first_pass_inspect_cells=False,
        state=runtime.state,
        raw_inventory=runtime.raw_inventory,
    )
    navigator.frame = obs_frame
    if obs_bldg_stock or obs_bldg_cap is not None:
        runtime.record_building_stock_snapshot(bldg, obs_bldg_stock, obs_bldg_cap)

    if obs_occ > 0:
        live_res = resolve_entry_queue_under_5s(
            runtime,
            navigator,
            templates=templates,
            slot_items=obs_slot_items,
            bldg_in_progress=obs_in_progress,
            queue_occupied=obs_occ,
            slot1_remaining_s=obs_slot1_rem_s,
        )
        if live_res.preempted:
            return
        obs_occ = live_res.queue_occupied
        obs_slot_items = live_res.slot_items
        obs_in_progress = live_res.bldg_in_progress
        obs_slot1_rem_s = live_res.slot1_remaining_s

    if obs_occ == 0:
        # 现场确认为空厂（包括原短剩余非空厂自然完工清空 -> 自动转空厂逻辑！）
        if not is_empty_target:
            _reconcile_queue_delta_and_credit_stock_fac(
                runtime.ctx,
                runtime.state,
                building=bldg,
                observed_queue_slots=(),
                slot1_remaining_s=None,
                claimed_finished=False,
                working_inventory=runtime.raw_inventory,
            )
        is_empty_target = True
        runtime.empty_buildings.add(bldg)
        runtime.non_empty_buildings.discard(bldg)
        runtime.slot1_blocked_buildings.discard(bldg)
        runtime.queue_slots_by_building[bldg] = []
        runtime.free_slots_by_building[bldg] = DEFAULT_QUEUE_CAPACITY
        queued_slots_this_bldg = []
        slot1_rem_this_bldg = None
        accumulated_s = 0.0
    else:
        # 现场确认为非空厂：绝不取消原队，结合现场读数与账本投影算实时剩余时长
        is_empty_target = False
        now_enter_ms = runtime.ctx.now_ms()
        obs_tuple_live = _expand_queue_slots(
            obs_slot_items, obs_in_progress, queue_occupied=obs_occ
        )
        rem_live_s, has_unknown_live = estimate_queue_known_remaining_s(
            queue_slots=obs_tuple_live,
            slot1_remaining_s=obs_slot1_rem_s,
            daily=runtime.state.daily,
            permanent_instant_items=runtime.effective_instant_items,
            recipes=runtime.ctx.recipes,
        )
        if (
            has_unknown_live
            or len(obs_tuple_live) >= DEFAULT_QUEUE_CAPACITY
            or rem_live_s >= runtime.cycle_seconds - _DURATION_EPSILON_S
        ):
            # 现场不可续排：同步最新队列状态即可
            runtime.empty_buildings.discard(bldg)
            runtime.non_empty_buildings.add(bldg)
            runtime.slot1_blocked_buildings.add(bldg)
            runtime.queue_slots_by_building[bldg] = list(obs_tuple_live)
            runtime.free_slots_by_building[bldg] = max(
                0, DEFAULT_QUEUE_CAPACITY - len(obs_tuple_live)
            )
            b_next_ms = compute_queue_next_claim_at_ms(
                now_ms=now_enter_ms,
                queue_slots=obs_tuple_live,
                slot1_remaining_s=obs_slot1_rem_s,
                daily=runtime.state.daily,
                permanent_instant_items=runtime.effective_instant_items,
                recipes=runtime.ctx.recipes,
            )
            runtime.state.dynamic.buildings[bldg] = BuildingQueueState(
                official_name=bldg,
                queue_slots=obs_tuple_live,
                slot1_remaining_s=obs_slot1_rem_s,
                recorded_at_ms=now_enter_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=runtime.building_levels.get(bldg),
                next_claim_at_ms=b_next_ms,
            )
            persist_factory_progress_state(runtime.ctx, runtime.state)
            return
        queued_slots_this_bldg = list(obs_tuple_live)
        slot1_rem_this_bldg = obs_slot1_rem_s
        accumulated_s = float(rem_live_s)
        slot1_anchor_ms = now_enter_ms

    # ── 空厂第一步：原地先补满本厂当前缺口的已知秒产（不点气泡、0 跨厂回头） ──
    if is_empty_target:
        _top_cnt, _top_cons, _top_prod, _unrec = top_up_empty_building_instants(
            runtime,
            bldg,
            navigator,
            scroll_state=bldg_scroll,
        )
        if runtime.preempted_now or runtime.no_change_limit_hit:
            return
        if bldg in runtime.slot1_blocked_buildings or bldg not in runtime.empty_buildings:
            return

    occupied_slots = len(queued_slots_this_bldg)
    initial_occupied_slots = occupied_slots
    bldg_skipped_items: set[str] = set()
    last_selected_item: str | None = None
    stopped_on_unknown_slot = False
    # 基于该厂真实解锁表（不受本轮临时跳过项影响）判断是否允许跨周期填充：
    # 1) 单解锁品厂；2) 当前已解锁配方 DAG 中无下游的终端厂（混有秒产且非空续排遇同厂秒产缺口时不续杯）。
    full_unlocked_map = runtime.current_unlocked_map() or None
    bldg_targets = resolve_regular_factory_targets(
        runtime.ctx.recipes,
        unlocked_items_by_building=full_unlocked_map,
        disabled_factories=runtime.disabled_factories,
        keep_stock=runtime.fac_proj.effective_keep_stock,
        fresh_water_stock=fw_stock_cfg,
        stock_cap=runtime.proj.native_stock_cap,
    )
    allow_overshoot_cycle, yield_for_instant = resolve_cycle_overshoot_policy(
        bldg,
        occupied_slots=occupied_slots,
        recipes=runtime.ctx.recipes,
        targets=bldg_targets,
        raw_inventory=runtime.raw_inventory,
        in_progress_by_item=runtime.in_progress_by_item,
        permanent_instant_items=runtime.effective_instant_items,
        unlocked_items_by_building=full_unlocked_map,
        disabled_factories=runtime.disabled_factories,
        stock_cap=runtime.proj.native_stock_cap,
        demand_rows=runtime.demand_rows,
        demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
    )
    if yield_for_instant:
        return

    # ── 统一 `<= 5 分钟` 封顶排货循环（保障 #1 实机缺料/满仓动态回退 + 保障 #2 探测晋升新秒产后继续选非秒产） ──
    for _cycle_iter in range(24):
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break

        live_elapsed_s = (
            max(0.0, (runtime.ctx.now_ms() - slot1_anchor_ms) / 1000.0)
            if (slot1_anchor_ms is not None and occupied_slots > 0)
            else 0.0
        )
        live_accumulated_s = max(0.0, accumulated_s - live_elapsed_s)
        if (
            occupied_slots >= DEFAULT_QUEUE_CAPACITY
            or (
                occupied_slots > 0
                and live_accumulated_s >= runtime.cycle_seconds - _DURATION_EPSILON_S
            )
            or stopped_on_unknown_slot
        ):
            break

        temp_unlocked = runtime.current_unlocked_map()
        if bldg_skipped_items:
            cur_b_items = set(
                temp_unlocked.get(bldg, frozenset(r.item for r in bldg_ordered))
            )
            temp_unlocked[bldg] = frozenset(cur_b_items - bldg_skipped_items)

        known_durs_now = {
            k: float(v)
            for k, v in runtime.state.daily.observed_effective_durations_s.items()
            if v is not None and float(v) > 0.0
        }
        # 空厂第 1 槽无预算上限（保障非空与单件超循环周期排 1 件）；
        # 第 2~6 槽与短剩余非空厂空槽：多品厂严守 <= 循环周期，单解锁品厂允许刚好覆盖周期（仍要求已知正耗时）
        slot_budget_s = (
            None
            if (occupied_slots == 0 or allow_overshoot_cycle)
            else max(0.0, runtime.cycle_seconds - live_accumulated_s)
        )
        req_known_dur = occupied_slots > 0 and allow_overshoot_cycle
        decision = select_next_item_for_empty_building(
            bldg,
            recipes=runtime.ctx.recipes,
            unlocked_items_by_building=temp_unlocked or None,
            disabled_factories=runtime.disabled_factories,
            keep_stock=runtime.fac_proj.effective_keep_stock,
            fresh_water_stock=fw_stock_cfg,
            stock_cap=runtime.proj.native_stock_cap,
            demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
            raw_inventory=runtime.raw_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            demand_rows=runtime.demand_rows,
            permanent_instant_items=runtime.effective_instant_items,
            daily_known_durations_s=known_durs_now,
            daily_non_instant_items=runtime.state.daily.daily_non_instant_items,
            max_known_duration_s=slot_budget_s,
            require_known_duration=req_known_dur,
        )
        if decision is None:
            break

        node = runtime.ctx.recipes.get(decision.item)
        if node is None:
            bldg_skipped_items.add(decision.item)
            continue
        slot_idx = resolve_recipe_slot_index(
            node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        already_sel = last_selected_item == decision.item
        if decision.is_order_demand and decision.order_priority_rank is not None:
            forbidden_ings = compute_higher_priority_forbidden_items(
                runtime.demand_rows,
                decision.order_priority_rank,
                recipes=runtime.ctx.recipes,
            )
        else:
            forbidden_ings = compute_restock_forbidden_items(
                runtime.demand_rows,
                recipes=runtime.ctx.recipes,
            )

        # 分支 A：空厂第 1 槽且耗时未知或今日尚未实测刷新 -> 点 1 件等 5 秒实机探测（0 气泡点击，每天每品最多刷新一次）
        needs_slot1_probe = occupied_slots == 0 and (
            (not decision.is_known_duration)
            or needs_daily_slot1_duration_refresh(runtime.state, decision.item)
        )
        if needs_slot1_probe:
            outcome, unit_dur_s, rem_s, ev, post_f = _click_and_probe_slot1_unknown(
                runtime.ctx,
                runtime.state,
                official_name=bldg,
                node=node,
                slot_fallback_idx=slot_idx,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                already_selected=already_sel,
                raw_inventory=runtime.raw_inventory,
                forbidden_ingredients=forbidden_ings,
                live_calibrated_items=runtime.live_calibrated_items,
            )
            last_selected_item = decision.item
            directive, produced = _dispatch_wave2_click_outcome(
                runtime,
                navigator,
                bldg=bldg,
                decision=decision,
                node=node,
                bldg_scroll=bldg_scroll,
                bldg_skipped_items=bldg_skipped_items,
                outcome=outcome,
                ev=ev,
                post_frame=post_f,
            )
            if directive == "return":
                return
            if directive == "break":
                break
            if directive == "continue_reset_sel":
                last_selected_item = None
                continue
            if directive == "continue":
                continue

            eff_dur = (
                float(unit_dur_s)
                if (unit_dur_s is not None and unit_dur_s > 0)
                else float(DEFAULT_MISSING_COUNTDOWN_FALLBACK_S)
            )
            occupied_slots += 1
            queued_slots_this_bldg.append(decision.item)
            slot1_rem_this_bldg = rem_s if rem_s is not None else eff_dur
            slot1_anchor_ms = runtime.ctx.now_ms()
            accumulated_s = float(slot1_rem_this_bldg)
            runtime.in_progress_by_item[decision.item] = (
                runtime.in_progress_by_item.get(decision.item, 0) + produced
            )
            runtime.record_long_queue(
                bldg,
                decision.item,
                produced,
                is_order=decision.is_order_demand,
            )
            # 单件实测耗时 > 循环周期 -> 排这 1 件即停
            if eff_dur > runtime.cycle_seconds + _DURATION_EPSILON_S:
                break
            continue

        # 分支 B：已知非秒产 0 等待直排（0 气泡点击）
        outcome, rem_s, ev, post_f = _click_queue_single_no_probe(
            runtime.ctx,
            runtime.state,
            official_name=bldg,
            node=node,
            slot_fallback_idx=slot_idx,
            ordered_recipes=bldg_ordered,
            scroll_state=bldg_scroll,
            already_selected=already_sel,
            raw_inventory=runtime.raw_inventory,
            forbidden_ingredients=forbidden_ings,
            live_calibrated_items=runtime.live_calibrated_items,
            allow_instant_promotion=(occupied_slots == 0),
        )
        last_selected_item = decision.item
        directive, produced = _dispatch_wave2_click_outcome(
            runtime,
            navigator,
            bldg=bldg,
            decision=decision,
            node=node,
            bldg_scroll=bldg_scroll,
            bldg_skipped_items=bldg_skipped_items,
            outcome=outcome,
            ev=ev,
            post_frame=post_f,
        )
        if directive == "return":
            return
        if directive == "break":
            break
        if directive == "continue_reset_sel":
            last_selected_item = None
            continue
        if directive == "continue":
            continue

        occupied_slots += 1
        queued_slots_this_bldg.append(decision.item)
        runtime.in_progress_by_item[decision.item] = (
            runtime.in_progress_by_item.get(decision.item, 0) + produced
        )
        runtime.record_long_queue(
            bldg,
            decision.item,
            produced,
            is_order=decision.is_order_demand,
        )

        if decision.is_known_duration and decision.known_duration_s is not None:
            unit_known_s = float(decision.known_duration_s)
            if occupied_slots == 1:
                slot1_rem_this_bldg = (
                    rem_s if (rem_s is not None and rem_s > 0) else unit_known_s
                )
                slot1_anchor_ms = runtime.ctx.now_ms()
                accumulated_s = float(slot1_rem_this_bldg)
                # 单件已知耗时 > 循环周期 -> 排这 1 件即停
                if unit_known_s > runtime.cycle_seconds + _DURATION_EPSILON_S:
                    break
            else:
                accumulated_s += unit_known_s
        else:
            stopped_on_unknown_slot = True
            break

    # ── 本厂排完收尾（不点气泡、绝不跨厂回头补他厂秒产） ──
    if occupied_slots > initial_occupied_slots:
        now_end_ms = runtime.ctx.now_ms()
        if slot1_anchor_ms is not None and slot1_rem_this_bldg is not None:
            tmp_state = BuildingQueueState(
                official_name=bldg,
                queue_slots=tuple(queued_slots_this_bldg),
                slot1_remaining_s=slot1_rem_this_bldg,
                recorded_at_ms=slot1_anchor_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=runtime.building_levels.get(bldg),
            )
            end_proj = project_building_progress(
                tmp_state,
                runtime.state.daily,
                now_ms=now_end_ms,
                recipes=runtime.ctx.recipes,
                observed_instant_items=runtime.effective_instant_items,
                permanent_instant_items=runtime.state.permanent.permanent_instant_items,
            )
            if end_proj.predicted_remaining_slots:
                queued_slots_this_bldg = list(end_proj.predicted_remaining_slots)
                occupied_slots = len(queued_slots_this_bldg)
                slot1_rem_this_bldg = (
                    max(0.0, (int(end_proj.next_completion_ms) - now_end_ms) / 1000.0)
                    if end_proj.next_completion_ms is not None
                    else None
                )

        runtime.empty_buildings.discard(bldg)
        runtime.non_empty_buildings.add(bldg)
        runtime.slot1_blocked_buildings.add(bldg)
        runtime.queue_slots_by_building[bldg] = list(queued_slots_this_bldg)
        runtime.free_slots_by_building[bldg] = max(
            0, DEFAULT_QUEUE_CAPACITY - occupied_slots
        )
        runtime.update_building_result(
            bldg, free_slots_after=runtime.free_slots_by_building[bldg]
        )

        bldg_next_claim_ms = compute_queue_next_claim_at_ms(
            now_ms=now_end_ms,
            queue_slots=tuple(queued_slots_this_bldg),
            slot1_remaining_s=slot1_rem_this_bldg,
            daily=runtime.state.daily,
            permanent_instant_items=runtime.effective_instant_items,
            recipes=runtime.ctx.recipes,
        )
        runtime.state.dynamic.buildings[bldg] = BuildingQueueState(
            official_name=bldg,
            queue_slots=tuple(queued_slots_this_bldg),
            slot1_remaining_s=slot1_rem_this_bldg,
            recorded_at_ms=now_end_ms,
            queue_capacity=DEFAULT_QUEUE_CAPACITY,
            level=runtime.building_levels.get(bldg),
            next_claim_at_ms=bldg_next_claim_ms,
        )
        persist_factory_progress_state(runtime.ctx, runtime.state)

    bldg_snap_stock = {
        r.item: runtime.raw_inventory[r.item]
        for r in bldg_ordered
        if r.item in runtime.raw_inventory
    }
    if bldg_snap_stock:
        runtime.record_building_stock_snapshot(bldg, bldg_snap_stock)


def run_wave2_offline_plan_and_execute(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
) -> None:
    """第 2 波总执行：纯内存离线规划 + 按短到长零回头执行 + 未访建筑非空兜底（每厂最多访问 1 次）。"""
    fw_stock_cfg = (
        int(runtime.fac_proj.fresh_water.effective_stock)
        if runtime.fac_proj.fresh_water.enabled
        else 0
    )
    visited_wave2: set[str] = set()

    # 最多 2 趟：第 1 趟执行 Wave 1 冻结快照生成的离线计划；
    # 第 2 趟仅检查尚未访问过且在执行期间自然清空的短剩余非空厂（保障 #3）或因实机未消耗原料恢复可造的空厂（保障 #4），
    # 始终严格保证每座常规厂第 2 波最多访问 1 次！
    for _pass_idx in range(2):
        if runtime.preempted_now or runtime.no_change_limit_hit:
            break
        wave2_snapshots = _build_wave2_snapshots(
            runtime, exclude_buildings=visited_wave2
        )
        if not wave2_snapshots:
            break
        known_durs_map = {
            k: float(v)
            for k, v in runtime.state.daily.observed_effective_durations_s.items()
            if v is not None and float(v) > 0.0
        }
        planned = list(
            plan_wave2_buildings(
                wave2_snapshots,
                recipes=runtime.ctx.recipes,
                unlocked_items_by_building=runtime.current_unlocked_map() or None,
                disabled_factories=runtime.disabled_factories,
                keep_stock=runtime.fac_proj.effective_keep_stock,
                fresh_water_stock=fw_stock_cfg,
                stock_cap=runtime.proj.native_stock_cap,
                demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
                raw_inventory=runtime.raw_inventory,
                in_progress_by_item=runtime.in_progress_by_item,
                demand_rows=runtime.demand_rows,
                permanent_instant_items=runtime.effective_instant_items,
                daily_known_durations_s=known_durs_map,
                daily_non_instant_items=runtime.state.daily.daily_non_instant_items,
                daily_calibration=runtime.state.daily,
                ring_order=runtime.visited_order,
                current_building=navigator.building,
                max_batch_seconds=runtime.cycle_seconds,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
            )
        )
        if not planned:
            break

        while planned:
            raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
            if (
                runtime.preempted_now
                or runtime.no_change_limit_hit
                or runtime.ctx.should_preempt()
            ):
                if runtime.ctx.should_preempt():
                    runtime.preempted_now = True
                break
            next_plan = _pop_next_wave2_plan(
                planned,
                ring_order=runtime.visited_order,
                current_building=navigator.building,
            )
            if next_plan.building in visited_wave2:
                continue
            visited_wave2.add(next_plan.building)
            _execute_single_wave2_building(
                runtime,
                navigator,
                bldg=next_plan.building,
                planned_is_empty=next_plan.is_empty,
            )

    # ADR-0030 波尾补回：若存在本波未排非秒产（仍为空厂）但秒产被下游消费低于生效目标水位的空厂，
    # 沿双向最短路径顺路补满（已确认真实缺料或本波已停滞的空厂自动跳过）。
    if not runtime.preempted_now and not runtime.no_change_limit_hit:
        regular_targets = runtime.current_regular_targets()
        unlocked_map = runtime.current_unlocked_map() or None
        for empty_b in list(runtime.empty_buildings):
            if (
                empty_b in runtime.disabled_set
                or empty_b in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                or empty_b in runtime.refill_stalled_buildings
                or runtime.ctx.degradation.is_building_degraded(empty_b)
            ):
                continue
            if empty_building_needs_instant_refill(
                runtime,
                empty_b,
                regular_targets=regular_targets,
                unlocked_map=unlocked_map,
            ):
                runtime.pending_refill_empty_buildings.add(empty_b)

        if runtime.pending_refill_empty_buildings:
            drain_consumed_empty_instant_refills(runtime, navigator)
