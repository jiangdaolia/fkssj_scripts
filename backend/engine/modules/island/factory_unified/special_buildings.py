"""选种厂与兵工厂专属排产封装及安全增量库存同步（CODING_STANDARDS #2）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    compute_higher_priority_forbidden_items,
    compute_restock_forbidden_items,
    is_non_instant_yielded_by_demand_table,
)
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    DEFAULT_ENTRY_EMPTY_THRESHOLD_S,
    DEFAULT_MIN_BATCH_DURATION_S,
    compute_queue_next_claim_at_ms,
    estimate_queue_known_remaining_s,
    needs_daily_slot1_duration_refresh,
)
from backend.engine.modules.island._supply_helpers import ocr_roi
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
    _click_and_probe_slot1_unknown,
)
from backend.engine.pipeline_types import FactoryPass2BuildingResult
from backend.engine.recipe_dag import (
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
)


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def sync_free_stock_delta_to_raw(
    before_free: Mapping[str, int],
    after_free: Mapping[str, int],
    raw_inventory: dict[str, int],
    *,
    newly_calibrated_items: Collection[str] = (),
    ledger_stock: Mapping[str, int] | None = None,
) -> None:
    """仅按自由工作库存增量（或详情卡新校真总库存）同步回 `raw_inventory`。

    严禁全表按 `raw[k] = free[k] + reserved[k]` 反写，杜绝把已被空厂秒产合法消耗至低于
    `reserved` 的无关物品虚增回 `reserved`。
    """
    calibrated_set = set(newly_calibrated_items)
    all_keys = set(before_free.keys()) | set(after_free.keys()) | calibrated_set
    for key in all_keys:
        before_v = int(before_free.get(key, 0))
        after_v = int(after_free.get(key, 0))
        delta = after_v - before_v
        if delta != 0:
            raw_inventory[key] = max(0, int(raw_inventory.get(key, 0)) + delta)
        elif (
            key in calibrated_set
            and ledger_stock is not None
            and key in ledger_stock
        ):
            # 若详情卡刚校真了某项总库存（但因 raw <= reserved 导致 free 维持 0），直接同步总库存真值
            raw_inventory[key] = max(0, int(ledger_stock[key]))


@dataclass(frozen=True)
class SeedFactoryQueueAssessment:
    """选种厂当前队列占用与已知剩余时长统一评估结果（供第 0 步跳过门禁与原地排产复用）。"""

    occupied_slots: int
    free_slots: int
    remaining_s: float
    has_unknown_slot: bool
    is_queue_empty: bool


def assess_seed_factory_queue(
    *,
    existing_queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    free_slots: int,
    daily: Any,
    permanent_instant_items: Collection[str],
    recipes: Mapping[str, Any],
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY,
    treat_under_5s_as_empty: bool = False,
) -> SeedFactoryQueueAssessment:
    """单源评估选种厂队列状态与剩余时长；可选按 Wave 1 `< 5s` 阈值判空对齐。"""
    cap = max(1, int(queue_capacity))
    eff_free = max(0, int(free_slots))
    existing_occ = len(existing_queue_slots)
    if existing_occ == 0 and eff_free < cap:
        existing_occ = cap - eff_free
        rem_s, has_unknown = 0.0, True
    elif existing_occ > 0:
        rem_s, has_unknown = estimate_queue_known_remaining_s(
            queue_slots=tuple(existing_queue_slots),
            slot1_remaining_s=slot1_remaining_s,
            daily=daily,
            permanent_instant_items=permanent_instant_items,
            recipes=recipes,
        )
    else:
        rem_s, has_unknown = 0.0, False

    if (
        treat_under_5s_as_empty
        and existing_occ > 0
        and not has_unknown
        and rem_s < DEFAULT_ENTRY_EMPTY_THRESHOLD_S
    ):
        return SeedFactoryQueueAssessment(
            occupied_slots=0,
            free_slots=cap,
            remaining_s=0.0,
            has_unknown_slot=False,
            is_queue_empty=True,
        )

    is_empty = existing_occ == 0 and eff_free >= cap
    return SeedFactoryQueueAssessment(
        occupied_slots=existing_occ,
        free_slots=eff_free,
        remaining_s=rem_s,
        has_unknown_slot=has_unknown,
        is_queue_empty=is_empty,
    )


def _merge_seed_factory_plan_dicts(
    base_plan: Mapping[str, Any],
    extra_plan: Mapping[str, Any],
) -> dict[str, Any]:
    """将短耗时首槽探测后原地续排的计划条目合并至首轮计划快照（同品同档累加数量）。"""
    merged_entries: list[dict[str, Any]] = []
    index_by_key: dict[tuple[str, str, bool], int] = {}
    for src in (base_plan, extra_plan):
        for raw_entry in src.get("entries") or ():
            if not isinstance(raw_entry, Mapping):
                continue
            entry = dict(raw_entry)
            key = (
                str(entry.get("seed") or ""),
                str(entry.get("tier") or ""),
                bool(entry.get("isInstant", False)),
            )
            qty = max(0, int(entry.get("quantity") or 0))
            if qty <= 0:
                continue
            if key in index_by_key:
                existing = merged_entries[index_by_key[key]]
                existing["quantity"] = max(0, int(existing.get("quantity") or 0)) + qty
            else:
                entry["quantity"] = qty
                index_by_key[key] = len(merged_entries)
                merged_entries.append(entry)
    return {
        "mode": extra_plan.get("mode", base_plan.get("mode")),
        "targetCap": extra_plan.get("targetCap", base_plan.get("targetCap")),
        "totalQuantity": sum(int(e["quantity"]) for e in merged_entries),
        "entries": merged_entries,
    }


def _record_special_building_dynamic_state(
    runtime: Any,
    official_name: str,
    *,
    final_queue_slots: Sequence[str],
    slot1_remaining_s: float | None,
    preserved_next_claim_at_ms: int | None,
    level: int | None,
    mutated_queue: bool,
) -> None:
    """将选种厂/兵工厂最新在产队列与 `next_claim_at_ms` 写入工厂进度账本动态层。"""
    now_ms = runtime.ctx.now_ms()
    slots_tuple = tuple(final_queue_slots)[:DEFAULT_QUEUE_CAPACITY]
    runtime.queue_slots_by_building[official_name] = slots_tuple
    if not slots_tuple:
        next_claim_ms: int | None = None
        eff_rem_s: float | None = None
    elif (
        not mutated_queue
        and preserved_next_claim_at_ms is not None
        and now_ms < int(preserved_next_claim_at_ms)
    ):
        next_claim_ms = int(preserved_next_claim_at_ms)
        eff_rem_s = slot1_remaining_s
    else:
        eff_rem_s = slot1_remaining_s
        next_claim_ms = compute_queue_next_claim_at_ms(
            now_ms=now_ms,
            queue_slots=slots_tuple,
            slot1_remaining_s=eff_rem_s,
            daily=runtime.state.daily,
            permanent_instant_items=runtime.state.permanent.permanent_instant_items,
            recipes=runtime.ctx.recipes,
        )
    runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
        official_name=official_name,
        queue_slots=slots_tuple,
        slot1_remaining_s=eff_rem_s,
        recorded_at_ms=now_ms,
        queue_capacity=DEFAULT_QUEUE_CAPACITY,
        level=level,
        next_claim_at_ms=next_claim_ms,
    )


def service_special_building(
    runtime: Any,
    official_name: str,
    navigator: _FactoryRingNavigator,
    *,
    claimed_freed: bool,
    free_slots: int,
    shortage_dismissed_init: int = 0,
    existing_queue_slots: Sequence[str] = (),
    slot1_remaining_s: float | None = None,
    preserved_next_claim_at_ms: int | None = None,
    level: int | None = None,
) -> None:
    """选种厂（三层护绿洲原种）与兵工厂（6 项独立水位）专属排产与安全增量库存同步。"""
    fac = _fac_module()
    ctx = runtime.ctx
    proj = runtime.proj
    fac_proj = proj.factory

    bldg_ordered = fac.ordered_recipes_for_building(ctx.recipes, official_name)
    bldg_scroll = {"row3": False}
    working_stock = dict(runtime.raw_inventory)
    shortage_dismissed = shortage_dismissed_init

    if official_name == "选种厂":
        if "绿洲原种" not in working_stock and bldg_ordered:
            ing_lines = ocr_roi(
                ctx,
                navigator.frame,
                fac.FACTORY_INGREDIENTS_ROI,
                roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
            )
            obs_ing = fac.parse_recipe_ingredient_stocks(ing_lines, bldg_ordered[0])
            if "绿洲原种" in obs_ing:
                oasis_qty = max(0, int(obs_ing["绿洲原种"]))
                runtime.raw_inventory["绿洲原种"] = oasis_qty
                runtime.state.dynamic.stock["绿洲原种"] = oasis_qty
                working_stock["绿洲原种"] = oasis_qty
                if hasattr(ctx, "observe_live_stock"):
                    ctx.observe_live_stock("绿洲原种", oasis_qty)
        unlocked_seeds = runtime.unlocked_by_building.get("选种厂") or None
        if unlocked_seeds:
            runtime.state.daily.unlocked_items_by_building["选种厂"] = tuple(
                sorted(unlocked_seeds)
            )
        sf_inst_mandatory: dict[str, int] = {}
        sf_inst_idle: dict[str, int] = {}
        sf_long_mandatory: dict[str, int] = {}
        sf_long_idle: dict[str, int] = {}
        sf_newly_obs: list[str] = []
        sf_queued_seq: list[str] = []
        sf_queue_full_hit = False
        sf_last_selected: str | None = None
        sf_slot1_rem_out_s: float | None = None
        sf_slot1_anchor_ms: int | None = None
        replan_after_short_probe = False

        def _live_sf_slot1_rem_s() -> float | None:
            if existing_queue_slots:
                return slot1_remaining_s
            if sf_slot1_rem_out_s is None:
                return None
            if sf_slot1_anchor_ms is None:
                return sf_slot1_rem_out_s
            elapsed_s = max(0.0, (ctx.now_ms() - sf_slot1_anchor_ms) / 1000.0)
            return max(0.0, sf_slot1_rem_out_s - elapsed_s)

        # 空队列执行若动态观测晋升了新秒产（且队列仍全空），或首槽实测出 <=5 分钟短耗时非秒产且尚有空槽/预算，
        # 原地重算并补满剩余秒产或续排第 2~6 槽至接近但不超过 5 分钟（最多 4 轮有界防死循环）。
        for _sf_pass in range(4):
            demand_plan = runtime.current_demand_plan()
            seed_order_gaps = (
                dict(demand_plan.crafted_by_building.get("选种厂", {}))
                if runtime.demand_rows
                else {}
            )
            farm_seed_demands = runtime.current_farm_seed_demands()
            item_rank = dict(demand_plan.item_best_priority_rank)
            working_stock = dict(runtime.raw_inventory)
            current_sf_slots = (
                tuple(existing_queue_slots) + tuple(sf_queued_seq)
            )[:DEFAULT_QUEUE_CAPACITY]
            q_state = assess_seed_factory_queue(
                existing_queue_slots=current_sf_slots,
                slot1_remaining_s=_live_sf_slot1_rem_s(),
                free_slots=free_slots,
                daily=runtime.state.daily,
                permanent_instant_items=runtime.effective_instant_items,
                recipes=ctx.recipes,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                treat_under_5s_as_empty=False,
            )

            seed_plan = fac.build_seed_factory_three_tier_plan(
                ctx,
                seed_stock=working_stock,
                seed_in_production=runtime.in_progress_by_item,
                farm_seed_demands=farm_seed_demands,
                factory_seed_gaps=seed_order_gaps,
                unlocked_seeds=unlocked_seeds,
                stock_cap=runtime.building_stock_cap.get("选种厂"),
                item_best_source_rank=item_rank,
                demand_rows=runtime.demand_rows,
                max_queue_slots=q_state.free_slots,
                instant_seeds=runtime.effective_instant_items,
                is_queue_empty=q_state.is_queue_empty,
                available_oasis=working_stock.get("绿洲原种"),
                max_batch_seconds=DEFAULT_MIN_BATCH_DURATION_S,
                initial_occupied_slots=q_state.occupied_slots,
                initial_accumulated_s=q_state.remaining_s,
                initial_has_unknown_slot=q_state.has_unknown_slot,
            )
            if _sf_pass == 0:
                runtime.seed_factory_plan_out = seed_plan.to_dict()
            elif seed_plan.entries:
                if (
                    replan_after_short_probe
                    and isinstance(runtime.seed_factory_plan_out, Mapping)
                ):
                    runtime.seed_factory_plan_out = _merge_seed_factory_plan_dicts(
                        runtime.seed_factory_plan_out, seed_plan.to_dict()
                    )
                else:
                    runtime.seed_factory_plan_out = seed_plan.to_dict()
            if not seed_plan.entries:
                break

            bldg_inst_seed_gaps = {
                k: v
                for k, v in seed_order_gaps.items()
                if k in runtime.effective_instant_items
            }
            bldg_long_seed_gaps = {
                k: v
                for k, v in seed_order_gaps.items()
                if k not in runtime.effective_instant_items
            }
            sf_exec = fac.execute_seed_factory_three_tier_plan(
                ctx,
                plan=seed_plan,
                free_slots=free_slots,
                working_stock=working_stock,
                working_in_progress=runtime.in_progress_by_item,
                action_evidences=runtime.action_evidences,
                allow_idle=True,
                effective_instant_items=runtime.effective_instant_items,
                prior_observed_instant=runtime.prior_observed,
                live_calibrated_items=runtime.live_calibrated_items,
                remaining_long_gaps=bldg_long_seed_gaps,
                remaining_instant_gaps=bldg_inst_seed_gaps,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                consecutive_no_change=runtime.consecutive_no_change,
                max_consecutive_no_change=DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
                initial_selected_item=sf_last_selected,
                claim_bubble_on_instant=False,
                raw_inventory=runtime.raw_inventory,
                progress_state=runtime.state,
                free_slots_by_building=runtime.free_slots_by_building,
                slot1_blocked_buildings=runtime.slot1_blocked_buildings,
                navigator=navigator,
            )
            sf_last_selected = sf_exec.last_selected_item
            free_slots = sf_exec.free_slots_after
            runtime.free_slots_by_building[official_name] = free_slots
            runtime.consecutive_no_change = sf_exec.consecutive_no_change
            runtime.no_change_attempts += sf_exec.no_change_attempts
            if sf_exec.no_change_limit_hit:
                runtime.no_change_limit_hit = True
            if sf_exec.preempted:
                runtime.preempted_now = True
            if sf_exec.queue_full_hit:
                sf_queue_full_hit = True
            shortage_dismissed += sf_exec.shortage_modal_dismissed
            runtime.stock_capped_hit.update(sf_exec.stock_capped_items)
            runtime.long_queued_items_hit.update(sf_exec.long_queued_items)
            for s_k, s_v in sf_exec.instant_mandatory_crafted.items():
                runtime.order_demands[s_k] = max(0, runtime.order_demands.get(s_k, 0) - s_v)
                runtime.instant_crafted_this_run[s_k] = (
                    runtime.instant_crafted_this_run.get(s_k, 0) + s_v
                )
                sf_inst_mandatory[s_k] = sf_inst_mandatory.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.instant_idle_crafted.items():
                runtime.instant_crafted_this_run[s_k] = (
                    runtime.instant_crafted_this_run.get(s_k, 0) + s_v
                )
                runtime.instant_restocked_this_run[s_k] = (
                    runtime.instant_restocked_this_run.get(s_k, 0) + s_v
                )
                sf_inst_idle[s_k] = sf_inst_idle.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.long_mandatory_queued.items():
                runtime.order_demands[s_k] = max(0, runtime.order_demands.get(s_k, 0) - s_v)
                runtime.long_queued_this_run[s_k] = (
                    runtime.long_queued_this_run.get(s_k, 0) + s_v
                )
                sf_long_mandatory[s_k] = sf_long_mandatory.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.long_idle_queued.items():
                runtime.long_queued_this_run[s_k] = (
                    runtime.long_queued_this_run.get(s_k, 0) + s_v
                )
                runtime.long_restocked_this_run[s_k] = (
                    runtime.long_restocked_this_run.get(s_k, 0) + s_v
                )
                sf_long_idle[s_k] = sf_long_idle.get(s_k, 0) + s_v
            for s_k, s_v in sf_exec.queued_total.items():
                runtime.seed_factory_queued_out[s_k] = (
                    runtime.seed_factory_queued_out.get(s_k, 0) + s_v
                )
            for obs_it in sf_exec.newly_observed_instant_items:
                if obs_it not in sf_newly_obs:
                    sf_newly_obs.append(obs_it)
            runtime.newly_observed_instant.update(sf_exec.newly_observed_instant_items)
            sf_queued_seq.extend(sf_exec.queued_slot_sequence)
            if sf_slot1_rem_out_s is None and sf_exec.slot1_remaining_s is not None:
                sf_slot1_rem_out_s = sf_exec.slot1_remaining_s
                sf_slot1_anchor_ms = ctx.now_ms()

            if (
                runtime.preempted_now
                or runtime.no_change_limit_hit
                or sf_queue_full_hit
            ):
                break

            promoted_instant_replan = (
                bool(sf_exec.newly_observed_instant_items)
                and free_slots >= DEFAULT_QUEUE_CAPACITY
            )
            probed_short_non_instant = False
            if (
                not promoted_instant_replan
                and sf_exec.slot1_probed_unit_duration_s is not None
                and sf_exec.slot1_probed_unit_duration_s
                <= DEFAULT_MIN_BATCH_DURATION_S + 1e-9
                and free_slots > 0
                and bool(sf_exec.queued_slot_sequence)
            ):
                after_sf_slots = (
                    tuple(existing_queue_slots) + tuple(sf_queued_seq)
                )[:DEFAULT_QUEUE_CAPACITY]
                after_q = assess_seed_factory_queue(
                    existing_queue_slots=after_sf_slots,
                    slot1_remaining_s=_live_sf_slot1_rem_s(),
                    free_slots=free_slots,
                    daily=runtime.state.daily,
                    permanent_instant_items=runtime.effective_instant_items,
                    recipes=ctx.recipes,
                    queue_capacity=DEFAULT_QUEUE_CAPACITY,
                    treat_under_5s_as_empty=False,
                )
                probed_short_non_instant = (
                    not after_q.has_unknown_slot
                    and after_q.remaining_s < DEFAULT_MIN_BATCH_DURATION_S - 1e-9
                )

            replan_after_short_probe = probed_short_non_instant
            if not promoted_instant_replan and not probed_short_non_instant:
                break

        final_sf_slots = (
            tuple(existing_queue_slots) + tuple(sf_queued_seq)
        )[:DEFAULT_QUEUE_CAPACITY]
        if sf_queue_full_hit and len(final_sf_slots) < DEFAULT_QUEUE_CAPACITY:
            final_sf_slots = tuple(
                list(final_sf_slots)
                + ["__unknown__"] * (DEFAULT_QUEUE_CAPACITY - len(final_sf_slots))
            )
        _record_special_building_dynamic_state(
            runtime,
            official_name,
            final_queue_slots=final_sf_slots,
            slot1_remaining_s=_live_sf_slot1_rem_s(),
            preserved_next_claim_at_ms=preserved_next_claim_at_ms,
            level=level,
            mutated_queue=bool(sf_queued_seq or sf_queue_full_hit or claimed_freed),
        )
        runtime.buildings_out[official_name] = FactoryPass2BuildingResult(
            official_name=official_name,
            short_name=normalize_factory_to_short(official_name),
            claimed_freed_storage=claimed_freed,
            instant_mandatory_crafted=sf_inst_mandatory,
            instant_idle_crafted=sf_inst_idle,
            long_mandatory_queued=sf_long_mandatory,
            long_idle_queued=sf_long_idle,
            newly_observed_instant_items=tuple(sf_newly_obs),
            free_slots_after=free_slots,
            shortage_modal_dismissed=shortage_dismissed,
        )
        return

    # 兵工厂：模块需求表刚性净需 + 6 项专属军工水位保护
    b_res = runtime.ensure_building_result(official_name)
    runtime.update_building_result(
        official_name,
        claimed_freed_storage=b_res.claimed_freed_storage or claimed_freed,
    )
    queue_full_hit = free_slots <= 0
    arsenal_queued_seq: list[str] = []
    arsenal_slot1_rem_out_s: float | None = None
    arsenal_is_empty = (not existing_queue_slots) and (
        free_slots >= DEFAULT_QUEUE_CAPACITY
    )
    can_probe_arsenal_slot1 = (
        getattr(ctx, "ports", None) is not None
        and getattr(fac._try_click_produce_once_fac, "__qualname__", "")
        == "_try_click_produce_once_fac"
    )

    arsenal_candidates: list[tuple[str, int, bool, int | None]] = []
    arsenal_plan_demand = runtime.current_demand_plan()
    if fac_proj.demand_produce_enabled:
        arsenal_order_map = arsenal_plan_demand.crafted_by_building.get("兵工厂", {})
        ordered_arsenal_items = sorted(
            (
                (item_name, int(need_qty))
                for item_name, need_qty in arsenal_order_map.items()
                if int(need_qty) > 0
            ),
            key=lambda pair: (
                arsenal_plan_demand.item_best_priority_rank.get(pair[0], 999_999),
                pair[0],
            ),
        )
        for item_name, need_qty in ordered_arsenal_items:
            rank = arsenal_plan_demand.item_best_priority_rank.get(item_name)
            arsenal_candidates.append((item_name, need_qty, True, rank))
    planned_arsenal = plan_arsenal_factory_restock(
        proj,
        inventory=runtime.raw_inventory,
        in_production=runtime.in_progress_by_item,
    )
    for item_name, need_qty in planned_arsenal.items():
        if need_qty > 0:
            arsenal_candidates.append((item_name, need_qty, False, None))

    for idx_item, (item_name, need_qty, is_order, target_rank) in enumerate(
        arsenal_candidates
    ):
        if runtime.preempted_now or runtime.no_change_limit_hit or queue_full_hit:
            break
        node = ctx.recipes.get(item_name)
        if node is None:
            continue
        is_inst = item_name in runtime.effective_instant_items
        # 空厂秒产豁免礼让；非秒产或非空厂排产须遵守按表品名级礼让
        if not (is_inst and arsenal_is_empty) and is_non_instant_yielded_by_demand_table(
            node,
            runtime.demand_rows,
            target_priority_rank=target_rank if is_order else None,
            recipes=ctx.recipes,
        ):
            continue
        already_sel = False
        arsenal_forbidden_ings = (
            compute_higher_priority_forbidden_items(
                runtime.demand_rows,
                target_rank,
                recipes=ctx.recipes,
            )
            if (is_order and target_rank is not None)
            else compute_restock_forbidden_items(
                runtime.demand_rows,
                recipes=ctx.recipes,
            )
        )
        for _ in range(need_qty):
            if (
                (not is_inst and free_slots <= 0)
                or runtime.preempted_now
                or runtime.no_change_limit_hit
            ):
                break
            if not fac._has_ingredients_fac(node, runtime.raw_inventory):
                break
            use_arsenal_slot1_probe = (
                arsenal_is_empty
                and (not is_inst)
                and can_probe_arsenal_slot1
                and needs_daily_slot1_duration_refresh(runtime.state, item_name)
            )
            probe_rem_s: float | None = None
            if use_arsenal_slot1_probe:
                slot_idx_arsenal = fac.resolve_recipe_slot_index(
                    node, ordered_recipes=bldg_ordered, fallback_idx=idx_item
                )
                probe_outcome, _probe_unit_s, probe_rem_s, ev, probe_f = (
                    _click_and_probe_slot1_unknown(
                        ctx,
                        runtime.state,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=slot_idx_arsenal,
                        ordered_recipes=bldg_ordered,
                        scroll_state=bldg_scroll,
                        already_selected=already_sel,
                        raw_inventory=runtime.raw_inventory,
                        forbidden_ingredients=arsenal_forbidden_ings,
                        live_calibrated_items=runtime.live_calibrated_items,
                    )
                )
                navigator.frame = probe_f
                obs_flag = probe_outcome == "crafted_instant"
                if probe_outcome == "priority_yield":
                    already_sel = True
                    break
                if probe_outcome == "shortage_modal":
                    outcome = "shortage"
                else:
                    outcome = probe_outcome
            else:
                outcome, obs_flag, ev = fac._try_click_produce_once_fac(
                    ctx,
                    official_name=official_name,
                    node=node,
                    slot_fallback_idx=idx_item,
                    is_instant_mode=is_inst,
                    ordered_recipes=bldg_ordered,
                    scroll_state=bldg_scroll,
                    live_calibrated_items=runtime.live_calibrated_items,
                    working_stock=runtime.raw_inventory,
                    working_stock_is_raw=True,
                    already_selected=already_sel,
                    claim_bubble_on_instant=False,
                )
            already_sel = True
            if outcome == "preempted":
                runtime.preempted_now = True
                break
            if outcome == "shortage":
                shortage_dismissed += 1
                runtime.shortage_items_hit.add(item_name)
                runtime.shortage_modal_items_hit.add(item_name)
                break
            if outcome == "queue_full":
                free_slots = 0
                queue_full_hit = True
                break
            if outcome in ("stock_cap", "already_satisfied"):
                if outcome == "stock_cap":
                    runtime.stock_capped_hit.add(item_name)
                break
            if outcome == "no_change":
                if runtime.record_no_change():
                    break
                continue

            runtime.consecutive_no_change = 0
            if ev is not None:
                runtime.action_evidences.append(ev)
            fac._deduct_ingredients_fac(node, runtime.raw_inventory)
            produced = max(1, node.yield_per_batch)
            if outcome == "crafted_instant":
                runtime.raw_inventory[item_name] = (
                    runtime.raw_inventory.get(item_name, 0) + produced
                )
                runtime.record_instant_production(official_name, item_name, produced)
                runtime.effective_instant_items.add(item_name)
                is_inst = True
                if obs_flag and item_name not in runtime.prior_observed:
                    runtime.newly_observed_instant.add(item_name)
            else:
                runtime.in_progress_by_item[item_name] = (
                    runtime.in_progress_by_item.get(item_name, 0) + produced
                )
                free_slots = max(0, free_slots - 1)
                if arsenal_is_empty and probe_rem_s is not None and probe_rem_s > 0:
                    arsenal_slot1_rem_out_s = float(probe_rem_s)
                arsenal_is_empty = False
                arsenal_queued_seq.append(item_name)
                runtime.record_long_queue(
                    official_name, item_name, produced, is_order=is_order
                )
            if ctx.should_preempt():
                runtime.preempted_now = True
                break

    final_arsenal_slots = (
        tuple(existing_queue_slots) + tuple(arsenal_queued_seq)
    )[:DEFAULT_QUEUE_CAPACITY]
    if queue_full_hit and len(final_arsenal_slots) < DEFAULT_QUEUE_CAPACITY:
        final_arsenal_slots = tuple(
            list(final_arsenal_slots)
            + ["__unknown__"] * (DEFAULT_QUEUE_CAPACITY - len(final_arsenal_slots))
        )
    _record_special_building_dynamic_state(
        runtime,
        official_name,
        final_queue_slots=final_arsenal_slots,
        slot1_remaining_s=(
            slot1_remaining_s if existing_queue_slots else arsenal_slot1_rem_out_s
        ),
        preserved_next_claim_at_ms=preserved_next_claim_at_ms,
        level=level,
        mutated_queue=bool(arsenal_queued_seq or queue_full_hit or claimed_freed),
    )
    runtime.free_slots_by_building[official_name] = free_slots
    cur_arsenal_res = runtime.ensure_building_result(official_name)
    runtime.update_building_result(
        official_name,
        free_slots_after=free_slots,
        shortage_modal_dismissed=(
            cur_arsenal_res.shortage_modal_dismissed + shortage_dismissed
        ),
    )
