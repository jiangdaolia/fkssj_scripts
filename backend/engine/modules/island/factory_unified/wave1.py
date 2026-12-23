"""第 1 波：单次进厂首圈遍历（`< 5s` 判空 + 空厂秒产 OCR 复核 + 选种/兵工厂原地处理）与跨厂级联秒产收敛（ADR-0024）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
    plan_empty_building_instant_topups,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    BuildingQueueState,
    classify_entry_queue_snapshot,
    compute_queue_next_claim_at_ms,
    decay_slot1_remaining_s,
    project_building_progress,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    parse_duration_seconds_optional,
    raise_if_interrupted,
)
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
    _expand_queue_slots,
    _observe_building_panel_queue,
    resolve_entry_queue_under_5s,
)
from backend.engine.modules.island.factory_unified.collect_instant_ops import (
    read_detail_card_snapshot,
    sync_detail_card_truth,
)
from backend.engine.modules.island.factory_unified.instant_ops import (
    drain_consumed_empty_instant_refills,
    top_up_empty_building_instants,
)
from backend.engine.modules.island.factory_unified.runtime import UnifiedProduceRuntime
from backend.engine.modules.island.factory_unified.special_buildings import (
    service_special_building,
)
from backend.engine.pipeline_types import FactoryPass2BuildingResult
from backend.engine.recipe_dag import (
    RecipeNode,
    normalize_factory_to_short,
)


_SLOT1_COUNTDOWN_DRIFT_TOLERANCE_S: float = 2.0


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def _read_slot1_countdown_from_frame(
    ctx: Any,
    frame: Any,
) -> float | None:
    """从当前工厂面板帧直接 OCR 第 1 槽倒计时（0 额外点击/切厂）。"""
    if getattr(ctx, "ports", None) is None:
        return None
    fac = _fac_module()
    cd_text = " ".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,
            frame,
            fac.FACTORY_SLOT1_COUNTDOWN_ROI,
            roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
        )
    )
    cd_raw = parse_duration_seconds_optional(cd_text)
    if cd_raw is not None and cd_raw >= 0:
        return float(cd_raw)
    return None


def _countdown_within_tolerance(
    live_s: float | None,
    decayed_s: float | None,
) -> bool:
    """判断实机 OCR 倒计时与账本衰减值是否处于整秒取整容差内。"""
    if live_s is None:
        return True
    if decayed_s is None:
        return False
    return abs(float(live_s) - float(decayed_s)) <= _SLOT1_COUNTDOWN_DRIFT_TOLERANCE_S


def calibrate_missing_crop_ingredients_for_empty_building(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    bldg_ordered: Sequence[RecipeNode],
    navigator: _FactoryRingNavigator,
) -> set[str]:
    """空厂存在未满生效目标水位的配方且依赖从未观测过的农作物库存时，原地顺手点详情卡校真农作物库存。

    典型场景：玩家关闭农田（`island.farm.enabled = false`）但仓库中存有小麦/玉米/土豆时，
    避免 Wave 2 离线规划把缺失 key 的农作物误判为 `0` 导致整座农作物厨房被永久跳过。
    """
    if getattr(runtime.ctx, "ports", None) is None:
        return set()
    if runtime.preempted_now or runtime.no_change_limit_hit:
        return set()

    fac = _fac_module()
    regular_targets = runtime.current_regular_targets()
    unlocked_map = runtime.current_unlocked_map()
    unlocked_for_bldg = unlocked_map.get(official_name)
    order_demands = (
        runtime.current_order_demands()
        if (runtime.fac_proj.demand_produce_enabled and runtime.demand_rows)
        else {}
    )

    candidate_recipes: list[tuple[RecipeNode, list[str]]] = []
    for node in bldg_ordered:
        if unlocked_for_bldg is not None and node.item not in unlocked_for_bldg:
            continue
        cap = (
            min(node.stock_cap, runtime.proj.native_stock_cap)
            if node.stock_cap > 0
            else runtime.proj.native_stock_cap
        )
        cur_raw = runtime.raw_inventory.get(node.item, 0)
        cur_total = cur_raw + runtime.in_progress_by_item.get(node.item, 0)
        base_target = min(max(0, int(regular_targets.get(node.item, 0))), cap)
        ord_need = max(0, int(order_demands.get(node.item, 0)))
        ord_target = min(cap, cur_raw + ord_need) if ord_need > 0 else 0
        eff_target = max(base_target, ord_target)
        if eff_target <= 0 or cur_total >= eff_target:
            continue

        missing_crops: list[str] = []
        for ing_name, req_qty in node.ingredients:
            if req_qty <= 0 or ing_name in runtime.raw_inventory:
                continue
            ing_node = runtime.ctx.recipes.get(ing_name)
            if ing_node is not None and ing_node.category == "crop":
                missing_crops.append(ing_name)
        if missing_crops:
            candidate_recipes.append((node, missing_crops))

    if not candidate_recipes:
        return set()

    local_scroll: dict[str, bool] = {"scrolled_to_bottom": False}
    cur_selected: str | None = None
    checked_crops: set[str] = set()
    synced_crops: set[str] = set()

    for node, missing_crops in candidate_recipes:
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break
        still_missing = [
            crop
            for crop in missing_crops
            if crop not in runtime.raw_inventory and crop not in checked_crops
        ]
        if not still_missing:
            continue

        slot_idx = fac.resolve_recipe_slot_index(
            node, ordered_recipes=bldg_ordered, fallback_idx=0
        )
        fac._select_recipe_slot_fac(
            runtime.ctx,
            official_name=official_name,
            node=node,
            slot_fallback_idx=slot_idx,
            is_instant_mode=False,
            ordered_recipes=bldg_ordered,
            scroll_state=local_scroll,
            already_selected=(cur_selected == node.item),
        )
        cur_selected = node.item
        checked_crops.update(still_missing)

        cand_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = cand_frame
        cand_stock_obs, cand_ings_obs, cand_cap_obs = read_detail_card_snapshot(
            runtime.ctx, cand_frame, node
        )
        prev_cand_stock = runtime.raw_inventory.get(node.item)
        safe_cand_stock = (
            cand_stock_obs
            if (
                cand_stock_obs is not None
                and (
                    prev_cand_stock is None
                    or int(cand_stock_obs) >= int(prev_cand_stock)
                )
            )
            else None
        )
        sync_detail_card_truth(
            runtime.ctx,
            runtime.state,
            node,
            obs_stock=safe_cand_stock,
            obs_ings=cand_ings_obs,
            raw_inventory=runtime.raw_inventory,
        )
        if cand_cap_obs is not None:
            runtime.record_building_stock_snapshot(official_name, None, cand_cap_obs)
        for crop in still_missing:
            if crop in runtime.raw_inventory:
                synced_crops.add(crop)

    return synced_crops


def _merge_unlocked_building_items(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    observed_unlocked: Sequence[str] | set[str],
    *,
    replace_existing: bool,
) -> None:
    """同步建筑已解锁物品集合：全扫时覆盖刷新，仅首屏采样时与既有集合并集防丢第 3 行。"""
    if replace_existing:
        merged = set(observed_unlocked)
    else:
        merged = (
            set(runtime.unlocked_by_building.get(official_name, ()))
            | set(
                runtime.state.daily.unlocked_items_by_building.get(official_name, ())
            )
            | set(observed_unlocked)
        )
    runtime.unlocked_by_building[official_name] = merged
    runtime.state.daily.unlocked_items_by_building[official_name] = tuple(
        sorted(merged)
    )


def _service_special_building_wave1(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    official_name: str,
    parsed_level: int | None,
    produce_allowed: bool,
) -> None:
    """Wave 1 首圈顺手原地处理选种厂与兵工厂（0 额外切厂、0 进厂/途中气泡点击）。"""
    fac = _fac_module()
    bldg_ordered = fac.ordered_recipes_for_building(runtime.ctx.recipes, official_name)
    snap1 = runtime.stage1_factories.get(official_name)
    prev_dyn_sp = runtime.state.dynamic.buildings.get(official_name)
    now_sp_ms = runtime.ctx.now_ms()

    obs_slot_items: list[str | None] | None = None
    obs_in_progress: dict[str, int] = {}
    obs_queue_occupied = 0
    obs_slot1_rem_s: float | None = None
    sp_templates: list[tuple[str, Any, Any]] = []
    # 当尚无旧 collect 快照（单次原子进出）时，原地扫描特殊建筑面板自建账；
    # 若已有 snap1，保留其更精确的已解锁子集与槽位基线，避免无绿格纯色帧按等级推断覆写。
    if snap1 is None:
        need_inspect_sp = (
            runtime.first_pass_uncalibrated
            or official_name not in runtime.unlocked_by_building
        )
        (
            obs_frame,
            sp_templates,
            bldg_unlocked,
            obs_slot_items,
            obs_in_progress,
            obs_queue_occupied,
            obs_slot1_rem_s,
            obs_bldg_stock,
            obs_bldg_cap,
        ) = _observe_building_panel_queue(
            runtime.ctx,
            navigator.frame,
            official_name=official_name,
            ordered_recipes=bldg_ordered,
            level=parsed_level,
            first_pass_inspect_cells=need_inspect_sp,
            state=runtime.state,
            raw_inventory=runtime.raw_inventory,
        )
        navigator.frame = obs_frame
        if bldg_unlocked and (
            sp_templates or official_name not in runtime.unlocked_by_building
        ):
            _merge_unlocked_building_items(
                runtime,
                official_name,
                bldg_unlocked,
                replace_existing=need_inspect_sp,
            )
        runtime.record_building_stock_snapshot(
            official_name, obs_bldg_stock, obs_bldg_cap
        )

    existing_sp_slots: tuple[str, ...] = ()
    sp_slot1_rem_s: float | None = obs_slot1_rem_s
    preserved_sp_next_claim_ms: int | None = None
    if snap1 is not None:
        # 已有同波快照时以 snap1 实时队列为准；若 snap1 已空绝不复活旧 prev_dyn_sp 队列
        if snap1.in_progress or snap1.queue_occupied > 0:
            existing_sp_slots = _expand_queue_slots(
                None, snap1.in_progress, queue_occupied=snap1.queue_occupied
            )
    else:
        # 无旧快照时以本帧 _observe_building_panel_queue 实时观测为准；若实测为空绝不复活旧队列
        if obs_queue_occupied > 0 or obs_in_progress:
            existing_sp_slots = _expand_queue_slots(
                obs_slot_items, obs_in_progress, queue_occupied=obs_queue_occupied
            )

    live_sp_rem_s: float | None = sp_slot1_rem_s
    if existing_sp_slots and live_sp_rem_s is None:
        live_sp_rem_s = _read_slot1_countdown_from_frame(runtime.ctx, navigator.frame)
        if live_sp_rem_s is not None:
            sp_slot1_rem_s = live_sp_rem_s

    if prev_dyn_sp is not None and prev_dyn_sp.queue_slots:
        decayed_sp_rem_s = decay_slot1_remaining_s(prev_dyn_sp, now_sp_ms)
        if sp_slot1_rem_s is None:
            sp_slot1_rem_s = decayed_sp_rem_s
        if (
            prev_dyn_sp.next_claim_at_ms is not None
            and existing_sp_slots == prev_dyn_sp.queue_slots
            and now_sp_ms < int(prev_dyn_sp.next_claim_at_ms)
            and _countdown_within_tolerance(live_sp_rem_s, decayed_sp_rem_s)
        ):
            preserved_sp_next_claim_ms = int(prev_dyn_sp.next_claim_at_ms)

    if existing_sp_slots:
        cur_free = max(0, DEFAULT_QUEUE_CAPACITY - len(existing_sp_slots))
    elif snap1 is not None:
        cur_free = max(0, int(snap1.free_slots))
    else:
        cur_free = DEFAULT_QUEUE_CAPACITY

    # 选种厂进厂 `< 5 秒` 判空（ADR-0024 / 工单 #191）：整队已知剩余 < 5s 出队清空后按空队列执行秒产全补满
    if official_name == "选种厂" and produce_allowed and existing_sp_slots:
        sp_in_prog_for_cls: dict[str, int] = {}
        for s_it in existing_sp_slots:
            if s_it != "__unknown__":
                sp_in_prog_for_cls[s_it] = sp_in_prog_for_cls.get(s_it, 0) + 1
        sp_slot_items_for_cls: list[str | None] | None = (
            obs_slot_items
            if obs_slot_items is not None
            else [None if s == "__unknown__" else s for s in existing_sp_slots]
        )
        entry_res_sp = resolve_entry_queue_under_5s(
            runtime,
            navigator,
            templates=sp_templates,
            slot_items=sp_slot_items_for_cls,
            bldg_in_progress=sp_in_prog_for_cls,
            queue_occupied=len(existing_sp_slots),
            slot1_remaining_s=sp_slot1_rem_s,
        )
        if entry_res_sp.preempted:
            return
        if entry_res_sp.queue_occupied <= 0:
            existing_sp_slots = ()
            sp_slot1_rem_s = None
            preserved_sp_next_claim_ms = None
            cur_free = DEFAULT_QUEUE_CAPACITY
        else:
            existing_sp_slots = _expand_queue_slots(
                entry_res_sp.slot_items,
                entry_res_sp.bldg_in_progress,
                queue_occupied=entry_res_sp.queue_occupied,
            )
            sp_slot1_rem_s = entry_res_sp.slot1_remaining_s
            cur_free = max(0, DEFAULT_QUEUE_CAPACITY - len(existing_sp_slots))
            if (
                prev_dyn_sp is not None
                and existing_sp_slots != prev_dyn_sp.queue_slots
            ):
                preserved_sp_next_claim_ms = None

    # 用本建筑实时观测队列替换旧波次残留的 in_progress_by_item，防止已完工队列跨波次泄漏导致漏补产
    for r_node in bldg_ordered:
        runtime.in_progress_by_item.pop(r_node.item, None)
    for q_it in existing_sp_slots:
        runtime.in_progress_by_item[q_it] = (
            runtime.in_progress_by_item.get(q_it, 0) + 1
        )

    if not produce_allowed:
        runtime.free_slots_by_building[official_name] = cur_free
        runtime.buildings_out[official_name] = FactoryPass2BuildingResult(
            official_name=official_name,
            short_name=normalize_factory_to_short(official_name),
            claimed_freed_storage=False,
            free_slots_after=cur_free,
            skipped_reason="produce_disabled",
        )
        if existing_sp_slots:
            sp_next_claim = (
                preserved_sp_next_claim_ms
                if preserved_sp_next_claim_ms is not None
                else compute_queue_next_claim_at_ms(
                    now_ms=now_sp_ms,
                    queue_slots=existing_sp_slots,
                    slot1_remaining_s=sp_slot1_rem_s,
                    daily=runtime.state.daily,
                    permanent_instant_items=runtime.state.permanent.permanent_instant_items,
                    recipes=runtime.ctx.recipes,
                )
            )
            runtime.queue_slots_by_building[official_name] = list(existing_sp_slots)
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=existing_sp_slots,
                slot1_remaining_s=sp_slot1_rem_s,
                recorded_at_ms=now_sp_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=sp_next_claim,
            )
        else:
            runtime.queue_slots_by_building[official_name] = []
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=(),
                slot1_remaining_s=None,
                recorded_at_ms=now_sp_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=None,
            )
        return

    service_special_building(
        runtime,
        official_name,
        navigator,
        claimed_freed=False,
        free_slots=cur_free,
        existing_queue_slots=existing_sp_slots,
        slot1_remaining_s=sp_slot1_rem_s,
        preserved_next_claim_at_ms=preserved_sp_next_claim_ms,
        level=parsed_level,
    )
    sp_snap_stock = {
        r.item: runtime.raw_inventory[r.item]
        for r in bldg_ordered
        if r.item in runtime.raw_inventory
    }
    if sp_snap_stock:
        runtime.record_building_stock_snapshot(official_name, sp_snap_stock)


def _snapshot_regular_building_stock(
    runtime: UnifiedProduceRuntime,
    official_name: str,
    bldg_ordered: Sequence[RecipeNode],
    observed_stock: dict[str, int],
    observed_cap: int | None,
) -> None:
    merged = dict(observed_stock)
    for rec in bldg_ordered:
        if rec.item in runtime.raw_inventory:
            merged[rec.item] = runtime.raw_inventory[rec.item]
    runtime.record_building_stock_snapshot(official_name, merged, observed_cap)


async def run_wave1_ring_and_instant_convergence(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
) -> None:
    """第 1 波：首圈全厂巡检（`< 5s` 判空 + 空厂秒产 OCR 复核 + 选种/兵工厂顺手处理）+ 跨厂秒产收敛。"""
    fac = _fac_module()
    start_official: str | None = None

    for step_idx in range(fac.MAX_FACTORY_LOOP_STEPS):
        raise_if_interrupted(runtime.ctx)  # type: ignore[arg-type]
        if step_idx > 0:
            # 离厂单次收气泡铁律：仅在离开上一座建筑切向下一建筑前最多点 1 次气泡
            if not navigator.step_once(
                stage_prefix="task_produce", claim_before_leave=True
            ):
                if navigator.preempted:
                    runtime.preempted_now = True
                break

        official_name = navigator.building
        parsed_level = navigator.level
        frame = navigator.frame

        if official_name is None:
            raw_clean = str(navigator.raw_title or "").strip()
            # CODING_STANDARDS #1：仅当 OCR 读出非空未收录标题时上报降级留证；
            # 面板过渡帧空标题仅按当步跳过，严禁构造「未知生产建筑#N」污染降级记录。
            if raw_clean and runtime.ctx.safety is not None:
                await runtime.ctx.safety.report_building_degraded(
                    raw_clean,
                    module_card="工厂",
                    reason=(
                        f"生产建筑 < / > 遍历第 {step_idx + 1} 步未能识别合法常驻工厂标题"
                        f"（OCR={navigator.raw_title!r}），已局部降级跳过"
                    ),
                    stage="task_factory_produce",
                    frame_bgr=frame.frame_bgr,
                )
            if start_official is None and step_idx == 0:
                break
            continue

        if start_official is None:
            start_official = official_name
        elif official_name == start_official and len(runtime.visited_order) >= 1:
            break
        if official_name in runtime.visited_set:
            break

        runtime.visited_order.append(official_name)
        runtime.visited_set.add(official_name)
        if parsed_level is not None:
            runtime.building_levels[official_name] = parsed_level

        if runtime.ctx.degradation.is_building_degraded(official_name):
            runtime.buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                skipped_reason="building_degraded",
            )
            continue

        policy = runtime.fac_proj.get_building(official_name)
        produce_allowed = (
            policy.produce_enabled
            if policy is not None
            else runtime.fac_proj.produce_enabled
        )

        # (1.1) 选种厂 & 兵工厂：首圈原地顺手处理（0 额外切厂、0 进厂/途中气泡点击）
        if official_name in EXCLUDED_REGULAR_FACTORY_BUILDINGS:
            _service_special_building_wave1(
                runtime,
                navigator,
                official_name=official_name,
                parsed_level=parsed_level,
                produce_allowed=produce_allowed,
            )
            if runtime.preempted_now or runtime.no_change_limit_hit:
                break
            continue

        # (1.2) 常规生产建筑：观测解锁格、在产队列、库存与第 1 槽倒计时（0 进厂气泡点击）
        bldg_ordered = fac.ordered_recipes_for_building(
            runtime.ctx.recipes, official_name
        )
        need_inspect_cells = (
            runtime.first_pass_uncalibrated
            or (
                official_name not in runtime.state.dynamic.buildings
                and official_name not in runtime.stage1_factories
            )
        )
        prev_dyn_bldg = runtime.state.dynamic.buildings.get(official_name)
        preserved_next_claim_ms: int | None = None
        bldg_stock_obs: dict[str, int] = {}
        bldg_stock_cap_obs: int | None = None

        warm_known_blocked = (
            runtime.state.dynamic.calibrated
            and runtime.state.dynamic.dirty_reason is None
            and prev_dyn_bldg is not None
            and bool(prev_dyn_bldg.queue_slots)
            and prev_dyn_bldg.queue_slots[0]
            in runtime.state.daily.daily_non_instant_items
        )
        if warm_known_blocked and prev_dyn_bldg is not None:
            now_ms_cur = runtime.ctx.now_ms()
            adjusted_rem_s = decay_slot1_remaining_s(prev_dyn_bldg, now_ms_cur)
            claim_due = (
                prev_dyn_bldg.next_claim_at_ms is not None
                and now_ms_cur >= int(prev_dyn_bldg.next_claim_at_ms)
            )
            vis_occ_now = fac._observed_queue_occupied_fac(runtime.ctx, frame)
            if not claim_due and vis_occ_now == len(prev_dyn_bldg.queue_slots):
                live_rem_s = _read_slot1_countdown_from_frame(runtime.ctx, frame)
                eff_rem_s = live_rem_s if live_rem_s is not None else adjusted_rem_s
                rem_expired = eff_rem_s is not None and eff_rem_s <= 0.0
                warm_cls = classify_entry_queue_snapshot(
                    queue_occupied=len(prev_dyn_bldg.queue_slots),
                    queue_slots=list(prev_dyn_bldg.queue_slots),
                    slot1_remaining_s=eff_rem_s,
                    daily=runtime.state.daily,
                    permanent_instant_items=runtime.effective_instant_items,
                )
                if not rem_expired and warm_cls.classification == "non_empty":
                    obs_frame = frame
                    templates: list[tuple[str, Any, Any]] = []
                    bldg_unlocked = set(
                        runtime.state.daily.unlocked_items_by_building.get(
                            official_name, ()
                        )
                    )
                    slot_items: list[str | None] | None = list(
                        prev_dyn_bldg.queue_slots
                    )
                    bldg_in_progress: dict[str, int] = {}
                    for s_it in prev_dyn_bldg.queue_slots:
                        bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
                    queue_occupied = len(prev_dyn_bldg.queue_slots)
                    slot1_remaining_s = eff_rem_s
                    preserved_next_claim_ms = (
                        prev_dyn_bldg.next_claim_at_ms
                        if _countdown_within_tolerance(live_rem_s, adjusted_rem_s)
                        else None
                    )
                else:
                    warm_known_blocked = False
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
                bldg_stock_obs,
                bldg_stock_cap_obs,
            ) = _observe_building_panel_queue(
                runtime.ctx,
                frame,
                official_name=official_name,
                ordered_recipes=bldg_ordered,
                level=parsed_level,
                first_pass_inspect_cells=need_inspect_cells,
                state=runtime.state,
                raw_inventory=runtime.raw_inventory,
            )
        navigator.frame = obs_frame
        if bldg_unlocked and (
            templates or official_name not in runtime.unlocked_by_building
        ):
            _merge_unlocked_building_items(
                runtime,
                official_name,
                bldg_unlocked,
                replace_existing=need_inspect_cells,
            )
        _snapshot_regular_building_stock(
            runtime, official_name, bldg_ordered, bldg_stock_obs, bldg_stock_cap_obs
        )

        snap1 = runtime.stage1_factories.get(official_name)
        if (
            queue_occupied == 0
            and snap1 is not None
            and snap1.queue_occupied > 0
            and not templates
            and snap1.in_progress
        ):
            snap1_expired = False
            if prev_dyn_bldg is not None:
                prev_proj = project_building_progress(
                    prev_dyn_bldg,
                    runtime.state.daily,
                    now_ms=runtime.ctx.now_ms(),
                    recipes=runtime.ctx.recipes,
                    observed_instant_items=runtime.effective_instant_items,
                    permanent_instant_items=runtime.state.permanent.permanent_instant_items,
                )
                snap1_expired = not prev_proj.predicted_remaining_slots
            if not snap1_expired:
                bldg_in_progress = dict(snap1.in_progress)
                queue_occupied = min(DEFAULT_QUEUE_CAPACITY, snap1.queue_occupied)
                if slot1_remaining_s is None and queue_occupied > 0:
                    slot1_remaining_s = _read_slot1_countdown_from_frame(
                        runtime.ctx, obs_frame
                    )

        if (
            runtime.state.dynamic.calibrated
            and official_name in runtime.state.dynamic.buildings
        ):
            obs_tuple_pre = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            fac._reconcile_queue_delta_and_credit_stock_fac(
                runtime.ctx,
                runtime.state,
                building=official_name,
                observed_queue_slots=obs_tuple_pre,
                slot1_remaining_s=slot1_remaining_s,
                claimed_finished=False,
                working_inventory=runtime.raw_inventory,
            )

        runtime.ensure_building_result(official_name)

        if not produce_allowed:
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - queue_occupied)
            runtime.free_slots_by_building[official_name] = free_now
            runtime.update_building_result(
                official_name,
                free_slots_after=free_now,
                skipped_reason="produce_disabled",
            )
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            for r_node in bldg_ordered:
                runtime.in_progress_by_item.pop(r_node.item, None)
            for it_k, it_cnt in bldg_in_progress.items():
                if it_cnt > 0:
                    runtime.in_progress_by_item[it_k] = it_cnt
            now_dis_ms = runtime.ctx.now_ms()
            if (
                warm_known_blocked
                and preserved_next_claim_ms is not None
                and prev_dyn_bldg is not None
                and obs_tuple == prev_dyn_bldg.queue_slots
                and now_dis_ms < int(preserved_next_claim_ms)
            ):
                dis_next_claim: int | None = int(preserved_next_claim_ms)
            else:
                dis_next_claim = (
                    compute_queue_next_claim_at_ms(
                        now_ms=now_dis_ms,
                        queue_slots=obs_tuple,
                        slot1_remaining_s=slot1_remaining_s,
                        daily=runtime.state.daily,
                        permanent_instant_items=runtime.effective_instant_items,
                        recipes=runtime.ctx.recipes,
                    )
                    if obs_tuple
                    else None
                )
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=now_dis_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=dis_next_claim,
            )
            continue

        # (1.3) 进厂截图 `< 5 秒` 判空与 5s 兜底复截（统一复用 click_ops.resolve_entry_queue_under_5s）
        if queue_occupied > 0:
            entry_res = resolve_entry_queue_under_5s(
                runtime,
                navigator,
                templates=templates,
                slot_items=slot_items,
                bldg_in_progress=bldg_in_progress,
                queue_occupied=queue_occupied,
                slot1_remaining_s=slot1_remaining_s,
            )
            if entry_res.preempted:
                break
            queue_occupied = entry_res.queue_occupied
            slot_items = entry_res.slot_items
            bldg_in_progress = entry_res.bldg_in_progress
            slot1_remaining_s = entry_res.slot1_remaining_s

        # (1.4) 依据最终判空结果分流：非空厂记账 vs 空厂秒产 OCR 复核闭环
        for r_node in bldg_ordered:
            runtime.in_progress_by_item.pop(r_node.item, None)
        if queue_occupied > 0:
            obs_tuple = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            runtime.queue_slots_by_building[official_name] = list(obs_tuple)
            free_now = max(0, DEFAULT_QUEUE_CAPACITY - len(obs_tuple))
            runtime.free_slots_by_building[official_name] = free_now
            runtime.non_empty_buildings.add(official_name)
            runtime.empty_buildings.discard(official_name)
            runtime.slot1_blocked_buildings.add(official_name)
            for it_k, it_cnt in bldg_in_progress.items():
                if it_cnt > 0:
                    runtime.in_progress_by_item[it_k] = it_cnt

            now_rec_ms = runtime.ctx.now_ms()
            if (
                warm_known_blocked
                and preserved_next_claim_ms is not None
                and prev_dyn_bldg is not None
                and obs_tuple == prev_dyn_bldg.queue_slots
                and now_rec_ms < int(preserved_next_claim_ms)
            ):
                next_claim_ms: int | None = int(preserved_next_claim_ms)
            else:
                next_claim_ms = compute_queue_next_claim_at_ms(
                    now_ms=now_rec_ms,
                    queue_slots=obs_tuple,
                    slot1_remaining_s=slot1_remaining_s,
                    daily=runtime.state.daily,
                    permanent_instant_items=runtime.effective_instant_items,
                    recipes=runtime.ctx.recipes,
                )
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=obs_tuple,
                slot1_remaining_s=slot1_remaining_s,
                recorded_at_ms=now_rec_ms,
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=next_claim_ms,
            )
            persist_factory_progress_state(runtime.ctx, runtime.state)
            runtime.update_building_result(official_name, free_slots_after=free_now)
        else:
            runtime.queue_slots_by_building[official_name] = []
            runtime.free_slots_by_building[official_name] = DEFAULT_QUEUE_CAPACITY
            runtime.empty_buildings.add(official_name)
            runtime.non_empty_buildings.discard(official_name)
            runtime.slot1_blocked_buildings.discard(official_name)
            runtime.state.dynamic.buildings[official_name] = BuildingQueueState(
                official_name=official_name,
                queue_slots=(),
                slot1_remaining_s=None,
                recorded_at_ms=runtime.ctx.now_ms(),
                queue_capacity=DEFAULT_QUEUE_CAPACITY,
                level=parsed_level,
                next_claim_at_ms=None,
            )
            runtime.update_building_result(
                official_name, free_slots_after=DEFAULT_QUEUE_CAPACITY
            )

            _crafted_cnt, step_consumed, step_produced, _unrec = (
                top_up_empty_building_instants(runtime, official_name, navigator)
            )
            runtime.enqueue_consumed_other_empty_refills(
                step_consumed, current_building=official_name
            )
            runtime.enqueue_unlocked_downstream_empty_instants(
                step_produced, current_building=official_name
            )
            calibrate_missing_crop_ingredients_for_empty_building(
                runtime, official_name, bldg_ordered, navigator
            )

        _snapshot_regular_building_stock(
            runtime, official_name, bldg_ordered, bldg_stock_obs, bldg_stock_cap_obs
        )

        if (
            runtime.preempted_now
            or runtime.no_change_limit_hit
            or runtime.ctx.should_preempt()
        ):
            if runtime.ctx.should_preempt():
                runtime.preempted_now = True
            break

    # 更新双向环序
    if runtime.visited_order and (
        not runtime.preempted_now
        or len(runtime.visited_order) >= len(navigator.ring_order)
    ):
        navigator.set_ring_order(runtime.visited_order)

    if runtime.preempted_now or runtime.no_change_limit_hit:
        return

    # (1.5) 首圈结束后跨厂级联秒产收敛：扫一遍所有空厂确认无遗漏新解锁/被消耗秒产，沿双向最短路径补满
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
        pending_acts = plan_empty_building_instant_topups(
            empty_b,
            recipes=runtime.ctx.recipes,
            targets=regular_targets,
            raw_inventory=runtime.raw_inventory,
            in_progress_by_item=runtime.in_progress_by_item,
            permanent_instant_items=runtime.effective_instant_items,
            unlocked_items_by_building=unlocked_map,
            disabled_factories=runtime.disabled_factories,
            is_building_empty=True,
            stock_cap=runtime.proj.native_stock_cap,
            demand_rows=runtime.demand_rows,
            demand_produce_enabled=runtime.fac_proj.demand_produce_enabled,
        )
        if any(
            a.item not in runtime.instant_shortage_items_this_run
            for a in pending_acts
        ):
            runtime.pending_refill_empty_buildings.add(empty_b)

    if runtime.pending_refill_empty_buildings:
        drain_consumed_empty_instant_refills(runtime, navigator)
