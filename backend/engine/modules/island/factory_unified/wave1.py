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
)
from backend.engine.modules.island._factory_slot1_drain import (
    DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    DEFAULT_SLOT1_PROBE_POLL_S,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    parse_duration_seconds,
    parse_named_counts,
    raise_if_interrupted,
)
from backend.engine.modules.island._vision_helpers import sleep_preemptible
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
    _expand_queue_slots,
    _observe_building_panel_queue,
    _read_monotonic_s,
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
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    RecipeNode,
    normalize_factory_to_short,
)


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def _credit_dequeued_items(
    runtime: UnifiedProduceRuntime,
    before_in_progress: dict[str, int],
    after_in_progress: dict[str, int],
) -> None:
    """将等待期间自然出队完工的物品安全计入原始库存与动态进度账本。"""
    for pre_it, pre_cnt in before_in_progress.items():
        after_cnt = after_in_progress.get(pre_it, 0)
        dequeued_n = max(0, int(pre_cnt) - int(after_cnt))
        if dequeued_n <= 0:
            continue
        node_d = runtime.ctx.recipes.get(pre_it)
        cap_d = (
            node_d.stock_cap
            if (node_d is not None and node_d.stock_cap > 0)
            else runtime.proj.native_stock_cap
        )
        new_qty = min(cap_d, runtime.raw_inventory.get(pre_it, 0) + dequeued_n)
        runtime.raw_inventory[pre_it] = new_qty
        runtime.state.dynamic.stock[pre_it] = new_qty
        if runtime.ctx.ledger is not None:
            runtime.ctx.observe_live_stock(pre_it, new_qty)


def _poll_wait_queue_drain_5s(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    templates: Sequence[tuple[str, Any, Any]],
    initial_slot_items: list[str | None] | None,
    initial_bldg_in_progress: dict[str, int],
    initial_queue_occupied: int,
    initial_slot1_remaining_s: float | None,
    timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> tuple[bool, int, list[str | None] | None, dict[str, int], float | None]:
    """受控等待最多 5 秒复截（用于 `< 5s` 判空等待出队，或已标非秒产但倒计时不可读的 5s 兜底）。

    返回 `(preempted, queue_occupied, slot_items, bldg_in_progress, slot1_remaining_s)`。
    """
    fac = _fac_module()
    timeout = max(0.0, float(timeout_s))
    step_poll = max(0.1, float(poll_s))
    start_mono = _read_monotonic_s(runtime.ctx)
    slept_acc = 0.0

    cur_occ = initial_queue_occupied
    cur_slot_items = initial_slot_items
    cur_in_prog = dict(initial_bldg_in_progress)
    cur_rem_s = initial_slot1_remaining_s

    while cur_occ > 0:
        now_mono = _read_monotonic_s(runtime.ctx) if start_mono is not None else None
        real_elapsed = (
            max(0.0, now_mono - start_mono)
            if (start_mono is not None and now_mono is not None)
            else 0.0
        )
        effective_elapsed = max(real_elapsed, slept_acc)
        remaining_wait = timeout - effective_elapsed
        if remaining_wait <= 1e-6:
            break
        step_s = min(step_poll, remaining_wait)
        if sleep_preemptible(runtime.ctx, step_s):
            return True, cur_occ, cur_slot_items, cur_in_prog, cur_rem_s
        slept_acc += step_s

        poll_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = poll_frame
        new_slot_items: list[str | None] | None = None
        new_in_prog: dict[str, int] = {}
        if templates:
            new_slot_items = fac.identify_queue_slots_self_referenced(
                poll_frame.frame_bgr, templates
            )
            for s_it in new_slot_items:
                if s_it is not None:
                    new_in_prog[s_it] = new_in_prog.get(s_it, 0) + 1
        else:
            q_lines = ocr_roi(
                runtime.ctx,
                poll_frame,
                fac.FACTORY_QUEUE_ROI,
                roi_name="factory_queue",  # type: ignore[arg-type]
            )
            new_in_prog = parse_named_counts(q_lines)

        matched_cnt = sum(new_in_prog.values())
        new_occ = min(
            DEFAULT_QUEUE_CAPACITY,
            max(matched_cnt, fac._observed_queue_occupied_fac(runtime.ctx, poll_frame)),
        )
        new_rem_s: float | None = None
        if new_occ > 0:
            cd_text = " ".join(
                line.text.strip()
                for line in ocr_roi(
                    runtime.ctx,
                    poll_frame,
                    fac.FACTORY_SLOT1_COUNTDOWN_ROI,
                    roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                )
            )
            cd_raw = parse_duration_seconds(cd_text) if cd_text.strip() else 0
            if cd_raw > 0:
                new_rem_s = float(cd_raw)

        cur_occ = new_occ
        cur_slot_items = new_slot_items
        cur_in_prog = new_in_prog
        cur_rem_s = new_rem_s

    return False, cur_occ, cur_slot_items, cur_in_prog, cur_rem_s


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
            runtime.unlocked_by_building[official_name] = set(bldg_unlocked)
            runtime.state.daily.unlocked_items_by_building[official_name] = tuple(
                sorted(bldg_unlocked)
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

    if prev_dyn_sp is not None and prev_dyn_sp.queue_slots:
        if sp_slot1_rem_s is None:
            sp_slot1_rem_s = decay_slot1_remaining_s(prev_dyn_sp, now_sp_ms)
        if (
            prev_dyn_sp.next_claim_at_ms is not None
            and existing_sp_slots == prev_dyn_sp.queue_slots
            and now_sp_ms < int(prev_dyn_sp.next_claim_at_ms)
        ):
            preserved_sp_next_claim_ms = int(prev_dyn_sp.next_claim_at_ms)

    if existing_sp_slots:
        cur_free = max(0, DEFAULT_QUEUE_CAPACITY - len(existing_sp_slots))
    elif snap1 is not None:
        cur_free = max(0, int(snap1.free_slots))
    else:
        cur_free = DEFAULT_QUEUE_CAPACITY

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
            bad_label = navigator.raw_title or f"未知生产建筑#{step_idx + 1}"
            if runtime.ctx.safety is not None:
                await runtime.ctx.safety.report_building_degraded(
                    bad_label,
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
            rem_expired = adjusted_rem_s is not None and adjusted_rem_s <= 0.0
            vis_occ_now = fac._observed_queue_occupied_fac(runtime.ctx, frame)
            warm_cls = classify_entry_queue_snapshot(
                queue_occupied=len(prev_dyn_bldg.queue_slots),
                queue_slots=list(prev_dyn_bldg.queue_slots),
                slot1_remaining_s=adjusted_rem_s,
                daily=runtime.state.daily,
                permanent_instant_items=runtime.effective_instant_items,
            )
            if (
                not claim_due
                and not rem_expired
                and vis_occ_now == len(prev_dyn_bldg.queue_slots)
                and warm_cls.classification == "non_empty"
            ):
                obs_frame = frame
                templates: list[tuple[str, Any, Any]] = []
                bldg_unlocked = set(
                    runtime.state.daily.unlocked_items_by_building.get(
                        official_name, ()
                    )
                )
                slot_items: list[str | None] | None = list(prev_dyn_bldg.queue_slots)
                bldg_in_progress: dict[str, int] = {}
                for s_it in prev_dyn_bldg.queue_slots:
                    bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
                queue_occupied = len(prev_dyn_bldg.queue_slots)
                slot1_remaining_s = adjusted_rem_s
                preserved_next_claim_ms = prev_dyn_bldg.next_claim_at_ms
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
            runtime.unlocked_by_building[official_name] = set(bldg_unlocked)
            runtime.state.daily.unlocked_items_by_building[official_name] = tuple(
                sorted(bldg_unlocked)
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
            bldg_in_progress = dict(snap1.in_progress)
            queue_occupied = min(DEFAULT_QUEUE_CAPACITY, snap1.queue_occupied)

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

        # (1.3) 进厂截图 `< 5 秒` 判空契约（ADR-0024 / #181 `classify_entry_queue_snapshot`）
        if queue_occupied > 0:
            raw_slots_for_cls = _expand_queue_slots(
                slot_items, bldg_in_progress, queue_occupied=queue_occupied
            )
            cls_slots = [None if s == "__unknown__" else s for s in raw_slots_for_cls]
            entry_cls = classify_entry_queue_snapshot(
                queue_occupied=queue_occupied,
                queue_slots=cls_slots,
                slot1_remaining_s=slot1_remaining_s,
                daily=runtime.state.daily,
                permanent_instant_items=runtime.effective_instant_items,
            )
            if entry_cls.classification == "empty":
                # 整队已知剩余 < 5s 且无未知后槽：等最多 5s 出队清空后按空厂处理
                pre_wait_in_prog = dict(bldg_in_progress)
                preempted_wait, queue_occupied, slot_items, bldg_in_progress, slot1_remaining_s = (
                    _poll_wait_queue_drain_5s(
                        runtime,
                        navigator,
                        templates=templates,
                        initial_slot_items=slot_items,
                        initial_bldg_in_progress=bldg_in_progress,
                        initial_queue_occupied=queue_occupied,
                        initial_slot1_remaining_s=slot1_remaining_s,
                    )
                )
                if preempted_wait:
                    runtime.preempted_now = True
                    break
                _credit_dequeued_items(runtime, pre_wait_in_prog, bldg_in_progress)
            elif entry_cls.classification == "fallback_probe_5s" and fac._is_instant_probe_enabled_fac(
                runtime.ctx
            ):
                # 仅非空且倒计时不可读，或已知总时长 < 5s 含未知后槽时，兜底等 5s 复截判定
                slot1_item = (
                    slot_items[0]
                    if (slot_items and slot_items[0] is not None)
                    else next(iter(bldg_in_progress.keys()), "")
                )
                slot1_known_non_instant = bool(slot1_item) and (
                    slot1_item in runtime.state.daily.daily_non_instant_items
                )
                pre_wait_in_prog = dict(bldg_in_progress)
                if not slot1_known_non_instant:
                    drain_res = fac._probe_and_drain_non_empty_slot1_fac(
                        runtime.ctx,
                        runtime.state,
                        frame=obs_frame,
                        templates=templates,
                        initial_slot1_item=slot1_item or "",
                        initial_queue_occupied=queue_occupied,
                        initial_slot_items=slot_items,
                        initial_bldg_in_progress=bldg_in_progress,
                        initial_slot1_remaining_s=slot1_remaining_s,
                        effective_instant_items=runtime.effective_instant_items,
                        prior_observed=runtime.prior_observed,
                        newly_observed_instant=runtime.newly_observed_instant,
                    )
                    navigator.frame = drain_res.latest_frame
                    if drain_res.preempted:
                        runtime.preempted_now = True
                        break
                    if drain_res.queue_changed:
                        _credit_dequeued_items(
                            runtime, pre_wait_in_prog, drain_res.bldg_in_progress
                        )
                    queue_occupied = drain_res.queue_occupied
                    slot_items = drain_res.slot_items
                    bldg_in_progress = dict(drain_res.bldg_in_progress)
                    slot1_remaining_s = drain_res.slot1_remaining_s
                else:
                    preempted_wait, queue_occupied, slot_items, bldg_in_progress, slot1_remaining_s = (
                        _poll_wait_queue_drain_5s(
                            runtime,
                            navigator,
                            templates=templates,
                            initial_slot_items=slot_items,
                            initial_bldg_in_progress=bldg_in_progress,
                            initial_queue_occupied=queue_occupied,
                            initial_slot1_remaining_s=slot1_remaining_s,
                        )
                    )
                    if preempted_wait:
                        runtime.preempted_now = True
                        break
                    _credit_dequeued_items(runtime, pre_wait_in_prog, bldg_in_progress)
            else:
                # entry_cls.classification == "non_empty" -> 0 等待直接判为非空厂！
                # 若第 1 槽自身实测倒计时严格 > 5s，顺手 0 等待确认该品为当日非秒产（含误标永久秒产自愈降级）
                if (
                    slot1_remaining_s is not None
                    and float(slot1_remaining_s)
                    > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
                ):
                    slot1_head = (
                        slot_items[0]
                        if (slot_items and slot_items[0] is not None)
                        else next(iter(bldg_in_progress.keys()), "")
                    )
                    if slot1_head and slot1_head != "__unknown__":
                        fac._confirm_long_non_instant_fac(
                            runtime.ctx, runtime.state, slot1_head, None
                        )
                        runtime.effective_instant_items.discard(slot1_head)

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
            order_demands=(
                runtime.order_demands if runtime.fac_proj.demand_produce_enabled else None
            ),
        )
        if any(
            a.item not in runtime.instant_shortage_items_this_run
            for a in pending_acts
        ):
            runtime.pending_refill_empty_buildings.add(empty_b)

    if runtime.pending_refill_empty_buildings:
        drain_consumed_empty_instant_refills(runtime, navigator)
