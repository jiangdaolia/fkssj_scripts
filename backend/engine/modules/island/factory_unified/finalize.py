"""统一工厂排产第 0 步短路输出与第 4 步收工落盘/唤醒点同步。"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    FactScope,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    DEFAULT_MIN_BATCH_DURATION_S,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island.factory_unified.click_ops import _FactoryRingNavigator
from backend.engine.modules.island.factory_unified.runtime import UnifiedProduceRuntime
from backend.engine.modules.island.factory_unified.skip_gate import (
    compute_earliest_factory_wakeup_ms,
    extract_order_demands_and_priorities,
)
from backend.engine.pipeline_types import FactoryBuildingSnapshot


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


async def sync_factory_next_claim_cooldown(
    ctx: TaskExecutionContext,
    next_wakeup_ms: int | None,
) -> None:
    """将全厂最早 `next_claim_at_ms` 同步写入 `island.factory` 模块冷却字段。"""
    if not hasattr(ctx, "update_module_cooldowns"):
        return
    if ctx.sink is not None and not hasattr(ctx.sink, "update_module_cooldowns"):
        return
    await ctx.update_module_cooldowns(
        "island.factory",
        {"nextClaimAt": int(next_wakeup_ms) if next_wakeup_ms is not None else None},
    )


async def handle_step0_short_circuit(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    ps: Mapping[str, Any],
    short_circuit_kind: str,
    task_id: str,
) -> TaskExecutionDraft:
    """第 0 步 0 点击短路分支：写入模块输出、唤醒冷却并返回 `waiting_schedule` 或 `CYCLE`。"""
    fac = _fac_module()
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
    await sync_factory_next_claim_cooldown(
        ctx, int(next_wakeup_ms) if next_wakeup_ms is not None else None
    )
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


async def finalize_step4(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
) -> TaskExecutionDraft:
    """第 4 步：收工退出、原子落盘三层账本、同步共享账本与定点唤醒点。"""
    fac = _fac_module()
    if not runtime.preempted_now:
        navigator.claim_visible_bubble()

    if runtime.newly_observed_instant:
        await fac._append_observed_instant_items(
            runtime.ctx, sorted(runtime.newly_observed_instant)
        )

    runtime.state.dynamic.stock.update(
        {str(k): max(0, int(v)) for k, v in runtime.raw_inventory.items()}
    )
    if not runtime.preempted_now and runtime.visited_order:
        now_fin_ms = runtime.ctx.now_ms()
        if runtime.first_pass_uncalibrated:
            runtime.state.dynamic.calibrated = True
            runtime.state.dynamic.dirty_reason = None
            runtime.state.dynamic.last_full_calibration_ms = now_fin_ms
        # 工厂完整结束一轮后写入最低 5 分钟循环下界，确保期间补到 < 5 分钟的非空厂在下次醒来时已自然完工变空
        runtime.state.dynamic.min_next_visit_at_ms = now_fin_ms + int(
            round(DEFAULT_MIN_BATCH_DURATION_S * 1000.0)
        )
    elif runtime.preempted_now:
        runtime.state.dynamic.min_next_visit_at_ms = None
    persist_factory_progress_state(runtime.ctx, runtime.state)

    next_wakeup_ms = compute_earliest_factory_wakeup_ms(runtime.state)
    await sync_factory_next_claim_cooldown(runtime.ctx, next_wakeup_ms)

    final_pending_gaps: dict[str, int] = {
        k: v for k, v in runtime.order_demands.items() if v > 0
    }
    res_inv_final = fac._reserved_inventory_fac(runtime.ctx)
    free_working_final: dict[str, int] = {
        k: max(0, runtime.raw_inventory.get(k, 0) - res_inv_final.get(k, 0))
        for k in (set(runtime.raw_inventory.keys()) | set(res_inv_final.keys()))
    }

    updated_free_slots: dict[str, int] = (
        dict(runtime.ctx.ledger.free_slots_by_building)
        if runtime.ctx.ledger is not None
        else {}
    )
    updated_free_slots.update(runtime.free_slots_by_building)
    updated_factories: dict[str, FactoryBuildingSnapshot] = dict(
        runtime.stage1_factories
    )
    for b_name, b_res in runtime.buildings_out.items():
        updated_free_slots[b_name] = b_res.free_slots_after
        if b_name in updated_factories:
            old_snap = updated_factories[b_name]
            merged_b_in_prog = dict(old_snap.in_progress)
            if b_name in runtime.queue_slots_by_building:
                merged_b_in_prog = {}
                for q_it in runtime.queue_slots_by_building[b_name]:
                    merged_b_in_prog[q_it] = merged_b_in_prog.get(q_it, 0) + 1
            else:
                for q_item, q_cnt in b_res.long_mandatory_queued.items():
                    merged_b_in_prog[q_item] = merged_b_in_prog.get(q_item, 0) + int(
                        q_cnt
                    )
                for q_item, q_cnt in b_res.long_idle_queued.items():
                    merged_b_in_prog[q_item] = merged_b_in_prog.get(q_item, 0) + int(
                        q_cnt
                    )
            updated_factories[b_name] = FactoryBuildingSnapshot(
                official_name=old_snap.official_name,
                short_name=old_snap.short_name,
                level=old_snap.level,
                claimed_finished=(
                    old_snap.claimed_finished or b_res.claimed_freed_storage
                ),
                stock={
                    k: runtime.raw_inventory.get(k, v)
                    for k, v in old_snap.stock.items()
                },
                in_progress=merged_b_in_prog,
                queue_occupied=max(0, old_snap.queue_capacity - b_res.free_slots_after),
                queue_capacity=old_snap.queue_capacity,
                free_slots=b_res.free_slots_after,
                observed_instant_items=old_snap.observed_instant_items,
                stock_cap=old_snap.stock_cap,
            )

    merged_instant: dict[str, int] = (
        dict(runtime.prev_produce_out.get("instant_crafted") or {})
        if isinstance(runtime.prev_produce_out, Mapping)
        else {}
    )
    for k, v in runtime.instant_crafted_this_run.items():
        merged_instant[k] = merged_instant.get(k, 0) + v
    merged_long: dict[str, int] = (
        dict(runtime.prev_produce_out.get("long_queued") or {})
        if isinstance(runtime.prev_produce_out, Mapping)
        else {}
    )
    for k, v in runtime.long_queued_this_run.items():
        merged_long[k] = merged_long.get(k, 0) + v

    merged_inst_restocked: dict[str, int] = (
        dict(runtime.prev_produce_out.get("instant_restocked") or {})
        if isinstance(runtime.prev_produce_out, Mapping)
        else {}
    )
    for k, v in runtime.instant_restocked_this_run.items():
        merged_inst_restocked[k] = merged_inst_restocked.get(k, 0) + v
    merged_long_restocked: dict[str, int] = (
        dict(runtime.prev_produce_out.get("long_restocked") or {})
        if isinstance(runtime.prev_produce_out, Mapping)
        else {}
    )
    for k, v in runtime.long_restocked_this_run.items():
        merged_long_restocked[k] = merged_long_restocked.get(k, 0) + v
    total_restocked = sum(merged_inst_restocked.values()) + sum(
        merged_long_restocked.values()
    )

    if runtime.ctx.fact_store is not None and updated_factories:
        prev_snap_raw = runtime.ctx.fact_store.get_value(fac.FACT_FACTORY_SNAPSHOT)
        prev_unlocked = (
            dict(prev_snap_raw.get("unlocked_items_by_building") or {})
            if isinstance(prev_snap_raw, Mapping)
            else {}
        )
        for b_name, u_items in runtime.unlocked_by_building.items():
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
        runtime.ctx.fact_store.set_fact(
            fac.FACT_FACTORY_SNAPSHOT,
            {
                "factories": updated_factories,
                "visited_buildings": tuple(
                    runtime.visited_order or updated_factories.keys()
                ),
                "observed_instant_items": frozenset(
                    runtime.prior_observed | runtime.newly_observed_instant
                ),
                "free_slots_by_building": dict(updated_free_slots),
                "unlocked_items_by_building": prev_unlocked,
                "stock_cap_by_building": prev_caps,
                "seed_stock_cap": prev_caps.get("选种厂"),
            },
            scope=FactScope.WAVE,
            producer_task_id=runtime.task_id,
            observed_at_ms=live_now_ms(runtime.ctx),  # type: ignore[arg-type]
            day_key=runtime.ctx.day_key,
            epoch=runtime.ctx.epoch,
        )

    runtime.ctx.set_module_output(
        "island.factory:produce",
        {
            "pass2_short_circuited": False,
            "instant_crafted": merged_instant,
            "long_queued": merged_long,
            "instant_crafted_last_run": dict(runtime.instant_crafted_this_run),
            "long_queued_last_run": dict(runtime.long_queued_this_run),
            "instant_restocked": merged_inst_restocked,
            "long_restocked": merged_long_restocked,
            "total_restocked": total_restocked,
            "pending_unmet_gaps": dict(final_pending_gaps),
            "buildings": runtime.buildings_out,
            "seed_factory_plan": runtime.seed_factory_plan_out,
            "seed_factory_queued": dict(runtime.seed_factory_queued_out),
            "visited_buildings": list(runtime.visited_order),
            "nextWakeupMs": next_wakeup_ms,
        },
    )

    missing_ingredients: dict[str, int] = {}
    wake_bundles: list[dict[str, int]] = []
    if not runtime.preempted_now and not runtime.no_change_limit_hit:
        for rem_item, rem_qty in final_pending_gaps.items():
            if rem_qty <= 0 or rem_item in runtime.stock_capped_hit:
                continue
            node = runtime.ctx.recipes.get(rem_item)
            if node is None or not node.ingredients:
                continue
            if (
                fac._has_ingredients_fac(node, free_working_final)
                and rem_item not in runtime.shortage_items_hit
            ):
                continue
            batches = max(1, math.ceil(rem_qty / max(1, node.yield_per_batch)))
            bundle: dict[str, int] = {}
            has_restricted_blocker = False
            for ing_name, per_batch in node.ingredients:
                ing_node = runtime.ctx.recipes.get(ing_name)
                if ing_node is not None and ing_node.category == "restricted_raw":
                    if free_working_final.get(ing_name, 0) < per_batch:
                        has_restricted_blocker = True
                    continue
                if runtime.ctx.ledger is not None and runtime.ctx.ledger.is_raw_item_full(
                    ing_name
                ):
                    continue
                avail = max(0, int(free_working_final.get(ing_name, 0)))
                need_total = batches * int(per_batch)
                shortfall = max(0, need_total - avail)
                if shortfall > 0:
                    missing_ingredients[ing_name] = (
                        missing_ingredients.get(ing_name, 0) + shortfall
                    )
                elif rem_item in runtime.shortage_items_hit:
                    missing_ingredients[ing_name] = (
                        missing_ingredients.get(ing_name, 0) + int(per_batch)
                    )
                bundle[ing_name] = int(per_batch)
            if bundle and not has_restricted_blocker:
                wake_bundles.append(bundle)

    enter_waiting_resource = False
    wait_summary = ""

    if runtime.ctx.ledger is not None:
        runtime.ctx.ledger.set_inventory_snapshot(
            stock=runtime.raw_inventory,
            in_progress=runtime.in_progress_by_item,
            free_slots_by_building=updated_free_slots,
            effective_instant_items=runtime.effective_instant_items,
            notify_factory_progress=False,
        )
        for capped_item in runtime.stock_capped_hit:
            runtime.ctx.ledger.mark_stock_capped(capped_item)
        if runtime.long_queued_items_hit:
            runtime.ctx.ledger.record_stock_delta(
                {},
                long_queued_items=sorted(runtime.long_queued_items_hit),
                notify_factory_progress=False,
            )
        # 仅真实游戏弹出缺料弹窗时上报 report_shortage_modal；
        # 详情卡实时 OCR 证实的物理缺料仅收敛账本 no_progress，预留礼让（reserved_yield）两者均不触发。
        for short_item in runtime.shortage_modal_items_hit:
            runtime.ctx.report_shortage_modal(short_item)
        for detail_short_item in (
            runtime.shortage_items_hit - runtime.shortage_modal_items_hit
        ):
            runtime.ctx.ledger.mark_no_progress(item=detail_short_item)

        if not runtime.preempted_now and not runtime.no_change_limit_hit:
            plan_after = runtime.ctx.ledger.gap_plan
            blocked_after = runtime.ctx.ledger.item_block_reasons
            for rem_item, rem_qty in final_pending_gaps.items():
                if rem_qty <= 0 or rem_item in blocked_after:
                    continue
                node = runtime.ctx.recipes.get(rem_item)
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
                    runtime.ctx.ledger.mark_no_progress(item=rem_item)

            if missing_ingredients:
                runtime.ctx.ledger.submit_resource_request(
                    runtime.task_id,
                    missing_ingredients,
                    establishes_reservation=False,
                    wake_bundles=wake_bundles or None,
                )
                if not runtime.ctx.ledger.should_wake_requester(runtime.task_id):
                    enter_waiting_resource = True
                    wait_summary = runtime.ctx.ledger.format_requester_wait_summary(
                        runtime.task_id
                    )
            elif runtime.ctx.ledger.has_active_declaration(runtime.task_id):
                runtime.ctx.ledger.revoke_resource_request(runtime.task_id)

    instant_total = sum(runtime.instant_crafted_this_run.values())
    long_total = sum(runtime.long_queued_this_run.values())
    made_progress = bool(runtime.action_evidences)

    parts: list[str] = []
    if instant_total > 0:
        parts.append(f"原地连搓秒产 {instant_total} 件")
    if long_total > 0:
        parts.append(f"长耗时入队 {long_total} 槽")
    if runtime.any_claimed_freed and not parts:
        parts.append("顺手收取待领成品")

    event = (
        TaskEventContribution(
            module="工厂",
            status="success",
            title="生产建筑排产完成",
            desc=" · ".join(parts),
            meta={
                "instantCrafted": dict(runtime.instant_crafted_this_run),
                "longQueued": dict(runtime.long_queued_this_run),
                "nextWakeupMs": next_wakeup_ms,
            },
        )
        if made_progress
        else None
    )

    if runtime.preempted_now:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=made_progress,
            action_evidences=runtime.action_evidences,
            resume_context={"visited_buildings": list(runtime.visited_order)},
            event=event,
        )

    if enter_waiting_resource:
        return TaskExecutionDraft.waiting_resource(
            wait_summary=wait_summary or "等待工厂排产上游原料补齐",
            claimed_made_progress=made_progress,
            action_evidences=runtime.action_evidences,
            event=event,
        )

    unmet_no_progress = bool(runtime.no_change_limit_hit and not made_progress)
    is_verified_noop = (not made_progress) and (not unmet_no_progress)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=made_progress,
        action_evidences=runtime.action_evidences,
        verified_noop=is_verified_noop,
        verified_noop_reason=(
            "已巡检常驻工厂，当前无需新增排产" if is_verified_noop else ""
        ),
        unmet_goal_without_progress=unmet_no_progress,
        no_change_attempts=runtime.no_change_attempts,
        event=event,
    )
