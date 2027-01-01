"""联盟情报（`world.radar`）多波连续巡航、海图内短等轮询与三类不破休眠调度结算阶段（L6）。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import FinishScope, TaskExecutionDraft
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_solver import FleetState
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.modules.world.radar.claim_scan import (
    drain_claimable_pins,
    scan_unknown_idle_pins,
)
from backend.engine.modules.world.radar.dispatch import dispatch_wave_candidates
from backend.engine.modules.world.radar.io_ops import (
    classify_overlay,
    persist_radar_refresh_cooldown,
    trip_paid_hazard_breaker,
    verify_radar,
)
from backend.engine.modules.world.radar.state import (
    GASOLINE_SHORTAGE_WAKE_MS,
    MAX_CLAIM_ROUNDS,
    MAX_DISPATCHES_PER_RUN,
    MAX_SAME_PIN_CLAIM_NO_CHANGE,
    MAX_WORK_CYCLES,
    WORLD_RADAR_MODULE_ID,
    RadarRunState,
    RadarSessionState,
)
from backend.engine.modules.world.radar.vision import (
    RadarEventType,
    RadarPinState,
    scan_radar_map,
)
from backend.engine.modules.world.radar.wait import (
    DEFAULT_IN_PROGRESS_ESTIMATE_S,
    IN_MAP_POLL_INTERVAL_S,
    MARCH_WAKE_BUFFER_S,
    InMapWaitContext,
    InMapWaitPlan,
    sample_refresh_wake_at_ms,
)
from backend.engine.shared.vision_io import capture_frame, sleep_interruptible


async def poll_in_map_wait(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    wait_plan: InMapWaitPlan,
    fleet_service: WorldFleetService,
) -> tuple[bool, TaskExecutionDraft | None]:
    """在全屏海图内按 `wait_plan` 切片轮询等待舰队返航或新绿勾出现。"""
    waited_s = 0.0
    found_claimable = False
    while waited_s < wait_plan.wait_seconds and run.remaining_wait_budget_s > 0.0:
        step_s = min(
            IN_MAP_POLL_INTERVAL_S,
            wait_plan.wait_seconds - waited_s,
            run.remaining_wait_budget_s,
        )
        if step_s <= 0.0:
            break
        poll_start_ms = ctx.now_ms()
        sleep_interruptible(ctx, step_s)
        if ctx.should_preempt():
            return False, run.preempted_draft(ctx, fleet_service)
        poll_frame = capture_frame(ctx)
        v_poll = verify_radar(ctx, poll_frame)
        if v_poll is not None and not v_poll.verified:
            ov = classify_overlay(ctx, poll_frame)
            if ov is not None and ov.kind == "paid_hazard_subcard":
                await trip_paid_hazard_breaker(ctx, poll_frame, ov.detail or "购买💎")
            return False, run.degraded_draft(
                ctx,
                fleet_service,
                "海图短等轮询期间意外离开联盟情报海图，转局部任务降级交由 exit_gate 规范撤退",
            )
        run.map_frame = poll_frame
        run.scan = scan_radar_map(ctx, run.map_frame)
        elapsed_s = max(step_s, (ctx.now_ms() - poll_start_ms) / 1000.0)
        waited_s += elapsed_s
        run.remaining_wait_budget_s = max(0.0, run.remaining_wait_budget_s - elapsed_s)
        if run.scan.empty_map:
            break
        if any(
            p.state is RadarPinState.CLAIMABLE
            and p.slot_key not in run.skipped_claim_slots
            for p in run.scan.pins
        ):
            found_claimable = True
            break
    return found_claimable, None


async def run_radar_cruise_loop(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    navigator: WorldNavigator,
    fleet_service: WorldFleetService,
    session_state: RadarSessionState,
) -> TaskExecutionDraft | None:
    """多波连贯闭环：收割绿勾（刷出储存池新任务）<-> 扫描未知图钉 <-> 持续派兵 <-> 海图内短等返航续派。"""
    for wave_idx in range(MAX_WORK_CYCLES):
        wave_claimed_before = run.claimed_total
        run.waiting_for_stronger_fleet = False
        wave_claim_rounds, preempt_draft = drain_claimable_pins(
            ctx,
            run,
            session_state=session_state,
            fleet_service=fleet_service,
            max_rounds=MAX_CLAIM_ROUNDS,
        )
        if preempt_draft is not None:
            return preempt_draft

        # 仅首波检测领奖卡死防呆；达到单次硬上限且仍有绿勾时规范让权
        remaining_claimables = [
            p
            for p in run.scan.pins
            if p.state is RadarPinState.CLAIMABLE
            and p.slot_key not in run.skipped_claim_slots
        ]
        if (
            wave_idx == 0
            and run.skipped_claim_slots
            and not remaining_claimables
            and run.claimed_total == 0
        ):
            session_state.mark_badge_stuck(run.cycle_key)

        if (
            (run.claim_cap_hit or (wave_idx == 0 and wave_claim_rounds >= MAX_CLAIM_ROUNDS))
            and remaining_claimables
            and run.evidences
        ):
            run.publish_output(ctx, fleet_service)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=run.evidences,
                no_change_attempts=run.no_change_attempts,
                event=run.build_event(),
            )

        if (
            run.pure_claim_mode
            or run.scan.empty_map
            or run.gasoline_exhausted
            or run.dispatched_total >= MAX_DISPATCHES_PER_RUN
        ):
            break

        run.no_idle_fleets = False
        unknown_select_claimed, scan_preempt = scan_unknown_idle_pins(
            ctx,
            run,
            navigator=navigator,
            session_state=session_state,
            fleet_service=fleet_service,
        )
        if scan_preempt is not None:
            return scan_preempt

        wave_res = await dispatch_wave_candidates(
            ctx,
            run,
            navigator=navigator,
            fleet_service=fleet_service,
            session_state=session_state,
        )
        if wave_res.early_draft is not None:
            return wave_res.early_draft

        wave_select_claimed = unknown_select_claimed + wave_res.wave_select_claimed
        wave_made_progress = (
            run.claimed_total > wave_claimed_before
            or wave_res.wave_dispatched > 0
            or wave_select_claimed > 0
        )
        if wave_made_progress:
            run.empty_wait_streak = 0
        elif run.waited_last_wave:
            run.empty_wait_streak += 1
        run.waited_last_wave = False

        # 1) 海图上已出现新完成的绿勾 -> 立刻进入下一波先领奖再续派
        has_new_claimables = (not run.claim_cap_hit) and any(
            p.state is RadarPinState.CLAIMABLE
            and p.slot_key not in run.skipped_claim_slots
            for p in run.scan.pins
        )
        if has_new_claimables:
            run.empty_wait_streak = 0
            continue

        remaining_candidates = run.collect_dispatch_candidates(
            session_state, now_ms=ctx.now_ms()
        )
        has_pending_dispatch = bool(remaining_candidates) or run.has_unknown_idle_pins(
            session_state
        )
        run.last_has_pending_dispatch = has_pending_dispatch

        # 2) 本波有新进展、仍有可用船且海图上存在新出现的可派候选 -> 继续前往派完
        if (
            (wave_res.wave_dispatched > 0 or wave_select_claimed > 0)
            and not run.gasoline_exhausted
            and not run.no_idle_fleets
            and not run.waiting_for_stronger_fleet
            and not wave_res.popup_wait_exhausted
            and run.dispatched_total < MAX_DISPATCHES_PER_RUN
            and has_pending_dispatch
        ):
            run.empty_wait_streak = 0
            continue

        # 3) 海图内短等：仅在静态卡死帧跳过；单枚超 45s 仅禁止重复返航等船，仍允许被动等其他短在途绿勾收割
        if wave_res.popup_wait_frozen:
            break
        has_in_progress_pins = bool(run.in_flight_dispatched_slots) or any(
            run.state_overrides.get(p.slot_key, p.state) is RadarPinState.IN_PROGRESS
            for p in run.scan.pins
        )
        has_marching_fleet = run.latest_world_status is not None and any(
            s.state is FleetState.MARCHING for s in run.latest_world_status.slots
        )
        wait_plan = run.timer_tracker.plan_in_map_wait(
            InMapWaitContext(
                now_ms=ctx.now_ms(),
                has_pending_dispatch=has_pending_dispatch,
                has_in_progress_pins=has_in_progress_pins,
                no_idle_fleets=run.no_idle_fleets,
                has_marching_fleet=has_marching_fleet,
                remaining_wait_budget_s=run.remaining_wait_budget_s,
                empty_wait_streak=run.empty_wait_streak,
                max_empty_wait_streak=(2 if wave_res.wave_timer_progressed else 1),
                pure_claim_mode=run.pure_claim_mode,
                gasoline_exhausted=run.gasoline_exhausted,
                claim_cap_hit=run.claim_cap_hit,
                dispatch_cap_hit=(run.dispatched_total >= MAX_DISPATCHES_PER_RUN),
                empty_map=run.scan.empty_map,
                waiting_for_stronger_fleet=run.waiting_for_stronger_fleet,
                allow_fleet_return_wait=(not wave_res.popup_wait_exhausted),
            )
        )
        if wait_plan.should_wait and (wave_idx + 1) < MAX_WORK_CYCLES:
            found_claimable, poll_draft = await poll_in_map_wait(
                ctx, run, wait_plan=wait_plan, fleet_service=fleet_service
            )
            if poll_draft is not None:
                return poll_draft
            if found_claimable:
                run.empty_wait_streak = 0
                continue
            if run.scan.empty_map:
                break
            if wait_plan.retry_dispatch_on_timeout:
                run.no_idle_fleets = False
                run.waiting_for_stronger_fleet = False
                run.waited_last_wave = True
                continue
        break

    return None


async def finalize_radar_schedule(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    session_state: RadarSessionState,
    fleet_service: WorldFleetService,
) -> TaskExecutionDraft:
    """诚实运行快照、单条汇总事件与三类不破休眠 `WAITING_SCHEDULE` 分流。"""
    if run.pending_idle_skip_warning is not None:
        run.warnings.append(run.pending_idle_skip_warning)

    summary_event = run.build_event()
    now_ms = ctx.now_ms()
    next_refresh = run.scan.next_refresh_at_ms
    refresh_wake_at = (
        sample_refresh_wake_at_ms(next_refresh, ctx.rng)
        if (next_refresh is not None and next_refresh > now_ms)
        else None
    )
    earliest_march_done_ms = run.timer_tracker.earliest_wake_ms(
        now_ms,
        exclude_claimed_fleets=(not run.last_has_pending_dispatch),
    )

    # 若本轮有待领奖点击连续未消且零净产出，诚实回报 unmet_goal_without_progress（防假阳性）
    if run.no_change_attempts > 0 and not run.evidences:
        run.publish_output(ctx, fleet_service)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            unmet_goal_without_progress=True,
            no_change_attempts=run.no_change_attempts,
            no_change_limit_hit=(run.no_change_attempts >= MAX_SAME_PIN_CLAIM_NO_CHANGE),
            event=summary_event,
        )

    has_in_progress = (
        bool(run.in_flight_dispatched_slots)
        or any(
            run.state_overrides.get(p.slot_key, p.state) is RadarPinState.IN_PROGRESS
            for p in run.scan.pins
        )
        or (
            (not run.scan.empty_map)
            and run.timer_tracker.has_unclaimed_marching_fleet(run.latest_world_status)
        )
    )

    # 分流 1：汽油 < 500 中止剩余可派；若同时有在途/新派行军，保留更早的 0 耗油领奖唤醒时机
    if run.gasoline_exhausted:
        wake_at = now_ms + GASOLINE_SHORTAGE_WAKE_MS
        if earliest_march_done_ms is not None and earliest_march_done_ms > now_ms:
            wake_at = min(wake_at, earliest_march_done_ms)
        elif has_in_progress:
            wake_at = min(
                wake_at,
                now_ms + (DEFAULT_IN_PROGRESS_ESTIMATE_S + MARCH_WAKE_BUFFER_S) * 1000,
            )
        if refresh_wake_at is not None:
            wake_at = min(wake_at, refresh_wake_at)
        run.publish_output(ctx, fleet_service, next_due_at_ms=wake_at)
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=wake_at,
            persistent=False,
            wait_summary="世界汽油不足 500，等待恢复后重试",
            claimed_made_progress=bool(run.evidences),
            action_evidences=run.evidences,
            event=summary_event,
        )

    # 分流 2：仍有在途行军/进行中图钉（含本轮新派）-> min(最早完成 + 10s, nextRefreshAt + 正向抖动), persistent=False
    if has_in_progress:
        wake_at = (
            earliest_march_done_ms
            if earliest_march_done_ms is not None and earliest_march_done_ms > now_ms
            else now_ms + (DEFAULT_IN_PROGRESS_ESTIMATE_S + MARCH_WAKE_BUFFER_S) * 1000
        )
        if refresh_wake_at is not None:
            wake_at = min(wake_at, refresh_wake_at)
        run.publish_output(ctx, fleet_service, next_due_at_ms=wake_at)
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=wake_at,
            persistent=False,
            wait_summary="联盟情报任务进行中，待完成后收割领奖",
            claimed_made_progress=bool(run.evidences),
            action_evidences=run.evidences,
            event=summary_event,
        )

    # 若存在已启用、仍在图上且因物资不足进入 30 分钟冷却的救援难民，按 30 分钟复检（严禁写入 8 小时持久化冷却）
    active_idle_slot_keys = (
        set()
        if run.scan.empty_map
        else {p.slot_key for p in run.scan.pins if p.state is RadarPinState.IDLE}
    )
    earliest_refugee_due = (
        session_state.earliest_refugee_cooldown_ms(
            run.cycle_key,
            now_ms=now_ms,
            active_slot_keys=active_idle_slot_keys,
        )
        if (not run.scan.empty_map and run.sub_enabled.get(RadarEventType.REFUGEE, False))
        else None
    )
    if earliest_refugee_due is not None:
        wake_at = (
            min(earliest_refugee_due, refresh_wake_at)
            if refresh_wake_at is not None
            else earliest_refugee_due
        )
        run.publish_output(ctx, fleet_service, next_due_at_ms=wake_at)
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=wake_at,
            persistent=False,
            wait_summary="救援难民物资不足，待 30 分钟冷却后复检",
            claimed_made_progress=bool(run.evidences),
            action_evidences=run.evidences,
            event=summary_event,
        )

    # 分流 3：无在途且干净全清/全跳过 -> nextRefreshAt + 正向随机抖动（持久化跨重启）；
    # 非干净收尾（瞬时未开卡/弹窗计时停摆/领奖卡死/触及单轮上限）仅结束本圈，严禁写 8h 冷却或 persistent=True 锁死
    if refresh_wake_at is not None:
        can_persist_refresh = not (
            run.transient_pin_skip
            or run.any_popup_wait_frozen
            or bool(run.skipped_claim_slots)
            or run.claim_cap_hit
            or run.dispatched_total >= MAX_DISPATCHES_PER_RUN
        )
        if not can_persist_refresh:
            run.publish_output(ctx, fleet_service)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=bool(run.evidences),
                action_evidences=run.evidences,
                verified_noop=(not run.evidences),
                verified_noop_reason=(
                    "本轮存在瞬时未展开图钉或达到单轮上限，待下圈复检"
                    if not run.evidences
                    else ""
                ),
                event=summary_event,
            )
        await persist_radar_refresh_cooldown(
            ctx,
            module_id=WORLD_RADAR_MODULE_ID,
            next_due_at_ms=refresh_wake_at,
            cfg_sig=run.cur_cfg_sig,
        )
        run.publish_output(ctx, fleet_service, next_due_at_ms=refresh_wake_at)
        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=refresh_wake_at,
            persistent=True,
            wait_summary="联盟情报已清空或无可执行项，等待下次周期刷新",
            claimed_made_progress=bool(run.evidences),
            action_evidences=run.evidences,
            event=summary_event,
        )

    run.publish_output(ctx, fleet_service)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=bool(run.evidences),
        action_evidences=run.evidences,
        verified_noop=(not run.evidences),
        verified_noop_reason=("海图无可执行情报" if not run.evidences else ""),
        event=summary_event,
    )


__all__ = [
    "finalize_radar_schedule",
    "poll_in_map_wait",
    "run_radar_cruise_loop",
]
