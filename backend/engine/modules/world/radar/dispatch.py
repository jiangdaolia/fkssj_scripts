"""联盟情报（`world.radar`）单波候选图钉大地图跳转、难民直判、弹窗等船与 CTA 强证明派遣阶段（L5）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import TaskExecutionDraft
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_solver import (
    DispatchKind,
    DispatchMission,
    FleetState,
)
from backend.engine.shared.world_fleet.fleet_state import WorldFleetStatus
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.modules.world.radar.claim_scan import handle_unopened_pin_selection
from backend.engine.modules.world.radar.io_ops import (
    classify_overlay,
    click_radar_with_proof,
    collapse_bottom_card,
    return_to_radar_map,
    trip_paid_hazard_breaker,
    verify_radar,
    wait_for_fleet_on_popup,
)
from backend.engine.modules.world.radar.state import (
    MAX_DISPATCHES_PER_RUN,
    RadarRunState,
    RadarSessionState,
)
from backend.engine.modules.world.radar.vision import (
    RadarEventType,
    RadarPin,
    RadarPinState,
    assess_refugee_popup_sufficiency,
    parse_bottom_card,
    parse_recommended_power,
    scan_radar_map,
)
from backend.engine.modules.world.radar.wait import classify_dispatch_skip
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    ocr_lines_abs,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI


@dataclass
class WaveDispatchResult:
    """单波候选题队派遣循环汇总。"""

    wave_dispatched: int = 0
    wave_select_claimed: int = 0
    wave_timer_progressed: bool = False
    popup_wait_exhausted: bool = False
    popup_wait_frozen: bool = False
    early_draft: TaskExecutionDraft | None = None


@dataclass(frozen=True)
class _PopupNavigationResult:
    popup_frame: CapturedFrame | None = None
    eff_type: RadarEventType = RadarEventType.UNKNOWN
    eff_title: str = ""
    select_claimed: bool = False
    early_draft: TaskExecutionDraft | None = None


@dataclass(frozen=True)
class _PopupPrecheckResult:
    popup_frame: CapturedFrame
    mission: DispatchMission | None = None
    skip_reason: str | None = None
    recoverable_skip: bool = False
    waited_on_popup: bool = False
    timer_progressed: bool = False
    popup_wait_exhausted: bool = False
    popup_wait_frozen: bool = False
    early_draft: TaskExecutionDraft | None = None


async def _navigate_pin_to_world_popup(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    cand: RadarPin,
    live_pin: RadarPin,
    eff_type: RadarEventType,
    eff_title: str,
    navigator: WorldNavigator,
    fleet_service: WorldFleetService,
    session_state: RadarSessionState,
) -> _PopupNavigationResult:
    """选中海图图钉、验真底卡并点击「前往」跳转世界大地图目标弹窗。"""
    raise_if_interrupted(ctx)
    sel = navigator.select_pin(ctx, (live_pin.x, live_pin.y), frame=run.map_frame)
    if not sel.selected or sel.frame is None:
        run.transient_pin_skip = True
        run.warnings.append(f"选中图钉 {eff_title}（{cand.slot_key}）失败，跳过")
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    if not sel.bottom_card_open:
        sel_claimed = handle_unopened_pin_selection(
            ctx,
            run,
            session_state=session_state,
            selected_pin=live_pin,
            sel_frame=sel.frame,
            label_title=eff_title,
        )
        if not sel_claimed:
            run.transient_pin_skip = True
        return _PopupNavigationResult(
            eff_type=eff_type,
            eff_title=eff_title,
            select_claimed=sel_claimed,
        )

    card = parse_bottom_card(ctx, sel.frame, near=(live_pin.x, live_pin.y))
    if card.canonical_title:
        eff_title = card.canonical_title
        run.title_overrides[cand.slot_key] = eff_title
    if card.event_type is not RadarEventType.UNKNOWN:
        eff_type = card.event_type
        run.type_overrides[cand.slot_key] = eff_type

    if card.in_progress:
        run.state_overrides[cand.slot_key] = RadarPinState.IN_PROGRESS
        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    if not run.sub_enabled.get(eff_type, False):
        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    if eff_type is RadarEventType.REFUGEE and session_state.is_refugee_cooling(
        run.cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
    ):
        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    if card.go_pt is None:
        run.transient_pin_skip = True
        run.warnings.append(f"图钉 {eff_title} 未定位到「前往」圆钮，跳过")
        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    # 点击原地圆形「前往」跳转世界大地图目标弹窗
    if not click_radar_with_proof(
        ctx, sel.frame, card.go_pt, label=f"world_radar:go:{cand.slot_key}"
    ):
        run.transient_pin_skip = True
        run.warnings.append(f"图钉 {eff_title} 点击「前往」未能签发强上下文证明，跳过")
        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    popup_frame = capture_frame(ctx)
    # 三级故障隔离：检出高危 `购买 💎` 付费子卡直接穿透安全熔断（绝不盲点退出）
    overlay = classify_overlay(ctx, popup_frame)
    settle_s = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
    max_go_settle_polls = 6 if settle_s > 0.0 else 2
    for _ in range(max_go_settle_polls):
        if overlay is not None and overlay.kind != "radar_bottom_card":
            break
        if settle_s > 0.0:
            sleep_interruptible(ctx, max(settle_s, 0.25))
        popup_frame = capture_frame(ctx)
        overlay = classify_overlay(ctx, popup_frame)
    if overlay is not None and overlay.kind == "paid_hazard_subcard":
        await trip_paid_hazard_breaker(ctx, popup_frame, overlay.detail or "购买💎")

    # 实机保护：若稳态重抓后仍停留在海图底卡展开态（目标不可跳转），收底卡并验真仍在海图再本轮剪枝
    radar_after_go = verify_radar(ctx, popup_frame)
    if (
        radar_after_go is not None
        and radar_after_go.verified
        and radar_after_go.bottom_card_open
    ):
        collapsed = collapse_bottom_card(ctx)
        v_collapsed = verify_radar(ctx, collapsed)
        if v_collapsed is not None and v_collapsed.verified:
            run.unnavigable_slots.add(cand.slot_key)
            run.warnings.append(
                f"跳过{eff_title}：点击「前往」后停留在海图（目标可能不可前往），本轮跳过"
            )
            run.map_frame = collapsed
            run.scan = scan_radar_map(ctx, run.map_frame)
        else:
            # 收底卡瞬间游戏延迟切出了大地图：绝不将大地图误扫为 0 图钉海图，也不写入本轮不可跳转剪枝
            returned_late = return_to_radar_map(ctx, navigator)
            if returned_late is None:
                cur_f = capture_frame(ctx)
                ov = classify_overlay(ctx, cur_f)
                if ov is not None and ov.kind == "paid_hazard_subcard":
                    await trip_paid_hazard_breaker(ctx, cur_f, ov.detail or "购买💎")
                return _PopupNavigationResult(
                    eff_type=eff_type,
                    eff_title=eff_title,
                    early_draft=run.degraded_draft(
                        ctx,
                        fleet_service,
                        "点击「前往」后延迟切离海图且未能返回联盟情报海图，转局部任务降级交由 exit_gate 规范撤退",
                    ),
                )
            run.map_frame = returned_late
            run.scan = scan_radar_map(ctx, run.map_frame)
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return _PopupNavigationResult(
                eff_type=eff_type,
                eff_title=eff_title,
                early_draft=run.preempted_draft(ctx, fleet_service),
            )
        return _PopupNavigationResult(eff_type=eff_type, eff_title=eff_title)

    return _PopupNavigationResult(
        popup_frame=popup_frame,
        eff_type=eff_type,
        eff_title=eff_title,
    )


async def _evaluate_popup_and_precheck(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    cand: RadarPin,
    popup_frame: CapturedFrame,
    eff_type: RadarEventType,
    eff_title: str,
    fleet_service: WorldFleetService,
    session_state: RadarSessionState,
) -> _PopupPrecheckResult:
    """读取大地图零弹窗舰队三态、难民亮绿直判、构造派兵任务并执行开窗前预检与弹窗等船。"""
    world_status: WorldFleetStatus | None = fleet_service.read_world_status(
        ctx, popup_frame
    )
    timer_progressed = False
    if world_status is not None:
        run.latest_world_status = world_status
        if world_status.coarse_gasoline is not None:
            run.latest_gasoline = world_status.coarse_gasoline
        if run.timer_tracker.record_world_status(world_status, ctx.now_ms()):
            timer_progressed = True

    popup_lines = ocr_lines_abs(
        ctx, popup_frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan"
    )
    skip_reason: str | None = None
    mission: DispatchMission | None = None
    recoverable_skip = False
    waited_on_popup = False
    popup_wait_exhausted = False
    popup_wait_frozen = False

    # 粗汽油 < 500 立即中止剩余派兵
    if (
        world_status is not None
        and world_status.coarse_gasoline is not None
        and world_status.coarse_gasoline < fleet_service.petrol_per_fleet
    ):
        run.gasoline_exhausted = True
        recoverable_skip = True
        skip_reason = f"汽油不足（当前约 {world_status.coarse_gasoline} < {fleet_service.petrol_per_fleet}）"

    # 救援难民：仅大地图弹窗正向亮绿白名单直判，严禁点击物品图标
    if skip_reason is None and eff_type is RadarEventType.REFUGEE:
        ref_assess = assess_refugee_popup_sufficiency(popup_frame.frame_bgr, popup_lines)
        run.refugee_observations[cand.slot_key] = [
            {
                "id": f"slot-{idx + 1}",
                "name": f"需求槽{idx + 1}",
                "count": None,
                "inventory": None,
                "sufficient": ok,
            }
            for idx, ok, _ in ref_assess.slot_verdicts
        ]
        if not ref_assess.sufficient:
            session_state.set_refugee_cooldown(
                run.cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
            )
            skip_reason = f"{ref_assess.reason}（已施加 30 分钟防重入冷却）"

    if skip_reason is None:
        margin_pct = fleet_service.power_margin_pct(ctx)
        if eff_type is RadarEventType.PIRATE:
            rec_power = parse_recommended_power(popup_lines)
            run.power_observations[cand.slot_key] = rec_power
            mission = DispatchMission(
                kind=DispatchKind.REPEL_PIRATES,
                recommended_power=rec_power,
                power_margin_pct=margin_pct,
            )
        elif eff_type is RadarEventType.FIXED:
            rec_power = parse_recommended_power(popup_lines)
            run.power_observations[cand.slot_key] = rec_power
            mission = DispatchMission(
                kind=DispatchKind.LOUIS_TRACE,
                recommended_power=rec_power,
                power_margin_pct=margin_pct,
            )
        else:
            mission = DispatchMission(
                kind=DispatchKind.NON_COMBAT, power_margin_pct=margin_pct
            )

        if world_status is not None:
            verdict = fleet_service.precheck(ctx, mission, world_status)
            if not verdict.proceed:
                has_marching_now = any(
                    s.state is FleetState.MARCHING for s in world_status.slots
                )
                skip_cls = classify_dispatch_skip(
                    verdict.reason,
                    eff_type=eff_type,
                    has_marching_now=has_marching_now,
                    latest_gasoline=run.latest_gasoline,
                    petrol_per_fleet=fleet_service.petrol_per_fleet,
                )
                if (
                    skip_cls.no_idle_fleets or skip_cls.waiting_for_stronger_fleet
                ) and not skip_cls.gasoline_exhausted:
                    popup_res = await wait_for_fleet_on_popup(
                        ctx,
                        fleet_service=fleet_service,
                        popup_frame=popup_frame,
                        world_status=world_status,
                        mission=mission,
                        eff_type=eff_type,
                        timer_tracker=run.timer_tracker,
                        remaining_wait_budget_s=run.remaining_wait_budget_s,
                        latest_gasoline=run.latest_gasoline,
                        classify_overlay_fn=classify_overlay,
                        on_paid_hazard=trip_paid_hazard_breaker,
                    )
                    popup_frame = popup_res.popup_frame
                    world_status = popup_res.world_status
                    run.latest_world_status = world_status
                    verdict = popup_res.verdict
                    run.remaining_wait_budget_s = popup_res.remaining_wait_budget_s
                    run.latest_gasoline = popup_res.latest_gasoline
                    waited_on_popup = popup_res.waited_any
                    if popup_res.timer_progressed:
                        timer_progressed = True
                    if popup_res.exhausted:
                        popup_wait_exhausted = True
                    if popup_res.frozen:
                        popup_wait_frozen = True
                        run.any_popup_wait_frozen = True
                    if popup_res.preempted:
                        return _PopupPrecheckResult(
                            popup_frame=popup_frame,
                            early_draft=run.preempted_draft(ctx, fleet_service),
                        )
                    if popup_res.left_world_map:
                        return _PopupPrecheckResult(
                            popup_frame=popup_frame,
                            early_draft=run.degraded_draft(
                                ctx,
                                fleet_service,
                                "大地图目标弹窗等船倒计时期间意外离开世界大地图，转局部任务降级交由 exit_gate 规范撤退",
                            ),
                        )

            if not verdict.proceed:
                has_marching_now = any(
                    s.state is FleetState.MARCHING for s in world_status.slots
                )
                if (
                    eff_type is RadarEventType.FIXED
                    and world_status.idle_count == 0
                    and not has_marching_now
                ):
                    recall = fleet_service.recall_mining_fleets(
                        ctx, required_power=mission.power_threshold()
                    )
                    skip_reason = f"{verdict.reason}；{recall.reason}"
                else:
                    skip_reason = verdict.reason
                skip_cls = classify_dispatch_skip(
                    verdict.reason,
                    eff_type=eff_type,
                    has_marching_now=has_marching_now,
                    latest_gasoline=run.latest_gasoline,
                    petrol_per_fleet=fleet_service.petrol_per_fleet,
                )
                run.gasoline_exhausted = (
                    run.gasoline_exhausted or skip_cls.gasoline_exhausted
                )
                run.no_idle_fleets = run.no_idle_fleets or skip_cls.no_idle_fleets
                run.waiting_for_stronger_fleet = (
                    run.waiting_for_stronger_fleet or skip_cls.waiting_for_stronger_fleet
                )
                recoverable_skip = recoverable_skip or skip_cls.recoverable

    return _PopupPrecheckResult(
        popup_frame=popup_frame,
        mission=mission,
        skip_reason=skip_reason,
        recoverable_skip=recoverable_skip,
        waited_on_popup=waited_on_popup,
        timer_progressed=timer_progressed,
        popup_wait_exhausted=popup_wait_exhausted,
        popup_wait_frozen=popup_wait_frozen,
    )


def _execute_cta_dispatch(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    cand: RadarPin,
    remaining_after: Sequence[RadarPin],
    popup_frame: CapturedFrame,
    eff_type: RadarEventType,
    mission: DispatchMission,
    waited_on_popup: bool,
    fleet_service: WorldFleetService,
) -> tuple[bool, bool, str | None, bool, CapturedFrame | None]:
    """签发 `world_target_cta` 强证明点击白名单动作钮并走 `WorldFleetService.dispatch`。

    返回 `(dispatched_ok, timer_progressed, skip_reason, recoverable_skip, return_seed_frame)`。
    """
    ports = require_ports(ctx)
    world_safety = getattr(ports.vision, "world_safety", None)
    cta_issuer = getattr(world_safety, "issue_world_target_cta_proof", None)
    ctx_clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    cta_proof = (
        cta_issuer(
            popup_frame.frame_bgr,
            frame_id=popup_frame.frame_id,
            action_words=eff_type.expected_cta_words,
        )
        if callable(cta_issuer)
        else None
    )
    if cta_proof is None or not callable(ctx_clicker):
        reason = f"未验明目标弹窗白名单动作钮（期望 {'/'.join(eff_type.expected_cta_words)}）"
        return False, False, reason, waited_on_popup, None

    raise_if_interrupted(ctx)
    ctx_clicker(cta_proof, label=f"world_radar:cta:{cta_proof.action_word}")
    sleep_interruptible(
        ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
    )
    outcome = fleet_service.dispatch(ctx, mission)
    if outcome.snapshot is not None:
        if outcome.snapshot.gasoline_balance is not None:
            run.latest_gasoline = outcome.snapshot.gasoline_balance
        run.timer_tracker.record_fleet_select_snapshot(outcome.snapshot, ctx.now_ms())

    if outcome.dispatched and outcome.evidence is not None:
        run.dispatched_total += 1
        run.pending_idle_skip_warning = None
        run.in_flight_dispatched_slots.add(cand.slot_key)
        if outcome.plan is not None:
            run.timer_tracker.bind_dispatched_slot(
                cand.slot_key, outcome.plan.fleet_indices
            )
        run.state_overrides[cand.slot_key] = RadarPinState.IN_PROGRESS
        run.evidences.append(outcome.evidence)

        post_frame = (
            outcome.after_frame
            if outcome.after_frame is not None
            else capture_frame(ctx)
        )
        post_ws = fleet_service.read_world_status(ctx, post_frame)
        timer_progressed = False
        if post_ws is not None:
            run.latest_world_status = post_ws
            if post_ws.coarse_gasoline is not None and run.latest_gasoline is None:
                run.latest_gasoline = post_ws.coarse_gasoline
            if run.timer_tracker.record_world_status(post_ws, ctx.now_ms()):
                timer_progressed = True

        dispatched_indices = (
            set(outcome.plan.fleet_indices) if outcome.plan is not None else set()
        )
        snapshot_remaining_idle: int | None = None
        snapshot_has_garrisoned = False
        if outcome.snapshot is not None and outcome.snapshot.rows:
            snapshot_remaining_idle = sum(
                1
                for r in outcome.snapshot.rows
                if r.state is FleetState.IDLE and r.index not in dispatched_indices
            )
            snapshot_has_garrisoned = any(
                r.state is FleetState.GARRISONED and r.index not in dispatched_indices
                for r in outcome.snapshot.rows
            )
        if post_ws is not None:
            remaining_idle_fleets: int | None = post_ws.idle_count
            has_garrisoned_fleet = (
                any(s.state is FleetState.GARRISONED for s in post_ws.slots)
                or snapshot_has_garrisoned
            )
        else:
            remaining_idle_fleets = snapshot_remaining_idle
            has_garrisoned_fleet = snapshot_has_garrisoned
        if remaining_idle_fleets == 0:
            has_recallable_fixed_next = has_garrisoned_fleet and any(
                run.pin_eff_type(nxt) is RadarEventType.FIXED for nxt in remaining_after
            )
            if not has_recallable_fixed_next:
                run.no_idle_fleets = True
        return True, timer_progressed, None, False, post_frame

    skip_reason = outcome.reason or "选队出征未通过双保险校验"
    has_marching_now = run.latest_world_status is not None and any(
        s.state is FleetState.MARCHING for s in run.latest_world_status.slots
    )
    skip_cls = classify_dispatch_skip(
        skip_reason,
        eff_type=eff_type,
        has_marching_now=has_marching_now,
        latest_gasoline=run.latest_gasoline,
        petrol_per_fleet=fleet_service.petrol_per_fleet,
    )
    run.gasoline_exhausted = run.gasoline_exhausted or skip_cls.gasoline_exhausted
    run.no_idle_fleets = run.no_idle_fleets or skip_cls.no_idle_fleets
    run.waiting_for_stronger_fleet = (
        run.waiting_for_stronger_fleet or skip_cls.waiting_for_stronger_fleet
    )
    return False, False, skip_reason, skip_cls.recoverable, None


async def dispatch_wave_candidates(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    navigator: WorldNavigator,
    fleet_service: WorldFleetService,
    session_state: RadarSessionState,
) -> WaveDispatchResult:
    """按固定类序 + 同类品质序（橙 → 紫 → 蓝）持续派发本波候选图钉。"""
    res = WaveDispatchResult()
    candidates = run.collect_dispatch_candidates(session_state, now_ms=ctx.now_ms())
    for cand_idx, cand in enumerate(candidates):
        if (
            run.gasoline_exhausted
            or run.no_idle_fleets
            or run.dispatched_total >= MAX_DISPATCHES_PER_RUN
        ):
            break
        eff_type = run.pin_eff_type(cand)
        eff_title = run.title_overrides.get(
            cand.slot_key, cand.title or eff_type.default_title
        )

        # 救援难民 30 分钟会话内防重入冷却
        if eff_type is RadarEventType.REFUGEE and session_state.is_refugee_cooling(
            run.cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
        ):
            continue

        # 确认该图钉在当前海图帧仍为空闲态
        live_pin = next(
            (
                p
                for p in run.scan.pins
                if p.slot_key == cand.slot_key and p.state is RadarPinState.IDLE
            ),
            None,
        )
        if live_pin is None:
            continue

        nav_res = await _navigate_pin_to_world_popup(
            ctx,
            run,
            cand=cand,
            live_pin=live_pin,
            eff_type=eff_type,
            eff_title=eff_title,
            navigator=navigator,
            fleet_service=fleet_service,
            session_state=session_state,
        )
        if nav_res.select_claimed:
            res.wave_select_claimed += 1
        if nav_res.early_draft is not None:
            res.early_draft = nav_res.early_draft
            return res
        if nav_res.popup_frame is None:
            continue

        eff_type = nav_res.eff_type
        eff_title = nav_res.eff_title
        pre_res = await _evaluate_popup_and_precheck(
            ctx,
            run,
            cand=cand,
            popup_frame=nav_res.popup_frame,
            eff_type=eff_type,
            eff_title=eff_title,
            fleet_service=fleet_service,
            session_state=session_state,
        )
        if pre_res.timer_progressed:
            res.wave_timer_progressed = True
        if pre_res.popup_wait_exhausted:
            res.popup_wait_exhausted = True
        if pre_res.popup_wait_frozen:
            res.popup_wait_frozen = True
        if pre_res.early_draft is not None:
            res.early_draft = pre_res.early_draft
            return res

        skip_reason = pre_res.skip_reason
        recoverable_skip = pre_res.recoverable_skip
        return_seed_frame: CapturedFrame | None = None

        if skip_reason is None and pre_res.mission is not None:
            dispatched_ok, cta_prog, cta_skip, cta_recov, seed_frame = (
                _execute_cta_dispatch(
                    ctx,
                    run,
                    cand=cand,
                    remaining_after=candidates[cand_idx + 1 :],
                    popup_frame=pre_res.popup_frame,
                    eff_type=eff_type,
                    mission=pre_res.mission,
                    waited_on_popup=pre_res.waited_on_popup,
                    fleet_service=fleet_service,
                )
            )
            return_seed_frame = seed_frame
            if cta_prog:
                res.wave_timer_progressed = True
            if dispatched_ok:
                res.wave_dispatched += 1
                res.popup_wait_exhausted = False
                res.popup_wait_frozen = False
            else:
                skip_reason = cta_skip
                recoverable_skip = recoverable_skip or cta_recov

        if skip_reason is not None:
            if (
                run.no_idle_fleets or run.waiting_for_stronger_fleet
            ) and recoverable_skip:
                run.pending_idle_skip_warning = f"跳过{eff_title}：{skip_reason}"
            else:
                run.warnings.append(f"跳过{eff_title}：{skip_reason}")
            if not recoverable_skip:
                run.non_recoverable_slots.add(cand.slot_key)

        # 非阻塞：每枚处理完毕立即回到海图继续下一枚，并在安全检查点检测软抢占
        returned = return_to_radar_map(ctx, navigator, initial_frame=return_seed_frame)
        if returned is None:
            cur_f = capture_frame(ctx)
            ov = classify_overlay(ctx, cur_f)
            if ov is not None and ov.kind == "paid_hazard_subcard":
                await trip_paid_hazard_breaker(ctx, cur_f, ov.detail or "购买💎")
            res.early_draft = run.degraded_draft(
                ctx,
                fleet_service,
                "处理单枚图钉后未能返回联盟情报海图，转局部任务降级交由 exit_gate 规范撤退",
            )
            return res
        run.map_frame = returned
        run.scan = scan_radar_map(ctx, run.map_frame)

        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            res.early_draft = run.preempted_draft(ctx, fleet_service)
            return res

    return res


__all__ = [
    "WaveDispatchResult",
    "dispatch_wave_candidates",
]
