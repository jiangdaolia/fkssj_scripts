"""联盟情报（`world.radar`）绿勾领奖收割与未知图标图钉底卡扫描阶段（L4）。"""

from __future__ import annotations

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, TaskExecutionDraft
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.modules.world.radar.io_ops import (
    click_radar_with_proof,
    collapse_bottom_card,
    detect_hazards,
    dismiss_reward_overlay,
    save_unknown_title_evidence,
    verify_radar,
)
from backend.engine.modules.world.radar.state import (
    MAX_CLAIMS_PER_RUN,
    MAX_SAME_PIN_CLAIM_NO_CHANGE,
    REFILL_SETTLE_S,
    RadarRunState,
    RadarSessionState,
)
from backend.engine.modules.world.radar.vision import (
    RadarEventType,
    RadarPin,
    RadarPinState,
    is_reward_overlay,
    parse_bottom_card,
    scan_radar_map,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame


def drain_claimable_pins(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    session_state: RadarSessionState,
    fleet_service: WorldFleetService,
    max_rounds: int,
) -> tuple[int, TaskExecutionDraft | None]:
    """有界循环收割全屏海图绿勾待领奖图钉（最多 `max_rounds` 轮 / 单次最多 20 枚）。"""
    rounds_done = 0
    for round_idx in range(max_rounds):
        claimables = [
            p
            for p in run.scan.pins
            if p.state is RadarPinState.CLAIMABLE
            and p.slot_key not in run.skipped_claim_slots
        ]
        if not claimables:
            break
        rounds_done += 1
        claimed_this_round = 0

        for pin in claimables:
            if run.claimed_total >= MAX_CLAIMS_PER_RUN:
                run.claim_cap_hit = True
                break
            raise_if_interrupted(ctx)

            claimed_ok = False
            for attempt in range(MAX_SAME_PIN_CLAIM_NO_CHANGE):
                before_progress = (
                    run.scan.level_progress.current
                    if run.scan.level_progress is not None
                    else None
                )
                before_count = len(run.scan.pins)
                clicked = click_radar_with_proof(
                    ctx,
                    run.map_frame,
                    (pin.x, pin.y),
                    label=f"world_radar:claim:{pin.slot_key}",
                )
                if not clicked:
                    run.no_change_attempts += 1
                    if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                        run.skipped_claim_slots.add(pin.slot_key)
                        run.warnings.append(
                            f"坐标 {pin.slot_key} 未能签发海图领奖证明，跳过该图钉"
                        )
                    continue

                after_click = capture_frame(ctx)
                saw_reward = is_reward_overlay(ctx, after_click)
                if saw_reward:
                    run.map_frame = dismiss_reward_overlay(ctx, after_click)
                else:
                    # 若误展开底卡先收起恢复干净海图态；若既非海图也无付费危险，按未识别奖励动画遮罩有界收罩
                    v_after = verify_radar(ctx, after_click)
                    if v_after is not None and v_after.verified:
                        if v_after.bottom_card_open:
                            run.map_frame = collapse_bottom_card(ctx)
                        else:
                            run.map_frame = after_click
                    elif (
                        v_after is not None
                        and not v_after.verified
                        and not detect_hazards(ctx, after_click)
                    ):
                        run.map_frame = dismiss_reward_overlay(ctx, after_click)
                        v_recovered = verify_radar(ctx, run.map_frame)
                        if v_recovered is not None and v_recovered.verified:
                            saw_reward = True
                    else:
                        run.map_frame = after_click

                # 严禁将非海图遮罩帧（如残留奖励卡片）误扫为海图覆盖 scan 导致提前 completed 退出
                v_final = verify_radar(ctx, run.map_frame)
                if v_final is not None and not v_final.verified:
                    run.no_change_attempts += 1
                    if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                        run.skipped_claim_slots.add(pin.slot_key)
                        run.warnings.append(
                            f"坐标 {pin.slot_key} 领奖后未能恢复合法海图态，跳过该图钉防误扫遮罩"
                        )
                    continue

                next_scan = scan_radar_map(ctx, run.map_frame)
                still_claimable = any(
                    p.slot_key == pin.slot_key and p.state is RadarPinState.CLAIMABLE
                    for p in next_scan.pins
                )
                progress_up = (
                    before_progress is not None
                    and next_scan.level_progress is not None
                    and next_scan.level_progress.current > before_progress
                )
                pin_removed = len(next_scan.pins) < before_count
                claim_verified = (saw_reward and progress_up) or (
                    (not still_claimable)
                    and (saw_reward or progress_up or pin_removed)
                )
                if claim_verified:
                    claimed_ok = True
                    run.claimed_total += 1
                    claimed_this_round += 1
                    run.state_overrides.pop(pin.slot_key, None)
                    run.in_flight_dispatched_slots.discard(pin.slot_key)
                    run.timer_tracker.mark_slot_claimed(pin.slot_key)
                    session_state.clear_badge_stuck()
                    after_val = (
                        next_scan.level_progress.current
                        if next_scan.level_progress is not None
                        else len(next_scan.pins)
                    )
                    run.evidences.append(
                        ActionEvidence(
                            kind="world_radar_claim",
                            summary=f"领取联盟情报奖励（{pin.title}）",
                            before=(
                                before_progress
                                if before_progress is not None
                                else before_count
                            ),
                            after=after_val,
                            delta=1,
                            verified=True,
                            frame_id=run.map_frame.frame_id,
                            meta={
                                "slot": pin.slot_key,
                                "sawRewardOverlay": saw_reward,
                                "progressUp": progress_up,
                            },
                        )
                    )
                    run.scan = next_scan
                    break

                # 同坐标点击后绿勾未消
                run.no_change_attempts += 1
                run.scan = next_scan
                if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                    run.skipped_claim_slots.add(pin.slot_key)
                    run.warnings.append(
                        f"坐标 {pin.slot_key} 连续 {MAX_SAME_PIN_CLAIM_NO_CHANGE} 次点击领奖绿勾未消，停止重试并跳过"
                    )

            # 安全检查点：每枚图钉回到海图后立即检查外硬内软中断
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return rounds_done, run.preempted_draft(ctx, fleet_service)
            if not claimed_ok and run.claimed_total >= MAX_CLAIMS_PER_RUN:
                run.claim_cap_hit = True
                break

        if run.claim_cap_hit:
            break
        if claimed_this_round > 0 and round_idx + 1 < max_rounds:
            sleep_interruptible(ctx, REFILL_SETTLE_S)
            run.map_frame = capture_frame(ctx)
            run.scan = scan_radar_map(ctx, run.map_frame)
    return rounds_done, None


def handle_unopened_pin_selection(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    session_state: RadarSessionState,
    selected_pin: RadarPin,
    sel_frame: CapturedFrame,
    label_title: str,
) -> bool:
    """点击图钉后底卡未展开：若弹出 `恭喜获得` 按领奖收罩，否则仅刷新海图并安全跳过（严禁假留证/拉黑/盲点收底卡）。"""
    if is_reward_overlay(ctx, sel_frame):
        before_progress = (
            run.scan.level_progress.current
            if run.scan.level_progress is not None
            else None
        )
        before_count = len(run.scan.pins)
        refreshed = dismiss_reward_overlay(ctx, sel_frame)
        next_scan = scan_radar_map(ctx, refreshed)
        run.claimed_total += 1
        run.state_overrides.pop(selected_pin.slot_key, None)
        run.in_flight_dispatched_slots.discard(selected_pin.slot_key)
        run.timer_tracker.mark_slot_claimed(selected_pin.slot_key)
        session_state.clear_badge_stuck()
        after_val = (
            next_scan.level_progress.current
            if next_scan.level_progress is not None
            else len(next_scan.pins)
        )
        run.evidences.append(
            ActionEvidence(
                kind="world_radar_claim",
                summary=f"领取联盟情报奖励（{label_title}）",
                before=(
                    before_progress if before_progress is not None else before_count
                ),
                after=after_val,
                delta=1,
                verified=True,
                frame_id=refreshed.frame_id,
                meta={
                    "slot": selected_pin.slot_key,
                    "sawRewardOverlay": True,
                    "triggeredDuringSelect": True,
                },
            )
        )
        run.map_frame = refreshed
        run.scan = next_scan
        return True
    radar_check = verify_radar(ctx, sel_frame)
    if radar_check is not None and radar_check.verified:
        run.map_frame = sel_frame
        run.scan = scan_radar_map(ctx, sel_frame)
    return False


def scan_unknown_idle_pins(
    ctx: TaskExecutionContext,
    run: RadarRunState,
    *,
    navigator: WorldNavigator,
    session_state: RadarSessionState,
    fleet_service: WorldFleetService,
) -> tuple[int, TaskExecutionDraft | None]:
    """对未知图标空闲图钉在零付费海图内单击展开底卡 OCR 分类（未知标题留证保守跳过）。"""
    wave_select_claimed = 0
    unknown_idle = [
        p
        for p in run.scan.pins
        if p.state is RadarPinState.IDLE
        and p.event_type is RadarEventType.UNKNOWN
        and p.slot_key not in run.type_overrides
        and p.slot_key not in run.unnavigable_slots
        and p.slot_key not in run.non_recoverable_slots
    ]
    for pin in unknown_idle:
        if session_state.is_unknown_skipped(run.cycle_key, pin.slot_key):
            continue
        raise_if_interrupted(ctx)
        sel = navigator.select_pin(ctx, (pin.x, pin.y), frame=run.map_frame)
        if not sel.selected or sel.frame is None:
            run.transient_pin_skip = True
            continue
        if not sel.bottom_card_open:
            sel_claimed = handle_unopened_pin_selection(
                ctx,
                run,
                session_state=session_state,
                selected_pin=pin,
                sel_frame=sel.frame,
                label_title=pin.title or pin.slot_key,
            )
            if sel_claimed:
                wave_select_claimed += 1
            else:
                run.transient_pin_skip = True
            continue

        card = parse_bottom_card(ctx, sel.frame, near=(pin.x, pin.y))
        if card.in_progress:
            run.state_overrides[pin.slot_key] = RadarPinState.IN_PROGRESS
            if card.canonical_title:
                run.title_overrides[pin.slot_key] = card.canonical_title
        elif card.event_type is RadarEventType.UNKNOWN:
            raw_label = card.raw_title or pin.slot_key
            save_unknown_title_evidence(ctx, sel.frame, raw_label)
            session_state.mark_unknown_skipped(run.cycle_key, pin.slot_key, raw_label)
            run.title_overrides[pin.slot_key] = raw_label
            run.warnings.append(f"未知情报标题「{raw_label}」保守跳过并留证")
        else:
            run.type_overrides[pin.slot_key] = card.event_type
            run.title_overrides[pin.slot_key] = (
                card.canonical_title or card.event_type.default_title
            )

        run.map_frame = collapse_bottom_card(ctx)
        run.scan = scan_radar_map(ctx, run.map_frame)
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return wave_select_claimed, run.preempted_draft(ctx, fleet_service)

    return wave_select_claimed, None


__all__ = [
    "drain_claimable_pins",
    "handle_unopened_pin_selection",
    "scan_unknown_idle_pins",
]
