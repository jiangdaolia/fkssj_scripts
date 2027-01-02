"""基地大地图零缩放左上到右下 S 型全覆盖巡航、微平移避黑名单与四态漂浮物打捞闭环（ADR-0033）。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._supply_helpers import (
    invalidate_stage1_camera_reset,
    reset_stage1_equip_camera,
)
from backend.engine.modules.island.floater.geometry import (
    BUOY_CLICK_POST_SETTLE_S,
    EST_LIVE_DRAG_GAIN,
    FLOATER_CHANGE_MAD_THRESHOLD,
    FLOATER_CLICK_POST_SETTLE_S,
    MAX_MICRO_PANS_PER_VIEWPORT,
    MAX_TARGETS_PER_VIEWPORT,
    MICRO_PAN_MIN_SHIFT_PX,
    PATROL_DRAG_DOWN,
    PATROL_DRAG_DURATION_S,
    PATROL_DRAG_LEFT,
    PATROL_DRAG_RIGHT,
    PATROL_DRAG_STEPS,
    PATROL_EDGE_CONFIRM_STEPS,
    PATROL_HOME_MAX_STEPS,
    PATROL_HOME_NORTH_DRAG,
    PATROL_HOME_SETTLE_S,
    PATROL_HOME_WEST_DRAG,
    PATROL_MAX_COLS,
    PATROL_MAX_ROWS,
    PATROL_PAN_SETTLE_S,
    PatrolClickConfig,
    REJECT_WORLD_RADIUS_DEFAULT_PX,
    REJECT_WORLD_RADIUS_PANEL_PX,
    REJECT_WORLD_RADIUS_SEABEAST_PX,
    RejectedNonFloaterMemory,
    SeaPatrolOutcome,
    build_safe_drag_for_delta,
    compute_local_patch_mad,
    compute_micro_pan_drag,
    is_playfield_stationary,
    needs_micro_pan_for_target,
)
from backend.engine.modules.island.floater.overlay import (
    grab_stable_frame,
    is_live_clock,
    resolve_non_hud_click_outcome,
    safe_retreat_to_clean_hud,
    supports_pan_patrol,
)
from backend.engine.shared.vision_io import (
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
)
from backend.vision.calibration import check_forbidden_click
from backend.vision.ports import CapturedFrame, FloaterDetection

FLOATER_SCAN_FRAMES_PARAM: str = "island.floater.scan_frames"
DEFAULT_FLOATER_SCAN_FRAMES: int = 12


def _floater_scan_frames(ctx: Any) -> int:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(FLOATER_SCAN_FRAMES_PARAM)
        if val is not None:
            return max(1, int(val))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None and hasattr(tuning, "floater_scan_frames"):
        return max(1, int(getattr(tuning, "floater_scan_frames")))
    if hasattr(ctx, "floater_scan_frames"):
        return max(1, int(getattr(ctx, "floater_scan_frames")))
    return DEFAULT_FLOATER_SCAN_FRAMES


def _record_click_outcome(
    outcome: SeaPatrolOutcome,
    *,
    ok: bool,
    kind: str,
    ev: ActionEvidence | None,
) -> None:
    """统一累加单次点击结果计数与正交证据（供环海平移与流式兼容两路径共享）。"""
    if ok and ev is not None:
        outcome.floaters_clicked += 1
        if kind == "buoy":
            outcome.buoys_salvaged += 1
        elif kind == "ad":
            outcome.ad_floaters_claimed += 1
        outcome.evidences.append(ev)
    else:
        outcome.no_change_attempts += 1


def attempt_single_target_click(
    ctx: TaskExecutionContext,
    before_frame: CapturedFrame,
    det: FloaterDetection,
    *,
    before_owned: dict[str, int],
    click_cfg: PatrolClickConfig,
) -> tuple[bool, str, ActionEvidence | None, CapturedFrame, dict[str, int]]:
    """对单个安全坐标漂浮物执行四态闭环点击与正交验真。"""
    ports = require_ports(ctx)
    tx, ty = float(det.cx), float(det.cy)
    if check_forbidden_click(tx, ty) is not None:
        return (False, "forbidden_blocked", None, before_frame, before_owned)

    ports.input_driver.click(tx, ty, safe_radius_px=4.0, label="stage6:floater_collect")
    sleep_interruptible(ctx, click_cfg.click_settle_s)
    ports.vision.record_floater_clicked(tx, ty)

    after_frame = grab_stable_frame(
        ctx,
        prefer_stream=click_cfg.prefer_stream,
        stream_timeout_s=click_cfg.stream_timeout_s,
    )
    if after_frame is None:
        return (False, "no_after_frame", None, before_frame, before_owned)

    if not is_clean_hud_frame(ctx, after_frame):
        return resolve_non_hud_click_outcome(
            ctx, after_frame, click_pt=(tx, ty), before_owned=before_owned
        )

    buoy_btn = ports.vision.detect_buoy_salvage_button(
        after_frame.frame_bgr, tx, ty, frame_id=after_frame.frame_id
    )
    if buoy_btn is not None:
        bx, by = float(buoy_btn[0]), float(buoy_btn[1])
        if check_forbidden_click(bx, by) is not None:
            return (False, "buoy_btn_forbidden", None, after_frame, before_owned)
        ports.input_driver.click(
            bx, by, safe_radius_px=4.0, label="stage6:floater_buoy_salvage"
        )
        sleep_interruptible(
            ctx,
            BUOY_CLICK_POST_SETTLE_S if is_live_clock(ctx) else click_cfg.click_settle_s,
        )
        buoy_after = grab_stable_frame(
            ctx,
            prefer_stream=click_cfg.prefer_stream,
            stream_timeout_s=click_cfg.stream_timeout_s,
        )
        if buoy_after is None:
            return (False, "buoy_no_after_frame", None, after_frame, before_owned)
        if not is_clean_hud_frame(ctx, buoy_after):
            return resolve_non_hud_click_outcome(
                ctx, buoy_after, click_pt=(bx, by), before_owned=before_owned
            )
        buoy_checked = ports.vision.has_floater_green_check(buoy_after.frame_bgr, tx, ty)
        buoy_mad = compute_local_patch_mad(
            after_frame.frame_bgr, buoy_after.frame_bgr, bx, by
        )
        if buoy_checked or buoy_mad >= FLOATER_CHANGE_MAD_THRESHOLD:
            ev = ActionEvidence(
                kind="floater_buoy_salvaged",
                summary=f"buoy=({tx:.1f},{ty:.1f}), btn=({bx:.1f},{by:.1f}), green_check={buoy_checked}, mad={buoy_mad:.2f}",
                before={"cx": round(tx, 1), "cy": round(ty, 1)},
                after={
                    "btn": [round(bx, 1), round(by, 1)],
                    "greenCheck": buoy_checked,
                    "patchMad": round(buoy_mad, 2),
                },
                delta=1,
                verified=True,
                frame_id=buoy_after.frame_id,
            )
            return (True, "buoy", ev, buoy_after, before_owned)
        return (False, "buoy_no_change", None, buoy_after, before_owned)

    green_checked = ports.vision.has_floater_green_check(after_frame.frame_bgr, tx, ty)
    patch_mad = compute_local_patch_mad(
        before_frame.frame_bgr, after_frame.frame_bgr, tx, ty
    )
    after_owned = click_cfg.sample_owned_fn(ctx, after_frame)
    stock_deltas = {
        mat: after_owned[mat] - before_owned[mat]
        for mat in after_owned
        if mat in before_owned and after_owned[mat] > before_owned[mat]
    }
    if green_checked or patch_mad >= FLOATER_CHANGE_MAD_THRESHOLD or bool(stock_deltas):
        new_owned = dict(before_owned)
        if stock_deltas:
            new_owned = dict(after_owned)
            if ctx.ledger is not None:
                for mat_name, qty_after in after_owned.items():
                    if mat_name in stock_deltas:
                        ctx.observe_live_stock(mat_name, qty_after)
        ev = ActionEvidence(
            kind="floater_collected",
            summary=(
                f"pt=({tx:.1f},{ty:.1f}), green_check={green_checked}, "
                f"patch_mad={patch_mad:.2f}, stock_deltas={stock_deltas}"
            ),
            before={"cx": round(tx, 1), "cy": round(ty, 1)},
            after={
                "greenCheck": green_checked,
                "patchMad": round(patch_mad, 2),
                "stockDeltas": stock_deltas,
            },
            delta=sum(stock_deltas.values()) if stock_deltas else 1,
            verified=True,
            frame_id=after_frame.frame_id,
        )
        return (True, "normal", ev, after_frame, new_owned)

    return (False, "no_change", None, after_frame, before_owned)


def _execute_patrol_drag_step(
    ctx: TaskExecutionContext,
    prev_frame: CapturedFrame,
    drag_vec: tuple[float, float, float, float],
    outcome: SeaPatrolOutcome,
    *,
    label: str,
    live_mode: bool,
    settle_s: float,
    base_settle: float,
    stream_timeout_s: float,
    prev2_frame: CapturedFrame | None = None,
    rejected_memory: RejectedNonFloaterMemory | None = None,
) -> tuple[bool, CapturedFrame | None, bool]:
    """执行单步安全平移、截一帧并确保回到干净 HUD，返回 `(ok, nxt_frame, is_stationary)`。"""
    ports = require_ports(ctx)
    x1, y1, x2, y2 = drag_vec
    safe_drag(
        ctx,
        x1,
        y1,
        x2,
        y2,
        label=label,
        duration_s=PATROL_DRAG_DURATION_S if live_mode else 0.0,
        steps=PATROL_DRAG_STEPS if live_mode else 2,
        settle_s=settle_s if live_mode else 0.0,
    )
    outcome.camera_moved = True

    nxt_frame = grab_stable_frame(
        ctx, prefer_stream=False, stream_timeout_s=stream_timeout_s
    )
    if nxt_frame is None:
        outcome.aborted_reason = "frame_capture_lost"
        return (False, None, True)

    if not is_clean_hud_frame(ctx, nxt_frame):
        ok_retreat, nxt_frame = safe_retreat_to_clean_hud(
            ctx, nxt_frame, settle_s=base_settle
        )
        if not ok_retreat:
            outcome.aborted_reason = "hud_retreat_failed"
            return (False, nxt_frame, True)

    outcome.frames_processed += 1
    stationary, _zm_mad, _corr = is_playfield_stationary(
        prev_frame.frame_bgr, nxt_frame.frame_bgr
    )
    if not stationary and prev2_frame is not None:
        stationary_2, _zm2, _c2 = is_playfield_stationary(
            prev2_frame.frame_bgr, nxt_frame.frame_bgr
        )
        stationary = stationary_2
    if not stationary:
        if rejected_memory is not None:
            rejected_memory.record_pan(x2 - x1, y2 - y1)
        reset_cd = getattr(ports.vision, "reset_floater_cooldown", None)
        if callable(reset_cd):
            reset_cd()
    return (True, nxt_frame, stationary)


def _restore_micro_pan_offset(
    ctx: TaskExecutionContext,
    cur_frame: CapturedFrame,
    net_micro_dx: float,
    net_micro_dy: float,
    outcome: SeaPatrolOutcome,
    *,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: RejectedNonFloaterMemory | None = None,
) -> CapturedFrame:
    """微平移避黑名单清空目标后，按单轴正交分步反向回正，保证 S 型巡航行轨不偏移漏扫。"""
    rem_dx = -float(net_micro_dx)
    rem_dy = -float(net_micro_dy)
    frame = cur_frame
    for step_idx in range(MAX_MICRO_PANS_PER_VIEWPORT * 2):
        need_y = abs(rem_dy) >= MICRO_PAN_MIN_SHIFT_PX
        need_x = abs(rem_dx) >= MICRO_PAN_MIN_SHIFT_PX
        if not need_y and not need_x:
            break
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            outcome.preempted = True
            return frame
        restore_axis = "y" if need_y else "x"
        drag_vec = (
            build_safe_drag_for_delta(0.0, rem_dy)
            if restore_axis == "y"
            else build_safe_drag_for_delta(rem_dx, 0.0)
        )
        if drag_vec is None:
            if restore_axis == "y":
                rem_dy = 0.0
            else:
                rem_dx = 0.0
            continue
        ok, nxt_frame, restore_stationary = _execute_patrol_drag_step(
            ctx,
            frame,
            drag_vec,
            outcome,
            label=f"floater:micro_pan_restore_{restore_axis}_{step_idx}",
            live_mode=live_mode,
            settle_s=PATROL_PAN_SETTLE_S,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        if not ok or nxt_frame is None:
            return frame
        frame = nxt_frame
        if restore_stationary:
            if restore_axis == "y":
                rem_dy = 0.0
            else:
                rem_dx = 0.0
            continue
        rem_dx -= drag_vec[2] - drag_vec[0]
        rem_dy -= drag_vec[3] - drag_vec[1]
    return frame


def _scan_and_salvage_viewport(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    before_owned: dict[str, int],
    allow_micro_pan: bool,
    click_cfg: PatrolClickConfig,
    restore_micro_pan: bool = True,
    rejected_memory: RejectedNonFloaterMemory | None = None,
) -> tuple[CapturedFrame, dict[str, int]]:
    """在当前停靠视口内清空全部可打捞海面漂浮物与白杆浮标（含单轴微平移避黑名单、回正与跨行非漂浮物去重）。"""
    ports = require_ports(ctx)
    live_mode = is_live_clock(ctx)
    base_settle = max(0.35, post_click_settle_s(ctx)) if live_mode else 0.0
    cur_frame = frame
    cur_owned = before_owned
    attempted_pts: list[tuple[float, float]] = []
    micro_pans_used = 0
    net_micro_dx = 0.0
    net_micro_dy = 0.0

    for _round_idx in range(MAX_TARGETS_PER_VIEWPORT):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            outcome.preempted = True
            return cur_frame, cur_owned

        detections = ports.vision.detect_floaters(
            cur_frame.frame_bgr,
            anchor="full_sea",
            apply_cooldown=True,
            include_forbidden_candidates=allow_micro_pan,
        )
        fresh = [
            d
            for d in detections
            if not any(
                (float(d.cx) - px) ** 2 + (float(d.cy) - py) ** 2 <= 42.0**2
                for px, py in attempted_pts
            )
            and not (
                rejected_memory is not None
                and rejected_memory.matches(cur_frame.frame_bgr, d)
            )
        ]
        if not fresh:
            break
        outcome.floaters_detected += len(fresh)

        direct_target = next(
            (
                d
                for d in fresh
                if not needs_micro_pan_for_target(
                    float(d.cx), float(d.cy), forbidden_zone=d.forbidden_zone
                )
            ),
            None,
        )
        if direct_target is None:
            if not allow_micro_pan or micro_pans_used >= MAX_MICRO_PANS_PER_VIEWPORT:
                fallback_safe = next(
                    (
                        d
                        for d in fresh
                        if d.forbidden_zone is None
                        and check_forbidden_click(float(d.cx), float(d.cy)) is None
                    ),
                    None,
                )
                if fallback_safe is None:
                    break
                direct_target = fallback_safe
            else:
                cand = fresh[0]
                drag_vec = compute_micro_pan_drag(float(cand.cx), float(cand.cy))
                if drag_vec is None:
                    if (
                        cand.forbidden_zone is None
                        and check_forbidden_click(float(cand.cx), float(cand.cy)) is None
                    ):
                        direct_target = cand
                    else:
                        attempted_pts.append((float(cand.cx), float(cand.cy)))
                        continue
                else:
                    micro_pans_used += 1
                    ok_pan, panned_frame, pan_stationary = _execute_patrol_drag_step(
                        ctx,
                        cur_frame,
                        drag_vec,
                        outcome,
                        label="floater:micro_pan_to_safe_center",
                        live_mode=live_mode,
                        settle_s=PATROL_PAN_SETTLE_S,
                        base_settle=base_settle,
                        stream_timeout_s=click_cfg.stream_timeout_s,
                        rejected_memory=rejected_memory,
                    )
                    if not ok_pan or panned_frame is None:
                        return cur_frame, cur_owned
                    cur_frame = panned_frame
                    if pan_stationary:
                        if (
                            cand.forbidden_zone is None
                            and check_forbidden_click(float(cand.cx), float(cand.cy)) is None
                        ):
                            direct_target = cand
                        else:
                            attempted_pts.append((float(cand.cx), float(cand.cy)))
                            continue
                    else:
                        net_micro_dx += drag_vec[2] - drag_vec[0]
                        net_micro_dy += drag_vec[3] - drag_vec[1]
                        attempted_pts.clear()
                        continue

        attempted_pts.append((float(direct_target.cx), float(direct_target.cy)))
        pre_click_frame = cur_frame
        ok, kind, ev, next_frame, cur_owned = attempt_single_target_click(
            ctx,
            cur_frame,
            direct_target,
            before_owned=cur_owned,
            click_cfg=click_cfg,
        )
        cur_frame = next_frame
        _record_click_outcome(outcome, ok=ok, kind=kind, ev=ev)

        if rejected_memory is not None and kind in (
            "dismissed_seabeast",
            "dismissed_red_back_panel",
            "dismissed_unknown",
            "paid_hazard_aborted",
        ):
            rej_radius = (
                REJECT_WORLD_RADIUS_SEABEAST_PX
                if kind == "dismissed_seabeast"
                else (
                    REJECT_WORLD_RADIUS_PANEL_PX
                    if kind == "dismissed_red_back_panel"
                    else REJECT_WORLD_RADIUS_DEFAULT_PX
                )
            )
            rejected_memory.record_rejected(
                pre_click_frame.frame_bgr, direct_target, radius_px=rej_radius
            )

        if not is_clean_hud_frame(ctx, cur_frame):
            ok_retreat, cur_frame = safe_retreat_to_clean_hud(
                ctx, cur_frame, settle_s=base_settle
            )
            if not ok_retreat:
                outcome.aborted_reason = "hud_retreat_failed"
                return cur_frame, cur_owned

        if ctx.should_preempt():
            outcome.preempted = True
            return cur_frame, cur_owned

    if (
        restore_micro_pan
        and not outcome.preempted
        and not outcome.aborted_reason
        and (
            abs(net_micro_dx) >= MICRO_PAN_MIN_SHIFT_PX
            or abs(net_micro_dy) >= MICRO_PAN_MIN_SHIFT_PX
        )
    ):
        cur_frame = _restore_micro_pan_offset(
            ctx,
            cur_frame,
            net_micro_dx,
            net_micro_dy,
            outcome,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=click_cfg.stream_timeout_s,
            rejected_memory=rejected_memory,
        )

    return cur_frame, cur_owned


def _home_to_top_left_corner(
    ctx: TaskExecutionContext,
    anchor_frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: RejectedNonFloaterMemory | None = None,
) -> CapturedFrame | None:
    """Phase 1：从装备厂锚点快速归位至基地大地图西北角（左上角：先抵北墙，再抵西墙）。"""
    cur_frame = anchor_frame
    for leg_name, drag_vec in (
        ("home_north", PATROL_HOME_NORTH_DRAG),
        ("home_west", PATROL_HOME_WEST_DRAG),
    ):
        stale_edge_steps = 0
        prev2_frame: CapturedFrame | None = None
        for step_idx in range(PATROL_HOME_MAX_STEPS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame
            ok, nxt_frame, stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                drag_vec,
                outcome,
                label=f"floater:patrol_{leg_name}_{step_idx}",
                live_mode=live_mode,
                settle_s=PATROL_HOME_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=prev2_frame,
                rejected_memory=rejected_memory,
            )
            if not ok or nxt_frame is None:
                return None
            prev2_frame = cur_frame
            cur_frame = nxt_frame
            if stationary:
                stale_edge_steps += 1
                if stale_edge_steps >= PATROL_EDGE_CONFIRM_STEPS:
                    break
            else:
                stale_edge_steps = 0
    return cur_frame


def _run_serpentine_full_map_sweep(
    ctx: TaskExecutionContext,
    nw_frame: CapturedFrame,
    outcome: SeaPatrolOutcome,
    *,
    before_owned: dict[str, int],
    click_cfg: PatrolClickConfig,
    live_mode: bool,
    base_settle: float,
    stream_timeout_s: float,
    rejected_memory: RejectedNonFloaterMemory | None = None,
) -> tuple[CapturedFrame, dict[str, int]]:
    """Phase 2：自左上角（西北角）出发执行小步幅 S 型往复行全图覆盖，直至确认抵达南边墙。"""
    cur_frame = nw_frame
    cur_owned = before_owned

    outcome.viewports_visited += 1
    cur_frame, cur_owned = _scan_and_salvage_viewport(
        ctx,
        cur_frame,
        outcome,
        before_owned=cur_owned,
        allow_micro_pan=True,
        click_cfg=click_cfg,
        rejected_memory=rejected_memory,
    )
    if outcome.preempted or outcome.aborted_reason:
        return cur_frame, cur_owned

    going_right = True
    for row_idx in range(PATROL_MAX_ROWS):
        outcome.rows_swept += 1
        row_drag = PATROL_DRAG_RIGHT if going_right else PATROL_DRAG_LEFT
        dir_tag = "east" if going_right else "west"
        stale_edge_steps = 0
        prev2_frame: CapturedFrame | None = None

        for col_idx in range(PATROL_MAX_COLS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame, cur_owned

            ok, nxt_frame, stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                row_drag,
                outcome,
                label=f"floater:patrol_r{row_idx}_{dir_tag}_{col_idx}",
                live_mode=live_mode,
                settle_s=PATROL_PAN_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=prev2_frame,
                rejected_memory=rejected_memory,
            )
            if not ok or nxt_frame is None:
                return cur_frame, cur_owned

            prev2_frame = cur_frame
            if stationary:
                stale_edge_steps += 1
                if stale_edge_steps >= PATROL_EDGE_CONFIRM_STEPS:
                    cur_frame = nxt_frame
                    break
            else:
                stale_edge_steps = 0
                outcome.viewports_visited += 1

            cur_frame, cur_owned = _scan_and_salvage_viewport(
                ctx,
                nxt_frame,
                outcome,
                before_owned=cur_owned,
                allow_micro_pan=True,
                click_cfg=click_cfg,
                rejected_memory=rejected_memory,
            )
            if outcome.preempted or outcome.aborted_reason:
                return cur_frame, cur_owned

        moved_down = False
        down_prev2: CapturedFrame | None = None
        for down_try in range(PATROL_EDGE_CONFIRM_STEPS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                outcome.preempted = True
                return cur_frame, cur_owned

            ok_down, down_frame, down_stationary = _execute_patrol_drag_step(
                ctx,
                cur_frame,
                PATROL_DRAG_DOWN,
                outcome,
                label=f"floater:patrol_r{row_idx}_down_{down_try}",
                live_mode=live_mode,
                settle_s=PATROL_PAN_SETTLE_S,
                base_settle=base_settle,
                stream_timeout_s=stream_timeout_s,
                prev2_frame=down_prev2,
                rejected_memory=rejected_memory,
            )
            if not ok_down or down_frame is None:
                return cur_frame, cur_owned
            down_prev2 = cur_frame
            cur_frame = down_frame
            if not down_stationary:
                moved_down = True
                break

        if not moved_down:
            break

        going_right = not going_right
        outcome.viewports_visited += 1
        cur_frame, cur_owned = _scan_and_salvage_viewport(
            ctx,
            cur_frame,
            outcome,
            before_owned=cur_owned,
            allow_micro_pan=True,
            click_cfg=click_cfg,
            rejected_memory=rejected_memory,
        )
        if outcome.preempted or outcome.aborted_reason:
            return cur_frame, cur_owned

    return cur_frame, cur_owned


def run_sea_patrol_salvage(
    ctx: TaskExecutionContext,
    *,
    before_owned: dict[str, int],
    sample_owned_fn: Callable[[TaskExecutionContext, CapturedFrame | None], dict[str, int]],
    stream_fps: float = 6.0,
    stream_timeout_s: float = 0.5,
    click_settle_s: float = 0.05,
) -> SeaPatrolOutcome:
    """执行基地海面漂浮物巡航打捞（真机走零缩放左上到右下 S 型全覆盖；离线静态夹具保持流式短扫兼容）。"""
    ports = require_ports(ctx)
    outcome = SeaPatrolOutcome()
    pan_enabled = supports_pan_patrol(ctx)
    live_mode = is_live_clock(ctx)
    effective_click_settle = FLOATER_CLICK_POST_SETTLE_S if live_mode else click_settle_s
    cur_owned = dict(before_owned)

    ports.window.start_stream(fps=stream_fps)
    try:
        if not pan_enabled:
            stream_cfg = PatrolClickConfig(
                sample_owned_fn=sample_owned_fn,
                prefer_stream=True,
                stream_timeout_s=stream_timeout_s,
                click_settle_s=effective_click_settle,
            )
            max_frames = _floater_scan_frames(ctx)
            for frame_idx in range(max_frames):
                raise_if_interrupted(ctx)
                if frame_idx > 0 and ctx.should_preempt():
                    outcome.preempted = True
                    break
                frame = grab_stable_frame(
                    ctx, prefer_stream=True, stream_timeout_s=stream_timeout_s
                )
                if frame is None:
                    break
                outcome.frames_processed += 1
                outcome.viewports_visited = 1
                detections = ports.vision.detect_floaters(
                    frame.frame_bgr,
                    anchor="full_sea",
                    apply_cooldown=True,
                    include_forbidden_candidates=False,
                )
                outcome.floaters_detected += len(detections)
                for det in detections:
                    raise_if_interrupted(ctx)
                    if check_forbidden_click(det.cx, det.cy) is not None:
                        continue
                    ok, kind, ev, _after, cur_owned = attempt_single_target_click(
                        ctx,
                        frame,
                        det,
                        before_owned=cur_owned,
                        click_cfg=stream_cfg,
                    )
                    _record_click_outcome(outcome, ok=ok, kind=kind, ev=ev)
                    if ctx.should_preempt():
                        outcome.preempted = True
                        break
                if outcome.preempted:
                    break
            return outcome

        patrol_cfg = PatrolClickConfig(
            sample_owned_fn=sample_owned_fn,
            prefer_stream=False,
            stream_timeout_s=stream_timeout_s,
            click_settle_s=effective_click_settle,
        )
        base_settle = max(0.35, post_click_settle_s(ctx)) if live_mode else 0.0
        reset_stage1_equip_camera(
            ctx,
            click_fn=safe_click,
            base_settle=base_settle,
        )
        outcome.camera_moved = True

        anchor_frame = grab_stable_frame(
            ctx, prefer_stream=False, stream_timeout_s=stream_timeout_s
        )
        if anchor_frame is None:
            outcome.aborted_reason = "frame_capture_lost"
            return outcome
        outcome.frames_processed += 1

        rejected_memory = RejectedNonFloaterMemory(
            drag_gain=EST_LIVE_DRAG_GAIN if live_mode else 1.0
        )
        nw_frame = _home_to_top_left_corner(
            ctx,
            anchor_frame,
            outcome,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        if nw_frame is None or outcome.preempted or outcome.aborted_reason:
            return outcome

        _run_serpentine_full_map_sweep(
            ctx,
            nw_frame,
            outcome,
            before_owned=cur_owned,
            click_cfg=patrol_cfg,
            live_mode=live_mode,
            base_settle=base_settle,
            stream_timeout_s=stream_timeout_s,
            rejected_memory=rejected_memory,
        )
        return outcome
    finally:
        ports.window.stop_stream()
        if outcome.camera_moved:
            invalidate_stage1_camera_reset(ctx)


__all__ = [
    "DEFAULT_FLOATER_SCAN_FRAMES",
    "FLOATER_SCAN_FRAMES_PARAM",
    "attempt_single_target_click",
    "run_sea_patrol_salvage",
]
