"""联盟情报（`world.radar`）底层安全交互、遮罩清场、返回海图、弹窗等船与冷却落盘（L3）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.world_fleet.fleet_service import (
    PrecheckVerdict,
    WorldFleetService,
)
from backend.engine.shared.world_fleet.fleet_solver import DispatchMission, FleetState
from backend.engine.shared.world_fleet.fleet_state import WorldFleetStatus
from backend.engine.shared.world_fleet.layout import RADAR_SHORTCUT_PT
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.modules.world.radar.state import (
    MAX_REWARD_DISMISS_CLICKS,
    RADAR_OPEN_SETTLE_MIN_S,
)
from backend.engine.modules.world.radar.vision import (
    RADAR_REWARD_DISMISS_PT,
    RadarEventType,
    is_reward_overlay,
)
from backend.engine.modules.world.radar.wait import (
    IN_MAP_POLL_INTERVAL_S,
    POPUP_MAX_WAIT_ROUNDS,
    POPUP_NO_TIMER_SAME_SIG_LIMIT,
    RADAR_NEXT_REFRESH_CFG_SIG_KEY,
    RADAR_NEXT_REFRESH_COOLDOWN_KEY,
    MarchTimerTracker,
    classify_dispatch_skip,
    fleet_bar_signature,
    plan_world_popup_wait,
)
from backend.engine.safety_runtime import (
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
    FaultCode,
)
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click_pt,
    sleep_interruptible,
    sync_runtime_state_to_ctx,
)
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import RADAR_BOTTOM_CARD_COLLAPSE_PT


# ---------------------------------------------------------------------------
# 1. 海图安全点击、遮罩分类/熔断与返回全屏海图
# ---------------------------------------------------------------------------


def click_radar_with_proof(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    pt: tuple[float, float],
    *,
    label: str,
) -> bool:
    ports = require_ports(ctx)
    world_safety = getattr(ports.vision, "world_safety", None)
    issuer = getattr(world_safety, "issue_radar_fullscreen_map_proof", None)
    clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    if not callable(issuer) or not callable(clicker):
        return False
    proof = issuer(
        frame.frame_bgr, frame_id=frame.frame_id, target=(float(pt[0]), float(pt[1]))
    )
    if proof is None:
        return False
    raise_if_interrupted(ctx)
    clicker(proof, label=label)
    sleep_interruptible(
        ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
    )
    return True


def classify_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> Any:
    world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
    fn = getattr(world_safety, "classify_world_overlay", None)
    return fn(frame.frame_bgr, frame_id=frame.frame_id) if callable(fn) else None


def detect_hazards(ctx: TaskExecutionContext, frame: CapturedFrame) -> tuple[Any, ...]:
    world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
    fn = getattr(world_safety, "detect_layer_a_hazards", None)
    if not callable(fn):
        return ()
    try:
        return tuple(fn(frame.frame_bgr, frame_id=frame.frame_id))
    except RuntimeError:
        return ()


def verify_radar(ctx: TaskExecutionContext, frame: CapturedFrame) -> Any:
    world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
    fn = getattr(world_safety, "verify_radar_fullscreen_map", None)
    return fn(frame.frame_bgr, frame_id=frame.frame_id) if callable(fn) else None


async def trip_paid_hazard_breaker(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    detail: str,
) -> None:
    reason = f"联盟情报命中高危付费子卡（{detail}），绝不盲点退出，触发安全熔断"
    if ctx.safety is not None:
        breaker = await ctx.safety.trigger_circuit_breaker(
            fault_code=FaultCode.PAID_HAZARD_SUBCARD,
            reason=reason,
            stage="world.radar:paid_hazard",
            frame_bgr=frame.frame_bgr,
        )
        raise CircuitBreakerTrippedError(breaker, reason)
    raise CircuitBreakerTrippedError(
        CircuitBreakerReport(
            fault_code=FaultCode.PAID_HAZARD_SUBCARD,
            reason=reason,
            stage="world.radar:paid_hazard",
            snapshot_path=None,
            tripped_at_ms=ctx.now_ms(),
            notified=False,
        ),
        reason,
    )


def save_unknown_title_evidence(
    ctx: TaskExecutionContext, frame: CapturedFrame, title: str
) -> str | None:
    _ = title
    if ctx.safety is None or getattr(ctx.safety, "snapshot_store", None) is None:
        return None
    try:
        saved = ctx.safety.snapshot_store.save_snapshot(
            ctx.account_id,
            frame.frame_bgr,
            fault_code="radar_unknown_title",
            stage="world_radar",
            now_ms=ctx.now_ms(),
        )
        return str(saved.file_path) if saved is not None else None
    except Exception:
        return None


def collapse_bottom_card(ctx: TaskExecutionContext) -> CapturedFrame:
    safe_click_pt(
        ctx,
        RADAR_BOTTOM_CARD_COLLAPSE_PT,
        label="world_radar:collapse_bottom_card",
        settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
    )
    return capture_frame(ctx)


def dismiss_reward_overlay(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    label: str = "world_radar:dismiss_reward_overlay",
) -> CapturedFrame:
    """有界关闭「恭喜获得」全屏奖励遮罩（兼容多段动画需多次点空白收罩与含钻石奖励卡场景，绝不越界点击付费区）。"""
    cur = frame
    dx, dy = RADAR_REWARD_DISMISS_PT
    for _ in range(MAX_REWARD_DISMISS_CLICKS):
        raise_if_interrupted(ctx)
        overlay = classify_overlay(ctx, cur)
        if overlay is not None and overlay.kind == "paid_hazard_subcard":
            return cur
        hazards = detect_hazards(ctx, cur)
        if any(h.contains(dx, dy) for h in hazards):
            return cur
        if hazards and not is_reward_overlay(ctx, cur):
            return cur
        safe_click_pt(
            ctx,
            RADAR_REWARD_DISMISS_PT,
            label=label,
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )
        cur = capture_frame(ctx)
        if is_clean_hud_frame(ctx, cur):
            return cur
        v_radar = verify_radar(ctx, cur)
        if v_radar is not None and v_radar.verified:
            return cur
        if is_reward_overlay(ctx, cur):
            continue
        if v_radar is not None and not v_radar.verified:
            continue
        return cur
    return cur


def return_to_radar_map(
    ctx: TaskExecutionContext,
    navigator: WorldNavigator,
    *,
    initial_frame: CapturedFrame | None = None,
) -> CapturedFrame | None:
    """从大地图目标弹窗 / 世界大地图安全返回全屏海图；若遇高危付费子卡立即返回 None 交外层熔断。"""
    base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
    reopen_settle = (
        max(base_settle, RADAR_OPEN_SETTLE_MIN_S) if base_settle > 0.0 else 0.0
    )
    seed = initial_frame
    for _ in range(6):
        if seed is not None:
            frame = seed
            seed = None
        else:
            frame = capture_frame(ctx)
        radar = verify_radar(ctx, frame)
        if radar is not None and radar.verified:
            if radar.bottom_card_open:
                safe_click_pt(
                    ctx,
                    RADAR_BOTTOM_CARD_COLLAPSE_PT,
                    label="world_radar:collapse_bottom_card",
                    settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                )
                continue
            return frame
        overlay = classify_overlay(ctx, frame)
        if overlay is not None:
            if overlay.kind == "paid_hazard_subcard" or overlay.dismiss_pt is None:
                return None
            safe_click_pt(
                ctx,
                overlay.dismiss_pt,
                label=f"world_radar:dismiss_{overlay.kind}",
                settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
            )
            continue
        if navigator.is_world_map(ctx, frame) or is_clean_hud_frame(ctx, frame):
            safe_click_pt(
                ctx,
                RADAR_SHORTCUT_PT,
                label="world_radar:reopen_radar_shortcut",
                settle_s=reopen_settle,
            )
            continue
        if base_settle > 0.0:
            sleep_interruptible(ctx, base_settle)
            continue
        break
    final = capture_frame(ctx)
    radar = verify_radar(ctx, final)
    return final if (radar is not None and radar.verified) else None


# ---------------------------------------------------------------------------
# 2. 大地图目标弹窗原地等船倒计时 I/O 与周期刷新冷却持久化
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PopupWaitResult:
    """大地图目标弹窗原地等舰队倒计时的结构化结论。"""

    popup_frame: CapturedFrame
    world_status: WorldFleetStatus
    verdict: PrecheckVerdict
    remaining_wait_budget_s: float
    latest_gasoline: int | None
    timer_progressed: bool = False
    exhausted: bool = False
    frozen: bool = False
    left_world_map: bool = False
    preempted: bool = False
    waited_any: bool = False


async def wait_for_fleet_on_popup(
    ctx: TaskExecutionContext,
    *,
    fleet_service: WorldFleetService,
    popup_frame: CapturedFrame,
    world_status: WorldFleetStatus,
    mission: DispatchMission,
    eff_type: RadarEventType,
    timer_tracker: MarchTimerTracker,
    remaining_wait_budget_s: float,
    latest_gasoline: int | None,
    classify_overlay_fn: Callable[
        [TaskExecutionContext, CapturedFrame], object | None
    ] = classify_overlay,
    on_paid_hazard: Callable[
        [TaskExecutionContext, CapturedFrame, str], Awaitable[None]
    ] = trip_paid_hazard_breaker,
) -> PopupWaitResult:
    """留在世界大地图目标弹窗原地等最早舰队倒计时结束再看有没有船。"""
    cur_frame = popup_frame
    cur_ws = world_status
    verdict = fleet_service.precheck(ctx, mission, cur_ws)
    budget = remaining_wait_budget_s
    cur_gas = latest_gasoline
    progressed_any = False
    waited_any = False
    no_timer_same_sig_streak = 0

    for _ in range(POPUP_MAX_WAIT_ROUNDS):
        popup_plan = plan_world_popup_wait(cur_ws, remaining_wait_budget_s=budget)
        if not popup_plan.should_wait:
            return PopupWaitResult(
                popup_frame=cur_frame,
                world_status=cur_ws,
                verdict=verdict,
                remaining_wait_budget_s=budget,
                latest_gasoline=cur_gas,
                timer_progressed=progressed_any,
                exhausted=True,
                waited_any=waited_any,
            )

        prev_sig = fleet_bar_signature(cur_ws)
        waited_s = 0.0
        while waited_s < popup_plan.wait_seconds and budget > 0.0:
            slice_s = min(
                IN_MAP_POLL_INTERVAL_S, popup_plan.wait_seconds - waited_s, budget
            )
            if slice_s <= 0.0:
                break
            slice_start_ms = ctx.now_ms()
            sleep_interruptible(ctx, slice_s)
            elapsed_s = max(slice_s, (ctx.now_ms() - slice_start_ms) / 1000.0)
            waited_s += elapsed_s
            budget = max(0.0, budget - elapsed_s)
            waited_any = True
            if ctx.should_preempt():
                return PopupWaitResult(
                    popup_frame=cur_frame,
                    world_status=cur_ws,
                    verdict=verdict,
                    remaining_wait_budget_s=budget,
                    latest_gasoline=cur_gas,
                    timer_progressed=progressed_any,
                    preempted=True,
                    waited_any=waited_any,
                )

        recheck_start_ms = ctx.now_ms()
        cur_frame = capture_frame(ctx)
        ov = classify_overlay_fn(ctx, cur_frame)
        if ov is not None and getattr(ov, "kind", None) == "paid_hazard_subcard":
            await on_paid_hazard(
                ctx, cur_frame, str(getattr(ov, "detail", None) or "购买💎")
            )
        new_ws = fleet_service.read_world_status(ctx, cur_frame)
        budget = max(0.0, budget - max(0.0, (ctx.now_ms() - recheck_start_ms) / 1000.0))
        if new_ws is None:
            return PopupWaitResult(
                popup_frame=cur_frame,
                world_status=cur_ws,
                verdict=verdict,
                remaining_wait_budget_s=budget,
                latest_gasoline=cur_gas,
                timer_progressed=progressed_any,
                exhausted=True,
                left_world_map=True,
                waited_any=waited_any,
            )

        cur_ws = new_ws
        if cur_ws.coarse_gasoline is not None:
            cur_gas = cur_ws.coarse_gasoline
        if timer_tracker.record_world_status(cur_ws, ctx.now_ms()):
            progressed_any = True
        verdict = fleet_service.precheck(ctx, mission, cur_ws)
        if verdict.proceed:
            return PopupWaitResult(
                popup_frame=cur_frame,
                world_status=cur_ws,
                verdict=verdict,
                remaining_wait_budget_s=budget,
                latest_gasoline=cur_gas,
                timer_progressed=progressed_any,
                waited_any=waited_any,
            )

        has_marching_now = any(s.state is FleetState.MARCHING for s in cur_ws.slots)
        skip = classify_dispatch_skip(
            verdict.reason,
            eff_type=eff_type,
            has_marching_now=has_marching_now,
            latest_gasoline=cur_gas,
            petrol_per_fleet=fleet_service.petrol_per_fleet,
        )
        if skip.gasoline_exhausted or not (
            skip.no_idle_fleets or skip.waiting_for_stronger_fleet
        ):
            return PopupWaitResult(
                popup_frame=cur_frame,
                world_status=cur_ws,
                verdict=verdict,
                remaining_wait_budget_s=budget,
                latest_gasoline=cur_gas,
                timer_progressed=progressed_any,
                waited_any=waited_any,
            )

        if fleet_bar_signature(cur_ws) == prev_sig:
            if popup_plan.reason == "marching_no_timer":
                no_timer_same_sig_streak += 1
                if no_timer_same_sig_streak < POPUP_NO_TIMER_SAME_SIG_LIMIT:
                    continue
            return PopupWaitResult(
                popup_frame=cur_frame,
                world_status=cur_ws,
                verdict=verdict,
                remaining_wait_budget_s=budget,
                latest_gasoline=cur_gas,
                timer_progressed=progressed_any,
                exhausted=True,
                frozen=True,
                waited_any=waited_any,
            )
        no_timer_same_sig_streak = 0

    return PopupWaitResult(
        popup_frame=cur_frame,
        world_status=cur_ws,
        verdict=verdict,
        remaining_wait_budget_s=budget,
        latest_gasoline=cur_gas,
        timer_progressed=progressed_any,
        exhausted=True,
        waited_any=waited_any,
    )


def _apply_radar_cooldown_entries(
    target: dict[str, int],
    *,
    due_key: str,
    sig_key: str,
    next_due_at_ms: int | None,
    cfg_sig: int | None,
) -> None:
    if next_due_at_ms is None:
        target.pop(due_key, None)
        target.pop(sig_key, None)
        return
    target[due_key] = int(next_due_at_ms)
    if cfg_sig is not None:
        target[sig_key] = int(cfg_sig)
    else:
        target.pop(sig_key, None)


async def persist_radar_refresh_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int | None,
    cfg_sig: int | None = None,
) -> None:
    """持久化写入或清理联盟情报周期刷新冷却时间戳与配置指纹（写入 `cooldowns_json` 并同步上下文）。"""
    clean_mod = str(module_id or "world.radar").strip()
    due_ns = f"{clean_mod}:{RADAR_NEXT_REFRESH_COOLDOWN_KEY}"
    sig_ns = f"{clean_mod}:{RADAR_NEXT_REFRESH_CFG_SIG_KEY}"

    cur_rt = dict(ctx.runtime_state or {})
    cur_flat = dict(cur_rt.get("cooldowns") or {})
    cur_mods = dict(cur_rt.get("moduleCooldowns") or {})
    cur_mod_map = dict(cur_mods.get(clean_mod) or {})

    if next_due_at_ms is None:
        has_any = (
            due_ns in cur_flat
            or sig_ns in cur_flat
            or RADAR_NEXT_REFRESH_COOLDOWN_KEY in cur_mod_map
            or RADAR_NEXT_REFRESH_CFG_SIG_KEY in cur_mod_map
        )
        if not has_any:
            return
        patch: dict[str, int | None] = {
            RADAR_NEXT_REFRESH_COOLDOWN_KEY: None,
            RADAR_NEXT_REFRESH_CFG_SIG_KEY: None,
        }
    else:
        patch = {
            RADAR_NEXT_REFRESH_COOLDOWN_KEY: int(next_due_at_ms),
            RADAR_NEXT_REFRESH_CFG_SIG_KEY: (
                int(cfg_sig) if cfg_sig is not None else None
            ),
        }

    _apply_radar_cooldown_entries(
        cur_flat,
        due_key=due_ns,
        sig_key=sig_ns,
        next_due_at_ms=next_due_at_ms,
        cfg_sig=cfg_sig,
    )
    _apply_radar_cooldown_entries(
        cur_mod_map,
        due_key=RADAR_NEXT_REFRESH_COOLDOWN_KEY,
        sig_key=RADAR_NEXT_REFRESH_CFG_SIG_KEY,
        next_due_at_ms=next_due_at_ms,
        cfg_sig=cfg_sig,
    )

    cur_mods[clean_mod] = cur_mod_map
    cur_rt["cooldowns"] = cur_flat
    cur_rt["moduleCooldowns"] = cur_mods
    sync_runtime_state_to_ctx(ctx, cur_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(clean_mod, patch)
            if ctx.sink is None:
                rt_after = dict(ctx.runtime_state or {})
                flat_after = dict(rt_after.get("cooldowns") or {})
                _apply_radar_cooldown_entries(
                    flat_after,
                    due_key=due_ns,
                    sig_key=sig_ns,
                    next_due_at_ms=next_due_at_ms,
                    cfg_sig=cfg_sig,
                )
                rt_after["cooldowns"] = flat_after
                sync_runtime_state_to_ctx(ctx, rt_after)


__all__ = [
    "PopupWaitResult",
    "classify_overlay",
    "click_radar_with_proof",
    "collapse_bottom_card",
    "detect_hazards",
    "dismiss_reward_overlay",
    "persist_radar_refresh_cooldown",
    "return_to_radar_map",
    "save_unknown_title_evidence",
    "trip_paid_hazard_breaker",
    "verify_radar",
    "wait_for_fleet_on_popup",
]
