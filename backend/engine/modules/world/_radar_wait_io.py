"""联盟情报大地图目标弹窗原地等船倒计时 I/O 协调器（从 `radar.py` 拆离，遵循 CODING_STANDARDS 规则 3）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.world import _io
from backend.engine.modules.world.fleet_service import PrecheckVerdict, WorldFleetService
from backend.engine.modules.world.fleet_solver import DispatchMission, FleetState
from backend.engine.modules.world.fleet_state import WorldFleetStatus
from backend.engine.modules.world.radar_vision import RadarEventType
from backend.engine.modules.world.radar_wait import (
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
from backend.vision.ports import CapturedFrame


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
    classify_overlay: Callable[[TaskExecutionContext, CapturedFrame], object | None],
    on_paid_hazard: Callable[[TaskExecutionContext, CapturedFrame, str], Awaitable[None]],
) -> PopupWaitResult:
    """留在世界大地图目标弹窗原地等最早舰队倒计时结束再看有没有船。

    不变量：
    - 切片等待全程走 `_io.sleep_hard_interruptible`（50ms 人工退让）并每片检查 `ctx.should_preempt()`；
    - 每次复检先校验 `paid_hazard_subcard` 触发安全熔断；若意外离开世界大地图（`read_world_status is None`），
      置 `left_world_map=True` 交上层诚实降级（ADR-0014）；
    - 对无秒表交战态（`marching_no_timer`）容忍最多 2 轮同签名，避免 4~6s 战斗误判停摆；
      对读出明确秒表却等待前后全条纹丝不动的静态帧立判 `frozen=True` 防空转。
    """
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
            slice_s = min(IN_MAP_POLL_INTERVAL_S, popup_plan.wait_seconds - waited_s, budget)
            if slice_s <= 0.0:
                break
            slice_start_ms = ctx.now_ms()
            _io.sleep_hard_interruptible(ctx, slice_s)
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
        cur_frame = _io.capture(ctx)
        ov = classify_overlay(ctx, cur_frame)
        if ov is not None and getattr(ov, "kind", None) == "paid_hazard_subcard":
            await on_paid_hazard(ctx, cur_frame, str(getattr(ov, "detail", None) or "购买💎"))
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
        if skip.gasoline_exhausted or not (skip.no_idle_fleets or skip.waiting_for_stronger_fleet):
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
            RADAR_NEXT_REFRESH_CFG_SIG_KEY: int(cfg_sig) if cfg_sig is not None else None,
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
    ctx.runtime_state = cur_rt
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(cur_rt)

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
                ctx.runtime_state = rt_after
                if legacy is not None:
                    legacy.runtime_state = dict(rt_after)


__all__ = [
    "PopupWaitResult",
    "persist_radar_refresh_cooldown",
    "wait_for_fleet_on_popup",
]
