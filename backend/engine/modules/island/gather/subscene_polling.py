"""主动采集子场景自动模式检测、低频轮询循环与一站式结算执行（`island.gather.subscene_polling`）。

职责边界：
- 提供 250ms MAD 双帧齿轮旋转判别与防反关停自动模式开启（`compute_roi_mad`、`measure_auto_gear_mad`、`ensure_subscene_auto_enabled`）；
- 管理已验证自动场景持久化（`verifiedAutoGatherScenes`）与连续偶发失败计数门控；
- 提供共享低频轮询循环原语（`run_gather_poll_loop`）与一站式无任务壳执行器（`run_gather_subscene`）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island.gather.materials import (
    get_basic_material_statuses,
    refresh_basic_material_statuses_after_return,
)
from backend.engine.modules.island.gather.subscene_nav import (
    EntryVerifier,
    FullCheckCallback,
    GatherModuleDegradedError,
    GatherSubsceneNavSpec,
    PollEvaluator,
    click_with_tuning,
    exit_gather_subscene_to_clean_hud,
    navigate_to_gather_subscene,
)
from backend.engine.pipeline_types import BasicMaterialStatus, GatherSceneRun
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    require_ports,
    sleep_interruptible,
    sleep_preemptible,
    sync_runtime_state_to_ctx,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame

GATHER_AUTO_GEAR_ROI: tuple[int, int, int, int] = (730, 1455, 850, 1545)
GATHER_AUTO_TOGGLE_PT: tuple[float, float] = (792.0, 1495.0)
DEFAULT_GATHER_ENTRY_STABILIZE_S: float = 0.4
DEFAULT_GATHER_POLL_INTERVAL_S: float = 10.0
DEFAULT_GATHER_MAX_DWELL_S: float = 300.0
GATHER_VERIFY_HUD_ON_RETURN_PARAM: str = "island.gather.verify_hud_on_return"
GATHER_POLL_INTERVAL_S_PARAM: str = "island.gather.poll_interval_s"
GATHER_MAX_DWELL_S_PARAM: str = "island.gather.max_dwell_s"
GATHER_TRIGGER_RATIO_THRESHOLD_PARAM: str = "island.gather.trigger_ratio_threshold"
GATHER_GEAR_SAMPLE_INTERVAL_S: float = 0.25


def resolve_gather_poll_interval_s(ctx: Any) -> float:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(GATHER_POLL_INTERVAL_S_PARAM)
        if val is not None:
            return max(0.0, float(val))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None and hasattr(tuning, "gather_poll_interval_s"):
        return max(0.0, float(getattr(tuning, "gather_poll_interval_s")))
    if hasattr(ctx, "gather_poll_interval_s"):
        return max(0.0, float(getattr(ctx, "gather_poll_interval_s")))
    return DEFAULT_GATHER_POLL_INTERVAL_S


def resolve_gather_max_dwell_s(ctx: Any) -> float:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(GATHER_MAX_DWELL_S_PARAM)
        if val is not None:
            return max(0.0, float(val))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None and hasattr(tuning, "gather_max_dwell_s"):
        return max(0.0, float(getattr(tuning, "gather_max_dwell_s")))
    if hasattr(ctx, "gather_max_dwell_s"):
        return max(0.0, float(getattr(ctx, "gather_max_dwell_s")))
    return DEFAULT_GATHER_MAX_DWELL_S


def resolve_verify_hud_on_gather_return(ctx: Any) -> bool:
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        val = getter(GATHER_VERIFY_HUD_ON_RETURN_PARAM)
        if val is not None:
            return bool(val)
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None and hasattr(tuning, "verify_hud_on_gather_return"):
        return bool(getattr(tuning, "verify_hud_on_gather_return"))
    if hasattr(ctx, "verify_hud_on_gather_return"):
        return bool(getattr(ctx, "verify_hud_on_gather_return"))
    return True
GATHER_GEAR_SPIN_MAD_THRESHOLD: float = 3.0
GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES: int = 3
GATHER_AUTO_CONSECUTIVE_FAILURES_KEY: str = "island.gather:_auto_consecutive_failures"


@dataclass(frozen=True)
class AutoToggleOutcome:
    """第 0 秒 250 ms MAD 双帧齿轮旋转判别与单次开启结果。"""

    enabled: bool
    clicked: bool
    initial_mad: float
    recheck_mad: float | None = None
    immediate_stop_reason: str | None = None
    last_frame: CapturedFrame | None = None
    confirm_mad: float | None = None
    recovery_reclicked: bool = False
    click_count: int = 0


@dataclass(frozen=True)
class GatherPollLoopOutcome:
    """共享低频轮询循环的收敛结果。"""

    stop_reason: str
    polls_executed: int
    last_poll_frame: CapturedFrame
    last_poll_detail: str = ""


@dataclass(frozen=True)
class GatherSubsceneExecutionResult:
    """通用子场景完整执行结果（含进场、双帧自动判别、低频轮询、安全退出与零点击真实差额回写）。"""

    run: GatherSceneRun
    clean_hud_frame: CapturedFrame
    updated_statuses: dict[str, BasicMaterialStatus]
    real_gained: dict[str, int]
    auto_outcome: AutoToggleOutcome | None = None
    settlement_dismissed: bool = False


def compute_roi_mad(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    roi: tuple[int, int, int, int] = GATHER_AUTO_GEAR_ROI,
) -> float:
    """计算两帧基准 894×1674 画布指定 ROI 区域的平均绝对像素差（MAD）。"""
    roi_a = crop_ref(frame_a_bgr, *roi)
    roi_b = crop_ref(frame_b_bgr, *roi)
    if roi_a.size == 0 or roi_b.size == 0:
        return 0.0
    if roi_a.shape != roi_b.shape:
        return 255.0
    return float(np.mean(np.abs(roi_a.astype(np.int16) - roi_b.astype(np.int16))))


def measure_auto_gear_mad(
    ctx: CycleContext,
    *,
    first_frame: CapturedFrame | None = None,
    interval_s: float = GATHER_GEAR_SAMPLE_INTERVAL_S,
    roi: tuple[int, int, int, int] = GATHER_AUTO_GEAR_ROI,
) -> tuple[float, CapturedFrame, CapturedFrame]:
    """间隔 `interval_s`（默认 250 ms，可中断 50 ms 分片）双帧采样右下角齿轮区并计算 MAD。"""
    f1 = first_frame if first_frame is not None else capture_frame(ctx)
    sleep_interruptible(ctx, max(0.0, float(interval_s)))
    f2 = capture_frame(ctx)
    mad = compute_roi_mad(f1.frame_bgr, f2.frame_bgr, roi)
    return mad, f1, f2


def get_verified_auto_gather_scenes(
    ctx: TaskExecutionContext | CycleContext,
) -> set[str]:
    """读取当前角色已验证具备内置自动的子场景集合（优先读内存态，缺失键且有 store 时懒补水）。"""
    rt = getattr(ctx, "runtime_state", None)
    raw_scenes: Any = None
    has_key = isinstance(rt, Mapping) and "verifiedAutoGatherScenes" in rt
    if has_key:
        raw_scenes = rt.get("verifiedAutoGatherScenes")
    else:
        sink = getattr(ctx, "sink", None)
        store = getattr(sink, "store", None) if sink is not None else None
        if store is not None and hasattr(store, "get_real_engine_runtime_state"):
            loaded = store.get_real_engine_runtime_state(ctx.account_id)
            raw_scenes = loaded.get("verifiedAutoGatherScenes", ())
            rt_copy = dict(rt) if isinstance(rt, Mapping) else {}
            rt_copy["verifiedAutoGatherScenes"] = list(raw_scenes or ())
            sync_runtime_state_to_ctx(ctx, rt_copy)
    if raw_scenes is None or isinstance(raw_scenes, (str, bytes)):
        return set()
    return {str(item or "").strip() for item in raw_scenes if str(item or "").strip()}


async def mark_scene_auto_verified(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> list[str]:
    """幂等将已确认齿轮运转的子场景写入 SQLite 与会话运行态 `verifiedAutoGatherScenes`。"""
    clean_key = str(config_key or "").strip()
    if not clean_key:
        return []
    existing = get_verified_auto_gather_scenes(ctx)
    if clean_key in existing:
        return sorted(existing)
    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_runtime_state"):
        saved_rt = await sink.update_runtime_state(
            ctx.account_id,
            now_ms=ctx.now_ms(),
            add_verified_auto_gather_scenes=(clean_key,),
        )
        ctx.runtime_state = dict(saved_rt)
    else:
        rt_copy = dict(ctx.runtime_state or {})
        rt_copy["verifiedAutoGatherScenes"] = sorted({*existing, clean_key})
        ctx.runtime_state = rt_copy
    sync_runtime_state_to_ctx(ctx, ctx.runtime_state)
    return list(ctx.runtime_state.get("verifiedAutoGatherScenes") or ())


def get_scene_auto_failures_map(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    raw = ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY)
    if isinstance(raw, dict):
        return raw
    fresh: dict[str, int] = {}
    ctx.set_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY, fresh)
    return fresh


def increment_scene_auto_failures(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> int:
    clean_key = str(config_key or "").strip()
    failures_map = get_scene_auto_failures_map(ctx)
    next_val = int(failures_map.get(clean_key, 0)) + 1
    failures_map[clean_key] = next_val
    return next_val


def reset_scene_auto_failures(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> None:
    clean_key = str(config_key or "").strip()
    raw = ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY)
    if isinstance(raw, dict):
        raw[clean_key] = 0


def ensure_subscene_auto_enabled(
    ctx: TaskExecutionContext | CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    entry_frame: CapturedFrame,
    post_retry_full_check: FullCheckCallback | None = None,
    mad_threshold: float = GATHER_GEAR_SPIN_MAD_THRESHOLD,
    sample_interval_s: float = GATHER_GEAR_SAMPLE_INTERVAL_S,
    confirm_double_window: bool | None = None,
    allow_recovery_reclick: bool = False,
) -> AutoToggleOutcome:
    """第 0 秒 250 ms MAD 双帧齿轮判别：MAD >= 3.0 禁止盲点；双窗确认静止后点一次复测，已验证自动场景允许补点 1 次防留在关闭态。"""
    ports = require_ports(ctx)  # type: ignore[arg-type]
    is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
    use_double_window = (
        is_live_clock if confirm_double_window is None else bool(confirm_double_window)
    )

    mad1, _f1, f2 = measure_auto_gear_mad(
        ctx,  # type: ignore[arg-type]
        first_frame=entry_frame,
        interval_s=sample_interval_s,
    )
    if mad1 >= mad_threshold:
        return AutoToggleOutcome(
            enabled=True,
            clicked=False,
            initial_mad=mad1,
            recheck_mad=None,
            last_frame=f2,
            click_count=0,
        )

    confirm_mad: float | None = None
    if use_double_window:
        confirm_mad, _fc1, fc2 = measure_auto_gear_mad(
            ctx,  # type: ignore[arg-type]
            first_frame=f2,
            interval_s=sample_interval_s,
        )
        if confirm_mad >= mad_threshold:
            return AutoToggleOutcome(
                enabled=True,
                clicked=False,
                initial_mad=mad1,
                recheck_mad=None,
                last_frame=fc2,
                confirm_mad=confirm_mad,
                click_count=0,
            )

    click_with_tuning(
        ctx,
        GATHER_AUTO_TOGGLE_PT[0],
        GATHER_AUTO_TOGGLE_PT[1],
        label=f"gather:{spec.config_key}:enable_auto",
        safe_radius_px=4.0,
    )
    mad2, _f3, f4 = measure_auto_gear_mad(
        ctx,  # type: ignore[arg-type]
        first_frame=None,
        interval_s=sample_interval_s,
    )
    if mad2 >= mad_threshold:
        return AutoToggleOutcome(
            enabled=True,
            clicked=True,
            initial_mad=mad1,
            recheck_mad=mad2,
            last_frame=f4,
            confirm_mad=confirm_mad,
            click_count=1,
        )

    if post_retry_full_check is not None:
        stop_reason = post_retry_full_check(ctx, f4)
        if stop_reason:
            return AutoToggleOutcome(
                enabled=False,
                clicked=True,
                initial_mad=mad1,
                recheck_mad=mad2,
                immediate_stop_reason=stop_reason,
                last_frame=f4,
                confirm_mad=confirm_mad,
                click_count=1,
            )

    if allow_recovery_reclick:
        click_with_tuning(
            ctx,
            GATHER_AUTO_TOGGLE_PT[0],
            GATHER_AUTO_TOGGLE_PT[1],
            label=f"gather:{spec.config_key}:enable_auto_recovery",
            safe_radius_px=4.0,
        )
        mad3, _f5, f6 = measure_auto_gear_mad(
            ctx,  # type: ignore[arg-type]
            first_frame=None,
            interval_s=sample_interval_s,
        )
        if mad3 >= mad_threshold:
            return AutoToggleOutcome(
                enabled=True,
                clicked=True,
                initial_mad=mad1,
                recheck_mad=mad3,
                last_frame=f6,
                confirm_mad=confirm_mad,
                recovery_reclicked=True,
                click_count=2,
            )
        if post_retry_full_check is not None:
            stop_reason_after_recovery = post_retry_full_check(ctx, f6)
            if stop_reason_after_recovery:
                return AutoToggleOutcome(
                    enabled=False,
                    clicked=True,
                    initial_mad=mad1,
                    recheck_mad=mad3,
                    immediate_stop_reason=stop_reason_after_recovery,
                    last_frame=f6,
                    confirm_mad=confirm_mad,
                    recovery_reclicked=True,
                    click_count=2,
                )
        return AutoToggleOutcome(
            enabled=False,
            clicked=True,
            initial_mad=mad1,
            recheck_mad=mad3,
            immediate_stop_reason=None,
            last_frame=f6,
            confirm_mad=confirm_mad,
            recovery_reclicked=True,
            click_count=2,
        )

    return AutoToggleOutcome(
        enabled=False,
        clicked=True,
        initial_mad=mad1,
        recheck_mad=mad2,
        immediate_stop_reason=None,
        last_frame=f4,
        confirm_mad=confirm_mad,
        click_count=1,
    )


def run_gather_poll_loop(
    ctx: Any,
    *,
    entry_frame: CapturedFrame,
    poll_evaluator: PollEvaluator,
    poll_interval_s: float,
    max_dwell_s: float,
    enable_soft_preempt: bool,
) -> GatherPollLoopOutcome:
    """执行主动补采子场景低频轮询循环（50ms 可中断/可软抢占分片 + max_dwell_s 驻留上限）。"""
    ports = require_ports(ctx)
    eff_poll_interval = max(0.0, float(poll_interval_s))
    eff_max_dwell = max(0.0, float(max_dwell_s))
    dwell_start_s = ports.clock.monotonic()

    polls_executed = 0
    stop_reason = ""
    last_poll_frame: CapturedFrame = entry_frame
    last_poll_detail = ""

    while True:
        if enable_soft_preempt and ctx.should_preempt():
            stop_reason = "preempted"
            break

        elapsed_s = ports.clock.monotonic() - dwell_start_s
        remaining_s = eff_max_dwell - elapsed_s
        if remaining_s <= 1e-6:
            stop_reason = "max_dwell_reached"
            break

        wait_s = (
            min(eff_poll_interval, remaining_s) if eff_poll_interval > 0.0 else 0.0
        )
        if enable_soft_preempt:
            if sleep_preemptible(ctx, wait_s, slice_s=0.05):
                stop_reason = "preempted"
                break
        else:
            sleep_interruptible(ctx, wait_s)

        poll_frame = capture_frame(ctx)
        last_poll_frame = poll_frame
        polls_executed += 1

        decision = poll_evaluator(ctx, poll_frame, polls_executed)
        if decision.detail:
            last_poll_detail = decision.detail
        if decision.should_stop:
            stop_reason = decision.stop_reason or "full"
            break

        if (ports.clock.monotonic() - dwell_start_s) >= (eff_max_dwell - 1e-6):
            stop_reason = "max_dwell_reached"
            break

    return GatherPollLoopOutcome(
        stop_reason=stop_reason,
        polls_executed=polls_executed,
        last_poll_frame=last_poll_frame,
        last_poll_detail=last_poll_detail,
    )


async def run_gather_subscene(
    ctx: CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    verify_entry: EntryVerifier,
    poll_evaluator: PollEvaluator,
    initial_full_check: FullCheckCallback | None = None,
    post_retry_full_check: FullCheckCallback | None = None,
    exit_settle_s: float = 0.5,
    enable_soft_preempt: bool = False,
) -> GatherSubsceneExecutionResult:
    """一站式执行主动补采子场景：4 步导航 -> 第 0 秒满仓/齿轮判别 -> 10s 低频轮询(300s 上限) -> 安全退出 + 零点击差额复采。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)

    cur_statuses = get_basic_material_statuses(ctx)
    before_owned: dict[str, int | None] = {
        mat_name: st.owned for mat_name, st in cur_statuses.items()
    }
    ledger_stock = (
        getattr(ctx.ledger, "stock", {})
        if getattr(ctx, "ledger", None) is not None
        else {}
    )
    for mat_name in spec.materials:
        if mat_name not in before_owned and mat_name in ledger_stock:
            before_owned[mat_name] = int(ledger_stock[mat_name])

    # 1. 4 步确定性入口导航 + 正交进场验真
    entry_frame = await navigate_to_gather_subscene(
        ctx, spec, verify_entry=verify_entry
    )

    # 2. 第 0 秒即时满仓短路检查
    auto_outcome: AutoToggleOutcome | None = None
    auto_enabled = False
    polls_executed = 0
    stop_reason = ""

    if initial_full_check is not None:
        immediate_reason = initial_full_check(ctx, entry_frame)
        if immediate_reason:
            stop_reason = immediate_reason

    # 3. 第 0 秒 250 ms MAD 双帧齿轮旋转判别（实机活跃时钟先稳定 0.4s 并重截首帧，ADR-0026）
    if not stop_reason:
        is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
        auto_entry_frame = entry_frame
        if is_live_clock and DEFAULT_GATHER_ENTRY_STABILIZE_S > 0.0:
            sleep_interruptible(ctx, DEFAULT_GATHER_ENTRY_STABILIZE_S)
            auto_entry_frame = capture_frame(ctx)
        auto_outcome = ensure_subscene_auto_enabled(
            ctx,
            spec,
            entry_frame=auto_entry_frame,
            post_retry_full_check=post_retry_full_check,
        )
        if auto_outcome.immediate_stop_reason:
            stop_reason = auto_outcome.immediate_stop_reason
        elif not auto_outcome.enabled:
            clean_frame, _dismissed = await exit_gather_subscene_to_clean_hud(
                ctx, spec, exit_settle_s=exit_settle_s
            )
            refresh_basic_material_statuses_after_return(
                ctx,
                clean_frame,
                target_materials=spec.materials,
                before_owned=before_owned,
            )
            recheck_val = (
                auto_outcome.recheck_mad
                if auto_outcome.recheck_mad is not None
                else auto_outcome.initial_mad
            )
            raise GatherModuleDegradedError(
                f"{spec.scene} 未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），已安全退回干净 HUD 并本会话局部降级"
            )
        else:
            auto_enabled = True
            if enable_soft_preempt:
                ctx.mark_dwell_started()

    # 4. 每 gather_poll_interval_s (默认 10s) 截 1 帧低频轮询
    if not stop_reason:
        poll_outcome = run_gather_poll_loop(
            ctx,
            entry_frame=entry_frame,
            poll_evaluator=poll_evaluator,
            poll_interval_s=resolve_gather_poll_interval_s(ctx),
            max_dwell_s=resolve_gather_max_dwell_s(ctx),
            enable_soft_preempt=enable_soft_preempt,
        )
        stop_reason = poll_outcome.stop_reason
        polls_executed = poll_outcome.polls_executed

    # 5. 统一左下红返回 + 按需关闭结算层 + 干净 HUD 门禁核验（失败穿透全局安全熔断）
    clean_hud_frame, settlement_dismissed = await exit_gather_subscene_to_clean_hud(
        ctx, spec, exit_settle_s=exit_settle_s
    )

    # 6. 零点击复用干净 HUD 帧重采主界面 7 行真实库存并按 入库后 - 进场前 回写
    updated_statuses, real_gained = refresh_basic_material_statuses_after_return(
        ctx,
        clean_hud_frame,
        target_materials=spec.materials,
        before_owned=before_owned,
    )

    run_record = GatherSceneRun(
        scene=spec.scene,
        config_key=spec.config_key,
        materials=spec.materials,
        triggered=True,
        entered=True,
        auto_enabled=auto_enabled,
        stop_reason=stop_reason,
        polls_executed=polls_executed,
        gained=dict(real_gained),
        hud_gate_passed_on_return=True,
    )
    prev_runs = (
        ctx.get_output("island.gather:_scene_runs")
        if hasattr(ctx, "get_output")
        else None
    )
    runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
    ctx.set_output("island.gather:_scene_runs", (*runs_tuple, run_record))
    prev_scenes = (
        ctx.get_output("island.gather:_scenes_entered")
        if hasattr(ctx, "get_output")
        else None
    )
    scenes_list = list(prev_scenes) if isinstance(prev_scenes, (list, tuple)) else []
    if spec.scene not in scenes_list:
        scenes_list.append(spec.scene)
    ctx.set_output("island.gather:_scenes_entered", tuple(scenes_list))

    return GatherSubsceneExecutionResult(
        run=run_record,
        clean_hud_frame=clean_hud_frame,
        updated_statuses=updated_statuses,
        real_gained=real_gained,
        auto_outcome=auto_outcome,
        settlement_dismissed=settlement_dismissed,
    )


__all__ = [
    "AutoToggleOutcome",
    "DEFAULT_GATHER_ENTRY_STABILIZE_S",
    "GATHER_AUTO_CONSECUTIVE_FAILURES_KEY",
    "GATHER_AUTO_GEAR_ROI",
    "GATHER_AUTO_TOGGLE_PT",
    "GATHER_GEAR_SAMPLE_INTERVAL_S",
    "GATHER_GEAR_SPIN_MAD_THRESHOLD",
    "GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES",
    "GatherPollLoopOutcome",
    "GatherSubsceneExecutionResult",
    "compute_roi_mad",
    "ensure_subscene_auto_enabled",
    "get_scene_auto_failures_map",
    "get_verified_auto_gather_scenes",
    "increment_scene_auto_failures",
    "mark_scene_auto_verified",
    "measure_auto_gear_mad",
    "reset_scene_auto_failures",
    "run_gather_poll_loop",
    "run_gather_subscene",
]
