"""农田收割进场验真、台账在田产额汇总与 0 点击跳过门禁模块（Layer 5）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EntryVerificationResult,
    FactScope,
    FinishScope,
    TaskExecutionDraft,
)
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.pipeline_types import FarmHarvestSnapshot
from backend.engine.recipe_dag import DEFAULT_CROP_YIELD_PER_PLOT
from backend.engine.safety_runtime import DegradedBuildingRecord
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import raise_if_interrupted

from . import grid as _farm_grid
from .layout import (
    FACT_FARM_PLOTS,
    resolve_farm_cfg,
)
from .navigation import (
    enter_farm_panel_common,
    reset_and_enter_column_head,
)
from .wakeup import (
    can_skip_farm_harvest_via_gate,
    load_farm_runtime_state,
    observe_live_stocks_to_ledger,
)


def collect_ledger_growing_yield(
    farm_plots: Mapping[str, Any] | Any,
    yield_per_plot: int,
) -> dict[str, int]:
    """按持久化 `farmPlots` 台账汇总各作物在田预期产额。"""
    growing_yield: dict[str, int] = {}
    if isinstance(farm_plots, Mapping):
        for entry in farm_plots.values():
            if not isinstance(entry, Mapping):
                continue
            crop_name = str(entry.get("crop", "") or "").strip()
            if crop_name:
                growing_yield[crop_name] = (
                    growing_yield.get(crop_name, 0) + yield_per_plot
                )
    return growing_yield


async def enter_farm_harvest(ctx: TaskExecutionContext) -> EntryVerificationResult:
    """农田收割进场阶段：加载台账在田产额、检查 0 点击跳过门禁、优先晶格 1 号田直达或回退 5 点探查。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    farm_cfg = resolve_farm_cfg(ctx)

    runtime_state = await load_farm_runtime_state(ctx)
    farm_plots = runtime_state.get("farmPlots") or {}
    yield_per_plot = max(
        1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )
    growing_yield = collect_ledger_growing_yield(farm_plots, yield_per_plot)

    prev_wave = ctx.get_module_output(FARM_WAVE_STATE_KEY)
    already_applied_growing = isinstance(prev_wave, dict) and bool(
        prev_wave.get("growing_applied", False)
    )
    if not already_applied_growing and ctx.ledger is not None and growing_yield:
        ctx.ledger.record_stock_delta({}, in_progress_deltas=growing_yield)

    if not farm_cfg.enabled:
        snap = FarmHarvestSnapshot(
            enabled=False,
            growing_crop_yield_from_ledger=growing_yield,
        )
        ctx.set_module_output("island.farm:harvest", snap)
        return EntryVerificationResult.failed(
            "网页配置农田总开关未开启", target_name="农田"
        )

    if ctx.degradation.is_building_degraded("农田"):
        snap = FarmHarvestSnapshot(
            enabled=True,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=True,
        )
        ctx.set_module_output("island.farm:harvest", snap)
        return EntryVerificationResult.failed("农田建筑已局部降级", target_name="农田")

    # 实机主协议（ADR-0017）：若本会话全田均在生长中且最早成熟时刻尚未到期，0 点击跳过巡检
    if _farm_grid.is_live_lattice_walk_supported(ctx):
        skip_gate = can_skip_farm_harvest_via_gate(ctx, now_ms=live_now_ms(ctx))  # type: ignore[arg-type]
        if skip_gate is not None:
            return EntryVerificationResult.ok(
                target_name="农田",
                ocr_summary="farm_skip_gate_growing",
                frame_id="farm_skip_gate",
                panel_session={
                    "skip_gate_hit": True,
                    "skip_gate": skip_gate,
                    "farm_plots": farm_plots,
                    "growing_yield": growing_yield,
                    "yield_per_plot": yield_per_plot,
                },
            )

        p1_state, p1_frame, p1_parsed = reset_and_enter_column_head(
            ctx, col=0, label_prefix="task:farm_harvest"
        )
        if p1_state in ("mature", "empty", "growing") and p1_frame is not None:
            return EntryVerificationResult.ok(
                target_name="农田",
                ocr_summary=f"farm_lattice_plot1:{p1_state}",
                frame_id=p1_frame.frame_id,
                panel_session={
                    "lattice_walk": True,
                    "plot1_state": p1_state,
                    "plot1_frame": p1_frame,
                    "plot1_parsed": p1_parsed or {},
                    "farm_plots": farm_plots,
                    "growing_yield": growing_yield,
                    "yield_per_plot": yield_per_plot,
                },
            )

    probe = enter_farm_panel_common(
        ctx,
        purpose="harvest",
        open_label="task:open_farm",
    )
    if not probe["ok"] or probe["frame"] is None:
        farm_frame = probe["frame"]
        reason_msg = (
            "点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过"
        )
        if ctx.safety is not None:
            await ctx.safety.report_building_degraded(
                "农田",
                module_card="农田",
                reason=reason_msg,
                stage="task_farm_harvest",
                frame_bgr=farm_frame.frame_bgr if farm_frame is not None else None,
            )
        else:
            ctx.degradation.mark_degraded(
                DegradedBuildingRecord(
                    building_name="农田",
                    module_card="农田",
                    reason=reason_msg,
                    stage="task_farm_harvest",
                    recorded_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                )
            )
        snap = FarmHarvestSnapshot(
            enabled=True,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=True,
            locked_plots_skipped=int(probe["locked_plots_skipped"]),
        )
        ctx.set_module_output("island.farm:harvest", snap)
        return EntryVerificationResult.failed(
            reason_msg,
            target_name="农田",
            frame_id=farm_frame.frame_id if farm_frame is not None else "",
        )

    farm_frame = probe["frame"]
    parsed = probe["parsed"]
    observe_live_stocks_to_ledger(
        ctx, parsed.get("crop_stock"), parsed.get("seed_stock")
    )
    return EntryVerificationResult.ok(
        target_name="农田",
        ocr_summary=parsed["combined_hint"] or "farm_stock_verified",
        frame_id=farm_frame.frame_id,
        panel_session={
            "farm_frame": farm_frame,
            "parsed": parsed,
            "farm_plots": farm_plots,
            "growing_yield": growing_yield,
            "yield_per_plot": yield_per_plot,
            "locked_plots_skipped": int(probe["locked_plots_skipped"]),
        },
    )


def build_skip_gate_harvest_draft(
    ctx: TaskExecutionContext,
    *,
    ps: Mapping[str, Any],
    task_id: str,
) -> TaskExecutionDraft:
    """命中全田生长中跳过门禁：0 点击复写 WAVE 前置事实与波次态并返回 verified_noop。"""
    skip_gate = (
        ps.get("skip_gate") if isinstance(ps.get("skip_gate"), Mapping) else {}
    )
    cached_crop_stock = dict(skip_gate.get("crop_stock") or {})
    cached_full_flags = dict(skip_gate.get("crop_full_flags") or {})
    cached_seed_stock = dict(skip_gate.get("seed_stock") or {})
    cached_growing = dict(
        skip_gate.get("growing_yield") or ps.get("growing_yield") or {}
    )
    next_mature_ms = skip_gate.get("next_mature_at_ms")
    plot_cnt = int(skip_gate.get("plot_count") or 0)
    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=0,
        crop_stock=cached_crop_stock,
        seed_stock=cached_seed_stock,
        growing_crop_yield_from_ledger=cached_growing,
        degraded=False,
        crop_full_flags=cached_full_flags,
        locked_plots_skipped=0,
        seed_tray_observed=bool(cached_seed_stock),
    )
    if ctx.fact_store is not None:
        ctx.fact_store.set_fact(
            FACT_FARM_PLOTS,
            snap,
            scope=FactScope.WAVE,
            producer_task_id=str(getattr(ctx, "current_task_id", "") or task_id),
            observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            day_key=ctx.day_key,
            epoch=ctx.epoch,
            meta={
                "emptyPlots": 0,
                "harvestedPlots": 0,
                "availableEmpty": 0,
                "growingPlots": plot_cnt,
                "nextMatureAtMs": next_mature_ms,
                "skipGateHit": True,
            },
        )
    ctx.set_module_output("island.farm:harvest", snap)
    ctx.set_module_output(
        FARM_WAVE_STATE_KEY,
        {
            "remaining_empty": 0,
            "initial_available_empty": 0,
            "harvest_released": True,
            "harvest_released_count": 0,
            "replant_runs": 0,
            "growing_applied": True,
            "harvest_ref": id(snap),
            "farm_lattice": skip_gate.get("farm_lattice"),
            "next_mature_at_ms": next_mature_ms,
            "all_plots_known_growing": True,
        },
    )
    ctx.set_module_output("island.farm:replant", None)
    hhmm = format_shanghai_hhmmss(int(next_mature_ms)) if next_mature_ms else "--"
    wake_ms = skip_gate.get("wake_at_ms")
    wake_hhmm = format_shanghai_hhmmss(int(wake_ms)) if wake_ms else hhmm
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=False,
        action_evidences=(),
        verified_noop=True,
        verified_noop_reason=(
            f"全部 {plot_cnt} 块农田生长中，最早成熟 {hhmm}（+2分钟于 {wake_hhmm} 启动），零点击跳过"
        ),
    )


__all__ = [
    "build_skip_gate_harvest_draft",
    "collect_ledger_growing_yield",
    "enter_farm_harvest",
]
