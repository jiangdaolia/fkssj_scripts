"""农田收割进场、0 点击跳过门禁与旧面板兼容收割模块（Layer 5）。"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    EntryVerificationResult,
    FactScope,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.pipeline_types import FarmHarvestSnapshot
from backend.engine.recipe_dag import DEFAULT_CROP_YIELD_PER_PLOT
from backend.engine.safety_runtime import DegradedBuildingRecord
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import capture_frame, raise_if_interrupted

from . import grid as _farm_grid
from .layout import (
    FACT_FARM_PLOTS,
    _FARM_LAST_FRAME_KEY,
    _resolve_farm_cfg,
)
from .navigation import (
    _drag_sickle_z_sweep,
    _enter_farm_panel_common,
    _is_frame_clean_hud,
    _read_farm_panel_ocr,
    _reset_and_enter_column_head,
)
from .vision import (
    FARM_HARVEST_PROMPT_KEYWORDS,
    FARM_SICKLE_Z_PATH_PRIMARY,
    FARM_SICKLE_Z_PATH_SECONDARY,
    LIVE_DEFAULT_FARM_PLOT_COUNT,
    _any_crop_full_blocking_harvest,
)
from .wakeup import (
    _can_skip_farm_harvest_via_gate,
    _load_farm_runtime_state,
    _observe_live_stocks_to_ledger,
    _resolve_dynamic_crop_cap,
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
    farm_cfg = _resolve_farm_cfg(ctx)

    runtime_state = await _load_farm_runtime_state(ctx)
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
        skip_gate = _can_skip_farm_harvest_via_gate(ctx, now_ms=live_now_ms(ctx))  # type: ignore[arg-type]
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

        p1_state, p1_frame, p1_parsed = _reset_and_enter_column_head(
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

    probe = _enter_farm_panel_common(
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
    _observe_live_stocks_to_ledger(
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


def _run_legacy_live_prompt_z_sweep(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    crop_stock: dict[str, int],
    crop_full_flags: dict[str, bool],
    seed_stock: dict[str, int],
    farm_plots: Mapping[str, Any],
    dynamic_crop_cap: int,
    known_ledger_plots: int,
    yield_per_plot: int,
    prompt_text: str,
) -> dict[str, Any]:
    """兼容旧真机提示态面板：主/副 7 道蛇形镰刀扫割并评估 3 路正交收割证据。"""
    before_crop_total = sum(crop_stock.values())
    if not farm_cfg.harvest_enabled:
        return {
            "harvested": 0,
            "preempted": False,
            "evidences": [],
            "no_change_attempts": 0,
            "unmet_goal_without_progress": False,
            "verified_noop": True,
            "verified_noop_reason": "农田自动收割开关未开启",
        }

    _drag_sickle_z_sweep(
        ctx,
        FARM_SICKLE_Z_PATH_PRIMARY,
        label="task:farm_harvest_sickle_z1",
    )
    exit_frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, exit_frame)
    sweeps_done = 1
    preempted = False

    auto_returned = _is_frame_clean_hud(ctx, exit_frame)
    still_harvest_prompt = False
    post_prompt_txt = ""
    if not auto_returned:
        post_parsed = _read_farm_panel_ocr(ctx, exit_frame)
        post_prompt_txt = str(post_parsed["prompt_text"])
        if post_parsed["crop_stock"]:
            crop_stock.update(post_parsed["crop_stock"])
        if post_parsed.get("seed_stock"):
            seed_stock.update(post_parsed["seed_stock"])
            _observe_live_stocks_to_ledger(ctx, post_parsed["seed_stock"])
        if post_parsed.get("crop_full_flags"):
            crop_full_flags.update(post_parsed["crop_full_flags"])
        still_harvest_prompt = bool(
            post_parsed.get("is_live_harvest_prompt")
        ) or any(kw in post_prompt_txt for kw in FARM_HARVEST_PROMPT_KEYWORDS)
        if still_harvest_prompt:
            if ctx.should_preempt():
                preempted = True
            elif not _any_crop_full_blocking_harvest(
                crop_stock, crop_full_flags, farm_plots, dynamic_crop_cap
            ):
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_SECONDARY,
                    label="task:farm_harvest_sickle_z2",
                )
                exit_frame = capture_frame(ctx)  # type: ignore[arg-type]
                ctx.set_module_output(_FARM_LAST_FRAME_KEY, exit_frame)
                sweeps_done += 1
                auto_returned = _is_frame_clean_hud(ctx, exit_frame)
                if not auto_returned:
                    post_parsed2 = _read_farm_panel_ocr(ctx, exit_frame)
                    post_prompt_txt = str(post_parsed2["prompt_text"])
                    if post_parsed2["crop_stock"]:
                        crop_stock.update(post_parsed2["crop_stock"])
                    if post_parsed2.get("seed_stock"):
                        seed_stock.update(post_parsed2["seed_stock"])
                        _observe_live_stocks_to_ledger(ctx, post_parsed2["seed_stock"])
                    if post_parsed2.get("crop_full_flags"):
                        crop_full_flags.update(post_parsed2["crop_full_flags"])
                    still_harvest_prompt = bool(
                        post_parsed2.get("is_live_harvest_prompt")
                    ) or any(
                        kw in post_prompt_txt for kw in FARM_HARVEST_PROMPT_KEYWORDS
                    )
                else:
                    still_harvest_prompt = False

    after_crop_total = sum(crop_stock.values())
    crop_delta = max(0, after_crop_total - before_crop_total)
    evidences: list[ActionEvidence] = []
    harvested = 0
    no_change_attempts = 0
    unmet_goal_without_progress = False
    verified_noop = False
    verified_noop_reason = ""

    if crop_delta > 0:
        derived_plots = max(1, math.ceil(crop_delta / yield_per_plot))
        harvested = (
            max(derived_plots, known_ledger_plots)
            if (auto_returned and known_ledger_plots > 0)
            else derived_plots
        )
        evidences.append(
            ActionEvidence(
                kind="farm_crop_stock_delta",
                summary=f"农田收割作物库存+{crop_delta}（核算 {harvested} 块）",
                before=before_crop_total,
                after=after_crop_total,
                delta=crop_delta,
                frame_id=exit_frame.frame_id,
            )
        )
    elif auto_returned:
        harvested = known_ledger_plots if known_ledger_plots > 0 else 1
        evidences.append(
            ActionEvidence(
                kind="farm_harvest_auto_return_hud",
                summary=f"农田收割完成并自动退回主界面（核算 {harvested} 块）",
                before="farm_harvest_prompt",
                after="clean_hud",
                delta=harvested,
                frame_id=exit_frame.frame_id,
            )
        )
    elif not still_harvest_prompt:
        harvested = known_ledger_plots if known_ledger_plots > 0 else 1
        evidences.append(
            ActionEvidence(
                kind="farm_prompt_transition",
                summary=f"农田收割提示消退（核算 {harvested} 块）",
                before=prompt_text or "harvest_prompt",
                after=post_prompt_txt or "cleared",
                delta=harvested,
                frame_id=exit_frame.frame_id,
            )
        )
    elif _any_crop_full_blocking_harvest(
        crop_stock, crop_full_flags, farm_plots, dynamic_crop_cap
    ):
        verified_noop = True
        verified_noop_reason = "农作物满仓导致熟田暂无法收割入仓，静默跳过"
    else:
        no_change_attempts = sweeps_done
        unmet_goal_without_progress = True

    return {
        "harvested": harvested,
        "preempted": preempted,
        "evidences": evidences,
        "no_change_attempts": no_change_attempts,
        "unmet_goal_without_progress": unmet_goal_without_progress,
        "verified_noop": verified_noop,
        "verified_noop_reason": verified_noop_reason,
    }


def _run_legacy_counted_harvest(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    crop_stock: dict[str, int],
    crop_full_flags: dict[str, bool],
    seed_stock: dict[str, int],
    farm_plots: Mapping[str, Any],
    dynamic_crop_cap: int,
    empty_plots: int,
    mature_plots: int,
) -> dict[str, Any]:
    """兼容离线/计数型农田面板：按成熟数执行主蛇形收割并核对库存/熟田/空地增量。"""
    if not farm_cfg.harvest_enabled:
        return {
            "harvested": 0,
            "evidences": [],
            "no_change_attempts": 0,
            "unmet_goal_without_progress": False,
            "verified_noop": True,
            "verified_noop_reason": "农田自动收割开关未开启",
        }
    if mature_plots <= 0:
        return {
            "harvested": 0,
            "evidences": [],
            "no_change_attempts": 0,
            "unmet_goal_without_progress": False,
            "verified_noop": True,
            "verified_noop_reason": "农田当前无成熟地块可收割",
        }

    pre_crop_total = sum(crop_stock.values())
    _drag_sickle_z_sweep(
        ctx,
        FARM_SICKLE_Z_PATH_PRIMARY,
        label="task:farm_harvest_sickle",
    )
    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    evidences: list[ActionEvidence] = []
    harvested = 0
    no_change_attempts = 0
    unmet_goal_without_progress = False
    verified_noop = False
    verified_noop_reason = ""

    if _is_frame_clean_hud(ctx, post_frame):
        harvested = mature_plots
        evidences.append(
            ActionEvidence(
                kind="farm_harvest_auto_returned_hud",
                summary=f"农田收割成熟地块并自动退回主界面（核算 {harvested} 块）",
                before=mature_plots,
                after="clean_hud",
                delta=harvested,
                frame_id=post_frame.frame_id,
            )
        )
    else:
        post_ocr = _read_farm_panel_ocr(ctx, post_frame)
        post_empty = int(post_ocr["empty_plots"])
        post_mature = int(post_ocr["mature_plots"])
        post_crop_stock = dict(post_ocr["crop_stock"])
        if post_ocr.get("seed_stock"):
            seed_stock.update(post_ocr["seed_stock"])
            _observe_live_stocks_to_ledger(ctx, post_ocr["seed_stock"])
        if post_ocr.get("crop_full_flags"):
            crop_full_flags.update(post_ocr["crop_full_flags"])
        post_crop_total = sum(post_crop_stock.values())
        crop_delta = max(0, post_crop_total - pre_crop_total)
        if post_crop_stock:
            crop_stock.update(post_crop_stock)
        mature_drop = max(0, mature_plots - post_mature)
        empty_gain = max(0, post_empty - empty_plots)
        if crop_delta > 0:
            harvested = max(1, crop_delta // max(1, DEFAULT_CROP_YIELD_PER_PLOT))
            evidences.append(
                ActionEvidence(
                    kind="farm_crop_stock_delta",
                    summary=f"农田收割后作物库存正交增量 +{crop_delta}（核算 {harvested} 块）",
                    before=pre_crop_total,
                    after=post_crop_total,
                    delta=crop_delta,
                    frame_id=post_frame.frame_id,
                )
            )
        elif mature_drop > 0 or empty_gain > 0:
            harvested = max(mature_drop, empty_gain)
            evidences.append(
                ActionEvidence(
                    kind="farm_mature_plots_harvested",
                    summary=f"农田收割成熟地块 {harvested} 块（空地 {empty_plots}->{post_empty}，成熟 {mature_plots}->{post_mature}）",
                    before=mature_plots,
                    after=post_mature,
                    delta=harvested,
                    frame_id=post_frame.frame_id,
                )
            )
        elif _any_crop_full_blocking_harvest(
            crop_stock, crop_full_flags, farm_plots, dynamic_crop_cap
        ):
            verified_noop = True
            verified_noop_reason = "农作物满仓导致熟田暂无法收割入仓，静默跳过"
        else:
            no_change_attempts = 1
            unmet_goal_without_progress = True

    return {
        "harvested": harvested,
        "evidences": evidences,
        "no_change_attempts": no_change_attempts,
        "unmet_goal_without_progress": unmet_goal_without_progress,
        "verified_noop": verified_noop,
        "verified_noop_reason": verified_noop_reason,
    }


def execute_legacy_panel_harvest(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    ps: Mapping[str, Any],
    task_id: str,
) -> TaskExecutionDraft:
    """兼容非晶格旧农田面板收割流程并写入 WAVE 级 `FACT_FARM_PLOTS` 与共享账本。"""
    parsed: Mapping[str, Any] = ps["parsed"]
    farm_plots = ps.get("farm_plots") or {}
    growing_yield: dict[str, int] = dict(ps.get("growing_yield") or {})
    yield_per_plot = int(
        ps.get("yield_per_plot")
        or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
    )
    locked_plots_skipped = int(ps.get("locked_plots_skipped", 0))

    empty_plots = int(parsed["empty_plots"])
    mature_plots = int(parsed["mature_plots"])
    is_live_harvest_prompt = bool(parsed["is_live_harvest_prompt"])
    is_live_plant_prompt = bool(parsed["is_live_plant_prompt"])
    crop_stock: dict[str, int] = dict(parsed["crop_stock"])
    crop_full_flags: dict[str, bool] = dict(parsed.get("crop_full_flags") or {})
    seed_stock: dict[str, int] = dict(parsed["seed_stock"])
    prompt_text = str(parsed["prompt_text"])
    dynamic_crop_cap = _resolve_dynamic_crop_cap(ctx)
    known_ledger_plots = (
        sum(1 for e in farm_plots.values() if isinstance(e, Mapping))
        if isinstance(farm_plots, Mapping)
        else 0
    )

    if is_live_harvest_prompt:
        outcome = _run_legacy_live_prompt_z_sweep(
            ctx,
            farm_cfg=farm_cfg,
            crop_stock=crop_stock,
            crop_full_flags=crop_full_flags,
            seed_stock=seed_stock,
            farm_plots=farm_plots,
            dynamic_crop_cap=dynamic_crop_cap,
            known_ledger_plots=known_ledger_plots,
            yield_per_plot=yield_per_plot,
            prompt_text=prompt_text,
        )
        preempted_mid_harvest = bool(outcome["preempted"])
    else:
        if is_live_plant_prompt and empty_plots <= 0:
            empty_plots = LIVE_DEFAULT_FARM_PLOT_COUNT
        outcome = _run_legacy_counted_harvest(
            ctx,
            farm_cfg=farm_cfg,
            crop_stock=crop_stock,
            crop_full_flags=crop_full_flags,
            seed_stock=seed_stock,
            farm_plots=farm_plots,
            dynamic_crop_cap=dynamic_crop_cap,
            empty_plots=empty_plots,
            mature_plots=mature_plots,
        )
        preempted_mid_harvest = False

    harvested = int(outcome["harvested"])
    action_evidences: list[ActionEvidence] = list(outcome["evidences"])
    seed_tray_observed = bool(parsed.get("seed_tray_observed", False) or seed_stock)
    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=harvested,
        empty_plots=empty_plots,
        crop_stock=crop_stock,
        seed_stock=seed_stock,
        growing_crop_yield_from_ledger=growing_yield,
        degraded=False,
        crop_full_flags=crop_full_flags,
        locked_plots_skipped=locked_plots_skipped,
        seed_tray_observed=seed_tray_observed,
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
                "emptyPlots": empty_plots,
                "harvestedPlots": harvested,
                "availableEmpty": max(0, empty_plots + harvested),
                "fullCrops": sorted(k for k, v in crop_full_flags.items() if v),
                "lockedPlotsSkipped": locked_plots_skipped,
                "seedTrayObserved": seed_tray_observed,
            },
        )

    ctx.set_module_output("island.farm:harvest", snap)
    ctx.set_module_output(
        FARM_WAVE_STATE_KEY,
        {
            "remaining_empty": max(0, empty_plots + harvested),
            "initial_available_empty": max(0, empty_plots + harvested),
            "harvest_released": False,
            "replant_runs": 0,
            "growing_applied": True,
            "harvest_ref": id(snap),
            "seed_tray_observed": seed_tray_observed,
        },
    )
    ctx.set_module_output("island.farm:replant", None)

    if ctx.ledger is not None:
        merged_stock = dict(ctx.ledger.stock)
        merged_stock.update(crop_stock)
        if seed_stock:
            merged_stock.update(seed_stock)
        ctx.ledger.set_inventory_snapshot(
            stock=merged_stock,
            in_progress=dict(ctx.ledger.in_progress),
        )

    event = (
        TaskEventContribution(
            module="农田",
            status="success",
            title="农田成熟收割完成",
            desc=f"农田收割 {harvested} 块",
            meta={"harvestedPlots": harvested},
        )
        if harvested > 0
        else None
    )

    if preempted_mid_harvest:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=(harvested > 0),
            action_evidences=action_evidences,
            resume_context={"harvested_plots": harvested},
            event=event,
        )
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=(harvested > 0),
        action_evidences=action_evidences,
        verified_noop=bool(outcome["verified_noop"]),
        verified_noop_reason=str(outcome["verified_noop_reason"]),
        unmet_goal_without_progress=bool(outcome["unmet_goal_without_progress"]),
        no_change_attempts=int(outcome["no_change_attempts"]),
        event=event,
    )


__all__ = [
    "build_skip_gate_harvest_draft",
    "collect_ledger_growing_yield",
    "enter_farm_harvest",
    "execute_legacy_panel_harvest",
]
