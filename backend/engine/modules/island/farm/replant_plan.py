"""农田补种规划计算与进场防误短路补探模块（Layer 5）。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.farm_replant_planner import FarmReplantPlan, plan_farm_replant
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.pipeline_types import FarmReplantResult
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
)
from backend.engine.shared.vision_io import raise_if_interrupted

from . import grid as _farm_grid
from .demand import (
    compute_farm_crop_demands_from_table as _compute_farm_crop_demands_from_table,
    extract_physical_stock_farm as _extract_physical_stock_farm,
)
from .grid import (
    FarmLatticeState,
    PreopenedEmptyPlot,
    probe_first_empty_plot_seed_tray,
)
from .layout import (
    _FARM_LAST_FRAME_KEY,
    _resolve_farm_cfg,
    _resolve_projection_farm,
)
from .navigation import (
    _close_farm_if_not_clean_hud,
    _enter_farm_panel_common,
    _invalidate_farm_camera_state,
    _reset_and_enter_column_head,
    _step_sw_to_next_plot,
)
from .wakeup import (
    _load_farm_runtime_state,
    _observe_live_stocks_to_ledger,
    _resolve_farm_plots_fact,
    _resolve_fresh_factory_seed_fact,
    _resolve_ledger_seed_stock_cap,
)


def _release_pending_harvested_plots_preview(
    existing_plots_raw: dict[str, Any],
    *,
    pending_harvest_release: int,
    yield_per_plot: int,
) -> tuple[list[int], dict[str, int]]:
    """预览本轮已收割待释放的最早旧地块，返回 `(removed_plot_ids, released_in_progress_deltas)`。"""
    removed_plot_ids: list[int] = []
    released_in_progress_deltas: dict[str, int] = {}
    if pending_harvest_release <= 0 or not existing_plots_raw:
        return removed_plot_ids, released_in_progress_deltas
    sorted_existing = sorted(
        existing_plots_raw.values(),
        key=lambda item: (
            int(item.get("plantedAt") or 0),
            int(item.get("plotIndex", 0)),
        ),
    )
    for entry_row in sorted_existing[:pending_harvest_release]:
        pidx = int(entry_row.get("plotIndex", 0))
        removed_plot_ids.append(pidx)
        old_crop = str(entry_row.get("crop", "") or "").strip()
        if old_crop:
            released_in_progress_deltas[old_crop] = (
                released_in_progress_deltas.get(old_crop, 0) - yield_per_plot
            )
        existing_plots_raw.pop(str(pidx), None)
    return removed_plot_ids, released_in_progress_deltas


async def prepare_replant_plan(
    ctx: TaskExecutionContext,
    *,
    fresh_factory_fact: Mapping[str, Any] | None = None,
    seed_factory_mode: str = "disabled",
    live_tray_seed_stock: Mapping[str, int] | None = None,
    live_crop_full_flags: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """汇总波次空地、物理库存、在田生长抵扣、模块需求表并生成确定性 `FarmReplantPlan`。"""
    proj = _resolve_projection_farm(ctx)
    farm_cfg = proj.farm
    stage1_farm = _resolve_farm_plots_fact(ctx, farm_cfg)
    yield_per_plot = max(
        1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )

    seed_stock_cap: int | None = None
    unlocked_seeds: tuple[str, ...] = ()
    fact_seed_stock: dict[str, int] = {}
    if fresh_factory_fact is not None:
        if fresh_factory_fact.get("stock_cap"):
            seed_stock_cap = int(fresh_factory_fact["stock_cap"])
        if fresh_factory_fact.get("unlocked_seeds"):
            unlocked_seeds = tuple(fresh_factory_fact["unlocked_seeds"])
        fact_seed_stock = dict(fresh_factory_fact.get("seed_stock") or {})
    if seed_stock_cap is None:
        seed_stock_cap = _resolve_ledger_seed_stock_cap(ctx)

    wave_state = ctx.get_module_output(FARM_WAVE_STATE_KEY)
    if not isinstance(wave_state, dict) or wave_state.get("harvest_ref") != id(
        stage1_farm
    ):
        init_empty = max(
            0, int(stage1_farm.empty_plots) + int(stage1_farm.harvested_plots)
        )
        wave_state = {
            "remaining_empty": init_empty,
            "initial_available_empty": init_empty,
            "harvest_released": False,
            "replant_runs": 0,
            "growing_applied": True,
            "harvest_ref": id(stage1_farm),
            "seed_tray_observed": bool(
                stage1_farm.seed_tray_observed or stage1_farm.seed_stock
            ),
        }
        ctx.set_module_output(FARM_WAVE_STATE_KEY, wave_state)

    available_empty = max(0, int(wave_state.get("remaining_empty", 0)))
    physical_stock = _extract_physical_stock_farm(ctx)
    runtime_state = await _load_farm_runtime_state(ctx)
    existing_plots_raw = dict(runtime_state.get("farmPlots") or {})

    removed_plot_ids: list[int] = []
    released_in_progress_deltas: dict[str, int] = {}
    already_released_cnt = int(wave_state.get("harvest_released_count", 0))
    pending_harvest_release = max(
        0, int(stage1_farm.harvested_plots) - already_released_cnt
    )
    if available_empty > 0 and not wave_state.get("harvest_released", False):
        if pending_harvest_release > 0 and existing_plots_raw:
            removed_plot_ids, released_in_progress_deltas = (
                _release_pending_harvested_plots_preview(
                    existing_plots_raw,
                    pending_harvest_release=pending_harvest_release,
                    yield_per_plot=yield_per_plot,
                )
            )
        else:
            wave_state["harvest_released"] = True

    tray_override = dict(live_tray_seed_stock or {})
    seed_stock: dict[str, int] = {}
    for crop_name in CANONICAL_CROP_ORDER:
        s_name = f"{crop_name}种子"
        if ctx.ledger is None and s_name in tray_override:
            seed_stock[s_name] = max(0, int(tray_override[s_name]))
        elif s_name in physical_stock:
            seed_stock[s_name] = max(0, int(physical_stock[s_name]))
        elif s_name in tray_override:
            seed_stock[s_name] = max(0, int(tray_override[s_name]))
        elif s_name in fact_seed_stock:
            seed_stock[s_name] = max(0, int(fact_seed_stock[s_name]))
        elif s_name in stage1_farm.seed_stock:
            seed_stock[s_name] = max(0, int(stage1_farm.seed_stock[s_name]))

    raw_crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
    for crop_name in CANONICAL_CROP_ORDER:
        if crop_name in physical_stock:
            raw_crop_stock[crop_name] = max(0, int(physical_stock[crop_name]))

    growing_yield: dict[str, int] = {}
    for entry_row in existing_plots_raw.values():
        if not isinstance(entry_row, Mapping):
            continue
        c_name = str(entry_row.get("crop", "") or "").strip()
        if c_name:
            growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot
    prior_lattice = wave_state.get("farm_lattice")
    if isinstance(prior_lattice, FarmLatticeState):
        for c_name, obs_qty in prior_lattice.growing_yield_by_crop(
            yield_per_plot
        ).items():
            growing_yield[c_name] = max(int(growing_yield.get(c_name, 0)), int(obs_qty))
    for c_name, snap_qty in (
        stage1_farm.growing_crop_yield_from_ledger or {}
    ).items():
        growing_yield[c_name] = max(int(growing_yield.get(c_name, 0)), int(snap_qty))

    rigid_gaps, item_rank = _compute_farm_crop_demands_from_table(
        ctx,
        proj,
        crop_stock=raw_crop_stock,
        growing_yield=growing_yield,
        yield_per_plot=yield_per_plot,
        released_in_progress_deltas=released_in_progress_deltas,
    )

    merged_crop_full_flags = dict(stage1_farm.crop_full_flags)
    if live_crop_full_flags:
        for c_k, is_full in live_crop_full_flags.items():
            merged_crop_full_flags[str(c_k)] = bool(is_full)

    replant_plan: FarmReplantPlan = plan_farm_replant(
        proj,
        available_empty_plots=available_empty,
        crop_stock=raw_crop_stock,
        raw_crop_stock=raw_crop_stock,
        seed_stock=seed_stock,
        growing_yield_by_crop=growing_yield,
        rigid_farm_crop_gaps=rigid_gaps,
        item_best_source_rank=item_rank,
        crop_full_flags=merged_crop_full_flags,
        seed_stock_cap=seed_stock_cap,
        unlocked_seeds=unlocked_seeds or None,
    )

    return {
        "farm_cfg": farm_cfg,
        "stage1_farm": stage1_farm,
        "wave_state": wave_state,
        "available_empty": available_empty,
        "replant_plan": replant_plan,
        "plant_plan": list(replant_plan.plant_sequence),
        "missing_seeds": dict(replant_plan.missing_seeds),
        "rigid_missing_seeds": dict(replant_plan.rigid_missing_seeds),
        "idle_missing_seeds": dict(replant_plan.idle_missing_seeds),
        "rigid_gap_crops": frozenset(rigid_gaps.keys()),
        "removed_plot_ids": removed_plot_ids,
        "released_in_progress_deltas": released_in_progress_deltas,
        "existing_plots_raw": existing_plots_raw,
        "working_stock": physical_stock,
        "yield_per_plot": yield_per_plot,
        "unlocked_seeds": unlocked_seeds,
        "seed_stock_cap": seed_stock_cap,
        "seed_factory_mode": seed_factory_mode,
    }


async def _maybe_probe_empty_plot_seed_tray(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    stage1_farm: Any,
    fresh_factory_fact: Mapping[str, Any] | None,
    seed_factory_mode: str,
    plan_ctx: dict[str, Any],
    prepare_plan_fn: Callable[..., Awaitable[dict[str, Any]]],
) -> tuple[dict[str, Any], PreopenedEmptyPlot | None]:
    """防误短路补探：有空地且尚未读过 3×6 托盘时打开首块空地实读托盘并重算计划。"""
    initial_plan: FarmReplantPlan = plan_ctx["replant_plan"]
    wave_state_cur: dict[str, Any] = plan_ctx["wave_state"]
    has_potential_replant_target = (
        farm_cfg.plant_mode == "automatic"
        or (farm_cfg.plant_mode == "custom" and bool(farm_cfg.active_crop_targets))
        or bool(plan_ctx["rigid_gap_crops"])
    )
    needs_live_tray_probe = (
        plan_ctx["available_empty"] > 0
        and not plan_ctx["plant_plan"]
        and not bool(initial_plan.all_targets_full)
        and has_potential_replant_target
        and not bool(wave_state_cur.get("seed_tray_observed", False))
        and not bool(wave_state_cur.get("seed_tray_probed_in_pass1", False))
        and not (
            fresh_factory_fact is not None and bool(fresh_factory_fact.get("seed_stock"))
        )
        and not bool(stage1_farm.seed_tray_observed)
        and not bool(stage1_farm.seed_stock)
        and _farm_grid.is_live_lattice_walk_supported(ctx)
    )
    if not needs_live_tray_probe:
        return plan_ctx, None

    wave_state_cur["seed_tray_observed"] = True
    prior_lat_probe = wave_state_cur.get("farm_lattice")
    probed = await probe_first_empty_plot_seed_tray(
        ctx,
        prior_lattice=(
            prior_lat_probe if isinstance(prior_lat_probe, FarmLatticeState) else None
        ),
        enter_col_head=_reset_and_enter_column_head,
        step_sw=_step_sw_to_next_plot,
        close_panel=_close_farm_if_not_clean_hud,
        clear_last_frame=lambda: ctx.set_module_output(_FARM_LAST_FRAME_KEY, None),
        invalidate_camera=lambda: _invalidate_farm_camera_state(ctx),
    )
    if probed is None:
        return plan_ctx, None

    p_seeds = dict(probed.parsed.get("seed_stock") or {})
    p_full = dict(probed.parsed.get("crop_full_flags") or {})
    _observe_live_stocks_to_ledger(ctx, p_seeds)
    next_plan_ctx = await prepare_plan_fn(
        ctx,
        fresh_factory_fact=fresh_factory_fact,
        seed_factory_mode=seed_factory_mode,
        live_tray_seed_stock=p_seeds,
        live_crop_full_flags=p_full,
    )
    if next_plan_ctx["plant_plan"]:
        return next_plan_ctx, probed

    _close_farm_if_not_clean_hud(
        ctx, probed.frame, label="task:farm_replant_probe:close"
    )
    _invalidate_farm_camera_state(ctx)
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
    return next_plan_ctx, None


async def enter_replant_phase(
    ctx: TaskExecutionContext,
    *,
    prepare_plan_fn: Callable[..., Awaitable[dict[str, Any]]] = prepare_replant_plan,
) -> EntryVerificationResult:
    """补种阶段进场：校验开关/降级、准备规划、必要时补探空地托盘并分流短路/晶格/离线面板。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    farm_cfg = _resolve_farm_cfg(ctx)

    if not farm_cfg.enabled or not (
        farm_cfg.harvest_enabled and farm_cfg.planting_enabled
    ):
        res = FarmReplantResult(
            enabled=farm_cfg.enabled,
            plant_mode=farm_cfg.plant_mode,
            skipped_reason="planting_disabled",
        )
        ctx.set_module_output("island.farm:replant", res)
        return EntryVerificationResult.failed(
            "网页配置农田自动收割与开启种植开关未开启", target_name="农田"
        )

    stage1_farm = _resolve_farm_plots_fact(ctx, farm_cfg)
    if stage1_farm.degraded or ctx.degradation.is_building_degraded("农田"):
        res = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            degraded=True,
            skipped_reason="farm_degraded",
        )
        ctx.set_module_output("island.farm:replant", res)
        return EntryVerificationResult.failed("农田建筑已局部降级", target_name="农田")

    fresh_factory_fact = _resolve_fresh_factory_seed_fact(ctx)
    seed_factory_mode = (
        "reuse_fresh_fact" if fresh_factory_fact is not None else "disabled"
    )
    plan_ctx = await prepare_plan_fn(
        ctx,
        fresh_factory_fact=fresh_factory_fact,
        seed_factory_mode=seed_factory_mode,
    )
    plan_ctx, preopened_empty_plot = await _maybe_probe_empty_plot_seed_tray(
        ctx,
        farm_cfg=farm_cfg,
        stage1_farm=stage1_farm,
        fresh_factory_fact=fresh_factory_fact,
        seed_factory_mode=seed_factory_mode,
        plan_ctx=plan_ctx,
        prepare_plan_fn=prepare_plan_fn,
    )

    if plan_ctx["available_empty"] <= 0 or not plan_ctx["plant_plan"]:
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
        return EntryVerificationResult.ok(
            target_name="农田",
            ocr_summary="farm_replant_short_circuit",
            panel_session={"short_circuit": True, **plan_ctx},
        )

    if _farm_grid.is_live_lattice_walk_supported(ctx):
        prior_lattice = (plan_ctx.get("wave_state") or {}).get("farm_lattice")
        if preopened_empty_plot is None:
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
        return EntryVerificationResult.ok(
            target_name="农田",
            ocr_summary="farm_replant_lattice_ready",
            panel_session={
                "short_circuit": False,
                "all_plots_occupied": False,
                "lattice_walk": True,
                "farm_lattice": (
                    prior_lattice
                    if isinstance(prior_lattice, FarmLatticeState)
                    else None
                ),
                "preopened_empty_plot": preopened_empty_plot,
                "parsed": {},
                **plan_ctx,
            },
        )

    probe = _enter_farm_panel_common(
        ctx,
        purpose="replant",
        open_label="task:farm:open",
    )
    if not probe["ok"]:
        farm_frame = probe["frame"]
        return EntryVerificationResult.failed(
            "点击农田入口后未识别到空地种植面板或作物库存（进场正交验真失败）",
            target_name="农田",
            frame_id=farm_frame.frame_id if farm_frame is not None else "",
        )

    if probe["all_plots_occupied"]:
        return EntryVerificationResult.ok(
            target_name="农田",
            ocr_summary="farm_all_plots_occupied",
            panel_session={
                "short_circuit": True,
                "all_plots_occupied": True,
                **plan_ctx,
            },
        )

    farm_frame = probe["frame"]
    parsed = probe["parsed"]
    _observe_live_stocks_to_ledger(
        ctx, parsed.get("crop_stock"), parsed.get("seed_stock")
    )
    return EntryVerificationResult.ok(
        target_name="农田",
        ocr_summary=parsed["combined_hint"] or "farm_panel_verified",
        frame_id=farm_frame.frame_id if farm_frame is not None else "",
        panel_session={
            "short_circuit": False,
            "all_plots_occupied": False,
            "farm_frame": farm_frame,
            "parsed": parsed,
            **plan_ctx,
        },
    )


__all__ = [
    "enter_replant_phase",
    "prepare_replant_plan",
]
