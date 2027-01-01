"""农田实机晶格单趟随收随种阶段编排模块（Layer 6，ADR-0017 方案 A）。

将原 961 行超长 `_execute_lattice_harvest` 拆分为职责单一、边界清晰、可独立测试的阶段函数：
`init_lattice_harvest_state` → `compute_in_place_growing_yield` / `build_in_place_single_plot_plan` /
`sync_parsed_full_flags` → `harvest_single_mature_plot` / `try_plant_empty_plot_in_place` /
`record_pass1_planted_plot` / `record_growing_plot_observation` → `finalize_lattice_harvest_draft` →
`execute_lattice_harvest`。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    FactScope,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.farm_replant_planner import FarmReplantPlan, plan_farm_replant
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.pipeline_types import (
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import capture_frame, raise_if_interrupted
from backend.vision.ports import CapturedFrame

from .demand import (
    compute_farm_crop_demands_from_table as _compute_farm_crop_demands_from_table,
    extract_physical_stock_farm as _extract_physical_stock_farm,
)
from .grid import FARM_MAX_COLUMNS, FARM_PLOTS_PER_COLUMN, FarmLatticeState
from .harvest_legacy import collect_ledger_growing_yield
from .layout import (
    FACT_FARM_PLOTS,
    FARM_DRAG_STEPS,
    FARM_POST_DRAG_SETTLE_CAP_S,
    FARM_SICKLE_DRAG_DURATION_S,
    _FARM_FRESH_PLANTED_META_KEY,
    _FARM_LAST_FRAME_KEY,
    _FARM_SKIP_GATE_KEY,
    _post_click_settle_s,
    _resolve_projection_farm,
)
from .navigation import (
    _close_farm_if_not_clean_hud,
    _dismiss_shortage_modal_farm,
    _evaluate_farm_plant_evidence,
    _has_crop_cap_toast,
    _inspect_clicked_farm_frame,
    _invalidate_farm_camera_state,
    _is_frame_clean_hud,
    _read_farm_panel_ocr,
    _reset_and_enter_column_head,
    _safe_click_farm,
    _safe_drag_farm,
    _step_sw_to_next_plot,
    drag_seed_to_selected_plot,
)
from .vision import (
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_START_PT,
    _any_crop_full_blocking_harvest,
    _are_all_unlocked_crops_physically_full,
    _extract_farm_plant_ocr_snapshot,
    _is_acceptable_replant_panel,
    _parse_growing_plot_info,
    judge_crop_full,
)
from .wakeup import (
    _load_observed_crop_durations_s,
    _observe_live_stocks_to_ledger,
    _persist_farm_next_mature_at,
    _persist_farm_plots,
    _persist_observed_crop_durations_s,
    _resolve_dynamic_crop_cap,
    _resolve_fresh_factory_seed_fact,
    _resolve_ledger_seed_stock_cap,
)


# ---------------------------------------------------------------------------
# 实机零拖动晶格单趟随收随种（ADR-0017 方案 A）拆解阶段状态与阶段函数
# ---------------------------------------------------------------------------


@dataclass
class LatticeHarvestRunState:
    """实机晶格单趟随收随种运行状态（解耦各阶段函数，消除嵌套闭包巨石）。"""

    proj: Any
    farm_cfg: Any
    farm_plots: Mapping[str, Any]
    growing_yield: dict[str, int]
    yield_per_plot: int
    fresh_factory_fact: dict[str, Any] | None
    seed_stock_cap: int | None
    unlocked_seeds: tuple[str, ...]
    fact_seed_stock: dict[str, int]
    dynamic_crop_cap: int
    in_place_replant_enabled: bool
    existing_plots_raw: dict[str, Any]
    occupied_indices: set[int]
    persisted_prior_growing: dict[str, int]
    lattice: FarmLatticeState
    crop_stock: dict[str, int] = field(default_factory=dict)
    crop_full_flags: dict[str, bool] = field(default_factory=dict)
    seed_stock: dict[str, int] = field(default_factory=dict)
    harvested: int = 0
    preempted_mid_harvest: bool = False
    action_evidences: list[ActionEvidence] = field(default_factory=list)
    no_change_attempts: int = 0
    mature_full_blocked_count: int = 0
    all_crops_full_early_stop: bool = False
    reached_end: bool = False
    crop_bar_fresh: bool = False
    seed_tray_fresh: bool = False
    seed_tray_attempts: int = 0
    planted_records_pass1: list[FarmPlantingRecord] = field(default_factory=list)
    planted_by_crop_pass1: dict[str, int] = field(default_factory=dict)
    out_of_seed_items: set[str] = field(default_factory=set)
    live_red_full_crops: set[str] = field(default_factory=set)
    in_place_no_change: int = 0
    in_place_no_change_limit_hit: bool = False
    released_count_pass1: int = 0
    next_plot_candidate: int = 0
    saved_state_pass1: Mapping[str, Any] = field(default_factory=dict)
    observed_crop_durations_s: dict[str, int] = field(default_factory=dict)
    durations_dirty: bool = False
    fresh_planted_meta: dict[int, tuple[str, int]] = field(default_factory=dict)


def init_lattice_harvest_state(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    ps: Mapping[str, Any],
) -> LatticeHarvestRunState:
    """阶段 1：初始化晶格收割状态、复用新鲜选种厂种子事实并加载历史生长时长与台账。"""
    proj = _resolve_projection_farm(ctx)
    farm_plots = ps.get("farm_plots") or {}
    growing_yield: dict[str, int] = dict(ps.get("growing_yield") or {})
    yield_per_plot = int(
        ps.get("yield_per_plot")
        or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
    )

    fresh_factory_fact = _resolve_fresh_factory_seed_fact(ctx)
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
    dynamic_crop_cap = _resolve_dynamic_crop_cap(ctx, seed_stock_cap=seed_stock_cap)
    if fact_seed_stock and ctx.ledger is not None:
        missing_fact_seeds = {
            k: v for k, v in fact_seed_stock.items() if k not in ctx.ledger.stock
        }
        if missing_fact_seeds:
            _observe_live_stocks_to_ledger(ctx, missing_fact_seeds)

    in_place_replant_enabled = bool(
        farm_cfg.planting_enabled
        and not getattr(ctx, "dry_run", False)
        and not ctx.get_output("_pipeline_dry_run")
    )
    existing_plots_raw: dict[str, Any] = (
        dict(farm_plots) if isinstance(farm_plots, Mapping) else {}
    )
    occupied_indices = {
        int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
    }
    persisted_prior_growing = collect_ledger_growing_yield(
        existing_plots_raw, yield_per_plot
    )
    raw_fresh_meta = ctx.get_module_output(_FARM_FRESH_PLANTED_META_KEY)
    fresh_planted_meta: dict[int, tuple[str, int]] = (
        dict(raw_fresh_meta) if isinstance(raw_fresh_meta, Mapping) else {}
    )

    return LatticeHarvestRunState(
        proj=proj,
        farm_cfg=farm_cfg,
        farm_plots=farm_plots,
        growing_yield=growing_yield,
        yield_per_plot=yield_per_plot,
        fresh_factory_fact=fresh_factory_fact,
        seed_stock_cap=seed_stock_cap,
        unlocked_seeds=unlocked_seeds,
        fact_seed_stock=fact_seed_stock,
        dynamic_crop_cap=dynamic_crop_cap,
        in_place_replant_enabled=in_place_replant_enabled,
        existing_plots_raw=existing_plots_raw,
        occupied_indices=occupied_indices,
        persisted_prior_growing=persisted_prior_growing,
        lattice=FarmLatticeState(
            plots_per_column=FARM_PLOTS_PER_COLUMN,
            max_columns=FARM_MAX_COLUMNS,
        ),
        seed_tray_fresh=bool(fact_seed_stock),
        saved_state_pass1=ctx.runtime_state,
        observed_crop_durations_s=_load_observed_crop_durations_s(ctx),
        fresh_planted_meta=fresh_planted_meta,
    )


def compute_in_place_growing_yield(state: LatticeHarvestRunState) -> dict[str, int]:
    """合并持久化旧台账、当前晶格实测生长块与首趟新种块，计算实时在田预期产额。"""
    obs_growing = state.lattice.growing_yield_by_crop(state.yield_per_plot)
    cur_growing: dict[str, int] = {}
    for c_k in (
        set(state.persisted_prior_growing.keys())
        | set(obs_growing.keys())
        | set(state.planted_by_crop_pass1.keys())
    ):
        base_g = max(
            int(state.persisted_prior_growing.get(c_k, 0)),
            int(obs_growing.get(c_k, 0)),
        )
        cur_growing[c_k] = (
            base_g + int(state.planted_by_crop_pass1.get(c_k, 0)) * state.yield_per_plot
        )
    return cur_growing


def has_potential_in_place_target(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
) -> bool:
    """判定当前配置与需求表下是否存在潜在单趟原地补种目标。"""
    if not state.in_place_replant_enabled or state.in_place_no_change_limit_hit:
        return False
    if state.farm_cfg.plant_mode == "automatic":
        return True
    if state.farm_cfg.plant_mode == "custom":
        return bool(state.farm_cfg.active_crop_targets)
    rigid_gaps, _ = _compute_farm_crop_demands_from_table(
        ctx,
        state.proj,
        crop_stock=state.crop_stock,
        growing_yield=compute_in_place_growing_yield(state),
        yield_per_plot=state.yield_per_plot,
    )
    return bool(rigid_gaps)


def build_in_place_single_plot_plan(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
) -> FarmReplantPlan:
    """构造单块空地实时补种规划（合并物理总库存、实测托盘、需求表与满仓标记）。"""
    physical_stock = _extract_physical_stock_farm(ctx)
    eff_seeds: dict[str, int] = {}
    for crop_name in CANONICAL_CROP_ORDER:
        s_name = f"{crop_name}种子"
        if s_name in state.out_of_seed_items:
            eff_seeds[s_name] = 0
        elif s_name in physical_stock:
            eff_seeds[s_name] = max(0, int(physical_stock[s_name]))
        elif s_name in state.seed_stock:
            eff_seeds[s_name] = max(0, int(state.seed_stock[s_name]))
        elif s_name in state.fact_seed_stock:
            eff_seeds[s_name] = max(0, int(state.fact_seed_stock[s_name]))

    raw_crops: dict[str, int] = dict(state.crop_stock)
    for crop_name in CANONICAL_CROP_ORDER:
        if crop_name in physical_stock:
            raw_crops[crop_name] = max(0, int(physical_stock[crop_name]))

    cur_growing = compute_in_place_growing_yield(state)
    rigid_gaps, item_rank = _compute_farm_crop_demands_from_table(
        ctx,
        state.proj,
        crop_stock=raw_crops,
        growing_yield=cur_growing,
        yield_per_plot=state.yield_per_plot,
    )
    merged_flags = dict(state.crop_full_flags)
    for full_c in state.live_red_full_crops:
        merged_flags[full_c] = True

    eff_unlocked_seeds = state.unlocked_seeds
    if (
        not eff_unlocked_seeds
        and state.farm_cfg.plant_mode == "custom"
        and state.crop_stock
    ):
        eff_unlocked_seeds = tuple(f"{c}种子" for c in state.crop_stock.keys())

    return plan_farm_replant(
        state.proj,
        available_empty_plots=1,
        crop_stock=raw_crops,
        raw_crop_stock=raw_crops,
        seed_stock=eff_seeds,
        growing_yield_by_crop=cur_growing,
        rigid_farm_crop_gaps=rigid_gaps,
        item_best_source_rank=item_rank,
        crop_full_flags=merged_flags,
        seed_stock_cap=state.seed_stock_cap,
        unlocked_seeds=eff_unlocked_seeds or None,
    )


def sync_parsed_full_flags(
    state: LatticeHarvestRunState,
    parsed_map: Mapping[str, Any] | None,
) -> None:
    """将面板 OCR 读出的红条满仓标记与动态上限满仓判定同步至运行状态。"""
    if not parsed_map:
        return
    for c_k, is_red in (parsed_map.get("crop_full_flags") or {}).items():
        clean_ck = str(c_k)
        state.crop_full_flags[clean_ck] = bool(is_red)
        if is_red:
            state.live_red_full_crops.add(clean_ck)
    for c_k, live_qty in (parsed_map.get("crop_stock") or {}).items():
        clean_ck = str(c_k)
        if judge_crop_full(
            clean_ck,
            crop_owned=int(live_qty),
            red_bar_full=clean_ck in state.live_red_full_crops,
            crop_cap=state.dynamic_crop_cap,
        ):
            state.live_red_full_crops.add(clean_ck)


def _merge_plot_ocr_caches(
    state: LatticeHarvestRunState,
    parsed: Mapping[str, Any] | None,
    *,
    plot_state: str,
) -> None:
    if parsed is None:
        return
    if parsed.get("crop_stock"):
        state.crop_stock.update(parsed["crop_stock"])
        state.crop_bar_fresh = True
    if parsed.get("crop_full_flags"):
        state.crop_full_flags.update(parsed["crop_full_flags"])
    if parsed.get("seed_stock"):
        state.seed_stock.update(parsed["seed_stock"])
    if parsed.get("seed_tray_observed"):
        state.seed_tray_fresh = True
    elif plot_state == "empty" and parsed.get("is_live_plant_prompt"):
        state.seed_tray_attempts += 1


async def record_pass1_planted_plot(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    plot_num: int,
    rec: Any,
    crop_name: str,
    seed_item: str,
    post_parsed: Mapping[str, Any],
) -> None:
    """单块原地补种落盘、释放已收割旧台账并同步生长倒计时与账本增量。"""
    rec.status = "planted"
    rec.crop_name = crop_name
    if seed_item in state.seed_stock:
        state.seed_stock[seed_item] = max(0, int(state.seed_stock[seed_item]) - 1)
    if seed_item in state.fact_seed_stock:
        state.fact_seed_stock[seed_item] = max(
            0, int(state.fact_seed_stock[seed_item]) - 1
        )

    remove_batch: list[int] = []
    in_prog_patch: dict[str, int] = {crop_name: state.yield_per_plot}
    if state.released_count_pass1 < state.harvested and state.existing_plots_raw:
        sorted_existing = sorted(
            state.existing_plots_raw.values(),
            key=lambda item: (
                int(item.get("plantedAt") or 0),
                int(item.get("plotIndex", 0)),
            ),
        )
        oldest = sorted_existing[0]
        old_pidx = int(oldest.get("plotIndex", 0))
        remove_batch.append(old_pidx)
        old_crop = str(oldest.get("crop", "") or "").strip()
        if old_crop:
            state.persisted_prior_growing[old_crop] = max(
                0,
                int(state.persisted_prior_growing.get(old_crop, 0))
                - state.yield_per_plot,
            )
            in_prog_patch[old_crop] = (
                in_prog_patch.get(old_crop, 0) - state.yield_per_plot
            )
        state.existing_plots_raw.pop(str(old_pidx), None)
        state.occupied_indices.discard(old_pidx)
        state.released_count_pass1 += 1

    while state.next_plot_candidate in state.occupied_indices:
        state.next_plot_candidate += 1
    pidx = state.next_plot_candidate
    state.occupied_indices.add(pidx)
    ts_ms = live_now_ms(ctx)  # type: ignore[arg-type]
    _post_crop, post_rem_s = _parse_growing_plot_info(
        str(post_parsed.get("header_text") or "")
    )
    mature_at_ms: int | None = None
    if post_rem_s > 0:
        mature_at_ms = ts_ms + int(post_rem_s) * 1000
        state.observed_crop_durations_s[crop_name] = int(post_rem_s)
        state.durations_dirty = True
        state.fresh_planted_meta.pop(plot_num, None)
    elif state.observed_crop_durations_s.get(crop_name, 0) > 0:
        dur_s = int(state.observed_crop_durations_s[crop_name])
        mature_at_ms = ts_ms + dur_s * 1000
        state.fresh_planted_meta[plot_num] = (crop_name, ts_ms)
    else:
        state.fresh_planted_meta[plot_num] = (crop_name, ts_ms)

    rec.observed_at_ms = ts_ms
    rec.mature_at_ms = mature_at_ms
    rec.remaining_s = (
        max(0, int((mature_at_ms - ts_ms) // 1000)) if mature_at_ms is not None else 0
    )
    plot_payload: dict[str, Any] = {
        "plotIndex": pidx,
        "crop": crop_name,
        "plantedAt": ts_ms,
    }
    if mature_at_ms is not None:
        plot_payload["matureAt"] = mature_at_ms
    state.existing_plots_raw[str(pidx)] = plot_payload
    state.saved_state_pass1 = await _persist_farm_plots(
        ctx,
        {pidx: plot_payload},
        remove_plots=remove_batch if remove_batch else None,
        now_ms=ts_ms,
    )
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta(
            {seed_item: -1},
            in_progress_deltas=in_prog_patch,
        )
    state.planted_records_pass1.append(
        FarmPlantingRecord(
            plot_index=pidx,
            crop=crop_name,
            seed_item=seed_item,
            planted_at_ms=ts_ms,
        )
    )
    state.planted_by_crop_pass1[crop_name] = (
        state.planted_by_crop_pass1.get(crop_name, 0) + 1
    )


async def try_plant_empty_plot_in_place(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    plot_num: int,
    rec: Any,
    cur_open_frame: CapturedFrame,
    cur_parsed: Mapping[str, Any],
) -> CapturedFrame | None:
    """尝试在当前已选中的空耕地原地单块补种（支持缺种/满仓 toast 跳过切换下一目标）。"""
    if not has_potential_in_place_target(ctx, state) or ctx.should_preempt():
        return cur_open_frame
    sync_parsed_full_flags(state, cur_parsed)

    frame_now: CapturedFrame | None = cur_open_frame
    parsed_now: Mapping[str, Any] = cur_parsed
    current_tray_page = 0

    while not state.in_place_no_change_limit_hit and not ctx.should_preempt():
        single_plan = build_in_place_single_plot_plan(ctx, state)
        if not single_plan.plant_sequence:
            break
        crop_name, seed_item = single_plan.plant_sequence[0]
        pre_snapshot = _extract_farm_plant_ocr_snapshot(parsed_now, seed_item)
        current_tray_page, post_frame = drag_seed_to_selected_plot(
            ctx,
            crop_name=crop_name,
            unlocked_seeds=state.unlocked_seeds,
            current_tray_page=current_tray_page,
            label=f"task:farm_plant:{crop_name}:plot_{plot_num}",
        )
        frame_now = post_frame

        post_is_clean_hud = _is_frame_clean_hud(ctx, post_frame)
        if not post_is_clean_hud and _dismiss_shortage_modal_farm(
            ctx, post_frame, label="task:farm_plant:shortage_close"
        ):
            state.out_of_seed_items.add(seed_item)
            state.seed_stock[seed_item] = 0
            continue

        auto_returned, post_parsed, _planted_cnt, ev = _evaluate_farm_plant_evidence(
            ctx,
            post_frame=post_frame,
            crop_name=crop_name,
            seed_item=seed_item,
            pre_snapshot=pre_snapshot,
            planned_count=1,
            is_z_sweep=False,
        )
        if not auto_returned and _has_crop_cap_toast(ctx, post_frame):
            state.live_red_full_crops.add(crop_name)
            state.crop_full_flags[crop_name] = True
            continue

        if ev is None:
            state.in_place_no_change += 1
            if state.in_place_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                state.in_place_no_change_limit_hit = True
            break

        state.in_place_no_change = 0
        state.action_evidences.append(ev)
        sync_parsed_full_flags(state, post_parsed)
        await record_pass1_planted_plot(
            ctx,
            state,
            plot_num=plot_num,
            rec=rec,
            crop_name=crop_name,
            seed_item=seed_item,
            post_parsed=post_parsed,
        )
        if auto_returned:
            frame_now = None
        break

    return frame_now


async def _reopen_centered_plot_for_plant(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    plot_num: int,
    rec: Any,
) -> CapturedFrame | None:
    """单块收割后自动退回主界面且存在待播目标时，轻点居中焦点 (447, 875) 原地重开补种。"""
    pre_plan = build_in_place_single_plot_plan(ctx, state)
    need_reopen = bool(pre_plan.plant_sequence) or (
        not state.seed_tray_fresh
        and state.seed_tray_attempts < 2
        and not pre_plan.all_targets_full
        and not state.fact_seed_stock
    )
    if not need_reopen:
        return None
    reopen_settle = _post_click_settle_s(ctx)
    _safe_click_farm(
        ctx,
        FARM_SELECTED_PLOT_CENTER_PT[0],
        FARM_SELECTED_PLOT_CENTER_PT[1],
        label=f"task:farm_harvest:reopen_for_plant:plot_{plot_num}",
        settle_s=(min(reopen_settle, 0.14) if reopen_settle > 0.0 else 0.0),
    )
    reopen_frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, reopen_frame)
    reopen_st, reopen_frame, reopen_parsed = _inspect_clicked_farm_frame(
        ctx,
        reopen_frame,
        read_crop_bar=not state.crop_bar_fresh,
        read_seed_tray=(not state.seed_tray_fresh and state.seed_tray_attempts < 2),
    )
    _merge_plot_ocr_caches(state, reopen_parsed, plot_state=reopen_st)
    if reopen_st == "empty" and reopen_frame is not None and reopen_parsed is not None:
        return await try_plant_empty_plot_in_place(
            ctx,
            state,
            plot_num=plot_num,
            rec=rec,
            cur_open_frame=reopen_frame,
            cur_parsed=reopen_parsed,
        )
    if reopen_st in ("mature", "growing") and reopen_frame is not None:
        return reopen_frame
    return None


async def harvest_single_mature_plot(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    plot_num: int,
    rec: Any,
    open_frame: CapturedFrame,
    parsed: Mapping[str, Any],
) -> CapturedFrame | None:
    """收割单块已成熟农田并在收割变空后无缝衔接原地补种（ADR-0017 方案 A）。"""
    if not state.farm_cfg.harvest_enabled:
        return open_frame

    pre_crop_total = sum(dict(parsed.get("crop_stock") or state.crop_stock).values())
    harvest_settle = _post_click_settle_s(ctx)
    _safe_drag_farm(
        ctx,
        FARM_SICKLE_DRAG_START_PT[0],
        FARM_SICKLE_DRAG_START_PT[1],
        FARM_SELECTED_PLOT_CENTER_PT[0],
        FARM_SELECTED_PLOT_CENTER_PT[1],
        label=f"task:farm_harvest:single:plot_{plot_num}",
        duration_s=FARM_SICKLE_DRAG_DURATION_S,
        steps=FARM_DRAG_STEPS,
        settle_s=(
            min(harvest_settle, FARM_POST_DRAG_SETTLE_CAP_S)
            if harvest_settle > 0.0
            else 0.0
        ),
    )
    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
    auto_returned = _is_frame_clean_hud(ctx, post_frame)
    harvested_this_plot = False
    post_parsed_for_plant: Mapping[str, Any] = {}
    next_open_frame: CapturedFrame | None = open_frame

    if auto_returned:
        state.harvested += 1
        harvested_this_plot = True
        state.crop_bar_fresh = False
        rec.status = "empty"
        next_open_frame = None
        state.action_evidences.append(
            ActionEvidence(
                kind="farm_harvest_single_plot",
                summary=f"农田单块收割完成并自动退回主界面（#{plot_num}号田）",
                before="farm_harvest_prompt",
                after="clean_hud",
                delta=1,
                frame_id=post_frame.frame_id,
            )
        )
    else:
        next_open_frame = post_frame
        post_parsed = _read_farm_panel_ocr(
            ctx,
            post_frame,
            read_crop_bar=True,
            read_seed_tray=(
                not state.seed_tray_fresh and state.seed_tray_attempts < 2
            ),
        )
        post_parsed_for_plant = post_parsed
        if post_parsed.get("crop_stock"):
            state.crop_stock.update(post_parsed["crop_stock"])
            state.crop_bar_fresh = True
        if post_parsed.get("seed_tray_observed"):
            state.seed_tray_fresh = True
        elif post_parsed.get("is_live_plant_prompt"):
            state.seed_tray_attempts += 1
        if post_parsed.get("seed_stock"):
            state.seed_stock.update(post_parsed["seed_stock"])
        _observe_live_stocks_to_ledger(
            ctx,
            post_parsed.get("crop_stock"),
            post_parsed.get("seed_stock"),
        )
        if post_parsed.get("crop_full_flags"):
            state.crop_full_flags.update(post_parsed["crop_full_flags"])
        post_crop_total = sum(dict(post_parsed.get("crop_stock") or {}).values())
        crop_delta = max(0, post_crop_total - pre_crop_total)
        still_harvest = bool(post_parsed.get("is_live_harvest_prompt"))
        if crop_delta > 0 or not still_harvest:
            state.harvested += 1
            harvested_this_plot = True
            rec.status = "empty"
            state.action_evidences.append(
                ActionEvidence(
                    kind="farm_harvest_single_plot",
                    summary=f"农田单块收割完成（#{plot_num}号田，作物+{crop_delta}）",
                    before=pre_crop_total,
                    after=post_crop_total,
                    delta=max(1, crop_delta),
                    frame_id=post_frame.frame_id,
                )
            )
        elif _has_crop_cap_toast(ctx, post_frame) or _any_crop_full_blocking_harvest(
            state.crop_stock,
            state.crop_full_flags,
            state.farm_plots,
            state.dynamic_crop_cap,
        ):
            rec.status = "mature_full_blocked"
            state.mature_full_blocked_count += 1
        else:
            rec.status = "mature_full_blocked"
            state.no_change_attempts += 1

    if (
        harvested_this_plot
        and has_potential_in_place_target(ctx, state)
        and not ctx.should_preempt()
    ):
        if next_open_frame is not None and _is_acceptable_replant_panel(
            post_parsed_for_plant
        ):
            return await try_plant_empty_plot_in_place(
                ctx,
                state,
                plot_num=plot_num,
                rec=rec,
                cur_open_frame=next_open_frame,
                cur_parsed=post_parsed_for_plant,
            )
        if next_open_frame is None:
            return await _reopen_centered_plot_for_plant(
                ctx, state, plot_num=plot_num, rec=rec
            )
    return next_open_frame


def record_growing_plot_observation(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    plot_num: int,
    rec: Any,
    parsed: Mapping[str, Any],
) -> None:
    """记录生长中田块倒计时并结合新种元数据自学习该品种真实生长耗时。"""
    crop_name, rem_s = _parse_growing_plot_info(str(parsed.get("header_text") or ""))
    obs_ms = live_now_ms(ctx)  # type: ignore[arg-type]
    rec.status = "growing"
    if crop_name:
        rec.crop_name = crop_name
    rec.remaining_s = rem_s
    rec.observed_at_ms = obs_ms
    if rem_s > 0:
        rec.mature_at_ms = obs_ms + int(rem_s) * 1000
        prior_fresh = state.fresh_planted_meta.pop(plot_num, None)
        if prior_fresh is not None:
            p_crop, p_ts = prior_fresh
            if (not crop_name or crop_name == p_crop) and (
                0 <= obs_ms - int(p_ts) <= 86_400_000
            ):
                learned_s = int(round((obs_ms - int(p_ts)) / 1000.0)) + int(rem_s)
                if learned_s > 0:
                    state.observed_crop_durations_s[p_crop] = learned_s
                    state.durations_dirty = True
    else:
        rec.mature_at_ms = None


def _build_lattice_harvest_event(
    state: LatticeHarvestRunState,
) -> TaskEventContribution | None:
    planted_count = len(state.planted_records_pass1)
    if state.harvested > 0 and planted_count > 0:
        return TaskEventContribution(
            module="农田",
            status="success",
            title="农田单趟收割并补种完成",
            desc=f"农田收割 {state.harvested} 块，原地补种 {planted_count} 块",
            meta={
                "harvestedPlots": state.harvested,
                "plantedPlots": planted_count,
                "plantedByCrop": dict(state.planted_by_crop_pass1),
            },
        )
    if planted_count > 0:
        return TaskEventContribution(
            module="农田",
            status="success",
            title="农田单趟原地补种完成",
            desc=f"农田原地补种 {planted_count} 块",
            meta={
                "plantedPlots": planted_count,
                "plantedByCrop": dict(state.planted_by_crop_pass1),
            },
        )
    if state.harvested > 0:
        return TaskEventContribution(
            module="农田",
            status="success",
            title="农田成熟收割完成",
            desc=f"农田收割 {state.harvested} 块",
            meta={"harvestedPlots": state.harvested},
        )
    return None


async def finalize_lattice_harvest_draft(
    ctx: TaskExecutionContext,
    state: LatticeHarvestRunState,
    *,
    task_id: str,
) -> TaskExecutionDraft:
    """阶段收尾：持久化自学习时长、刷新跳过门禁/WAVE 事实/波次态/账本并构造执行草稿。"""
    _invalidate_farm_camera_state(ctx)

    if state.durations_dirty:
        await _persist_observed_crop_durations_s(ctx, state.observed_crop_durations_s)
    ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, state.fresh_planted_meta)

    observed_growing_yield = state.lattice.growing_yield_by_crop(state.yield_per_plot)
    for c_k in (
        set(state.persisted_prior_growing.keys())
        | set(observed_growing_yield.keys())
        | set(state.planted_by_crop_pass1.keys())
    ):
        state.growing_yield[c_k] = (
            max(
                int(state.persisted_prior_growing.get(c_k, 0)),
                int(observed_growing_yield.get(c_k, 0)),
            )
            + int(state.planted_by_crop_pass1.get(c_k, 0)) * state.yield_per_plot
        )

    planted_count_pass1 = len(state.planted_records_pass1)
    total_empty_after = len(state.lattice.empty_plots())
    pre_harvest_empty = max(0, total_empty_after + planted_count_pass1 - state.harvested)
    locked_plots_skipped = 1 if state.lattice.locked_plot_num is not None else 0
    seed_tray_observed = bool(state.seed_stock)

    unlocked_now = state.lattice.unlocked_plots()
    next_mature_at_ms = state.lattice.earliest_mature_at_ms()
    all_plots_known_growing = bool(
        unlocked_now
        and not state.preempted_mid_harvest
        and not state.all_crops_full_early_stop
        and total_empty_after == 0
        and state.mature_full_blocked_count == 0
        and next_mature_at_ms is not None
        and all(
            p.status in ("growing", "planted")
            and p.mature_at_ms is not None
            and int(p.mature_at_ms) > 0
            for p in unlocked_now
        )
    )
    if (
        not state.preempted_mid_harvest
        and str(getattr(ctx, "current_task_id", "") or "") != "island.farm:replant"
    ):
        await _persist_farm_next_mature_at(ctx, next_mature_at_ms)

    ctx.set_module_output(
        _FARM_SKIP_GATE_KEY,
        {
            "epoch": ctx.epoch,
            "invalidated": False,
            "all_plots_known_growing": all_plots_known_growing,
            "next_mature_at_ms": next_mature_at_ms,
            "plot_count": len(unlocked_now),
            "crop_stock": dict(state.crop_stock),
            "crop_full_flags": dict(state.crop_full_flags),
            "seed_stock": dict(state.seed_stock),
            "growing_yield": dict(state.growing_yield),
            "farm_lattice": state.lattice,
        },
    )

    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=state.harvested,
        empty_plots=pre_harvest_empty,
        crop_stock=state.crop_stock,
        seed_stock=state.seed_stock,
        growing_crop_yield_from_ledger=state.growing_yield,
        degraded=False,
        crop_full_flags=state.crop_full_flags,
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
                "emptyPlots": pre_harvest_empty,
                "harvestedPlots": state.harvested,
                "plantedInPlacePlots": planted_count_pass1,
                "availableEmpty": total_empty_after,
                "discoveredUnlockedPlots": len(unlocked_now),
                "growingPlots": len(state.lattice.growing_plots()),
                "fullCrops": sorted(k for k, v in state.crop_full_flags.items() if v),
                "lockedPlotsSkipped": locked_plots_skipped,
                "seedTrayObserved": seed_tray_observed,
                "allCropsFullEarlyStop": state.all_crops_full_early_stop,
            },
        )

    persisted_plots_map = dict(
        state.saved_state_pass1.get("farmPlots") or state.existing_plots_raw
    )
    full_crops_tuple = tuple(
        sorted(
            {k for k, v in state.crop_full_flags.items() if v}
            | state.live_red_full_crops
        )
    )
    ctx.set_module_output("island.farm:harvest", snap)
    ctx.set_module_output(
        FARM_WAVE_STATE_KEY,
        {
            "remaining_empty": total_empty_after,
            "initial_available_empty": total_empty_after + planted_count_pass1,
            "harvest_released": bool(state.harvested <= state.released_count_pass1),
            "harvest_released_count": state.released_count_pass1,
            "replant_runs": 0,
            "growing_applied": True,
            "harvest_ref": id(snap),
            "farm_lattice": state.lattice,
            "seed_tray_observed": seed_tray_observed,
            "seed_tray_probed_in_pass1": bool(state.seed_tray_attempts > 0),
            "pass1_planted_records": tuple(state.planted_records_pass1),
            "pass1_planted_by_crop": dict(state.planted_by_crop_pass1),
            "pass1_full_crops": full_crops_tuple,
            "pass1_dynamic_crop_cap": state.dynamic_crop_cap,
            "pass1_persisted_farm_plots": persisted_plots_map,
            "next_mature_at_ms": next_mature_at_ms,
            "all_plots_known_growing": all_plots_known_growing,
            "all_crops_full_early_stop": state.all_crops_full_early_stop,
        },
    )
    if state.planted_records_pass1:
        ctx.set_module_output(
            "island.farm:replant",
            FarmReplantResult(
                enabled=True,
                plant_mode=state.farm_cfg.plant_mode,
                available_empty_plots=total_empty_after + planted_count_pass1,
                planted_records=tuple(state.planted_records_pass1),
                planted_by_crop=dict(state.planted_by_crop_pass1),
                persisted_farm_plots=persisted_plots_map,
                replant_strategy="single_pass_in_place",
                seed_factory_mode=(
                    "reuse_fresh_fact"
                    if state.fresh_factory_fact is not None
                    else "disabled"
                ),
                dynamic_crop_cap=state.dynamic_crop_cap,
                full_crops=full_crops_tuple,
            ),
        )
    else:
        ctx.set_module_output("island.farm:replant", None)
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)

    if ctx.ledger is not None:
        merged_stock = dict(ctx.ledger.stock)
        merged_stock.update(state.crop_stock)
        if state.seed_stock:
            merged_stock.update(state.seed_stock)
        ctx.ledger.set_inventory_snapshot(
            stock=merged_stock,
            in_progress=dict(ctx.ledger.in_progress),
        )

    made_progress_pass1 = state.harvested > 0 or planted_count_pass1 > 0
    verified_noop = False
    verified_noop_reason = ""
    if not made_progress_pass1:
        verified_noop = True
        if state.all_crops_full_early_stop:
            verified_noop_reason = (
                "检查第1块农田时确认全部已解锁农作物均已满仓，停止巡检后续农田"
            )
        elif not state.farm_cfg.harvest_enabled:
            verified_noop_reason = "农田自动收割开关未开启"
        elif state.mature_full_blocked_count > 0:
            verified_noop_reason = "农作物满仓导致熟田暂无法收割入仓，静默跳过"
        else:
            verified_noop_reason = "农田当前无成熟地块需收割"

    event = _build_lattice_harvest_event(state)
    if state.preempted_mid_harvest:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=made_progress_pass1,
            action_evidences=state.action_evidences,
            resume_context={
                "harvested_plots": state.harvested,
                "planted_plots": planted_count_pass1,
            },
            event=event,
        )

    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=made_progress_pass1,
        action_evidences=state.action_evidences,
        verified_noop=verified_noop,
        verified_noop_reason=verified_noop_reason,
        no_change_attempts=state.no_change_attempts,
        unmet_goal_without_progress=False,
        event=event,
    )


async def execute_lattice_harvest(
    ctx: TaskExecutionContext,
    *,
    farm_cfg: Any,
    ps: Mapping[str, Any],
    task_id: str,
) -> TaskExecutionDraft:
    """实机零拖动 1 号田锚定 + HUD 复位换排 + 单趟随收随种主路径（ADR-0017 方案 A）。"""
    state = init_lattice_harvest_state(ctx, farm_cfg=farm_cfg, ps=ps)

    for col in range(FARM_MAX_COLUMNS):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if col == 0:
            plot_state = str(ps.get("plot1_state") or "unknown")
            frame: CapturedFrame | None = ps.get("plot1_frame")
            parsed: dict[str, Any] | None = dict(ps.get("plot1_parsed") or {})
        else:
            plot_state, frame, parsed = _reset_and_enter_column_head(
                ctx,
                col=col,
                label_prefix="task:farm_harvest",
                read_crop_bar=not state.crop_bar_fresh,
                read_seed_tray=(
                    not state.seed_tray_fresh and state.seed_tray_attempts < 2
                ),
            )
            if plot_state not in ("mature", "empty", "growing") or frame is None:
                state.lattice.mark_locked(col, 0)
                state.reached_end = True
                break

        open_frame: CapturedFrame | None = frame
        for row_in_col in range(FARM_PLOTS_PER_COLUMN):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            plot_num = col * FARM_PLOTS_PER_COLUMN + row_in_col + 1
            if row_in_col > 0:
                plot_state, frame, parsed = _step_sw_to_next_plot(
                    ctx,
                    current_frame=open_frame,
                    label=f"task:farm_harvest:plot_{plot_num}",
                    read_crop_bar=not state.crop_bar_fresh,
                    read_seed_tray=(
                        not state.seed_tray_fresh and state.seed_tray_attempts < 2
                    ),
                )
                open_frame = frame
                if plot_state not in ("mature", "empty", "growing") or frame is None:
                    state.lattice.mark_locked(col, row_in_col)
                    open_frame = None
                    state.reached_end = True
                    break

            rec = state.lattice.get_or_create(col, row_in_col)
            _merge_plot_ocr_caches(state, parsed, plot_state=plot_state)

            # 第 1 块农田确认全部已解锁作物物理满仓时立即早停，不再巡检后续地块
            if (
                col == 0
                and row_in_col == 0
                and _are_all_unlocked_crops_physically_full(
                    state.crop_stock,
                    state.crop_full_flags,
                    dynamic_crop_cap=state.dynamic_crop_cap,
                    unlocked_seeds=state.unlocked_seeds,
                )
            ):
                sync_parsed_full_flags(state, parsed)
                if plot_state == "mature":
                    rec.status = "mature_full_blocked"
                    state.mature_full_blocked_count += 1
                elif plot_state == "growing" and parsed is not None:
                    crop_name, rem_s = _parse_growing_plot_info(
                        str(parsed.get("header_text") or "")
                    )
                    obs_ms = live_now_ms(ctx)  # type: ignore[arg-type]
                    rec.status = "growing"
                    if crop_name:
                        rec.crop_name = crop_name
                    rec.remaining_s = rem_s
                    rec.observed_at_ms = obs_ms
                    rec.mature_at_ms = (
                        obs_ms + int(rem_s) * 1000 if rem_s > 0 else None
                    )
                elif plot_state == "empty":
                    rec.status = "empty"
                state.all_crops_full_early_stop = True
                state.reached_end = True
                break

            if plot_state == "mature" and open_frame is not None and parsed is not None:
                open_frame = await harvest_single_mature_plot(
                    ctx,
                    state,
                    plot_num=plot_num,
                    rec=rec,
                    open_frame=open_frame,
                    parsed=parsed,
                )
            elif plot_state == "growing" and parsed is not None:
                record_growing_plot_observation(
                    ctx, state, plot_num=plot_num, rec=rec, parsed=parsed
                )
            elif plot_state == "empty":
                rec.status = "empty"
                if (
                    open_frame is not None
                    and parsed is not None
                    and has_potential_in_place_target(ctx, state)
                    and not ctx.should_preempt()
                ):
                    open_frame = await try_plant_empty_plot_in_place(
                        ctx,
                        state,
                        plot_num=plot_num,
                        rec=rec,
                        cur_open_frame=open_frame,
                        cur_parsed=parsed,
                    )

            if ctx.should_preempt():
                state.preempted_mid_harvest = True
                break

        if open_frame is not None:
            _close_farm_if_not_clean_hud(
                ctx, open_frame, label=f"task:farm_harvest:col{col}_close"
            )
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
        if state.reached_end or state.preempted_mid_harvest:
            break

    return await finalize_lattice_harvest_draft(ctx, state, task_id=task_id)


__all__ = [
    "LatticeHarvestRunState",
    "build_in_place_single_plot_plan",
    "compute_in_place_growing_yield",
    "execute_lattice_harvest",
    "finalize_lattice_harvest_draft",
    "harvest_single_mature_plot",
    "has_potential_in_place_target",
    "init_lattice_harvest_state",
    "record_growing_plot_observation",
    "record_pass1_planted_plot",
    "sync_parsed_full_flags",
    "try_plant_empty_plot_in_place",
]
