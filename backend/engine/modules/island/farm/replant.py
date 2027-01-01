"""农田补种短路收敛、三策略播种执行与收尾阶段模块（Layer 6）。

将原 1,000 行超长 `_execute_replant_phase` 拆解为职责清晰、可独立测试的阶段函数：
- 零点击短路：`handle_no_empty_plots_short_circuit`、`handle_empty_plan_short_circuit`；
- 实时复筛与落盘：`filter_live_full_crops_from_plan`、`record_replant_planted_plots`；
- 三路播种执行：`execute_lattice_walk_replant`、`execute_single_crop_z_sweep_replant`、
  `execute_mixed_per_plot_replant`；
- 统一收尾与主入口：`finalize_replant_phase_draft`、`execute_replant_phase`。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    EntryVerificationResult,
    FinishScope,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.farm_replant_planner import FarmReplantPlan
from backend.engine.pipeline_types import FarmPlantingRecord, FarmReplantResult
from backend.engine.recipe_dag import DEFAULT_CROP_YIELD_PER_PLOT
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import capture_frame, raise_if_interrupted
from backend.vision.ports import CapturedFrame

from .demand import (
    sync_farm_seed_demands_to_table as _sync_farm_seed_demands_to_table,
)
from .grid import (
    FARM_MAX_COLUMNS,
    FARM_PLOTS_PER_COLUMN,
    FarmLatticeState,
    PreopenedEmptyPlot,
    walk_lattice_empty_plots,
)
from .layout import (
    _FARM_FRESH_PLANTED_META_KEY,
    _FARM_LAST_FRAME_KEY,
    _FARM_SKIP_GATE_KEY,
    _resolve_farm_cfg,
)
from .navigation import (
    _close_farm_if_not_clean_hud,
    _dismiss_shortage_modal_farm,
    _drag_z_sweep_from,
    _enter_farm_panel_common,
    _evaluate_farm_plant_evidence,
    _has_crop_cap_toast,
    _invalidate_farm_camera_state,
    _is_frame_clean_hud,
    _reset_and_enter_column_head,
    _step_sw_to_next_plot,
    _swipe_seed_tray_to_page,
    drag_seed_to_selected_plot,
)
from .vision import (
    FARM_SEED_TRAY_LAYOUT,
    FARM_SICKLE_Z_PATH_PRIMARY,
    _extract_farm_plant_ocr_snapshot,
    _parse_growing_plot_info,
    judge_crop_full,
    seed_tray_slot_position,
)
from .wakeup import (
    _load_observed_crop_durations_s,
    _observe_live_stocks_to_ledger,
    _persist_farm_plots,
    _persist_observed_crop_durations_s,
    _resolve_dynamic_crop_cap,
    _resolve_farm_plots_fact,
)


# ---------------------------------------------------------------------------
# 补种执行阶段状态与拆解阶段函数（原 1,000 行 _execute_replant_phase 拆分）
# ---------------------------------------------------------------------------


@dataclass
class ReplantRunState:
    """补种主执行路径运行态（在晶格步进、Z 字全扫与逐块混种间显式传递状态）。"""

    farm_cfg: Any
    wave_state: dict[str, Any]
    available_empty: int
    replant_plan: FarmReplantPlan | None
    plant_plan: list[tuple[str, str]]
    missing_seeds: dict[str, int]
    rigid_missing_seeds: dict[str, int]
    idle_missing_seeds: dict[str, int]
    rigid_gap_crops: frozenset[str]
    released_in_progress_deltas: dict[str, int]
    yield_per_plot: int
    unlocked_seeds: tuple[str, ...]
    seed_factory_mode: str
    dynamic_crop_cap: int
    full_crops_set: set[str]
    live_red_full_crops: set[str]
    occupied_indices: set[int]
    pending_removes: list[int]
    saved_state: Mapping[str, Any]
    observed_crop_durations_s: dict[str, int]
    fresh_planted_meta: dict[int, tuple[str, int]]
    active_lattice_map: FarmLatticeState | None
    planted_records_now: list[FarmPlantingRecord] = field(default_factory=list)
    planted_by_crop_now: dict[str, int] = field(default_factory=dict)
    action_evidences: list[ActionEvidence] = field(default_factory=list)
    preempted_now: bool = False
    consecutive_no_change: int = 0
    no_change_limit_hit: bool = False
    current_tray_page: int = 0
    out_of_seed_items: set[str] = field(default_factory=set)
    used_strategy: str = "mixed_per_plot"
    panel_auto_returned: bool = False
    next_plot_candidate: int = 0
    durations_dirty: bool = False


def handle_no_empty_plots_short_circuit(
    ctx: TaskExecutionContext,
    *,
    task_id: str,
    farm_cfg: Any,
    wave_state: Mapping[str, Any],
    available_empty: int,
    all_plots_occupied: bool,
    existing_plots_raw: Mapping[str, Any],
    seed_factory_mode: str,
    dynamic_crop_cap: int,
    full_crops_set: set[str],
    pass1_planted_records: tuple[FarmPlantingRecord, ...],
    pass1_planted_by_crop: Mapping[str, int],
) -> TaskExecutionDraft:
    """短路路径 1：无空地（含首趟原地已种完或全田生长中）——清空 farm 需求行并零点击收敛。"""
    _sync_farm_seed_demands_to_table(
        ctx,
        task_id=task_id,
        missing_seeds={},
        remaining_empty=0,
        use_seed_factory_on_shortage=farm_cfg.use_seed_factory_on_shortage,
        full_crops=full_crops_set,
    )

    init_avail_empty = int(
        wave_state.get(
            "initial_available_empty",
            len(pass1_planted_records)
            if pass1_planted_records
            else (0 if available_empty <= 0 else available_empty),
        )
    )
    res = FarmReplantResult(
        enabled=True,
        plant_mode=farm_cfg.plant_mode,
        available_empty_plots=init_avail_empty,
        planted_records=pass1_planted_records,
        planted_by_crop=dict(pass1_planted_by_crop),
        skipped_reason=(
            "planted_in_single_pass"
            if pass1_planted_records
            else ("all_plots_occupied" if all_plots_occupied else "no_empty_plots")
        ),
        persisted_farm_plots=dict(existing_plots_raw),
        replant_strategy=(
            "single_pass_in_place" if pass1_planted_records else "short_circuit"
        ),
        seed_factory_mode=seed_factory_mode,
        dynamic_crop_cap=dynamic_crop_cap,
        full_crops=tuple(sorted(full_crops_set)),
        missing_seeds={},
    )
    if ctx.get_module_output("island.farm:replant") is None or pass1_planted_records:
        ctx.set_module_output("island.farm:replant", res)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=False,
        action_evidences=(),
        verified_noop=True,
        verified_noop_reason=(
            "农田首趟已完成全部原地补种，二趟零点击收敛"
            if pass1_planted_records
            else "农田当前无空余耕地可补种"
        ),
    )


async def handle_empty_plan_short_circuit(
    ctx: TaskExecutionContext,
    *,
    task_id: str,
    farm_cfg: Any,
    wave_state: dict[str, Any],
    available_empty: int,
    existing_plots_raw: Mapping[str, Any],
    removed_plot_ids: list[int],
    released_in_progress_deltas: Mapping[str, int],
    missing_seeds: Mapping[str, int],
    rigid_missing_seeds: Mapping[str, int],
    idle_missing_seeds: Mapping[str, int],
    seed_factory_mode: str,
    dynamic_crop_cap: int,
    full_crops_set: set[str],
    all_targets_full: bool,
) -> TaskExecutionDraft:
    """短路路径 2：有空地但无立即可种计划（满仓 / 无外部需求 / 缺种写入 farm 需求行不阻塞）。"""
    if removed_plot_ids:
        await _persist_farm_plots(
            ctx,
            {},
            remove_plots=removed_plot_ids,
            now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
        )
        wave_state["harvest_released"] = True
        if released_in_progress_deltas and ctx.ledger is not None:
            ctx.ledger.record_stock_delta(
                {}, in_progress_deltas=released_in_progress_deltas
            )

    wave_state["replant_runs"] = int(wave_state.get("replant_runs", 0)) + 1

    recorded_seed_demands = _sync_farm_seed_demands_to_table(
        ctx,
        task_id=task_id,
        missing_seeds=missing_seeds,
        remaining_empty=available_empty,
        use_seed_factory_on_shortage=farm_cfg.use_seed_factory_on_shortage,
        full_crops=full_crops_set,
    )

    if all_targets_full:
        skip_tag = "all_crops_full"
        noop_reason = "全部目标农作物已满仓停种"
    elif recorded_seed_demands:
        skip_tag = "seed_demand_recorded"
        noop_reason = (
            "农田缺作物种子已登记模块需求表（farm 行），等待选种厂按表制种："
            + "、".join(f"{k}×{v}" for k, v in recorded_seed_demands.items())
        )
    elif idle_missing_seeds and not rigid_missing_seeds:
        skip_tag = "idle_seed_shortage_deferred_to_tier2"
        noop_reason = "农田空闲补种缺种，本轮按独立循环结束"
    else:
        skip_tag = "no_seed_or_demand_to_plant"
        noop_reason = "农田当前无待补种作物目标"

    res = FarmReplantResult(
        enabled=True,
        plant_mode=farm_cfg.plant_mode,
        available_empty_plots=available_empty,
        skipped_reason=skip_tag,
        persisted_farm_plots=dict(existing_plots_raw),
        replant_strategy="short_circuit",
        seed_factory_mode=seed_factory_mode,
        dynamic_crop_cap=dynamic_crop_cap,
        full_crops=tuple(sorted(full_crops_set)),
        missing_seeds=dict(missing_seeds),
    )
    if ctx.get_module_output("island.farm:replant") is None:
        ctx.set_module_output("island.farm:replant", res)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=False,
        verified_noop=True,
        verified_noop_reason=noop_reason,
    )


def _collect_live_full_crops(
    parsed: Mapping[str, Any],
    *,
    dynamic_crop_cap: int,
    full_crops_set: set[str],
    live_red_full_crops: set[str],
) -> None:
    for c_k, is_red_full in (parsed.get("crop_full_flags") or {}).items():
        if is_red_full:
            clean_ck = str(c_k)
            full_crops_set.add(clean_ck)
            live_red_full_crops.add(clean_ck)
    for c_k, live_qty in (parsed.get("crop_stock") or {}).items():
        clean_ck = str(c_k)
        if judge_crop_full(
            clean_ck,
            crop_owned=int(live_qty),
            red_bar_full=clean_ck in live_red_full_crops,
            crop_cap=dynamic_crop_cap,
        ):
            full_crops_set.add(clean_ck)
            live_red_full_crops.add(clean_ck)


def filter_live_full_crops_from_plan(
    cur_parsed: Mapping[str, Any],
    *,
    plant_plan: list[tuple[str, str]],
    dynamic_crop_cap: int,
    full_crops_set: set[str],
) -> tuple[list[tuple[str, str]], set[str]]:
    """按进场面板实时红条满仓与动态上限复筛待播列表，返回 `(filtered_plan, live_red_full_crops)`。"""
    live_red_full_crops: set[str] = set()
    _collect_live_full_crops(
        cur_parsed,
        dynamic_crop_cap=dynamic_crop_cap,
        full_crops_set=full_crops_set,
        live_red_full_crops=live_red_full_crops,
    )
    filtered = [(c, s) for c, s in plant_plan if c not in live_red_full_crops]
    return filtered, live_red_full_crops


def _record_missing_seed_shortage(
    state: ReplantRunState,
    *,
    crop_name: str,
    seed_item: str,
) -> None:
    state.missing_seeds[seed_item] = state.missing_seeds.get(seed_item, 0) + 1
    if crop_name in state.rigid_gap_crops:
        state.rigid_missing_seeds[seed_item] = (
            state.rigid_missing_seeds.get(seed_item, 0) + 1
        )
    else:
        state.idle_missing_seeds[seed_item] = (
            state.idle_missing_seeds.get(seed_item, 0) + 1
        )
    state.out_of_seed_items.add(seed_item)


async def record_replant_planted_plots(
    ctx: TaskExecutionContext,
    state: ReplantRunState,
    *,
    crop_name: str,
    seed_item: str,
    count: int,
    post_header_text: str = "",
    lattice_rec: Any = None,
) -> None:
    """持久化补种新增地块、自学习生长时长、扣减空地数并回写账本种子与在田增量。"""
    ts_ms = live_now_ms(ctx)  # type: ignore[arg-type]
    _pc, post_rem_s = _parse_growing_plot_info(post_header_text)
    mature_at_ms: int | None = None
    if post_rem_s > 0:
        mature_at_ms = ts_ms + int(post_rem_s) * 1000
        state.observed_crop_durations_s[crop_name] = int(post_rem_s)
        state.durations_dirty = True
        if lattice_rec is not None:
            state.fresh_planted_meta.pop(int(lattice_rec.plot_num), None)
    elif state.observed_crop_durations_s.get(crop_name, 0) > 0:
        mature_at_ms = ts_ms + int(state.observed_crop_durations_s[crop_name]) * 1000
        if lattice_rec is not None:
            state.fresh_planted_meta[int(lattice_rec.plot_num)] = (crop_name, ts_ms)
    elif lattice_rec is not None:
        state.fresh_planted_meta[int(lattice_rec.plot_num)] = (crop_name, ts_ms)

    if lattice_rec is not None:
        lattice_rec.observed_at_ms = ts_ms
        lattice_rec.mature_at_ms = mature_at_ms
        lattice_rec.remaining_s = (
            max(0, int((mature_at_ms - ts_ms) // 1000))
            if mature_at_ms is not None
            else 0
        )

    upsert_batch: dict[int, dict[str, Any]] = {}
    new_records: list[FarmPlantingRecord] = []
    for _ in range(count):
        while state.next_plot_candidate in state.occupied_indices:
            state.next_plot_candidate += 1
        pidx = state.next_plot_candidate
        state.occupied_indices.add(pidx)
        row_payload: dict[str, Any] = {
            "plotIndex": pidx,
            "crop": crop_name,
            "plantedAt": ts_ms,
        }
        if mature_at_ms is not None:
            row_payload["matureAt"] = mature_at_ms
        upsert_batch[pidx] = row_payload
        new_records.append(
            FarmPlantingRecord(
                plot_index=pidx,
                crop=crop_name,
                seed_item=seed_item,
                planted_at_ms=ts_ms,
            )
        )

    state.saved_state = await _persist_farm_plots(
        ctx,
        upsert_batch,
        remove_plots=state.pending_removes if state.pending_removes else None,
        now_ms=ts_ms,
    )
    in_prog_patch: dict[str, int] = {crop_name: state.yield_per_plot * count}
    if state.pending_removes:
        state.pending_removes.clear()
        state.wave_state["harvest_released"] = True
        for old_c, d_val in state.released_in_progress_deltas.items():
            in_prog_patch[old_c] = in_prog_patch.get(old_c, 0) + d_val

    state.wave_state["remaining_empty"] = max(
        0, int(state.wave_state.get("remaining_empty", 0)) - count
    )
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta(
            {seed_item: -count},
            in_progress_deltas=in_prog_patch,
        )
    state.planted_by_crop_now[crop_name] = (
        state.planted_by_crop_now.get(crop_name, 0) + count
    )
    state.planted_records_now.extend(new_records)


async def execute_lattice_walk_replant(
    ctx: TaskExecutionContext,
    state: ReplantRunState,
    *,
    ps: Mapping[str, Any],
) -> None:
    """分支 0（实机主协议 ADR-0017）：零拖动晶格空地遍历与逐块精准单拖补种。"""
    prior_lattice_obj = ps.get("farm_lattice")
    lattice_map = (
        prior_lattice_obj
        if isinstance(prior_lattice_obj, FarmLatticeState)
        else FarmLatticeState(
            plots_per_column=FARM_PLOTS_PER_COLUMN,
            max_columns=FARM_MAX_COLUMNS,
        )
    )
    preopened_raw = ps.get("preopened_empty_plot")
    preopened = (
        preopened_raw if isinstance(preopened_raw, PreopenedEmptyPlot) else None
    )
    state.used_strategy = "mixed_per_plot"
    plan_cursor = 0

    def _advance_plan_cursor() -> None:
        nonlocal plan_cursor
        while plan_cursor < len(state.plant_plan):
            cand_c, cand_s = state.plant_plan[plan_cursor]
            if cand_s in state.out_of_seed_items or cand_c in state.live_red_full_crops:
                plan_cursor += 1
            else:
                break

    def _should_stop_lattice_replant() -> bool:
        _advance_plan_cursor()
        return (
            plan_cursor >= len(state.plant_plan)
            or int(state.wave_state.get("remaining_empty", 0)) <= 0
            or state.no_change_limit_hit
            or state.preempted_now
        )

    async def _plant_on_empty_lattice_plot(
        col: int,
        row_in_col: int,
        frame: CapturedFrame,
        parsed: dict[str, Any],
    ) -> tuple[CapturedFrame | None, bool]:
        nonlocal plan_cursor
        plot_num = col * FARM_PLOTS_PER_COLUMN + row_in_col + 1
        cur_parsed: Mapping[str, Any] = parsed
        state.current_tray_page = 0
        _collect_live_full_crops(
            cur_parsed,
            dynamic_crop_cap=state.dynamic_crop_cap,
            full_crops_set=state.full_crops_set,
            live_red_full_crops=state.live_red_full_crops,
        )

        rec = lattice_map.get_or_create(col, row_in_col)
        open_frame: CapturedFrame | None = frame
        plot_planted = False
        while plan_cursor < len(state.plant_plan):
            crop_name, seed_item = state.plant_plan[plan_cursor]
            if (
                seed_item in state.out_of_seed_items
                or crop_name in state.live_red_full_crops
            ):
                plan_cursor += 1
                continue

            pre_snapshot = _extract_farm_plant_ocr_snapshot(cur_parsed, seed_item)
            state.current_tray_page, post_frame = drag_seed_to_selected_plot(
                ctx,
                crop_name=crop_name,
                unlocked_seeds=state.unlocked_seeds,
                current_tray_page=state.current_tray_page,
                label=f"task:farm_plant:{crop_name}:plot_{plot_num}",
            )
            open_frame = post_frame

            post_is_clean_hud = _is_frame_clean_hud(ctx, post_frame)
            if not post_is_clean_hud and _dismiss_shortage_modal_farm(
                ctx, post_frame, label="task:farm_plant:shortage_close"
            ):
                _record_missing_seed_shortage(
                    state, crop_name=crop_name, seed_item=seed_item
                )
                plan_cursor += 1
                continue

            auto_returned, post_parsed, _planted_cnt, ev = (
                _evaluate_farm_plant_evidence(
                    ctx,
                    post_frame=post_frame,
                    crop_name=crop_name,
                    seed_item=seed_item,
                    pre_snapshot=pre_snapshot,
                    planned_count=1,
                    is_z_sweep=False,
                )
            )
            if not auto_returned and _has_crop_cap_toast(ctx, post_frame):
                state.full_crops_set.add(crop_name)
                state.live_red_full_crops.add(crop_name)
                plan_cursor += 1
                continue

            if ev is None:
                state.consecutive_no_change += 1
                if state.consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                    state.no_change_limit_hit = True
                break

            state.consecutive_no_change = 0
            state.action_evidences.append(ev)
            cur_parsed = post_parsed
            for c_k, is_red in (post_parsed.get("crop_full_flags") or {}).items():
                if is_red:
                    state.full_crops_set.add(str(c_k))
                    state.live_red_full_crops.add(str(c_k))
            rec.status = "planted"
            rec.crop_name = crop_name
            await record_replant_planted_plots(
                ctx,
                state,
                crop_name=crop_name,
                seed_item=seed_item,
                count=1,
                post_header_text=str(post_parsed.get("header_text") or ""),
                lattice_rec=rec,
            )
            plan_cursor += 1
            plot_planted = True
            if auto_returned:
                open_frame = None
            break

        if plot_planted and ctx.should_preempt():
            _advance_plan_cursor()
            if plan_cursor < len(state.plant_plan):
                state.preempted_now = True
            return open_frame, True
        return open_frame, False

    stage1_farm_fact = _resolve_farm_plots_fact(ctx, state.farm_cfg)
    ocr_flags = {
        "crop_bar_fresh": bool(
            stage1_farm_fact.crop_stock
            or (preopened is not None and preopened.parsed.get("crop_stock"))
        ),
        "seed_tray_fresh": bool(
            state.wave_state.get("seed_tray_observed")
            or stage1_farm_fact.seed_tray_observed
            or (preopened is not None and preopened.parsed.get("seed_tray_observed"))
            or state.seed_factory_mode == "reuse_fresh_fact"
        ),
        "seed_tray_attempts": 0,
    }

    def _update_ocr_flags(st: str, pa: dict[str, Any] | None) -> None:
        if not pa:
            return
        if pa.get("crop_stock"):
            ocr_flags["crop_bar_fresh"] = True
        if pa.get("seed_tray_observed"):
            ocr_flags["seed_tray_fresh"] = True
        elif st == "empty" and pa.get("is_live_plant_prompt"):
            ocr_flags["seed_tray_attempts"] = int(ocr_flags["seed_tray_attempts"]) + 1

    def _replant_enter_col_head(
        c: TaskExecutionContext,
        *,
        col: int,
        label_prefix: str,
        target_transit_only: bool = False,
    ) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
        st, fr, pa = _reset_and_enter_column_head(
            c,
            col=col,
            label_prefix=label_prefix,
            read_crop_bar=not bool(ocr_flags["crop_bar_fresh"]),
            read_seed_tray=(
                not bool(ocr_flags["seed_tray_fresh"])
                and int(ocr_flags["seed_tray_attempts"]) < 1
            ),
            target_transit_only=target_transit_only,
        )
        _update_ocr_flags(st, pa)
        return st, fr, pa

    def _replant_step_sw(
        c: TaskExecutionContext,
        *,
        current_frame: CapturedFrame | None,
        label: str,
        transit_only: bool = False,
    ) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
        st, fr, pa = _step_sw_to_next_plot(
            c,
            current_frame=current_frame,
            label=label,
            read_crop_bar=not bool(ocr_flags["crop_bar_fresh"]),
            read_seed_tray=(
                not bool(ocr_flags["seed_tray_fresh"])
                and int(ocr_flags["seed_tray_attempts"]) < 1
            ),
            transit_only=transit_only,
        )
        _update_ocr_flags(st, pa)
        return st, fr, pa

    unconsumed_preopened = await walk_lattice_empty_plots(
        ctx,
        lattice_map=lattice_map,
        label_prefix="task:farm_replant",
        enter_col_head=_replant_enter_col_head,
        step_sw=_replant_step_sw,
        close_panel=_close_farm_if_not_clean_hud,
        clear_last_frame=lambda: ctx.set_module_output(_FARM_LAST_FRAME_KEY, None),
        on_empty_plot=_plant_on_empty_lattice_plot,
        should_stop=_should_stop_lattice_replant,
        preopened=preopened,
        mark_locked_on_end=True,
    )
    if unconsumed_preopened is not None:
        _close_farm_if_not_clean_hud(
            ctx,
            unconsumed_preopened.frame,
            label="task:farm_replant_probe:cleanup_close",
        )
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)

    state.plant_plan = []
    state.panel_auto_returned = True
    _invalidate_farm_camera_state(ctx)


async def execute_single_crop_z_sweep_replant(
    ctx: TaskExecutionContext,
    state: ReplantRunState,
    *,
    cur_parsed: Mapping[str, Any],
) -> Mapping[str, Any]:
    """分支 A（离线兼容回退）：全空地同种 Z 字全扫拖拽，失败时无缝保留计划回退逐块混种。"""
    sweep_crop, sweep_seed = state.plant_plan[0]
    bag_x, bag_y, target_page = seed_tray_slot_position(
        sweep_crop,
        unlocked_seeds=state.unlocked_seeds,
        layout=FARM_SEED_TRAY_LAYOUT,
    )
    state.current_tray_page = _swipe_seed_tray_to_page(
        ctx,
        current_page=state.current_tray_page,
        target_page=target_page,
        unlocked_seeds=state.unlocked_seeds,
    )
    pre_snapshot = _extract_farm_plant_ocr_snapshot(cur_parsed, sweep_seed)
    _drag_z_sweep_from(
        ctx,
        (bag_x, bag_y),
        FARM_SICKLE_Z_PATH_PRIMARY,
        label=f"task:farm_plant_z_sweep:{sweep_crop}",
    )
    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
    if _dismiss_shortage_modal_farm(
        ctx, post_frame, label="task:farm_plant_z_sweep:shortage_close"
    ):
        _record_missing_seed_shortage(
            state, crop_name=sweep_crop, seed_item=sweep_seed
        )
        state.plant_plan = []
        return cur_parsed

    auto_returned, post_parsed, swept_count, sweep_ev = _evaluate_farm_plant_evidence(
        ctx,
        post_frame=post_frame,
        crop_name=sweep_crop,
        seed_item=sweep_seed,
        pre_snapshot=pre_snapshot,
        planned_count=len(state.plant_plan),
        is_z_sweep=True,
    )
    if swept_count > 0 and sweep_ev is not None:
        state.used_strategy = "single_crop_z_sweep"
        state.action_evidences.append(sweep_ev)
        await record_replant_planted_plots(
            ctx, state, crop_name=sweep_crop, seed_item=sweep_seed, count=swept_count
        )
        state.plant_plan = state.plant_plan[swept_count:]
        state.panel_auto_returned = auto_returned
        for c_k, is_red in (post_parsed.get("crop_full_flags") or {}).items():
            if is_red:
                state.full_crops_set.add(str(c_k))
        if state.plant_plan and ctx.should_preempt():
            state.preempted_now = True
        return post_parsed

    state.consecutive_no_change += 1
    return cur_parsed


async def execute_mixed_per_plot_replant(
    ctx: TaskExecutionContext,
    state: ReplantRunState,
    *,
    cur_parsed: Mapping[str, Any],
) -> None:
    """分支 B（离线兼容回退）：逐块精准混种（含自动退回主界面后邻格复探与部分缺种跳过）。"""
    for pos_idx, (crop_name, seed_item) in enumerate(state.plant_plan):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if (
            seed_item in state.out_of_seed_items
            or crop_name in state.live_red_full_crops
        ):
            continue

        if state.panel_auto_returned:
            if int(state.wave_state.get("remaining_empty", 0)) <= 0:
                break
            reprobe = _enter_farm_panel_common(
                ctx,
                purpose="replant",
                open_label="task:farm:open:next_plot",
                skip_camera_reset=True,
            )
            if (
                not reprobe["ok"]
                or reprobe["all_plots_occupied"]
                or reprobe["frame"] is None
            ):
                break
            cur_parsed = reprobe["parsed"]
            _observe_live_stocks_to_ledger(
                ctx, cur_parsed.get("crop_stock"), cur_parsed.get("seed_stock")
            )
            state.current_tray_page = 0
            state.panel_auto_returned = False
            _collect_live_full_crops(
                cur_parsed,
                dynamic_crop_cap=state.dynamic_crop_cap,
                full_crops_set=state.full_crops_set,
                live_red_full_crops=state.live_red_full_crops,
            )
            if crop_name in state.live_red_full_crops:
                continue

        while state.next_plot_candidate in state.occupied_indices:
            state.next_plot_candidate += 1
        plot_idx = state.next_plot_candidate

        pre_snapshot = _extract_farm_plant_ocr_snapshot(cur_parsed, seed_item)
        state.current_tray_page, post_frame = drag_seed_to_selected_plot(
            ctx,
            crop_name=crop_name,
            unlocked_seeds=state.unlocked_seeds,
            current_tray_page=state.current_tray_page,
            label=f"task:farm_plant:{crop_name}:plot_{plot_idx}",
        )
        if _dismiss_shortage_modal_farm(
            ctx, post_frame, label="task:farm_plant:shortage_close"
        ):
            _record_missing_seed_shortage(
                state, crop_name=crop_name, seed_item=seed_item
            )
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
        if ev is None:
            state.consecutive_no_change += 1
            if state.consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                state.no_change_limit_hit = True
                break
            continue

        state.consecutive_no_change = 0
        state.action_evidences.append(ev)
        cur_parsed = post_parsed
        for c_k, is_red in (post_parsed.get("crop_full_flags") or {}).items():
            if is_red:
                state.full_crops_set.add(str(c_k))
                state.live_red_full_crops.add(str(c_k))

        await record_replant_planted_plots(
            ctx,
            state,
            crop_name=crop_name,
            seed_item=seed_item,
            count=1,
            post_header_text=str(post_parsed.get("header_text") or ""),
        )

        if ctx.should_preempt():
            remaining_planned = [
                (c, s)
                for c, s in state.plant_plan[pos_idx + 1 :]
                if s not in state.out_of_seed_items and c not in state.live_red_full_crops
            ]
            if remaining_planned:
                state.preempted_now = True
            break

        if auto_returned:
            state.panel_auto_returned = True
            if (
                pos_idx >= len(state.plant_plan) - 1
                or int(state.wave_state.get("remaining_empty", 0)) <= 0
            ):
                break


async def finalize_replant_phase_draft(
    ctx: TaskExecutionContext,
    state: ReplantRunState,
    *,
    task_id: str,
) -> TaskExecutionDraft:
    """补种收尾：合并两趟记录、持久化自学习时长、刷新跳过门禁/需求表并构造草稿。"""
    prev_replant = ctx.get_module_output("island.farm:replant")
    if not isinstance(prev_replant, FarmReplantResult):
        prev_replant = None

    merged_records = (
        list(prev_replant.planted_records) if prev_replant is not None else []
    ) + state.planted_records_now
    merged_by_crop: dict[str, int] = (
        dict(prev_replant.planted_by_crop) if prev_replant is not None else {}
    )
    for c_k, c_cnt in state.planted_by_crop_now.items():
        merged_by_crop[c_k] = merged_by_crop.get(c_k, 0) + c_cnt

    if state.durations_dirty:
        await _persist_observed_crop_durations_s(ctx, state.observed_crop_durations_s)
    ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, state.fresh_planted_meta)

    replant_next_mature_ms: int | None = None
    if state.active_lattice_map is not None:
        replant_next_mature_ms = state.active_lattice_map.earliest_mature_at_ms()
    if replant_next_mature_ms is None:
        persisted_after_map = dict(state.saved_state.get("farmPlots") or {})
        plot_matures = [
            int(v["matureAt"])
            for v in persisted_after_map.values()
            if isinstance(v, Mapping)
            and v.get("matureAt") is not None
            and not isinstance(v.get("matureAt"), bool)
            and int(v["matureAt"]) > 0
        ]
        if plot_matures:
            replant_next_mature_ms = min(plot_matures)
    if replant_next_mature_ms is not None:
        state.wave_state["next_mature_at_ms"] = replant_next_mature_ms
        if state.active_lattice_map is not None:
            unlocked_after = state.active_lattice_map.unlocked_plots()
            all_growing_after = bool(
                unlocked_after
                and not state.preempted_now
                and int(state.wave_state.get("remaining_empty", 0)) == 0
                and all(
                    p.status in ("growing", "planted")
                    and p.mature_at_ms is not None
                    and int(p.mature_at_ms) > 0
                    for p in unlocked_after
                )
            )
            prev_gate = ctx.get_module_output(_FARM_SKIP_GATE_KEY)
            gate_dict = dict(prev_gate) if isinstance(prev_gate, Mapping) else {}
            gate_dict.update(
                {
                    "epoch": ctx.epoch,
                    "invalidated": False,
                    "all_plots_known_growing": all_growing_after,
                    "next_mature_at_ms": replant_next_mature_ms,
                    "plot_count": len(unlocked_after),
                    "farm_lattice": state.active_lattice_map,
                }
            )
            ctx.set_module_output(_FARM_SKIP_GATE_KEY, gate_dict)

    replant_res = FarmReplantResult(
        enabled=True,
        plant_mode=state.farm_cfg.plant_mode,
        available_empty_plots=int(
            state.wave_state.get("initial_available_empty", state.available_empty)
        ),
        planted_records=tuple(merged_records),
        planted_by_crop=merged_by_crop,
        persisted_farm_plots=dict(state.saved_state.get("farmPlots") or {}),
        replant_strategy=state.used_strategy,
        seed_factory_mode=state.seed_factory_mode,
        dynamic_crop_cap=state.dynamic_crop_cap,
        full_crops=tuple(sorted(state.full_crops_set)),
        missing_seeds=dict(state.missing_seeds),
    )
    ctx.set_module_output("island.farm:replant", replant_res)

    event = (
        TaskEventContribution(
            module="农田",
            status="success",
            title="农田播种补种完成",
            desc=f"农田补种 {len(state.planted_records_now)} 块",
            meta={
                "plantedPlots": len(state.planted_records_now),
                "plantedByCrop": dict(state.planted_by_crop_now),
                "replantStrategy": state.used_strategy,
                "seedFactoryMode": state.seed_factory_mode,
            },
        )
        if state.planted_records_now
        else None
    )

    if state.preempted_now:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=bool(
                state.planted_records_now or state.action_evidences
            ),
            action_evidences=state.action_evidences,
            resume_context={
                "remaining_empty": int(state.wave_state.get("remaining_empty", 0))
            },
            event=event,
        )

    state.wave_state["replant_runs"] = int(state.wave_state.get("replant_runs", 0)) + 1

    if state.no_change_limit_hit and not state.planted_records_now:
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            action_evidences=(),
            unmet_goal_without_progress=True,
            no_change_attempts=state.consecutive_no_change,
            no_change_limit_hit=True,
        )

    remaining_after = int(state.wave_state.get("remaining_empty", 0))
    _sync_farm_seed_demands_to_table(
        ctx,
        task_id=task_id,
        missing_seeds=state.missing_seeds,
        remaining_empty=remaining_after,
        use_seed_factory_on_shortage=state.farm_cfg.use_seed_factory_on_shortage,
        full_crops=state.full_crops_set,
        out_of_seed_items=state.out_of_seed_items,
    )

    has_progress = bool(state.planted_records_now or state.action_evidences)
    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.CYCLE,
        claimed_made_progress=has_progress,
        action_evidences=state.action_evidences,
        verified_noop=not has_progress,
        verified_noop_reason=("本轮无需额外播种" if not has_progress else ""),
        event=event,
    )


async def execute_replant_phase(
    ctx: TaskExecutionContext,
    *,
    task_id: str,
    entry: EntryVerificationResult,
) -> TaskExecutionDraft:
    """补种主执行协调入口：分派短路路径、实时满仓复筛、晶格/Z字/逐块播种与收尾。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
    farm_cfg = ps.get("farm_cfg") or _resolve_farm_cfg(ctx)
    wave_state: dict[str, Any] = ps.get("wave_state") or {}
    available_empty = int(ps.get("available_empty", 0))
    replant_plan: FarmReplantPlan | None = ps.get("replant_plan")
    plant_plan: list[tuple[str, str]] = list(ps.get("plant_plan") or [])
    missing_seeds: dict[str, int] = dict(ps.get("missing_seeds") or {})
    rigid_missing_seeds: dict[str, int] = dict(ps.get("rigid_missing_seeds") or {})
    idle_missing_seeds: dict[str, int] = dict(ps.get("idle_missing_seeds") or {})
    rigid_gap_crops: frozenset[str] = frozenset(ps.get("rigid_gap_crops") or ())
    removed_plot_ids: list[int] = list(ps.get("removed_plot_ids") or [])
    released_in_progress_deltas: dict[str, int] = dict(
        ps.get("released_in_progress_deltas") or {}
    )
    existing_plots_raw: dict[str, Any] = dict(ps.get("existing_plots_raw") or {})
    yield_per_plot = int(
        ps.get("yield_per_plot")
        or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
    )
    unlocked_seeds: tuple[str, ...] = tuple(ps.get("unlocked_seeds") or ())
    seed_factory_mode = str(ps.get("seed_factory_mode") or "disabled")
    all_plots_occupied = bool(ps.get("all_plots_occupied", False))
    pass1_planted_records: tuple[FarmPlantingRecord, ...] = tuple(
        wave_state.get("pass1_planted_records") or ()
    )
    pass1_planted_by_crop: dict[str, int] = dict(
        wave_state.get("pass1_planted_by_crop") or {}
    )
    dynamic_crop_cap = (
        replant_plan.dynamic_crop_cap
        if replant_plan is not None
        else _resolve_dynamic_crop_cap(ctx)
    )
    full_crops_set: set[str] = set(replant_plan.full_crops if replant_plan else ())
    all_targets_full = bool(replant_plan.all_targets_full) if replant_plan else False

    if available_empty <= 0 or all_plots_occupied:
        return handle_no_empty_plots_short_circuit(
            ctx,
            task_id=task_id,
            farm_cfg=farm_cfg,
            wave_state=wave_state,
            available_empty=available_empty,
            all_plots_occupied=all_plots_occupied,
            existing_plots_raw=existing_plots_raw,
            seed_factory_mode=seed_factory_mode,
            dynamic_crop_cap=dynamic_crop_cap,
            full_crops_set=full_crops_set,
            pass1_planted_records=pass1_planted_records,
            pass1_planted_by_crop=pass1_planted_by_crop,
        )

    if not plant_plan:
        return await handle_empty_plan_short_circuit(
            ctx,
            task_id=task_id,
            farm_cfg=farm_cfg,
            wave_state=wave_state,
            available_empty=available_empty,
            existing_plots_raw=existing_plots_raw,
            removed_plot_ids=removed_plot_ids,
            released_in_progress_deltas=released_in_progress_deltas,
            missing_seeds=missing_seeds,
            rigid_missing_seeds=rigid_missing_seeds,
            idle_missing_seeds=idle_missing_seeds,
            seed_factory_mode=seed_factory_mode,
            dynamic_crop_cap=dynamic_crop_cap,
            full_crops_set=full_crops_set,
            all_targets_full=all_targets_full,
        )

    cur_parsed: Mapping[str, Any] = ps["parsed"]
    plant_plan, live_red_full_crops = filter_live_full_crops_from_plan(
        cur_parsed,
        plant_plan=plant_plan,
        dynamic_crop_cap=dynamic_crop_cap,
        full_crops_set=full_crops_set,
    )
    if not plant_plan:
        _sync_farm_seed_demands_to_table(
            ctx,
            task_id=task_id,
            missing_seeds=missing_seeds,
            remaining_empty=available_empty,
            use_seed_factory_on_shortage=farm_cfg.use_seed_factory_on_shortage,
            full_crops=full_crops_set,
        )
        res = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=available_empty,
            skipped_reason="all_crops_full",
            persisted_farm_plots=existing_plots_raw,
            replant_strategy="short_circuit",
            seed_factory_mode=seed_factory_mode,
            dynamic_crop_cap=dynamic_crop_cap,
            full_crops=tuple(sorted(full_crops_set)),
            missing_seeds=dict(missing_seeds),
        )
        ctx.set_module_output("island.farm:replant", res)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            action_evidences=(),
            verified_noop=True,
            verified_noop_reason="农田面板红条满仓复核：待播品种均已满仓，静默停种",
        )

    raw_fresh_meta = ctx.get_module_output(_FARM_FRESH_PLANTED_META_KEY)
    active_lattice_map: FarmLatticeState | None = (
        ps.get("farm_lattice")
        if isinstance(ps.get("farm_lattice"), FarmLatticeState)
        else (
            wave_state.get("farm_lattice")
            if isinstance(wave_state.get("farm_lattice"), FarmLatticeState)
            else None
        )
    )
    state = ReplantRunState(
        farm_cfg=farm_cfg,
        wave_state=wave_state,
        available_empty=available_empty,
        replant_plan=replant_plan,
        plant_plan=plant_plan,
        missing_seeds=missing_seeds,
        rigid_missing_seeds=rigid_missing_seeds,
        idle_missing_seeds=idle_missing_seeds,
        rigid_gap_crops=rigid_gap_crops,
        released_in_progress_deltas=released_in_progress_deltas,
        yield_per_plot=yield_per_plot,
        unlocked_seeds=unlocked_seeds,
        seed_factory_mode=seed_factory_mode,
        dynamic_crop_cap=dynamic_crop_cap,
        full_crops_set=full_crops_set,
        live_red_full_crops=live_red_full_crops,
        occupied_indices={
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        },
        pending_removes=list(removed_plot_ids),
        saved_state=ctx.runtime_state,
        observed_crop_durations_s=_load_observed_crop_durations_s(ctx),
        fresh_planted_meta=(
            dict(raw_fresh_meta) if isinstance(raw_fresh_meta, Mapping) else {}
        ),
        active_lattice_map=active_lattice_map,
    )

    if ps.get("lattice_walk"):
        await execute_lattice_walk_replant(ctx, state, ps=ps)

    desired_strategy = (
        replant_plan.strategy
        if (
            replant_plan is not None
            and replant_plan.strategy == "single_crop_z_sweep"
            and len({c for c, _ in state.plant_plan}) == 1
            and len(state.plant_plan) == available_empty
        )
        else "mixed_per_plot"
    )
    if desired_strategy == "single_crop_z_sweep" and state.plant_plan:
        cur_parsed = await execute_single_crop_z_sweep_replant(
            ctx, state, cur_parsed=cur_parsed
        )

    if not state.preempted_now and state.plant_plan:
        await execute_mixed_per_plot_replant(ctx, state, cur_parsed=cur_parsed)

    return await finalize_replant_phase_draft(ctx, state, task_id=task_id)


__all__ = [
    "ReplantRunState",
    "execute_lattice_walk_replant",
    "execute_mixed_per_plot_replant",
    "execute_replant_phase",
    "execute_single_crop_z_sweep_replant",
    "filter_live_full_crops_from_plan",
    "finalize_replant_phase_draft",
    "handle_empty_plan_short_circuit",
    "handle_no_empty_plots_short_circuit",
    "record_replant_planted_plots",
]
