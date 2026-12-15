"""基地农作物收割与三模式补种模块（`island.farm`）。

独立职责（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 1（`StageSlot.OBSERVATION`，`priority=10`）：读取 SQLite 持久化播种地块台账（单块 5 份，
   冷启动未知云朵保守按 0 计），执行镰刀拖拽成熟收割并读取作物/作物种子库存写入 `CycleContext`；
   面板空识别时按当前会话局部降级农田而不触发全局熔断。
2. 阶段 4（`StageSlot.PRODUCTION`，`priority=10`）：释放已收割最旧地块台账后，按 `demand / custom / automatic`
   三模式执行贝塞尔拖拽补种（严禁触碰 `farm_auto_plant_vip`），同步更新 `CycleContext.stock/in_progress` 并落盘台账。
3. 卡片投影（「农田」）：原生投射种植状态、作物/种子网格及 `farm_planted_plots` 播种地块台账表。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.mock_engine import format_shanghai_datetime
from backend.engine.modules.island._supply_helpers import (
    FARM_WAVE_STATE_KEY,
    capture_frame,
    dismiss_shortage_modal_if_present,
    ensure_stage1_camera_reset,
    extract_free_working_stock,
    live_now_ms,
    ocr_roi,
    parse_named_counts,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
    sync_context_from_shared_ledger,
    sync_working_stock_to_context,
)
from backend.engine.pipeline_types import (
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
)
from backend.engine.safety_runtime import DegradedBuildingRecord
from backend.vision.ports import CapturedFrame, OcrLine

# 基准 894×1674 坐标系 ROI 与安全交互点（零触碰 farm_auto_plant_vip 等 10 类付费硬黑名单）
FARM_ENTRY_PT: tuple[float, float] = (250.0, 1180.0)
FARM_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)
FARM_SICKLE_DRAG_START_PT: tuple[float, float] = (447.0, 1440.0)
FARM_SICKLE_DRAG_END_PT: tuple[float, float] = (380.0, 1120.0)

FARM_SICKLE_Z_PATH_PRIMARY: tuple[tuple[float, float], ...] = (
    (220.0, 1380.0),
    (90.0, 1120.0),
    (420.0, 1090.0),
    (80.0, 1000.0),
    (620.0, 960.0),
    (110.0, 860.0),
    (640.0, 850.0),
    (240.0, 740.0),
    (640.0, 760.0),
    (420.0, 680.0),
)
FARM_SICKLE_Z_PATH_SECONDARY: tuple[tuple[float, float], ...] = (
    (220.0, 1380.0),
    (70.0, 1060.0),
    (360.0, 880.0),
    (630.0, 780.0),
    (200.0, 720.0),
    (630.0, 890.0),
    (240.0, 1120.0),
    (560.0, 1020.0),
)

FARM_HEADER_ROI: tuple[int, int, int, int] = (120, 720, 760, 810)
FARM_PROMPT_ROI: tuple[int, int, int, int] = (180, 1200, 720, 1275)
FARM_TOPLEFT_CROP_BAR_ROI: tuple[int, int, int, int] = (40, 225, 160, 520)
FARM_STOCK_ROI: tuple[int, int, int, int] = (80, 1160, 720, 1290)
FARM_SEED_STOCK_ROI: tuple[int, int, int, int] = (80, 1290, 720, 1430)

LIVE_DEFAULT_FARM_PLOT_COUNT = 4

FARM_SEED_BAG_PTS: dict[str, tuple[float, float]] = {
    "小麦": (96.0, 1365.0),
    "玉米": (200.0, 1365.0),
    "土豆": (304.0, 1365.0),
    "番茄": (408.0, 1365.0),
    "胡萝卜": (512.0, 1365.0),
    "卷心菜": (616.0, 1365.0),
    "大豆": (96.0, 1455.0),
    "南瓜": (200.0, 1455.0),
    "辣椒": (304.0, 1455.0),
    "茄子": (408.0, 1455.0),
    "花菜": (512.0, 1455.0),
    "可可豆": (616.0, 1455.0),
    "橡胶": (96.0, 1545.0),
}

FARM_PLOT_TARGET_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 1080.0),
    (230.0, 1080.0),
    (310.0, 1080.0),
    (390.0, 1080.0),
    (150.0, 1140.0),
    (230.0, 1140.0),
    (310.0, 1140.0),
    (390.0, 1140.0),
    (190.0, 1040.0),
    (270.0, 1040.0),
    (350.0, 1040.0),
    (430.0, 1040.0),
)


def parse_topleft_crop_bar(lines: list[OcrLine]) -> dict[str, int]:
    """解析点开农田后左上角头像下方自动切换的农作物库存栏（按小麦/玉米/土豆/番茄…顺序）。"""
    numeric_rows: list[tuple[int, int, int]] = []
    for idx, line in enumerate(lines):
        txt = line.text.strip().replace(",", "")
        if not txt or not re.match(r"^\d+$", txt):
            continue
        y_order = line.bbox[1] if line.bbox != (0, 0, 0, 0) else idx * 40
        numeric_rows.append((y_order, idx, int(txt)))
    numeric_rows.sort(key=lambda item: (item[0], item[1]))
    crops: dict[str, int] = {}
    for crop_name, (_y, _i, qty) in zip(CANONICAL_CROP_ORDER, numeric_rows):
        crops[crop_name] = max(0, qty)
    return crops


def _drag_sickle_z_sweep(
    ctx: CycleContext,
    waypoints: Sequence[tuple[float, float]],
    *,
    label: str,
    steps_per_segment: int = 3,
    step_delay_s: float = 0.015,
) -> None:
    """从真实镰刀中心 (447, 1440) 按压不松手执行多点连贯 Z 字全覆盖收割拖拽。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    driver = ports.input_driver
    sx, sy = FARM_SICKLE_DRAG_START_PT
    last_x, last_y = sx, sy
    n_seg_steps = max(1, int(steps_per_segment))
    eff_delay = max(0.0, float(step_delay_s)) if ctx.post_click_settle_s > 0.0 else 0.0

    driver.mouse_down(sx, sy)
    try:
        for wx, wy in waypoints:
            tx, ty = float(wx), float(wy)
            seg_sx, seg_sy = last_x, last_y
            for s_idx in range(1, n_seg_steps + 1):
                raise_if_interrupted(ctx)
                if eff_delay > 0.0:
                    sleep_interruptible(ctx, eff_delay)
                t = s_idx / n_seg_steps
                px = seg_sx + (tx - seg_sx) * t
                py = seg_sy + (ty - seg_sy) * t
                driver.mouse_move(px, py)
                last_x, last_y = px, py
    finally:
        driver.mouse_up(last_x, last_y)

    wait_s = max(0.0, float(ctx.post_click_settle_s))
    sleep_interruptible(ctx, wait_s)


def _close_farm_if_not_clean_hud(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    label: str,
) -> bool:
    """退出农田安全守则：一律先检 check_clean_hud，已自动退回主界面则零点击；未退回才点击上方安全空白 (447, 320)，绝不盲点左下 RED_BACK_PT。"""
    ports = require_ports(ctx)
    try:
        is_clean = ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud
    except RuntimeError:
        is_clean = False
    if is_clean:
        return False
    safe_click(
        ctx,
        FARM_SAFE_DISMISS_PT[0],
        FARM_SAFE_DISMISS_PT[1],
        label=label,
        safe_radius_px=8.0,
    )
    return True


class IslandFarmModule(BaseGameplayModule):
    """农作物收割、三模式贝塞尔补种与本地播种地块台账维护模块（`island.farm` -> 「农田」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
        stage_slots=(StageSlot.OBSERVATION, StageSlot.PRODUCTION),
        priority=10,
    )
    tasks = (
        TaskDescriptor(
            task_id="island.farm:harvest",
            display_name="农田收割",
            role=TaskRole.BOOTSTRAP,
            default_order=30,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=False,
            preemptible=True,
        ),
        TaskDescriptor(
            task_id="island.farm:replant",
            display_name="农田补种",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P2,
            default_order=10,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=True,
            supplies_categories=("crop",),
            preemptible=True,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        farm_cfg = ctx.projection.farm
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        if task_id == "island.farm:replant" and not farm_cfg.planting_enabled:
            return TaskEligibility.disabled("网页配置农田补种开关未开启")
        return TaskEligibility.runnable()

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> bool:
        _ = task_id
        if ctx.ports is None:
            return False
        frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, frame, label="task:farm:recover_shortage")
        _close_farm_if_not_clean_hud(ctx, frame, label="task:farm:recover_close")
        return True

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        if task_id == "island.farm:harvest":
            return await self._execute_task_harvest(ctx)
        if task_id == "island.farm:replant":
            return await self._execute_task_replant(ctx)
        raise ValueError(f"未知的农田调度任务 task_id: {task_id!r}")

    async def _execute_task_harvest(self, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        farm_plots = runtime_state.get("farmPlots") or {}
        yield_per_plot = max(
            1, int(ctx.projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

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

        prev_wave = ctx.get_module_output(FARM_WAVE_STATE_KEY)
        already_applied_growing = (
            isinstance(prev_wave, dict) and bool(prev_wave.get("growing_applied", False))
        )
        if not already_applied_growing:
            for crop_name, qty in growing_yield.items():
                ctx.in_progress[crop_name] = ctx.in_progress.get(crop_name, 0) + qty

        if not ctx.projection.farm.enabled:
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=False,
                growing_crop_yield_from_ledger=growing_yield,
            )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        if ctx.degradation.is_building_degraded("农田"):
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return TaskExecutionOutcome.degraded("农田建筑已局部降级")

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="task:open_farm")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        header_lines = ocr_roi(ctx, farm_frame, FARM_HEADER_ROI, roi_name="farm_header")
        prompt_lines = ocr_roi(ctx, farm_frame, FARM_PROMPT_ROI, roi_name="farm_prompt")
        crop_bar_lines = ocr_roi(
            ctx, farm_frame, FARM_TOPLEFT_CROP_BAR_ROI, roi_name="farm_crop_bar"
        )
        crop_lines = ocr_roi(ctx, farm_frame, FARM_STOCK_ROI, roi_name="farm_stock")
        seed_lines = ocr_roi(
            ctx, farm_frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock"
        )

        if (
            not header_lines
            and not prompt_lines
            and not crop_bar_lines
            and not crop_lines
            and not seed_lines
        ):
            reason_msg = "点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过"
            if ctx.safety is not None:
                await ctx.safety.report_building_degraded(
                    "农田",
                    module_card="农田",
                    reason=reason_msg,
                    stage="task_farm_harvest",
                    frame_bgr=farm_frame.frame_bgr,
                )
            else:
                ctx.degradation.mark_degraded(
                    DegradedBuildingRecord(
                        building_name="农田",
                        module_card="农田",
                        reason=reason_msg,
                        stage="task_farm_harvest",
                        recorded_at_ms=live_now_ms(ctx),
                    )
                )
            _close_farm_if_not_clean_hud(ctx, farm_frame, label="task:close_farm_degraded")
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return TaskExecutionOutcome.degraded(reason_msg)

        header_text = " ".join(line.text.strip() for line in header_lines)
        prompt_text = " ".join(line.text.strip() for line in prompt_lines)
        combined_hint = f"{header_text} {prompt_text}".strip()

        empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text)
        mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text)
        empty_plots = int(empty_m.group(1)) if empty_m else 0
        mature_plots = int(mature_m.group(1)) if mature_m else 0

        is_live_harvest_prompt = (mature_m is None) and (
            ("收割" in combined_hint) or ("镰刀" in combined_hint)
        )
        is_live_plant_prompt = (empty_m is None) and (
            ("种植" in combined_hint) or ("拖动种子" in combined_hint)
        )

        crop_stock = parse_topleft_crop_bar(crop_bar_lines)
        crop_stock.update(parse_named_counts(crop_lines))
        seed_stock = parse_named_counts(seed_lines)

        known_ledger_plots = (
            sum(1 for e in farm_plots.values() if isinstance(e, Mapping))
            if isinstance(farm_plots, Mapping)
            else 0
        )

        harvested = 0
        exit_frame = farm_frame
        preempted_mid_harvest = False

        if is_live_harvest_prompt:
            if ctx.projection.farm.harvest_enabled:
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="task:farm_harvest_sickle_z1",
                )
                exit_frame = capture_frame(ctx)
                harvested = (
                    known_ledger_plots
                    if known_ledger_plots > 0
                    else LIVE_DEFAULT_FARM_PLOT_COUNT
                )
                # 安全检查点：首趟完整镰刀拖拽后若仍有待收割提示且命中软抢占，则跳过二趟补扫立即退回干净 HUD
                if not require_ports(ctx).vision.check_clean_hud(exit_frame.frame_bgr).is_clean_hud:
                    post_prompts = ocr_roi(
                        ctx, exit_frame, FARM_PROMPT_ROI, roi_name="farm_prompt"
                    )
                    post_prompt_txt = " ".join(l.text.strip() for l in post_prompts)
                    if ("收割" in post_prompt_txt) or ("镰刀" in post_prompt_txt):
                        if ctx.should_preempt():
                            preempted_mid_harvest = True
                        else:
                            _drag_sickle_z_sweep(
                                ctx,
                                FARM_SICKLE_Z_PATH_SECONDARY,
                                label="task:farm_harvest_sickle_z2",
                            )
                            exit_frame = capture_frame(ctx)
                    if (
                        not preempted_mid_harvest
                        and not require_ports(ctx).vision.check_clean_hud(exit_frame.frame_bgr).is_clean_hud
                    ):
                        refreshed_crops = parse_topleft_crop_bar(
                            ocr_roi(
                                ctx,
                                exit_frame,
                                FARM_TOPLEFT_CROP_BAR_ROI,
                                roi_name="farm_crop_bar",
                            )
                        )
                        if refreshed_crops:
                            crop_stock.update(refreshed_crops)
        else:
            if is_live_plant_prompt and empty_plots <= 0:
                empty_plots = LIVE_DEFAULT_FARM_PLOT_COUNT
            if ctx.projection.farm.harvest_enabled and mature_plots > 0:
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="task:farm_harvest_sickle",
                )
                harvested = mature_plots

        _close_farm_if_not_clean_hud(ctx, exit_frame, label="task:close_farm")

        ctx.stock.update(crop_stock)
        if seed_stock:
            ctx.stock.update(seed_stock)
        ctx.farm_harvest = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=empty_plots,
            crop_stock=crop_stock,
            seed_stock=seed_stock,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=False,
        )
        ctx.farm_replant = None
        ctx.set_module_output(
            FARM_WAVE_STATE_KEY,
            {
                "remaining_empty": max(0, empty_plots + harvested),
                "initial_available_empty": max(0, empty_plots + harvested),
                "harvest_released": False,
                "replant_runs": 0,
                "seed_cascade_used": False,
                "growing_applied": True,
                "harvest_ref": id(ctx.farm_harvest),
            },
        )

        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                stock=ctx.stock,
                in_progress=ctx.in_progress,
            )
            sync_context_from_shared_ledger(ctx)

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
            return TaskExecutionOutcome.preempted(
                made_progress=(harvested > 0),
                resume_context={"harvested_plots": harvested},
                event=event,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=(harvested > 0),
            event=event,
        )

    async def _execute_task_replant(self, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        sync_context_from_shared_ledger(ctx)
        farm_cfg = ctx.projection.farm
        stage1_farm = ctx.farm_harvest or FarmHarvestSnapshot(enabled=farm_cfg.enabled)

        if not farm_cfg.enabled or not farm_cfg.planting_enabled:
            ctx.farm_replant = FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        if stage1_farm.degraded or ctx.degradation.is_building_degraded("农田"):
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            return TaskExecutionOutcome.degraded("农田建筑已局部降级")

        wave_state = ctx.get_module_output(FARM_WAVE_STATE_KEY)
        if not isinstance(wave_state, dict) or wave_state.get("harvest_ref") != id(ctx.farm_harvest):
            init_empty = max(
                0, int(stage1_farm.empty_plots) + int(stage1_farm.harvested_plots)
            )
            wave_state = {
                "remaining_empty": init_empty,
                "initial_available_empty": init_empty,
                "harvest_released": False,
                "replant_runs": 0,
                "seed_cascade_used": False,
                "growing_applied": True,
                "harvest_ref": id(ctx.farm_harvest),
            }
            ctx.set_module_output(FARM_WAVE_STATE_KEY, wave_state)

        available_empty = max(0, int(wave_state.get("remaining_empty", 0)))
        if available_empty <= 0:
            if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
                for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                    if c_gap.net_gap > 0:
                        ctx.ledger.mark_no_progress(item=c_name)
                sync_context_from_shared_ledger(ctx)
            if ctx.farm_replant is None:
                ctx.farm_replant = FarmReplantResult(
                    enabled=True,
                    plant_mode=farm_cfg.plant_mode,
                    available_empty_plots=0,
                    skipped_reason="no_empty_plots",
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        working_stock = extract_free_working_stock(ctx)
        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        existing_plots_raw = dict(runtime_state.get("farmPlots") or {})

        yield_per_plot = max(
            1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        removed_plot_ids: list[int] = []
        released_in_progress_deltas: dict[str, int] = {}
        if not wave_state.get("harvest_released", False):
            if stage1_farm.harvested_plots > 0 and existing_plots_raw:
                sorted_existing = sorted(
                    existing_plots_raw.values(),
                    key=lambda item: (
                        int(item.get("plantedAt") or 0),
                        int(item.get("plotIndex", 0)),
                    ),
                )
                for entry in sorted_existing[: stage1_farm.harvested_plots]:
                    pidx = int(entry.get("plotIndex", 0))
                    removed_plot_ids.append(pidx)
                    old_crop = str(entry.get("crop", "") or "").strip()
                    if old_crop:
                        released_in_progress_deltas[old_crop] = (
                            released_in_progress_deltas.get(old_crop, 0) - yield_per_plot
                        )
                    existing_plots_raw.pop(str(pidx), None)
            else:
                wave_state["harvest_released"] = True

        seed_stock: dict[str, int] = {}
        for crop_name in CANONICAL_CROP_ORDER:
            s_name = f"{crop_name}种子"
            if s_name in working_stock or s_name in ctx.stock:
                seed_stock[s_name] = max(0, int(working_stock.get(s_name, 0)))
            elif s_name in stage1_farm.seed_stock:
                seed_stock[s_name] = max(0, int(stage1_farm.seed_stock[s_name]))

        crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name in working_stock:
                crop_stock[crop_name] = max(0, int(working_stock[crop_name]))

        growing_yield: dict[str, int] = {}
        for entry in existing_plots_raw.values():
            if not isinstance(entry, Mapping):
                continue
            c_name = str(entry.get("crop", "") or "").strip()
            if c_name:
                growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot

        plant_plan: list[tuple[str, str]] = []
        temp_seeds = dict(seed_stock)
        remaining_empty = available_empty

        priority_order = [t.item_id for t in farm_cfg.crop_targets]
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name not in priority_order:
                priority_order.append(crop_name)

        if farm_cfg.plant_mode == "demand":
            gaps = (
                dict(ctx.ledger.gap_plan.farm_crop_gaps)
                if (ctx.ledger is not None and ctx.ledger.gap_plan is not None)
                else dict(ctx.farm_crop_gaps)
            )
            ordered_crops = [c for c in priority_order if c in gaps] + [
                c for c in gaps if c not in priority_order
            ]
            for crop_name in ordered_crops:
                if remaining_empty <= 0:
                    break
                gap = gaps[crop_name]
                seed_item = gap.seed_item or f"{crop_name}种子"
                can_plant = min(
                    remaining_empty,
                    gap.plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        elif farm_cfg.plant_mode == "custom":
            for target in farm_cfg.active_crop_targets:
                if remaining_empty <= 0:
                    break
                crop_name = target.item_id
                seed_item = target.seed_item or f"{crop_name}种子"
                cur_total = crop_stock.get(crop_name, 0) + growing_yield.get(crop_name, 0)
                gap_qty = max(0, target.stock - cur_total)
                if gap_qty <= 0:
                    continue
                plots_needed = math.ceil(gap_qty / yield_per_plot)
                can_plant = min(
                    remaining_empty,
                    plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        else:
            projected_totals = {
                c: crop_stock.get(c, 0) + growing_yield.get(c, 0)
                for c in priority_order
            }
            while remaining_empty > 0:
                candidates = [
                    c for c in priority_order if temp_seeds.get(f"{c}种子", 0) > 0
                ]
                if not candidates:
                    break
                candidates.sort(
                    key=lambda c: (projected_totals.get(c, 0), priority_order.index(c))
                )
                chosen = candidates[0]
                seed_item = f"{chosen}种子"
                plant_plan.append((chosen, seed_item))
                temp_seeds[seed_item] -= 1
                projected_totals[chosen] = projected_totals.get(chosen, 0) + yield_per_plot
                remaining_empty -= 1

        if not plant_plan:
            if removed_plot_ids:
                saved_rt = await ctx.sink.upsert_farm_plots(
                    ctx.account_id,
                    {},
                    remove_plots=removed_plot_ids,
                    now_ms=live_now_ms(ctx),
                )
                ctx.runtime_state = dict(saved_rt)
                wave_state["harvest_released"] = True
                if released_in_progress_deltas:
                    if ctx.ledger is not None:
                        ctx.ledger.record_stock_delta(
                            {}, in_progress_deltas=released_in_progress_deltas
                        )
                    else:
                        for c_k, d_v in released_in_progress_deltas.items():
                            ctx.in_progress[c_k] = max(0, ctx.in_progress.get(c_k, 0) + d_v)

            wave_state["replant_runs"] = int(wave_state.get("replant_runs", 0)) + 1
            if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
                for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                    if c_gap.net_gap > 0:
                        ctx.ledger.mark_no_progress(item=c_name)
                sync_context_from_shared_ledger(ctx)

            if ctx.farm_replant is None:
                ctx.farm_replant = FarmReplantResult(
                    enabled=True,
                    plant_mode=farm_cfg.plant_mode,
                    available_empty_plots=available_empty,
                    skipped_reason="no_seed_or_demand_to_plant",
                    persisted_farm_plots=existing_plots_raw,
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="task:farm:open")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        occupied_indices = {
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        }
        planted_records_now: list[FarmPlantingRecord] = []
        planted_by_crop_now: dict[str, int] = {}
        pending_removes = list(removed_plot_ids)
        preempted_now = False
        saved_state: Mapping[str, Any] = ctx.runtime_state

        next_plot_candidate = 0
        for pos_idx, (crop_name, seed_item) in enumerate(plant_plan):
            while next_plot_candidate in occupied_indices:
                next_plot_candidate += 1
            plot_idx = next_plot_candidate
            occupied_indices.add(plot_idx)

            bag_pt = FARM_SEED_BAG_PTS.get(crop_name, FARM_SEED_BAG_PTS["小麦"])
            plot_pt = FARM_PLOT_TARGET_PTS[plot_idx % len(FARM_PLOT_TARGET_PTS)]
            safe_drag(
                ctx,
                bag_pt[0],
                bag_pt[1],
                plot_pt[0],
                plot_pt[1],
                label=f"task:farm_plant:{crop_name}:plot_{plot_idx}",
            )
            ts_ms = live_now_ms(ctx)

            # 单块播种即时落盘，确保软抢占退出时已完成地块 100% 持久化不丢失
            entry_payload = {
                "plotIndex": plot_idx,
                "crop": crop_name,
                "plantedAt": ts_ms,
            }
            saved_state = await ctx.sink.upsert_farm_plots(
                ctx.account_id,
                {plot_idx: entry_payload},
                remove_plots=pending_removes if pending_removes else None,
                now_ms=ts_ms,
            )
            ctx.runtime_state = dict(saved_state)

            in_prog_patch: dict[str, int] = {crop_name: yield_per_plot}
            if pending_removes:
                pending_removes.clear()
                wave_state["harvest_released"] = True
                for old_c, d_val in released_in_progress_deltas.items():
                    in_prog_patch[old_c] = in_prog_patch.get(old_c, 0) + d_val

            wave_state["remaining_empty"] = max(
                0, int(wave_state.get("remaining_empty", 0)) - 1
            )
            if ctx.ledger is not None:
                ctx.ledger.record_stock_delta(
                    {seed_item: -1},
                    in_progress_deltas=in_prog_patch,
                )
                sync_context_from_shared_ledger(ctx)
            else:
                working_stock[seed_item] = max(0, working_stock.get(seed_item, 0) - 1)
                sync_working_stock_to_context(ctx, working_stock)
                for c_k, d_v in in_prog_patch.items():
                    ctx.in_progress[c_k] = max(0, ctx.in_progress.get(c_k, 0) + d_v)

            planted_by_crop_now[crop_name] = planted_by_crop_now.get(crop_name, 0) + 1
            planted_records_now.append(
                FarmPlantingRecord(
                    plot_index=plot_idx,
                    crop=crop_name,
                    seed_item=seed_item,
                    planted_at_ms=ts_ms,
                )
            )

            # 中耗时安全检查点：单块播种落盘后检测内层软抢占信号
            if ctx.should_preempt():
                if pos_idx < len(plant_plan) - 1:
                    preempted_now = True
                break

        exit_frame = capture_frame(ctx)
        _close_farm_if_not_clean_hud(ctx, exit_frame, label="task:farm:close")

        prev_replant = ctx.farm_replant
        merged_records = (
            list(prev_replant.planted_records) if prev_replant is not None else []
        ) + planted_records_now
        merged_by_crop: dict[str, int] = (
            dict(prev_replant.planted_by_crop) if prev_replant is not None else {}
        )
        for c_k, c_cnt in planted_by_crop_now.items():
            merged_by_crop[c_k] = merged_by_crop.get(c_k, 0) + c_cnt

        ctx.farm_replant = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=int(wave_state.get("initial_available_empty", available_empty)),
            planted_records=tuple(merged_records),
            planted_by_crop=merged_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
        )

        event = TaskEventContribution(
            module="农田",
            status="success",
            title="农田播种补种完成",
            desc=f"农田补种 {len(planted_records_now)} 块",
            meta={"plantedPlots": len(planted_records_now)},
        )

        if preempted_now:
            return TaskExecutionOutcome.preempted(
                made_progress=bool(planted_records_now),
                resume_context={"remaining_empty": int(wave_state["remaining_empty"])},
                event=event if planted_records_now else None,
            )

        wave_state["replant_runs"] = int(wave_state.get("replant_runs", 0)) + 1
        if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
            for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                if c_gap.net_gap > 0:
                    ctx.ledger.mark_no_progress(item=c_name)
            sync_context_from_shared_ledger(ctx)

        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=bool(planted_records_now),
            event=event if planted_records_now else None,
        )

    async def _run_stage1_harvest(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        farm_plots = runtime_state.get("farmPlots") or {}
        yield_per_plot = max(
            1, int(ctx.projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        # 仅已知作物台账按单块 5 份累加在田预估；冷启动或未知云朵（空 crop）严格保守按 0 计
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

        for crop_name, qty in growing_yield.items():
            ctx.in_progress[crop_name] = ctx.in_progress.get(crop_name, 0) + qty

        if not ctx.projection.farm.enabled:
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=False,
                growing_crop_yield_from_ledger=growing_yield,
            )
            return None

        if ctx.degradation.is_building_degraded("农田"):
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return None

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage1:open_farm")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        header_lines = ocr_roi(ctx, farm_frame, FARM_HEADER_ROI, roi_name="farm_header")
        prompt_lines = ocr_roi(ctx, farm_frame, FARM_PROMPT_ROI, roi_name="farm_prompt")
        crop_bar_lines = ocr_roi(
            ctx, farm_frame, FARM_TOPLEFT_CROP_BAR_ROI, roi_name="farm_crop_bar"
        )
        crop_lines = ocr_roi(ctx, farm_frame, FARM_STOCK_ROI, roi_name="farm_stock")
        seed_lines = ocr_roi(
            ctx, farm_frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock"
        )

        if (
            not header_lines
            and not prompt_lines
            and not crop_bar_lines
            and not crop_lines
            and not seed_lines
        ):
            if ctx.safety is not None:
                await ctx.safety.report_building_degraded(
                    "农田",
                    module_card="农田",
                    reason="点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过",
                    stage="stage1_farm",
                    frame_bgr=farm_frame.frame_bgr,
                )
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return None

        header_text = " ".join(line.text.strip() for line in header_lines)
        prompt_text = " ".join(line.text.strip() for line in prompt_lines)
        combined_hint = f"{header_text} {prompt_text}".strip()

        empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text)
        mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text)
        empty_plots = int(empty_m.group(1)) if empty_m else 0
        mature_plots = int(mature_m.group(1)) if mature_m else 0

        is_live_harvest_prompt = (mature_m is None) and (
            ("收割" in combined_hint) or ("镰刀" in combined_hint)
        )
        is_live_plant_prompt = (empty_m is None) and (
            ("种植" in combined_hint) or ("拖动种子" in combined_hint)
        )

        crop_stock = parse_topleft_crop_bar(crop_bar_lines)
        crop_stock.update(parse_named_counts(crop_lines))
        seed_stock = parse_named_counts(seed_lines)

        known_ledger_plots = (
            sum(1 for e in farm_plots.values() if isinstance(e, Mapping))
            if isinstance(farm_plots, Mapping)
            else 0
        )

        harvested = 0
        exit_frame = farm_frame
        if is_live_harvest_prompt:
            if ctx.projection.farm.harvest_enabled:
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="stage1:farm_harvest_sickle_z1",
                )
                exit_frame = capture_frame(ctx)
                if not require_ports(ctx).vision.check_clean_hud(exit_frame.frame_bgr).is_clean_hud:
                    post_prompts = ocr_roi(
                        ctx, exit_frame, FARM_PROMPT_ROI, roi_name="farm_prompt"
                    )
                    post_prompt_txt = " ".join(l.text.strip() for l in post_prompts)
                    if ("收割" in post_prompt_txt) or ("镰刀" in post_prompt_txt):
                        _drag_sickle_z_sweep(
                            ctx,
                            FARM_SICKLE_Z_PATH_SECONDARY,
                            label="stage1:farm_harvest_sickle_z2",
                        )
                        exit_frame = capture_frame(ctx)
                    if not require_ports(ctx).vision.check_clean_hud(exit_frame.frame_bgr).is_clean_hud:
                        refreshed_crops = parse_topleft_crop_bar(
                            ocr_roi(
                                ctx,
                                exit_frame,
                                FARM_TOPLEFT_CROP_BAR_ROI,
                                roi_name="farm_crop_bar",
                            )
                        )
                        if refreshed_crops:
                            crop_stock.update(refreshed_crops)
                harvested = (
                    known_ledger_plots
                    if known_ledger_plots > 0
                    else LIVE_DEFAULT_FARM_PLOT_COUNT
                )
        else:
            if is_live_plant_prompt and empty_plots <= 0:
                empty_plots = LIVE_DEFAULT_FARM_PLOT_COUNT
            if ctx.projection.farm.harvest_enabled and mature_plots > 0:
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="stage1:farm_harvest_sickle",
                )
                harvested = mature_plots

        _close_farm_if_not_clean_hud(ctx, exit_frame, label="stage1:close_farm")

        ctx.stock.update(crop_stock)
        if seed_stock:
            ctx.stock.update(seed_stock)
        ctx.farm_harvest = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=empty_plots,
            crop_stock=crop_stock,
            seed_stock=seed_stock,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=False,
        )

        if harvested <= 0:
            return None
        return StageModuleOutcome(
            event=StageEventContribution(
                module="农田",
                status="success",
                title="阶段 1 收货建账完成",
                desc=f"农田收割 {harvested} 块",
                meta={"harvestedPlots": harvested},
                priority=20,
            ),
            busy_work=False,
        )

    async def _run_stage4_replant(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        farm_cfg = ctx.projection.farm
        stage1_farm = ctx.farm_harvest or FarmHarvestSnapshot(enabled=farm_cfg.enabled)

        if not farm_cfg.enabled or not farm_cfg.planting_enabled:
            ctx.farm_replant = FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
            return None

        if stage1_farm.degraded or ctx.degradation.is_building_degraded("农田"):
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            return None

        available_empty = max(
            0, int(stage1_farm.empty_plots) + int(stage1_farm.harvested_plots)
        )
        if available_empty <= 0:
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=0,
                skipped_reason="no_empty_plots",
            )
            return None

        working_stock = extract_free_working_stock(ctx)
        working_in_progress = dict(ctx.in_progress)

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        existing_plots_raw = dict(runtime_state.get("farmPlots") or {})

        # 阶段 1 收割了 harvested_plots 块成熟地块：按最旧播种时间移除对应台账条目以释放地块编号
        removed_plot_ids: list[int] = []
        if stage1_farm.harvested_plots > 0 and existing_plots_raw:
            sorted_existing = sorted(
                existing_plots_raw.values(),
                key=lambda item: (
                    int(item.get("plantedAt") or 0),
                    int(item.get("plotIndex", 0)),
                ),
            )
            for entry in sorted_existing[: stage1_farm.harvested_plots]:
                pidx = int(entry.get("plotIndex", 0))
                removed_plot_ids.append(pidx)
                existing_plots_raw.pop(str(pidx), None)

        yield_per_plot = max(
            1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        # 优先消费阶段 1 选种厂详情卡写入 ctx.stock（经阶段 2 预留扣减后的 working_stock）的精确作物种子单一真值源
        seed_stock: dict[str, int] = {}
        for crop_name in CANONICAL_CROP_ORDER:
            s_name = f"{crop_name}种子"
            if s_name in working_stock or s_name in ctx.stock:
                seed_stock[s_name] = max(0, int(working_stock.get(s_name, 0)))
            elif s_name in stage1_farm.seed_stock:
                seed_stock[s_name] = max(0, int(stage1_farm.seed_stock[s_name]))

        crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name in working_stock:
                crop_stock[crop_name] = max(0, int(working_stock[crop_name]))

        growing_yield: dict[str, int] = {}
        for entry in existing_plots_raw.values():
            if not isinstance(entry, Mapping):
                continue
            c_name = str(entry.get("crop", "") or "").strip()
            if c_name:
                growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot

        plant_plan: list[tuple[str, str]] = []
        temp_seeds = dict(seed_stock)
        remaining_empty = available_empty

        priority_order = [t.item_id for t in farm_cfg.crop_targets]
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name not in priority_order:
                priority_order.append(crop_name)

        if farm_cfg.plant_mode == "demand":
            gaps = ctx.farm_crop_gaps
            ordered_crops = [c for c in priority_order if c in gaps] + [
                c for c in gaps if c not in priority_order
            ]
            for crop_name in ordered_crops:
                if remaining_empty <= 0:
                    break
                gap = gaps[crop_name]
                seed_item = gap.seed_item or f"{crop_name}种子"
                can_plant = min(
                    remaining_empty,
                    gap.plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        elif farm_cfg.plant_mode == "custom":
            for target in farm_cfg.active_crop_targets:
                if remaining_empty <= 0:
                    break
                crop_name = target.item_id
                seed_item = target.seed_item or f"{crop_name}种子"
                cur_total = crop_stock.get(crop_name, 0) + growing_yield.get(crop_name, 0)
                gap_qty = max(0, target.stock - cur_total)
                if gap_qty <= 0:
                    continue
                plots_needed = math.ceil(gap_qty / yield_per_plot)
                can_plant = min(
                    remaining_empty,
                    plots_needed,
                    max(0, temp_seeds.get(seed_item, 0)),
                )
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        else:
            # automatic 模式：绝不点击 farm_auto_plant_vip，按当前总库存（现货+在田）最低优先顺序补种
            projected_totals = {
                c: crop_stock.get(c, 0) + growing_yield.get(c, 0)
                for c in priority_order
            }
            while remaining_empty > 0:
                candidates = [
                    c for c in priority_order if temp_seeds.get(f"{c}种子", 0) > 0
                ]
                if not candidates:
                    break
                candidates.sort(
                    key=lambda c: (projected_totals.get(c, 0), priority_order.index(c))
                )
                chosen = candidates[0]
                seed_item = f"{chosen}种子"
                plant_plan.append((chosen, seed_item))
                temp_seeds[seed_item] -= 1
                projected_totals[chosen] = projected_totals.get(chosen, 0) + yield_per_plot
                remaining_empty -= 1

        if not plant_plan:
            if removed_plot_ids:
                saved_rt = await ctx.sink.upsert_farm_plots(
                    ctx.account_id,
                    {},
                    remove_plots=removed_plot_ids,
                    now_ms=live_now_ms(ctx),
                )
                ctx.runtime_state = dict(saved_rt)
            ctx.farm_replant = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=available_empty,
                skipped_reason="no_seed_or_demand_to_plant",
                persisted_farm_plots=existing_plots_raw,
            )
            return None

        safe_click(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage4:farm:open")
        farm_frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, farm_frame)

        occupied_indices = {
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        }
        planted_records: list[FarmPlantingRecord] = []
        planted_by_crop: dict[str, int] = {}
        new_plot_entries: dict[int, dict[str, Any]] = {}

        next_plot_candidate = 0
        for crop_name, seed_item in plant_plan:
            while next_plot_candidate in occupied_indices:
                next_plot_candidate += 1
            plot_idx = next_plot_candidate
            occupied_indices.add(plot_idx)

            bag_pt = FARM_SEED_BAG_PTS.get(crop_name, FARM_SEED_BAG_PTS["小麦"])
            plot_pt = FARM_PLOT_TARGET_PTS[plot_idx % len(FARM_PLOT_TARGET_PTS)]
            safe_drag(
                ctx,
                bag_pt[0],
                bag_pt[1],
                plot_pt[0],
                plot_pt[1],
                label=f"stage4:farm_plant:{crop_name}:plot_{plot_idx}",
            )
            ts_ms = live_now_ms(ctx)

            working_stock[seed_item] = max(0, working_stock.get(seed_item, 0) - 1)
            working_in_progress[crop_name] = (
                working_in_progress.get(crop_name, 0) + yield_per_plot
            )
            planted_by_crop[crop_name] = planted_by_crop.get(crop_name, 0) + 1
            planted_records.append(
                FarmPlantingRecord(
                    plot_index=plot_idx,
                    crop=crop_name,
                    seed_item=seed_item,
                    planted_at_ms=ts_ms,
                )
            )
            new_plot_entries[plot_idx] = {
                "plotIndex": plot_idx,
                "crop": crop_name,
                "plantedAt": ts_ms,
            }

        exit_frame = capture_frame(ctx)
        _close_farm_if_not_clean_hud(ctx, exit_frame, label="stage4:farm:close")

        saved_state = await ctx.sink.upsert_farm_plots(
            ctx.account_id,
            new_plot_entries,
            remove_plots=removed_plot_ids if removed_plot_ids else None,
            now_ms=live_now_ms(ctx),
        )
        ctx.runtime_state = dict(saved_state)
        sync_working_stock_to_context(ctx, working_stock)
        ctx.in_progress = working_in_progress

        ctx.farm_replant = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=available_empty,
            planted_records=tuple(planted_records),
            planted_by_crop=planted_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
        )
        return StageModuleOutcome(
            event=StageEventContribution(
                module="农田",
                status="success",
                title="阶段 4 农田补种与工厂排产完成",
                desc=f"农田补种 {len(planted_records)} 块",
                meta={"plantedPlots": len(planted_records)},
                priority=20,
            ),
            busy_work=True,
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.OBSERVATION:
            return await self._run_stage1_harvest(ctx)
        if stage == StageSlot.PRODUCTION:
            return await self._run_stage4_replant(ctx)
        return None

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        s1_farm = ctx.farm_harvest
        s4_farm = ctx.farm_replant
        runtime_state = ctx.runtime_state

        harvested = s1_farm.harvested_plots if s1_farm is not None else 0
        planted = len(s4_farm.planted_records) if s4_farm is not None else 0
        empty_after = max(
            0, (s1_farm.empty_plots if s1_farm is not None else 0) - planted
        )

        grid_items: list[dict[str, Any]] = []
        if s1_farm is not None:
            for crop_name, qty in s1_farm.crop_stock.items():
                seed_key = f"{crop_name}种子"
                seed_qty = (
                    ctx.stock[seed_key]
                    if seed_key in ctx.stock
                    else s1_farm.seed_stock.get(seed_key)
                )
                val_text = f"作物库存 {qty}" + (
                    f" · 种子 {seed_qty}" if seed_qty is not None else ""
                )
                item_obj: dict[str, Any] = {
                    "id": f"crop_{crop_name}",
                    "label": crop_name,
                    "value": val_text,
                }
                if s4_farm is not None and s4_farm.planted_by_crop.get(crop_name, 0) > 0:
                    item_obj["badge"] = f"本轮种 {s4_farm.planted_by_crop[crop_name]} 块"
                grid_items.append(item_obj)

        if not grid_items and runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
            for plot_id, info in list(runtime_state["farmPlots"].items())[:9]:
                if isinstance(info, Mapping):
                    crop_label = str(info.get("crop", "") or "").strip() or "未知作物"
                    grid_items.append(
                        {
                            "id": f"plot_{plot_id}",
                            "label": f"{plot_id}号耕地 · {crop_label}",
                            "value": "台账记录生长中",
                        }
                    )

        kv_list: list[dict[str, Any]] = [
            {"label": "种植模式", "value": projection.farm.plant_mode},
            {
                "label": "自动收割",
                "value": "开启" if projection.farm.harvest_enabled else "关闭",
            },
            {
                "label": "缺种借用选种厂",
                "value": "开启" if projection.farm.use_seed_factory_on_shortage else "关闭",
            },
            {
                "label": "本轮收割 / 补种",
                "value": f"收割 {harvested} 块 · 补种 {planted} 块",
            },
        ]

        merged_plots: dict[str, dict[str, Any]] = {}
        if runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
            for pid, info in runtime_state["farmPlots"].items():
                if isinstance(info, Mapping):
                    crop_txt = str(info.get("crop", "") or "").strip() or "未知作物"
                    merged_plots[str(pid)] = {
                        "crop": crop_txt,
                        "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                        "status": "台账生长中",
                    }
        if s4_farm is not None:
            if s4_farm.persisted_farm_plots:
                for pid, info in s4_farm.persisted_farm_plots.items():
                    if isinstance(info, Mapping) and str(pid) not in merged_plots:
                        crop_txt = str(info.get("crop", "") or "").strip() or "未知作物"
                        merged_plots[str(pid)] = {
                            "crop": crop_txt,
                            "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                            "status": "台账生长中",
                        }
            for rec in s4_farm.planted_records:
                merged_plots[str(rec.plot_index)] = {
                    "crop": rec.crop,
                    "plantedAt": rec.planted_at_ms,
                    "status": "本轮新种",
                }

        def _plot_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
            try:
                return (0, f"{int(item[0]):04d}")
            except ValueError:
                return (1, item[0])

        farm_plot_rows: list[dict[str, Any]] = []
        for pid, pinfo in sorted(merged_plots.items(), key=_plot_sort_key):
            raw_ts = pinfo.get("plantedAt")
            ts_text = (
                format_shanghai_datetime(int(raw_ts))
                if isinstance(raw_ts, (int, float)) and raw_ts > 0
                else "--"
            )
            farm_plot_rows.append(
                {
                    "plot": f"{pid}号耕地",
                    "crop": pinfo["crop"],
                    "plantedAt": ts_text,
                    "status": pinfo["status"],
                }
            )

        farm_tables: list[dict[str, Any]] = [
            {
                "id": "farm_planted_plots",
                "label": "播种地块台账表",
                "title": "播种地块台账表",
                "columns": [
                    {"key": "plot", "label": "地块"},
                    {"key": "crop", "label": "作物"},
                    {"key": "plantedAt", "label": "播种时间"},
                    {"key": "status", "label": "状态"},
                ],
                "rows": farm_plot_rows,
            }
        ]

        header_stats: list[dict[str, Any]] = [
            {"label": "种植模式", "value": projection.farm.plant_mode},
            {
                "label": "本轮收割",
                "value": f"{harvested} 块",
                "color": "green" if harvested > 0 else "blue",
            },
            {"label": "本轮补种", "value": f"{planted} 块"},
            {"label": "空余耕地", "value": f"{empty_after} 块"},
        ]

        has_inspected = s1_farm is not None or s4_farm is not None
        latest_status = (
            "success"
            if (harvested > 0 or planted > 0)
            else ("running" if projection.farm.enabled else "waiting")
        )
        return CardContribution(
            card_name="农田",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid={"columns": 3, "items": grid_items} if grid_items else None,
            tables=farm_tables,
            meta={"schedulingProjection": ctx.projection_summary["farm"]},
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": (
                    f"农田巡检完成（收割 {harvested} 块 · 补种 {planted} 块）"
                    if has_inspected
                    else f"农田种植模式：{projection.farm.plant_mode}"
                ),
                "desc": (
                    "允许缺种借用选种厂"
                    if projection.farm.use_seed_factory_on_shortage
                    else "不借用选种厂"
                ),
            },
        )


__all__ = [
    "FARM_ENTRY_PT",
    "FARM_HEADER_ROI",
    "FARM_PLOT_TARGET_PTS",
    "FARM_PROMPT_ROI",
    "FARM_SAFE_DISMISS_PT",
    "FARM_SEED_BAG_PTS",
    "FARM_SEED_STOCK_ROI",
    "FARM_SICKLE_DRAG_END_PT",
    "FARM_SICKLE_DRAG_START_PT",
    "FARM_SICKLE_Z_PATH_PRIMARY",
    "FARM_SICKLE_Z_PATH_SECONDARY",
    "FARM_STOCK_ROI",
    "FARM_TOPLEFT_CROP_BAR_ROI",
    "IslandFarmModule",
    "parse_topleft_crop_bar",
]
