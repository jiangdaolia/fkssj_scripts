"""基地农作物收割与三模式补种模块（`island.farm`）。

独立职责（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 前置收割（`island.farm:harvest`）：读取 SQLite 持久化播种地块台账（单块 5 份，
   冷启动未知云朵保守按 0 计），执行镰刀拖拽成熟收割并读取作物/作物种子库存写入 `CycleContext`；
   面板空识别时按当前会话局部降级农田而不触发全局熔断。
2. 农田补种（`island.farm:replant`）：释放已收割最旧地块台账后，按 `demand / custom / automatic`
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
# 1. 装备厂视口复位后轻拖镜头，将原本被左侧快捷栏遮挡/裁出视野的全部农田居中拉入主视野
FARM_CAMERA_PAN_START_PT: tuple[float, float] = (260.0, 1020.0)
FARM_CAMERA_PAN_END_PT: tuple[float, float] = (500.0, 860.0)
# 2. 农田居中视野下的多地块探查点（严格落在安全农田核内 x∈[280,540], y∈[780,1100]，远离装备厂与筒仓）
# 今后农田追加时可直接增补探查点与扫描范围
FARM_PLOT_PROBE_PTS: tuple[tuple[float, float], ...] = (
    (430.0, 880.0),
    (540.0, 930.0),
    (440.0, 1020.0),
    (280.0, 1100.0),
    (530.0, 780.0),
    (310.0, 820.0),
)
FARM_ENTRY_PT: tuple[float, float] = FARM_PLOT_PROBE_PTS[0]
FARM_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)
FARM_SICKLE_DRAG_START_PT: tuple[float, float] = (480.0, 1440.0)
FARM_SICKLE_DRAG_END_PT: tuple[float, float] = (380.0, 1120.0)

# 3. 覆盖整片农田安全视野（x∈[70,640], y∈[635,1140]，7 道水平往返，距 10 类付费硬黑名单保持安全距离）
# 即使点中不同地块导致游戏镜头自动微调居中，仍能正面无死角扫过全部现有及在建地块
FARM_SICKLE_Z_PATH_PRIMARY: tuple[tuple[float, float], ...] = (
    (70.0, 1140.0),
    (640.0, 1140.0),
    (640.0, 1055.0),
    (70.0, 1055.0),
    (70.0, 970.0),
    (640.0, 970.0),
    (640.0, 885.0),
    (70.0, 885.0),
    (70.0, 800.0),
    (640.0, 800.0),
    (640.0, 715.0),
    (70.0, 715.0),
    (70.0, 635.0),
    (640.0, 635.0),
)
FARM_SICKLE_Z_PATH_SECONDARY: tuple[tuple[float, float], ...] = (
    (640.0, 635.0),
    (70.0, 635.0),
    (70.0, 720.0),
    (640.0, 720.0),
    (640.0, 805.0),
    (70.0, 805.0),
    (70.0, 890.0),
    (640.0, 890.0),
    (640.0, 975.0),
    (70.0, 975.0),
    (70.0, 1060.0),
    (640.0, 1060.0),
    (640.0, 1140.0),
    (70.0, 1140.0),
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


def compute_harvested_plots_from_crop_delta(
    before_crops: Mapping[str, int],
    after_crops: Mapping[str, int],
    *,
    yield_per_plot: int = DEFAULT_CROP_YIELD_PER_PLOT,
) -> tuple[int, dict[str, int]]:
    """通过收割前后左上角农作物库存净增量反推真实收割地块数与分作物入库明细。"""
    per_plot = max(1, int(yield_per_plot))
    gained: dict[str, int] = {}
    plots = 0
    for crop_name, after_qty in after_crops.items():
        if crop_name not in before_crops:
            continue
        delta = int(after_qty) - int(before_crops[crop_name])
        if delta > 0:
            gained[crop_name] = delta
            plots += max(1, int(math.ceil(delta / per_plot)))
    return plots, gained


def _pan_camera_to_farm_center(
    ctx: CycleContext,
    *,
    label: str = "task:farm_camera_pan",
) -> None:
    """在装备厂视口复位后轻拖画面，将左下方全部农田居中拉入无遮挡主视野。"""
    safe_drag(
        ctx,
        FARM_CAMERA_PAN_START_PT[0],
        FARM_CAMERA_PAN_START_PT[1],
        FARM_CAMERA_PAN_END_PT[0],
        FARM_CAMERA_PAN_END_PT[1],
        label=label,
    )


def _drag_sickle_z_sweep(
    ctx: CycleContext,
    waypoints: Sequence[tuple[float, float]],
    *,
    label: str,
    step_px: float = 28.0,
    min_steps_per_segment: int = 4,
    step_delay_s: float = 0.016,
) -> None:
    """从真实镰刀中心 (480, 1440) 按压不松手执行等步长慢速多道往返全覆盖收割拖拽。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    driver = ports.input_driver
    sx, sy = FARM_SICKLE_DRAG_START_PT
    last_x, last_y = sx, sy
    eff_delay = max(0.0, float(step_delay_s)) if ctx.post_click_settle_s > 0.0 else 0.0
    max_step_px = max(8.0, float(step_px))
    min_steps = max(1, int(min_steps_per_segment))

    driver.mouse_down(sx, sy)
    try:
        for wx, wy in waypoints:
            tx, ty = float(wx), float(wy)
            seg_sx, seg_sy = last_x, last_y
            dist = math.hypot(tx - seg_sx, ty - seg_sy)
            n_seg_steps = max(min_steps, int(math.ceil(dist / max_step_px)))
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

        from backend.engine.modules.island._supply_helpers import RED_BACK_PT

        _pan_camera_to_farm_center(ctx)

        before_crops: dict[str, int] = {}
        crop_stock: dict[str, int] = {}
        seed_stock: dict[str, int] = {}
        empty_plots = 0
        mature_plots = 0
        is_live_harvest_prompt = False
        is_live_plant_prompt = False
        saw_any_farm_ocr = False
        recheck_crop_pt: tuple[float, float] = FARM_ENTRY_PT
        farm_frame: CapturedFrame | None = None

        for probe_idx, (px, py) in enumerate(FARM_PLOT_PROBE_PTS):
            raise_if_interrupted(ctx)
            click_label = "task:open_farm" if probe_idx == 0 else f"task:probe_farm_{probe_idx}"
            safe_click(ctx, px, py, label=click_label)
            farm_frame = capture_frame(ctx)
            dismiss_shortage_modal_if_present(ctx, farm_frame)

            try:
                hud_chk = require_ports(ctx).vision.check_clean_hud(farm_frame.frame_bgr)
                is_clean_now = bool(hud_chk.is_clean_hud)
                has_red_back = bool(hud_chk.has_red_back_button)
            except RuntimeError:
                is_clean_now = False
                has_red_back = False

            header_lines = ocr_roi(ctx, farm_frame, FARM_HEADER_ROI, roi_name="farm_header")
            prompt_lines = ocr_roi(ctx, farm_frame, FARM_PROMPT_ROI, roi_name="farm_prompt")
            header_text_now = " ".join(line.text.strip() for line in header_lines)
            prompt_text_now = " ".join(line.text.strip() for line in prompt_lines)
            combined_now = f"{header_text_now} {prompt_text_now}".strip()
            has_farm_hint = any(
                kw in combined_now
                for kw in ("农田", "空地", "成熟", "收割", "镰刀", "种植", "拖动种子")
            )

            if is_clean_now and not has_farm_hint:
                # 仍在干净 HUD 主界面且无任何农田提示语（点到水面/空隙未打开农田），严禁将左上角基础原料栏 3800 误读为农作物库存
                continue

            if has_red_back and not has_farm_hint:
                # 实机农田面板无红返回按钮；若出现红返回且无农田关键字，说明误点进周边建筑面板（如装备厂），立即退回主城
                safe_click(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label=f"task:farm_probe_exit_building_{probe_idx}",
                )
                continue

            crop_bar_lines = ocr_roi(
                ctx, farm_frame, FARM_TOPLEFT_CROP_BAR_ROI, roi_name="farm_crop_bar"
            )
            crop_lines = ocr_roi(ctx, farm_frame, FARM_STOCK_ROI, roi_name="farm_stock")
            seed_lines = ocr_roi(
                ctx, farm_frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock"
            )

            if not (
                header_lines
                or prompt_lines
                or crop_bar_lines
                or crop_lines
                or seed_lines
            ):
                if not saw_any_farm_ocr:
                    # 非干净 HUD 且全部 5 个农田 OCR ROI 均为空 -> 判定面板异常，不再无意义续点
                    break
                continue

            saw_any_farm_ocr = True
            cur_bar_crops = parse_topleft_crop_bar(crop_bar_lines)
            if cur_bar_crops:
                if not before_crops:
                    before_crops = dict(cur_bar_crops)
                crop_stock.update(cur_bar_crops)
                recheck_crop_pt = (px, py)
            crop_stock.update(parse_named_counts(crop_lines))
            seed_stock.update(parse_named_counts(seed_lines))

            empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text_now)
            mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text_now)
            if empty_m is not None or mature_m is not None:
                empty_plots = int(empty_m.group(1)) if empty_m else 0
                mature_plots = int(mature_m.group(1)) if mature_m else 0
                if mature_m is None and (("收割" in combined_now) or ("镰刀" in combined_now)):
                    is_live_harvest_prompt = True
                break

            if ("收割" in combined_now) or ("镰刀" in combined_now):
                is_live_harvest_prompt = True
                if cur_bar_crops:
                    before_crops = dict(cur_bar_crops)
                recheck_crop_pt = (px, py)
                break

            if ("种植" in combined_now) or ("拖动种子" in combined_now):
                is_live_plant_prompt = True

            # 点到空地/非收割态，若仍在农田面板内则点上方安全空白收起后再探查下一块田
            _close_farm_if_not_clean_hud(
                ctx,
                farm_frame,
                label=f"task:close_farm_probe_{probe_idx}",
            )

        if not saw_any_farm_ocr or farm_frame is None:
            reason_msg = "点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过"
            if ctx.safety is not None and farm_frame is not None:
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
            if farm_frame is not None:
                _close_farm_if_not_clean_hud(ctx, farm_frame, label="task:close_farm_degraded")
            ctx.farm_harvest = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            return TaskExecutionOutcome.degraded(reason_msg)

        harvested = 0
        gained_crops: dict[str, int] = {}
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
                after_crops: dict[str, int] = {}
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

                # 读取收割后左上角作物库存：若仍在农田面板直接读；若已自动退回主城且未软抢占则轻点空地复核库存后再安全关闭
                if not require_ports(ctx).vision.check_clean_hud(exit_frame.frame_bgr).is_clean_hud:
                    after_crops = parse_topleft_crop_bar(
                        ocr_roi(
                            ctx,
                            exit_frame,
                            FARM_TOPLEFT_CROP_BAR_ROI,
                            roi_name="farm_crop_bar",
                        )
                    )
                elif before_crops and not preempted_mid_harvest:
                    safe_click(
                        ctx,
                        recheck_crop_pt[0],
                        recheck_crop_pt[1],
                        label="task:farm_recheck_crop_bar",
                    )
                    recheck_frame = capture_frame(ctx)
                    after_crops = parse_topleft_crop_bar(
                        ocr_roi(
                            ctx,
                            recheck_frame,
                            FARM_TOPLEFT_CROP_BAR_ROI,
                            roi_name="farm_crop_bar",
                        )
                    )
                    exit_frame = recheck_frame

                if after_crops:
                    crop_stock.update(after_crops)

                if before_crops and after_crops:
                    harvested, gained_crops = compute_harvested_plots_from_crop_delta(
                        before_crops,
                        after_crops,
                        yield_per_plot=yield_per_plot,
                    )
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

        gain_summary = (
            "（" + "、".join(f"{k}+{v}" for k, v in gained_crops.items()) + "）"
            if gained_crops
            else ""
        )
        event = (
            TaskEventContribution(
                module="农田",
                status="success",
                title="农田成熟收割完成",
                desc=f"农田收割 {harvested} 块{gain_summary}",
                meta={
                    "harvestedPlots": harvested,
                    "gainedCrops": dict(gained_crops),
                },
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
