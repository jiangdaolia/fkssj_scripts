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

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.executor import (
    DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
    TaskPipelineConfig,
    TaskPipelineExecutor,
)
from backend.engine.mock_engine import format_shanghai_datetime
from backend.engine.modules.island._supply_helpers import (
    EQUIP_SHORTCUT_PT,
    FARM_WAVE_STATE_KEY,
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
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
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.ports import CapturedFrame, OcrLine

FACT_FARM_PLOTS: str = "island.farm:plots"
_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"
_FARM_LAST_FRAME_KEY = "island.farm:_last_frame"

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


def _legacy_ctx(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if isinstance(ctx, CycleContext):
        return ctx
    getter = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(getter):
        return getter()
    return None


def _post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    if hasattr(ctx, "post_click_settle_s"):
        return max(0.0, float(getattr(ctx, "post_click_settle_s")))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(getattr(tuning, "post_click_settle_s", 0.0)))
    return 0.0


def _resolve_farm_cfg(ctx_or_view: Any) -> Any:
    proj = getattr(ctx_or_view, "projection", None)
    if proj is not None:
        return proj.farm
    cfg = getattr(ctx_or_view, "desired_config", None)
    return project_scheduling_config(cfg or {}).farm


def _safe_click_farm(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    eff_settle = _post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=eff_settle,
    )


def _safe_drag_farm(
    ctx: TaskExecutionContext | CycleContext,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str,
    settle_s: float | None = None,
) -> None:
    eff_settle = _post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    safe_drag(
        ctx,  # type: ignore[arg-type]
        x1,
        y1,
        x2,
        y2,
        label=label,
        settle_s=eff_settle,
    )


def _dismiss_shortage_modal_farm(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "stage_shortage_modal_close",
) -> bool:
    ports = require_ports(ctx)  # type: ignore[arg-type]
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,  # type: ignore[arg-type]
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=_post_click_settle_s(ctx),
    )


def _ensure_stage1_camera_reset_farm(ctx: TaskExecutionContext | CycleContext) -> None:
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY):
        return
    _safe_click_farm(
        ctx,
        EQUIP_SHORTCUT_PT[0],
        EQUIP_SHORTCUT_PT[1],
        label="stage1:equip_camera_reset",
    )
    _safe_click_farm(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label="stage1:equip_reset_back",
    )
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)


def _sync_legacy_from_ledger(ctx: TaskExecutionContext | CycleContext) -> None:
    legacy = _legacy_ctx(ctx)
    if legacy is not None and legacy.ledger is not None:
        sync_context_from_shared_ledger(legacy)


def _extract_free_working_stock_farm(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    if ctx.ledger is not None:
        stock_map = dict(ctx.ledger.stock)
        reserved_map = (
            dict(ctx.ledger.gap_plan.total_reserved)
            if ctx.ledger.gap_plan is not None
            else {}
        )
        return {
            str(k): max(0, int(stock_map.get(k, 0)) - int(reserved_map.get(k, 0)))
            for k in (set(stock_map.keys()) | set(reserved_map.keys()))
        }
    legacy = _legacy_ctx(ctx)
    if legacy is not None:
        return extract_free_working_stock(legacy)
    return {}


async def _persist_farm_plots(
    ctx: TaskExecutionContext | CycleContext,
    upsert_map: Mapping[int, Mapping[str, Any]],
    *,
    remove_plots: Sequence[int] | None = None,
    now_ms: int,
) -> dict[str, Any]:
    if ctx.sink is not None:
        saved = dict(
            await ctx.sink.upsert_farm_plots(
                ctx.account_id,
                dict(upsert_map),
                remove_plots=list(remove_plots) if remove_plots else None,
                now_ms=now_ms,
            )
        )
    else:
        saved = dict(ctx.runtime_state or {})
        plots = dict(saved.get("farmPlots") or {})
        if remove_plots:
            for ridx in remove_plots:
                plots.pop(str(ridx), None)
        for pidx, payload in upsert_map.items():
            plots[str(pidx)] = dict(payload)
        saved["farmPlots"] = plots
    ctx.runtime_state = saved
    legacy = _legacy_ctx(ctx)
    if legacy is not None and legacy is not ctx:
        legacy.runtime_state = saved
    return saved


def _resolve_farm_plots_fact(
    ctx: TaskExecutionContext | CycleContext,
    farm_cfg: Any,
) -> FarmHarvestSnapshot:
    raw_fact: Any = None
    if ctx.fact_store is not None and hasattr(ctx.fact_store, "get_value"):
        raw_fact = ctx.fact_store.get_value(FACT_FARM_PLOTS)
    if isinstance(raw_fact, FarmHarvestSnapshot):
        return raw_fact
    if isinstance(raw_fact, Mapping):
        return FarmHarvestSnapshot(
            enabled=bool(raw_fact.get("enabled", farm_cfg.enabled)),
            harvested_plots=int(
                raw_fact.get("harvested_plots", raw_fact.get("harvestedPlots", 0)) or 0
            ),
            empty_plots=int(
                raw_fact.get("empty_plots", raw_fact.get("emptyPlots", 0)) or 0
            ),
            crop_stock=dict(raw_fact.get("crop_stock", raw_fact.get("cropStock", {})) or {}),
            seed_stock=dict(raw_fact.get("seed_stock", raw_fact.get("seedStock", {})) or {}),
            growing_crop_yield_from_ledger=dict(
                raw_fact.get("growing_crop_yield_from_ledger", {}) or {}
            ),
            degraded=bool(raw_fact.get("degraded", False)),
        )
    legacy = _legacy_ctx(ctx)
    if legacy is not None and legacy.farm_harvest is not None:
        return legacy.farm_harvest
    out_snap = ctx.get_module_output("island.farm:harvest")
    if isinstance(out_snap, FarmHarvestSnapshot):
        return out_snap
    return FarmHarvestSnapshot(enabled=farm_cfg.enabled)


def _is_frame_clean_hud(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    ports = require_ports(ctx)  # type: ignore[arg-type]
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def _drag_sickle_z_sweep(
    ctx: TaskExecutionContext | CycleContext,
    waypoints: Sequence[tuple[float, float]],
    *,
    label: str,
    steps_per_segment: int = 3,
    step_delay_s: float = 0.015,
) -> None:
    """从真实镰刀中心 (447, 1440) 按压不松手执行多点连贯 Z 字全覆盖收割拖拽。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    ports = require_ports(ctx)  # type: ignore[arg-type]
    driver = ports.input_driver
    sx, sy = FARM_SICKLE_DRAG_START_PT
    last_x, last_y = sx, sy
    n_seg_steps = max(1, int(steps_per_segment))
    post_settle = _post_click_settle_s(ctx)
    eff_delay = max(0.0, float(step_delay_s)) if post_settle > 0.0 else 0.0

    driver.mouse_down(sx, sy)
    try:
        for wx, wy in waypoints:
            tx, ty = float(wx), float(wy)
            seg_sx, seg_sy = last_x, last_y
            for s_idx in range(1, n_seg_steps + 1):
                raise_if_interrupted(ctx)  # type: ignore[arg-type]
                if eff_delay > 0.0:
                    sleep_interruptible(ctx, eff_delay)  # type: ignore[arg-type]
                t = s_idx / n_seg_steps
                px = seg_sx + (tx - seg_sx) * t
                py = seg_sy + (ty - seg_sy) * t
                driver.mouse_move(px, py)
                last_x, last_y = px, py
    finally:
        driver.mouse_up(last_x, last_y)

    sleep_interruptible(ctx, post_settle)  # type: ignore[arg-type]


def _close_farm_if_not_clean_hud(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str,
) -> bool:
    """退出农田安全守则：一律先检 check_clean_hud，已自动退回主界面则零点击；未退回才点击上方安全空白 (447, 320)，绝不盲点左下 RED_BACK_PT。"""
    if _is_frame_clean_hud(ctx, frame):
        return False
    _safe_click_farm(
        ctx,
        FARM_SAFE_DISMISS_PT[0],
        FARM_SAFE_DISMISS_PT[1],
        label=label,
        safe_radius_px=8.0,
    )
    return True


async def _load_farm_runtime_state(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, Any]:
    if ctx.sink is not None:
        rs = dict(await ctx.sink.get_runtime_state(ctx.account_id))
        ctx.runtime_state = rs
        legacy = _legacy_ctx(ctx)
        if legacy is not None and legacy is not ctx:
            legacy.runtime_state = rs
        return rs
    return dict(ctx.runtime_state or {})


def _read_farm_panel_ocr(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> dict[str, Any]:
    header_lines = ocr_roi(ctx, frame, FARM_HEADER_ROI, roi_name="farm_header")  # type: ignore[arg-type]
    prompt_lines = ocr_roi(ctx, frame, FARM_PROMPT_ROI, roi_name="farm_prompt")  # type: ignore[arg-type]
    crop_bar_lines = ocr_roi(
        ctx, frame, FARM_TOPLEFT_CROP_BAR_ROI, roi_name="farm_crop_bar"  # type: ignore[arg-type]
    )
    crop_lines = ocr_roi(ctx, frame, FARM_STOCK_ROI, roi_name="farm_stock")  # type: ignore[arg-type]
    seed_lines = ocr_roi(
        ctx, frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock"  # type: ignore[arg-type]
    )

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

    crop_bar_stock = parse_topleft_crop_bar(crop_bar_lines)
    named_crop_stock = parse_named_counts(crop_lines)
    crop_stock = dict(crop_bar_stock)
    crop_stock.update(named_crop_stock)
    seed_stock = parse_named_counts(seed_lines)

    has_farm_header = any(k in header_text for k in ("农田", "空地", "成熟"))
    has_farm_prompt = any(k in prompt_text for k in ("收割", "镰刀", "种植", "拖动种子"))
    has_farm_stock = bool(crop_bar_stock or named_crop_stock or seed_stock)

    return {
        "header_lines": header_lines,
        "prompt_lines": prompt_lines,
        "crop_bar_lines": crop_bar_lines,
        "crop_lines": crop_lines,
        "seed_lines": seed_lines,
        "header_text": header_text,
        "prompt_text": prompt_text,
        "combined_hint": combined_hint,
        "empty_m": empty_m,
        "mature_m": mature_m,
        "empty_plots": empty_plots,
        "mature_plots": mature_plots,
        "is_live_harvest_prompt": is_live_harvest_prompt,
        "is_live_plant_prompt": is_live_plant_prompt,
        "crop_stock": crop_stock,
        "seed_stock": seed_stock,
        "verified": bool(has_farm_header or has_farm_prompt or has_farm_stock),
    }


_FARM_HARVEST_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:harvest",
    display_name="农田收割",
    role=TaskRole.BOOTSTRAP,
    default_order=30,
    finish_scope=FinishScope.CYCLE,
    requires_fresh_ledger=False,
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "harvest"),
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FARM_PLOTS,
            scope=FactScope.WAVE,
            description="农田空地、熟田、作物库存与台账在田产额快照",
        ),
    ),
    leaves_clean_hud=True,
)

_FARM_REPLANT_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:replant",
    display_name="农田补种",
    role=TaskRole.PRODUCER,
    default_tier=PriorityTier.P2,
    default_order=10,
    finish_scope=FinishScope.CYCLE,
    requires_fresh_ledger=True,
    supplies_categories=("crop",),
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "plantingEnabled"),
        ("island", "farm", "plantMode"),
        ("island", "farm", "seedFactory"),
        ("island", "farm", "cropSettings"),
        ("island", "farm", "demandPriority"),
    ),
    requires_facts=(
        FactRequirement(
            fact_key=FACT_FARM_PLOTS,
            hard=True,
            description="农田收割建账产出的空地与作物/种子快照",
        ),
    ),
    leaves_clean_hud=True,
)


class FarmHarvestTask(BaseAutonomousTask):
    """农田收割与空地/作物库存前置事实建账自治任务单元（`island.farm:harvest`）。"""

    descriptor: TaskDescriptor = _FARM_HARVEST_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        farm_cfg = _resolve_farm_cfg(view)
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)
        legacy = _legacy_ctx(ctx)

        runtime_state = await _load_farm_runtime_state(ctx)
        farm_plots = runtime_state.get("farmPlots") or {}
        yield_per_plot = max(
            1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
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
            if legacy is not None:
                for crop_name, qty in growing_yield.items():
                    legacy.in_progress[crop_name] = legacy.in_progress.get(crop_name, 0) + qty
            elif ctx.ledger is not None and growing_yield:
                ctx.ledger.record_stock_delta({}, in_progress_deltas=growing_yield)

        if not farm_cfg.enabled:
            snap = FarmHarvestSnapshot(
                enabled=False,
                growing_crop_yield_from_ledger=growing_yield,
            )
            if legacy is not None:
                legacy.farm_harvest = snap
            return EntryVerificationResult.failed(
                "网页配置农田总开关未开启", target_name="农田"
            )

        if ctx.degradation.is_building_degraded("农田"):
            snap = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            if legacy is not None:
                legacy.farm_harvest = snap
            return EntryVerificationResult.failed("农田建筑已局部降级", target_name="农田")

        _ensure_stage1_camera_reset_farm(ctx)
        _safe_click_farm(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="task:open_farm")
        farm_frame = capture_frame(ctx)  # type: ignore[arg-type]
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, farm_frame)
        _dismiss_shortage_modal_farm(ctx, farm_frame)

        parsed = _read_farm_panel_ocr(ctx, farm_frame)
        if not parsed["verified"]:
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
                        recorded_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                    )
                )
            snap = FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )
            if legacy is not None:
                legacy.farm_harvest = snap
            return EntryVerificationResult.failed(
                reason_msg,
                target_name="农田",
                frame_id=farm_frame.frame_id,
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
            },
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)
        legacy = _legacy_ctx(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        farm_frame: CapturedFrame = ps["farm_frame"]
        parsed: Mapping[str, Any] = ps["parsed"]
        farm_plots = ps.get("farm_plots") or {}
        growing_yield: dict[str, int] = dict(ps.get("growing_yield") or {})
        yield_per_plot = int(
            ps.get("yield_per_plot")
            or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
        )

        empty_plots = int(parsed["empty_plots"])
        mature_plots = int(parsed["mature_plots"])
        is_live_harvest_prompt = bool(parsed["is_live_harvest_prompt"])
        is_live_plant_prompt = bool(parsed["is_live_plant_prompt"])
        crop_stock: dict[str, int] = dict(parsed["crop_stock"])
        seed_stock: dict[str, int] = dict(parsed["seed_stock"])
        prompt_text = str(parsed["prompt_text"])
        before_crop_total = sum(crop_stock.values())

        known_ledger_plots = (
            sum(1 for e in farm_plots.values() if isinstance(e, Mapping))
            if isinstance(farm_plots, Mapping)
            else 0
        )

        harvested = 0
        exit_frame = farm_frame
        preempted_mid_harvest = False
        action_evidences: list[ActionEvidence] = []
        no_change_attempts = 0
        unmet_goal_without_progress = False
        verified_noop = False
        verified_noop_reason = ""

        if is_live_harvest_prompt:
            if not farm_cfg.harvest_enabled:
                verified_noop = True
                verified_noop_reason = "农田自动收割开关未开启"
            else:
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="task:farm_harvest_sickle_z1",
                )
                exit_frame = capture_frame(ctx)  # type: ignore[arg-type]
                ctx.set_module_output(_FARM_LAST_FRAME_KEY, exit_frame)
                sweeps_done = 1

                auto_returned = _is_frame_clean_hud(ctx, exit_frame)
                still_harvest_prompt = False
                post_prompt_txt = ""
                if not auto_returned:
                    post_parsed = _read_farm_panel_ocr(ctx, exit_frame)
                    post_prompt_txt = str(post_parsed["prompt_text"])
                    if post_parsed["crop_stock"]:
                        crop_stock.update(post_parsed["crop_stock"])
                    still_harvest_prompt = (
                        ("收割" in post_prompt_txt) or ("镰刀" in post_prompt_txt)
                    )
                    if still_harvest_prompt:
                        if ctx.should_preempt():
                            preempted_mid_harvest = True
                        else:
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
                                still_harvest_prompt = (
                                    ("收割" in post_prompt_txt) or ("镰刀" in post_prompt_txt)
                                )
                            else:
                                still_harvest_prompt = False

                after_crop_total = sum(crop_stock.values())
                crop_delta = max(0, after_crop_total - before_crop_total)

                if crop_delta > 0:
                    derived_plots = max(1, math.ceil(crop_delta / yield_per_plot))
                    harvested = (
                        max(derived_plots, known_ledger_plots)
                        if (auto_returned and known_ledger_plots > 0)
                        else derived_plots
                    )
                    action_evidences.append(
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
                    action_evidences.append(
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
                    action_evidences.append(
                        ActionEvidence(
                            kind="farm_prompt_transition",
                            summary=f"农田收割提示消退（核算 {harvested} 块）",
                            before=prompt_text or "harvest_prompt",
                            after=post_prompt_txt or "cleared",
                            delta=harvested,
                            frame_id=exit_frame.frame_id,
                        )
                    )
                else:
                    # 拖拽前后作物库存与收割提示均无变化：绝不按默认 4 块虚报 made_progress=True
                    harvested = 0
                    no_change_attempts = sweeps_done
                    unmet_goal_without_progress = True
        else:
            if is_live_plant_prompt and empty_plots <= 0:
                empty_plots = LIVE_DEFAULT_FARM_PLOT_COUNT
            if not farm_cfg.harvest_enabled:
                verified_noop = True
                verified_noop_reason = "农田自动收割开关未开启"
            elif mature_plots <= 0:
                verified_noop = True
                verified_noop_reason = "农田当前无成熟地块可收割"
            else:
                pre_crop_total = sum(crop_stock.values())
                _drag_sickle_z_sweep(
                    ctx,
                    FARM_SICKLE_Z_PATH_PRIMARY,
                    label="task:farm_harvest_sickle",
                )
                post_frame = capture_frame(ctx)  # type: ignore[arg-type]
                exit_frame = post_frame
                if _is_frame_clean_hud(ctx, post_frame):
                    harvested = mature_plots
                    action_evidences.append(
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
                    post_header_lines = ocr_roi(
                        ctx, post_frame, FARM_HEADER_ROI, roi_name="farm_header"  # type: ignore[arg-type]
                    )
                    post_empty, post_mature = parse_farm_header(post_header_lines)
                    post_crop_stock = parse_named_counts(
                        ocr_roi(ctx, post_frame, FARM_STOCK_ROI, roi_name="farm_stock")  # type: ignore[arg-type]
                    )
                    post_crop_total = sum(post_crop_stock.values())
                    crop_delta = max(0, post_crop_total - pre_crop_total)
                    if post_crop_stock:
                        crop_stock.update(post_crop_stock)
                    mature_drop = max(0, mature_plots - post_mature)
                    empty_gain = max(0, post_empty - empty_plots)
                    if crop_delta > 0:
                        harvested = max(
                            1, crop_delta // max(1, FARM_YIELD_PER_PLOT)
                        )
                        action_evidences.append(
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
                        action_evidences.append(
                            ActionEvidence(
                                kind="farm_mature_plots_harvested",
                                summary=f"农田收割成熟地块 {harvested} 块（空地 {empty_plots}->{post_empty}，成熟 {mature_plots}->{post_mature}）",
                                before=mature_plots,
                                after=post_mature,
                                delta=harvested,
                                frame_id=post_frame.frame_id,
                            )
                        )
                    else:
                        harvested = 0
                        no_change_attempts = 1
                        unmet_goal_without_progress = True

        snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=empty_plots,
            crop_stock=crop_stock,
            seed_stock=seed_stock,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=False,
        )

        # 写入 WAVE 级前置事实 island.farm:plots
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                FACT_FARM_PLOTS,
                snap,
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                day_key=ctx.day_key,
                epoch=ctx.epoch,
                meta={
                    "emptyPlots": empty_plots,
                    "harvestedPlots": harvested,
                    "availableEmpty": max(0, empty_plots + harvested),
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
            },
        )

        if legacy is not None:
            legacy.stock.update(crop_stock)
            if seed_stock:
                legacy.stock.update(seed_stock)
            legacy.farm_harvest = snap
            legacy.farm_replant = None

        if ctx.ledger is not None:
            merged_stock = dict(ctx.ledger.stock)
            if legacy is not None:
                merged_stock.update(legacy.stock)
            merged_stock.update(crop_stock)
            if seed_stock:
                merged_stock.update(seed_stock)
            merged_in_prog = dict(ctx.ledger.in_progress)
            if legacy is not None:
                merged_in_prog.update(legacy.in_progress)
            ctx.ledger.set_inventory_snapshot(
                stock=merged_stock,
                in_progress=merged_in_prog,
            )
            _sync_legacy_from_ledger(ctx)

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
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            unmet_goal_without_progress=unmet_goal_without_progress,
            no_change_attempts=no_change_attempts,
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if ctx.ports is None:
            return
        last_frame = ctx.get_module_output(_FARM_LAST_FRAME_KEY)
        if isinstance(last_frame, CapturedFrame):
            frame = last_frame
        else:
            frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_farm(ctx, frame, label="task:farm:recover_shortage")
        _close_farm_if_not_clean_hud(ctx, frame, label="task:close_farm")


class FarmReplantTask(BaseAutonomousTask):
    """农田三模式补种与缺种统一资源请求自治任务单元（`island.farm:replant`）。"""

    descriptor: TaskDescriptor = _FARM_REPLANT_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        farm_cfg = _resolve_farm_cfg(view)
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        if not farm_cfg.planting_enabled:
            return TaskEligibility.disabled("网页配置农田补种开关未开启")
        return TaskEligibility.runnable()

    async def _prepare_replant_plan(
        self,
        ctx: TaskExecutionContext,
    ) -> dict[str, Any]:
        _sync_legacy_from_ledger(ctx)
        farm_cfg = _resolve_farm_cfg(ctx)
        legacy = _legacy_ctx(ctx)
        stage1_farm = _resolve_farm_plots_fact(ctx, farm_cfg)

        wave_state = ctx.get_module_output(FARM_WAVE_STATE_KEY)
        if not isinstance(wave_state, dict) or wave_state.get("harvest_ref") != id(stage1_farm):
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
            }
            ctx.set_module_output(FARM_WAVE_STATE_KEY, wave_state)

        available_empty = max(0, int(wave_state.get("remaining_empty", 0)))
        if available_empty <= 0:
            return {
                "farm_cfg": farm_cfg,
                "stage1_farm": stage1_farm,
                "wave_state": wave_state,
                "available_empty": 0,
                "plant_plan": [],
                "missing_seeds": {},
                "removed_plot_ids": [],
                "released_in_progress_deltas": {},
                "existing_plots_raw": {},
                "working_stock": {},
                "yield_per_plot": max(
                    1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
                ),
            }

        working_stock = _extract_free_working_stock_farm(ctx)
        runtime_state = await _load_farm_runtime_state(ctx)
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
                for entry_row in sorted_existing[: stage1_farm.harvested_plots]:
                    pidx = int(entry_row.get("plotIndex", 0))
                    removed_plot_ids.append(pidx)
                    old_crop = str(entry_row.get("crop", "") or "").strip()
                    if old_crop:
                        released_in_progress_deltas[old_crop] = (
                            released_in_progress_deltas.get(old_crop, 0) - yield_per_plot
                        )
                    existing_plots_raw.pop(str(pidx), None)
            else:
                wave_state["harvest_released"] = True

        ledger_stock = dict(ctx.ledger.stock) if ctx.ledger is not None else {}
        legacy_stock = dict(legacy.stock) if legacy is not None else {}

        seed_stock: dict[str, int] = {}
        for crop_name in CANONICAL_CROP_ORDER:
            s_name = f"{crop_name}种子"
            if s_name in working_stock or s_name in ledger_stock or s_name in legacy_stock:
                seed_stock[s_name] = max(0, int(working_stock.get(s_name, 0)))
            elif s_name in stage1_farm.seed_stock:
                seed_stock[s_name] = max(0, int(stage1_farm.seed_stock[s_name]))

        crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name in working_stock:
                crop_stock[crop_name] = max(0, int(working_stock[crop_name]))

        growing_yield: dict[str, int] = {}
        for entry_row in existing_plots_raw.values():
            if not isinstance(entry_row, Mapping):
                continue
            c_name = str(entry_row.get("crop", "") or "").strip()
            if c_name:
                growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot

        plant_plan: list[tuple[str, str]] = []
        missing_seeds: dict[str, int] = {}
        temp_seeds = dict(seed_stock)
        remaining_empty = available_empty
        remaining_capacity_for_need = available_empty

        priority_order = [t.item_id for t in farm_cfg.crop_targets]
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name not in priority_order:
                priority_order.append(crop_name)

        if farm_cfg.plant_mode == "demand":
            gaps = (
                dict(ctx.ledger.gap_plan.farm_crop_gaps)
                if (ctx.ledger is not None and ctx.ledger.gap_plan is not None)
                else (dict(legacy.farm_crop_gaps) if legacy is not None else {})
            )
            ordered_crops = [c for c in priority_order if c in gaps] + [
                c for c in gaps if c not in priority_order
            ]
            for crop_name in ordered_crops:
                if remaining_capacity_for_need <= 0:
                    break
                gap = gaps[crop_name]
                seed_item = gap.seed_item or f"{crop_name}种子"
                desired_plots = min(remaining_capacity_for_need, max(0, int(gap.plots_needed)))
                if desired_plots <= 0:
                    continue
                have_seeds = max(0, temp_seeds.get(seed_item, 0))
                can_plant = min(remaining_empty, desired_plots, have_seeds)
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1
                short_plots = max(0, desired_plots - can_plant)
                if short_plots > 0:
                    missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + short_plots
                remaining_capacity_for_need = max(0, remaining_capacity_for_need - desired_plots)

        elif farm_cfg.plant_mode == "custom":
            for target in farm_cfg.active_crop_targets:
                if remaining_capacity_for_need <= 0:
                    break
                crop_name = target.item_id
                seed_item = target.seed_item or f"{crop_name}种子"
                cur_total = crop_stock.get(crop_name, 0) + growing_yield.get(crop_name, 0)
                gap_qty = max(0, target.stock - cur_total)
                if gap_qty <= 0:
                    continue
                plots_needed = math.ceil(gap_qty / yield_per_plot)
                desired_plots = min(remaining_capacity_for_need, plots_needed)
                have_seeds = max(0, temp_seeds.get(seed_item, 0))
                can_plant = min(remaining_empty, desired_plots, have_seeds)
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1
                short_plots = max(0, desired_plots - can_plant)
                if short_plots > 0:
                    missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + short_plots
                remaining_capacity_for_need = max(0, remaining_capacity_for_need - desired_plots)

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

        return {
            "farm_cfg": farm_cfg,
            "stage1_farm": stage1_farm,
            "wave_state": wave_state,
            "available_empty": available_empty,
            "plant_plan": plant_plan,
            "missing_seeds": missing_seeds,
            "removed_plot_ids": removed_plot_ids,
            "released_in_progress_deltas": released_in_progress_deltas,
            "existing_plots_raw": existing_plots_raw,
            "working_stock": working_stock,
            "yield_per_plot": yield_per_plot,
        }

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)
        legacy = _legacy_ctx(ctx)

        if not farm_cfg.enabled or not farm_cfg.planting_enabled:
            res = FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
            if legacy is not None:
                legacy.farm_replant = res
            ctx.set_module_output("island.farm:replant", res)
            return EntryVerificationResult.failed(
                "网页配置农田补种开关未开启", target_name="农田"
            )

        stage1_farm = _resolve_farm_plots_fact(ctx, farm_cfg)
        if stage1_farm.degraded or ctx.degradation.is_building_degraded("农田"):
            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            if legacy is not None:
                legacy.farm_replant = res
            ctx.set_module_output("island.farm:replant", res)
            return EntryVerificationResult.failed("农田建筑已局部降级", target_name="农田")

        plan_ctx = await self._prepare_replant_plan(ctx)
        if plan_ctx["available_empty"] <= 0 or not plan_ctx["plant_plan"]:
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
            return EntryVerificationResult.ok(
                target_name="农田",
                ocr_summary="farm_replant_short_circuit",
                panel_session={"short_circuit": True, **plan_ctx},
            )

        _safe_click_farm(ctx, FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="task:farm:open")
        farm_frame = capture_frame(ctx)  # type: ignore[arg-type]
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, farm_frame)
        _dismiss_shortage_modal_farm(ctx, farm_frame)

        parsed = _read_farm_panel_ocr(ctx, farm_frame)
        if not parsed["verified"]:
            return EntryVerificationResult.failed(
                "点击农田入口后未识别到农田面板或作物库存（进场正交验真失败）",
                target_name="农田",
                frame_id=farm_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="农田",
            ocr_summary=parsed["combined_hint"] or "farm_panel_verified",
            frame_id=farm_frame.frame_id,
            panel_session={
                "short_circuit": False,
                "farm_frame": farm_frame,
                "parsed": parsed,
                **plan_ctx,
            },
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        legacy = _legacy_ctx(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        farm_cfg = ps.get("farm_cfg") or _resolve_farm_cfg(ctx)
        wave_state: dict[str, Any] = ps.get("wave_state") or {}
        available_empty = int(ps.get("available_empty", 0))
        plant_plan: list[tuple[str, str]] = list(ps.get("plant_plan") or [])
        missing_seeds: dict[str, int] = dict(ps.get("missing_seeds") or {})
        removed_plot_ids: list[int] = list(ps.get("removed_plot_ids") or [])
        released_in_progress_deltas: dict[str, int] = dict(
            ps.get("released_in_progress_deltas") or {}
        )
        existing_plots_raw: dict[str, Any] = dict(ps.get("existing_plots_raw") or {})
        working_stock: dict[str, int] = dict(ps.get("working_stock") or {})
        yield_per_plot = int(
            ps.get("yield_per_plot")
            or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
        )

        # 短路路径 1：无空地
        if available_empty <= 0:
            if ctx.ledger is not None:
                if ctx.ledger.has_active_declaration(self.descriptor.task_id):
                    ctx.ledger.revoke_resource_request(self.descriptor.task_id)
                if ctx.ledger.gap_plan is not None:
                    for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                        if c_gap.net_gap > 0:
                            ctx.ledger.mark_no_progress(item=c_name)
                _sync_legacy_from_ledger(ctx)
            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=0,
                skipped_reason="no_empty_plots",
            )
            if legacy is not None and legacy.farm_replant is None:
                legacy.farm_replant = res
            ctx.set_module_output("island.farm:replant", res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="农田当前无空余耕地可补种",
            )

        # 短路路径 2：有空地但当前无立即可种计划（可能因缺作物种子需发统一资源请求，或无目标需求）
        if not plant_plan:
            if removed_plot_ids:
                await _persist_farm_plots(
                    ctx,
                    {},
                    remove_plots=removed_plot_ids,
                    now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                )
                wave_state["harvest_released"] = True
                if released_in_progress_deltas:
                    if ctx.ledger is not None:
                        ctx.ledger.record_stock_delta(
                            {}, in_progress_deltas=released_in_progress_deltas
                        )
                    elif legacy is not None:
                        for c_k, d_v in released_in_progress_deltas.items():
                            legacy.in_progress[c_k] = max(0, legacy.in_progress.get(c_k, 0) + d_v)

            wave_state["replant_runs"] = int(wave_state.get("replant_runs", 0)) + 1

            # 缺作物种子且允许选种厂补产：通过共享账本发出非锁仓统一资源请求进入 waiting_resource
            if (
                missing_seeds
                and farm_cfg.use_seed_factory_on_shortage
                and ctx.ledger is not None
            ):
                wake_bundles = [{s_item: 1} for s_item in missing_seeds]
                ctx.ledger.submit_resource_request(
                    self.descriptor.task_id,
                    missing_seeds,
                    establishes_reservation=False,
                    wake_bundles=wake_bundles,
                )
                _sync_legacy_from_ledger(ctx)
                wait_summary = ctx.ledger.format_requester_wait_summary(
                    self.descriptor.task_id
                ) or (
                    "等待选种厂补产："
                    + "、".join(f"{k}×{v}" for k, v in missing_seeds.items())
                )
                res = FarmReplantResult(
                    enabled=True,
                    plant_mode=farm_cfg.plant_mode,
                    available_empty_plots=available_empty,
                    skipped_reason="waiting_seed_factory",
                    persisted_farm_plots=existing_plots_raw,
                )
                if legacy is not None and legacy.farm_replant is None:
                    legacy.farm_replant = res
                ctx.set_module_output("island.farm:replant", res)
                return TaskExecutionDraft.waiting_resource(
                    wait_summary=wait_summary,
                    claimed_made_progress=False,
                )

            if ctx.ledger is not None:
                if ctx.ledger.has_active_declaration(self.descriptor.task_id):
                    ctx.ledger.revoke_resource_request(self.descriptor.task_id)
                if ctx.ledger.gap_plan is not None:
                    for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                        if c_gap.net_gap > 0:
                            ctx.ledger.mark_no_progress(item=c_name)
                _sync_legacy_from_ledger(ctx)

            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=available_empty,
                skipped_reason="no_seed_or_demand_to_plant",
                persisted_farm_plots=existing_plots_raw,
            )
            if legacy is not None and legacy.farm_replant is None:
                legacy.farm_replant = res
            ctx.set_module_output("island.farm:replant", res)
            is_clean_noop = not missing_seeds
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=is_clean_noop,
                verified_noop_reason="农田当前无待补种作物目标" if is_clean_noop else "",
                unmet_goal_without_progress=bool(missing_seeds),
            )

        # 主体补种路径：逐块贝塞尔拖拽 + 种子扣减/空地减少正交增量核算 + 连续无变化上限中止 + 软抢占
        cur_frame: CapturedFrame = ps["farm_frame"]
        cur_parsed: Mapping[str, Any] = ps["parsed"]

        occupied_indices = {
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        }
        planted_records_now: list[FarmPlantingRecord] = []
        planted_by_crop_now: dict[str, int] = {}
        action_evidences: list[ActionEvidence] = []
        pending_removes = list(removed_plot_ids)
        preempted_now = False
        consecutive_no_change = 0
        no_change_limit_hit = False
        saved_state: Mapping[str, Any] = ctx.runtime_state

        next_plot_candidate = 0
        for pos_idx, (crop_name, seed_item) in enumerate(plant_plan):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            while next_plot_candidate in occupied_indices:
                next_plot_candidate += 1
            plot_idx = next_plot_candidate

            pre_seed_ocr = cur_parsed.get("seed_stock", {}).get(seed_item)
            pre_empty_ocr = (
                int(cur_parsed["empty_plots"])
                if cur_parsed.get("empty_m") is not None
                else None
            )
            pre_is_plant_prompt = bool(cur_parsed.get("is_live_plant_prompt", False))

            bag_pt = FARM_SEED_BAG_PTS.get(crop_name, FARM_SEED_BAG_PTS["小麦"])
            plot_pt = FARM_PLOT_TARGET_PTS[plot_idx % len(FARM_PLOT_TARGET_PTS)]
            _safe_drag_farm(
                ctx,
                bag_pt[0],
                bag_pt[1],
                plot_pt[0],
                plot_pt[1],
                label=f"task:farm_plant:{crop_name}:plot_{plot_idx}",
            )

            post_frame = capture_frame(ctx)  # type: ignore[arg-type]
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
            if _dismiss_shortage_modal_farm(
                ctx, post_frame, label="task:farm_plant:shortage_close"
            ):
                missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + 1
                break

            auto_returned = _is_frame_clean_hud(ctx, post_frame)
            post_parsed: Mapping[str, Any] = (
                {} if auto_returned else _read_farm_panel_ocr(ctx, post_frame)
            )
            post_seed_ocr = (
                None if auto_returned else post_parsed.get("seed_stock", {}).get(seed_item)
            )
            post_empty_ocr = (
                None
                if (auto_returned or post_parsed.get("empty_m") is None)
                else int(post_parsed["empty_plots"])
            )
            post_is_plant_prompt = (
                False
                if auto_returned
                else bool(post_parsed.get("is_live_plant_prompt", False))
            )

            ev: ActionEvidence | None = None
            if auto_returned:
                ev = ActionEvidence(
                    kind="farm_plant_auto_return_hud",
                    summary=f"播种 {crop_name} 完成并自动退回主界面",
                    before="farm_panel",
                    after="clean_hud",
                    delta=1,
                    frame_id=post_frame.frame_id,
                )
            elif (
                pre_seed_ocr is not None
                and post_seed_ocr is not None
                and post_seed_ocr < pre_seed_ocr
            ):
                ev = ActionEvidence(
                    kind="farm_seed_stock_delta",
                    summary=f"播种 {crop_name} 扣减 {seed_item} ({pre_seed_ocr}->{post_seed_ocr})",
                    before=pre_seed_ocr,
                    after=post_seed_ocr,
                    delta=pre_seed_ocr - post_seed_ocr,
                    frame_id=post_frame.frame_id,
                )
            elif (
                pre_empty_ocr is not None
                and post_empty_ocr is not None
                and post_empty_ocr < pre_empty_ocr
            ):
                ev = ActionEvidence(
                    kind="farm_empty_plots_delta",
                    summary=f"播种 {crop_name} 减少空地 ({pre_empty_ocr}->{post_empty_ocr})",
                    before=pre_empty_ocr,
                    after=post_empty_ocr,
                    delta=pre_empty_ocr - post_empty_ocr,
                    frame_id=post_frame.frame_id,
                )
            elif pre_is_plant_prompt and not post_is_plant_prompt:
                ev = ActionEvidence(
                    kind="farm_plant_prompt_transition",
                    summary=f"播种 {crop_name} 后种植提示消退",
                    before="plant_prompt",
                    after="cleared",
                    delta=1,
                    frame_id=post_frame.frame_id,
                )

            if ev is None:
                consecutive_no_change += 1
                if consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                    no_change_limit_hit = True
                    break
                continue

            consecutive_no_change = 0
            action_evidences.append(ev)
            cur_frame = post_frame
            cur_parsed = post_parsed
            occupied_indices.add(plot_idx)

            ts_ms = live_now_ms(ctx)  # type: ignore[arg-type]
            entry_payload = {
                "plotIndex": plot_idx,
                "crop": crop_name,
                "plantedAt": ts_ms,
            }
            saved_state = await _persist_farm_plots(
                ctx,
                {plot_idx: entry_payload},
                remove_plots=pending_removes if pending_removes else None,
                now_ms=ts_ms,
            )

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
                _sync_legacy_from_ledger(ctx)
            elif legacy is not None:
                working_stock[seed_item] = max(0, working_stock.get(seed_item, 0) - 1)
                sync_working_stock_to_context(legacy, working_stock)
                for c_k, d_v in in_prog_patch.items():
                    legacy.in_progress[c_k] = max(0, legacy.in_progress.get(c_k, 0) + d_v)

            planted_by_crop_now[crop_name] = planted_by_crop_now.get(crop_name, 0) + 1
            planted_records_now.append(
                FarmPlantingRecord(
                    plot_index=plot_idx,
                    crop=crop_name,
                    seed_item=seed_item,
                    planted_at_ms=ts_ms,
                )
            )

            if auto_returned:
                break

            if ctx.should_preempt():
                if pos_idx < len(plant_plan) - 1:
                    preempted_now = True
                break

        prev_replant = (
            legacy.farm_replant
            if legacy is not None
            else ctx.get_module_output("island.farm:replant")
        )
        if not isinstance(prev_replant, FarmReplantResult):
            prev_replant = None

        merged_records = (
            list(prev_replant.planted_records) if prev_replant is not None else []
        ) + planted_records_now
        merged_by_crop: dict[str, int] = (
            dict(prev_replant.planted_by_crop) if prev_replant is not None else {}
        )
        for c_k, c_cnt in planted_by_crop_now.items():
            merged_by_crop[c_k] = merged_by_crop.get(c_k, 0) + c_cnt

        replant_res = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=int(
                wave_state.get("initial_available_empty", available_empty)
            ),
            planted_records=tuple(merged_records),
            planted_by_crop=merged_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
        )
        if legacy is not None:
            legacy.farm_replant = replant_res
        ctx.set_module_output("island.farm:replant", replant_res)

        event = (
            TaskEventContribution(
                module="农田",
                status="success",
                title="农田播种补种完成",
                desc=f"农田补种 {len(planted_records_now)} 块",
                meta={"plantedPlots": len(planted_records_now)},
            )
            if planted_records_now
            else None
        )

        if preempted_now:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(planted_records_now),
                action_evidences=action_evidences,
                resume_context={"remaining_empty": int(wave_state.get("remaining_empty", 0))},
                event=event,
            )

        wave_state["replant_runs"] = int(wave_state.get("replant_runs", 0)) + 1

        if no_change_limit_hit and not planted_records_now:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                action_evidences=(),
                unmet_goal_without_progress=True,
                no_change_attempts=consecutive_no_change,
                no_change_limit_hit=True,
            )

        remaining_after = int(wave_state.get("remaining_empty", 0))
        if (
            remaining_after > 0
            and missing_seeds
            and farm_cfg.use_seed_factory_on_shortage
            and ctx.ledger is not None
        ):
            wake_bundles = [{s_item: 1} for s_item in missing_seeds]
            ctx.ledger.submit_resource_request(
                self.descriptor.task_id,
                missing_seeds,
                establishes_reservation=False,
                wake_bundles=wake_bundles,
            )
            _sync_legacy_from_ledger(ctx)
            wait_summary = ctx.ledger.format_requester_wait_summary(
                self.descriptor.task_id
            ) or (
                "等待选种厂补产："
                + "、".join(f"{k}×{v}" for k, v in missing_seeds.items())
            )
            return TaskExecutionDraft.waiting_resource(
                wait_summary=wait_summary,
                claimed_made_progress=bool(planted_records_now),
                action_evidences=action_evidences,
                event=event,
            )

        if ctx.ledger is not None:
            if ctx.ledger.has_active_declaration(self.descriptor.task_id):
                ctx.ledger.revoke_resource_request(self.descriptor.task_id)
            if ctx.ledger.gap_plan is not None:
                for c_name, c_gap in list(ctx.ledger.gap_plan.farm_crop_gaps.items()):
                    if c_gap.net_gap > 0:
                        ctx.ledger.mark_no_progress(item=c_name)
            _sync_legacy_from_ledger(ctx)

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=bool(planted_records_now),
            action_evidences=action_evidences,
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if ctx.ports is None:
            return
        last_frame = ctx.get_module_output(_FARM_LAST_FRAME_KEY)
        if isinstance(last_frame, CapturedFrame):
            frame = last_frame
        else:
            frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_farm(ctx, frame, label="task:farm:recover_shortage")
        _close_farm_if_not_clean_hud(ctx, frame, label="task:farm:close")


class IslandFarmModule(BaseGameplayModule):
    """农作物收割、三模式贝塞尔补种与本地播种地块台账维护薄模块宿主（`island.farm` -> 「农田」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
        priority=10,
    )
    tasks = (
        _FARM_HARVEST_DESCRIPTOR,
        _FARM_REPLANT_DESCRIPTOR,
    )

    def __init__(self) -> None:
        self._harvest_unit = FarmHarvestTask()
        self._replant_unit = FarmReplantTask()
        self._units: tuple[AutonomousTaskUnit, ...] = (
            self._harvest_unit,
            self._replant_unit,
        )

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        view = ctx if isinstance(ctx, EligibilityView) else EligibilityView.from_context(ctx)
        for unit in self._units:
            if unit.descriptor.task_id == task_id:
                return unit.evaluate_eligibility(view)
        raise ValueError(f"未知的农田调度任务 task_id: {task_id!r}")

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> bool:
        _ = task_id
        if ctx.ports is None:
            return False
        frame = capture_frame(ctx)
        _dismiss_shortage_modal_farm(ctx, frame, label="task:farm:recover_shortage")
        _close_farm_if_not_clean_hud(ctx, frame, label="task:farm:recover_close")
        return True

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        target_unit: AutonomousTaskUnit | None = None
        for unit in self._units:
            if unit.descriptor.task_id == task_id:
                target_unit = unit
                break
        if target_unit is None:
            raise ValueError(f"未知的农田调度任务 task_id: {task_id!r}")
        executor = TaskPipelineExecutor(
            config=TaskPipelineConfig(enforce_hud_gates=False)
        )
        report = await executor.run_task_unit(
            target_unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        s1_farm = ctx.farm_harvest or (
            ctx.fact_store.get_value(FACT_FARM_PLOTS)
            if getattr(ctx, "fact_store", None) is not None
            else None
        ) or ctx.get_module_output("island.farm:harvest")
        if not isinstance(s1_farm, FarmHarvestSnapshot):
            s1_farm = None
        s4_farm = ctx.farm_replant or ctx.get_module_output("island.farm:replant")
        if not isinstance(s4_farm, FarmReplantResult):
            s4_farm = None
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
    "FACT_FARM_PLOTS",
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
    "FarmHarvestTask",
    "FarmReplantTask",
    "IslandFarmModule",
    "parse_topleft_crop_bar",
]
