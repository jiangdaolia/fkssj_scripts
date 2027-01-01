"""基地农作物单任务原子收割与三模式精准混种/同种全扫补种模块（`island.farm`，ADR-0014 / ADR-0017 / ADR-0025 / ADR-0027）。

独立职责：
1. 唯一原子常态任务（`island.farm:replant`，「农田收割与补种」，默认 `P3`）：
   - 控制台 `自动收割`（`island.farm.harvest`）与 `开启种植`（`island.farm.plantingEnabled`）保持双开关双向联动，
     后端不再拆分为独立 `island.farm:harvest`（`BOOTSTRAP`）与 `island.farm:replant`（`PRODUCER`），而是在单次独立循环任务内连续完成「收割建账 → 补种收敛」闭环；
   - Phase 1（收割建账）：经共享入口（装备厂视口复位 + 农田居中平移 + 实机晶格走查单趟随收随种或 7 道蛇形镰刀收割）收割熟田，
     读取左上角农作物库存与红条满仓标记（`crop_full_flags`）写入 WAVE 级 `FACT_FARM_PLOTS`；
     全田生长中且未达「最早成熟 + 2 分钟」时凭 0 点击跳过门禁直接顺延持久化唤醒；
   - Phase 2（补种收敛）：
     - 与选种厂彻底解耦：农田绝不直接进出或操作选种厂（选种厂 100% 归口 `island.factory` 统一管理）；
       同波次 `FactStore` 已有新鲜 `FACT_FACTORY_SNAPSHOT` 时零点击复用选种厂实时种子库存、动态 `stock_cap` 与已解锁列表；
     - 直接消费**模块需求表**（`ModuleDemandTable`）：缺**作物种子**覆盖写入独立 `farm` 来源行，不阻塞；
     - 复用纯领域规划器 `plan_farm_replant` 执行 `demand` / `custom` / `automatic` 三模式规划、双判满仓停种与在田生长抵扣；
   - 持久化单模块独立循环：收尾后经 `daily_commit_fn`（退场与干净 HUD 验真通过后）将 `nextMatureAt` / `nextWakeAt` / `nextWakeCfgSig` 持久化至 `cooldowns_json` 并返回 `WAITING_SCHEDULE(persistent=True)`；
     `evaluate_eligibility` 启动/热更/静态快照直接读取持久化冷却（农田参数指纹变化即时穿透冷却），彻底摆脱重启丢倒计时与跨模块软依赖耦合。
2. 卡片投影（「农田」）：投射满仓/红条标记、本轮收割/混种明细、播种策略与 `farm_planted_plots` 播种地块台账表。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
import json
import math
import re
from typing import Any, Literal

import numpy as np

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
    TaskOutcomeStatus,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.core.executor import DEFAULT_MAX_CONSECUTIVE_NO_CHANGE
from backend.engine.farm_replant_planner import (
    FarmReplantPlan,
    plan_farm_replant,
)
from backend.engine.shared.time_utils import format_shanghai_datetime
from backend.engine.modules.island._farm_demand import (
    compute_farm_crop_demands_from_table as _compute_farm_crop_demands_from_table,
    extract_physical_stock_farm as _extract_physical_stock_farm,
    sync_farm_seed_demands_to_table as _sync_farm_seed_demands_to_table,
)
from backend.engine.modules.island._wakeup_helpers import (
    DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S,
    DEFAULT_FARM_WAKEUP_DELAY_S,
    DEFAULT_ISLAND_FALLBACK_COOLDOWN_S,
    extract_positive_int,
)
from backend.engine.modules.island._farm_grid import (
    FARM_MAX_COLUMNS,
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PLOTS_PER_COLUMN,
    FarmLatticeState,
    PreopenedEmptyPlot,
    is_live_lattice_walk_supported,
    is_neighbor_target_locked_on_hud,
    probe_first_empty_plot_seed_tray,
    walk_lattice_empty_plots,
)
from backend.engine.modules.island._farm_vision import (
    FARM_CAMERA_PAN_END_PT,
    FARM_CAMERA_PAN_START_PT,
    FARM_ENTRY_PT,
    FARM_GROWING_SPEEDUP_KEYWORDS,
    FARM_HARVEST_PROMPT_KEYWORDS,
    FARM_HEADER_ROI,
    FARM_LABEL_OCR_ROI,
    FARM_LOCKED_PLOT_KEYWORDS,
    FARM_PLANT_PROMPT_KEYWORDS,
    FARM_PLANT_SELECTED_PLOT_DROP_PTS,
    FARM_PLOT_ISOMETRIC_STEP_SE,
    FARM_PLOT_ISOMETRIC_STEP_SW,
    FARM_PLOT_LABEL_TO_BODY_OFFSET,
    FARM_PLOT_PROBE_PTS,
    FARM_POST_PLANT_NEIGHBOR_PROBE_PTS,
    FARM_PROMPT_ROI,
    FARM_SAFE_DISMISS_PT,
    FARM_SEED_STOCK_ROI,
    FARM_SEED_TRAY_LAYOUT,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_END_PT,
    FARM_SICKLE_DRAG_START_PT,
    FARM_SICKLE_Z_PATH_PRIMARY,
    FARM_SICKLE_Z_PATH_SECONDARY,
    FARM_STOCK_ROI,
    FARM_TOPLEFT_CROP_BAR_ROI,
    LIVE_DEFAULT_FARM_PLOT_COUNT,
    FarmPlotLabelScan,
    FarmSeedTrayLayout,
    build_seed_tray_composite_ocr_strip,
    compute_dynamic_crop_caps,
    detect_farm_plot_labels,
    detect_topleft_crop_bar_full_crops,
    farm_plot_body_point,
    has_farm_seed_plant_tray,
    has_farm_sickle_harvest_tray,
    has_locked_plot_cost_capsules,
    is_empty_plot_plant_panel,
    is_growing_plot_text,
    is_locked_farm_plot_body,
    is_locked_farm_plot_text,
    judge_crop_full,
    parse_seed_tray_composite_ocr_lines,
    parse_seed_tray_slot_counts,
    parse_topleft_crop_bar_with_full_flags,
    seed_tray_page_count,
    seed_tray_slot_position,
    seed_tray_swipe_plan,
)
from backend.engine.modules.island._supply_helpers import (
    FACTORY_TITLE_ROI,
    FARM_WAVE_STATE_KEY,
    parse_factory_title,
    reset_stage1_equip_camera,
)
from backend.engine.shared.time_utils import (
    format_shanghai_hhmmss,
    live_now_ms,
    parse_duration_seconds,
    parse_named_counts,
)
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
    sync_daily_ledger_to_ctx,
    sync_runtime_state_to_ctx,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_NATIVE_STOCK_CAP,
    strip_seed_suffix,
)
from backend.engine.safety_runtime import DegradedBuildingRecord
from backend.engine.scheduling_projector import (
    project_scheduling_config,
)
from backend.vision.ports import CapturedFrame, OcrLine

FACT_FARM_PLOTS: str = "island.farm:plots"
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
SEED_FACTORY_OFFICIAL_NAME: str = "选种厂"
_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"
_FARM_CAMERA_PAN_DONE_KEY = "_island_farm_camera_pan_done"
# 农田单块镰刀收割与种子播种快拖节拍（贴近人工快划速度：镰刀 25ms / 3 步，种子 35ms / 3 步）
FARM_SICKLE_DRAG_DURATION_S: float = 0.025
FARM_PLANT_DRAG_DURATION_S: float = 0.035
FARM_DRAG_STEPS: int = 3
FARM_POST_DRAG_SETTLE_CAP_S: float = 0.06
_FARM_LAST_FRAME_KEY = "island.farm:_last_frame"
_FARM_SKIP_GATE_KEY = "island.farm:_skip_gate_state"
_FARM_FRESH_PLANTED_META_KEY = "island.farm:_fresh_planted_meta"
FARM_COOLDOWN_NEXT_MATURE_AT_KEY = "nextMatureAt"
# 单茬作物成熟倒计时合理上限（12 小时）：防止 OCR 粘连数字（如 500 小时）污染成熟时刻
FARM_MAX_VALID_MATURE_REMAINING_S: int = 12 * 3600
# 农田单查最长休眠上限（30 分钟）：无论作物生长多久，最多隔 30 分钟必复查一次防漏收
FARM_MAX_SINGLE_CHECK_WAIT_S: int = 30 * 60
FARM_COOLDOWN_NEXT_WAKE_AT_KEY = "nextWakeAt"
FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY = "nextWakeCfgSig"

_WRONG_BUILDING_TITLE_KEYWORDS: tuple[str, ...] = (
    "装备",
    "仓库",
    "大厅",
    "英雄",
    "商店",
    "招募",
    "训练营",
    "冶炼厂",
    "研发",
    "医院",
    "码头",
    "指挥",
)

# 基准 894×1674 坐标系 ROI 与安全交互点（与 `_farm_vision` 保持单一真值源同源派生）
FARM_SEED_BAG_PTS: dict[str, tuple[float, float]] = {
    crop: seed_tray_slot_position(crop)[:2] for crop in CANONICAL_CROP_ORDER
}
FARM_PLOT_TARGET_PTS: tuple[tuple[float, float], ...] = (
    FARM_PLANT_SELECTED_PLOT_DROP_PTS
)


def parse_topleft_crop_bar(lines: list[OcrLine]) -> dict[str, int]:
    """解析点开农田后左上角头像下方自动切换的农作物库存栏（按行槽位映射到 canonical 顺序）。"""
    counts, _full_flags = parse_topleft_crop_bar_with_full_flags(None, lines)
    return counts


def _post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    if hasattr(ctx, "post_click_settle_s"):
        return max(0.0, float(getattr(ctx, "post_click_settle_s")))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(getattr(tuning, "post_click_settle_s", 0.0)))
    return 0.0


def _is_live_rhythm_farm(ctx: TaskExecutionContext | CycleContext) -> bool:
    """真机节奏判定：存在真实点击后 settle 且非离线 `_frames` 帧序列窗口。"""
    ports = getattr(ctx, "ports", None)
    return (
        _post_click_settle_s(ctx) > 0.0
        and ports is not None
        and not hasattr(ports.window, "_frames")
    )


def _resolve_projection_farm(ctx_or_view: Any) -> Any:
    proj = getattr(ctx_or_view, "projection", None)
    if proj is not None:
        return proj
    cfg = getattr(ctx_or_view, "desired_config", None)
    return project_scheduling_config(cfg or {})


def _resolve_farm_cfg(ctx_or_view: Any) -> Any:
    return _resolve_projection_farm(ctx_or_view).farm


def _safe_click_farm(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    eff_settle = (
        _post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    )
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
    duration_s: float | None = None,
    steps: int | None = None,
) -> None:
    eff_settle = (
        _post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    )
    safe_drag(
        ctx,  # type: ignore[arg-type]
        x1,
        y1,
        x2,
        y2,
        label=label,
        settle_s=eff_settle,
        duration_s=duration_s,
        steps=steps,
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
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) or ctx.get_module_output(
        _FARM_CAMERA_PAN_DONE_KEY
    ):
        return
    reset_stage1_equip_camera(
        ctx,
        click_fn=_safe_click_farm,
        base_settle=_post_click_settle_s(ctx),
        dismiss_pt=FARM_SAFE_DISMISS_PT,
    )


def _ensure_farm_camera_pan(ctx: TaskExecutionContext | CycleContext) -> None:
    """装备厂视口复位后将镜头居中平移至安全农田核（每波复位后执行一次）。"""
    if ctx.get_module_output(_FARM_CAMERA_PAN_DONE_KEY):
        return
    base_settle = _post_click_settle_s(ctx)
    is_live_settle = base_settle > 0.0
    _safe_drag_farm(
        ctx,
        FARM_CAMERA_PAN_START_PT[0],
        FARM_CAMERA_PAN_START_PT[1],
        FARM_CAMERA_PAN_END_PT[0],
        FARM_CAMERA_PAN_END_PT[1],
        label="task:farm:camera_pan",
        settle_s=max(0.45, base_settle) if is_live_settle else base_settle,
    )
    # 镜头已从装备厂平移至农田，必须清零装备厂锚点标志，防止后续工厂/选种厂跳过复位直接盲点
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
    ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, True)


def _invalidate_farm_camera_state(ctx: TaskExecutionContext | CycleContext) -> None:
    ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
    ctx.set_module_output(_FARM_CAMERA_PAN_DONE_KEY, False)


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
    sync_runtime_state_to_ctx(ctx, saved)
    return saved


def invalidate_farm_progress_on_human_yield(
    ctx: TaskExecutionContext | CycleContext | None,
    *,
    reason: str = "human_yield",
) -> None:
    """人工退让或引擎重启后失效农田 0 点击跳过门禁，确保下轮重新巡检农田状态。"""
    if ctx is None:
        return
    gate = ctx.get_module_output(_FARM_SKIP_GATE_KEY)
    if isinstance(gate, dict):
        gate = dict(gate)
        gate["invalidated"] = True
        gate["invalidated_reason"] = str(reason or "human_yield")
        ctx.set_module_output(_FARM_SKIP_GATE_KEY, gate)
    else:
        ctx.set_module_output(
            _FARM_SKIP_GATE_KEY,
            {"invalidated": True, "invalidated_reason": str(reason or "human_yield")},
        )
    ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, {})


def _load_observed_crop_durations_s(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    """从 `island.farm` 当日状态读取已自动观测学习的作物真实生长耗时（秒）。"""
    out: dict[str, int] = {}
    if ctx.sink is not None and hasattr(ctx.sink, "store"):
        daily = ctx.get_module_daily_state("island.farm")
    else:
        dl = ctx.daily_ledger if isinstance(ctx.daily_ledger, Mapping) else {}
        ms = dl.get("moduleStates") if isinstance(dl, Mapping) else None
        daily = ms.get("island.farm") if isinstance(ms, Mapping) else {}
    raw = daily.get("observedCropDurationsS") if isinstance(daily, Mapping) else None
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            clean_k = str(k or "").strip()
            if not clean_k or isinstance(v, bool) or v is None:
                continue
            try:
                sec = int(round(float(v)))
            except (TypeError, ValueError):
                continue
            if sec > 0:
                out[clean_k] = sec
    return out


async def _persist_observed_crop_durations_s(
    ctx: TaskExecutionContext | CycleContext,
    durations: Mapping[str, int],
) -> None:
    clean = {
        str(k).strip(): int(v)
        for k, v in durations.items()
        if str(k).strip() and int(v) > 0
    }
    if not clean:
        return
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await ctx.update_module_daily_state(
            "island.farm", {"observedCropDurationsS": clean}
        )
        return
    dl = dict(ctx.daily_ledger or {})
    ms = dict(dl.get("moduleStates") or {})
    farm_st = dict(ms.get("island.farm") or {})
    farm_st["observedCropDurationsS"] = clean
    ms["island.farm"] = farm_st
    dl["moduleStates"] = ms
    sync_daily_ledger_to_ctx(ctx, dl)


def _compute_farm_cfg_sig(farm_cfg: Any) -> int:
    """计算农田关键种植参数配置指纹（正整数，与 `update_module_cooldowns` 整数契约一致），供持久化独立冷却检测热更穿透。"""
    targets = [
        (
            str(getattr(c, "item_id", "")),
            int(getattr(c, "priority", 0)),
            int(getattr(c, "stock", 0)),
            bool(getattr(c, "stock_to_cap", False)),
        )
        for c in (getattr(farm_cfg, "crop_targets", ()) or ())
    ]
    payload = {
        "plantMode": str(getattr(farm_cfg, "plant_mode", "automatic") or "automatic"),
        "seedFactory": bool(getattr(farm_cfg, "use_seed_factory_on_shortage", False)),
        "demandPriority": [
            str(x) for x in (getattr(farm_cfg, "active_demand_priority", ()) or ())
        ],
        "cropTargets": targets,
    }
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    digest = int.from_bytes(hashlib.blake2b(raw, digest_size=6).digest(), "big")
    return digest if digest > 0 else 1


def _read_farm_cooldown_value(
    runtime_state: Mapping[str, Any] | None,
    key: str,
    *,
    pick_max: bool = True,
) -> Any:
    """合并读取扁平 `cooldowns` 与嵌套 `moduleCooldowns['island.farm']` 冷却键。

    - 时间戳类键（`pick_max=True`）：双源均有值时取较大（较新）时刻；
    - 配置指纹哈希类键（`pick_max=False`）：按权威持久化源 `cooldowns` 优先于 `moduleCooldowns`
      读取，绝不对哈希数值做 `max()` 比较。
    """
    if not isinstance(runtime_state, Mapping):
        return None
    flat_cds = runtime_state.get("cooldowns")
    mod_cds = runtime_state.get("moduleCooldowns")
    farm_cd = mod_cds.get("island.farm") if isinstance(mod_cds, Mapping) else None
    flat_val = (
        flat_cds.get(f"island.farm:{key}") if isinstance(flat_cds, Mapping) else None
    )
    nested_val = farm_cd.get(key) if isinstance(farm_cd, Mapping) else None
    flat_is_num = isinstance(flat_val, (int, float)) and not isinstance(flat_val, bool)
    nested_is_num = isinstance(nested_val, (int, float)) and not isinstance(
        nested_val, bool
    )
    if not pick_max:
        if flat_is_num:
            return int(flat_val)
        if nested_is_num:
            return int(nested_val)
        return flat_val if flat_val is not None else nested_val
    if flat_is_num:
        if nested_is_num:
            return max(int(flat_val), int(nested_val))
        return int(flat_val)
    if nested_is_num:
        return int(nested_val)
    return nested_val if nested_val is not None else flat_val


def compute_farm_wakeup_at_ms(
    earliest_mature_at_ms: int | None,
    *,
    delay_s: float = DEFAULT_FARM_WAKEUP_DELAY_S,
) -> int | None:
    """按「第 1 波成熟后再过 2 分钟启动」单源计算农田独立唤醒时间戳（禁止重复叠加）。"""
    if earliest_mature_at_ms is None or isinstance(earliest_mature_at_ms, bool):
        return None
    base_ms = int(earliest_mature_at_ms)
    if base_ms <= 0:
        return None
    return base_ms + int(round(max(0.0, float(delay_s)) * 1000.0))


def is_farm_linked_cycle_enabled(desired_config: Mapping[str, Any] | None) -> bool:
    """判定农田模块总开关及「自动收割/开启种植」双向联动开关是否处于启用态。"""
    if not isinstance(desired_config, Mapping):
        return False
    island_cfg = desired_config.get("island")
    farm_cfg = island_cfg.get("farm") if isinstance(island_cfg, Mapping) else None
    if not isinstance(farm_cfg, Mapping) or not bool(farm_cfg.get("enabled", False)):
        return False
    has_h = "harvest" in farm_cfg
    has_p = "plantingEnabled" in farm_cfg
    if has_h and has_p:
        return bool(farm_cfg.get("harvest", True)) and bool(
            farm_cfg.get("plantingEnabled", True)
        )
    if has_h:
        return bool(farm_cfg.get("harvest", True))
    if has_p:
        return bool(farm_cfg.get("plantingEnabled", True))
    return True


def _read_farm_output_from_source(source: Any, key: str) -> Any:
    if source is None:
        return None
    task_getter = getattr(source, "get_task_output", None)
    if callable(task_getter):
        return task_getter(key)
    out_getter = getattr(source, "get_output", None)
    if callable(out_getter):
        return out_getter(key)
    return None


def resolve_earliest_farm_mature_ms(
    source: Any,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> int | None:
    """从农田波次晶格快照、`farmPlots` 台账与 `island.farm:nextMatureAt` 汇总最早作物成熟时间戳。"""
    candidates: list[int] = []

    if source is not None:
        wave_state = _read_farm_output_from_source(source, FARM_WAVE_STATE_KEY)
        if isinstance(wave_state, Mapping):
            lattice = wave_state.get("farm_lattice")
            if lattice is not None and hasattr(lattice, "earliest_mature_at_ms"):
                lat_min = extract_positive_int(lattice.earliest_mature_at_ms())
                if lat_min is not None:
                    candidates.append(lat_min)
            if not candidates:
                wave_next = extract_positive_int(wave_state.get("next_mature_at_ms"))
                if wave_next is not None:
                    candidates.append(wave_next)

        if not candidates:
            skip_gate = _read_farm_output_from_source(
                source, "island.farm:_skip_gate_state"
            )
            if isinstance(skip_gate, Mapping) and not skip_gate.get("invalidated"):
                gate_next = extract_positive_int(skip_gate.get("next_mature_at_ms"))
                if gate_next is not None:
                    candidates.append(gate_next)

    rt_map = runtime_state
    if (
        rt_map is None
        and source is not None
        and isinstance(getattr(source, "runtime_state", None), Mapping)
    ):
        rt_map = source.runtime_state
    if not candidates and isinstance(rt_map, Mapping):
        farm_plots = rt_map.get("farmPlots")
        if isinstance(farm_plots, Mapping):
            for entry in farm_plots.values():
                if not isinstance(entry, Mapping):
                    continue
                m_ts = extract_positive_int(entry.get("matureAt"))
                if m_ts is not None:
                    candidates.append(m_ts)
        if not candidates:
            mod_cds = rt_map.get("moduleCooldowns")
            if isinstance(mod_cds, Mapping):
                farm_cd = mod_cds.get("island.farm")
                if isinstance(farm_cd, Mapping):
                    cd_ts = extract_positive_int(farm_cd.get("nextMatureAt"))
                    if cd_ts is not None:
                        candidates.append(cd_ts)
        if not candidates:
            flat_cds = rt_map.get("cooldowns")
            if isinstance(flat_cds, Mapping):
                flat_ts = extract_positive_int(flat_cds.get("island.farm:nextMatureAt"))
                if flat_ts is not None:
                    candidates.append(flat_ts)

    if not candidates:
        return None
    if now_ms is not None:
        delay_ms = int(round(DEFAULT_FARM_WAKEUP_DELAY_S * 1000.0))
        pending_wake = [ts for ts in candidates if (ts + delay_ms) > int(now_ms)]
        if pending_wake:
            return min(pending_wake)
    return min(candidates)


def compute_farm_independent_wake_at_ms(
    *,
    now_ms: int,
    earliest_farm_ms: int | None,
    fallback_cooldown_s: float = DEFAULT_ISLAND_FALLBACK_COOLDOWN_S,
    farm_wakeup_delay_s: float = DEFAULT_FARM_WAKEUP_DELAY_S,
    max_single_check_wait_s: float = DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S,
) -> tuple[int, str]:
    """计算农作物单模块独立下次唤醒时刻：min(第 1 波成熟 + 2 分钟, 30 分钟单查上限)，无在田作物或已过期回退保底 5 分钟。"""
    now_i = int(now_ms)
    fallback_ms = now_i + int(round(max(1.0, float(fallback_cooldown_s)) * 1000.0))
    max_wait_ms = now_i + int(round(max(1.0, float(max_single_check_wait_s)) * 1000.0))
    farm_target_ms = compute_farm_wakeup_at_ms(
        earliest_farm_ms, delay_s=farm_wakeup_delay_s
    )
    if farm_target_ms is not None and farm_target_ms > now_i:
        return min(farm_target_ms, max_wait_ms), "farm_shortest"
    return min(fallback_ms, max_wait_ms), "farm_fallback_5m"


def resolve_stored_farm_wake_at_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    now_ms: int,
    farm_cfg: Any = None,
) -> tuple[int | None, str]:
    """从持久化冷却读取农田独立循环下次唤醒时刻（配置指纹变化即时穿透；多源取更早未来时刻）。"""
    if not isinstance(runtime_state, Mapping):
        return None, ""
    if farm_cfg is not None:
        stored_sig = _read_farm_cooldown_value(
            runtime_state, FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY, pick_max=False
        )
        if isinstance(stored_sig, int) and stored_sig > 0:
            if stored_sig != _compute_farm_cfg_sig(farm_cfg):
                return None, "cfg_changed"

    now_i = int(now_ms)
    max_valid_wake_ms = now_i + (FARM_MAX_VALID_MATURE_REMAINING_S + 600) * 1000
    max_single_check_ms = now_i + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000
    candidates: list[tuple[int, str]] = []
    raw_mature = _read_farm_cooldown_value(
        runtime_state, FARM_COOLDOWN_NEXT_MATURE_AT_KEY
    )
    if isinstance(raw_mature, int) and raw_mature > 0:
        mature_wake = compute_farm_wakeup_at_ms(raw_mature)
        if mature_wake is not None and now_i < mature_wake <= max_valid_wake_ms:
            candidates.append(
                (min(int(mature_wake), max_single_check_ms), "farm_shortest")
            )
    raw_wake = _read_farm_cooldown_value(runtime_state, FARM_COOLDOWN_NEXT_WAKE_AT_KEY)
    if isinstance(raw_wake, int) and now_i < raw_wake <= max_valid_wake_ms:
        candidates.append((min(int(raw_wake), max_single_check_ms), "farm_fallback_5m"))
    if not candidates:
        return None, ""
    return min(candidates, key=lambda item: item[0])


def _format_farm_wait_summary(
    wake_at_ms: int,
    wake_tag: str,
    *,
    has_planted_crops: bool = False,
) -> str:
    hhmm = format_shanghai_hhmmss(int(wake_at_ms))
    if wake_tag == "farm_shortest":
        return f"等待作物成熟（{hhmm} 启动）"
    if has_planted_crops:
        return f"已补种作物待采样成熟时长，5 分钟后复检（{hhmm}）"
    return f"农田暂无在田作物，5 分钟后复检（{hhmm}）"


async def _apply_farm_cooldown_updates(
    ctx: TaskExecutionContext | CycleContext,
    updates: Mapping[str, int | None],
) -> None:
    """统一将农田模块冷却键值写入 `sink` 或内存 `runtime_state`（扁平/嵌套双视图同步）。"""
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_cooldowns"):
        await ctx.update_module_cooldowns("island.farm", dict(updates))
        return
    rt = dict(ctx.runtime_state or {})
    mod_cds = dict(rt.get("moduleCooldowns") or {})
    farm_cd = dict(mod_cds.get("island.farm") or {})
    cds_flat = dict(rt.get("cooldowns") or {})
    for k, v in updates.items():
        flat_key = f"island.farm:{k}"
        if v is None:
            farm_cd.pop(k, None)
            cds_flat.pop(flat_key, None)
        else:
            farm_cd[k] = v
            cds_flat[flat_key] = v
    mod_cds["island.farm"] = farm_cd
    rt["moduleCooldowns"] = mod_cds
    rt["cooldowns"] = cds_flat
    sync_runtime_state_to_ctx(ctx, rt)


async def _persist_farm_cooldowns(
    ctx: TaskExecutionContext | CycleContext,
    *,
    next_mature_at_ms: int | None,
    next_wake_at_ms: int | None,
    cfg_sig: int | None = None,
) -> None:
    """将农田独立循环冷却键（`nextMatureAt`、`nextWakeAt`、`nextWakeCfgSig`）同步持久化至 `island.farm`。"""
    mature_val = (
        int(next_mature_at_ms)
        if (next_mature_at_ms is not None and int(next_mature_at_ms) > 0)
        else None
    )
    wake_val = (
        int(next_wake_at_ms)
        if (next_wake_at_ms is not None and int(next_wake_at_ms) > 0)
        else None
    )
    # 统一将持久化唤醒时间钳制在「单查上限 30 分钟」内
    now_cap_ms = live_now_ms(ctx) + FARM_MAX_SINGLE_CHECK_WAIT_S * 1000
    if wake_val is not None and wake_val > now_cap_ms:
        wake_val = now_cap_ms
    updates: dict[str, int | None] = {
        FARM_COOLDOWN_NEXT_MATURE_AT_KEY: mature_val,
        FARM_COOLDOWN_NEXT_WAKE_AT_KEY: wake_val,
    }
    if cfg_sig is not None:
        updates[FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY] = (
            int(cfg_sig) if int(cfg_sig) > 0 else None
        )
    await _apply_farm_cooldown_updates(ctx, updates)


async def _persist_farm_next_mature_at(
    ctx: TaskExecutionContext | CycleContext,
    next_mature_at_ms: int | None,
    *,
    now_ms: int | None = None,
) -> None:
    """将农田最早成熟时间戳同步写入 `island.farm` 模块冷却 `nextMatureAt`。"""
    _ = now_ms
    val = (
        int(next_mature_at_ms)
        if (next_mature_at_ms is not None and int(next_mature_at_ms) > 0)
        else None
    )
    await _apply_farm_cooldown_updates(ctx, {FARM_COOLDOWN_NEXT_MATURE_AT_KEY: val})


def _can_skip_farm_harvest_via_gate(
    ctx: TaskExecutionContext | CycleContext,
    *,
    now_ms: int,
) -> dict[str, Any] | None:
    """判断本轮农田是否可凭在田成熟倒计时 0 点击跳过（全田均在生长中且尚未到达「最早成熟 + 2 分钟」启动时刻）。"""
    if getattr(ctx, "is_manual_trigger", False):
        return None
    if not is_live_lattice_walk_supported(ctx):
        return None
    gate = ctx.get_module_output(_FARM_SKIP_GATE_KEY)
    if not isinstance(gate, Mapping):
        return None
    if gate.get("invalidated"):
        return None
    if str(gate.get("epoch") or "") != str(ctx.epoch or ""):
        return None
    if not bool(gate.get("all_plots_known_growing", False)):
        return None
    raw_next = gate.get("next_mature_at_ms")
    if isinstance(raw_next, bool) or raw_next is None:
        return None
    try:
        next_ms = int(raw_next)
    except (TypeError, ValueError):
        return None
    wake_ms = compute_farm_wakeup_at_ms(next_ms)
    if wake_ms is None or wake_ms <= int(now_ms):
        return None
    result = dict(gate)
    result["wake_at_ms"] = wake_ms
    return result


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
            crop_stock=dict(
                raw_fact.get("crop_stock", raw_fact.get("cropStock", {})) or {}
            ),
            seed_stock=dict(
                raw_fact.get("seed_stock", raw_fact.get("seedStock", {})) or {}
            ),
            growing_crop_yield_from_ledger=dict(
                raw_fact.get("growing_crop_yield_from_ledger", {}) or {}
            ),
            degraded=bool(raw_fact.get("degraded", False)),
            crop_full_flags={
                str(k): bool(v)
                for k, v in (
                    raw_fact.get("crop_full_flags", raw_fact.get("cropFullFlags", {}))
                    or {}
                ).items()
            },
            locked_plots_skipped=int(
                raw_fact.get(
                    "locked_plots_skipped", raw_fact.get("lockedPlotsSkipped", 0)
                )
                or 0
            ),
            seed_tray_observed=bool(
                raw_fact.get(
                    "seed_tray_observed", raw_fact.get("seedTrayObserved", False)
                )
            ),
        )
    out_snap = ctx.get_module_output("island.farm:harvest")
    if isinstance(out_snap, FarmHarvestSnapshot):
        return out_snap
    return FarmHarvestSnapshot(enabled=farm_cfg.enabled)


def _resolve_fresh_factory_seed_fact(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, Any] | None:
    """检查同波次 FactStore 是否有新鲜 FACT_FACTORY_SNAPSHOT 并零点击提取选种厂种子事实。"""
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is None:
        return None
    is_fresh_fn = getattr(fact_store, "is_fresh", None)
    if callable(is_fresh_fn):
        if not is_fresh_fn(
            FACT_FACTORY_SNAPSHOT,
            now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            day_key=ctx.day_key,
        ):
            return None
    raw_snap = (
        fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if hasattr(fact_store, "get_value")
        else None
    )
    if not isinstance(raw_snap, Mapping):
        return None

    seed_stock: dict[str, int] = {}
    stock_cap: int | None = None
    unlocked_seeds: tuple[str, ...] = ()

    factories_map = raw_snap.get("factories")
    if isinstance(factories_map, Mapping):
        sf_entry = factories_map.get(SEED_FACTORY_OFFICIAL_NAME)
        if isinstance(sf_entry, FactoryBuildingSnapshot):
            seed_stock.update(
                {str(k): max(0, int(v)) for k, v in sf_entry.stock.items()}
            )
            if sf_entry.stock_cap is not None and int(sf_entry.stock_cap) > 0:
                stock_cap = int(sf_entry.stock_cap)
        elif isinstance(sf_entry, Mapping):
            raw_s = sf_entry.get("stock")
            if isinstance(raw_s, Mapping):
                seed_stock.update({str(k): max(0, int(v)) for k, v in raw_s.items()})
            raw_cap = sf_entry.get("stock_cap", sf_entry.get("stockCap"))
            if raw_cap is not None and int(raw_cap) > 0:
                stock_cap = int(raw_cap)

    raw_caps_map = raw_snap.get("stock_cap_by_building")
    if isinstance(raw_caps_map, Mapping):
        sf_cap = raw_caps_map.get(SEED_FACTORY_OFFICIAL_NAME)
        if sf_cap is not None and int(sf_cap) > 0:
            stock_cap = int(sf_cap)
    raw_seed_cap = raw_snap.get("seed_stock_cap", raw_snap.get("seedStockCap"))
    if raw_seed_cap is not None and int(raw_seed_cap) > 0:
        stock_cap = int(raw_seed_cap)

    raw_unlocked = raw_snap.get("unlocked_items_by_building")
    if isinstance(raw_unlocked, Mapping):
        sf_unlocked = raw_unlocked.get(SEED_FACTORY_OFFICIAL_NAME)
        if sf_unlocked:
            cleaned = [str(s).strip() for s in sf_unlocked if str(s).strip()]
            if isinstance(sf_unlocked, (set, frozenset)):
                canonical_seed_order = tuple(f"{c}种子" for c in CANONICAL_CROP_ORDER)
                cleaned.sort(
                    key=lambda s: (
                        canonical_seed_order.index(s)
                        if s in canonical_seed_order
                        else 999,
                        s,
                    )
                )
            unlocked_seeds = tuple(cleaned)

    return {
        "fresh": True,
        "seed_stock": seed_stock,
        "stock_cap": stock_cap,
        "unlocked_seeds": unlocked_seeds,
    }


def _observe_live_stocks_to_ledger(
    ctx: TaskExecutionContext | CycleContext,
    *stock_maps: Mapping[str, Any] | None,
) -> None:
    """将农田界面实测**农作物**/**作物种子**原始余量回写共享账本（隔离预留不二次扣减，CODING_STANDARDS #2）。"""
    if ctx.ledger is None:
        return
    for stock_map in stock_maps:
        if not stock_map:
            continue
        for item_name, qty in stock_map.items():
            clean_name = str(item_name).strip()
            if clean_name:
                ctx.ledger.observe_live_stock(clean_name, max(0, int(qty)))


def _resolve_ledger_seed_stock_cap(
    ctx: TaskExecutionContext | CycleContext,
) -> int | None:
    """从共享账本读取最近已知的选种厂动态种子上限（供本轮无工厂快照时回退）。"""
    if ctx.ledger is None:
        return None
    ledger_cap = getattr(ctx.ledger, "seed_stock_cap", None)
    return int(ledger_cap) if (isinstance(ledger_cap, int) and ledger_cap > 0) else None


def _extract_farm_plant_ocr_snapshot(
    parsed: Mapping[str, Any],
    seed_item: str,
) -> tuple[int | None, int | None, bool]:
    """提取农田播种前后对比所需的 3 路 OCR 观测状态（种子余量、空地数、种植提示态）。"""
    seed_ocr = parsed.get("seed_stock", {}).get(seed_item)
    empty_ocr = (
        int(parsed["empty_plots"]) if parsed.get("empty_m") is not None else None
    )
    is_plant_prompt = bool(parsed.get("is_live_plant_prompt", False))
    return seed_ocr, empty_ocr, is_plant_prompt


def _evaluate_farm_plant_evidence(
    ctx: TaskExecutionContext,
    *,
    post_frame: CapturedFrame,
    crop_name: str,
    seed_item: str,
    pre_snapshot: tuple[int | None, int | None, bool],
    planned_count: int = 1,
    is_z_sweep: bool = False,
) -> tuple[bool, Mapping[str, Any], int, ActionEvidence | None]:
    """公共农田播种后置 OCR 采集与 4 路正交 `ActionEvidence` 构造（供 Z 字全扫与逐块混种共用）。"""
    pre_seed_ocr, pre_empty_ocr, pre_is_plant_prompt = pre_snapshot
    auto_returned = _is_frame_clean_hud(ctx, post_frame)
    post_parsed: Mapping[str, Any] = (
        {} if auto_returned else _read_farm_panel_ocr(ctx, post_frame)
    )
    post_seed_ocr, post_empty_ocr, post_is_plant_prompt = (
        (None, None, False)
        if auto_returned
        else _extract_farm_plant_ocr_snapshot(post_parsed, seed_item)
    )

    planted_count = 0
    ev: ActionEvidence | None = None
    if auto_returned:
        planted_count = planned_count if is_z_sweep else 1
        ev = ActionEvidence(
            kind="farm_plant_z_sweep_auto_return_hud"
            if is_z_sweep
            else "farm_plant_auto_return_hud",
            summary=(
                f"同种 Z 字全扫播种 {crop_name}×{planted_count} 块并自动退回主界面"
                if is_z_sweep
                else f"播种 {crop_name} 完成并自动退回主界面"
            ),
            before="farm_panel",
            after="clean_hud",
            delta=planted_count,
            frame_id=post_frame.frame_id,
        )
    elif (
        pre_seed_ocr is not None
        and post_seed_ocr is not None
        and post_seed_ocr < pre_seed_ocr
    ):
        raw_delta = pre_seed_ocr - post_seed_ocr
        planted_count = min(planned_count, raw_delta) if is_z_sweep else 1
        ev = ActionEvidence(
            kind="farm_plant_z_sweep_seed_delta"
            if is_z_sweep
            else "farm_seed_stock_delta",
            summary=(
                f"同种 Z 字全扫播种 {crop_name} 扣减 {seed_item} ({pre_seed_ocr}->{post_seed_ocr})"
                if is_z_sweep
                else f"播种 {crop_name} 扣减 {seed_item} ({pre_seed_ocr}->{post_seed_ocr})"
            ),
            before=pre_seed_ocr,
            after=post_seed_ocr,
            delta=planted_count if is_z_sweep else raw_delta,
            frame_id=post_frame.frame_id,
        )
    elif (
        pre_empty_ocr is not None
        and post_empty_ocr is not None
        and post_empty_ocr < pre_empty_ocr
    ):
        raw_delta = pre_empty_ocr - post_empty_ocr
        planted_count = min(planned_count, raw_delta) if is_z_sweep else 1
        ev = ActionEvidence(
            kind="farm_plant_z_sweep_empty_delta"
            if is_z_sweep
            else "farm_empty_plots_delta",
            summary=(
                f"同种 Z 字全扫播种 {crop_name} 减少空地 ({pre_empty_ocr}->{post_empty_ocr})"
                if is_z_sweep
                else f"播种 {crop_name} 减少空地 ({pre_empty_ocr}->{post_empty_ocr})"
            ),
            before=pre_empty_ocr,
            after=post_empty_ocr,
            delta=planted_count if is_z_sweep else raw_delta,
            frame_id=post_frame.frame_id,
        )
    elif pre_is_plant_prompt and not post_is_plant_prompt:
        planted_count = planned_count if is_z_sweep else 1
        ev = ActionEvidence(
            kind="farm_plant_z_sweep_prompt_transition"
            if is_z_sweep
            else "farm_plant_prompt_transition",
            summary=(
                f"同种 Z 字全扫播种 {crop_name}×{planted_count} 块后种植提示消退"
                if is_z_sweep
                else f"播种 {crop_name} 后种植提示消退"
            ),
            before="plant_prompt",
            after="cleared",
            delta=planted_count,
            frame_id=post_frame.frame_id,
        )

    return auto_returned, post_parsed, planted_count, ev


def _is_frame_clean_hud(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    return is_clean_hud_frame(ctx, frame)


def _has_red_back_anchor(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    return match_ui_anchor(ctx, frame, "red_back_btn")


def _drag_z_sweep_from(
    ctx: TaskExecutionContext | CycleContext,
    start_pt: tuple[float, float],
    waypoints: Sequence[tuple[float, float]],
    *,
    label: str,
    steps_per_segment: int = 2,
    step_delay_s: float = 0.006,
) -> None:
    """从指定起点（镰刀中心或作物种子袋中心）按压不松手执行校准后 Z 字全覆盖连贯拖拽。"""
    _ = label
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    ports = require_ports(ctx)  # type: ignore[arg-type]
    driver = ports.input_driver
    sx, sy = float(start_pt[0]), float(start_pt[1])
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


def _drag_sickle_z_sweep(
    ctx: TaskExecutionContext | CycleContext,
    waypoints: Sequence[tuple[float, float]],
    *,
    label: str,
    steps_per_segment: int = 2,
    step_delay_s: float = 0.006,
) -> None:
    """从真实镰刀中心 (480, 1440) 按压不松手执行多点连贯 Z 字全覆盖收割拖拽。"""
    _drag_z_sweep_from(
        ctx,
        FARM_SICKLE_DRAG_START_PT,
        waypoints,
        label=label,
        steps_per_segment=steps_per_segment,
        step_delay_s=step_delay_s,
    )


def _close_farm_if_not_clean_hud(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str,
) -> bool:
    """退出农田安全守则：一律先检 check_clean_hud，已自动退回主界面则零点击；未退回才点击上方安全空白 (447, 320)，绝不盲点左下 RED_BACK_PT。"""
    if _is_frame_clean_hud(ctx, frame):
        return False
    base_settle = _post_click_settle_s(ctx)
    _safe_click_farm(
        ctx,
        FARM_SAFE_DISMISS_PT[0],
        FARM_SAFE_DISMISS_PT[1],
        label=label,
        safe_radius_px=8.0,
        settle_s=min(base_settle, 0.12) if base_settle > 0.0 else 0.0,
    )
    return True


def _withdraw_farm_panel_common(
    ctx: TaskExecutionContext | CycleContext,
    *,
    shortage_label: str,
    close_label: str,
) -> None:
    """农田收割与补种共享幂等撤退：优先关闭缺料弹窗，再先验 clean_hud，仅未退回时点上方安全空白。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    if ctx.ports is None:
        return
    last_frame = ctx.get_module_output(_FARM_LAST_FRAME_KEY)
    if isinstance(last_frame, CapturedFrame):
        frame = last_frame
    else:
        frame = capture_frame(ctx)  # type: ignore[arg-type]
    _dismiss_shortage_modal_farm(ctx, frame, label=shortage_label)
    _close_farm_if_not_clean_hud(ctx, frame, label=close_label)


async def _load_farm_runtime_state(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, Any]:
    if ctx.sink is not None:
        rs = dict(await ctx.sink.get_runtime_state(ctx.account_id))
        sync_runtime_state_to_ctx(ctx, rs)
        return rs
    return dict(ctx.runtime_state or {})


def _read_farm_panel_ocr(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    read_crop_bar: bool = True,
    read_seed_tray: bool = True,
    read_legacy_stock_rois: bool | None = None,
) -> dict[str, Any]:
    use_legacy_rois = (
        (not _is_live_rhythm_farm(ctx))
        if read_legacy_stock_rois is None
        else bool(read_legacy_stock_rois)
    )
    prompt_lines = ocr_roi(ctx, frame, FARM_PROMPT_ROI, roi_name="farm_prompt")  # type: ignore[arg-type]
    prompt_text = " ".join(line.text.strip() for line in prompt_lines)
    # 真机成熟田提示（收割:拖动镰刀...）已唯一确定面板状态，无需再跑 farm_header OCR
    skip_header_on_live_harvest = not use_legacy_rois and any(
        kw in prompt_text for kw in FARM_HARVEST_PROMPT_KEYWORDS
    )
    if skip_header_on_live_harvest:
        header_lines: list[OcrLine] = []
    else:
        header_lines = ocr_roi(ctx, frame, FARM_HEADER_ROI, roi_name="farm_header")  # type: ignore[arg-type]
    if read_crop_bar:
        crop_bar_lines = ocr_roi(
            ctx,
            frame,
            FARM_TOPLEFT_CROP_BAR_ROI,
            roi_name="farm_crop_bar",  # type: ignore[arg-type]
        )
    else:
        crop_bar_lines = []
    if use_legacy_rois:
        crop_lines = ocr_roi(ctx, frame, FARM_STOCK_ROI, roi_name="farm_stock")  # type: ignore[arg-type]
        seed_lines = ocr_roi(
            ctx,
            frame,
            FARM_SEED_STOCK_ROI,
            roi_name="farm_seed_stock",  # type: ignore[arg-type]
        )
    else:
        crop_lines = []
        seed_lines = []

    header_text = " ".join(line.text.strip() for line in header_lines)
    combined_hint = f"{header_text} {prompt_text}".strip()

    empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text)
    mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text)
    empty_plots = int(empty_m.group(1)) if empty_m else 0
    mature_plots = int(mature_m.group(1)) if mature_m else 0

    is_live_harvest_prompt = (mature_m is None) and any(
        kw in combined_hint for kw in FARM_HARVEST_PROMPT_KEYWORDS
    )
    is_live_plant_prompt = (empty_m is None) and is_empty_plot_plant_panel(
        prompt_text or combined_hint,
        header_text=header_text,
    )
    is_growing_plot_panel = is_growing_plot_text(combined_hint)
    is_locked_plot_panel = is_locked_farm_plot_text(combined_hint)

    # 兼容游戏取消底部文字提示「收割:拖动镰刀...」/「种植:拖动种子...」的无提示语面板：
    # 仅在未命中文字提示、非生长中且非锁田时，以底部大镰刀/3×6种子托盘正交视觉特征补认。
    if (
        not is_live_harvest_prompt
        and not is_live_plant_prompt
        and not is_growing_plot_panel
        and not is_locked_plot_panel
        and mature_m is None
        and empty_m is None
    ):
        if has_farm_sickle_harvest_tray(frame.frame_bgr):
            is_live_harvest_prompt = True
        elif has_farm_seed_plant_tray(frame.frame_bgr):
            is_live_plant_prompt = True

    if read_crop_bar:
        crop_bar_stock, crop_full_flags = parse_topleft_crop_bar_with_full_flags(
            frame.frame_bgr, crop_bar_lines
        )
    else:
        crop_bar_stock, crop_full_flags = {}, {}
    named_crop_stock = parse_named_counts(crop_lines)
    crop_stock = dict(crop_bar_stock)
    crop_stock.update(named_crop_stock)
    named_seed_stock = parse_named_counts(seed_lines)
    tray_seed_stock: dict[str, int] = {}
    if is_live_plant_prompt and read_seed_tray:
        tray_lines = ocr_roi(
            ctx,
            frame,
            FARM_SEED_TRAY_LAYOUT.tray_roi,
            roi_name="farm_seed_tray",  # type: ignore[arg-type]
        )
        tray_seed_stock = parse_seed_tray_slot_counts(
            tray_lines, layout=FARM_SEED_TRAY_LAYOUT
        )
        # 1x 低清/高纹理背景兜底：整区 OCR 未读出数字时，按彩袋/灰袋分离 + 软白字拼条单次 OCR
        if not tray_seed_stock:
            ports = getattr(ctx, "ports", None)
            ocr_backend = (
                getattr(ports.vision, "ocr_backend", None)
                if ports is not None
                else None
            )
            if (
                ocr_backend is not None
                and getattr(ocr_backend, "_resolver", None) is None
            ):
                strip_bgr, row_seeds, zero_seeds = build_seed_tray_composite_ocr_strip(
                    frame.frame_bgr, layout=FARM_SEED_TRAY_LAYOUT
                )
                if strip_bgr is not None and row_seeds:
                    try:
                        comp_lines = ocr_backend.recognize(strip_bgr)
                    except RuntimeError:
                        comp_lines = []
                    tray_seed_stock = parse_seed_tray_composite_ocr_lines(
                        comp_lines,
                        row_seeds,
                        grayscale_zero_seeds=zero_seeds,
                    )
                elif zero_seeds:
                    tray_seed_stock = dict(zero_seeds)
    seed_stock = dict(tray_seed_stock)
    seed_stock.update(named_seed_stock)

    has_farm_header = any(k in header_text for k in ("农田", "空地", "成熟"))
    has_farm_prompt = any(
        k in prompt_text
        for k in (*FARM_HARVEST_PROMPT_KEYWORDS, *FARM_PLANT_PROMPT_KEYWORDS)
    )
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
        "is_growing_plot_panel": is_growing_plot_panel,
        "is_locked_plot_panel": is_locked_plot_panel,
        "crop_stock": crop_stock,
        "crop_full_flags": crop_full_flags,
        "seed_stock": seed_stock,
        "tray_seed_stock": tray_seed_stock,
        "seed_tray_observed": bool(tray_seed_stock or named_seed_stock),
        "verified": bool(
            (
                has_farm_header
                or has_farm_prompt
                or has_farm_stock
                or is_live_harvest_prompt
                or is_live_plant_prompt
                or is_growing_plot_panel
            )
            and not is_locked_plot_panel
        ),
    }


def _is_wrong_surrounding_building(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    parsed: Mapping[str, Any],
) -> bool:
    """正向判定是否误入农田周边建筑面板（如装备厂/选种厂/材料厂等），便于立即红返回退出。"""
    if parsed.get("verified"):
        return False
    combined = str(parsed.get("combined_hint") or "")
    if any(kw in combined for kw in _WRONG_BUILDING_TITLE_KEYWORDS):
        return True
    title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
    official_name, _lv, raw_title = parse_factory_title(title_lines)
    if official_name is not None:
        return True
    if raw_title and any(kw in raw_title for kw in _WRONG_BUILDING_TITLE_KEYWORDS):
        return True
    return False


def _filter_pre_probe_locked_points(
    hud_frame_bgr: np.ndarray | None,
    probe_pts: Sequence[tuple[float, float]],
) -> tuple[list[tuple[int, tuple[float, float]]], int]:
    """在探查前按未解锁田块静态特征（资源消耗胶囊 + 半透明灰蓝本体）过滤明显未解锁田。"""
    if hud_frame_bgr is None or hud_frame_bgr.ndim != 3 or hud_frame_bgr.size == 0:
        return [(idx, pt) for idx, pt in enumerate(probe_pts)], 0

    fh, fw = hud_frame_bgr.shape[:2]
    body_flags: list[bool] = []
    capsule_flags: list[bool] = []
    for pt in probe_pts:
        body_flags.append(is_locked_farm_plot_body(hud_frame_bgr, pt))
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        cap_roi = (max(0, cx - 70), max(0, cy - 90), min(fw, cx + 70), min(fh, cy + 20))
        capsule_flags.append(has_locked_plot_cost_capsules(hud_frame_bgr, cap_roi))

    # 若纯单色合成测试帧导致全部点同时命中低饱和度，则仅依据高置信度资源胶囊过滤，避免误杀全点
    all_body_locked = all(body_flags) and not any(capsule_flags)
    candidates: list[tuple[int, tuple[float, float]]] = []
    skipped = 0
    for idx, pt in enumerate(probe_pts):
        is_locked = capsule_flags[idx] or (body_flags[idx] and not all_body_locked)
        if is_locked:
            skipped += 1
        else:
            candidates.append((idx, pt))
    return candidates, skipped


def _is_acceptable_replant_panel(parsed: Mapping[str, Any]) -> bool:
    """判定当前农田面板是否为空耕地可播种态（排除生长中加速态与仅收割态）。"""
    if parsed.get("is_locked_plot_panel") or parsed.get("is_growing_plot_panel"):
        return False
    if parsed.get("is_live_plant_prompt"):
        return True
    if parsed.get("empty_m") is not None and int(parsed.get("empty_plots", 0)) > 0:
        return True
    if (
        parsed.get("verified")
        and parsed.get("seed_stock")
        and not parsed.get("is_live_harvest_prompt")
    ):
        return True
    return False


def _parse_growing_plot_info(header_text: str) -> tuple[str, int]:
    """从生长中田块面板标题（如 `胡萝卜 49分26秒 加速`）提取作物名与剩余生长秒数。"""
    txt = str(header_text or "").strip()
    crop_found = ""
    for c_name in CANONICAL_CROP_ORDER:
        if c_name in txt:
            crop_found = c_name
            break
    rem_s = parse_duration_seconds(txt) if txt else 0
    if rem_s > FARM_MAX_VALID_MATURE_REMAINING_S:
        rem_s = 0
    return crop_found, max(0, int(rem_s))


def _has_crop_cap_toast(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    """检测农田拖拽后是否弹出「该农作物库存已达上限」类满仓提示条。"""
    toast_lines = ocr_roi(
        ctx,
        frame,
        (120, 560, 770, 700),
        roi_name="farm_toast",  # type: ignore[arg-type]
    )
    txt = "".join(line.text for line in toast_lines)
    return ("已达上限" in txt) or ("库存已满" in txt)


def _inspect_clicked_farm_frame(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    read_crop_bar: bool = True,
    read_seed_tray: bool = True,
    transit_only: bool = False,
) -> tuple[str, CapturedFrame, dict[str, Any] | None]:
    """判定点击农田锚点/邻格后截帧的状态（严格过滤周边建筑红返回、锁田与未知弹窗，零误触解锁按钮）。"""
    if _is_frame_clean_hud(ctx, frame):
        return "missed", frame, None

    # 农田面板（空地/熟田/生长中）左下角永不出现红色返回箭头；凡命中 red_back_btn 一律为误入周边建筑面板（如装备厂）
    if _has_red_back_anchor(ctx, frame):
        _safe_click_farm(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="task:farm:wrong_building_red_back",
        )
        return "wrong_building", frame, None

    # 已知已解锁田块的纯过路步进（换排 NW 中转 / replant 跨过已知非空田）：
    # 已通过非干净 HUD + 无红返双重 OpenCV 门禁，直接放行零 OCR 提速。
    if transit_only:
        return "growing", frame, {}

    parsed = _read_farm_panel_ocr(
        ctx,
        frame,
        read_crop_bar=read_crop_bar,
        read_seed_tray=read_seed_tray,
    )
    if parsed["is_locked_plot_panel"]:
        if _has_red_back_anchor(ctx, frame):
            _safe_click_farm(
                ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="task:farm:locked_red_back"
            )
        else:
            _close_farm_if_not_clean_hud(
                ctx, frame, label="task:farm:dismiss_locked_plot"
            )
        return "locked", frame, parsed

    if _is_wrong_surrounding_building(ctx, frame, parsed):
        if _has_red_back_anchor(ctx, frame):
            _safe_click_farm(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label="task:farm:wrong_building_red_back",
            )
        else:
            _close_farm_if_not_clean_hud(
                ctx, frame, label="task:farm:wrong_building_dismiss"
            )
        return "wrong_building", frame, parsed

    if not parsed["verified"]:
        if _has_red_back_anchor(ctx, frame):
            _safe_click_farm(
                ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="task:farm:unknown_red_back"
            )
        else:
            _close_farm_if_not_clean_hud(
                ctx, frame, label="task:farm:dismiss_unknown_panel"
            )
        return "locked", frame, parsed

    _observe_live_stocks_to_ledger(
        ctx, parsed.get("crop_stock"), parsed.get("seed_stock")
    )
    if parsed["is_live_harvest_prompt"]:
        return "mature", frame, parsed
    if parsed["is_growing_plot_panel"]:
        return "growing", frame, parsed
    if _is_acceptable_replant_panel(parsed):
        return "empty", frame, parsed
    if _has_red_back_anchor(ctx, frame):
        _safe_click_farm(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="task:farm:unknown_state_red_back",
        )
    else:
        _close_farm_if_not_clean_hud(
            ctx, frame, label="task:farm:dismiss_unknown_state"
        )
    return "unknown", frame, parsed


def _reset_and_enter_column_head(
    ctx: TaskExecutionContext | CycleContext,
    col: int,
    *,
    label_prefix: str,
    read_crop_bar: bool = True,
    read_seed_tray: bool = True,
    target_transit_only: bool = False,
) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
    """经装备厂 HUD 复位回干净主界面 → 零拖动直点 1 号田 (235, 1185) → 沿 NW (298, 785) 步进至第 `col` 排排头。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    _invalidate_farm_camera_state(ctx)
    _ensure_stage1_camera_reset_farm(ctx)

    base_settle = _post_click_settle_s(ctx)
    transit_settle = min(base_settle, 0.12) if base_settle > 0.0 else 0.0
    p1_is_transit = (col > 0) or target_transit_only
    _safe_click_farm(
        ctx,
        FARM_PLOT1_ANCHOR_PT[0],
        FARM_PLOT1_ANCHOR_PT[1],
        label=f"{label_prefix}:col{col}:plot_1",
        settle_s=transit_settle if p1_is_transit else None,
    )
    frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, frame)
    state, frame, parsed = _inspect_clicked_farm_frame(
        ctx,
        frame,
        read_crop_bar=read_crop_bar,
        read_seed_tray=read_seed_tray,
        transit_only=p1_is_transit,
    )
    if state not in ("mature", "empty", "growing"):
        # 点击 1 号田锚点可能已命中周边建筑/锁田并拉偏镜头，失败返回前必须失效相机复位缓存，
        # 避免回退到 _enter_farm_panel_common 时跳过装备厂复位而在偏移镜头上叠加平移。
        _invalidate_farm_camera_state(ctx)
        return state, frame, parsed

    if col <= 0:
        return state, frame, parsed

    cur_frame: CapturedFrame | None = frame
    for nw_idx in range(col):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if cur_frame is not None:
            _close_farm_if_not_clean_hud(
                ctx, cur_frame, label=f"{label_prefix}:col{col}:nw_close_{nw_idx}"
            )
        hud_frame = capture_frame(ctx)  # type: ignore[arg-type]
        if is_neighbor_target_locked_on_hud(hud_frame.frame_bgr, FARM_NEIGHBOR_NW_PT):
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
            _invalidate_farm_camera_state(ctx)
            return "locked", hud_frame, None

        nw_is_transit = (nw_idx < col - 1) or target_transit_only
        _safe_click_farm(
            ctx,
            FARM_NEIGHBOR_NW_PT[0],
            FARM_NEIGHBOR_NW_PT[1],
            label=f"{label_prefix}:col{col}:nw_{nw_idx + 1}",
            settle_s=transit_settle if nw_is_transit else None,
        )
        next_frame = capture_frame(ctx)  # type: ignore[arg-type]
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, next_frame)
        state, next_frame, parsed = _inspect_clicked_farm_frame(
            ctx,
            next_frame,
            read_crop_bar=read_crop_bar,
            read_seed_tray=read_seed_tray,
            transit_only=nw_is_transit,
        )
        cur_frame = next_frame
        if state not in ("mature", "empty", "growing"):
            _invalidate_farm_camera_state(ctx)
            return state, next_frame, parsed

    return state, cur_frame, parsed


def _step_sw_to_next_plot(
    ctx: TaskExecutionContext | CycleContext,
    *,
    current_frame: CapturedFrame | None,
    label: str,
    read_crop_bar: bool = True,
    read_seed_tray: bool = True,
    transit_only: bool = False,
) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
    """关闭当前田块面板回干净主界面（保持当前田居中于 (447, 875)），预检锁田胶囊后点击西南邻格 SW (298, 965)。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    if current_frame is not None:
        _close_farm_if_not_clean_hud(ctx, current_frame, label=f"{label}:close_prev")
    hud_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if is_neighbor_target_locked_on_hud(hud_frame.frame_bgr, FARM_NEIGHBOR_SW_PT):
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
        return "locked", hud_frame, None

    base_settle = _post_click_settle_s(ctx)
    _safe_click_farm(
        ctx,
        FARM_NEIGHBOR_SW_PT[0],
        FARM_NEIGHBOR_SW_PT[1],
        label=label,
        settle_s=(min(base_settle, 0.12) if base_settle > 0.0 else 0.0)
        if transit_only
        else None,
    )
    next_frame = capture_frame(ctx)  # type: ignore[arg-type]
    ctx.set_module_output(_FARM_LAST_FRAME_KEY, next_frame)
    return _inspect_clicked_farm_frame(
        ctx,
        next_frame,
        read_crop_bar=read_crop_bar,
        read_seed_tray=read_seed_tray,
        transit_only=transit_only,
    )


def _enter_farm_panel_common(
    ctx: TaskExecutionContext | CycleContext,
    *,
    purpose: Literal["harvest", "replant"],
    open_label: str,
    skip_camera_reset: bool = False,
) -> dict[str, Any]:
    """农田收割与补种共享进场探查：装备厂视口复位 + 农田居中平移 + 5 点安全探查 + 锁田过滤 + 误入红返。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    if not skip_camera_reset:
        _ensure_stage1_camera_reset_farm(ctx)
        _ensure_farm_camera_pan(ctx)

    hud_ref = getattr(ctx, "last_clean_hud_frame", None)
    hud_bgr = hud_ref.frame_bgr if isinstance(hud_ref, CapturedFrame) else None
    probe_source = (
        FARM_POST_PLANT_NEIGHBOR_PROBE_PTS
        if (skip_camera_reset and purpose == "replant")
        else FARM_PLOT_PROBE_PTS
    )
    candidates, locked_skipped = _filter_pre_probe_locked_points(hud_bgr, probe_source)

    last_frame: CapturedFrame | None = None
    last_parsed: dict[str, Any] | None = None
    saw_growing_plot = False
    fallback_harvest_result: tuple[CapturedFrame, dict[str, Any]] | None = None

    for seq_idx, (orig_idx, pt) in enumerate(candidates):
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        lbl = open_label if seq_idx == 0 else f"{open_label}:probe_{orig_idx}"
        _safe_click_farm(ctx, pt[0], pt[1], label=lbl)
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, frame)
        _dismiss_shortage_modal_farm(ctx, frame)
        last_frame = frame

        # 点到海面/空地仍停留在干净主界面：直接探查下一个候选点
        if _is_frame_clean_hud(ctx, frame):
            continue

        parsed = _read_farm_panel_ocr(ctx, frame)
        last_parsed = parsed

        # 1. 未解锁农田文案命中：显式跳过并关闭后继续探查
        if parsed["is_locked_plot_panel"]:
            locked_skipped += 1
            if _has_red_back_anchor(ctx, frame):
                _safe_click_farm(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label="task:farm:locked_red_back",
                )
            else:
                _close_farm_if_not_clean_hud(
                    ctx, frame, label="task:farm:dismiss_locked_plot"
                )
            continue

        # 2. 误入周边建筑（如装备厂/选种厂/普通工厂）：立即红返回退出后继续探查
        if _is_wrong_surrounding_building(ctx, frame, parsed):
            if _has_red_back_anchor(ctx, frame):
                _safe_click_farm(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label="task:farm:wrong_building_red_back",
                )
            else:
                _close_farm_if_not_clean_hud(
                    ctx, frame, label="task:farm:wrong_building_dismiss"
                )
            continue

        # 3. 命中农田面板：按 harvest / replant 目的分流验真
        if purpose == "harvest":
            if parsed["verified"]:
                if (
                    parsed["is_growing_plot_panel"]
                    and not parsed["is_live_harvest_prompt"]
                    and int(parsed["mature_plots"]) <= 0
                    and seq_idx < len(candidates) - 1
                ):
                    saw_growing_plot = True
                    if fallback_harvest_result is None:
                        fallback_harvest_result = (frame, parsed)
                    _close_farm_if_not_clean_hud(
                        ctx, frame, label="task:farm:dismiss_growing_plot"
                    )
                    continue
                return {
                    "ok": True,
                    "frame": frame,
                    "parsed": parsed,
                    "locked_plots_skipped": locked_skipped,
                    "all_plots_occupied": False,
                    "probe_index": orig_idx,
                }
            # 非干净 HUD 且无建筑/农田/锁田特征：避免在固定帧离线桩里消耗后续帧，直接判定进场失败
            break

        # purpose == "replant"
        if _is_acceptable_replant_panel(parsed):
            return {
                "ok": True,
                "frame": frame,
                "parsed": parsed,
                "locked_plots_skipped": locked_skipped,
                "all_plots_occupied": False,
                "probe_index": orig_idx,
            }

        if parsed["is_growing_plot_panel"] or parsed["is_live_harvest_prompt"]:
            saw_growing_plot = True
            _close_farm_if_not_clean_hud(
                ctx, frame, label="task:farm:dismiss_non_empty_plot"
            )
            continue

        # 未识别到任何合法农田/建筑特征：立即终止探查，交由外层降级/撤退
        break

    if purpose == "harvest" and fallback_harvest_result is not None:
        fb_frame, fb_parsed = fallback_harvest_result
        return {
            "ok": True,
            "frame": fb_frame,
            "parsed": fb_parsed,
            "locked_plots_skipped": locked_skipped,
            "all_plots_occupied": False,
            "probe_index": 0,
        }

    if purpose == "replant" and saw_growing_plot:
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
        return {
            "ok": True,
            "frame": last_frame,
            "parsed": last_parsed or {},
            "locked_plots_skipped": locked_skipped,
            "all_plots_occupied": True,
            "probe_index": -1,
        }

    return {
        "ok": False,
        "frame": last_frame,
        "parsed": last_parsed or {},
        "locked_plots_skipped": locked_skipped,
        "all_plots_occupied": False,
        "probe_index": -1,
    }


def _are_all_unlocked_crops_physically_full(
    crop_stock: Mapping[str, int],
    crop_full_flags: Mapping[str, bool],
    *,
    dynamic_crop_cap: int,
    unlocked_seeds: Collection[str] | None = None,
) -> bool:
    """判定全部已解锁农作物是否均已物理满仓（红条满仓 或 物理库存 >= 动态满仓上限）。

    - 必须先观测到非空的左上角作物栏（`crop_stock` 或 `crop_full_flags` 非空）；
    - 若已知选种厂 `unlocked_seeds` 清单，则清单中全部已解锁品种均须被左上角作物栏覆盖且满仓，
      防止 OCR 漏读单一未满仓品种时误早停；
    - 若 `unlocked_seeds` 未知，则要求左上角实测到的全部品种均已物理满仓。
    """
    observed_crops: set[str] = {
        str(k).strip() for k in crop_stock.keys() if str(k).strip()
    } | {str(k).strip() for k in crop_full_flags.keys() if str(k).strip()}
    if not observed_crops:
        return False

    if unlocked_seeds:
        unlocked_crops = {
            strip_seed_suffix(s) for s in unlocked_seeds if str(s).strip()
        }
        if unlocked_crops and not unlocked_crops.issubset(observed_crops):
            return False
        check_crops = unlocked_crops | observed_crops
    else:
        check_crops = observed_crops

    return bool(check_crops) and all(
        judge_crop_full(
            crop_name,
            crop_owned=int(crop_stock.get(crop_name, 0)),
            red_bar_full=crop_full_flags,
            crop_cap=dynamic_crop_cap,
        )
        for crop_name in check_crops
    )


def _any_crop_full_blocking_harvest(
    crop_stock: Mapping[str, int],
    crop_full_flags: Mapping[str, bool],
    farm_plots: Mapping[str, Any],
    dynamic_crop_cap: int,
) -> bool:
    """判定熟田收割零增量是否由农作物满仓引起（红条满仓或达动态上限，静默容错不误降级）。"""
    if any(bool(v) for v in crop_full_flags.values()):
        return True
    planted_crops: set[str] = set()
    if isinstance(farm_plots, Mapping):
        for entry in farm_plots.values():
            if isinstance(entry, Mapping):
                cname = str(entry.get("crop", "") or "").strip()
                if cname:
                    planted_crops.add(cname)
    check_crops = planted_crops if planted_crops else set(crop_stock.keys())
    for crop_name in check_crops:
        if crop_name in crop_stock and judge_crop_full(
            crop_name,
            crop_owned=int(crop_stock.get(crop_name, 0)),
            red_bar_full=crop_full_flags,
            crop_cap=dynamic_crop_cap,
        ):
            return True
    return False


def _resolve_dynamic_crop_cap(
    ctx: TaskExecutionContext | CycleContext,
    *,
    seed_stock_cap: int | None = None,
) -> int:
    proj = _resolve_projection_farm(ctx)
    yield_per_plot = max(
        1, int(proj.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
    )
    eff_seed_cap = seed_stock_cap
    if eff_seed_cap is None:
        fac_fact = _resolve_fresh_factory_seed_fact(ctx)
        if fac_fact is not None and fac_fact.get("stock_cap"):
            eff_seed_cap = int(fac_fact["stock_cap"])
    if eff_seed_cap is None:
        eff_seed_cap = _resolve_ledger_seed_stock_cap(ctx)
    caps = compute_dynamic_crop_caps(
        eff_seed_cap,
        yield_per_plot=yield_per_plot,
        default_seed_stock_cap=max(
            1, int(proj.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP)
        ),
    )
    return next(iter(caps.values()), DEFAULT_NATIVE_STOCK_CAP * yield_per_plot)


def _swipe_seed_tray_to_page(
    ctx: TaskExecutionContext | CycleContext,
    *,
    current_page: int,
    target_page: int,
    unlocked_seeds: Sequence[str],
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
) -> int:
    """底部作物种子托盘翻页（当前 13 种同屏 3×6 恒在 page=0 零滑动；>18 种时安全滚屏翻页）。"""
    if target_page == current_page:
        return current_page
    pages, start_pt, end_pt = seed_tray_swipe_plan(
        unlocked_seeds=unlocked_seeds, layout=layout
    )
    if pages <= 1:
        return 0
    step_dir = 1 if target_page > current_page else -1
    cur = current_page
    while cur != target_page:
        sx, sy = start_pt if step_dir > 0 else end_pt
        ex, ey = end_pt if step_dir > 0 else start_pt
        _safe_drag_farm(
            ctx,
            sx,
            sy,
            ex,
            ey,
            label=f"task:farm:seed_tray_page_{cur}_to_{cur + step_dir}",
        )
        cur += step_dir
    return cur


# 内部收割阶段描述符（不再作为独立 BOOTSTRAP 任务注册至调度器，由原子任务 `island.farm:replant` 统一托管）
_FARM_HARVEST_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:harvest",
    display_name="农田收割",
    role=TaskRole.BOOTSTRAP,
    default_order=30,
    finish_scope=FinishScope.CYCLE,
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "harvest"),
    ),
    implemented_config_paths=(
        "island.farm.enabled",
        "island.farm.harvest",
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FARM_PLOTS,
            scope=FactScope.WAVE,
            description="农田空地、熟田、作物库存、红条满仓标记与台账在田产额快照",
        ),
    ),
    leaves_clean_hud=True,
)

# 农田唯一一等原子独立循环任务描述符：单次进出连续完成「收割建账 + 三模式精准补种」，
# 控制台「自动收割（island.farm.harvest）」与「开启种植（island.farm.plantingEnabled）」双开关保持联动。
_FARM_REPLANT_DESCRIPTOR = TaskDescriptor(
    task_id="island.farm:replant",
    display_name="农田收割与补种",
    role=TaskRole.PRODUCER,
    default_tier=PriorityTier.P3,
    default_order=100,
    finish_scope=FinishScope.CYCLE,
    supplies_categories=("crop",),
    preemptible=True,
    watched_config_paths=(
        ("island", "farm", "enabled"),
        ("island", "farm", "harvest"),
        ("island", "farm", "plantingEnabled"),
        ("island", "farm", "plantMode"),
        ("island", "farm", "seedFactory"),
        ("island", "farm", "cropSettings"),
        ("island", "farm", "demandPriority"),
    ),
    implemented_config_paths=(
        "island.farm.enabled",
        "island.farm.harvest",
        "island.farm.plantingEnabled",
        "island.farm.plantMode",
        "island.farm.demandPriority",
        "island.farm.cropSettings",
        "island.farm.seedFactory",
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FARM_PLOTS,
            scope=FactScope.WAVE,
            description="农田收割与补种原子闭环产出的空地、熟田、作物库存、红条满仓标记与台账在田产额快照",
        ),
    ),
    requires_facts=(
        FactRequirement(
            fact_key=FACT_FACTORY_SNAPSHOT,
            hard=False,
            description="同波次工厂前置事实（软依赖：新鲜时零点击复用选种厂种子库存与动态上限，缺失时自给自足读取空地托盘）",
        ),
    ),
    leaves_clean_hud=True,
)


class FarmHarvestTask(BaseAutonomousTask):
    """农田收割与空地/作物库存/红条满仓前置事实建账自治任务单元（`island.farm:harvest`）。"""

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
            return EntryVerificationResult.failed(
                "农田建筑已局部降级", target_name="农田"
            )

        # 实机主协议（ADR-0017）：若本会话全田均在生长中且最早成熟时刻尚未到期，0 点击跳过巡检
        if is_live_lattice_walk_supported(ctx):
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

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        if ps.get("skip_gate_hit"):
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
                    producer_task_id=str(
                        getattr(ctx, "current_task_id", "") or self.descriptor.task_id
                    ),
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
            hhmm = (
                format_shanghai_hhmmss(int(next_mature_ms)) if next_mature_ms else "--"
            )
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
        if ps.get("lattice_walk"):
            return await self._execute_lattice_harvest(ctx, farm_cfg=farm_cfg, ps=ps)

        farm_frame: CapturedFrame = ps["farm_frame"]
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
        before_crop_total = sum(crop_stock.values())
        dynamic_crop_cap = _resolve_dynamic_crop_cap(ctx)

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
                    if post_parsed.get("seed_stock"):
                        seed_stock.update(post_parsed["seed_stock"])
                        _observe_live_stocks_to_ledger(ctx, post_parsed["seed_stock"])
                    if post_parsed.get("crop_full_flags"):
                        crop_full_flags.update(post_parsed["crop_full_flags"])
                    still_harvest_prompt = bool(
                        post_parsed.get("is_live_harvest_prompt")
                    ) or any(
                        kw in post_prompt_txt for kw in FARM_HARVEST_PROMPT_KEYWORDS
                    )
                    if still_harvest_prompt:
                        if ctx.should_preempt():
                            preempted_mid_harvest = True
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
                                    _observe_live_stocks_to_ledger(
                                        ctx, post_parsed2["seed_stock"]
                                    )
                                if post_parsed2.get("crop_full_flags"):
                                    crop_full_flags.update(
                                        post_parsed2["crop_full_flags"]
                                    )
                                still_harvest_prompt = bool(
                                    post_parsed2.get("is_live_harvest_prompt")
                                ) or any(
                                    kw in post_prompt_txt
                                    for kw in FARM_HARVEST_PROMPT_KEYWORDS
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
                elif _any_crop_full_blocking_harvest(
                    crop_stock, crop_full_flags, farm_plots, dynamic_crop_cap
                ):
                    # 满仓导致熟田收割零增量：静默跳过，绝不误触发任务降级或安全熔断
                    harvested = 0
                    verified_noop = True
                    verified_noop_reason = "农作物满仓导致熟田暂无法收割入仓，静默跳过"
                else:
                    # 非满仓且拖拽前后作物库存与收割提示均无变化：绝不虚报 made_progress=True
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
                        harvested = max(
                            1, crop_delta // max(1, DEFAULT_CROP_YIELD_PER_PLOT)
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
                    elif _any_crop_full_blocking_harvest(
                        crop_stock, crop_full_flags, farm_plots, dynamic_crop_cap
                    ):
                        harvested = 0
                        verified_noop = True
                        verified_noop_reason = (
                            "农作物满仓导致熟田暂无法收割入仓，静默跳过"
                        )
                    else:
                        harvested = 0
                        no_change_attempts = 1
                        unmet_goal_without_progress = True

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

        # 写入 WAVE 级前置事实 island.farm:plots（透传红条满仓标记与过滤统计）
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                FACT_FARM_PLOTS,
                snap,
                scope=FactScope.WAVE,
                producer_task_id=str(
                    getattr(ctx, "current_task_id", "") or self.descriptor.task_id
                ),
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
            merged_in_prog = dict(ctx.ledger.in_progress)
            ctx.ledger.set_inventory_snapshot(
                stock=merged_stock,
                in_progress=merged_in_prog,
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
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            unmet_goal_without_progress=unmet_goal_without_progress,
            no_change_attempts=no_change_attempts,
            event=event,
        )

    async def _execute_lattice_harvest(
        self,
        ctx: TaskExecutionContext,
        *,
        farm_cfg: Any,
        ps: Mapping[str, Any],
    ) -> TaskExecutionDraft:
        """实机零拖动 1 号田锚定 + HUD 复位换排 + 单趟随收随种主路径（ADR-0017 方案 A）。"""
        proj = _resolve_projection_farm(ctx)
        farm_plots = ps.get("farm_plots") or {}
        growing_yield: dict[str, int] = dict(ps.get("growing_yield") or {})
        yield_per_plot = int(
            ps.get("yield_per_plot")
            or max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
        )

        # 复用同波次新鲜选种厂事实（若有）或账本历史上限，供单趟原地播种判断动态满仓与已解锁品种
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
        persisted_prior_growing: dict[str, int] = {}
        for entry_row in existing_plots_raw.values():
            if not isinstance(entry_row, Mapping):
                continue
            c_name = str(entry_row.get("crop", "") or "").strip()
            if c_name:
                persisted_prior_growing[c_name] = (
                    persisted_prior_growing.get(c_name, 0) + yield_per_plot
                )

        lattice = FarmLatticeState(
            plots_per_column=FARM_PLOTS_PER_COLUMN,
            max_columns=FARM_MAX_COLUMNS,
        )
        crop_stock: dict[str, int] = {}
        crop_full_flags: dict[str, bool] = {}
        seed_stock: dict[str, int] = {}
        harvested = 0
        preempted_mid_harvest = False
        action_evidences: list[ActionEvidence] = []
        no_change_attempts = 0
        mature_full_blocked_count = 0
        all_crops_full_early_stop = False
        reached_end = False
        crop_bar_fresh = False
        seed_tray_fresh = bool(fact_seed_stock)
        seed_tray_attempts = 0

        planted_records_pass1: list[FarmPlantingRecord] = []
        planted_by_crop_pass1: dict[str, int] = {}
        out_of_seed_items: set[str] = set()
        live_red_full_crops: set[str] = set()
        in_place_no_change = 0
        in_place_no_change_limit_hit = False
        released_count_pass1 = 0
        next_plot_candidate = 0
        saved_state_pass1: Mapping[str, Any] = ctx.runtime_state
        observed_crop_durations_s = _load_observed_crop_durations_s(ctx)
        durations_dirty = False
        raw_fresh_meta = ctx.get_module_output(_FARM_FRESH_PLANTED_META_KEY)
        fresh_planted_meta: dict[int, tuple[str, int]] = (
            dict(raw_fresh_meta) if isinstance(raw_fresh_meta, Mapping) else {}
        )

        def _compute_in_place_growing_yield() -> dict[str, int]:
            obs_growing = lattice.growing_yield_by_crop(yield_per_plot)
            cur_growing: dict[str, int] = {}
            for c_k in (
                set(persisted_prior_growing.keys())
                | set(obs_growing.keys())
                | set(planted_by_crop_pass1.keys())
            ):
                base_g = max(
                    int(persisted_prior_growing.get(c_k, 0)),
                    int(obs_growing.get(c_k, 0)),
                )
                cur_growing[c_k] = (
                    base_g + int(planted_by_crop_pass1.get(c_k, 0)) * yield_per_plot
                )
            return cur_growing

        def _has_potential_in_place_target() -> bool:
            if not in_place_replant_enabled or in_place_no_change_limit_hit:
                return False
            if farm_cfg.plant_mode == "automatic":
                return True
            if farm_cfg.plant_mode == "custom":
                return bool(farm_cfg.active_crop_targets)
            rigid_gaps, _ = _compute_farm_crop_demands_from_table(
                ctx,
                proj,
                crop_stock=crop_stock,
                growing_yield=_compute_in_place_growing_yield(),
                yield_per_plot=yield_per_plot,
            )
            return bool(rigid_gaps)

        def _build_in_place_single_plot_plan() -> FarmReplantPlan:
            physical_stock = _extract_physical_stock_farm(ctx)
            eff_seeds: dict[str, int] = {}
            for crop_name in CANONICAL_CROP_ORDER:
                s_name = f"{crop_name}种子"
                if s_name in out_of_seed_items:
                    eff_seeds[s_name] = 0
                elif s_name in physical_stock:
                    eff_seeds[s_name] = max(0, int(physical_stock[s_name]))
                elif s_name in seed_stock:
                    eff_seeds[s_name] = max(0, int(seed_stock[s_name]))
                elif s_name in fact_seed_stock:
                    eff_seeds[s_name] = max(0, int(fact_seed_stock[s_name]))

            raw_crops: dict[str, int] = dict(crop_stock)
            for crop_name in CANONICAL_CROP_ORDER:
                if crop_name in physical_stock:
                    raw_crops[crop_name] = max(0, int(physical_stock[crop_name]))

            cur_growing = _compute_in_place_growing_yield()
            rigid_gaps, item_rank = _compute_farm_crop_demands_from_table(
                ctx,
                proj,
                crop_stock=raw_crops,
                growing_yield=cur_growing,
                yield_per_plot=yield_per_plot,
            )
            merged_flags = dict(crop_full_flags)
            for full_c in live_red_full_crops:
                merged_flags[full_c] = True

            # custom 模式下若尚无选种厂解锁清单但已实测左上角作物栏（仅显示已解锁作物），按作物栏推导已解锁种子过滤未解锁占位配置
            eff_unlocked_seeds = unlocked_seeds
            if (
                not eff_unlocked_seeds
                and farm_cfg.plant_mode == "custom"
                and crop_stock
            ):
                eff_unlocked_seeds = tuple(f"{c}种子" for c in crop_stock.keys())

            return plan_farm_replant(
                proj,
                available_empty_plots=1,
                crop_stock=raw_crops,
                raw_crop_stock=raw_crops,
                seed_stock=eff_seeds,
                growing_yield_by_crop=cur_growing,
                rigid_farm_crop_gaps=rigid_gaps,
                item_best_source_rank=item_rank,
                crop_full_flags=merged_flags,
                seed_stock_cap=seed_stock_cap,
                unlocked_seeds=eff_unlocked_seeds or None,
            )

        def _sync_full_flags_from_parsed(parsed_map: Mapping[str, Any] | None) -> None:
            if not parsed_map:
                return
            for c_k, is_red in (parsed_map.get("crop_full_flags") or {}).items():
                clean_ck = str(c_k)
                crop_full_flags[clean_ck] = bool(is_red)
                if is_red:
                    live_red_full_crops.add(clean_ck)
            for c_k, live_qty in (parsed_map.get("crop_stock") or {}).items():
                clean_ck = str(c_k)
                if judge_crop_full(
                    clean_ck,
                    crop_owned=int(live_qty),
                    red_bar_full=clean_ck in live_red_full_crops,
                    crop_cap=dynamic_crop_cap,
                ):
                    live_red_full_crops.add(clean_ck)

        async def _try_plant_current_empty_plot_in_place(
            plot_num: int,
            rec: Any,
            cur_open_frame: CapturedFrame,
            cur_parsed: Mapping[str, Any],
        ) -> CapturedFrame | None:
            nonlocal in_place_no_change, in_place_no_change_limit_hit
            nonlocal released_count_pass1, next_plot_candidate, saved_state_pass1
            nonlocal durations_dirty
            if not _has_potential_in_place_target() or ctx.should_preempt():
                return cur_open_frame
            _sync_full_flags_from_parsed(cur_parsed)

            frame_now: CapturedFrame | None = cur_open_frame
            parsed_now: Mapping[str, Any] = cur_parsed
            current_tray_page = 0

            while not in_place_no_change_limit_hit and not ctx.should_preempt():
                single_plan = _build_in_place_single_plot_plan()
                if not single_plan.plant_sequence:
                    break
                crop_name, seed_item = single_plan.plant_sequence[0]
                pre_snapshot = _extract_farm_plant_ocr_snapshot(parsed_now, seed_item)
                bag_x, bag_y, target_page = seed_tray_slot_position(
                    crop_name,
                    unlocked_seeds=unlocked_seeds,
                    layout=FARM_SEED_TRAY_LAYOUT,
                )
                current_tray_page = _swipe_seed_tray_to_page(
                    ctx,
                    current_page=current_tray_page,
                    target_page=target_page,
                    unlocked_seeds=unlocked_seeds,
                )
                plant_settle = _post_click_settle_s(ctx)
                _safe_drag_farm(
                    ctx,
                    bag_x,
                    bag_y,
                    FARM_SELECTED_PLOT_CENTER_PT[0],
                    FARM_SELECTED_PLOT_CENTER_PT[1],
                    label=f"task:farm_plant:{crop_name}:plot_{plot_num}",
                    duration_s=FARM_PLANT_DRAG_DURATION_S,
                    steps=FARM_DRAG_STEPS,
                    settle_s=(
                        min(plant_settle, FARM_POST_DRAG_SETTLE_CAP_S)
                        if plant_settle > 0.0
                        else 0.0
                    ),
                )
                post_frame = capture_frame(ctx)  # type: ignore[arg-type]
                ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
                frame_now = post_frame

                post_is_clean_hud = _is_frame_clean_hud(ctx, post_frame)
                if not post_is_clean_hud and _dismiss_shortage_modal_farm(
                    ctx, post_frame, label="task:farm_plant:shortage_close"
                ):
                    out_of_seed_items.add(seed_item)
                    seed_stock[seed_item] = 0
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
                    live_red_full_crops.add(crop_name)
                    crop_full_flags[crop_name] = True
                    continue

                if ev is None:
                    in_place_no_change += 1
                    if in_place_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                        in_place_no_change_limit_hit = True
                    break

                in_place_no_change = 0
                action_evidences.append(ev)
                _sync_full_flags_from_parsed(post_parsed)
                rec.status = "planted"
                rec.crop_name = crop_name
                if seed_item in seed_stock:
                    seed_stock[seed_item] = max(0, int(seed_stock[seed_item]) - 1)
                if seed_item in fact_seed_stock:
                    fact_seed_stock[seed_item] = max(
                        0, int(fact_seed_stock[seed_item]) - 1
                    )

                # 单块即时落盘与在田生长台账扣减（顺手释放已收割旧记录，避免重复抵扣）
                remove_batch: list[int] = []
                in_prog_patch: dict[str, int] = {crop_name: yield_per_plot}
                if released_count_pass1 < harvested and existing_plots_raw:
                    sorted_existing = sorted(
                        existing_plots_raw.values(),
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
                        persisted_prior_growing[old_crop] = max(
                            0,
                            int(persisted_prior_growing.get(old_crop, 0))
                            - yield_per_plot,
                        )
                        in_prog_patch[old_crop] = (
                            in_prog_patch.get(old_crop, 0) - yield_per_plot
                        )
                    existing_plots_raw.pop(str(old_pidx), None)
                    occupied_indices.discard(old_pidx)
                    released_count_pass1 += 1

                while next_plot_candidate in occupied_indices:
                    next_plot_candidate += 1
                pidx = next_plot_candidate
                occupied_indices.add(pidx)
                ts_ms = live_now_ms(ctx)  # type: ignore[arg-type]
                _post_crop, post_rem_s = _parse_growing_plot_info(
                    str(post_parsed.get("header_text") or "")
                )
                mature_at_ms: int | None = None
                if post_rem_s > 0:
                    mature_at_ms = ts_ms + int(post_rem_s) * 1000
                    observed_crop_durations_s[crop_name] = int(post_rem_s)
                    durations_dirty = True
                    fresh_planted_meta.pop(plot_num, None)
                elif observed_crop_durations_s.get(crop_name, 0) > 0:
                    dur_s = int(observed_crop_durations_s[crop_name])
                    mature_at_ms = ts_ms + dur_s * 1000
                    fresh_planted_meta[plot_num] = (crop_name, ts_ms)
                else:
                    fresh_planted_meta[plot_num] = (crop_name, ts_ms)
                rec.observed_at_ms = ts_ms
                rec.mature_at_ms = mature_at_ms
                rec.remaining_s = (
                    max(0, int((mature_at_ms - ts_ms) // 1000))
                    if mature_at_ms is not None
                    else 0
                )
                plot_payload: dict[str, Any] = {
                    "plotIndex": pidx,
                    "crop": crop_name,
                    "plantedAt": ts_ms,
                }
                if mature_at_ms is not None:
                    plot_payload["matureAt"] = mature_at_ms
                existing_plots_raw[str(pidx)] = plot_payload
                saved_state_pass1 = await _persist_farm_plots(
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
                planted_records_pass1.append(
                    FarmPlantingRecord(
                        plot_index=pidx,
                        crop=crop_name,
                        seed_item=seed_item,
                        planted_at_ms=ts_ms,
                    )
                )
                planted_by_crop_pass1[crop_name] = (
                    planted_by_crop_pass1.get(crop_name, 0) + 1
                )
                if auto_returned:
                    frame_now = None
                break

            return frame_now

        for col in range(FARM_MAX_COLUMNS):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if col == 0:
                state = str(ps.get("plot1_state") or "unknown")
                frame: CapturedFrame | None = ps.get("plot1_frame")
                parsed: dict[str, Any] | None = dict(ps.get("plot1_parsed") or {})
            else:
                state, frame, parsed = _reset_and_enter_column_head(
                    ctx,
                    col=col,
                    label_prefix="task:farm_harvest",
                    read_crop_bar=not crop_bar_fresh,
                    read_seed_tray=(not seed_tray_fresh and seed_tray_attempts < 2),
                )
                if state not in ("mature", "empty", "growing") or frame is None:
                    lattice.mark_locked(col, 0)
                    reached_end = True
                    break

            open_frame: CapturedFrame | None = frame
            for row_in_col in range(FARM_PLOTS_PER_COLUMN):
                raise_if_interrupted(ctx)  # type: ignore[arg-type]
                plot_num = col * FARM_PLOTS_PER_COLUMN + row_in_col + 1
                if row_in_col > 0:
                    state, frame, parsed = _step_sw_to_next_plot(
                        ctx,
                        current_frame=open_frame,
                        label=f"task:farm_harvest:plot_{plot_num}",
                        read_crop_bar=not crop_bar_fresh,
                        read_seed_tray=(not seed_tray_fresh and seed_tray_attempts < 2),
                    )
                    open_frame = frame
                    if state not in ("mature", "empty", "growing") or frame is None:
                        lattice.mark_locked(col, row_in_col)
                        open_frame = None
                        reached_end = True
                        break

                rec = lattice.get_or_create(col, row_in_col)
                if parsed is not None:
                    if parsed.get("crop_stock"):
                        crop_stock.update(parsed["crop_stock"])
                        crop_bar_fresh = True
                    if parsed.get("crop_full_flags"):
                        crop_full_flags.update(parsed["crop_full_flags"])
                    if parsed.get("seed_stock"):
                        seed_stock.update(parsed["seed_stock"])
                    if parsed.get("seed_tray_observed"):
                        seed_tray_fresh = True
                    elif state == "empty" and parsed.get("is_live_plant_prompt"):
                        seed_tray_attempts += 1

                # 检查第 1 块农田时，若左上角已确认全部已解锁作物物理满仓（红条满仓或物理库存 >= 上限），
                # 后续地块既无法收割入仓也无需补种，立即退出巡检，不再继续检查后续农田。
                if (
                    col == 0
                    and row_in_col == 0
                    and _are_all_unlocked_crops_physically_full(
                        crop_stock,
                        crop_full_flags,
                        dynamic_crop_cap=dynamic_crop_cap,
                        unlocked_seeds=unlocked_seeds,
                    )
                ):
                    _sync_full_flags_from_parsed(parsed)
                    if state == "mature":
                        rec.status = "mature_full_blocked"
                        mature_full_blocked_count += 1
                    elif state == "growing" and parsed is not None:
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
                    elif state == "empty":
                        rec.status = "empty"
                    all_crops_full_early_stop = True
                    reached_end = True
                    break

                if state == "mature" and frame is not None and parsed is not None:
                    if farm_cfg.harvest_enabled:
                        pre_crop_total = sum(
                            dict(parsed.get("crop_stock") or crop_stock).values()
                        )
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
                        if auto_returned:
                            harvested += 1
                            harvested_this_plot = True
                            crop_bar_fresh = False
                            rec.status = "empty"
                            open_frame = None
                            action_evidences.append(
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
                            open_frame = post_frame
                            post_parsed = _read_farm_panel_ocr(
                                ctx,
                                post_frame,
                                read_crop_bar=True,
                                read_seed_tray=(
                                    not seed_tray_fresh and seed_tray_attempts < 2
                                ),
                            )
                            post_parsed_for_plant = post_parsed
                            if post_parsed.get("crop_stock"):
                                crop_stock.update(post_parsed["crop_stock"])
                                crop_bar_fresh = True
                            if post_parsed.get("seed_tray_observed"):
                                seed_tray_fresh = True
                            elif post_parsed.get("is_live_plant_prompt"):
                                seed_tray_attempts += 1
                            if post_parsed.get("seed_stock"):
                                seed_stock.update(post_parsed["seed_stock"])
                            _observe_live_stocks_to_ledger(
                                ctx,
                                post_parsed.get("crop_stock"),
                                post_parsed.get("seed_stock"),
                            )
                            if post_parsed.get("crop_full_flags"):
                                crop_full_flags.update(post_parsed["crop_full_flags"])
                            post_crop_total = sum(
                                dict(post_parsed.get("crop_stock") or {}).values()
                            )
                            crop_delta = max(0, post_crop_total - pre_crop_total)
                            still_harvest = bool(
                                post_parsed.get("is_live_harvest_prompt")
                            )
                            if crop_delta > 0 or not still_harvest:
                                harvested += 1
                                harvested_this_plot = True
                                rec.status = "empty"
                                action_evidences.append(
                                    ActionEvidence(
                                        kind="farm_harvest_single_plot",
                                        summary=f"农田单块收割完成（#{plot_num}号田，作物+{crop_delta}）",
                                        before=pre_crop_total,
                                        after=post_crop_total,
                                        delta=max(1, crop_delta),
                                        frame_id=post_frame.frame_id,
                                    )
                                )
                            elif _has_crop_cap_toast(
                                ctx, post_frame
                            ) or _any_crop_full_blocking_harvest(
                                crop_stock,
                                crop_full_flags,
                                farm_plots,
                                dynamic_crop_cap,
                            ):
                                rec.status = "mature_full_blocked"
                                mature_full_blocked_count += 1
                            else:
                                rec.status = "mature_full_blocked"
                                no_change_attempts += 1

                        # 方案 A 单趟随收随种：刚收割变空且镜头仍居中于该块 (447, 875)，直接原地补种
                        if (
                            harvested_this_plot
                            and _has_potential_in_place_target()
                            and not ctx.should_preempt()
                        ):
                            if open_frame is not None and _is_acceptable_replant_panel(
                                post_parsed_for_plant
                            ):
                                open_frame = (
                                    await _try_plant_current_empty_plot_in_place(
                                        plot_num, rec, open_frame, post_parsed_for_plant
                                    )
                                )
                            elif open_frame is None:
                                pre_plan = _build_in_place_single_plot_plan()
                                need_reopen = bool(pre_plan.plant_sequence) or (
                                    not seed_tray_fresh
                                    and seed_tray_attempts < 2
                                    and not pre_plan.all_targets_full
                                    and not fact_seed_stock
                                )
                                if need_reopen:
                                    reopen_settle = _post_click_settle_s(ctx)
                                    _safe_click_farm(
                                        ctx,
                                        FARM_SELECTED_PLOT_CENTER_PT[0],
                                        FARM_SELECTED_PLOT_CENTER_PT[1],
                                        label=f"task:farm_harvest:reopen_for_plant:plot_{plot_num}",
                                        settle_s=(
                                            min(reopen_settle, 0.14)
                                            if reopen_settle > 0.0
                                            else 0.0
                                        ),
                                    )
                                    reopen_frame = capture_frame(ctx)  # type: ignore[arg-type]
                                    ctx.set_module_output(
                                        _FARM_LAST_FRAME_KEY, reopen_frame
                                    )
                                    reopen_st, reopen_frame, reopen_parsed = (
                                        _inspect_clicked_farm_frame(
                                            ctx,
                                            reopen_frame,
                                            read_crop_bar=not crop_bar_fresh,
                                            read_seed_tray=(
                                                not seed_tray_fresh
                                                and seed_tray_attempts < 2
                                            ),
                                        )
                                    )
                                    if reopen_parsed is not None:
                                        if reopen_parsed.get("crop_stock"):
                                            crop_stock.update(
                                                reopen_parsed["crop_stock"]
                                            )
                                            crop_bar_fresh = True
                                        if reopen_parsed.get("crop_full_flags"):
                                            crop_full_flags.update(
                                                reopen_parsed["crop_full_flags"]
                                            )
                                        if reopen_parsed.get("seed_stock"):
                                            seed_stock.update(
                                                reopen_parsed["seed_stock"]
                                            )
                                        if reopen_parsed.get("seed_tray_observed"):
                                            seed_tray_fresh = True
                                        elif reopen_st == "empty" and reopen_parsed.get(
                                            "is_live_plant_prompt"
                                        ):
                                            seed_tray_attempts += 1
                                    if (
                                        reopen_st == "empty"
                                        and reopen_frame is not None
                                        and reopen_parsed is not None
                                    ):
                                        open_frame = await _try_plant_current_empty_plot_in_place(
                                            plot_num, rec, reopen_frame, reopen_parsed
                                        )
                                    elif (
                                        reopen_st in ("mature", "growing")
                                        and reopen_frame is not None
                                    ):
                                        open_frame = reopen_frame
                                    else:
                                        open_frame = None
                elif state == "growing" and parsed is not None:
                    crop_name, rem_s = _parse_growing_plot_info(
                        str(parsed.get("header_text") or "")
                    )
                    obs_ms = live_now_ms(ctx)  # type: ignore[arg-type]
                    rec.status = "growing"
                    if crop_name:
                        rec.crop_name = crop_name
                    rec.remaining_s = rem_s
                    rec.observed_at_ms = obs_ms
                    if rem_s > 0:
                        rec.mature_at_ms = obs_ms + int(rem_s) * 1000
                        prior_fresh = fresh_planted_meta.pop(plot_num, None)
                        if prior_fresh is not None:
                            p_crop, p_ts = prior_fresh
                            if (not crop_name or crop_name == p_crop) and (
                                0 <= obs_ms - int(p_ts) <= 86_400_000
                            ):
                                learned_s = int(
                                    round((obs_ms - int(p_ts)) / 1000.0)
                                ) + int(rem_s)
                                if learned_s > 0:
                                    observed_crop_durations_s[p_crop] = learned_s
                                    durations_dirty = True
                    else:
                        rec.mature_at_ms = None
                elif state == "empty":
                    rec.status = "empty"
                    if (
                        open_frame is not None
                        and parsed is not None
                        and _has_potential_in_place_target()
                        and not ctx.should_preempt()
                    ):
                        open_frame = await _try_plant_current_empty_plot_in_place(
                            plot_num, rec, open_frame, parsed
                        )

                if ctx.should_preempt():
                    preempted_mid_harvest = True
                    break

            if open_frame is not None:
                _close_farm_if_not_clean_hud(
                    ctx, open_frame, label=f"task:farm_harvest:col{col}_close"
                )
                ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
            if reached_end or preempted_mid_harvest:
                break

        # 邻格步进已将镜头移至最后巡检的田块，清除装备厂锚点标记以防后续选种厂直达跳过复位
        _invalidate_farm_camera_state(ctx)

        if durations_dirty:
            await _persist_observed_crop_durations_s(ctx, observed_crop_durations_s)
        ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, fresh_planted_meta)

        observed_growing_yield = lattice.growing_yield_by_crop(yield_per_plot)
        for c_k in (
            set(persisted_prior_growing.keys())
            | set(observed_growing_yield.keys())
            | set(planted_by_crop_pass1.keys())
        ):
            growing_yield[c_k] = (
                max(
                    int(persisted_prior_growing.get(c_k, 0)),
                    int(observed_growing_yield.get(c_k, 0)),
                )
                + int(planted_by_crop_pass1.get(c_k, 0)) * yield_per_plot
            )

        planted_count_pass1 = len(planted_records_pass1)
        total_empty_after = len(lattice.empty_plots())
        pre_harvest_empty = max(0, total_empty_after + planted_count_pass1 - harvested)
        locked_plots_skipped = 1 if lattice.locked_plot_num is not None else 0
        seed_tray_observed = bool(seed_stock)

        unlocked_now = lattice.unlocked_plots()
        next_mature_at_ms = lattice.earliest_mature_at_ms()
        all_plots_known_growing = bool(
            unlocked_now
            and not preempted_mid_harvest
            and not all_crops_full_early_stop
            and total_empty_after == 0
            and mature_full_blocked_count == 0
            and next_mature_at_ms is not None
            and all(
                p.status in ("growing", "planted")
                and p.mature_at_ms is not None
                and int(p.mature_at_ms) > 0
                for p in unlocked_now
            )
        )
        # 仅独立调用 FarmHarvestTask（非外层原子任务）且未中途抢占时直接落盘 nextMatureAt；
        # 常规原子 `island.farm:replant` 统一延后至 `withdraw + exit_gate` 通过后的 `daily_commit_fn` 原子提交，
        # 避免抢占或退场失败提前写入未来冷却导致误入 WAITING_SCHEDULE。
        if (
            not preempted_mid_harvest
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
                "crop_stock": dict(crop_stock),
                "crop_full_flags": dict(crop_full_flags),
                "seed_stock": dict(seed_stock),
                "growing_yield": dict(growing_yield),
                "farm_lattice": lattice,
            },
        )

        snap = FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=pre_harvest_empty,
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
                producer_task_id=str(
                    getattr(ctx, "current_task_id", "") or self.descriptor.task_id
                ),
                observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                day_key=ctx.day_key,
                epoch=ctx.epoch,
                meta={
                    "emptyPlots": pre_harvest_empty,
                    "harvestedPlots": harvested,
                    "plantedInPlacePlots": planted_count_pass1,
                    "availableEmpty": total_empty_after,
                    "discoveredUnlockedPlots": len(lattice.unlocked_plots()),
                    "growingPlots": len(lattice.growing_plots()),
                    "fullCrops": sorted(k for k, v in crop_full_flags.items() if v),
                    "lockedPlotsSkipped": locked_plots_skipped,
                    "seedTrayObserved": seed_tray_observed,
                    "allCropsFullEarlyStop": all_crops_full_early_stop,
                },
            )

        persisted_plots_map = dict(
            saved_state_pass1.get("farmPlots") or existing_plots_raw
        )
        ctx.set_module_output("island.farm:harvest", snap)
        ctx.set_module_output(
            FARM_WAVE_STATE_KEY,
            {
                "remaining_empty": total_empty_after,
                "initial_available_empty": total_empty_after + planted_count_pass1,
                "harvest_released": bool(harvested <= released_count_pass1),
                "harvest_released_count": released_count_pass1,
                "replant_runs": 0,
                "growing_applied": True,
                "harvest_ref": id(snap),
                "farm_lattice": lattice,
                "seed_tray_observed": seed_tray_observed,
                "seed_tray_probed_in_pass1": bool(seed_tray_attempts > 0),
                "pass1_planted_records": tuple(planted_records_pass1),
                "pass1_planted_by_crop": dict(planted_by_crop_pass1),
                "pass1_full_crops": tuple(
                    sorted(
                        {k for k, v in crop_full_flags.items() if v}
                        | live_red_full_crops
                    )
                ),
                "pass1_dynamic_crop_cap": dynamic_crop_cap,
                "pass1_persisted_farm_plots": persisted_plots_map,
                "next_mature_at_ms": next_mature_at_ms,
                "all_plots_known_growing": all_plots_known_growing,
                "all_crops_full_early_stop": all_crops_full_early_stop,
            },
        )
        if planted_records_pass1:
            ctx.set_module_output(
                "island.farm:replant",
                FarmReplantResult(
                    enabled=True,
                    plant_mode=farm_cfg.plant_mode,
                    available_empty_plots=total_empty_after + planted_count_pass1,
                    planted_records=tuple(planted_records_pass1),
                    planted_by_crop=dict(planted_by_crop_pass1),
                    persisted_farm_plots=persisted_plots_map,
                    replant_strategy="single_pass_in_place",
                    seed_factory_mode=(
                        "reuse_fresh_fact"
                        if fresh_factory_fact is not None
                        else "disabled"
                    ),
                    dynamic_crop_cap=dynamic_crop_cap,
                    full_crops=tuple(
                        sorted(
                            {k for k, v in crop_full_flags.items() if v}
                            | live_red_full_crops
                        )
                    ),
                ),
            )
        else:
            ctx.set_module_output("island.farm:replant", None)
        ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)

        if ctx.ledger is not None:
            merged_stock = dict(ctx.ledger.stock)
            merged_stock.update(crop_stock)
            if seed_stock:
                merged_stock.update(seed_stock)
            merged_in_prog = dict(ctx.ledger.in_progress)
            ctx.ledger.set_inventory_snapshot(
                stock=merged_stock,
                in_progress=merged_in_prog,
            )

        made_progress_pass1 = harvested > 0 or planted_count_pass1 > 0
        verified_noop = False
        verified_noop_reason = ""
        if not made_progress_pass1:
            if all_crops_full_early_stop:
                verified_noop = True
                verified_noop_reason = (
                    "检查第1块农田时确认全部已解锁农作物均已满仓，停止巡检后续农田"
                )
            elif not farm_cfg.harvest_enabled:
                verified_noop = True
                verified_noop_reason = "农田自动收割开关未开启"
            elif mature_full_blocked_count > 0:
                verified_noop = True
                verified_noop_reason = "农作物满仓导致熟田暂无法收割入仓，静默跳过"
            else:
                verified_noop = True
                verified_noop_reason = "农田当前无成熟地块需收割"

        if harvested > 0 and planted_count_pass1 > 0:
            event: TaskEventContribution | None = TaskEventContribution(
                module="农田",
                status="success",
                title="农田单趟收割并补种完成",
                desc=f"农田收割 {harvested} 块，原地补种 {planted_count_pass1} 块",
                meta={
                    "harvestedPlots": harvested,
                    "plantedPlots": planted_count_pass1,
                    "plantedByCrop": dict(planted_by_crop_pass1),
                },
            )
        elif planted_count_pass1 > 0:
            event = TaskEventContribution(
                module="农田",
                status="success",
                title="农田单趟原地补种完成",
                desc=f"农田原地补种 {planted_count_pass1} 块",
                meta={
                    "plantedPlots": planted_count_pass1,
                    "plantedByCrop": dict(planted_by_crop_pass1),
                },
            )
        elif harvested > 0:
            event = TaskEventContribution(
                module="农田",
                status="success",
                title="农田成熟收割完成",
                desc=f"农田收割 {harvested} 块",
                meta={"harvestedPlots": harvested},
            )
        else:
            event = None

        if preempted_mid_harvest:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress_pass1,
                action_evidences=action_evidences,
                resume_context={
                    "harvested_plots": harvested,
                    "planted_plots": planted_count_pass1,
                },
                event=event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress_pass1,
            action_evidences=action_evidences,
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            no_change_attempts=no_change_attempts,
            unmet_goal_without_progress=False,
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        if isinstance(session, Mapping) and session.get("skip_gate_hit"):
            return
        _ = reason
        _withdraw_farm_panel_common(
            ctx,
            shortage_label="task:farm:recover_shortage",
            close_label="task:close_farm",
        )


def _merge_farm_phase_events(
    harvest_ev: TaskEventContribution | None,
    replant_ev: TaskEventContribution | None,
) -> TaskEventContribution | None:
    """合并单次原子农田循环中收割与补种两阶段的用户可见事件（避免同轮拆成两条碎片事件）。"""
    if harvest_ev is None:
        return replant_ev
    if replant_ev is None:
        return harvest_ev
    h_meta = dict(harvest_ev.meta or {})
    r_meta = dict(replant_ev.meta or {})
    h_cnt = int(h_meta.get("harvestedPlots") or 0)
    p_cnt = int(h_meta.get("plantedPlots") or 0) + int(r_meta.get("plantedPlots") or 0)
    merged_by_crop: dict[str, int] = {}
    for src in (h_meta.get("plantedByCrop"), r_meta.get("plantedByCrop")):
        if isinstance(src, Mapping):
            for k, v in src.items():
                merged_by_crop[str(k)] = merged_by_crop.get(str(k), 0) + int(v or 0)
    merged_meta = {**h_meta, **r_meta}
    if h_cnt > 0:
        merged_meta["harvestedPlots"] = h_cnt
    if p_cnt > 0:
        merged_meta["plantedPlots"] = p_cnt
    if merged_by_crop:
        merged_meta["plantedByCrop"] = merged_by_crop
    if h_cnt > 0 and p_cnt > 0:
        return TaskEventContribution(
            module="农田",
            status="success",
            title="农田收割并补种完成",
            desc=f"农田收割 {h_cnt} 块，补种 {p_cnt} 块",
            meta=merged_meta,
        )
    return replant_ev


class FarmReplantTask(BaseAutonomousTask):
    """农田 P3 原子收割与三模式精准混种/同种全扫持久化独立循环任务单元（`island.farm:replant`，与选种厂解耦）。

    控制台「自动收割（`island.farm.harvest`）」与「开启种植（`island.farm.plantingEnabled`）」双开关保持联动，
    本任务在单次独立循环内顺序完成收割建账与补种收敛，并通过持久化冷却自驱动唤醒。
    """

    descriptor: TaskDescriptor = _FARM_REPLANT_DESCRIPTOR

    def __init__(self) -> None:
        self._harvest_phase = FarmHarvestTask()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        farm_cfg = _resolve_farm_cfg(view)
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        if not (farm_cfg.harvest_enabled and farm_cfg.planting_enabled):
            return TaskEligibility.disabled("网页配置农田自动收割与开启种植开关未开启")
        stored_wake_ms, wake_tag = resolve_stored_farm_wake_at_ms(
            view.runtime_state,
            now_ms=view.now_ms,
            farm_cfg=farm_cfg,
        )
        if stored_wake_ms is not None and stored_wake_ms > view.now_ms:
            return TaskEligibility.waiting_schedule(
                stored_wake_ms,
                reason=_format_farm_wait_summary(stored_wake_ms, wake_tag),
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed("island.farm", self.descriptor.task_id):
            return None
        if view.is_building_degraded("农田"):
            return None
        if not is_farm_linked_cycle_enabled(view.desired_config):
            return None

        now_i = int(view.now_ms)
        rt_map = view.runtime_state if isinstance(view.runtime_state, Mapping) else None

        if view.independent_module_loops:
            farm_proj: Any = None
            if view.projection is not None:
                farm_proj = getattr(view.projection, "farm", None)
            elif isinstance(view.desired_config, Mapping):
                farm_proj = project_scheduling_config(view.desired_config).farm
            stored_wake, stored_tag = resolve_stored_farm_wake_at_ms(
                rt_map,
                now_ms=now_i,
                farm_cfg=farm_proj,
            )
            if stored_tag == "cfg_changed":
                return None

            indep_candidates: list[tuple[int, str]] = []
            if stored_wake is not None and stored_wake > now_i:
                indep_candidates.append((int(stored_wake), stored_tag or "farm_shortest"))

            mature_ms = resolve_earliest_farm_mature_ms(
                view,
                runtime_state=rt_map,
                now_ms=now_i,
            )
            mature_wake = compute_farm_wakeup_at_ms(mature_ms)
            if mature_wake is not None and mature_wake > now_i:
                max_wait_ms = now_i + int(
                    round(DEFAULT_FARM_MAX_SINGLE_CHECK_WAIT_S * 1000.0)
                )
                indep_candidates.append((min(int(mature_wake), max_wait_ms), "farm_shortest"))

            if not indep_candidates:
                return None
            wake_ts, wake_src = min(indep_candidates, key=lambda item: item[0])
            return WakeupCandidate(
                wake_at_ms=wake_ts,
                source=wake_src,
                reason="农田持久化独立循环下次唤醒",
                module_id="island.farm",
                task_id=self.descriptor.task_id,
            )

        policy = view.cycle_loop_policy
        is_shortest_mode = bool(
            policy is not None and policy.use_shortest_production_wakeup
        )
        mature_ms = resolve_earliest_farm_mature_ms(
            view,
            runtime_state=rt_map,
            now_ms=now_i,
        )
        if (
            is_shortest_mode
            and mature_ms is None
            and view.farm_stage_completed_at_ms is not None
        ):
            mature_ms = resolve_earliest_farm_mature_ms(
                view,
                runtime_state=rt_map,
                now_ms=int(view.farm_stage_completed_at_ms),
            )
        farm_target_ms = compute_farm_wakeup_at_ms(mature_ms)
        if farm_target_ms is None:
            return None
        if farm_target_ms > now_i:
            return WakeupCandidate(
                wake_at_ms=int(farm_target_ms),
                source="farm_shortest",
                reason="农田第1波作物成熟延迟唤醒",
                module_id="island.farm",
                task_id=self.descriptor.task_id,
            )
        if (
            is_shortest_mode
            and view.farm_stage_completed_at_ms is not None
            and farm_target_ms > int(view.farm_stage_completed_at_ms)
        ):
            return WakeupCandidate(
                wake_at_ms=now_i,
                source="farm_due_now",
                reason="农田阶段结束后作物已到期，立即唤醒",
                module_id="island.farm",
                task_id=self.descriptor.task_id,
                allow_immediate=True,
            )
        return None

    async def _prepare_replant_plan(
        self,
        ctx: TaskExecutionContext,
        *,
        fresh_factory_fact: Mapping[str, Any] | None = None,
        seed_factory_mode: str = "disabled",
        live_tray_seed_stock: Mapping[str, int] | None = None,
        live_crop_full_flags: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        proj = _resolve_projection_farm(ctx)
        farm_cfg = proj.farm
        stage1_farm = _resolve_farm_plots_fact(ctx, farm_cfg)
        yield_per_plot = max(
            1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )

        # 解析动态种子库存上限与已解锁种子清单（同波次工厂前置事实 / 账本缓存 / 默认值）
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
                            released_in_progress_deltas.get(old_crop, 0)
                            - yield_per_plot
                        )
                    existing_plots_raw.pop(str(pidx), None)
            else:
                wave_state["harvest_released"] = True

        # ADR-0027：废除数字库存预留，直接以物理总库存作为播种与抵扣口径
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

        # 在田生长抵扣：优先合并同波次实测发现的在田生长块数与本地持久化台账（冷启动不再漏扣）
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
                growing_yield[c_name] = max(
                    int(growing_yield.get(c_name, 0)), int(obs_qty)
                )
        for c_name, snap_qty in (
            stage1_farm.growing_crop_yield_from_ledger or {}
        ).items():
            growing_yield[c_name] = max(
                int(growing_yield.get(c_name, 0)), int(snap_qty)
            )

        # 直接消费 ModuleDemandTable：在农田内部按配方表合并直接农作物需求与成品上游农作物需求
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

    async def _enter_replant_phase(
        self,
        ctx: TaskExecutionContext,
    ) -> EntryVerificationResult:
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
            return EntryVerificationResult.failed(
                "农田建筑已局部降级", target_name="农田"
            )

        # 农田与选种厂彻底解耦：仅零点击复用同波次新鲜工厂快照（若存在），绝不跨界进出选种厂
        fresh_factory_fact = _resolve_fresh_factory_seed_fact(ctx)
        seed_factory_mode = (
            "reuse_fresh_fact" if fresh_factory_fact is not None else "disabled"
        )

        plan_ctx = await self._prepare_replant_plan(
            ctx,
            fresh_factory_fact=fresh_factory_fact,
            seed_factory_mode=seed_factory_mode,
        )

        # 防误短路补探（ADR-0017）：有空地 + 仍有未满仓/未达标作物 + 初步计划为空 + 本波次尚未读过空地 3×6 托盘时，
        # 点开首块空地实读托盘回写账本并重算；若重算可种则保持该空地打开原地开种，零多余点击。
        preopened_empty_plot: PreopenedEmptyPlot | None = None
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
                fresh_factory_fact is not None
                and bool(fresh_factory_fact.get("seed_stock"))
            )
            and not bool(stage1_farm.seed_tray_observed)
            and not bool(stage1_farm.seed_stock)
            and is_live_lattice_walk_supported(ctx)
        )
        if needs_live_tray_probe:
            wave_state_cur["seed_tray_observed"] = True
            prior_lat_probe = wave_state_cur.get("farm_lattice")
            probed = await probe_first_empty_plot_seed_tray(
                ctx,
                prior_lattice=(
                    prior_lat_probe
                    if isinstance(prior_lat_probe, FarmLatticeState)
                    else None
                ),
                enter_col_head=_reset_and_enter_column_head,
                step_sw=_step_sw_to_next_plot,
                close_panel=_close_farm_if_not_clean_hud,
                clear_last_frame=lambda: ctx.set_module_output(
                    _FARM_LAST_FRAME_KEY, None
                ),
                invalidate_camera=lambda: _invalidate_farm_camera_state(ctx),
            )
            if probed is not None:
                p_seeds = dict(probed.parsed.get("seed_stock") or {})
                p_full = dict(probed.parsed.get("crop_full_flags") or {})
                _observe_live_stocks_to_ledger(ctx, p_seeds)
                plan_ctx = await self._prepare_replant_plan(
                    ctx,
                    fresh_factory_fact=fresh_factory_fact,
                    seed_factory_mode=seed_factory_mode,
                    live_tray_seed_stock=p_seeds,
                    live_crop_full_flags=p_full,
                )
                if plan_ctx["plant_plan"]:
                    preopened_empty_plot = probed
                else:
                    _close_farm_if_not_clean_hud(
                        ctx, probed.frame, label="task:farm_replant_probe:close"
                    )
                    _invalidate_farm_camera_state(ctx)
                    ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)

        if plan_ctx["available_empty"] <= 0 or not plan_ctx["plant_plan"]:
            ctx.set_module_output(_FARM_LAST_FRAME_KEY, None)
            return EntryVerificationResult.ok(
                target_name="农田",
                ocr_summary="farm_replant_short_circuit",
                panel_session={"short_circuit": True, **plan_ctx},
            )

        # 实机主协议（ADR-0017）：零拖动 1 号田锚定 + HUD 复位换排 + 邻格步进精准补种
        if is_live_lattice_walk_supported(ctx):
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

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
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

        if ctx.degradation.is_building_degraded("农田"):
            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            ctx.set_module_output("island.farm:replant", res)
            return EntryVerificationResult.failed(
                "农田建筑已局部降级", target_name="农田"
            )

        # 若同波次已由测试/上游显式注入新鲜 FACT_FARM_PLOTS（非手动直启），直接复用快照进入补种阶段；
        # 常规运行时本任务是 FACT_FARM_PLOTS 唯一提供者，始终从 Phase 1 收割建账起步完成原子闭环。
        now_ms = live_now_ms(ctx)  # type: ignore[arg-type]
        if (
            not getattr(ctx, "is_manual_trigger", False)
            and ctx.fact_store is not None
            and ctx.fact_store.is_fresh(
                FACT_FARM_PLOTS, now_ms=now_ms, day_key=ctx.day_key
            )
            and isinstance(
                ctx.fact_store.get_value(FACT_FARM_PLOTS), FarmHarvestSnapshot
            )
        ):
            r_entry = await self._enter_replant_phase(ctx)
            if not r_entry.verified:
                return r_entry
            ps = (
                dict(r_entry.panel_session)
                if isinstance(r_entry.panel_session, Mapping)
                else {}
            )
            ps["_atomic_mode"] = "replant_only"
            return EntryVerificationResult.ok(
                target_name=r_entry.target_name,
                ocr_summary=r_entry.ocr_summary,
                frame_id=r_entry.frame_id,
                panel_session=ps,
            )

        h_entry = await self._harvest_phase.enter(ctx)
        if not h_entry.verified:
            return h_entry
        h_ps = (
            h_entry.panel_session if isinstance(h_entry.panel_session, Mapping) else {}
        )
        return EntryVerificationResult.ok(
            target_name=h_entry.target_name,
            ocr_summary=h_entry.ocr_summary,
            frame_id=h_entry.frame_id,
            panel_session={
                "_atomic_mode": "atomic_harvest_replant",
                "harvest_entry": h_entry,
                "skip_gate_hit": bool(h_ps.get("skip_gate_hit")),
            },
        )

    def _build_waiting_schedule_draft(
        self,
        ctx: TaskExecutionContext,
        *,
        farm_cfg: Any,
        claimed_made_progress: bool,
        action_evidences: Sequence[ActionEvidence],
        verified_noop: bool,
        verified_noop_reason: str,
        event: TaskEventContribution | None,
        explicit_mature_ms: int | None = None,
        skip_stale_runtime_mature: bool = False,
        has_planted_crops: bool = False,
    ) -> TaskExecutionDraft:
        end_ms = live_now_ms(ctx)  # type: ignore[arg-type]
        if explicit_mature_ms is not None and int(explicit_mature_ms) > 0:
            earliest_mature_ms: int | None = int(explicit_mature_ms)
        elif skip_stale_runtime_mature:
            earliest_mature_ms = None
        else:
            earliest_mature_ms = resolve_earliest_farm_mature_ms(
                ctx,  # type: ignore[arg-type]
                runtime_state=ctx.runtime_state
                if isinstance(ctx.runtime_state, Mapping)
                else None,
                now_ms=end_ms,
            )
        wake_at_ms, wake_tag = compute_farm_independent_wake_at_ms(
            now_ms=end_ms,
            earliest_farm_ms=earliest_mature_ms,
        )
        effective_has_crops = bool(has_planted_crops)
        if not effective_has_crops:
            replant_out = ctx.get_module_output("island.farm:replant")
            if isinstance(replant_out, FarmReplantResult) and (
                replant_out.planted_records or replant_out.persisted_farm_plots
            ):
                effective_has_crops = True
        wait_summary = _format_farm_wait_summary(
            wake_at_ms,
            wake_tag,
            has_planted_crops=effective_has_crops,
        )
        persisted_mature_ms = (
            earliest_mature_ms if wake_tag == "farm_shortest" else None
        )
        cfg_sig = _compute_farm_cfg_sig(farm_cfg)

        async def _commit_farm_cooldowns() -> None:
            await _persist_farm_cooldowns(
                ctx,
                next_mature_at_ms=persisted_mature_ms,
                next_wake_at_ms=wake_at_ms,
                cfg_sig=cfg_sig,
            )

        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=wake_at_ms,
            persistent=True,
            wait_summary=wait_summary,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            event=event,
            daily_commit_fn=_commit_farm_cooldowns,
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
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        atomic_mode = str(ps.get("_atomic_mode") or "replant_only")

        if atomic_mode == "replant_only":
            r_draft = await self._execute_replant_phase(ctx, entry=entry)
            if r_draft.status is TaskOutcomeStatus.PREEMPTED:
                return r_draft
            if r_draft.no_change_limit_hit and not r_draft.claimed_made_progress:
                return r_draft
            return self._build_waiting_schedule_draft(
                ctx,
                farm_cfg=farm_cfg,
                claimed_made_progress=r_draft.claimed_made_progress,
                action_evidences=r_draft.action_evidences,
                verified_noop=r_draft.verified_noop,
                verified_noop_reason=r_draft.verified_noop_reason,
                event=r_draft.event,
            )

        # 原子模式：先执行 Phase 1 收割建账（实机含单趟随收随种 / 0 点击跳过），再执行 Phase 2 补种收敛
        h_entry: EntryVerificationResult = ps["harvest_entry"]
        h_ps = (
            h_entry.panel_session if isinstance(h_entry.panel_session, Mapping) else {}
        )
        h_draft = await self._harvest_phase.execute(ctx, entry=h_entry)

        if ps.get("skip_gate_hit"):
            skip_gate = (
                h_ps.get("skip_gate")
                if isinstance(h_ps.get("skip_gate"), Mapping)
                else {}
            )
            raw_next_m = skip_gate.get("next_mature_at_ms")
            explicit_m = (
                int(raw_next_m)
                if (
                    raw_next_m is not None
                    and not isinstance(raw_next_m, bool)
                    and int(raw_next_m) > 0
                )
                else None
            )
            return self._build_waiting_schedule_draft(
                ctx,
                farm_cfg=farm_cfg,
                claimed_made_progress=False,
                action_evidences=(),
                verified_noop=True,
                verified_noop_reason=h_draft.verified_noop_reason,
                event=None,
                explicit_mature_ms=explicit_m,
            )

        if h_draft.status is TaskOutcomeStatus.PREEMPTED:
            return h_draft

        # 非晶格旧面板收割后若仍停留农田界面，先干净退回主界面再由补种阶段决定是否进场，保证单任务内语义等价
        if not h_ps.get("lattice_walk"):
            await self._harvest_phase.withdraw(
                ctx,
                reason=WithdrawReason.COMPLETED,
                session=h_ps,
            )

        r_entry = await self._enter_replant_phase(ctx)
        if not r_entry.verified:
            if h_draft.claimed_made_progress:
                return self._build_waiting_schedule_draft(
                    ctx,
                    farm_cfg=farm_cfg,
                    claimed_made_progress=True,
                    action_evidences=h_draft.action_evidences,
                    verified_noop=False,
                    verified_noop_reason="",
                    event=h_draft.event,
                )
            return TaskExecutionDraft.degraded(
                r_entry.reason or "农田补种进场正交验真失败",
                claimed_made_progress=False,
                action_evidences=h_draft.action_evidences,
                event=h_draft.event,
            )

        r_draft = await self._execute_replant_phase(ctx, entry=r_entry)
        combined_evidences = (*h_draft.action_evidences, *r_draft.action_evidences)
        combined_progress = bool(
            h_draft.claimed_made_progress or r_draft.claimed_made_progress
        )
        combined_event = _merge_farm_phase_events(h_draft.event, r_draft.event)

        if r_draft.status is TaskOutcomeStatus.PREEMPTED:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=combined_progress,
                action_evidences=combined_evidences,
                resume_context=dict(r_draft.resume_context),
                event=combined_event,
            )

        if r_draft.no_change_limit_hit and not combined_progress:
            return r_draft

        # 若本轮完整走查了晶格且确认全田均无在田作物，明确避免回落到上一波次遗留的旧 nextMatureAt
        wave_state_now = ctx.get_module_output(FARM_WAVE_STATE_KEY)
        explicit_mature_ms: int | None = None
        skip_stale_mature = False
        if isinstance(wave_state_now, Mapping):
            lat_now = wave_state_now.get("farm_lattice")
            if isinstance(lat_now, FarmLatticeState):
                lat_m = lat_now.earliest_mature_at_ms()
                if lat_m is not None and lat_m > 0:
                    explicit_mature_ms = int(lat_m)
                else:
                    skip_stale_mature = True
            elif wave_state_now.get("next_mature_at_ms"):
                raw_wm = wave_state_now.get("next_mature_at_ms")
                if not isinstance(raw_wm, bool) and int(raw_wm) > 0:
                    explicit_mature_ms = int(raw_wm)

        combined_noop_reason = ""
        if not combined_progress:
            combined_noop_reason = (
                r_draft.verified_noop_reason or h_draft.verified_noop_reason
            )

        return self._build_waiting_schedule_draft(
            ctx,
            farm_cfg=farm_cfg,
            claimed_made_progress=combined_progress,
            action_evidences=combined_evidences,
            verified_noop=not combined_progress,
            verified_noop_reason=combined_noop_reason,
            event=combined_event,
            explicit_mature_ms=explicit_mature_ms,
            skip_stale_runtime_mature=skip_stale_mature,
        )

    async def _execute_replant_phase(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
    ) -> TaskExecutionDraft:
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
        all_targets_full = (
            bool(replant_plan.all_targets_full) if replant_plan else False
        )

        action_evidences: list[ActionEvidence] = []

        # 短路路径 1：无空地（含方案 A 首趟已原地种完全部空地，或实机探查全部田块均在生长中）
        if available_empty <= 0 or all_plots_occupied:
            _sync_farm_seed_demands_to_table(
                ctx,
                task_id=self.descriptor.task_id,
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
                planted_by_crop=pass1_planted_by_crop,
                skipped_reason=(
                    "planted_in_single_pass"
                    if pass1_planted_records
                    else (
                        "all_plots_occupied" if all_plots_occupied else "no_empty_plots"
                    )
                ),
                persisted_farm_plots=existing_plots_raw,
                replant_strategy=(
                    "single_pass_in_place" if pass1_planted_records else "short_circuit"
                ),
                seed_factory_mode=seed_factory_mode,
                dynamic_crop_cap=dynamic_crop_cap,
                full_crops=tuple(sorted(full_crops_set)),
                missing_seeds={},
            )
            if (
                ctx.get_module_output("island.farm:replant") is None
                or pass1_planted_records
            ):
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

        # 短路路径 2：有空地但当前无立即可种计划（全部满仓 / 无外部需求 / 缺作物种子）
        if not plant_plan:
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

            # ADR-0027：农田缺作物种子彻底去阻塞化，将所需种子总需量覆盖写入模块需求表独立 `farm` 行
            # （默认排在 `factory` 之前供选种厂按表优先制种），不再发旧资源请求或返回 waiting_resource，
            # 正常按农田自身独立循环结束本轮。
            recorded_seed_demands = _sync_farm_seed_demands_to_table(
                ctx,
                task_id=self.descriptor.task_id,
                missing_seeds=missing_seeds,
                remaining_empty=available_empty,
                use_seed_factory_on_shortage=farm_cfg.use_seed_factory_on_shortage,
                full_crops=full_crops_set,
            )

            if all_targets_full:
                skip_tag = "all_crops_full"
            elif recorded_seed_demands:
                skip_tag = "seed_demand_recorded"
            elif idle_missing_seeds and not rigid_missing_seeds:
                skip_tag = "idle_seed_shortage_deferred_to_tier2"
            else:
                skip_tag = "no_seed_or_demand_to_plant"
            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=available_empty,
                skipped_reason=skip_tag,
                persisted_farm_plots=existing_plots_raw,
                replant_strategy="short_circuit",
                seed_factory_mode=seed_factory_mode,
                dynamic_crop_cap=dynamic_crop_cap,
                full_crops=tuple(sorted(full_crops_set)),
                missing_seeds=dict(missing_seeds),
            )
            if ctx.get_module_output("island.farm:replant") is None:
                ctx.set_module_output("island.farm:replant", res)
            if all_targets_full:
                noop_reason = "全部目标农作物已满仓停种"
            elif recorded_seed_demands:
                noop_reason = (
                    "农田缺作物种子已登记模块需求表（farm 行），等待选种厂按表制种："
                    + "、".join(f"{k}×{v}" for k, v in recorded_seed_demands.items())
                )
            elif idle_missing_seeds and not rigid_missing_seeds:
                noop_reason = "农田空闲补种缺种，本轮按独立循环结束"
            else:
                noop_reason = "农田当前无待补种作物目标"
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=noop_reason,
            )

        # ------------------------------------------------------------------
        # 主体补种路径：全空地同种 Z 字全扫 vs 逐块精准混种（含托盘翻页、红条实时停种、部分缺种继续）
        # ------------------------------------------------------------------
        cur_parsed: Mapping[str, Any] = ps["parsed"]
        live_red_full_crops: set[str] = set()
        for c_k, is_red_full in (cur_parsed.get("crop_full_flags") or {}).items():
            if is_red_full:
                clean_ck = str(c_k)
                full_crops_set.add(clean_ck)
                live_red_full_crops.add(clean_ck)
        for c_k, live_qty in (cur_parsed.get("crop_stock") or {}).items():
            clean_ck = str(c_k)
            if judge_crop_full(
                clean_ck,
                crop_owned=int(live_qty),
                red_bar_full=clean_ck in live_red_full_crops,
                crop_cap=dynamic_crop_cap,
            ):
                full_crops_set.add(clean_ck)
                live_red_full_crops.add(clean_ck)

        # 实时复筛：仅剔除进场后左上角红条已实时满仓的品种（保留规划内待播至满仓的最后几块）
        plant_plan = [(c, s) for c, s in plant_plan if c not in live_red_full_crops]
        if not plant_plan:
            _sync_farm_seed_demands_to_table(
                ctx,
                task_id=self.descriptor.task_id,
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
                claimed_made_progress=bool(action_evidences),
                action_evidences=action_evidences,
                verified_noop=not action_evidences,
                verified_noop_reason="农田面板红条满仓复核：待播品种均已满仓，静默停种",
            )

        occupied_indices = {
            int(k) for k in existing_plots_raw.keys() if str(k).isdigit()
        }
        planted_records_now: list[FarmPlantingRecord] = []
        planted_by_crop_now: dict[str, int] = {}
        pending_removes = list(removed_plot_ids)
        preempted_now = False
        consecutive_no_change = 0
        no_change_limit_hit = False
        saved_state: Mapping[str, Any] = ctx.runtime_state
        current_tray_page = 0
        out_of_seed_items: set[str] = set()
        used_strategy = "mixed_per_plot"
        panel_auto_returned = False
        next_plot_candidate = 0
        observed_crop_durations_s = _load_observed_crop_durations_s(ctx)
        durations_dirty = False
        raw_fresh_meta = ctx.get_module_output(_FARM_FRESH_PLANTED_META_KEY)
        fresh_planted_meta: dict[int, tuple[str, int]] = (
            dict(raw_fresh_meta) if isinstance(raw_fresh_meta, Mapping) else {}
        )
        active_lattice_map: FarmLatticeState | None = (
            ps.get("farm_lattice")
            if isinstance(ps.get("farm_lattice"), FarmLatticeState)
            else (
                wave_state.get("farm_lattice")
                if isinstance(wave_state.get("farm_lattice"), FarmLatticeState)
                else None
            )
        )

        async def _record_planted_plots(
            crop_name: str,
            seed_item: str,
            count: int,
            *,
            post_header_text: str = "",
            lattice_rec: Any = None,
        ) -> None:
            nonlocal next_plot_candidate, saved_state, durations_dirty
            ts_ms = live_now_ms(ctx)  # type: ignore[arg-type]
            _pc, post_rem_s = _parse_growing_plot_info(post_header_text)
            mature_at_ms: int | None = None
            if post_rem_s > 0:
                mature_at_ms = ts_ms + int(post_rem_s) * 1000
                observed_crop_durations_s[crop_name] = int(post_rem_s)
                durations_dirty = True
                if lattice_rec is not None:
                    fresh_planted_meta.pop(int(lattice_rec.plot_num), None)
            elif observed_crop_durations_s.get(crop_name, 0) > 0:
                mature_at_ms = ts_ms + int(observed_crop_durations_s[crop_name]) * 1000
                if lattice_rec is not None:
                    fresh_planted_meta[int(lattice_rec.plot_num)] = (crop_name, ts_ms)
            elif lattice_rec is not None:
                fresh_planted_meta[int(lattice_rec.plot_num)] = (crop_name, ts_ms)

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
                while next_plot_candidate in occupied_indices:
                    next_plot_candidate += 1
                pidx = next_plot_candidate
                occupied_indices.add(pidx)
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

            saved_state = await _persist_farm_plots(
                ctx,
                upsert_batch,
                remove_plots=pending_removes if pending_removes else None,
                now_ms=ts_ms,
            )
            in_prog_patch: dict[str, int] = {crop_name: yield_per_plot * count}
            if pending_removes:
                pending_removes.clear()
                wave_state["harvest_released"] = True
                for old_c, d_val in released_in_progress_deltas.items():
                    in_prog_patch[old_c] = in_prog_patch.get(old_c, 0) + d_val

            wave_state["remaining_empty"] = max(
                0, int(wave_state.get("remaining_empty", 0)) - count
            )
            if ctx.ledger is not None:
                ctx.ledger.record_stock_delta(
                    {seed_item: -count},
                    in_progress_deltas=in_prog_patch,
                )
            planted_by_crop_now[crop_name] = (
                planted_by_crop_now.get(crop_name, 0) + count
            )
            planted_records_now.extend(new_records)

        # --- 分支 0（实机主协议 ADR-0017）：零拖动 1 号田锚定 + HUD 复位换排 + 邻格步进单拖补种 ---
        if ps.get("lattice_walk"):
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
            used_strategy = "mixed_per_plot"
            plan_cursor = 0

            def _advance_plan_cursor() -> None:
                nonlocal plan_cursor
                while plan_cursor < len(plant_plan):
                    cand_c, cand_s = plant_plan[plan_cursor]
                    if cand_s in out_of_seed_items or cand_c in live_red_full_crops:
                        plan_cursor += 1
                    else:
                        break

            def _should_stop_lattice_replant() -> bool:
                _advance_plan_cursor()
                return (
                    plan_cursor >= len(plant_plan)
                    or int(wave_state.get("remaining_empty", 0)) <= 0
                    or no_change_limit_hit
                    or preempted_now
                )

            async def _plant_on_empty_lattice_plot(
                col: int,
                row_in_col: int,
                frame: CapturedFrame,
                parsed: dict[str, Any],
            ) -> tuple[CapturedFrame | None, bool]:
                nonlocal current_tray_page, plan_cursor, consecutive_no_change
                nonlocal no_change_limit_hit, preempted_now
                plot_num = col * FARM_PLOTS_PER_COLUMN + row_in_col + 1
                cur_parsed = parsed
                current_tray_page = 0
                for c_k, is_red in (cur_parsed.get("crop_full_flags") or {}).items():
                    if is_red:
                        full_crops_set.add(str(c_k))
                        live_red_full_crops.add(str(c_k))
                for c_k, live_qty in (cur_parsed.get("crop_stock") or {}).items():
                    clean_ck = str(c_k)
                    if judge_crop_full(
                        clean_ck,
                        crop_owned=int(live_qty),
                        red_bar_full=clean_ck in live_red_full_crops,
                        crop_cap=dynamic_crop_cap,
                    ):
                        full_crops_set.add(clean_ck)
                        live_red_full_crops.add(clean_ck)

                rec = lattice_map.get_or_create(col, row_in_col)
                open_frame: CapturedFrame | None = frame
                plot_planted = False
                while plan_cursor < len(plant_plan):
                    crop_name, seed_item = plant_plan[plan_cursor]
                    if (
                        seed_item in out_of_seed_items
                        or crop_name in live_red_full_crops
                    ):
                        plan_cursor += 1
                        continue

                    pre_snapshot = _extract_farm_plant_ocr_snapshot(
                        cur_parsed, seed_item
                    )
                    bag_x, bag_y, target_page = seed_tray_slot_position(
                        crop_name,
                        unlocked_seeds=unlocked_seeds,
                        layout=FARM_SEED_TRAY_LAYOUT,
                    )
                    current_tray_page = _swipe_seed_tray_to_page(
                        ctx,
                        current_page=current_tray_page,
                        target_page=target_page,
                        unlocked_seeds=unlocked_seeds,
                    )
                    drop_x, drop_y = FARM_SELECTED_PLOT_CENTER_PT
                    plant_settle = _post_click_settle_s(ctx)
                    _safe_drag_farm(
                        ctx,
                        bag_x,
                        bag_y,
                        drop_x,
                        drop_y,
                        label=f"task:farm_plant:{crop_name}:plot_{plot_num}",
                        duration_s=FARM_PLANT_DRAG_DURATION_S,
                        steps=FARM_DRAG_STEPS,
                        settle_s=(
                            min(plant_settle, FARM_POST_DRAG_SETTLE_CAP_S)
                            if plant_settle > 0.0
                            else 0.0
                        ),
                    )
                    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
                    ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
                    open_frame = post_frame

                    post_is_clean_hud = _is_frame_clean_hud(ctx, post_frame)
                    if not post_is_clean_hud and _dismiss_shortage_modal_farm(
                        ctx, post_frame, label="task:farm_plant:shortage_close"
                    ):
                        missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + 1
                        if crop_name in rigid_gap_crops:
                            rigid_missing_seeds[seed_item] = (
                                rigid_missing_seeds.get(seed_item, 0) + 1
                            )
                        else:
                            idle_missing_seeds[seed_item] = (
                                idle_missing_seeds.get(seed_item, 0) + 1
                            )
                        out_of_seed_items.add(seed_item)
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
                        full_crops_set.add(crop_name)
                        live_red_full_crops.add(crop_name)
                        plan_cursor += 1
                        continue

                    if ev is None:
                        consecutive_no_change += 1
                        if consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                            no_change_limit_hit = True
                        break

                    consecutive_no_change = 0
                    action_evidences.append(ev)
                    cur_parsed = post_parsed
                    for c_k, is_red in (
                        post_parsed.get("crop_full_flags") or {}
                    ).items():
                        if is_red:
                            full_crops_set.add(str(c_k))
                            live_red_full_crops.add(str(c_k))
                    rec.status = "planted"
                    rec.crop_name = crop_name
                    await _record_planted_plots(
                        crop_name,
                        seed_item,
                        1,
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
                    if plan_cursor < len(plant_plan):
                        preempted_now = True
                    return open_frame, True
                return open_frame, False

            stage1_farm_fact = _resolve_farm_plots_fact(ctx, farm_cfg)
            replant_crop_bar_fresh = bool(
                stage1_farm_fact.crop_stock
                or (preopened is not None and preopened.parsed.get("crop_stock"))
            )
            replant_seed_tray_fresh = bool(
                wave_state.get("seed_tray_observed")
                or stage1_farm_fact.seed_tray_observed
                or (
                    preopened is not None and preopened.parsed.get("seed_tray_observed")
                )
                or seed_factory_mode == "reuse_fresh_fact"
            )
            replant_seed_tray_attempts = 0

            def _replant_enter_col_head(
                c: TaskExecutionContext,
                *,
                col: int,
                label_prefix: str,
                target_transit_only: bool = False,
            ) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
                nonlocal \
                    replant_crop_bar_fresh, \
                    replant_seed_tray_fresh, \
                    replant_seed_tray_attempts
                st, fr, pa = _reset_and_enter_column_head(
                    c,
                    col=col,
                    label_prefix=label_prefix,
                    read_crop_bar=not replant_crop_bar_fresh,
                    read_seed_tray=(
                        not replant_seed_tray_fresh and replant_seed_tray_attempts < 1
                    ),
                    target_transit_only=target_transit_only,
                )
                if pa:
                    if pa.get("crop_stock"):
                        replant_crop_bar_fresh = True
                    if pa.get("seed_tray_observed"):
                        replant_seed_tray_fresh = True
                    elif st == "empty" and pa.get("is_live_plant_prompt"):
                        replant_seed_tray_attempts += 1
                return st, fr, pa

            def _replant_step_sw(
                c: TaskExecutionContext,
                *,
                current_frame: CapturedFrame | None,
                label: str,
                transit_only: bool = False,
            ) -> tuple[str, CapturedFrame | None, dict[str, Any] | None]:
                nonlocal \
                    replant_crop_bar_fresh, \
                    replant_seed_tray_fresh, \
                    replant_seed_tray_attempts
                st, fr, pa = _step_sw_to_next_plot(
                    c,
                    current_frame=current_frame,
                    label=label,
                    read_crop_bar=not replant_crop_bar_fresh,
                    read_seed_tray=(
                        not replant_seed_tray_fresh and replant_seed_tray_attempts < 1
                    ),
                    transit_only=transit_only,
                )
                if pa:
                    if pa.get("crop_stock"):
                        replant_crop_bar_fresh = True
                    if pa.get("seed_tray_observed"):
                        replant_seed_tray_fresh = True
                    elif st == "empty" and pa.get("is_live_plant_prompt"):
                        replant_seed_tray_attempts += 1
                return st, fr, pa

            unconsumed_preopened = await walk_lattice_empty_plots(
                ctx,
                lattice_map=lattice_map,
                label_prefix="task:farm_replant",
                enter_col_head=_replant_enter_col_head,
                step_sw=_replant_step_sw,
                close_panel=_close_farm_if_not_clean_hud,
                clear_last_frame=lambda: ctx.set_module_output(
                    _FARM_LAST_FRAME_KEY, None
                ),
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

            plant_plan = []
            panel_auto_returned = True
            # 邻格步进已将镜头移至最后播种的田块，清除装备厂锚点标记以防后续选种厂回填跳过复位
            _invalidate_farm_camera_state(ctx)

        # --- 分支 A：全空地同种 Z 字全扫（仅离线兼容回退路径）---
        desired_strategy = (
            replant_plan.strategy
            if (
                replant_plan is not None
                and replant_plan.strategy == "single_crop_z_sweep"
                and len({c for c, _ in plant_plan}) == 1
                and len(plant_plan) == available_empty
            )
            else "mixed_per_plot"
        )
        if desired_strategy == "single_crop_z_sweep" and plant_plan:
            sweep_crop, sweep_seed = plant_plan[0]
            bag_x, bag_y, target_page = seed_tray_slot_position(
                sweep_crop,
                unlocked_seeds=unlocked_seeds,
                layout=FARM_SEED_TRAY_LAYOUT,
            )
            current_tray_page = _swipe_seed_tray_to_page(
                ctx,
                current_page=current_tray_page,
                target_page=target_page,
                unlocked_seeds=unlocked_seeds,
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
            shortage_hit = _dismiss_shortage_modal_farm(
                ctx, post_frame, label="task:farm_plant_z_sweep:shortage_close"
            )
            if shortage_hit:
                missing_seeds[sweep_seed] = missing_seeds.get(sweep_seed, 0) + 1
                if sweep_crop in rigid_gap_crops:
                    rigid_missing_seeds[sweep_seed] = (
                        rigid_missing_seeds.get(sweep_seed, 0) + 1
                    )
                else:
                    idle_missing_seeds[sweep_seed] = (
                        idle_missing_seeds.get(sweep_seed, 0) + 1
                    )
                out_of_seed_items.add(sweep_seed)
                plant_plan = []
            else:
                auto_returned, post_parsed, swept_count, sweep_ev = (
                    _evaluate_farm_plant_evidence(
                        ctx,
                        post_frame=post_frame,
                        crop_name=sweep_crop,
                        seed_item=sweep_seed,
                        pre_snapshot=pre_snapshot,
                        planned_count=len(plant_plan),
                        is_z_sweep=True,
                    )
                )

                if swept_count > 0 and sweep_ev is not None:
                    used_strategy = "single_crop_z_sweep"
                    action_evidences.append(sweep_ev)
                    await _record_planted_plots(sweep_crop, sweep_seed, swept_count)
                    plant_plan = plant_plan[swept_count:]
                    cur_parsed = post_parsed
                    panel_auto_returned = auto_returned
                    for c_k, is_red in (
                        post_parsed.get("crop_full_flags") or {}
                    ).items():
                        if is_red:
                            full_crops_set.add(str(c_k))
                    if plant_plan and ctx.should_preempt():
                        preempted_now = True
                else:
                    # Z 字全扫未观察到正交变化：计 1 次无变化并无缝回退逐块精准落点拖拽
                    consecutive_no_change += 1

        # --- 分支 B：逐块精准混种（拖拽至选中空地正中心 FARM_SELECTED_PLOT_CENTER_PT）---
        if not preempted_now and plant_plan:
            for pos_idx, (crop_name, seed_item) in enumerate(plant_plan):
                raise_if_interrupted(ctx)  # type: ignore[arg-type]
                if seed_item in out_of_seed_items or crop_name in live_red_full_crops:
                    continue

                if panel_auto_returned:
                    if int(wave_state.get("remaining_empty", 0)) <= 0:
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
                    current_tray_page = 0
                    panel_auto_returned = False
                    for c_k, is_red in (
                        cur_parsed.get("crop_full_flags") or {}
                    ).items():
                        if is_red:
                            full_crops_set.add(str(c_k))
                            live_red_full_crops.add(str(c_k))
                    for c_k, live_qty in (cur_parsed.get("crop_stock") or {}).items():
                        clean_ck = str(c_k)
                        if judge_crop_full(
                            clean_ck,
                            crop_owned=int(live_qty),
                            red_bar_full=clean_ck in live_red_full_crops,
                            crop_cap=dynamic_crop_cap,
                        ):
                            full_crops_set.add(clean_ck)
                            live_red_full_crops.add(clean_ck)
                    if crop_name in live_red_full_crops:
                        continue

                while next_plot_candidate in occupied_indices:
                    next_plot_candidate += 1
                plot_idx = next_plot_candidate

                pre_snapshot = _extract_farm_plant_ocr_snapshot(cur_parsed, seed_item)

                bag_x, bag_y, target_page = seed_tray_slot_position(
                    crop_name,
                    unlocked_seeds=unlocked_seeds,
                    layout=FARM_SEED_TRAY_LAYOUT,
                )
                current_tray_page = _swipe_seed_tray_to_page(
                    ctx,
                    current_page=current_tray_page,
                    target_page=target_page,
                    unlocked_seeds=unlocked_seeds,
                )

                # 逐块精准混种严格落点于选中空地正中心 (447, 875)
                drop_x, drop_y = FARM_SELECTED_PLOT_CENTER_PT
                plant_settle = _post_click_settle_s(ctx)
                _safe_drag_farm(
                    ctx,
                    bag_x,
                    bag_y,
                    drop_x,
                    drop_y,
                    label=f"task:farm_plant:{crop_name}:plot_{plot_idx}",
                    duration_s=FARM_PLANT_DRAG_DURATION_S,
                    steps=FARM_DRAG_STEPS,
                    settle_s=(
                        min(plant_settle, FARM_POST_DRAG_SETTLE_CAP_S)
                        if plant_settle > 0.0
                        else 0.0
                    ),
                )

                post_frame = capture_frame(ctx)  # type: ignore[arg-type]
                ctx.set_module_output(_FARM_LAST_FRAME_KEY, post_frame)
                if _dismiss_shortage_modal_farm(
                    ctx, post_frame, label="task:farm_plant:shortage_close"
                ):
                    missing_seeds[seed_item] = missing_seeds.get(seed_item, 0) + 1
                    if crop_name in rigid_gap_crops:
                        rigid_missing_seeds[seed_item] = (
                            rigid_missing_seeds.get(seed_item, 0) + 1
                        )
                    else:
                        idle_missing_seeds[seed_item] = (
                            idle_missing_seeds.get(seed_item, 0) + 1
                        )
                    out_of_seed_items.add(seed_item)
                    # 部分缺种容错：仅跳过该缺种品类，继续播完手头有种的其它未满仓品种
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

                if ev is None:
                    consecutive_no_change += 1
                    if consecutive_no_change >= DEFAULT_MAX_CONSECUTIVE_NO_CHANGE:
                        no_change_limit_hit = True
                        break
                    continue

                consecutive_no_change = 0
                action_evidences.append(ev)
                cur_parsed = post_parsed
                for c_k, is_red in (post_parsed.get("crop_full_flags") or {}).items():
                    if is_red:
                        full_crops_set.add(str(c_k))
                        live_red_full_crops.add(str(c_k))

                await _record_planted_plots(
                    crop_name,
                    seed_item,
                    1,
                    post_header_text=str(post_parsed.get("header_text") or ""),
                )

                if ctx.should_preempt():
                    remaining_planned = [
                        (c, s)
                        for c, s in plant_plan[pos_idx + 1 :]
                        if s not in out_of_seed_items and c not in live_red_full_crops
                    ]
                    if remaining_planned:
                        preempted_now = True
                    break

                if auto_returned:
                    panel_auto_returned = True
                    if (
                        pos_idx >= len(plant_plan) - 1
                        or int(wave_state.get("remaining_empty", 0)) <= 0
                    ):
                        break

        prev_replant = ctx.get_module_output("island.farm:replant")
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

        if durations_dirty:
            await _persist_observed_crop_durations_s(ctx, observed_crop_durations_s)
        ctx.set_module_output(_FARM_FRESH_PLANTED_META_KEY, fresh_planted_meta)

        replant_next_mature_ms: int | None = None
        if active_lattice_map is not None:
            replant_next_mature_ms = active_lattice_map.earliest_mature_at_ms()
        if replant_next_mature_ms is None:
            persisted_after_map = dict(saved_state.get("farmPlots") or {})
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
            # 不在执行中途提前持久化 `nextMatureAt`（防止抢占或退场门禁失败时误留未来冷却）；
            # 仅写入 wave_state 与 skip_gate，待外层 `daily_commit_fn` 在退场验真通过后原子提交。
            wave_state["next_mature_at_ms"] = replant_next_mature_ms
            if active_lattice_map is not None:
                unlocked_after = active_lattice_map.unlocked_plots()
                all_growing_after = bool(
                    unlocked_after
                    and not preempted_now
                    and int(wave_state.get("remaining_empty", 0)) == 0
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
                        "farm_lattice": active_lattice_map,
                    }
                )
                ctx.set_module_output(_FARM_SKIP_GATE_KEY, gate_dict)

        replant_res = FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=int(
                wave_state.get("initial_available_empty", available_empty)
            ),
            planted_records=tuple(merged_records),
            planted_by_crop=merged_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
            replant_strategy=used_strategy,
            seed_factory_mode=seed_factory_mode,
            dynamic_crop_cap=dynamic_crop_cap,
            full_crops=tuple(sorted(full_crops_set)),
            missing_seeds=dict(missing_seeds),
        )
        ctx.set_module_output("island.farm:replant", replant_res)

        event = (
            TaskEventContribution(
                module="农田",
                status="success",
                title="农田播种补种完成",
                desc=f"农田补种 {len(planted_records_now)} 块",
                meta={
                    "plantedPlots": len(planted_records_now),
                    "plantedByCrop": dict(planted_by_crop_now),
                    "replantStrategy": used_strategy,
                    "seedFactoryMode": seed_factory_mode,
                },
            )
            if planted_records_now
            else None
        )

        if preempted_now:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(planted_records_now or action_evidences),
                action_evidences=action_evidences,
                resume_context={
                    "remaining_empty": int(wave_state.get("remaining_empty", 0))
                },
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
        _sync_farm_seed_demands_to_table(
            ctx,
            task_id=self.descriptor.task_id,
            missing_seeds=missing_seeds,
            remaining_empty=remaining_after,
            use_seed_factory_on_shortage=farm_cfg.use_seed_factory_on_shortage,
            full_crops=full_crops_set,
            out_of_seed_items=out_of_seed_items,
        )

        has_progress = bool(planted_records_now or action_evidences)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=has_progress,
            action_evidences=action_evidences,
            verified_noop=not has_progress,
            verified_noop_reason=("本轮无需额外播种" if not has_progress else ""),
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        if isinstance(session, Mapping) and session.get("skip_gate_hit"):
            return
        _ = reason
        _withdraw_farm_panel_common(
            ctx,
            shortage_label="task:farm:recover_shortage",
            close_label="task:farm:close",
        )


_STRATEGY_LABELS: dict[str, str] = {
    "single_pass_in_place": "单趟随收随种",
    "mixed_per_plot": "逐块精准混种",
    "single_crop_z_sweep": "同种 Z 字全扫",
    "short_circuit": "零点击短路",
}

_SEED_MODE_LABELS: dict[str, str] = {
    "reuse_fresh_fact": "复用波次工厂前置事实",
    "disabled": "独立耕种（选种厂归口工厂）",
}


class IslandFarmModule(BaseGameplayModule):
    """农作物单任务原子收割与补种、三模式精准混种/全扫补种与本地播种地块台账维护薄模块宿主（`island.farm` -> 「农田」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
        priority=10,
    )
    tasks = (_FARM_REPLANT_DESCRIPTOR,)

    def __init__(self) -> None:
        self._replant_unit = FarmReplantTask()
        self._units: tuple[AutonomousTaskUnit, ...] = (self._replant_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        s1_farm = (
            ctx.fact_store.get_value(FACT_FARM_PLOTS)
            if getattr(ctx, "fact_store", None) is not None
            else None
        ) or ctx.get_module_output("island.farm:harvest")
        if not isinstance(s1_farm, FarmHarvestSnapshot):
            s1_farm = None
        s4_farm = ctx.get_module_output("island.farm:replant")
        if not isinstance(s4_farm, FarmReplantResult):
            s4_farm = None
        runtime_state = ctx.runtime_state

        harvested = s1_farm.harvested_plots if s1_farm is not None else 0
        planted = len(s4_farm.planted_records) if s4_farm is not None else 0
        if s4_farm is not None and s4_farm.available_empty_plots > 0:
            empty_after = max(0, s4_farm.available_empty_plots - planted)
        elif s1_farm is not None:
            empty_after = max(
                0, (s1_farm.empty_plots + s1_farm.harvested_plots) - planted
            )
        else:
            empty_after = 0

        yield_per_plot = max(
            1, int(projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT)
        )
        eff_crop_cap = (
            s4_farm.dynamic_crop_cap
            if (s4_farm is not None and s4_farm.dynamic_crop_cap > 0)
            else max(1, int(projection.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP))
            * yield_per_plot
        )
        crop_full_flags: dict[str, bool] = (
            dict(s1_farm.crop_full_flags) if s1_farm is not None else {}
        )
        full_crops_all: set[str] = {k for k, v in crop_full_flags.items() if v}
        if s4_farm is not None:
            full_crops_all.update(s4_farm.full_crops)

        ledger_stock = (
            getattr(ctx.ledger, "stock", {})
            if getattr(ctx, "ledger", None) is not None
            else {}
        )
        grid_items: list[dict[str, Any]] = []
        if s1_farm is not None:
            for crop_name, qty in s1_farm.crop_stock.items():
                seed_key = f"{crop_name}种子"
                seed_qty = (
                    ledger_stock[seed_key]
                    if seed_key in ledger_stock
                    else s1_farm.seed_stock.get(seed_key)
                )
                is_red_full = bool(crop_full_flags.get(crop_name, False))
                is_cap_full = crop_name in full_crops_all or judge_crop_full(
                    crop_name,
                    crop_owned=int(qty),
                    red_bar_full=is_red_full,
                    crop_cap=eff_crop_cap,
                )
                if is_cap_full:
                    full_crops_all.add(crop_name)
                val_text = f"作物库存 {qty}" + (
                    f" · 种子 {seed_qty}" if seed_qty is not None else ""
                )
                item_obj: dict[str, Any] = {
                    "id": f"crop_{crop_name}",
                    "label": crop_name,
                    "value": val_text,
                }
                planted_cnt = (
                    s4_farm.planted_by_crop.get(crop_name, 0)
                    if s4_farm is not None
                    else 0
                )
                if planted_cnt > 0 and is_cap_full:
                    item_obj["badge"] = f"本轮种 {planted_cnt} 块 · 已满仓"
                elif planted_cnt > 0:
                    item_obj["badge"] = f"本轮种 {planted_cnt} 块"
                elif is_red_full:
                    item_obj["badge"] = "红条满仓"
                elif is_cap_full:
                    item_obj["badge"] = "已满仓"
                if is_cap_full:
                    item_obj["fullFlag"] = True
                    item_obj["redBarFull"] = is_red_full
                grid_items.append(item_obj)

        if (
            not grid_items
            and runtime_state
            and isinstance(runtime_state.get("farmPlots"), Mapping)
        ):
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

        seed_mode_key = s4_farm.seed_factory_mode if s4_farm is not None else ""
        seed_mode_label = _SEED_MODE_LABELS.get(
            seed_mode_key,
            "开启" if projection.farm.use_seed_factory_on_shortage else "关闭",
        )
        strategy_label = (
            _STRATEGY_LABELS.get(s4_farm.replant_strategy, s4_farm.replant_strategy)
            if (s4_farm is not None and s4_farm.replant_strategy)
            else "待巡检"
        )
        kv_list: list[dict[str, Any]] = [
            {"label": "种植模式", "value": projection.farm.plant_mode},
            {
                "label": "自动收割",
                "value": "开启" if projection.farm.harvest_enabled else "关闭",
            },
            {
                "label": "缺种借用选种厂",
                "value": "开启"
                if projection.farm.use_seed_factory_on_shortage
                else "关闭",
            },
            {
                "label": "本轮收割 / 补种",
                "value": f"收割 {harvested} 块 · 补种 {planted} 块",
            },
            {"label": "选种厂协同模式", "value": seed_mode_label},
            {"label": "播种策略", "value": strategy_label},
            {
                "label": "动态满仓上限",
                "value": f"{eff_crop_cap} 份/品种"
                + (f"（满仓停种 {len(full_crops_all)} 种）" if full_crops_all else ""),
            },
        ]
        if s4_farm is not None and s4_farm.planted_by_crop:
            kv_list.append(
                {
                    "label": "本轮混种明细",
                    "value": "、".join(
                        f"{c}×{n}块" for c, n in s4_farm.planted_by_crop.items()
                    ),
                }
            )
        if full_crops_all:
            kv_list.append(
                {
                    "label": "满仓停种作物",
                    "value": "、".join(sorted(full_crops_all)),
                }
            )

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
                            "plantedAt": info.get("plantedAt")
                            or info.get("planted_at_ms"),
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
            meta={
                "schedulingProjection": ctx.projection_summary["farm"],
                "cropFullFlags": crop_full_flags,
                "fullCrops": sorted(full_crops_all),
                "dynamicCropCap": eff_crop_cap,
                "replantStrategy": s4_farm.replant_strategy
                if s4_farm is not None
                else "",
                "seedFactoryMode": seed_mode_key,
                "plantedByCrop": dict(s4_farm.planted_by_crop)
                if s4_farm is not None
                else {},
            },
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": (
                    f"农田巡检完成（收割 {harvested} 块 · 补种 {planted} 块）"
                    if has_inspected
                    else f"农田种植模式：{projection.farm.plant_mode}"
                ),
                "desc": (
                    f"{seed_mode_label} · {strategy_label}"
                    if has_inspected
                    else (
                        "允许缺种借用选种厂"
                        if projection.farm.use_seed_factory_on_shortage
                        else "不借用选种厂"
                    )
                ),
            },
        )


__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "FACT_FARM_PLOTS",
    "FARM_CAMERA_PAN_END_PT",
    "FARM_CAMERA_PAN_START_PT",
    "FARM_COOLDOWN_NEXT_MATURE_AT_KEY",
    "FARM_COOLDOWN_NEXT_WAKE_AT_KEY",
    "FARM_COOLDOWN_NEXT_WAKE_CFG_SIG_KEY",
    "FARM_ENTRY_PT",
    "FARM_GROWING_SPEEDUP_KEYWORDS",
    "FARM_HARVEST_PROMPT_KEYWORDS",
    "FARM_HEADER_ROI",
    "FARM_LABEL_OCR_ROI",
    "FARM_LOCKED_PLOT_KEYWORDS",
    "FARM_PLANT_PROMPT_KEYWORDS",
    "FARM_PLANT_SELECTED_PLOT_DROP_PTS",
    "FARM_PLOT_ISOMETRIC_STEP_SE",
    "FARM_PLOT_ISOMETRIC_STEP_SW",
    "FARM_PLOT_LABEL_TO_BODY_OFFSET",
    "FARM_PLOT_PROBE_PTS",
    "FARM_PLOT_TARGET_PTS",
    "FARM_PROMPT_ROI",
    "FARM_SAFE_DISMISS_PT",
    "FARM_SEED_BAG_PTS",
    "FARM_SEED_STOCK_ROI",
    "FARM_SEED_TRAY_LAYOUT",
    "FARM_SELECTED_PLOT_CENTER_PT",
    "FARM_SICKLE_DRAG_END_PT",
    "FARM_SICKLE_DRAG_START_PT",
    "FARM_SICKLE_Z_PATH_PRIMARY",
    "FARM_SICKLE_Z_PATH_SECONDARY",
    "FARM_STOCK_ROI",
    "FARM_TOPLEFT_CROP_BAR_ROI",
    "FarmHarvestTask",
    "FarmPlotLabelScan",
    "FarmReplantPlan",
    "FarmReplantTask",
    "FarmSeedTrayLayout",
    "IslandFarmModule",
    "LIVE_DEFAULT_FARM_PLOT_COUNT",
    "compute_dynamic_crop_caps",
    "detect_farm_plot_labels",
    "detect_topleft_crop_bar_full_crops",
    "farm_plot_body_point",
    "has_locked_plot_cost_capsules",
    "is_empty_plot_plant_panel",
    "is_locked_farm_plot_body",
    "is_locked_farm_plot_text",
    "judge_crop_full",
    "parse_seed_tray_slot_counts",
    "parse_topleft_crop_bar",
    "parse_topleft_crop_bar_with_full_flags",
    "plan_farm_replant",
    "resolve_stored_farm_wake_at_ms",
    "seed_tray_page_count",
    "seed_tray_slot_position",
    "seed_tray_swipe_plan",
]
