"""农田镜头复位、晶格列头/邻格导航、面板 OCR 采集与规范撤退模块（Layer 4）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._supply_helpers import (
    FACTORY_TITLE_ROI,
    parse_factory_title,
    reset_stage1_equip_camera,
)
from backend.engine.shared.time_utils import parse_named_counts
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
)
from backend.vision.ports import CapturedFrame, OcrLine

from .grid import is_neighbor_target_locked_on_hud
from .layout import (
    FARM_DRAG_STEPS,
    FARM_PLANT_DRAG_DURATION_S,
    FARM_POST_DRAG_SETTLE_CAP_S,
    _FARM_CAMERA_PAN_DONE_KEY,
    _FARM_LAST_FRAME_KEY,
    _STAGE1_CAMERA_RESET_KEY,
    _WRONG_BUILDING_TITLE_KEYWORDS,
    _is_live_rhythm_farm,
    _post_click_settle_s,
)
from .vision import (
    FARM_CAMERA_PAN_END_PT,
    FARM_CAMERA_PAN_START_PT,
    FARM_HARVEST_PROMPT_KEYWORDS,
    FARM_HEADER_ROI,
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLANT_PROMPT_KEYWORDS,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PLOT_PROBE_PTS,
    FARM_POST_PLANT_NEIGHBOR_PROBE_PTS,
    FARM_PROMPT_ROI,
    FARM_SAFE_DISMISS_PT,
    FARM_SEED_STOCK_ROI,
    FARM_SEED_TRAY_LAYOUT,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_START_PT,
    FARM_STOCK_ROI,
    FARM_TOPLEFT_CROP_BAR_ROI,
    FarmSeedTrayLayout,
    _extract_farm_plant_ocr_snapshot,
    _filter_pre_probe_locked_points,
    _is_acceptable_replant_panel,
    build_seed_tray_composite_ocr_strip,
    has_farm_seed_plant_tray,
    has_farm_sickle_harvest_tray,
    is_empty_plot_plant_panel,
    is_growing_plot_text,
    is_locked_farm_plot_text,
    parse_seed_tray_composite_ocr_lines,
    parse_seed_tray_slot_counts,
    parse_topleft_crop_bar_with_full_flags,
    seed_tray_slot_position,
    seed_tray_swipe_plan,
)
from .wakeup import _observe_live_stocks_to_ledger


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


def _dismiss_non_farm_panel(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    red_back_label: str,
    dismiss_label: str,
) -> None:
    if _has_red_back_anchor(ctx, frame):
        _safe_click_farm(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label=red_back_label)
    else:
        _close_farm_if_not_clean_hud(ctx, frame, label=dismiss_label)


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
        _dismiss_non_farm_panel(
            ctx,
            frame,
            red_back_label="task:farm:locked_red_back",
            dismiss_label="task:farm:dismiss_locked_plot",
        )
        return "locked", frame, parsed

    if _is_wrong_surrounding_building(ctx, frame, parsed):
        _dismiss_non_farm_panel(
            ctx,
            frame,
            red_back_label="task:farm:wrong_building_red_back",
            dismiss_label="task:farm:wrong_building_dismiss",
        )
        return "wrong_building", frame, parsed

    if not parsed["verified"]:
        _dismiss_non_farm_panel(
            ctx,
            frame,
            red_back_label="task:farm:unknown_red_back",
            dismiss_label="task:farm:dismiss_unknown_panel",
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
    _dismiss_non_farm_panel(
        ctx,
        frame,
        red_back_label="task:farm:unknown_state_red_back",
        dismiss_label="task:farm:dismiss_unknown_state",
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
            _dismiss_non_farm_panel(
                ctx,
                frame,
                red_back_label="task:farm:locked_red_back",
                dismiss_label="task:farm:dismiss_locked_plot",
            )
            continue

        # 2. 误入周边建筑（如装备厂/选种厂/普通工厂）：立即红返回退出后继续探查
        if _is_wrong_surrounding_building(ctx, frame, parsed):
            _dismiss_non_farm_panel(
                ctx,
                frame,
                red_back_label="task:farm:wrong_building_red_back",
                dismiss_label="task:farm:wrong_building_dismiss",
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


def drag_seed_to_selected_plot(
    ctx: TaskExecutionContext | CycleContext,
    *,
    crop_name: str,
    unlocked_seeds: Sequence[str],
    current_tray_page: int,
    label: str,
) -> tuple[int, CapturedFrame]:
    """翻页定位种子槽、快拖至选中空地正中心 `(447, 875)` 并截帧回写最后帧缓存。"""
    bag_x, bag_y, target_page = seed_tray_slot_position(
        crop_name,
        unlocked_seeds=unlocked_seeds,
        layout=FARM_SEED_TRAY_LAYOUT,
    )
    next_page = _swipe_seed_tray_to_page(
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
        label=label,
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
    return next_page, post_frame


__all__ = [
    "_close_farm_if_not_clean_hud",
    "_dismiss_shortage_modal_farm",
    "_drag_sickle_z_sweep",
    "_drag_z_sweep_from",
    "_ensure_farm_camera_pan",
    "_ensure_stage1_camera_reset_farm",
    "_enter_farm_panel_common",
    "_evaluate_farm_plant_evidence",
    "_has_crop_cap_toast",
    "_has_red_back_anchor",
    "_inspect_clicked_farm_frame",
    "_invalidate_farm_camera_state",
    "_is_frame_clean_hud",
    "_is_wrong_surrounding_building",
    "_read_farm_panel_ocr",
    "_reset_and_enter_column_head",
    "_safe_click_farm",
    "_safe_drag_farm",
    "_step_sw_to_next_plot",
    "_swipe_seed_tray_to_page",
    "_withdraw_farm_panel_common",
    "drag_seed_to_selected_plot",
]
