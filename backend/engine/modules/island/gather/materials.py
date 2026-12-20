"""基地七类基础原料共享水位观测、会话 epoch 级上限缓存、三项实机防误判与「资源」卡片网格构建。

职责边界（Ticket #62 / ADR-0009）：
1. 提供幂等懒加载 `ensure_basic_material_statuses(ctx)`：同轮仅首次采样主界面 7 行基础原料水位，
   会话级「资源储量」精确上限缓存挂在会话 `epoch` 生命周期（`ctx.material_cap_cache`），跨模块跨轮复用，新会话自动失效；
2. 锁定三项实机防误判规则：
   - ① 精确上限（`cap > 0`）唯一判满：`is_full` 严格由 `owned >= cap` 决定，禁止被遮阳棚/竹棚背景透色红条覆盖；
   - ② 未知上限兜底真红阈值收紧：`R > 185, (R - G) > 85, (R - B) > 85`（占比 `>= 0.08`）；
   - ③ 主界面 7 行纯数字解析前清洗首尾非数字噪点并过滤含 `+` / `小时` / `:` 的干扰行；
3. 提供返基地干净 HUD 后零点击复用干净帧重采 7 行真实库存并按 `入库后 - 进场前` 回写上下文与自由库存的
   `refresh_basic_material_statuses_after_return(ctx, hud_frame)`；
4. 提供「资源」卡片基础水位 3 列网格、顶栏摘要与子场景触发判定 helper，供拾荒 / 钓鱼 / 潜水 / 漂浮物共享复用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import FactScope
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FACT_HUD_TOP_BAR
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
    sync_working_stock_to_context,
)
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    CollectorSnapshot,
    FloaterScanResult,
    TopBarObservation,
)
from backend.engine.recipe_dag import GATHERABLE_RAW_MATERIALS
from backend.engine.safety_runtime import EpochMaterialCapCache
from backend.vision.ports import CapturedFrame, OcrLine

# 基地主界面左侧 7 行基础原料栏与「资源储量」弹窗坐标/ROI（894×1674 基准坐标系）
# 实机 7 行数字位于 x_ref ∈ [52, 105]、y_ref ∈ [235, 492]；收窄右界排除 VIP 2 与岛屿杂物，顶边留 10px 防切第 1 行
RAW_MATERIAL_BAR_ROI: tuple[int, int, int, int] = (40, 225, 130, 520)
RAW_MATERIAL_BAR_MAX_LOCAL_X1: int = 95
RAW_MATERIAL_BAR_ROW_PITCH_PX: float = 40.0
RESOURCE_STORAGE_OPEN_PT: tuple[float, float] = (95.0, 340.0)
RESOURCE_STORAGE_CLOSE_X_PT: tuple[float, float] = (805.0, 298.0)
RESOURCE_STORAGE_TITLE_ROI: tuple[int, int, int, int] = (300, 260, 600, 340)
RESOURCE_STORAGE_LIST_ROI: tuple[int, int, int, int] = (60, 355, 690, 1330)

LIVE_BASIC_MATERIAL_ORDER: tuple[str, ...] = (
    "鱼",
    "塑料",
    "木材",
    "碎布",
    "废金属",
    "玻璃",
    "海藻",
)

# 未知上限兜底时收紧的真满仓红条像素判别阈值（屏蔽钓鱼椅橙色遮阳棚与潜水船坞黄色竹棚透色）
FULL_RED_BAR_MIN_R = 185
FULL_RED_BAR_MIN_R_MINUS_G = 85
FULL_RED_BAR_MIN_R_MINUS_B = 85
FULL_RED_BAR_MIN_RATIO = 0.08


DEFAULT_NUMERIC_REJECT_MARKERS: tuple[str, ...] = ("+", "小时", ":", "：")
SUBSCENE_NUMERIC_REJECT_MARKERS: tuple[str, ...] = ("小时", ":", "：")


def clean_numeric_material_token(
    raw_text: str,
    *,
    reject_markers: Sequence[str] = DEFAULT_NUMERIC_REJECT_MARKERS,
    reject_ascii_letters: bool = False,
    allow_fraction: bool = True,
) -> str | None:
    """清洗纯数字或 `owned/cap` 行的首尾非数字噪点，并按需过滤 `+` / `小时` / `:` 等干扰标记。"""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    if any(marker in txt for marker in reject_markers):
        return None
    if reject_ascii_letters and re.search(r"[A-Za-z]", txt):
        return None
    cleaned = re.sub(r"^[^\d]+|[^\d]+$", "", txt)
    if not cleaned:
        return None
    pattern = r"^\d+(?:\s*/\s*\d+)?$" if allow_fraction else r"^\d+$"
    if re.match(pattern, cleaned):
        return cleaned
    return None


def extract_clean_integer_token(
    raw_text: str,
    *,
    reject_markers: Sequence[str] = SUBSCENE_NUMERIC_REJECT_MARKERS,
    reject_ascii_letters: bool = False,
    allow_fraction: bool = True,
) -> int | None:
    """基于 `clean_numeric_material_token` 提取子场景胶囊/计数区的去噪整数（`owned/cap` 返回分子）。"""
    cleaned = clean_numeric_material_token(
        raw_text,
        reject_markers=reject_markers,
        reject_ascii_letters=reject_ascii_letters,
        allow_fraction=allow_fraction,
    )
    if cleaned is None:
        return None
    frac_m = re.match(r"^(\d+)\s*/\s*(\d+)$", cleaned)
    if frac_m:
        return int(frac_m.group(1))
    return int(cleaned)


def _has_red_full_progress_bar(
    frame_bgr: np.ndarray | None,
    bar_roi: tuple[int, int, int, int],
    line_bbox: tuple[int, int, int, int],
    row_idx: int,
) -> bool:
    """未知上限兜底时检测数字下方进度横条是否呈现真满仓红色（R>185, R-G>85, R-B>85, 占比>=0.08）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return False
    rx1, ry1, rx2, ry2 = bar_roi
    fh, fw = frame_bgr.shape[:2]
    if fh >= ry2 and fw >= rx2 and (fh != (ry2 - ry1) or fw != (rx2 - rx1)):
        roi_img = frame_bgr[max(0, ry1) : min(fh, ry2), max(0, rx1) : min(fw, rx2)]
    else:
        roi_img = frame_bgr
    if roi_img.size == 0:
        return False

    rh, rw = roi_img.shape[:2]
    bx1, by1, bx2, by2 = line_bbox
    if (bx1, by1, bx2, by2) != (0, 0, 0, 0) and by2 > by1:
        sy1 = max(0, int(by2) - 1)
        sy2 = min(rh, int(by2) + 10)
        sx2 = min(rw, max(int(bx2) + 24, 86))
    else:
        base_est_by2 = 36 if int(bar_roi[1]) <= 228 else 26
        est_by2 = base_est_by2 + int(row_idx) * 40
        sy1 = max(0, est_by2 - 1)
        sy2 = min(rh, est_by2 + 10)
        sx2 = min(rw, 86)

    strip = roi_img[sy1:sy2, 0:sx2]
    if strip.size == 0:
        return False
    b_ch = strip[:, :, 0].astype(np.int16)
    g_ch = strip[:, :, 1].astype(np.int16)
    r_ch = strip[:, :, 2].astype(np.int16)
    red_mask = (
        (r_ch > FULL_RED_BAR_MIN_R)
        & ((r_ch - g_ch) > FULL_RED_BAR_MIN_R_MINUS_G)
        & ((r_ch - b_ch) > FULL_RED_BAR_MIN_R_MINUS_B)
    )
    return float(np.mean(red_mask)) >= FULL_RED_BAR_MIN_RATIO


def parse_resource_storage_modal(lines: list[OcrLine]) -> dict[str, tuple[int, int]]:
    """解析「资源储量」弹窗 7 行基础原料 `<拥有>/<上限>`（忽略 `+400/小时` 等速率行）。"""
    out: dict[str, tuple[int, int]] = {}
    name_anchors: list[tuple[str, float]] = []
    frac_rows: list[tuple[int, int, float, int]] = []

    for idx, line in enumerate(lines):
        txt = line.text.strip()
        if not txt or "小时" in txt or "+" in txt:
            continue
        cy = (
            (line.bbox[1] + line.bbox[3]) / 2.0
            if line.bbox != (0, 0, 0, 0)
            else float(idx * 40)
        )
        matched_mat = ""
        for mat_name in LIVE_BASIC_MATERIAL_ORDER:
            if mat_name in txt:
                matched_mat = mat_name
                break
        frac_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
        if matched_mat and frac_m:
            out[matched_mat] = (int(frac_m.group(1)), int(frac_m.group(2)))
        elif matched_mat:
            name_anchors.append((matched_mat, cy))
        elif frac_m and re.match(r"^\s*\d+\s*/\s*\d+\s*$", txt):
            frac_rows.append((int(frac_m.group(1)), int(frac_m.group(2)), cy, idx))

    unmatched_fracs: list[tuple[int, int, float, int]] = []
    for owned, cap, f_cy, f_idx in frac_rows:
        best_mat = ""
        best_dy = 29.0
        for mat_name, n_cy in name_anchors:
            if mat_name in out:
                continue
            dy = abs(f_cy - n_cy)
            if dy < best_dy:
                best_dy = dy
                best_mat = mat_name
        if best_mat:
            out[best_mat] = (owned, cap)
        else:
            unmatched_fracs.append((owned, cap, f_cy, f_idx))

    if unmatched_fracs:
        unmatched_fracs.sort(key=lambda item: (item[2], item[3]))
        remaining_mats = [m for m in LIVE_BASIC_MATERIAL_ORDER if m not in out]
        for mat_name, (owned, cap, _cy, _idx) in zip(remaining_mats, unmatched_fracs):
            out[mat_name] = (owned, cap)

    return out


def has_unbounded_pure_digit_material_lines(lines: list[OcrLine]) -> bool:
    """判断主界面原料栏 OCR 是否为实机无中文名且无 `/上限` 的纯数字形态（支持首尾噪点清洗）。"""
    named_any = False
    pure_digit_count = 0
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if any(mat_name in txt for mat_name in LIVE_BASIC_MATERIAL_ORDER):
            named_any = True
            break
        cleaned = clean_numeric_material_token(txt)
        if cleaned is not None and "/" not in cleaned:
            pure_digit_count += 1
    return (not named_any) and pure_digit_count > 0


def parse_basic_material_bar(
    lines: list[OcrLine],
    *,
    fallback_stock: Mapping[str, int] | None = None,
    gatherable_gaps: Mapping[str, int] | None = None,
    frame_bgr: np.ndarray | None = None,
    cached_caps: Mapping[str, int] | None = None,
    bar_roi: tuple[int, int, int, int] = RAW_MATERIAL_BAR_ROI,
) -> dict[str, BasicMaterialStatus]:
    """解析主界面 7 行基础原料水位 OCR（含三项实机防误判规则与实机固定 7 行映射）。"""
    stock_fb = fallback_stock or {}
    gaps = gatherable_gaps or {}
    caps_cache = cached_caps or {}
    parsed: dict[str, BasicMaterialStatus] = {}
    unnamed_numeric_lines: list[tuple[int, OcrLine, str]] = []

    for idx, line in enumerate(lines):
        txt = line.text.strip()
        if not txt:
            continue
        matched_named = False
        for mat_name, scene in GATHERABLE_RAW_MATERIALS.items():
            if mat_name not in txt:
                continue
            matched_named = True
            row_pos = LIVE_BASIC_MATERIAL_ORDER.index(mat_name)
            owned: int | None = None
            cap: int | None = None
            ratio: float | None = None
            explicit_full_text = ("已满仓" in txt) or ("满仓" in txt)

            frac_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if frac_m:
                owned = int(frac_m.group(1))
                cap = int(frac_m.group(2))
            else:
                pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", txt)
                if pct_m:
                    ratio = max(0.0, min(1.0, float(pct_m.group(1)) / 100.0))

            if cap is None and mat_name in caps_cache and int(caps_cache[mat_name]) > 0:
                cap = int(caps_cache[mat_name])

            if owned is None and mat_name in stock_fb:
                owned = max(0, int(stock_fb[mat_name]))

            # 防误判规则 ①：存在精确上限 cap > 0 且已知 owned 时，严格且唯一由 owned >= cap 决定 is_full
            if cap is not None and cap > 0 and owned is not None:
                ratio = min(1.0, owned / cap)
                is_full = owned >= cap
            else:
                is_full = explicit_full_text or (ratio is not None and ratio >= 1.0)
                if not is_full:
                    is_full = _has_red_full_progress_bar(
                        frame_bgr, bar_roi, line.bbox, row_pos
                    )
                if is_full and ratio is None:
                    ratio = 1.0

            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned,
                cap=cap,
                ratio=ratio,
                is_full=is_full,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )
            break

        if not matched_named:
            cleaned = clean_numeric_material_token(txt)
            if cleaned is not None:
                unnamed_numeric_lines.append((idx, line, cleaned))

    if not parsed and unnamed_numeric_lines:
        # 仅保留左栏数字区（严格丢弃宽 ROI 下右侧 VIP/地图杂字，左栏全空时绝不回退采信右侧噪声）
        unnamed_numeric_lines = [
            item
            for item in unnamed_numeric_lines
            if item[1].bbox == (0, 0, 0, 0)
            or int(item[1].bbox[0]) <= RAW_MATERIAL_BAR_MAX_LOCAL_X1
        ]

    if not parsed and unnamed_numeric_lines:
        unnamed_numeric_lines.sort(
            key=lambda item: (
                item[1].bbox[1] if item[1].bbox != (0, 0, 0, 0) else item[0] * 40,
                item[0],
            )
        )

        # 缺行时若含真实 bbox 且检测到顶部偏移或行间跨槽，按 40px 固定行高对齐真实槽位防整表串行
        base_y0 = 18.0 if int(bar_roi[1]) <= 228 else 8.0
        all_have_bbox = all(
            item[1].bbox != (0, 0, 0, 0) for item in unnamed_numeric_lines
        )
        use_y_slot_alignment = False
        if (
            all_have_bbox
            and 0 < len(unnamed_numeric_lines) < len(LIVE_BASIC_MATERIAL_ORDER)
        ):
            y1_list = [int(item[1].bbox[1]) for item in unnamed_numeric_lines]
            has_top_skip = y1_list[0] > base_y0 + 24.0
            has_mid_gap = any(
                (y1_list[i + 1] - y1_list[i]) > (RAW_MATERIAL_BAR_ROW_PITCH_PX * 1.45)
                for i in range(len(y1_list) - 1)
            )
            use_y_slot_alignment = has_top_skip or has_mid_gap

        assigned_rows: list[tuple[int, OcrLine, str]] = []
        if use_y_slot_alignment:
            used_slots: set[int] = set()
            for _orig_idx, line, cleaned_txt in unnamed_numeric_lines:
                est = int(
                    round((float(line.bbox[1]) - base_y0) / RAW_MATERIAL_BAR_ROW_PITCH_PX)
                )
                slot = max(0, min(len(LIVE_BASIC_MATERIAL_ORDER) - 1, est))
                while slot in used_slots and slot + 1 < len(LIVE_BASIC_MATERIAL_ORDER):
                    slot += 1
                if slot in used_slots:
                    continue
                used_slots.add(slot)
                assigned_rows.append((slot, line, cleaned_txt))
        else:
            for row_idx, (_orig_idx, line, cleaned_txt) in enumerate(
                unnamed_numeric_lines[: len(LIVE_BASIC_MATERIAL_ORDER)]
            ):
                assigned_rows.append((row_idx, line, cleaned_txt))

        for row_idx, line, cleaned_txt in assigned_rows:
            mat_name = LIVE_BASIC_MATERIAL_ORDER[row_idx]
            scene = GATHERABLE_RAW_MATERIALS[mat_name]
            frac_m = re.match(r"^(\d+)\s*/\s*(\d+)$", cleaned_txt)
            if frac_m:
                owned = int(frac_m.group(1))
                cap: int | None = int(frac_m.group(2))
            else:
                owned = int(cleaned_txt)
                cap = (
                    int(caps_cache[mat_name])
                    if (mat_name in caps_cache and int(caps_cache[mat_name]) > 0)
                    else None
                )

            # 防误判规则 ① & ②：cap > 0 时严格且唯一由 owned >= cap 判满；无 cap 才走收紧红条兜底
            ratio: float | None = None
            if cap is not None and cap > 0:
                ratio = min(1.0, owned / cap)
                is_full = owned >= cap
            else:
                is_full = _has_red_full_progress_bar(
                    frame_bgr, bar_roi, line.bbox, row_idx
                )
                if is_full:
                    ratio = 1.0

            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned,
                cap=cap,
                ratio=ratio,
                is_full=is_full,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    ordered_out: dict[str, BasicMaterialStatus] = {}
    for mat_name in LIVE_BASIC_MATERIAL_ORDER:
        scene = GATHERABLE_RAW_MATERIALS[mat_name]
        if mat_name in parsed:
            ordered_out[mat_name] = parsed[mat_name]
        else:
            owned_fb = (
                max(0, int(stock_fb[mat_name])) if mat_name in stock_fb else None
            )
            cap_fb = (
                int(caps_cache[mat_name])
                if (mat_name in caps_cache and int(caps_cache[mat_name]) > 0)
                else None
            )
            ratio_fb = (
                min(1.0, owned_fb / cap_fb)
                if (owned_fb is not None and cap_fb is not None and cap_fb > 0)
                else None
            )
            ordered_out[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned_fb,
                cap=cap_fb,
                ratio=ratio_fb,
                is_full=bool(
                    owned_fb is not None and cap_fb is not None and owned_fb >= cap_fb
                ),
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    return ordered_out


def _legacy_cycle_ctx(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if isinstance(ctx, CycleContext):
        return ctx
    as_legacy = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(as_legacy):
        return as_legacy()
    return None


def _post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def get_basic_material_statuses(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, BasicMaterialStatus]:
    """统一从 FactStore(`hud.basic_materials`) 读取基础原料水位。"""
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is not None and hasattr(fact_store, "get_value"):
        val = fact_store.get_value(FACT_HUD_BASIC_MATERIALS)
        if isinstance(val, Mapping) and val:
            return dict(val)
    return {}


def set_basic_material_statuses(
    ctx: TaskExecutionContext | CycleContext,
    statuses: Mapping[str, BasicMaterialStatus],
    *,
    producer_task_id: str = "island.gather.materials",
) -> None:
    """统一回写基础原料水位至 FactStore 与 SharedResourceLedger。"""
    norm_statuses = dict(statuses)
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is None and isinstance(ctx, CycleContext):
        from backend.engine.core.fact_store import FactStore

        fact_store = FactStore()
        ctx.fact_store = fact_store
    if fact_store is not None and hasattr(fact_store, "set_fact"):
        now_ms = int(ctx.now_ms()) if callable(getattr(ctx, "now_ms", None)) else None
        fact_store.set_fact(
            FACT_HUD_BASIC_MATERIALS,
            norm_statuses,
            scope=FactScope.WAVE,
            producer_task_id=producer_task_id,
            observed_at_ms=now_ms,
            day_key=str(getattr(ctx, "day_key", "") or ""),
            epoch=str(getattr(ctx, "epoch", "") or ""),
        )
    ledger = getattr(ctx, "ledger", None)
    if ledger is not None:
        for mat_name, st in norm_statuses.items():
            if st.owned is not None and hasattr(ledger, "observe_live_stock"):
                ledger.observe_live_stock(mat_name, st.owned)
            if st.is_full and hasattr(ledger, "mark_stock_capped"):
                ledger.mark_stock_capped(mat_name, is_raw_full=True)


def get_reserved_inventory_map(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    ledger = getattr(ctx, "ledger", None)
    plan = getattr(ledger, "gap_plan", None) if ledger is not None else None
    if plan is not None and getattr(plan, "total_reserved", None):
        return {str(k): max(0, int(v)) for k, v in plan.total_reserved.items()}
    return {}


def get_gatherable_net_gaps(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    ledger = getattr(ctx, "ledger", None)
    plan = getattr(ledger, "gap_plan", None) if ledger is not None else None
    if plan is not None and getattr(plan, "gatherable_net_gaps", None):
        return {str(k): max(0, int(v)) for k, v in plan.gatherable_net_gaps.items()}
    return {}


def _build_modal_material_status(
    mat_name: str,
    *,
    scene: str,
    owned: int,
    cap: int,
    fallback_cap: int | None = None,
    fallback_ratio: float | None = None,
    fallback_full: bool = False,
    gap_demand: int = 0,
) -> BasicMaterialStatus:
    """由「资源储量」弹窗清晰 `(owned, cap)` 构造单条 `BasicMaterialStatus`（唯一判满真源）。"""
    clean_owned = max(0, int(owned))
    clean_cap = int(cap) if int(cap) > 0 else fallback_cap
    if clean_cap is not None and clean_cap > 0:
        ratio: float | None = min(1.0, clean_owned / clean_cap)
        is_full = clean_owned >= clean_cap
    else:
        ratio = fallback_ratio
        is_full = fallback_full
    return BasicMaterialStatus(
        material=mat_name,
        scene=scene,
        owned=clean_owned,
        cap=clean_cap,
        ratio=ratio,
        is_full=is_full,
        gap_demand=max(0, int(gap_demand)),
    )


def read_and_sync_resource_storage_modal(
    ctx: TaskExecutionContext | CycleContext,
    modal_frame: CapturedFrame,
    *,
    producer_task_id: str = "island.gather.resource_storage",
) -> tuple[dict[str, BasicMaterialStatus], dict[str, tuple[int, int]]]:
    """从已打开的「资源储量」弹窗帧读取 7 行清晰 `owned/cap`，同步上限缓存、FactStore 与共享账本。

    返回 `(updated_statuses, modal_rows)`；若弹窗列表未解析出有效行（如轻量离线单测未模拟列表 OCR），
    返回 `({}, {})` 且不修改既有水位。
    """
    list_lines = ocr_roi(
        ctx,  # type: ignore[arg-type]
        modal_frame,
        RESOURCE_STORAGE_LIST_ROI,
        roi_name="resource_storage_list",
    )
    modal_rows = parse_resource_storage_modal(list_lines)
    if not modal_rows:
        return {}, {}

    probed_caps = {
        mat: cap for mat, (_own, cap) in modal_rows.items() if int(cap) > 0
    }
    if probed_caps:
        ctx.material_cap_cache.set_caps(probed_caps, epoch=ctx.epoch)

    existing = get_basic_material_statuses(ctx)
    working_stock, physical_fallback = _build_working_and_physical_fallback(ctx)
    reserved = get_reserved_inventory_map(ctx)
    gaps = get_gatherable_net_gaps(ctx)
    caps_cache = ctx.material_cap_cache.get_caps(epoch=ctx.epoch)

    updated_statuses: dict[str, BasicMaterialStatus] = {}
    for mat_name in LIVE_BASIC_MATERIAL_ORDER:
        scene = GATHERABLE_RAW_MATERIALS[mat_name]
        prev_st = existing.get(mat_name)
        gap_val = (
            prev_st.gap_demand
            if prev_st is not None
            else max(0, int(gaps.get(mat_name, 0)))
        )
        if mat_name in modal_rows:
            owned, cap = modal_rows[mat_name]
            updated_statuses[mat_name] = _build_modal_material_status(
                mat_name,
                scene=scene,
                owned=owned,
                cap=cap,
                gap_demand=gap_val,
            )
            rsv = max(0, int(reserved.get(mat_name, 0)))
            working_stock[mat_name] = max(0, max(0, int(owned)) - rsv)
        elif prev_st is not None:
            updated_statuses[mat_name] = prev_st
        else:
            owned_fb = (
                max(0, int(physical_fallback[mat_name]))
                if mat_name in physical_fallback
                else None
            )
            cap_fb = (
                int(caps_cache[mat_name])
                if (mat_name in caps_cache and int(caps_cache[mat_name]) > 0)
                else None
            )
            ratio_fb = (
                min(1.0, owned_fb / cap_fb)
                if (owned_fb is not None and cap_fb is not None and cap_fb > 0)
                else None
            )
            updated_statuses[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned_fb,
                cap=cap_fb,
                ratio=ratio_fb,
                is_full=bool(
                    owned_fb is not None and cap_fb is not None and owned_fb >= cap_fb
                ),
                gap_demand=gap_val,
            )

    sync_working_stock_to_context(ctx, working_stock)
    set_basic_material_statuses(
        ctx, updated_statuses, producer_task_id=producer_task_id
    )
    return updated_statuses, modal_rows


def probe_session_material_caps_if_needed(
    ctx: TaskExecutionContext | CycleContext,
    bar_lines: list[OcrLine],
    *,
    label_prefix: str = "gather",
    modal_rows_out: dict[str, tuple[int, int]] | None = None,
) -> dict[str, int]:
    """在会话 epoch 首次读到无上限纯数字行时，安全打开「资源储量」探测并缓存精确上限与高清库存，关闭右上角 ×。"""
    cache = ctx.material_cap_cache
    cached_caps = cache.get_caps(epoch=ctx.epoch)
    if (
        cached_caps
        or cache.is_probed(epoch=ctx.epoch)
        or not has_unbounded_pure_digit_material_lines(bar_lines)
    ):
        return cached_caps

    cache.mark_probed(epoch=ctx.epoch)
    settle_s = _post_click_settle_s(ctx)
    safe_click(
        ctx,  # type: ignore[arg-type]
        RESOURCE_STORAGE_OPEN_PT[0],
        RESOURCE_STORAGE_OPEN_PT[1],
        label=f"{label_prefix}:open_resource_storage",
        safe_radius_px=4.0,
        settle_s=settle_s,
    )
    modal_frame = capture_frame(ctx)  # type: ignore[arg-type]
    title_lines = ocr_roi(
        ctx,  # type: ignore[arg-type]
        modal_frame,
        RESOURCE_STORAGE_TITLE_ROI,
        roi_name="resource_storage_title",
    )
    title_text = "".join(line.text.strip() for line in title_lines)
    if "资源储量" in title_text:
        _modal_statuses, modal_rows = read_and_sync_resource_storage_modal(
            ctx,
            modal_frame,
            producer_task_id=f"{label_prefix}:cap_probe",
        )
        if modal_rows_out is not None and modal_rows:
            modal_rows_out.update(modal_rows)
        cached_caps = dict(ctx.material_cap_cache.get_caps(epoch=ctx.epoch))
        click_verified_modal_control(
            ctx,  # type: ignore[arg-type]
            modal_frame,
            anchor_name="resource_storage_close_x",
            expected_pt=RESOURCE_STORAGE_CLOSE_X_PT,
            panel_verified=True,
            label=f"{label_prefix}:close_resource_storage",
            safe_radius_px=4.0,
            settle_s=settle_s,
        )
    return cached_caps


def _build_working_and_physical_fallback(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[dict[str, int], dict[str, int]]:
    """从 `SharedResourceLedger` 构造当前自由工作库存与物理库存映射。"""
    reserved = get_reserved_inventory_map(ctx)
    ledger = getattr(ctx, "ledger", None)
    physical_fallback = dict(ledger.stock) if ledger is not None else {}
    working_stock = {
        str(k): max(0, int(v) - max(0, int(reserved.get(str(k), 0))))
        for k, v in physical_fallback.items()
    }
    return working_stock, physical_fallback


def ensure_basic_material_statuses(
    ctx: TaskExecutionContext | CycleContext,
    *,
    hud_frame: CapturedFrame | None = None,
    force: bool = False,
    label_prefix: str = "gather",
) -> dict[str, BasicMaterialStatus]:
    """单轮幂等懒加载基地主界面 7 行基础原料水位（同轮仅首次采样，会话级 epoch 缓存上限）。"""
    cache = ctx.material_cap_cache
    cached_caps = cache.get_caps(epoch=ctx.epoch)
    cap_probe_pending = (not cached_caps) and (not cache.is_probed(epoch=ctx.epoch))

    existing = get_basic_material_statuses(ctx)
    if not force and len(existing) >= len(LIVE_BASIC_MATERIAL_ORDER):
        has_missing_cap = any(st.cap is None for st in existing.values())
        if not (cap_probe_pending and has_missing_cap):
            return existing

    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    working_stock, physical_fallback = _build_working_and_physical_fallback(ctx)
    reserved = get_reserved_inventory_map(ctx)
    gaps = get_gatherable_net_gaps(ctx)

    if hud_frame is not None:
        active_frame = hud_frame
    elif not force and existing and cap_probe_pending:
        safety = getattr(ctx, "safety", None)
        active_frame = (
            getattr(ctx, "last_clean_hud_frame", None)
            or (safety.last_clean_hud_frame if safety is not None else None)
            or capture_frame(ctx)  # type: ignore[arg-type]
        )
    else:
        active_frame = capture_frame(ctx)  # type: ignore[arg-type]
    bar_lines = ocr_roi(
        ctx,  # type: ignore[arg-type]
        active_frame,
        RAW_MATERIAL_BAR_ROI,
        roi_name="basic_materials_bar",
    )
    if (
        not force
        and existing
        and len(existing) >= len(LIVE_BASIC_MATERIAL_ORDER)
        and not has_unbounded_pure_digit_material_lines(bar_lines)
    ):
        return existing

    probed_modal_rows: dict[str, tuple[int, int]] = {}
    cached_caps = probe_session_material_caps_if_needed(
        ctx,
        bar_lines,
        label_prefix=label_prefix,
        modal_rows_out=probed_modal_rows,
    )
    statuses = parse_basic_material_bar(
        bar_lines,
        fallback_stock=physical_fallback,
        gatherable_gaps=gaps,
        frame_bgr=active_frame.frame_bgr,
        cached_caps=cached_caps,
    )
    # 首次打开「资源储量」已拿到高清带名 owned/cap 时直接采信，防止外侧半透明左栏丢首字覆盖真值
    for mat_name, (m_own, m_cap) in probed_modal_rows.items():
        if mat_name not in statuses:
            continue
        prev = statuses[mat_name]
        statuses[mat_name] = _build_modal_material_status(
            mat_name,
            scene=prev.scene,
            owned=m_own,
            cap=m_cap,
            fallback_cap=prev.cap,
            fallback_ratio=prev.ratio,
            fallback_full=prev.is_full,
            gap_demand=prev.gap_demand,
        )
    for mat_name, st in statuses.items():
        if st.owned is not None:
            rsv = max(0, int(reserved.get(mat_name, 0)))
            working_stock[mat_name] = max(0, int(st.owned) - rsv)

    sync_working_stock_to_context(ctx, working_stock)
    set_basic_material_statuses(ctx, statuses, producer_task_id=label_prefix)
    if hasattr(ctx, "set_output"):
        ctx.set_output(
            "island.gather:_last_sampled_hud_frame_id",
            getattr(active_frame, "frame_id", None),
        )
    return statuses


def refresh_basic_material_statuses_after_return(
    ctx: TaskExecutionContext | CycleContext,
    hud_frame: CapturedFrame,
    *,
    target_materials: Sequence[str] | None = None,
    before_owned: Mapping[str, int | None] | None = None,
) -> tuple[dict[str, BasicMaterialStatus], dict[str, int]]:
    """退回基地干净 HUD 后零点击复用干净帧重采 7 行真实库存，按 `入库后 - 进场前` 回写上下文与共享账本。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    prev_statuses = get_basic_material_statuses(ctx)
    working_stock, physical_fallback = _build_working_and_physical_fallback(ctx)
    reserved = get_reserved_inventory_map(ctx)
    gaps = get_gatherable_net_gaps(ctx)

    bar_lines = ocr_roi(
        ctx,  # type: ignore[arg-type]
        hud_frame,
        RAW_MATERIAL_BAR_ROI,
        roi_name="basic_materials_bar",
    )
    cached_caps = ctx.material_cap_cache.get_caps(epoch=ctx.epoch)
    raw_statuses = parse_basic_material_bar(
        bar_lines,
        fallback_stock=physical_fallback,
        gatherable_gaps=gaps,
        frame_bgr=hud_frame.frame_bgr,
        cached_caps=cached_caps,
    )

    watched = (
        frozenset(target_materials)
        if target_materials is not None
        else frozenset(LIVE_BASIC_MATERIAL_ORDER)
    )
    real_gained: dict[str, int] = {}
    updated_statuses: dict[str, BasicMaterialStatus] = {}

    for mat_name, st in raw_statuses.items():
        prev_st = prev_statuses.get(mat_name)
        if before_owned is not None and mat_name in before_owned:
            prev_qty = before_owned[mat_name]
        elif prev_st is not None and prev_st.owned is not None:
            prev_qty = prev_st.owned
        elif mat_name in physical_fallback:
            prev_qty = physical_fallback[mat_name]
        else:
            prev_qty = None

        delta = 0
        if mat_name in watched and st.owned is not None and prev_qty is not None:
            delta = max(0, int(st.owned) - int(prev_qty))
            if delta > 0:
                real_gained[mat_name] = delta

        prev_gap = (
            prev_st.gap_demand
            if prev_st is not None
            else max(0, int(gaps.get(mat_name, 0)))
        )
        updated_statuses[mat_name] = BasicMaterialStatus(
            material=st.material,
            scene=st.scene,
            owned=st.owned,
            cap=st.cap,
            ratio=st.ratio,
            is_full=st.is_full,
            gap_demand=max(0, prev_gap - delta),
        )
        if st.owned is not None:
            rsv = max(0, int(reserved.get(mat_name, 0)))
            working_stock[mat_name] = max(0, int(st.owned) - rsv)

    sync_working_stock_to_context(ctx, working_stock)
    gained_acc = ctx.get_output("island.gather:_gained_materials") if hasattr(ctx, "get_output") else None
    if not isinstance(gained_acc, dict):
        gained_acc = {}
        if hasattr(ctx, "set_output"):
            ctx.set_output("island.gather:_gained_materials", gained_acc)
    for mat_name, qty in real_gained.items():
        if qty > 0:
            gained_acc[mat_name] = gained_acc.get(mat_name, 0) + qty
    set_basic_material_statuses(
        ctx, updated_statuses, producer_task_id="island.gather.return_sync"
    )
    return updated_statuses, real_gained


def build_basic_material_grid_items(
    statuses: Mapping[str, BasicMaterialStatus],
) -> list[dict[str, Any]]:
    """构造「资源」卡片 7 类基础原料进度网格条目（按 `LIVE_BASIC_MATERIAL_ORDER` 确定性排序）。"""
    ordered_keys = [m for m in LIVE_BASIC_MATERIAL_ORDER if m in statuses]
    for extra in statuses:
        if extra not in ordered_keys:
            ordered_keys.append(extra)

    grid_items: list[dict[str, Any]] = []
    for mat_name in ordered_keys:
        st = statuses[mat_name]
        item: dict[str, Any] = {
            "id": f"raw_{mat_name}",
            "label": f"{mat_name} ({st.scene})",
            "value": (
                f"{st.owned}/{st.cap}"
                if (st.owned is not None and st.cap is not None)
                else ("已满仓" if st.is_full else "待采样")
            ),
        }
        if st.is_full:
            item["badge"] = "已满仓"
        elif st.gap_demand > 0:
            item["badge"] = f"缺口 {st.gap_demand}"
        if st.owned is not None and st.cap is not None and st.cap > 0:
            item["progress"] = {
                "current": st.owned,
                "total": st.cap,
                "label": "原料仓",
            }
        grid_items.append(item)
    return grid_items


def build_basic_material_grid(
    statuses: Mapping[str, BasicMaterialStatus],
    *,
    columns: int = 3,
) -> dict[str, Any] | None:
    """构造符合 `LogModuleCard.vue` 契约的「资源」卡片 3 列基础原料进度网格。"""
    items = build_basic_material_grid_items(statuses)
    if not items:
        return None
    return {"columns": int(columns), "items": items}


def build_resource_card_base_header_stats(
    ctx: TaskExecutionContext | CycleContext,
    *,
    include_floater_fallback: bool = False,
) -> list[dict[str, Any]]:
    """构造「资源」卡片共享基础顶栏统计项（战力 / 金币 / 钻石 / 收集器，按需附带漂浮物兜底项）。"""
    tb: TopBarObservation | None = None
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is not None and hasattr(fact_store, "get_value"):
        val = fact_store.get_value(FACT_HUD_TOP_BAR)
        if isinstance(val, TopBarObservation):
            tb = val
    if tb is None:
        stage0 = ctx.get_module_output("island.basic")
        if stage0 is not None and isinstance(getattr(stage0, "top_bar", None), TopBarObservation):
            tb = stage0.top_bar

    raw_col = ctx.get_module_output("island.building:collector")
    collector = raw_col if isinstance(raw_col, CollectorSnapshot) else None
    collector_label = "待巡检"
    if collector is not None:
        if collector.claimed:
            collector_label = "已收取"
        elif collector.degraded:
            collector_label = "局部降级"
        else:
            collector_label = "无待收气泡"

    header_stats: list[dict[str, Any]] = [
        {
            "label": "战力",
            "value": (tb.power_text if tb and tb.power_text else "--"),
            "color": "blue",
        },
        {
            "label": "金币",
            "value": (tb.gold_text if tb and tb.gold_text else "--"),
        },
        {
            "label": "钻石",
            "value": (tb.diamond_text if tb and tb.diamond_text else "--"),
            "color": "blue",
        },
        {"label": "收集器", "value": collector_label},
    ]

    if include_floater_fallback:
        candidate = ctx.get_module_output("island.floater:scan")
        if not isinstance(candidate, FloaterScanResult):
            candidate = ctx.get_module_output("island.floater")
        floater = candidate if isinstance(candidate, FloaterScanResult) else None
        floater_label = "待短扫"
        if floater is not None:
            if floater.scanned:
                floater_label = f"已打捞 {floater.floaters_clicked} 个"
            elif floater.skipped_reason:
                floater_label = f"已跳过({floater.skipped_reason})"
        header_stats.append({"label": "漂浮物", "value": floater_label})

    return header_stats


__all__ = [
    "EpochMaterialCapCache",
    "FULL_RED_BAR_MIN_R",
    "FULL_RED_BAR_MIN_RATIO",
    "FULL_RED_BAR_MIN_R_MINUS_B",
    "FULL_RED_BAR_MIN_R_MINUS_G",
    "LIVE_BASIC_MATERIAL_ORDER",
    "RAW_MATERIAL_BAR_ROI",
    "RESOURCE_STORAGE_CLOSE_X_PT",
    "RESOURCE_STORAGE_LIST_ROI",
    "RESOURCE_STORAGE_OPEN_PT",
    "RESOURCE_STORAGE_TITLE_ROI",
    "_has_red_full_progress_bar",
    "build_basic_material_grid",
    "build_basic_material_grid_items",
    "build_resource_card_base_header_stats",
    "clean_numeric_material_token",
    "ensure_basic_material_statuses",
    "extract_clean_integer_token",
    "get_basic_material_statuses",
    "get_gatherable_net_gaps",
    "get_reserved_inventory_map",
    "has_unbounded_pure_digit_material_lines",
    "parse_basic_material_bar",
    "parse_resource_storage_modal",
    "probe_session_material_caps_if_needed",
    "read_and_sync_resource_storage_modal",
    "refresh_basic_material_statuses_after_return",
    "set_basic_material_statuses",
]
