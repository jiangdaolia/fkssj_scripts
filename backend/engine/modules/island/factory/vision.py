"""基地生产建筑视觉解析、配方槽位定位与队列识别（L1，仅依赖 `layout`）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import re

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island._supply_helpers import parse_factory_title  # noqa: F401
from backend.engine.modules.island.factory.layout import (
    FACTORY_DETAIL_ROI,
    FACTORY_PRODUCE_DURATION_ROI,
    FACTORY_QUEUE_SLOT_W,
    FACTORY_QUEUE_SLOT_XS,
    FACTORY_QUEUE_SLOT_Y1,
    FACTORY_QUEUE_SLOT_Y2,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    FACTORY_RECIPE_SLOT_XS,
    FACTORY_RECIPE_SLOT_YS,
)
from backend.engine.recipe_dag import RecipeNode
from backend.engine.shared.time_utils import parse_named_counts
from backend.engine.shared.vision_io import ocr_roi
from backend.vision.pipeline import parse_fraction
from backend.vision.ports import CapturedFrame, OcrLine


def parse_factory_detail_stock(lines: list[OcrLine]) -> dict[str, int]:
    """解析工厂详情卡 OCR（支持单品 `粗铁` + `库存: 14/50` 以及多品 `名称: 数量` 行）。"""
    stock = parse_named_counts(lines)
    current_item = ""
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if "库存" in txt or "/" in txt:
            frac = parse_fraction(txt)
            if frac is not None and current_item:
                stock[current_item] = frac[0]
            continue
        if ":" not in txt and "：" not in txt and not re.search(r"[xX×]\s*\d+$", txt):
            current_item = txt
    return stock


def parse_produce_button_duration_seconds(
    lines: Sequence[OcrLine],
) -> float | None:
    """解析蓝色生产按钮原始耗时 OCR 文本为秒（兼容 `20分钟`、`1小时30分`、`L 20分钟` 等实机文本）。"""
    text = " ".join(line.text.strip() for line in lines if line.text.strip()).strip()
    if not text:
        return None
    total = 0.0
    matched = False
    hours_m = re.search(r"(\d+(?:\.\d+)?)\s*小时", text)
    if hours_m:
        total += float(hours_m.group(1)) * 3600.0
        matched = True
    else:
        bare_hours = re.search(r"(\d+(?:\.\d+)?)\s*时", text)
        if bare_hours:
            total += float(bare_hours.group(1)) * 3600.0
            matched = True
    minutes_m = re.search(r"(\d+(?:\.\d+)?)\s*分钟", text)
    if minutes_m:
        total += float(minutes_m.group(1)) * 60.0
        matched = True
    else:
        bare_minutes = re.search(r"(\d+(?:\.\d+)?)\s*分(?!钟)", text)
        if bare_minutes:
            total += float(bare_minutes.group(1)) * 60.0
            matched = True
    seconds_m = re.search(r"(\d+(?:\.\d+)?)\s*秒", text)
    if seconds_m:
        total += float(seconds_m.group(1))
        matched = True
    if not matched:
        return None
    return total


def ordered_recipes_for_building(
    recipes: Mapping[str, RecipeNode],
    official_name: str,
) -> list[RecipeNode]:
    """按游戏内真实解锁槽位顺序 `(unlock_level, slot, item)` 返回某生产建筑的全部常驻配方。"""
    nodes = [
        n
        for n in recipes.values()
        if n.category == "crafted" and n.building_official == official_name
    ]
    nodes.sort(
        key=lambda n: (
            999 if n.unlock_level is None else int(n.unlock_level),
            999 if n.slot is None else int(n.slot),
            n.item,
        )
    )
    return nodes


def resolve_recipe_slot_index(
    node: RecipeNode | None,
    *,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    fallback_idx: int = 0,
) -> int:
    """解析配方在面板网格中的 0-based 槽位序号（支持 11~13 格第 3 行配方）。"""
    if ordered_recipes and node is not None:
        for idx, cand in enumerate(ordered_recipes):
            if cand.item == node.item:
                return idx
    if node is not None and node.slot is not None and node.slot >= 0:
        return int(node.slot)
    if node is not None and node.unlock_level is not None and node.unlock_level >= 1:
        return int(node.unlock_level) - 1
    return max(0, int(fallback_idx))


def detect_unlocked_green_recipe_cells(
    frame_bgr: np.ndarray | None,
    *,
    row_indices: Sequence[int] = (0, 1),
) -> list[tuple[int, int, float]]:
    """检测 2×5 配方区中已解锁的亮绿色配方格（HSV H∈[35,85], S>70, V>100 占比 > 0.08）。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < max(FACTORY_RECIPE_ROW_Y2S)
        or frame_bgr.shape[1] < max(FACTORY_RECIPE_COL_X2S)
    ):
        return []
    unlocked: list[tuple[int, int, float]] = []
    for r in row_indices:
        if r < 0 or r >= len(FACTORY_RECIPE_ROW_Y1S):
            continue
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[r], FACTORY_RECIPE_ROW_Y2S[r]
        for c in range(len(FACTORY_RECIPE_COL_X1S)):
            x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
            cell = frame_bgr[y1:y2, x1:x2]
            if cell.size == 0:
                continue
            hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
            green_mask = (
                (hsv[:, :, 0] >= 35)
                & (hsv[:, :, 0] <= 85)
                & (hsv[:, :, 1] > 70)
                & (hsv[:, :, 2] > 100)
            )
            ratio = float(np.mean(green_mask))
            if ratio > 0.08:
                unlocked.append((r, c, ratio))
    return unlocked


def extract_degreened_recipe_template(
    cell_bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """从单个已解锁绿色配方格内缩裁取图标并剥离绿色背景、外框与右下角数字角标。"""
    if cell_bgr is None or cell_bgr.ndim != 3:
        return None
    fh, fw = cell_bgr.shape[:2]
    if fh <= 36 or fw <= 36:
        return None
    inner = cell_bgr[14 : fh - 16, 14 : fw - 14]
    if inner.size == 0:
        return None
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    green = (
        (hsv[:, :, 0] >= 30)
        & (hsv[:, :, 0] <= 90)
        & (hsv[:, :, 1] > 45)
        & (hsv[:, :, 2] > 80)
    )
    fg = (~green).astype(np.uint8) * 255
    ih, iw = inner.shape[:2]
    # 屏蔽右下角库存数字白字描边角标
    fg[max(0, ih - 26) :, max(0, iw - 36) :] = 0
    eroded = cv2.erode(fg, np.ones((2, 2), np.uint8), iterations=1)
    if int(cv2.countNonZero(eroded)) >= 40:
        fg = eroded
    if int(cv2.countNonZero(fg)) < 30:
        return None
    return inner, fg


def count_visual_occupied_queue_slots(frame_bgr: np.ndarray | None) -> int:
    """按队列 6 槽内部像素标准差统计非空槽位数（与 `identify_queue_slots_self_referenced` 同源阈值）。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < max(FACTORY_QUEUE_SLOT_XS) + FACTORY_QUEUE_SLOT_W
    ):
        return 0
    occupied = 0
    for sx in FACTORY_QUEUE_SLOT_XS:
        q_slot = frame_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ]
        inner = q_slot[14:-14, 14:-14]
        if inner.size > 0 and float(np.std(inner.astype(np.float32))) >= 12.0:
            occupied += 1
    return occupied


def _parse_fraction_with_units(txt: str) -> tuple[int, int] | None:
    """解析 `owned/need` 分数（兼容实机 `57.38万/2700` 等带「万」单位格式）。"""
    clean = str(txt or "").strip()
    if not clean:
        return None
    if "万" in clean:
        m_wan = re.search(r"(\d+(?:\.\d+)?)\s*万\s*/\s*(\d+)", clean)
        if not m_wan:
            return None
        return int(round(float(m_wan.group(1)) * 10000)), int(m_wan.group(2))
    return parse_fraction(clean)


PreparedQueueTemplate = tuple[str, tuple[tuple[np.ndarray, np.ndarray], ...]]


_QUEUE_SLOT_MATCH_SCALES: tuple[float, ...] = (0.78, 0.82, 0.86, 0.90, 0.94, 0.98, 1.02)


def prepare_queue_slot_templates(
    templates: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    slot_h: int = FACTORY_QUEUE_SLOT_Y2 - FACTORY_QUEUE_SLOT_Y1,
    slot_w: int = FACTORY_QUEUE_SLOT_W,
    downscale: float | None = None,
) -> tuple[float, list[PreparedQueueTemplate]]:
    """预缩放队列自匹配模板（将 cv2.resize 移出 6 槽与轮询热循环，配合 0.5× 降采样提速 15×+）。"""
    eff_down = (
        (0.5 if (slot_h >= 64 and slot_w >= 64) else 1.0)
        if downscale is None
        else max(0.25, min(1.0, float(downscale)))
    )
    eff_slot_h = max(16, int(round(slot_h * eff_down)))
    eff_slot_w = max(16, int(round(slot_w * eff_down)))
    min_nonzero = 12 if eff_down < 0.75 else 30
    prepared: list[PreparedQueueTemplate] = []
    for item_name, tmpl_bgr, fg_mask in templates:
        scaled_variants: list[tuple[np.ndarray, np.ndarray]] = []
        seen_dims: set[tuple[int, int]] = set()
        for sc in _QUEUE_SLOT_MATCH_SCALES:
            th = max(10, int(round(tmpl_bgr.shape[0] * sc * eff_down)))
            tw = max(10, int(round(tmpl_bgr.shape[1] * sc * eff_down)))
            if th > eff_slot_h or tw > eff_slot_w or (tw, th) in seen_dims:
                continue
            seen_dims.add((tw, th))
            rt = cv2.resize(tmpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            rm = cv2.resize(fg_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            if int(cv2.countNonZero(rm)) < min_nonzero:
                continue
            scaled_variants.append((rt, rm))
        if scaled_variants:
            prepared.append((item_name, tuple(scaled_variants)))
    return eff_down, prepared


def identify_queue_slots_self_referenced(
    frame_bgr: np.ndarray,
    templates: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    slot_indices: Collection[int] | None = None,
    prepared_templates: tuple[float, Sequence[PreparedQueueTemplate]] | None = None,
) -> list[str | None]:
    """使用同面板已解锁绿格去绿底掩码模板，对上方 6 个队列槽执行零外部模板归一化自匹配。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < max(FACTORY_QUEUE_SLOT_XS) + FACTORY_QUEUE_SLOT_W
    ):
        return [None] * len(FACTORY_QUEUE_SLOT_XS)

    slot_h = FACTORY_QUEUE_SLOT_Y2 - FACTORY_QUEUE_SLOT_Y1
    slot_w = FACTORY_QUEUE_SLOT_W
    target_indices = set(slot_indices) if slot_indices is not None else None
    prepared_cache: tuple[float, Sequence[PreparedQueueTemplate]] | None = (
        prepared_templates
    )
    results: list[str | None] = []
    for idx, sx in enumerate(FACTORY_QUEUE_SLOT_XS):
        if target_indices is not None and idx not in target_indices:
            results.append(None)
            continue
        q_slot = frame_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + slot_w,
        ]
        inner = q_slot[14:-14, 14:-14]
        if inner.size == 0 or float(np.std(inner.astype(np.float32))) < 12.0:
            results.append(None)
            continue
        if not templates and prepared_cache is None:
            results.append(None)
            continue

        if prepared_cache is None:
            prepared_cache = prepare_queue_slot_templates(
                templates, slot_h=slot_h, slot_w=slot_w
            )
        eff_down, prep_list = prepared_cache
        if not prep_list:
            results.append(None)
            continue

        if eff_down < 0.999:
            q_match = cv2.resize(
                q_slot,
                (
                    max(16, int(round(slot_w * eff_down))),
                    max(16, int(round(slot_h * eff_down))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        else:
            q_match = q_slot

        best_item: str | None = None
        best_score = -1e9
        for item_name, variants in prep_list:
            item_best = -1e9
            for rt, rm in variants:
                if rt.shape[0] > q_match.shape[0] or rt.shape[1] > q_match.shape[1]:
                    continue
                res_sq = cv2.matchTemplate(q_match, rt, cv2.TM_SQDIFF_NORMED, mask=rm)
                res_cc = cv2.matchTemplate(q_match, rt, cv2.TM_CCOEFF_NORMED, mask=rm)
                res_sq = np.nan_to_num(res_sq, nan=1.0, posinf=1.0, neginf=1.0)
                res_cc = np.nan_to_num(res_cc, nan=-1.0, posinf=-1.0, neginf=-1.0)
                score = float(np.max(res_cc)) - 0.35 * float(np.min(res_sq))
                if score > item_best:
                    item_best = score
            if item_best > best_score:
                best_score = item_best
                best_item = item_name
        results.append(best_item)
    return results


def parse_detail_stock_quantity(lines: list[OcrLine]) -> int | None:
    """从左下角配方详情卡 OCR 中提取 `库存: X/Y` 的当前精确拥有数量 X。"""
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        m = re.search(r"库存\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt)
        if m:
            return int(m.group(1))
    for line in lines:
        txt = line.text.strip()
        if not txt or "万" in txt:
            continue
        frac = parse_fraction(txt)
        if frac is not None:
            return int(frac[0])
    return None


def parse_detail_stock_cap(lines: Sequence[OcrLine]) -> int | None:
    """从左下角配方详情卡 OCR 中提取 `库存: X/Y` 的动态库存上限 Y（实机随建筑升级动态变化）。"""
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        m = re.search(r"库存\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt)
        if m and int(m.group(2)) > 0:
            return int(m.group(2))
    for line in lines:
        txt = line.text.strip()
        if not txt or "万" in txt:
            continue
        frac = parse_fraction(txt)
        if frac is not None and frac[1] > 0:
            return int(frac[1])
    return None


def parse_recipe_ingredient_stocks(
    lines: Sequence[OcrLine],
    node: RecipeNode | None,
) -> dict[str, int]:
    """从配方详情卡右下角「生产所需」ROI（`owned/need` 分数行）解析各原料当前拥有数量。

    匹配顺序（确定性且防错配）：
    1. 文本含显式原料名（如 `小麦: 120/3`）直接匹配；
    2. 分母 `need` 在未匹配原料中唯一对应某个 `(ing_name, req_qty)` 时直接匹配；
    3. 剩余未匹配分数按 `bbox.x1` 从左到右与剩余未匹配原料数量一致且逐项 `need == req_qty` 时按序匹配。
    """
    if node is None or not node.ingredients or not lines:
        return {}

    parsed_fracs: list[tuple[int, int, int, int, str]] = []
    for idx, line in enumerate(lines):
        txt = line.text.strip()
        if not txt or "库存" in txt:
            continue
        frac = _parse_fraction_with_units(txt)
        if frac is None:
            continue
        owned, need = int(frac[0]), int(frac[1])
        if owned < 0 or need <= 0:
            continue
        x1 = int(line.bbox[0]) if line.bbox is not None else idx * 100
        parsed_fracs.append((x1, idx, owned, need, txt))

    if not parsed_fracs:
        return {}

    parsed_fracs.sort(key=lambda item: (item[0], item[1]))
    matched: dict[str, int] = {}
    remaining_ings: list[tuple[str, int]] = [
        (ing, int(req)) for ing, req in node.ingredients if int(req) > 0
    ]
    remaining_fracs: list[tuple[int, int, int, int, str]] = []

    # Pass 1: 显式名称匹配
    for frac_entry in parsed_fracs:
        _x1, _idx, owned, _need, txt = frac_entry
        hit_idx: int | None = None
        for i, (ing_name, _req_qty) in enumerate(remaining_ings):
            if ing_name in txt:
                hit_idx = i
                break
        if hit_idx is not None:
            ing_name, _ = remaining_ings.pop(hit_idx)
            matched[ing_name] = max(0, owned)
        else:
            remaining_fracs.append(frac_entry)

    # Pass 2: 分母 need 唯一匹配（循环收敛直到无新唯一命中）
    progressed = True
    while progressed and remaining_fracs and remaining_ings:
        progressed = False
        next_fracs: list[tuple[int, int, int, int, str]] = []
        for frac_entry in remaining_fracs:
            _x1, _idx, owned, need, _txt = frac_entry
            cand_indices = [
                i for i, (_ing, req_qty) in enumerate(remaining_ings) if req_qty == need
            ]
            if len(cand_indices) == 1:
                ing_name, _ = remaining_ings.pop(cand_indices[0])
                matched[ing_name] = max(0, owned)
                progressed = True
            else:
                next_fracs.append(frac_entry)
        remaining_fracs = next_fracs

    # Pass 3: 从左到右位置精确对齐（要求个数一致且每项分母严格相等）
    if (
        remaining_fracs
        and len(remaining_fracs) == len(remaining_ings)
        and all(
            frac_entry[3] == req_qty
            for frac_entry, (_ing, req_qty) in zip(remaining_fracs, remaining_ings)
        )
    ):
        for frac_entry, (ing_name, _req_qty) in zip(remaining_fracs, remaining_ings):
            matched[ing_name] = max(0, frac_entry[2])

    return matched


def recipe_slot_point(
    node: RecipeNode | None, fallback_idx: int = 0
) -> tuple[float, float]:
    slot_idx = resolve_recipe_slot_index(node, fallback_idx=fallback_idx)
    if slot_idx >= 10:
        col = (slot_idx - 10) % len(FACTORY_RECIPE_SLOT_XS)
        return (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[1])
    col = slot_idx % len(FACTORY_RECIPE_SLOT_XS)
    row = (slot_idx // len(FACTORY_RECIPE_SLOT_XS)) % len(FACTORY_RECIPE_SLOT_YS)
    return (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[row])


def _read_produce_button_duration_seconds_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> float | None:
    """从当前面板截图蓝色生产按钮 ROI 零额外点击读取原始耗时（兼容 OCR 空读返回 None）。"""
    lines = ocr_roi(
        ctx,  # type: ignore[arg-type]
        frame,
        FACTORY_PRODUCE_DURATION_ROI,
        roi_name="factory_produce_duration",
    )
    return parse_produce_button_duration_seconds(lines)


def _slot1_upper_icon_crop_fac(frame_bgr: np.ndarray | None) -> np.ndarray | None:
    """裁取第 1 槽上方图标核区域（避开底部倒计时数字条），用于队首 5s 轮询零开销变化检测。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < FACTORY_QUEUE_SLOT_XS[0] + FACTORY_QUEUE_SLOT_W
    ):
        return None
    sx0 = FACTORY_QUEUE_SLOT_XS[0]
    y1 = FACTORY_QUEUE_SLOT_Y1 + 12
    y2 = max(y1 + 16, FACTORY_QUEUE_SLOT_Y2 - 28)
    x1 = sx0 + 12
    x2 = max(x1 + 16, sx0 + FACTORY_QUEUE_SLOT_W - 12)
    return frame_bgr[y1:y2, x1:x2]


def _extract_detail_fingerprint_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> tuple[int | None, tuple[tuple[int, int], ...]]:
    """提取详情卡库存与原料分数指纹，用于排产点击后正交证据核验。"""
    lines = ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail")  # type: ignore[arg-type]
    if not lines:
        lines = ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
    qty = parse_detail_stock_quantity(lines)
    fracs: list[tuple[int, int]] = []
    for line in lines:
        txt = line.text.strip()
        if not txt or "库存" in txt:
            continue
        frac = _parse_fraction_with_units(txt)
        if frac is not None:
            fracs.append((int(frac[0]), int(frac[1])))
    return qty, tuple(fracs)


def _count_occupied_queue_slots_visual_fac(frame_bgr: np.ndarray | None) -> int:
    """基于上方 6 个浅灰队列槽框（四角亮度 >= 165）与内部像素方差（`std >= 12.0`）的零 OCR 占用槽计数。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < max(FACTORY_QUEUE_SLOT_XS) + FACTORY_QUEUE_SLOT_W
    ):
        return 0
    occ = 0
    for sx in FACTORY_QUEUE_SLOT_XS:
        slot = frame_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ]
        if slot.shape[0] < 30 or slot.shape[1] < 30:
            continue
        corners = np.concatenate(
            [
                slot[:8, :8].reshape(-1),
                slot[:8, -8:].reshape(-1),
                slot[-8:, :8].reshape(-1),
                slot[-8:, -8:].reshape(-1),
            ]
        )
        if float(np.mean(corners)) < 165.0:
            continue
        inner = slot[14:-14, 14:-14]
        if inner.size > 0 and float(np.std(inner.astype(np.float32))) >= 12.0:
            occ += 1
    return occ


def _has_visual_queue_slot_cards_fac(frame_bgr: np.ndarray | None) -> bool:
    """检测画面上方是否存在真机工厂 6 槽浅灰底框（四角亮度 >= 165），区分真机图形队列与离线纯文字桩。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < max(FACTORY_QUEUE_SLOT_XS) + FACTORY_QUEUE_SLOT_W
    ):
        return False
    for sx in FACTORY_QUEUE_SLOT_XS:
        slot = frame_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ]
        if slot.shape[0] < 30 or slot.shape[1] < 30:
            continue
        corners = np.concatenate(
            [
                slot[:8, :8].reshape(-1),
                slot[:8, -8:].reshape(-1),
                slot[-8:, :8].reshape(-1),
                slot[-8:, -8:].reshape(-1),
            ]
        )
        if float(np.mean(corners)) >= 165.0:
            return True
    return False
