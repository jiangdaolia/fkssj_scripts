"""基地生产建筑收货建账与统一排产补库模块（`island.factory`）。

独立职责（ADR-0001 / ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014 / ADR-0016 / ADR-0020）：
1. 前置收货（`island.factory:collect`）：按起点建筑名动态 `< / >` 闭环遍历全部已解锁常驻生产建筑，
   签发 `VerifiedAnchorProof` 安全收取待领成品、直读详情卡库存与 6 槽在产队列、执行首槽 `<= 5s` 动态秒产自校准落盘；
   未知/位移建筑仅当前会话局部降级跳过，不中断其余工厂巡检。
2. 统一工厂排产（`island.factory:produce`）：合并常规生产建筑的订单刚性缺口排产与备货水位补库为单一
   4 步闭环（委托 `_factory_unified_produce.py`），支持 6/6 无预留 0 点击预判与 `next_claim_at_ms` 定点唤醒、
   非空厂零取消原队接管与空位补秒产、按消耗精准定向回补空厂秒产、以及单厂 `>5min` 短耗时动态重算混排；
   选种厂（三层护绿洲原种）与兵工厂（6 项军工水位）保留专属水位保护。
3. 卡片投影（「工厂」）：原生 `overview(kind='factory')`（严禁伪造精确倒计时 `endsAt`）、
   `factory_net_gaps` 净需求缺口表与 `factory_instant_items` 当日实测秒产清单表，统一展示生产与补库统计。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
import functools
import math
import random
import re
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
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
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.executor import (
    DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
)
from backend.engine.factory_production_planner import (
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
)
from backend.engine.factory_progress_bridge import (
    invalidate_factory_progress_on_human_yield,
    persist_factory_progress_state,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    apply_detail_card_truth_sync,
    compute_queue_next_claim_at_ms,
    demote_permanent_instant_item,
    is_item_instant_under_daily,
    is_slot1_blocked_by_non_instant,
    mark_item_daily_non_instant,
    mark_item_permanent_instant,
    needs_instant_probe,
    record_building_action_mutation,
    reconcile_building_visit_queue_delta,
    update_daily_calibration,
)
from backend.engine.modules.island._factory_slot1_drain import (
    DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    DEFAULT_SLOT1_PROBE_POLL_S,
    Slot1DrainResult as _Slot1DrainResult,
    Slot1Observation,
    classify_slot1_probe_result as _classify_slot1_probe_result,  # noqa: F401 - 兼容导出给单测与外部调用方
    probe_and_drain_non_empty_slot1,
)
from backend.engine.modules.island._supply_helpers import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    live_now_ms,
    ocr_roi,
    parse_duration_seconds,
    reset_stage1_equip_camera,
    parse_named_counts,
    pause_instant_craft,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
)
from backend.engine.modules.island._vision_helpers import frame_mad, sleep_preemptible
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FixedReductionCalibration,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    FACTORY_OFFICIAL_TO_SHORT,
    GATHERABLE_RAW_MATERIALS,
    RecipeNode,
    compute_idle_farm_crop_gaps,
    normalize_factory_to_official,
    normalize_factory_to_short,
)
from backend.engine.seed_factory_planner import (
    DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
    SeedFactoryPlan,
    plan_seed_factory_three_tier,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.pipeline import has_red_back_btn, parse_fraction
from backend.vision.ports import CapturedFrame, OcrLine, OperationInterruptedError

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
FACT_BASIC_FIXED_REDUCTION: str = "island.basic:fixed_reduction"
_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"

# 基准 894×1674 坐标系 ROI 与安全点击点（绝不触碰 factory_slot1_speedup 与 factory_auto_produce_vip 等 10 类硬黑名单）
START_FACTORY_PT: tuple[float, float] = (680.0, 1220.0)
FALLBACK_START_FACTORY_PT: tuple[float, float] = (495.0, 1362.0)
FACTORY_PREV_ARROW_PT: tuple[float, float] = (42.0, 395.0)
FACTORY_NEXT_ARROW_PT: tuple[float, float] = (852.0, 395.0)
FACTORY_CLAIMABLE_PT: tuple[float, float] = (720.0, 580.0)

FACTORY_TITLE_ROI: tuple[int, int, int, int] = (200, 710, 700, 795)
FACTORY_CLAIMABLE_ROI: tuple[int, int, int, int] = (620, 560, 840, 690)
FACTORY_DETAIL_ROI: tuple[int, int, int, int] = (220, 1260, 500, 1440)
FACTORY_INGREDIENTS_ROI: tuple[int, int, int, int] = (460, 1260, 860, 1445)
FACTORY_QUEUE_ROI: tuple[int, int, int, int] = (110, 795, 845, 920)
FACTORY_SLOT1_COUNTDOWN_ROI: tuple[int, int, int, int] = (40, 895, 160, 945)

FACTORY_RECIPE_COL_X1S: tuple[int, ...] = (82, 234, 386, 538, 690)
FACTORY_RECIPE_COL_X2S: tuple[int, ...] = (205, 355, 506, 657, 808)
FACTORY_RECIPE_ROW_Y1S: tuple[int, ...] = (956, 1104)
FACTORY_RECIPE_ROW_Y2S: tuple[int, ...] = (1086, 1234)
FACTORY_RECIPE_SLOT_XS: tuple[float, ...] = (143.0, 294.0, 446.0, 597.0, 725.0)
FACTORY_RECIPE_SLOT_YS: tuple[float, ...] = (1030.0, 1155.0)
FACTORY_RECIPE_SCROLL_FROM_PT: tuple[float, float] = (447.0, 1180.0)
FACTORY_RECIPE_SCROLL_TO_PT: tuple[float, float] = (447.0, 980.0)

FACTORY_QUEUE_SLOT_XS: tuple[int, ...] = (46, 184, 322, 460, 598, 736)
FACTORY_QUEUE_SLOT_Y1 = 798
FACTORY_QUEUE_SLOT_Y2 = 902
FACTORY_QUEUE_SLOT_W = 108

FACTORY_PRODUCE_DURATION_ROI: tuple[int, int, int, int] = (560, 1455, 860, 1530)
DEFAULT_INSTANT_STAY_INTERVAL_S = 10.0
DEFAULT_INSTANT_ANIMATION_PROBE_S: float = 3.0
DEFAULT_INSTANT_PACED_INTERVAL_S: tuple[float, float] = (0.45, 0.75)
DEFAULT_INSTANT_PACED_CHECK_EVERY: int = 6
DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS: int = 5
DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S: float = 2.5
DEFAULT_INSTANT_VERIFY_MAX_ROUNDS: int = 3

FACTORY_PRODUCE_BTN_PT: tuple[float, float] = (670.0, 1568.0)
FACTORY_TOAST_ROI: tuple[int, int, int, int] = (200, 600, 700, 700)

MAX_FACTORY_LOOP_STEPS = 24
DEFAULT_FACTORY_QUEUE_CAPACITY = 6
MAX_IDLE_INSTANT_PER_BUILDING = 10
MAX_PROBE_ITEM_NO_CHANGE_RETRIES = 2
MAX_RING_NAV_FAIL_RETRIES = 2


def _edit_distance_le_one(a: str, b: str) -> bool:
    """判断两字符串编辑距离是否恰好为 1（用于工厂标题 N 级单字 OCR 抖动唯一容错）。"""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for ca, cb in zip(a, b) if ca != cb) == 1
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


def parse_factory_title(lines: list[OcrLine]) -> tuple[str | None, int | None, str]:
    """解析生产建筑面板标题（如 `玩具厂 1级` / `军工厂 1级`），返回 `(official_name | None, level, raw_text)`。"""
    raw = " ".join(line.text.strip() for line in lines if line.text.strip()).strip()
    if not raw:
        return None, None, ""
    level: int | None = None
    lv_m = re.search(r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", raw, flags=re.IGNORECASE)
    if lv_m:
        level = int(lv_m.group(1) or lv_m.group(2))
    name_part = re.sub(
        r"(?:LV\.?\s*\d+|\d+\s*级)", "", raw, flags=re.IGNORECASE
    ).strip()
    official = normalize_factory_to_official(name_part)
    if official in FACTORY_OFFICIAL_TO_SHORT:
        return official, level, raw
    # 单字 OCR 抖动容错（如 `金属/2级`、`衣作物厨房 3级`）：仅在显式匹配到等级且与 15 座常驻官方名存在唯一 1 字差异时生效
    if level is not None and len(name_part) >= 3:
        candidates = [
            cand
            for cand in FACTORY_OFFICIAL_TO_SHORT
            if _edit_distance_le_one(name_part, cand)
        ]
        if len(candidates) == 1:
            return candidates[0], level, raw
    return None, level, raw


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
    prepared_cache: tuple[float, Sequence[PreparedQueueTemplate]] | None = prepared_templates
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
                (max(16, int(round(slot_w * eff_down))), max(16, int(round(slot_h * eff_down)))),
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


def _legacy_ctx_fac(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if isinstance(ctx, CycleContext):
        return ctx
    getter = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(getter):
        return getter()
    return None


def _post_click_settle_s_fac(ctx: TaskExecutionContext | CycleContext) -> float:
    if hasattr(ctx, "post_click_settle_s"):
        return max(0.0, float(getattr(ctx, "post_click_settle_s")))
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(getattr(tuning, "post_click_settle_s", 0.0)))
    return 0.0


def _factory_loop_direction(ctx: TaskExecutionContext | CycleContext) -> str:
    if hasattr(ctx, "factory_loop_direction"):
        return str(getattr(ctx, "factory_loop_direction") or "prev")
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return str(getattr(tuning, "factory_loop_direction", "prev") or "prev")
    return "prev"


def _resolve_projection_fac(ctx_or_view: Any) -> Any:
    proj = getattr(ctx_or_view, "projection", None)
    if proj is not None:
        return proj
    cfg = getattr(ctx_or_view, "desired_config", None)
    return project_scheduling_config(cfg or {})


def _safe_click_fac(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    eff_settle = _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=eff_settle,
    )


def _safe_drag_fac(
    ctx: TaskExecutionContext | CycleContext,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str,
    settle_s: float | None = None,
) -> None:
    eff_settle = _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    safe_drag(
        ctx,  # type: ignore[arg-type]
        x1,
        y1,
        x2,
        y2,
        label=label,
        settle_s=eff_settle,
    )


def _click_verified_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    eff_settle = _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    return click_verified_modal_control(
        ctx,  # type: ignore[arg-type]
        frame,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=eff_settle,
    )


def _dismiss_shortage_modal_fac(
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
    return _click_verified_fac(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
    )


def _frame_has_red_back_fac(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    """判定当前画面是否处于带左下角红色返回键的子面板（绝不在无红返主城误点左下角闯关）。"""
    ports = require_ports(ctx)  # type: ignore[arg-type]
    try:
        hud_check = ports.vision.check_clean_hud(frame.frame_bgr)
        if hud_check.has_red_back_button:
            return True
    except RuntimeError:
        pass
    return bool(has_red_back_btn(frame.frame_bgr))


def _ensure_stage1_camera_reset_fac(ctx: TaskExecutionContext | CycleContext) -> None:
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY):
        return
    reset_stage1_equip_camera(
        ctx,
        click_fn=_safe_click_fac,
        base_settle=_post_click_settle_s_fac(ctx),
    )


def _is_frame_clean_hud_fac(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    ports = require_ports(ctx)  # type: ignore[arg-type]
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def _reserved_inventory_fac(ctx: TaskExecutionContext | CycleContext) -> dict[str, int]:
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        return dict(ctx.ledger.gap_plan.total_reserved)
    return {}


def _extract_free_working_stock_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    if ctx.ledger is not None:
        stock_map = dict(ctx.ledger.stock)
        reserved_map = _reserved_inventory_fac(ctx)
        return {
            str(k): max(0, int(stock_map.get(k, 0)) - int(reserved_map.get(k, 0)))
            for k in (set(stock_map.keys()) | set(reserved_map.keys()))
        }
    return {}


def extract_free_working_stock(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    """提取扣除高优库存预留后的自由工作库存口径（供工厂与单座选种厂共用）。"""
    return _extract_free_working_stock_fac(ctx)


def sync_live_free_working_stock(
    ctx: TaskExecutionContext | CycleContext,
    item: str,
    owned_qty: int,
    working_stock: dict[str, int],
) -> int:
    """将实机 OCR 原始总库存经 `observe_live_stock` 回写账本，并扣除高优预留后写入自由工作库存。"""
    clean_item = str(item or "").strip()
    clean_qty = max(0, int(owned_qty))
    if not clean_item:
        return 0
    if hasattr(ctx, "observe_live_stock"):
        ctx.observe_live_stock(clean_item, clean_qty)
    reserved = _reserved_inventory_fac(ctx).get(clean_item, 0)
    free_qty = max(0, clean_qty - max(0, int(reserved)))
    working_stock[clean_item] = free_qty
    return free_qty


def _resolve_effective_instant_items(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[set[str], set[str], set[str]]:
    """汇总有效秒产品类（兼容软依赖 `island.basic:fixed_reduction` 缺失/降级按默认耗时安全继续）。"""
    predicted: set[str] = set()
    observed: set[str] = set()

    # 1. 读取软依赖 DAILY 事实 island.basic:fixed_reduction（缺失或降级时安全为空，按默认配方耗时运行）
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        raw_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
        if isinstance(raw_cal, FixedReductionCalibration):
            predicted.update(raw_cal.predicted_instant_items)
            observed.update(raw_cal.observed_instant_items)
        elif isinstance(raw_cal, Mapping):
            raw_pred = raw_cal.get("predicted_instant_items") or raw_cal.get("predictedInstantItems")
            if isinstance(raw_pred, (list, tuple, set, frozenset)):
                predicted.update(str(x).strip() for x in raw_pred if str(x).strip())
            raw_obs = raw_cal.get("observed_instant_items") or raw_cal.get("observedInstantItems")
            if isinstance(raw_obs, (list, tuple, set, frozenset)):
                observed.update(str(x).strip() for x in raw_obs if str(x).strip())
            red_secs = int(
                raw_cal.get(
                    "total_fixed_reduction_secs",
                    raw_cal.get("totalFixedReductionSecs", raw_cal.get("seconds", 0)),
                )
                or 0
            )
            if red_secs > 0 and not raw_pred:
                for item_name, node in ctx.recipes.items():
                    base_dur = int(getattr(node, "duration_seconds", 0) or 0)
                    if (
                        node.category == "crafted"
                        and base_dur > 0
                        and max(0, base_dur - red_secs)
                        <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
                    ):
                        predicted.add(item_name)

        raw_snap = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw_snap, Mapping):
            for it in raw_snap.get("observed_instant_items") or ():
                if isinstance(it, str) and it.strip():
                    observed.add(it.strip())

    # 2. 合并当日台账已实测秒产品类
    for it in (ctx.daily_ledger or {}).get("observedInstantItems") or ():
        if isinstance(it, str) and it.strip():
            observed.add(it.strip())

    # 3. 合并共享账本已注册秒产集
    ledger_eff: set[str] = set()
    if ctx.ledger is not None:
        raw_leff = getattr(ctx.ledger, "effective_instant_items", None)
        if raw_leff is None:
            raw_leff = getattr(ctx.ledger, "_effective_instant_items", ())
        for it in raw_leff or ():
            if isinstance(it, str) and it.strip():
                ledger_eff.add(it.strip())

    # 4. 合并三层生命周期账本：永久秒产表恒真秒产；当日非秒产表恒真非秒产（绝不混入）
    effective = predicted | observed | ledger_eff
    state = resolve_factory_progress_state(ctx)
    effective.update(state.permanent.permanent_instant_items)
    effective.difference_update(state.daily.daily_non_instant_items)

    return predicted, observed, effective


_HUMAN_YIELD_SIGNALS: frozenset[str] = frozenset(
    {
        "human_input",
        "human_yield",
        "user_input",
        "human_takeover",
        "manual_pause",
        "window_closed",
        "screen_locked",
        "emergency_stop",
        "takeover_pending",
        "foreground_lost",
        "startup_human_active",
        "wake_background_not_idle",
    }
)


def _factory_human_yield_guard(phase_fn):
    """工厂系列任务 enter/execute/withdraw 共享硬中断守卫：捕获人工退让硬中断即原子清零动态账本。"""

    @functools.wraps(phase_fn)
    async def _wrapper(self, ctx, *args, **kwargs):
        try:
            return await phase_fn(self, ctx, *args, **kwargs)
        except OperationInterruptedError as exc:
            if getattr(exc, "signal_kind", "") in _HUMAN_YIELD_SIGNALS:
                invalidate_factory_progress_on_human_yield(ctx)
            raise

    return _wrapper


def _factory_execute_guard(execute_fn):
    """工厂系列任务 execute 共享守卫：解析进度账本 + 同步当日校准 + 人工退让清零动态账本（ADR-0016）。"""

    guarded = _factory_human_yield_guard(execute_fn)

    @functools.wraps(execute_fn)
    async def _wrapper(self, ctx, *, entry, session=None):
        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        return await guarded(self, ctx, entry=entry, session=session)

    return _wrapper


def _sync_factory_daily_calibration_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
) -> None:
    """将软依赖 DAILY 事实 `island.basic:fixed_reduction` 合并写入共享账本 `state.daily`（每日只读一次）。"""
    if state is None:
        return
    raw_cal: Any = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        raw_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
    if raw_cal is None:
        return

    fixed_secs: float | None = None
    speed_ratio: float | None = None
    if isinstance(raw_cal, FixedReductionCalibration):
        fixed_secs = float(raw_cal.total_fixed_reduction_secs)
        speed_ratio = float(raw_cal.speed_bonus_ratio)
    elif isinstance(raw_cal, Mapping):
        red_raw = raw_cal.get("total_fixed_reduction_secs")
        if red_raw is None:
            red_raw = raw_cal.get("totalFixedReductionSecs")
        if red_raw is None:
            red_raw = raw_cal.get("seconds")
        if red_raw is not None:
            try:
                fixed_secs = float(red_raw)
            except (TypeError, ValueError):
                fixed_secs = None
        ratio_raw = raw_cal.get("speed_bonus_ratio")
        if ratio_raw is None:
            ratio_raw = raw_cal.get("speedBonusRatio")
        if ratio_raw is not None:
            try:
                speed_ratio = float(ratio_raw)
            except (TypeError, ValueError):
                speed_ratio = None
    if fixed_secs is None and speed_ratio is None:
        return
    update_daily_calibration(
        state,
        day_key=ctx.day_key,
        fixed_reduction_secs=fixed_secs,
        speed_bonus_ratio=speed_ratio,
    )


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


def _enrich_instant_items_from_daily_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    effective_instant_items: set[str],
) -> None:
    """按当日静态减时/耗时基线追加判定秒产品类（ADR-0016 当日减时公式）。"""
    for item_name, node in ctx.recipes.items():
        if node.category != "crafted" or item_name in effective_instant_items:
            continue
        if is_item_instant_under_daily(
            item_name,
            state,
            recipes=ctx.recipes,
        ):
            effective_instant_items.add(item_name)


def _instant_stay_interval_s_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> float:
    """当页秒产停留固定 10 秒间隔（实机经 `sleep_interruptible` 保证 50ms 人工退让与外层软抢占响应）。"""
    _ = ctx  # noqa: ARG001 - 保留上下文签名以兼容后续调优覆盖
    return DEFAULT_INSTANT_STAY_INTERVAL_S


def _record_observed_effective_duration_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
    duration_s: float,
) -> None:
    """将实机实测有效耗时写入当日校准并原子落盘（0.0 表示确认为秒产）。"""
    if state is None:
        return
    state.daily.observed_effective_durations_s[item] = float(duration_s)
    persist_factory_progress_state(ctx, state)


def _confirm_instant_permanent_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
) -> tuple[str, ...]:
    """实机确认秒产后永久收录（对称向上/同厂向短传播）并原子落盘，返回新晋升清单。"""
    if state is None:
        return ()
    newly = mark_item_permanent_instant(state, item, recipes=ctx.recipes)
    persist_factory_progress_state(ctx, state)
    return newly


def _confirm_long_non_instant_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    item: str,
    duration_s: float | None = None,
) -> tuple[str, ...]:
    """实机确认非秒产后按永久秒产防呆降级 + 当日非秒产标记（含向下/同厂向长对称双传播）并原子落盘。"""
    if state is None:
        return ()
    clean_dur = float(duration_s) if duration_s is not None and duration_s > 0 else None
    if item in state.permanent.permanent_instant_items:
        demote_permanent_instant_item(
            state, item, observed_duration_s=clean_dur
        )
    newly = mark_item_daily_non_instant(
        state, item, observed_duration_s=clean_dur, recipes=ctx.recipes
    )
    persist_factory_progress_state(ctx, state)
    return newly


def _is_live_rhythm_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """实机节奏：点击后有真实 settle 且非脚本离线 `_frames` 帧序列窗口。"""
    ports = getattr(ctx, "ports", None)
    return (
        _post_click_settle_s_fac(ctx) > 0.0
        and ports is not None
        and not hasattr(ports.window, "_frames")
    )


def _is_instant_probe_enabled_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """3.0s 空槽探边界与非空槽首槽探测开关：真机节奏或显式开启探测时启用。"""
    if bool(getattr(ctx, "instant_probe_enabled", False)):
        return True
    return _is_live_rhythm_fac(ctx)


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


def _probe_and_drain_non_empty_slot1_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    frame: CapturedFrame,
    templates: Sequence[tuple[str, np.ndarray, np.ndarray]],
    initial_slot1_item: str,
    initial_queue_occupied: int,
    initial_slot_items: list[str | None] | None,
    initial_bldg_in_progress: Mapping[str, int],
    initial_slot1_remaining_s: float | None,
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    probe_timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_interval_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> _Slot1DrainResult:
    """薄适配封装：桥接视觉观测与独立子模块 `_factory_slot1_drain.probe_and_drain_non_empty_slot1`。"""
    prepared_templates = (
        prepare_queue_slot_templates(templates) if templates else None
    )
    init_obs = Slot1Observation(
        slot1_item=initial_slot1_item or None,
        queue_occupied=initial_queue_occupied,
        slot_items=list(initial_slot_items)
        if initial_slot_items is not None
        else None,
        bldg_in_progress=dict(initial_bldg_in_progress),
        slot1_remaining_s=initial_slot1_remaining_s,
    )
    poll_cache: dict[str, Any] = {
        "obs": init_obs,
        "slot1_crop": _slot1_upper_icon_crop_fac(frame.frame_bgr),
    }

    def _observe(obs_frame: CapturedFrame) -> Slot1Observation:
        prev_obs: Slot1Observation = poll_cache["obs"]
        cur_crop = _slot1_upper_icon_crop_fac(obs_frame.frame_bgr)
        has_visual_cards = _has_visual_queue_slot_cards_fac(obs_frame.frame_bgr)
        if (
            templates
            and has_visual_cards
            and prev_obs.slot1_item
            and prev_obs.queue_occupied > 0
            and cur_crop is not None
            and poll_cache["slot1_crop"] is not None
        ):
            vis_occ = _count_occupied_queue_slots_visual_fac(obs_frame.frame_bgr)
            if (
                vis_occ == prev_obs.queue_occupied
                and frame_mad(cur_crop, poll_cache["slot1_crop"]) < 4.0
            ):
                return prev_obs

        obs_slot1: str | None = None
        obs_slots: list[str | None] | None = None
        obs_map: dict[str, int] = {}
        matched_cnt = 0
        if templates:
            obs_slots = identify_queue_slots_self_referenced(
                obs_frame.frame_bgr,
                templates,
                prepared_templates=prepared_templates,
            )
            obs_slot1 = obs_slots[0] if obs_slots else None
            for s_it in obs_slots:
                if s_it is not None:
                    obs_map[s_it] = obs_map.get(s_it, 0) + 1
                    matched_cnt += 1
        else:
            obs_map = parse_named_counts(
                ocr_roi(
                    ctx,
                    obs_frame,
                    FACTORY_QUEUE_ROI,
                    roi_name="factory_queue",  # type: ignore[arg-type]
                )
            )
            obs_slot1 = next(iter(obs_map.keys()), None)
            matched_cnt = sum(obs_map.values())
        occ = min(
            DEFAULT_FACTORY_QUEUE_CAPACITY,
            max(matched_cnt, _observed_queue_occupied_fac(ctx, obs_frame)),
        )
        # 仅当队首变更/未知或尚无倒计时记录时才读第 1 槽倒计时 OCR，避免 5s 轮询重复 OCR
        need_cd_ocr = (
            occ > 0
            and (
                obs_slot1 is None
                or obs_slot1 != prev_obs.slot1_item
                or occ != prev_obs.queue_occupied
                or prev_obs.slot1_remaining_s is None
            )
        )
        if need_cd_ocr:
            cd_text = " ".join(
                line.text.strip()
                for line in ocr_roi(
                    ctx,
                    obs_frame,
                    FACTORY_SLOT1_COUNTDOWN_ROI,
                    roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                )
            )
            cd_raw = parse_duration_seconds(cd_text) if cd_text.strip() else 0
            cd1 = float(cd_raw) if cd_raw > 0 else None
        elif occ <= 0:
            cd1 = None
        else:
            cd1 = prev_obs.slot1_remaining_s
        out_obs = Slot1Observation(
            slot1_item=obs_slot1,
            queue_occupied=occ,
            slot_items=obs_slots,
            bldg_in_progress=obs_map,
            slot1_remaining_s=cd1,
        )
        poll_cache["obs"] = out_obs
        poll_cache["slot1_crop"] = cur_crop
        return out_obs

    def _capture_next() -> CapturedFrame:
        return capture_frame(ctx)  # type: ignore[arg-type]

    return probe_and_drain_non_empty_slot1(
        ctx,
        state,
        frame=frame,
        initial_observation=init_obs,
        effective_instant_items=effective_instant_items,
        prior_observed=prior_observed,
        newly_observed_instant=newly_observed_instant,
        observe_frame=_observe,
        capture_next_frame=_capture_next,
        confirm_instant_permanent=lambda item: _confirm_instant_permanent_fac(
            ctx, state, item
        ),
        confirm_long_non_instant=lambda item, dur_s: _confirm_long_non_instant_fac(
            ctx, state, item, dur_s
        ),
        queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
        probe_timeout_s=probe_timeout_s,
        poll_interval_s=poll_interval_s,
    )


def _reconcile_queue_delta_and_credit_stock_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    building: str,
    observed_queue_slots: tuple[str, ...],
    slot1_remaining_s: float | None,
    claimed_finished: bool,
    working_inventory: dict[str, int],
    mark_dirty_on_drift: bool = False,
) -> Any:
    """统一执行队列差值完工结算并将新入库件数同步回写工作库存与共享账本。"""
    reconciliation = reconcile_building_visit_queue_delta(
        state,
        building=building,
        observed_queue_slots=observed_queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        now_ms=ctx.now_ms(),
        claimed_finished=claimed_finished,
        recipes=ctx.recipes,
    )
    if mark_dirty_on_drift and reconciliation.drift_detected:
        state.dynamic.dirty_reason = reconciliation.drift_reason
    for it_name, credited in reconciliation.credited_counts.items():
        if credited > 0:
            working_inventory[it_name] = max(
                0, working_inventory.get(it_name, 0) + credited
            )
            if ctx.ledger is not None:
                ctx.ledger.observe_live_stock(it_name, working_inventory[it_name])
    return reconciliation


def _compute_max_affordable_fac(
    node: RecipeNode,
    stock: Mapping[str, int],
    reserved: Mapping[str, int] | None = None,
) -> int:
    """严格按实测可用原料（扣除预留）计算可生产件数上限，绝不多算触发缺料弹窗。"""
    res_map = reserved or {}
    affordable: int | None = None
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        avail = max(0, int(stock.get(ing_name, 0)) - int(res_map.get(ing_name, 0)))
        possible = avail // int(req_qty)
        affordable = possible if affordable is None else min(affordable, possible)
    return max(0, affordable if affordable is not None else 0)


def _is_live_instant_batch_enabled_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """批量秒产连点仅在真机非脚本窗口或显式启用批量秒产模式下生效，脚本离线帧序列保持逐次路径。"""
    if bool(getattr(ctx, "instant_batch_craft_enabled", False)):
        return True
    ports = getattr(ctx, "ports", None)
    return ports is not None and not hasattr(ports.window, "_frames")


def _sample_instant_paced_interval_s_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> float:
    """定拍稳点秒产单次点击间隔：真机在 `DEFAULT_INSTANT_PACED_INTERVAL_S` 随机；离线/`jitter_scale==0` 固定中值 0.6s。"""
    low, high = DEFAULT_INSTANT_PACED_INTERVAL_S
    mid = (low + high) / 2.0
    ports = getattr(ctx, "ports", None)
    driver = getattr(ports, "input_driver", None) if ports is not None else None
    cfg = getattr(driver, "config", None)
    jitter_scale = getattr(cfg, "jitter_scale", None)
    if jitter_scale is not None and float(jitter_scale) == 0.0:
        return mid
    if not _is_live_rhythm_fac(ctx):
        return mid
    rng = getattr(driver, "rng", None)
    if rng is not None and hasattr(rng, "uniform"):
        return float(rng.uniform(low, high))
    return random.uniform(low, high)


def _instant_craft_pause_fac(ctx: TaskExecutionContext | CycleContext) -> bool:
    """秒产批量连点节流停顿：优先使用输入驱动 `sleep_instant_craft_interval`，否则 200ms 软抢占可打断等待。

    返回 True 表示命中软抢占。
    """
    ports = require_ports(ctx)  # type: ignore[arg-type]
    driver = getattr(ports, "input_driver", None)
    sleep_fn = getattr(driver, "sleep_instant_craft_interval", None)
    if callable(sleep_fn):
        sleep_fn()
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        return bool(ctx.should_preempt())
    return sleep_preemptible(ctx, 0.20)


def _select_recipe_slot_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    is_instant_mode: bool,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    already_selected: bool = False,
) -> None:
    """确保配方格已选中（`already_selected=True` 时跳过重复 `select_recipe` 点击，免冗余滚动与 OCR）。"""
    if already_selected:
        return
    bldg_recipes = (
        list(ordered_recipes)
        if ordered_recipes is not None
        else ordered_recipes_for_building(ctx.recipes, official_name)
    )
    slot_idx = resolve_recipe_slot_index(
        node,
        ordered_recipes=bldg_recipes,
        fallback_idx=slot_fallback_idx,
    )
    state_ref = scroll_state if scroll_state is not None else {"row3": False}
    if slot_idx >= 10:
        if not state_ref.get("row3", False):
            _safe_drag_fac(
                ctx,
                FACTORY_RECIPE_SCROLL_FROM_PT[0],
                FACTORY_RECIPE_SCROLL_FROM_PT[1],
                FACTORY_RECIPE_SCROLL_TO_PT[0],
                FACTORY_RECIPE_SCROLL_TO_PT[1],
                label=f"stage4:scroll_recipe_row3:{official_name}",
            )
            state_ref["row3"] = True
        col = (slot_idx - 10) % len(FACTORY_RECIPE_SLOT_XS)
        slot_pt = (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[1])
    else:
        if state_ref.get("row3", False) and slot_idx < 5:
            _safe_drag_fac(
                ctx,
                FACTORY_RECIPE_SCROLL_TO_PT[0],
                FACTORY_RECIPE_SCROLL_TO_PT[1],
                FACTORY_RECIPE_SCROLL_FROM_PT[0],
                FACTORY_RECIPE_SCROLL_FROM_PT[1],
                label=f"stage4:scroll_recipe_top:{official_name}",
            )
            state_ref["row3"] = False
        if state_ref.get("row3", False) and 5 <= slot_idx < 10:
            slot_pt = (
                FACTORY_RECIPE_SLOT_XS[slot_idx - 5],
                FACTORY_RECIPE_SLOT_YS[0],
            )
        else:
            col = slot_idx % len(FACTORY_RECIPE_SLOT_XS)
            row = (slot_idx // len(FACTORY_RECIPE_SLOT_XS)) % len(
                FACTORY_RECIPE_SLOT_YS
            )
            slot_pt = (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[row])

    _safe_click_fac(
        ctx,
        slot_pt[0],
        slot_pt[1],
        label=f"stage4:select_recipe:{official_name}:{node.item}",
        safe_radius_px=4.0,
        settle_s=0.05 if is_instant_mode else None,
    )


def _apply_batch_instant_stock_delta_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    node: RecipeNode,
    official_name: str,
    delta: int,
    *,
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    instant_restocked: dict[str, int],
) -> dict[str, int]:
    """按实测批量秒产入库增量 `delta` 精确同步工作库存、共享账本、动态进度账本与空槽（落盘）。

    原料按 `delta * req_qty` 同步扣减，秒产成品按 `delta` 入库；绝不虚构超产或负数。
    """
    step_deltas: dict[str, int] = {node.item: delta}
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        used = delta * int(req_qty)
        working_inventory[ing_name] = max(
            0, working_inventory.get(ing_name, 0) - used
        )
        step_deltas[ing_name] = step_deltas.get(ing_name, 0) - used
        if state is not None:
            state.dynamic.stock[ing_name] = max(
                0, state.dynamic.stock.get(ing_name, 0) - used
            )
    working_inventory[node.item] = working_inventory.get(node.item, 0) + delta
    instant_restocked[node.item] = instant_restocked.get(node.item, 0) + delta
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta(
            step_deltas,
            free_slots_patch={official_name: DEFAULT_FACTORY_QUEUE_CAPACITY},
            notify_factory_progress=False,
        )
    if state is not None:
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=delta,
            observed_queue_slots=(),
            deduct_ingredients=False,
        )
        persist_factory_progress_state(ctx, state)
    free_slots_by_building[official_name] = DEFAULT_FACTORY_QUEUE_CAPACITY
    return step_deltas


def _record_first_pass_building_scan_fac(
    ctx: TaskExecutionContext | CycleContext,
    state: Any,
    *,
    official_name: str,
    level: int | None,
    bldg_stock: Mapping[str, int],
    bldg_in_progress: Mapping[str, int],
    slot_items: Sequence[str | None] | None,
    slot1_remaining_s: float | None,
    bldg_unlocked: Collection[str],
    working_inventory: Mapping[str, int],
) -> None:
    """首遍印刷体详情卡建账：将本厂库存/在产队列/解锁清单同步写入共享动态账本。"""
    if state is None:
        return

    # 1. 精确库存（含详情卡观测到的农作物原料）
    state.dynamic.stock.update({str(k): max(0, int(v)) for k, v in bldg_stock.items()})
    for item_name, qty in working_inventory.items():
        node = ctx.recipes.get(str(item_name))
        if node is not None and node.category == "crop":
            state.dynamic.stock[str(item_name)] = max(0, int(qty))

    # 2. 6 槽在产队列（非绿格离线回退路径按 bldg_in_progress 展开）
    if slot_items is not None:
        queue_slots = tuple(s for s in slot_items if s is not None)
    else:
        expanded: list[str] = []
        for item_name, qty in bldg_in_progress.items():
            expanded.extend([str(item_name)] * max(0, int(qty)))
        queue_slots = tuple(expanded[:DEFAULT_FACTORY_QUEUE_CAPACITY])

    now_scan_ms = ctx.now_ms()
    next_claim_ms = (
        compute_queue_next_claim_at_ms(
            now_ms=now_scan_ms,
            queue_slots=queue_slots,
            slot1_remaining_s=slot1_remaining_s,
            daily=state.daily,
            permanent_instant_items=state.permanent.permanent_instant_items,
            recipes=ctx.recipes,
        )
        if queue_slots
        else None
    )
    state.dynamic.buildings[official_name] = BuildingQueueState(
        official_name=official_name,
        queue_slots=queue_slots,
        slot1_remaining_s=slot1_remaining_s,
        recorded_at_ms=now_scan_ms,
        queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
        level=level,
        next_claim_at_ms=next_claim_ms,
    )

    # 3. 当日解锁清单
    if bldg_unlocked:
        state.daily.unlocked_items_by_building[official_name] = tuple(
            sorted(str(x) for x in bldg_unlocked)
        )

    # 4. 首遍 HUD 7 行基础原料（含第 7 行「海藻」）同步落盘到动态库存，避免遗漏底层原料
    for mat_name in GATHERABLE_RAW_MATERIALS:
        qty = working_inventory.get(mat_name)
        if qty is not None:
            state.dynamic.stock[mat_name] = max(0, int(qty))
    hud_stock: dict[str, int] = {}
    _merge_hud_basic_materials_into_inventory_fac(ctx, hud_stock)
    state.dynamic.stock.update(hud_stock)


async def _append_observed_instant_items(
    ctx: TaskExecutionContext | CycleContext,
    items: Sequence[str],
) -> None:
    clean_items = sorted({str(x).strip() for x in items if str(x).strip()})
    if not clean_items:
        return
    legacy = _legacy_ctx_fac(ctx)
    if ctx.sink is not None:
        saved_ledger = dict(
            await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                clean_items,
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),  # type: ignore[arg-type]
            )
        )
        ctx.daily_ledger = saved_ledger
        if legacy is not None and legacy is not ctx:
            legacy.daily_ledger = saved_ledger
    else:
        dl = dict(ctx.daily_ledger or {})
        existing = list(dl.get("observedInstantItems") or ())
        merged = sorted(set(existing) | set(clean_items))
        dl["observedInstantItems"] = merged
        ctx.daily_ledger = dl
        if legacy is not None and legacy is not ctx:
            legacy.daily_ledger = dl


def check_recipe_detail_precondition(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    node: RecipeNode | None = None,
    live_calibrated_items: set[str] | None = None,
    working_stock: dict[str, int] | None = None,
    mandatory_gap_ref: dict[str, int] | None = None,
    working_stock_is_raw: bool = False,
) -> Literal["ok", "stock_cap", "shortage", "already_satisfied"]:
    """排产前详情卡实时 OCR 双重准入校验（ADR-0001 / ADR-0012）：实时覆写实机 owned 库存真值，库存达上限、刚性缺口已由实机库存满足或原料不足时绝不盲点生产。"""
    detail_lines = ocr_roi(
        ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail"  # type: ignore[arg-type]
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"  # type: ignore[arg-type]
        )
    if not detail_lines:
        return "ok"

    ing_names = {ing for ing, _ in node.ingredients} if node is not None else set()

    for line in detail_lines:
        txt = line.text.strip()
        if not txt:
            continue
        stock_m = re.search(r"库存\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt)
        if stock_m:
            cur_qty = int(stock_m.group(1))
            cap_qty = int(stock_m.group(2))
            is_stock_capped = cap_qty > 0 and cur_qty >= cap_qty
            should_calibrate = node is not None and (
                live_calibrated_items is None
                or node.item not in live_calibrated_items
                or (working_stock_is_raw and is_stock_capped)
            )
            if should_calibrate and node is not None:
                if live_calibrated_items is not None:
                    live_calibrated_items.add(node.item)
                if ctx.ledger is not None and ctx.observe_live_stock(node.item, cur_qty):
                    if working_stock is not None and not working_stock_is_raw:
                        res_inv = _reserved_inventory_fac(ctx)
                        working_stock[node.item] = max(
                            0, cur_qty - res_inv.get(node.item, 0)
                        )
                    if mandatory_gap_ref is not None and ctx.ledger.gap_plan is not None:
                        new_net_gap = max(
                            0,
                            int(ctx.ledger.gap_plan.factory_net_gaps.get(node.item, 0)),
                        )
                        mandatory_gap_ref[node.item] = new_net_gap
                        if new_net_gap <= 0:
                            return "already_satisfied"
                if working_stock is not None and working_stock_is_raw:
                    working_stock[node.item] = max(0, cur_qty)
            if is_stock_capped:
                return "stock_cap"
            continue
        if "已达上限" in txt:
            return "stock_cap"
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
            is_shortage = need > 0 and owned < need
            if node is not None:
                matched_ing = ""
                for cand_ing in ing_names:
                    if cand_ing in txt:
                        matched_ing = cand_ing
                        break
                if not matched_ing and len(node.ingredients) == 1:
                    matched_ing = node.ingredients[0][0]
                should_calibrate_ing = bool(matched_ing) and (
                    live_calibrated_items is None
                    or matched_ing not in live_calibrated_items
                    or (working_stock_is_raw and is_shortage)
                )
                if should_calibrate_ing:
                    if live_calibrated_items is not None:
                        live_calibrated_items.add(matched_ing)
                    if ctx.ledger is not None and ctx.observe_live_stock(matched_ing, owned):
                        if working_stock is not None and not working_stock_is_raw:
                            res_inv = _reserved_inventory_fac(ctx)
                            working_stock[matched_ing] = max(
                                0, owned - res_inv.get(matched_ing, 0)
                            )
                    if working_stock is not None and working_stock_is_raw:
                        working_stock[matched_ing] = max(0, owned)
            if is_shortage:
                return "shortage"
    return "ok"


_FACTORY_COLLECT_DESCRIPTOR = TaskDescriptor(
    task_id="island.factory:collect",
    display_name="工厂收货建账",
    role=TaskRole.BOOTSTRAP,
    default_order=40,
    finish_scope=FinishScope.CYCLE,
    preemptible=True,
    watched_config_paths=(
        ("island", "factory", "enabled"),
        ("island", "factory", "gain"),
        ("island", "factory", "disabledFactories"),
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FACTORY_SNAPSHOT,
            scope=FactScope.WAVE,
            description="常驻生产建筑库存、在产队列、空闲槽位与实测秒产快照",
        ),
    ),
    leaves_clean_hud=True,
)

_FACTORY_PRODUCE_DESCRIPTOR = TaskDescriptor(
    task_id="island.factory:produce",
    display_name="工厂排产",
    role=TaskRole.PRODUCER,
    default_tier=PriorityTier.P2,
    default_order=20,
    finish_scope=FinishScope.CYCLE,
    supplies_categories=("crafted",),
    preemptible=True,
    watched_config_paths=(
        ("island", "factory", "enabled"),
        ("island", "factory", "produce"),
        ("island", "factory", "demandProduce"),
        ("island", "factory", "demandPriority"),
        ("island", "factory", "keepStock"),
        ("island", "factory", "freshWaterStock"),
        ("island", "factory", "disabledFactories"),
        ("island", "factory", "seedRestock"),
        ("island", "factory", "seedStockMin"),
        ("island", "factory", "seedStock"),
        ("island", "factory", "arsenalStock"),
    ),
    requires_facts=(
        FactRequirement(
            fact_key=FACT_FACTORY_SNAPSHOT,
            hard=True,
            description="工厂收货建账产出的波次级建筑/库存/在产/空闲槽位快照",
        ),
        FactRequirement(
            fact_key=FACT_BASIC_FIXED_REDUCTION,
            hard=False,
            description="每日固定减时校准事实（软依赖：缺失或降级时按默认配方耗时安全继续）",
        ),
        FactRequirement(
            fact_key="island.farm:plots",
            hard=False,
            description="农田收割建账快照（软依赖：农田开启时先收熟田建账，使选种厂三层分配精准感知农作物实时库存与红条满仓）",
        ),
    ),
    leaves_clean_hud=True,
)


def _withdraw_factory_panel_common(
    ctx: TaskExecutionContext,
    *,
    shortage_label: str,
    close_label: str,
) -> None:
    """工厂系列任务共享幂等撤退：已在干净 HUD 直接返回，优先关闭缺料弹窗，否则点击红返关闭工厂面板。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    if ctx.ports is None:
        return
    frame = capture_frame(ctx)  # type: ignore[arg-type]
    if _is_frame_clean_hud_fac(ctx, frame):
        return
    if _dismiss_shortage_modal_fac(ctx, frame, label=shortage_label):
        after = capture_frame(ctx)  # type: ignore[arg-type]
        if _is_frame_clean_hud_fac(ctx, after):
            return
    _safe_click_fac(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label=close_label,
    )


def _claim_visible_bubble_before_leave_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame | None,
    *,
    official_name: str,
    collect_allowed: bool = True,
    label_prefix: str = "task_produce",
) -> CapturedFrame | None:
    """切换工厂或关闭面板前顺手收取当前画面可见的 `可领取` 气泡（纯 UI 动作，绝不参与任何判类）。

    严格最多点 1 下（不循环）：无气泡则 0 点击直接返回；有气泡则点 1 下收起并重拍一帧返回。
    """
    if not collect_allowed or frame is None:
        return frame
    claim_lines = ocr_roi(
        ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
    )
    claim_text = "".join(line.text for line in claim_lines)
    if ("可领取" not in claim_text) and ("领取" not in claim_text):
        return frame
    base_settle = _post_click_settle_s_fac(ctx)
    settle_s = max(0.35, base_settle) if _is_live_rhythm_fac(ctx) else base_settle
    clicked = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=f"{label_prefix}:claim_before_leave:{official_name}",
        safe_radius_px=4.0,
        settle_s=settle_s,
    )
    if not clicked:
        return frame
    return capture_frame(ctx)  # type: ignore[arg-type]


def _step_factory_ring_common(
    ctx: TaskExecutionContext | CycleContext,
    direction: str = "prev",
    *,
    frame: CapturedFrame,
    panel_verified: bool = True,
    stage_prefix: str = "stage1",
) -> bool:
    if direction != "next":
        _safe_click_fac(
            ctx,
            FACTORY_PREV_ARROW_PT[0],
            FACTORY_PREV_ARROW_PT[1],
            label=f"{stage_prefix}:factory_prev_arrow",
            safe_radius_px=6.0,
        )
        # 切厂已移动基地地图视口，退回主界面后不再处于装备厂基准镜头，必须失效复位缓存
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
        return True
    stepped = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_next_arrow",
        expected_pt=FACTORY_NEXT_ARROW_PT,
        panel_verified=panel_verified,
        label=f"{stage_prefix}:factory_next_arrow",
        safe_radius_px=6.0,
    )
    if stepped:
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
    return stepped


def _open_start_factory_common(
    ctx: TaskExecutionContext | CycleContext,
    *,
    stage_prefix: str,
) -> tuple[CapturedFrame, str | None, int | None, str]:
    """点击起点金属厂入口进入面板：若首击命中待领成品气泡导致标题为空，自动补点第 2 下；仍未打开则尝试选种厂备选入口。"""
    _safe_click_fac(
        ctx,
        START_FACTORY_PT[0],
        START_FACTORY_PT[1],
        label=f"{stage_prefix}:open_start_factory",
    )
    frame = capture_frame(ctx)  # type: ignore[arg-type]
    _dismiss_shortage_modal_fac(ctx, frame)
    title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
    official_name, level, raw_title = parse_factory_title(title_lines)

    if official_name is None and not raw_title:
        _safe_click_fac(
            ctx,
            START_FACTORY_PT[0],
            START_FACTORY_PT[1],
            label=f"{stage_prefix}:open_start_factory_retry",
        )
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
        official_name, level, raw_title = parse_factory_title(title_lines)

    if official_name is None and not raw_title:
        for attempt_idx in range(2):
            suffix = "_retry" if attempt_idx > 0 else ""
            _safe_click_fac(
                ctx,
                FALLBACK_START_FACTORY_PT[0],
                FALLBACK_START_FACTORY_PT[1],
                label=f"{stage_prefix}:open_fallback_factory{suffix}",
            )
            frame = capture_frame(ctx)  # type: ignore[arg-type]
            _dismiss_shortage_modal_fac(ctx, frame)
            title_lines = ocr_roi(
                ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"  # type: ignore[arg-type]
            )
            official_name, level, raw_title = parse_factory_title(title_lines)
            if official_name is not None or raw_title:
                break

    return frame, official_name, level, raw_title


_DIRECT_ENTRY_MISSED_KEYS: set[tuple[int, str, tuple[float, float]]] = set()


def enter_factory_ring_to_building(
    ctx: TaskExecutionContext | CycleContext,
    target_official_name: str,
    *,
    stage_prefix: str,
    max_ring_steps: int = 15,
    direct_entry_pt: tuple[float, float] | None = None,
) -> tuple[CapturedFrame | None, int | None, str, str]:
    """从干净主界面进入工厂面板并定位目标单座建筑。

    若提供 `direct_entry_pt`（例如装备厂 HUD 复位后选种厂白色粮仓固定坐标 `(285, 1280)`）且处于实机模式，
    则先单点直达该建筑（1 步到位，无需按 9 次 `<` 箭头绕行全厂环）；若未命中目标建筑则记录本次账号直达失配
    避免同会话重复误点，并自动回退到 `_open_start_factory_common` + `_factory_loop_direction(ctx)`（默认左侧 `<` 箭头）兜底定位。
    """
    _ensure_stage1_camera_reset_fac(ctx)
    ports = getattr(ctx, "ports", None)
    force_direct = bool(ctx.get_module_output("_factory_force_direct_entry"))
    is_live_window = ports is not None and not hasattr(ports.window, "_frames")
    direct_miss_key = (
        (
            int(getattr(ctx, "account_id", 0)),
            str(target_official_name),
            (round(float(direct_entry_pt[0]), 1), round(float(direct_entry_pt[1]), 1)),
        )
        if direct_entry_pt is not None
        else None
    )
    ctx_missed_raw = ctx.get_module_output("_factory_direct_entry_missed_keys")
    ctx_missed: set[tuple[int, str, tuple[float, float]]] = (
        set(ctx_missed_raw) if isinstance(ctx_missed_raw, (set, frozenset, list, tuple)) else set()
    )
    already_missed = (
        direct_miss_key is not None
        and not force_direct
        and (
            direct_miss_key in ctx_missed
            or (is_live_window and direct_miss_key in _DIRECT_ENTRY_MISSED_KEYS)
        )
    )
    use_direct = (
        direct_entry_pt is not None
        and not already_missed
        and (force_direct or is_live_window)
    )
    frame: CapturedFrame | None = None
    official_name: str | None = None
    level: int | None = None
    raw_title = ""

    if use_direct and direct_entry_pt is not None:
        _safe_click_fac(
            ctx,
            direct_entry_pt[0],
            direct_entry_pt[1],
            label=f"{stage_prefix}:open_direct_building",
        )
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(
            ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"  # type: ignore[arg-type]
        )
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name == target_official_name:
            return frame, level, raw_title, ""
        # 实机建筑布局因账号而异：直达坐标未命中目标建筑时记忆失配，本会话后续直接走标准起始厂避免重复误点
        if direct_miss_key is not None:
            ctx_missed.add(direct_miss_key)
            ctx.set_module_output("_factory_direct_entry_missed_keys", ctx_missed)
            if is_live_window:
                _DIRECT_ENTRY_MISSED_KEYS.add(direct_miss_key)
        if official_name is None:
            # 未进入工厂面板（如误点到空地或农田）：若非干净主界面先安全收起，再走标准起始厂兜底
            if not _is_frame_clean_hud_fac(ctx, frame):
                hud_res = None
                if ports is not None:
                    try:
                        hud_res = ports.vision.check_clean_hud(frame.frame_bgr)
                    except RuntimeError:
                        hud_res = None
                if hud_res is not None and hud_res.has_red_back_button:
                    _safe_click_fac(
                        ctx,
                        RED_BACK_PT[0],
                        RED_BACK_PT[1],
                        label=f"{stage_prefix}:direct_miss_red_back",
                    )
                else:
                    _safe_click_fac(
                        ctx,
                        447.0,
                        320.0,
                        label=f"{stage_prefix}:direct_miss_dismiss",
                    )
            frame, official_name, level, raw_title = _open_start_factory_common(
                ctx, stage_prefix=stage_prefix
            )
    else:
        frame, official_name, level, raw_title = _open_start_factory_common(
            ctx, stage_prefix=stage_prefix
        )

    if official_name is None:
        return frame, level, raw_title, f"未能进入起始工厂面板以定位{target_official_name}"
    if official_name == target_official_name:
        return frame, level, raw_title, ""
    loop_direction = _factory_loop_direction(ctx)
    for _ in range(max(0, int(max_ring_steps))):
        if not _step_factory_ring_common(
            ctx,
            loop_direction,
            frame=frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            break
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name == target_official_name:
            return frame, level, raw_title, ""
        if official_name is None and not raw_title:
            break
    return frame, level, raw_title, f"未定位到{target_official_name}"


def withdraw_factory_panel(
    ctx: TaskExecutionContext | CycleContext,
    *,
    shortage_label: str,
    close_label: str,
) -> None:
    """公共幂等规范撤退回干净主界面。"""
    _withdraw_factory_panel_common(
        ctx,
        shortage_label=shortage_label,
        close_label=close_label,
    )


def click_factory_recipe_slot(
    ctx: TaskExecutionContext | CycleContext,
    col: int,
    row: int,
    *,
    label: str,
) -> None:
    """安全点击工厂面板指定行列的配方槽位。"""
    _safe_click_fac(
        ctx,
        FACTORY_RECIPE_SLOT_XS[col],
        FACTORY_RECIPE_SLOT_YS[row],
        label=label,
        safe_radius_px=4.0,
    )


def claim_factory_claimable_bubble(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str,
    summary: str = "选种厂收取待领种子气泡",
) -> tuple[bool, CapturedFrame, ActionEvidence | None]:
    """检测并安全收取工厂面板右上角待领气泡，附带库存增量正交证据。"""
    claim_lines = ocr_roi(ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable")  # type: ignore[arg-type]
    claim_text = "".join(line.text for line in claim_lines)
    if "可领取" not in claim_text and "领取" not in claim_text:
        return False, frame, None
    pre_detail = parse_factory_detail_stock(
        ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
    )
    pre_total = sum(pre_detail.values())
    clicked = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
    )
    if not clicked:
        return False, frame, None
    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    post_detail = parse_factory_detail_stock(
        ocr_roi(ctx, post_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
    )
    post_total = sum(post_detail.values())
    if post_total > pre_total:
        return (
            True,
            post_frame,
            ActionEvidence(
                kind="factory_claim_stock_delta",
                summary=summary,
                before=pre_total,
                after=post_total,
                delta=post_total - pre_total,
                frame_id=post_frame.frame_id,
            ),
        )
    return False, frame, None


class FactoryCollectTask(BaseAutonomousTask):
    """常驻生产建筑 `< / >` 动态闭环收货建账自治任务单元（`island.factory:collect`）。"""

    descriptor: TaskDescriptor = _FACTORY_COLLECT_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        fac_cfg = _resolve_projection_fac(view).factory
        if not fac_cfg.enabled:
            return TaskEligibility.disabled("网页配置工厂总开关未开启")
        return TaskEligibility.runnable()

    @_factory_human_yield_guard
    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        proj = _resolve_projection_fac(ctx)
        if not proj.factory.enabled:
            return EntryVerificationResult.failed(
                "网页配置工厂总开关未开启", target_name="工厂"
            )

        # 动态账本干净、全厂未到期且无可造工作时 0 点击跳过收货建账（保留全部 next_claim_at_ms）
        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        if (
            state.dynamic.calibrated
            and state.dynamic.dirty_reason is None
            and state.dynamic.buildings
        ):
            from backend.engine.modules.island.factory_unified import (
                evaluate_produce_skip_decision,
            )

            skip_check = evaluate_produce_skip_decision(ctx, state, proj=proj)
            if skip_check.should_skip and skip_check.short_circuit_kind == "progress_skip":
                return EntryVerificationResult.ok(
                    target_name="工厂",
                    ocr_summary="progress_skip",
                    panel_session={
                        "short_circuit": "progress_skip",
                        "next_wakeup_ms": skip_check.next_wakeup_ms,
                        "skipped_reason": skip_check.reason,
                    },
                )

        _ensure_stage1_camera_reset_fac(ctx)
        frame, official_name, level, raw_title = _open_start_factory_common(
            ctx, stage_prefix="task_collect"
        )
        if official_name is None:
            bad_label = raw_title or "未知生产建筑#1"
            reason = (
                f"点击生产建筑入口后未能识别合法常驻工厂标题（OCR={raw_title!r}），"
                "进场正交验真失败"
            )
            if ctx.safety is not None:
                await ctx.safety.report_building_degraded(
                    bad_label,
                    module_card="工厂",
                    reason=reason,
                    stage="task_factory_collect",
                    frame_bgr=frame.frame_bgr,
                )
            return EntryVerificationResult.failed(
                reason,
                target_name="工厂",
                ocr_summary=raw_title,
                frame_id=frame.frame_id,
            )
        return EntryVerificationResult.ok(
            target_name=official_name,
            ocr_summary=raw_title,
            frame_id=frame.frame_id,
            panel_session={
                "initial_entry": (frame, official_name, level, raw_title),
            },
        )

    @_factory_execute_guard
    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        proj = _resolve_projection_fac(ctx)

        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        _, prior_observed_set, effective_instant_items = _resolve_effective_instant_items(ctx)
        _enrich_instant_items_from_daily_fac(ctx, state, effective_instant_items)
        first_pass = (not state.dynamic.calibrated) or (
            state.dynamic.dirty_reason is not None
        )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        if str(ps.get("short_circuit") or "") == "progress_skip":
            prev_factories_sc: dict[str, FactoryBuildingSnapshot] = (
                _resolve_factory_snapshots_fac(ctx)
            )
            sc_factories: dict[str, FactoryBuildingSnapshot] = dict(prev_factories_sc)
            sc_free_slots: dict[str, int] = {}
            sc_in_prog: dict[str, int] = {}
            sc_unlocked: dict[str, frozenset[str]] = {
                b: frozenset(items)
                for b, items in state.daily.unlocked_items_by_building.items()
                if items
            }
            for b_name, b_state in state.dynamic.buildings.items():
                b_in_prog: dict[str, int] = {}
                for s_it in b_state.queue_slots:
                    b_in_prog[s_it] = b_in_prog.get(s_it, 0) + 1
                    sc_in_prog[s_it] = sc_in_prog.get(s_it, 0) + 1
                free_cnt = max(0, b_state.queue_capacity - len(b_state.queue_slots))
                sc_free_slots[b_name] = free_cnt
                old_snap = sc_factories.get(b_name)
                sc_factories[b_name] = FactoryBuildingSnapshot(
                    official_name=b_name,
                    short_name=normalize_factory_to_short(b_name),
                    level=(
                        b_state.level
                        if b_state.level is not None
                        else (old_snap.level if old_snap else None)
                    ),
                    claimed_finished=False,
                    stock=dict(old_snap.stock) if old_snap else {},
                    in_progress=b_in_prog,
                    queue_occupied=len(b_state.queue_slots),
                    queue_capacity=b_state.queue_capacity,
                    free_slots=free_cnt,
                    observed_instant_items=old_snap.observed_instant_items if old_snap else (),
                    stock_cap=old_snap.stock_cap if old_snap else None,
                )
            sc_stock = dict(state.dynamic.stock)
            _merge_hud_basic_materials_into_inventory_fac(ctx, sc_stock)
            snapshot_fact_sc = {
                "factories": sc_factories,
                "visited_buildings": tuple(state.dynamic.buildings.keys()),
                "observed_instant_items": frozenset(prior_observed_set),
                "free_slots_by_building": sc_free_slots,
                "unlocked_items_by_building": sc_unlocked,
                "stock_cap_by_building": {},
                "seed_stock_cap": None,
                "instant_restocked": {},
                "short_circuited": True,
                "nextWakeupMs": ps.get("next_wakeup_ms"),
            }
            if ctx.fact_store is not None:
                ctx.fact_store.set_fact(
                    FACT_FACTORY_SNAPSHOT,
                    snapshot_fact_sc,
                    scope=FactScope.WAVE,
                    producer_task_id=self.descriptor.task_id,
                    observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                    day_key=ctx.day_key,
                    epoch=ctx.epoch,
                    meta={"visitedBuildings": list(state.dynamic.buildings.keys())},
                )
            ctx.set_module_output("island.factory:collect", snapshot_fact_sc)
            if ctx.ledger is not None:
                ctx.ledger.set_inventory_snapshot(
                    stock=sc_stock,
                    in_progress=sc_in_prog,
                    free_slots_by_building=sc_free_slots,
                    effective_instant_items=effective_instant_items,
                    notify_factory_progress=False,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=(
                    f"工厂进度账本推算全厂未到期且无待排工作，收货建账 0 点击跳过（{ps.get('skipped_reason') or 'progress_skip'}）"
                ),
            )

        initial_entry: tuple[CapturedFrame, str | None, int | None, str] | None = ps.get(
            "initial_entry"
        )

        prev_factories: dict[str, FactoryBuildingSnapshot] = _resolve_factory_snapshots_fac(ctx)
        factories: dict[str, FactoryBuildingSnapshot] = dict(prev_factories)
        visited_order: list[str] = []
        visited_set: set[str] = set()
        observed_instant: set[str] = set()
        prior_observed: set[str] = set(prior_observed_set)
        action_evidences: list[ActionEvidence] = []
        no_change_attempts = 0
        unmet_goal_without_progress = False
        loop_direction = _factory_loop_direction(ctx)
        preempted_now = False
        start_official: str | None = None
        slot1_blocked_buildings: set[str] = set()
        live_calibrated_items: set[str] = set()
        known_instant_restocked: dict[str, int] = {}

        stock_accum: dict[str, int] = dict(state.dynamic.stock)
        if ctx.ledger is not None:
            for it_k, it_v in ctx.ledger.stock.items():
                stock_accum[it_k] = max(0, int(it_v))
        _merge_hud_basic_materials_into_inventory_fac(ctx, stock_accum)
        in_prog_accum: dict[str, int] = (
            dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
        )
        free_slots_accum: dict[str, int] = (
            dict(ctx.ledger.free_slots_by_building) if ctx.ledger is not None else {}
        )
        unlocked_accum: dict[str, frozenset[str]] = {}
        stock_cap_accum: dict[str, int] = {}

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if initial_entry is not None:
                frame, official_name, level, raw_title = initial_entry
                initial_entry = None
            else:
                frame = capture_frame(ctx)  # type: ignore[arg-type]
                _dismiss_shortage_modal_fac(ctx, frame)
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"  # type: ignore[arg-type]
                )
                official_name, level, raw_title = parse_factory_title(title_lines)

            if official_name is None:
                bad_label = raw_title or f"未知生产建筑#{step_idx + 1}"
                if ctx.safety is not None:
                    await ctx.safety.report_building_degraded(
                        bad_label,
                        module_card="工厂",
                        reason=(
                            f"生产建筑 < / > 遍历第 {step_idx + 1} 步未能识别合法常驻工厂标题"
                            f"（OCR={raw_title!r}），已局部降级跳过"
                        ),
                        stage="task_factory_collect",
                        frame_bgr=frame.frame_bgr,
                    )
                if start_official is None and step_idx == 0:
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                if not _step_factory_ring_common(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="task_collect",
                ):
                    break
                continue

            if start_official is None:
                start_official = official_name
            elif official_name == start_official and len(visited_order) >= 1:
                break

            if official_name in visited_set:
                break

            visited_order.append(official_name)
            visited_set.add(official_name)

            if ctx.degradation.is_building_degraded(official_name):
                if ctx.should_preempt():
                    preempted_now = True
                    break
                if not _step_factory_ring_common(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="task_collect",
                ):
                    break
                continue

            policy = proj.factory.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled
                if policy is not None
                else proj.factory.gain_enabled
            )

            claimed_finished = False
            claim_lines = ocr_roi(
                ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
            )
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                pre_claim_detail = parse_factory_detail_stock(
                    ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
                )
                pre_claim_total = sum(pre_claim_detail.values())
                clicked_claim = _click_verified_fac(
                    ctx,
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"task_collect:claim_factory:{official_name}",
                    safe_radius_px=4.0,
                )
                if clicked_claim:
                    post_claim_frame = capture_frame(ctx)  # type: ignore[arg-type]
                    post_claim_lines = ocr_roi(
                        ctx,
                        post_claim_frame,
                        FACTORY_CLAIMABLE_ROI,
                        roi_name="factory_claimable",  # type: ignore[arg-type]
                    )
                    post_claim_text = "".join(line.text for line in post_claim_lines)
                    post_claim_detail = parse_factory_detail_stock(
                        ocr_roi(
                            ctx,
                            post_claim_frame,
                            FACTORY_DETAIL_ROI,
                            roi_name="factory_detail",  # type: ignore[arg-type]
                        )
                    )
                    post_claim_total = sum(post_claim_detail.values())
                    stock_delta = max(0, post_claim_total - pre_claim_total)
                    bubble_cleared = (
                        ("可领取" not in post_claim_text)
                        and ("领取" not in post_claim_text)
                    )
                    if bubble_cleared or stock_delta > 0:
                        claimed_finished = True
                        frame = post_claim_frame
                        if stock_delta > 0:
                            action_evidences.append(
                                ActionEvidence(
                                    kind="factory_claim_stock_delta",
                                    summary=f"{official_name} 收取待领成品库存+{stock_delta}",
                                    before=pre_claim_total,
                                    after=post_claim_total,
                                    delta=stock_delta,
                                    frame_id=post_claim_frame.frame_id,
                                )
                            )
                        else:
                            action_evidences.append(
                                ActionEvidence(
                                    kind="factory_claimable_bubble_cleared",
                                    summary=f"{official_name} 收取待领成品（可领取气泡消退）",
                                    before=claim_text,
                                    after=post_claim_text or "cleared",
                                    delta=1,
                                    frame_id=post_claim_frame.frame_id,
                                )
                            )
                    else:
                        # 点击可领取后气泡仍残留且库存无变化：严禁虚报收货成功
                        claimed_finished = False
                        no_change_attempts += 1
                        unmet_goal_without_progress = True

            green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
            ordered_bldg_recipes = ordered_recipes_for_building(
                ctx.recipes, official_name
            )
            unscrolled_frame = frame
            latest_panel_frame = frame
            bldg_stock: dict[str, int] = {}
            bldg_stock_cap: int | None = None
            oasis_seed_observed: int | None = None
            slot1_remaining_s: float | None = None
            slot_items: list[str | None] | None = None
            bldg_in_progress: dict[str, int] = {}
            collect_scroll: dict[str, bool] = {"row3": False}
            instant_inspected_items: set[str] = set()
            c_inst_did = False

            # 先零点击判定当前厂是否空队列（没有任何人在排队）：
            # 若为空队列未禁用常规厂，优先把本厂已知秒产全部做完并复核，再采集/落盘本厂数据。
            pre_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
            pre_unlocked_from_green: set[str] = set()
            pre_visual_occ = _observed_queue_occupied_fac(ctx, frame)
            if green_cells and ordered_bldg_recipes:
                for r, c, _gr in green_cells:
                    slot_idx = r * 5 + c
                    if slot_idx >= len(ordered_bldg_recipes):
                        continue
                    rec_node = ordered_bldg_recipes[slot_idx]
                    pre_unlocked_from_green.add(rec_node.item)
                    cell_img = unscrolled_frame.frame_bgr[
                        FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
                        FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                    ]
                    extracted = extract_degreened_recipe_template(cell_img)
                    if extracted is not None:
                        pre_templates.append(
                            (rec_node.item, extracted[0], extracted[1])
                        )
                pre_slot_items = identify_queue_slots_self_referenced(
                    frame.frame_bgr, pre_templates
                )
                pre_queue_occ = max(
                    pre_visual_occ,
                    sum(1 for s_item in pre_slot_items if s_item is not None),
                )
            else:
                pre_q_lines = ocr_roi(
                    ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue"  # type: ignore[arg-type]
                )
                pre_queue_occ = max(
                    pre_visual_occ, sum(parse_named_counts(pre_q_lines).values())
                )

            is_regular_producible = (
                proj.factory.produce_enabled
                and official_name not in EXCLUDED_REGULAR_FACTORY_BUILDINGS
                and (
                    policy is None
                    or (
                        policy.special_mode == "regular"
                        and not policy.is_disabled_for_regular_restock
                        and policy.produce_enabled
                    )
                )
            )
            if (
                is_regular_producible
                and not preempted_now
                and pre_queue_occ == 0
                and official_name not in slot1_blocked_buildings
            ):
                if pre_unlocked_from_green:
                    unlocked_for_c: Collection[str] = pre_unlocked_from_green
                elif unlocked_accum.get(official_name):
                    unlocked_for_c = unlocked_accum[official_name]
                elif state.daily.unlocked_items_by_building.get(official_name):
                    unlocked_for_c = state.daily.unlocked_items_by_building[official_name]
                elif level is not None:
                    unlocked_for_c = {
                        r.item
                        for r in ordered_bldg_recipes
                        if r.unlock_level is None or r.unlock_level <= level
                    }
                else:
                    unlocked_for_c = {r.item for r in ordered_bldg_recipes}
                from backend.engine.modules.island.factory_unified import (
                    resolve_regular_targets_from_projection,
                )

                collect_bldg_targets = resolve_regular_targets_from_projection(
                    proj,
                    ctx.recipes,
                    unlocked_items_by_building={official_name: unlocked_for_c},
                    degradation=ctx.degradation,
                )
                (
                    c_inst_did,
                    _c_inst_delta,
                    c_inst_frame,
                    c_inst_preempted,
                    c_inst_nc,
                ) = _top_up_building_known_instants_in_place_fac(
                    ctx,
                    state,
                    proj=proj,
                    official_name=official_name,
                    ordered_bldg_recipes=ordered_bldg_recipes,
                    bldg_targets=collect_bldg_targets,
                    working_inventory=stock_accum,
                    bldg_stock=bldg_stock,
                    free_slots_by_building=free_slots_accum,
                    slot1_blocked_buildings=slot1_blocked_buildings,
                    live_calibrated_items=live_calibrated_items,
                    instant_restocked=known_instant_restocked,
                    action_evidences=action_evidences,
                    effective_instant_items=effective_instant_items,
                    prior_observed=prior_observed,
                    newly_observed_instant=observed_instant,
                    scroll_state=collect_scroll,
                    allow_unknown_ingredients=bool(first_pass and green_cells),
                    inspected_items=instant_inspected_items,
                    label_prefix="task_collect",
                )
                no_change_attempts += c_inst_nc
                if c_inst_frame is not None:
                    frame = c_inst_frame
                    latest_panel_frame = c_inst_frame
                if c_inst_preempted:
                    preempted_now = True

            if green_cells and ordered_bldg_recipes:
                bldg_unlocked: set[str] = set(pre_unlocked_from_green)
                templates: list[tuple[str, np.ndarray, np.ndarray]] = list(
                    pre_templates
                )
                tenth_unlocked = any(r * 5 + c == 9 for r, c, _ in green_cells)

                if not first_pass:
                    # ADR-0016 次轮 0 点格：零点击绿格模板 + 6 槽同面板自匹配（基于补秒产后最新帧）
                    slot_items = identify_queue_slots_self_referenced(
                        latest_panel_frame.frame_bgr, templates
                    )
                    for s_item in slot_items:
                        if s_item is not None:
                            bldg_in_progress[s_item] = (
                                bldg_in_progress.get(s_item, 0) + 1
                            )
                    queue_occupied = min(
                        DEFAULT_FACTORY_QUEUE_CAPACITY,
                        sum(1 for s_item in slot_items if s_item is not None),
                    )
                    free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)
                    unlocked_accum[official_name] = frozenset(bldg_unlocked)
                else:
                    # 首遍印刷体详情卡建账：补完秒产后采集剩余绿格库存/生产所需原料/原始耗时
                    for r, c, _gr in green_cells:
                        slot_idx = r * 5 + c
                        if slot_idx == 9:
                            tenth_unlocked = True
                        if slot_idx >= len(ordered_bldg_recipes):
                            continue
                        rec_node = ordered_bldg_recipes[slot_idx]
                        bldg_unlocked.add(rec_node.item)
                        if (
                            rec_node.item in instant_inspected_items
                            and rec_node.item in bldg_stock
                            and not collect_scroll["row3"]
                        ):
                            continue

                        _safe_click_fac(
                            ctx,
                            FACTORY_RECIPE_SLOT_XS[c],
                            FACTORY_RECIPE_SLOT_YS[r],
                            label=f"task_collect:inspect_recipe:{official_name}:{rec_node.item}",
                            safe_radius_px=4.0,
                        )
                        latest_panel_frame = capture_frame(ctx)  # type: ignore[arg-type]
                        d_lines = ocr_roi(
                            ctx,
                            latest_panel_frame,
                            FACTORY_DETAIL_ROI,
                            roi_name="factory_detail",  # type: ignore[arg-type]
                        )
                        qty = parse_detail_stock_quantity(d_lines)
                        if qty is not None:
                            bldg_stock[rec_node.item] = max(0, qty)
                        live_cap = parse_detail_stock_cap(d_lines)
                        if live_cap is not None and (
                            bldg_stock_cap is None or live_cap > bldg_stock_cap
                        ):
                            bldg_stock_cap = live_cap
                        if official_name == "选种厂" and oasis_seed_observed is None:
                            ing_lines = ocr_roi(
                                ctx,
                                latest_panel_frame,
                                FACTORY_INGREDIENTS_ROI,
                                roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                            )
                            obs_ing = parse_recipe_ingredient_stocks(ing_lines, rec_node)
                            if "绿洲原种" in obs_ing:
                                oasis_seed_observed = max(0, int(obs_ing["绿洲原种"]))
                                stock_accum["绿洲原种"] = oasis_seed_observed
                        _observe_recipe_detail_ingredients_fac(
                            ctx, latest_panel_frame, rec_node, stock_accum
                        )
                        if rec_node.duration_seconds is None:
                            raw_dur = _read_produce_button_duration_seconds_fac(
                                ctx, latest_panel_frame
                            )
                            if raw_dur is not None and raw_dur > 0:
                                state.daily.base_durations_s[rec_node.item] = raw_dur

                    if len(ordered_bldg_recipes) > 10 and (
                        (level is not None and level > 10) or tenth_unlocked
                    ):
                        _safe_drag_fac(
                            ctx,
                            FACTORY_RECIPE_SCROLL_FROM_PT[0],
                            FACTORY_RECIPE_SCROLL_FROM_PT[1],
                            FACTORY_RECIPE_SCROLL_TO_PT[0],
                            FACTORY_RECIPE_SCROLL_TO_PT[1],
                            label=f"task_collect:scroll_recipe_row3:{official_name}",
                        )
                        scrolled_frame = capture_frame(ctx)  # type: ignore[arg-type]
                        latest_panel_frame = scrolled_frame
                        row3_green = detect_unlocked_green_recipe_cells(
                            scrolled_frame.frame_bgr, row_indices=(1,)
                        )
                        for _r, c, _gr in row3_green:
                            slot_idx = 10 + c
                            if slot_idx >= len(ordered_bldg_recipes):
                                continue
                            rec_node = ordered_bldg_recipes[slot_idx]
                            bldg_unlocked.add(rec_node.item)
                            cell_img = scrolled_frame.frame_bgr[
                                FACTORY_RECIPE_ROW_Y1S[1] : FACTORY_RECIPE_ROW_Y2S[1],
                                FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                            ]
                            extracted = extract_degreened_recipe_template(cell_img)
                            if extracted is not None:
                                templates.append(
                                    (rec_node.item, extracted[0], extracted[1])
                                )
                            _safe_click_fac(
                                ctx,
                                FACTORY_RECIPE_SLOT_XS[c],
                                FACTORY_RECIPE_SLOT_YS[1],
                                label=f"task_collect:inspect_recipe:{official_name}:{rec_node.item}",
                                safe_radius_px=4.0,
                            )
                            latest_panel_frame = capture_frame(ctx)  # type: ignore[arg-type]
                            d_lines = ocr_roi(
                                ctx,
                                latest_panel_frame,
                                FACTORY_DETAIL_ROI,
                                roi_name="factory_detail",  # type: ignore[arg-type]
                            )
                            qty = parse_detail_stock_quantity(d_lines)
                            if qty is not None:
                                bldg_stock[rec_node.item] = max(0, qty)
                            live_cap = parse_detail_stock_cap(d_lines)
                            if live_cap is not None and (
                                bldg_stock_cap is None or live_cap > bldg_stock_cap
                            ):
                                bldg_stock_cap = live_cap
                            if official_name == "选种厂" and oasis_seed_observed is None:
                                ing_lines = ocr_roi(
                                    ctx,
                                    latest_panel_frame,
                                    FACTORY_INGREDIENTS_ROI,
                                    roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                                )
                                obs_ing = parse_recipe_ingredient_stocks(
                                    ing_lines, rec_node
                                )
                                if "绿洲原种" in obs_ing:
                                    oasis_seed_observed = max(
                                        0, int(obs_ing["绿洲原种"])
                                    )
                                    stock_accum["绿洲原种"] = oasis_seed_observed
                            _observe_recipe_detail_ingredients_fac(
                                ctx, latest_panel_frame, rec_node, stock_accum
                            )
                            if rec_node.duration_seconds is None:
                                raw_dur = _read_produce_button_duration_seconds_fac(
                                    ctx, latest_panel_frame
                                )
                                if raw_dur is not None and raw_dur > 0:
                                    state.daily.base_durations_s[
                                        rec_node.item
                                    ] = raw_dur

                    slot_items = identify_queue_slots_self_referenced(
                        latest_panel_frame.frame_bgr, templates
                    )
                    for s_item in slot_items:
                        if s_item is not None:
                            bldg_in_progress[s_item] = (
                                bldg_in_progress.get(s_item, 0) + 1
                            )
                    queue_occupied = min(
                        DEFAULT_FACTORY_QUEUE_CAPACITY,
                        sum(1 for s_item in slot_items if s_item is not None),
                    )
                    free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)
                    unlocked_accum[official_name] = frozenset(bldg_unlocked)
            else:
                detail_lines = ocr_roi(
                    ctx, latest_panel_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"  # type: ignore[arg-type]
                )
                obs_detail_stock = parse_factory_detail_stock(detail_lines)
                for it_name, it_qty in obs_detail_stock.items():
                    bldg_stock.setdefault(it_name, it_qty)
                live_cap = parse_detail_stock_cap(detail_lines)
                if live_cap is not None:
                    bldg_stock_cap = live_cap
                if official_name == "选种厂" and ordered_bldg_recipes:
                    ing_lines = ocr_roi(
                        ctx,
                        latest_panel_frame,
                        FACTORY_INGREDIENTS_ROI,
                        roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                    )
                    obs_ing = parse_recipe_ingredient_stocks(
                        ing_lines, ordered_bldg_recipes[0]
                    )
                    if "绿洲原种" in obs_ing:
                        oasis_seed_observed = max(0, int(obs_ing["绿洲原种"]))
                    inferred_unlocked = {
                        item
                        for item in bldg_stock
                        if item in ctx.recipes
                        and ctx.recipes[item].building_official == "选种厂"
                    }
                    if not inferred_unlocked and level is not None:
                        inferred_unlocked = {
                            node.item
                            for node in ordered_bldg_recipes
                            if node.unlock_level is None or node.unlock_level <= level
                        }
                    if inferred_unlocked:
                        unlocked_accum[official_name] = frozenset(inferred_unlocked)

                queue_lines = ocr_roi(
                    ctx, latest_panel_frame, FACTORY_QUEUE_ROI, roi_name="factory_queue"  # type: ignore[arg-type]
                )
                bldg_in_progress = parse_named_counts(queue_lines)
                queue_occupied = min(
                    DEFAULT_FACTORY_QUEUE_CAPACITY, sum(bldg_in_progress.values())
                )
                free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)

            bldg_observed_instant: list[str] = []
            slot1_lines = ocr_roi(
                ctx,
                latest_panel_frame,
                FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
            )
            slot1_text = " ".join(line.text.strip() for line in slot1_lines)
            if slot1_text:
                rem_secs = parse_duration_seconds(slot1_text)
                slot1_remaining_s = (
                    float(rem_secs) if rem_secs is not None else None
                )
            # 严禁在巡检非空队列时以「可领取」气泡或长耗时尾声 <=5s 误判秒产

            # 次轮 0 点格：6 槽同面板自匹配差值结算完工入库
            if not first_pass and slot_items is not None:
                observed_slots = tuple(s for s in slot_items if s is not None)
                reconciliation = reconcile_building_visit_queue_delta(
                    state,
                    building=official_name,
                    observed_queue_slots=observed_slots,
                    slot1_remaining_s=slot1_remaining_s,
                    now_ms=ctx.now_ms(),
                    claimed_finished=claimed_finished,
                    recipes=ctx.recipes,
                )
                if reconciliation.drift_detected:
                    state.dynamic.dirty_reason = reconciliation.drift_reason
                for it_name, credited in reconciliation.credited_counts.items():
                    if credited > 0:
                        stock_accum[it_name] = max(
                            0, stock_accum.get(it_name, 0) + credited
                        )
                        if ctx.ledger is not None:
                            ctx.ledger.observe_live_stock(
                                it_name, stock_accum[it_name]
                            )

            prev_fac = prev_factories.get(official_name)
            if (
                bldg_stock_cap is None
                and prev_fac is not None
                and prev_fac.stock_cap is not None
            ):
                bldg_stock_cap = prev_fac.stock_cap
            if prev_fac is not None:
                for old_it, old_q in prev_fac.in_progress.items():
                    in_prog_accum[old_it] = max(0, in_prog_accum.get(old_it, 0) - old_q)
            for rec_node in ordered_bldg_recipes:
                in_prog_accum.pop(rec_node.item, None)

            obs_occ_collect = max(
                queue_occupied, _observed_queue_occupied_fac(ctx, latest_panel_frame)
            )
            if obs_occ_collect > 0:
                s1_cand = (
                    slot_items[0]
                    if (slot_items and slot_items[0] is not None)
                    else next(iter(bldg_in_progress.keys()), "")
                )
                s1_is_inst = bool(s1_cand) and (
                    s1_cand in effective_instant_items
                    or s1_cand in state.permanent.permanent_instant_items
                )
                if is_slot1_blocked_by_non_instant(
                    (s1_cand or "__occupied__",), slot1_is_instant=s1_is_inst
                ):
                    slot1_blocked_buildings.add(official_name)
                else:
                    slot1_blocked_buildings.discard(official_name)
            else:
                slot1_blocked_buildings.discard(official_name)

            factories[official_name] = FactoryBuildingSnapshot(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                level=level,
                claimed_finished=claimed_finished,
                stock=bldg_stock,
                in_progress=bldg_in_progress,
                queue_occupied=queue_occupied,
                queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
                free_slots=free_slots,
                observed_instant_items=tuple(bldg_observed_instant),
                stock_cap=bldg_stock_cap,
            )
            if bldg_stock_cap is not None:
                stock_cap_accum[official_name] = bldg_stock_cap
            stock_accum.update(bldg_stock)
            if oasis_seed_observed is not None:
                stock_accum["绿洲原种"] = oasis_seed_observed
            for item_name, qty in bldg_in_progress.items():
                in_prog_accum[item_name] = in_prog_accum.get(item_name, 0) + qty
            free_slots_accum[official_name] = free_slots

            # 首遍建账：将补完秒产后的本厂库存/在产队列/解锁清单/当日耗时基线同步写入共享账本
            if first_pass:
                _record_first_pass_building_scan_fac(
                    ctx,
                    state,
                    official_name=official_name,
                    level=level,
                    bldg_stock=bldg_stock,
                    bldg_in_progress=bldg_in_progress,
                    slot_items=slot_items,
                    slot1_remaining_s=slot1_remaining_s,
                    bldg_unlocked=bldg_unlocked if green_cells and ordered_bldg_recipes else set(),
                    working_inventory=stock_accum,
                )
            if c_inst_did:
                persist_factory_progress_state(ctx, state)

            # 安全检查点：建筑切换边界检测内层软抢占信号
            if preempted_now or ctx.should_preempt():
                preempted_now = True
                break

            if not _step_factory_ring_common(
                ctx,
                loop_direction,
                frame=latest_panel_frame,
                panel_verified=True,
                stage_prefix="task_collect",
            ):
                break

        # 跨厂级联秒产补满与按消耗精准回补统一由 island.factory:produce 承担（已移除旧全环乒乓复扫）
        if observed_instant:
            await _append_observed_instant_items(ctx, sorted(observed_instant))

        # 首遍印刷体详情卡建账完成：标记动态账本已校准并原子落盘，供全工厂共享
        if not preempted_now:
            if first_pass:
                state.dynamic.calibrated = True
                state.dynamic.dirty_reason = None
                state.dynamic.last_full_calibration_ms = ctx.now_ms()
            persist_factory_progress_state(ctx, state)

        snapshot_fact = {
            "factories": factories,
            "visited_buildings": tuple(visited_order),
            "observed_instant_items": frozenset(observed_instant),
            "free_slots_by_building": dict(free_slots_accum),
            "unlocked_items_by_building": dict(unlocked_accum),
            "stock_cap_by_building": dict(stock_cap_accum),
            "seed_stock_cap": stock_cap_accum.get("选种厂"),
            "instant_restocked": dict(known_instant_restocked),
        }
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                FACT_FACTORY_SNAPSHOT,
                snapshot_fact,
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=live_now_ms(ctx),  # type: ignore[arg-type]
                day_key=ctx.day_key,
                epoch=ctx.epoch,
                meta={"visitedBuildings": list(visited_order)},
            )
        ctx.set_module_output("island.factory:collect", snapshot_fact)

        if ctx.ledger is not None:
            _, _, eff_instant = _resolve_effective_instant_items(ctx)
            eff_instant.update(state.permanent.permanent_instant_items)
            ctx.ledger.set_inventory_snapshot(
                stock=stock_accum,
                in_progress=in_prog_accum,
                free_slots_by_building=free_slots_accum,
                effective_instant_items=eff_instant,
                seed_stock_cap=stock_cap_accum.get("选种厂"),
                notify_factory_progress=False,
            )

        claimed_factories = [
            name for name, snap in factories.items() if snap.claimed_finished
        ]
        event = (
            TaskEventContribution(
                module="工厂",
                status="success",
                title="生产建筑收货建账完成",
                desc=(
                    f"工厂收货 {len(claimed_factories)} 座"
                    f"（{'、'.join(claimed_factories[:4])}）"
                ),
                meta={
                    "claimedFactories": claimed_factories,
                    "visitedBuildings": list(visited_order),
                },
            )
            if claimed_factories
            else None
        )

        if preempted_now:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(action_evidences),
                action_evidences=action_evidences,
                resume_context={"visited_buildings": list(visited_order)},
                event=event,
            )

        is_verified_noop = (not claimed_factories) and (not unmet_goal_without_progress)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=bool(claimed_factories),
            action_evidences=action_evidences,
            verified_noop=is_verified_noop,
            verified_noop_reason=(
                f"已巡检 {len(visited_order)} 座工厂，当前无可领取成品"
                if is_verified_noop
                else ""
            ),
            unmet_goal_without_progress=unmet_goal_without_progress,
            no_change_attempts=no_change_attempts,
            event=event,
        )

    @_factory_human_yield_guard
    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        _withdraw_factory_panel_common(
            ctx,
            shortage_label="task:factory:recover_shortage",
            close_label="task_collect:close_factory_panel",
        )


def _has_ingredients_fac(
    node: RecipeNode,
    stock: Mapping[str, int],
    reserved: Mapping[str, int] | None = None,
) -> bool:
    res_map = reserved or {}
    for ing_name, req_qty in node.ingredients:
        avail = max(0, int(stock.get(ing_name, 0)) - int(res_map.get(ing_name, 0)))
        if avail < req_qty:
            return False
    return True


def _deduct_ingredients_fac(node: RecipeNode, stock: dict[str, int]) -> None:
    for ing_name, req_qty in node.ingredients:
        stock[ing_name] = max(0, stock.get(ing_name, 0) - req_qty)


def _resolve_factory_snapshots_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, FactoryBuildingSnapshot]:
    """优先从共享事实库 `FACT_FACTORY_SNAPSHOT` 读取工厂快照，回退至模块输出与旧黑板字段。"""
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping) and isinstance(raw.get("factories"), Mapping):
            return dict(raw["factories"])
    out = ctx.get_module_output("island.factory:collect")
    if isinstance(out, Mapping) and isinstance(out.get("factories"), Mapping):
        return dict(out["factories"])
    return {}


def _resolve_unlocked_items_by_building_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, frozenset[str]]:
    """读取一趟收货建账采得的已解锁绿格单品集（供选种厂三层规划过滤灰格）。"""
    raw_map: Mapping[str, object] | None = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping) and isinstance(
            raw.get("unlocked_items_by_building"), Mapping
        ):
            raw_map = raw["unlocked_items_by_building"]
    if raw_map is None:
        out = ctx.get_module_output("island.factory:collect")
        if isinstance(out, Mapping) and isinstance(
            out.get("unlocked_items_by_building"), Mapping
        ):
            raw_map = out["unlocked_items_by_building"]
    result: dict[str, frozenset[str]] = {}
    if raw_map:
        for bldg, items in raw_map.items():
            official = normalize_factory_to_official(str(bldg))
            if not official:
                continue
            result[official] = frozenset(str(x).strip() for x in items if str(x).strip())
    return result


def _resolve_seed_stock_cap_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> int | None:
    """读取一趟收货建账实测采得的选种厂动态库存上限（未观测时返回 None）。"""
    sources: list[Mapping[str, object]] = []
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        raw = ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if isinstance(raw, Mapping):
            sources.append(raw)
    out = ctx.get_module_output("island.factory:collect")
    if isinstance(out, Mapping):
        sources.append(out)
    for src in sources:
        direct = src.get("seed_stock_cap")
        if isinstance(direct, int) and direct > 0:
            return direct
        caps_map = src.get("stock_cap_by_building")
        if isinstance(caps_map, Mapping):
            val = caps_map.get("选种厂")
            if isinstance(val, int) and val > 0:
                return val
        facs = src.get("factories")
        if isinstance(facs, Mapping):
            sf_snap = facs.get("选种厂")
            cap = getattr(sf_snap, "stock_cap", None)
            if isinstance(cap, int) and cap > 0:
                return cap
    return None


def _resolve_farm_red_full_crops_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> frozenset[str]:
    """读取同波次 `island.farm:plots` 前置事实中命中左上角红条满仓的农作物品种。"""
    farm_snap: object = None
    if getattr(ctx, "fact_store", None) is not None and hasattr(ctx.fact_store, "get_value"):
        farm_snap = ctx.fact_store.get_value("island.farm:plots")
    if farm_snap is None:
        farm_snap = ctx.get_module_output("island.farm:harvest")
    flags = getattr(farm_snap, "crop_full_flags", None)
    if isinstance(flags, Mapping):
        return frozenset(str(k).strip() for k, v in flags.items() if v and str(k).strip())
    return frozenset()


def build_seed_factory_three_tier_plan(
    ctx: TaskExecutionContext | CycleContext,
    *,
    seed_stock: Mapping[str, int],
    seed_in_production: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    factory_seed_gaps: Mapping[str, int],
    unlocked_seeds: Collection[str] | None,
    stock_cap: int | None = None,
    full_crops: Collection[str] | None = None,
    max_queue_slots: int = DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
) -> SeedFactoryPlan:
    """公共单源选种厂三层规划入参构造（供 `island.factory:produce` 与 `_seed_factory` 共用）。

    自动同步实测动态 `seed_stock_cap` 至共享账本刷新 `idle_farm_crop_gaps`，
    合并同波次农田红条满仓品种，确保第二层喂田与第三层囤满 100% 口径一致。
    """
    proj = _resolve_projection_fac(ctx)
    live_seed_cap: int | None = (
        int(stock_cap) if (stock_cap is not None and int(stock_cap) > 0) else None
    )
    if live_seed_cap is None:
        live_seed_cap = _resolve_seed_stock_cap_fac(ctx)
    if live_seed_cap is None and ctx.ledger is not None:
        ledger_cap = getattr(ctx.ledger, "seed_stock_cap", None)
        if isinstance(ledger_cap, int) and ledger_cap > 0:
            live_seed_cap = ledger_cap

    if (
        live_seed_cap is not None
        and live_seed_cap > 0
        and ctx.ledger is not None
        and hasattr(ctx.ledger, "set_seed_stock_cap")
        and getattr(ctx.ledger, "seed_stock_cap", None) != live_seed_cap
    ):
        ctx.ledger.set_seed_stock_cap(live_seed_cap)

    effective_cap = (
        live_seed_cap if (live_seed_cap is not None and live_seed_cap > 0) else proj.native_stock_cap
    )
    full_crop_set = set(_resolve_farm_red_full_crops_fac(ctx))
    if full_crops:
        full_crop_set.update(str(c).strip() for c in full_crops if str(c).strip())

    item_rank: dict[str, int] = {}
    idle_gaps: dict[str, Any] = {}
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        item_rank = dict(ctx.ledger.gap_plan.item_best_source_rank)
        idle_gaps = {
            crop_name: gap
            for crop_name, gap in ctx.ledger.gap_plan.idle_farm_crop_gaps.items()
            if crop_name not in full_crop_set
        }
    elif proj.farm.enabled and proj.farm.planting_enabled:
        fallback_idle = compute_idle_farm_crop_gaps(
            proj,
            ctx.recipes,
            {},
            {},
            seed_stock_cap=effective_cap,
        )
        idle_gaps = {
            crop_name: gap
            for crop_name, gap in fallback_idle.items()
            if crop_name not in full_crop_set
        }

    crop_total: dict[str, int] = {}
    if ctx.ledger is not None:
        for crop in CANONICAL_CROP_ORDER:
            crop_total[crop] = (
                ctx.ledger.stock.get(crop, 0) + ctx.ledger.in_progress.get(crop, 0)
            )

    return plan_seed_factory_three_tier(
        proj,
        seed_inventory=seed_stock,
        seed_in_production=seed_in_production,
        rigid_farm_seed_demands=farm_seed_demands,
        rigid_factory_seed_gaps=factory_seed_gaps,
        idle_farm_crop_gaps=idle_gaps,
        crop_stock_total=crop_total,
        unlocked_seeds=unlocked_seeds,
        stock_cap=effective_cap,
        item_best_source_rank=item_rank,
        max_queue_slots=max_queue_slots,
    )


def _plan_seed_factory_three_tier_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    working_stock: Mapping[str, int],
    working_in_progress: Mapping[str, int],
    farm_seed_demands: Mapping[str, int],
    factory_seed_gaps: Mapping[str, int],
    unlocked_seeds: Collection[str] | None,
) -> SeedFactoryPlan:
    """兼容旧内部调用名，直接委托至公共单源 `build_seed_factory_three_tier_plan`。"""
    return build_seed_factory_three_tier_plan(
        ctx,
        seed_stock=working_stock,
        seed_in_production=working_in_progress,
        farm_seed_demands=farm_seed_demands,
        factory_seed_gaps=factory_seed_gaps,
        unlocked_seeds=unlocked_seeds,
    )


@dataclass
class SeedFactoryQueueExecutionResult:
    """选种厂三层规划公共入队执行结果（供集成态 produce 与单座直连态共享）。"""

    free_slots_after: int
    queued_total: dict[str, int] = field(default_factory=dict)
    instant_mandatory_crafted: dict[str, int] = field(default_factory=dict)
    instant_idle_crafted: dict[str, int] = field(default_factory=dict)
    long_mandatory_queued: dict[str, int] = field(default_factory=dict)
    long_idle_queued: dict[str, int] = field(default_factory=dict)
    newly_observed_instant_items: tuple[str, ...] = ()
    shortage_modal_dismissed: int = 0
    stock_capped_items: frozenset[str] = field(default_factory=frozenset)
    long_queued_items: frozenset[str] = field(default_factory=frozenset)
    consecutive_no_change: int = 0
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    queue_full_hit: bool = False
    preempted: bool = False
    last_selected_item: str | None = None


def execute_seed_factory_three_tier_plan(
    ctx: TaskExecutionContext | CycleContext,
    *,
    plan: SeedFactoryPlan,
    free_slots: int,
    working_stock: dict[str, int],
    working_in_progress: dict[str, int],
    action_evidences: list[ActionEvidence],
    allow_idle: bool = True,
    effective_instant_items: set[str] | None = None,
    prior_observed_instant: Collection[str] = (),
    live_calibrated_items: set[str] | None = None,
    remaining_long_gaps: dict[str, int] | None = None,
    remaining_instant_gaps: dict[str, int] | None = None,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    consecutive_no_change: int = 0,
    max_consecutive_no_change: int = DEFAULT_MAX_CONSECUTIVE_NO_CHANGE,
    initial_selected_item: str | None = None,
) -> SeedFactoryQueueExecutionResult:
    """公共单源选种厂三层入队执行核心。

    统一以下关键语义：
    1. 高耗品种绿洲原种不足时仅跳过当前品种（`continue`），绝不 `break` 整条计划错杀后续低耗品种；
    2. 统一启用 `no_change_limit_hit` 防空转保护；
    3. 同步扣减 `remaining_instant_gaps` / `remaining_long_gaps` 使 `pending_unmet_gaps` 准确无失真。
    """
    eff_instant = (
        effective_instant_items
        if effective_instant_items is not None
        else _resolve_effective_instant_items(ctx)[2]
    )
    prior_obs_set = set(prior_observed_instant)
    bldg_ordered = (
        list(ordered_recipes)
        if ordered_recipes is not None
        else ordered_recipes_for_building(ctx.recipes, "选种厂")
    )
    bldg_scroll = scroll_state if scroll_state is not None else {"row3": False}
    rem_slots = max(0, int(free_slots))
    cur_no_change = max(0, int(consecutive_no_change))
    no_change_cap = max(1, int(max_consecutive_no_change))

    queued_total: dict[str, int] = {}
    inst_mandatory: dict[str, int] = {}
    inst_idle: dict[str, int] = {}
    long_mandatory: dict[str, int] = {}
    long_idle: dict[str, int] = {}
    newly_obs: list[str] = []
    shortage_dismissed = 0
    stock_capped: set[str] = set()
    long_queued_items: set[str] = set()
    total_no_change_attempts = 0
    no_change_limit_hit = False
    queue_full_hit = False
    preempted = False

    def _deduct_remaining_gaps(seed_item: str, amount: int) -> None:
        rem = max(0, int(amount))
        if rem <= 0:
            return
        if remaining_instant_gaps is not None and seed_item in remaining_instant_gaps:
            cur_g = max(0, int(remaining_instant_gaps.get(seed_item, 0)))
            take = min(cur_g, rem)
            remaining_instant_gaps[seed_item] = max(0, cur_g - take)
            rem -= take
        if rem > 0 and remaining_long_gaps is not None and seed_item in remaining_long_gaps:
            cur_g = max(0, int(remaining_long_gaps.get(seed_item, 0)))
            remaining_long_gaps[seed_item] = max(0, cur_g - rem)

    # 当选种厂队列全空（free_slots == 6）且计划中同时包含永久/已观测秒产种子与长耗时种子时，
    # 优先执行秒产种子（零占槽即时出货，不阻塞长耗时排产），但仅在预留刚性长耗时种子绿洲原种后仍够料时提前执行空闲秒产。
    ordered_entries = list(plan.entries)
    if rem_slots >= DEFAULT_FACTORY_QUEUE_CAPACITY and any(
        e.seed in eff_instant for e in ordered_entries
    ):
        def _oasis_cost(seed_name: str, qty: int) -> int:
            rnode = ctx.recipes.get(seed_name)
            if rnode is None:
                return 0
            return int(dict(rnode.ingredients).get("绿洲原种", 0)) * int(qty)

        rigid_long_oasis = sum(
            _oasis_cost(e.seed, e.quantity)
            for e in ordered_entries
            if e.tier == "rigid" and e.seed not in eff_instant
        )
        avail_oasis = int(working_stock.get("绿洲原种", 0))
        rigid_inst = [e for e in ordered_entries if e.tier == "rigid" and e.seed in eff_instant]
        idle_inst = [e for e in ordered_entries if e.tier != "rigid" and e.seed in eff_instant]
        non_inst = [e for e in ordered_entries if e.seed not in eff_instant]
        idle_inst_oasis = sum(_oasis_cost(e.seed, e.quantity) for e in idle_inst)
        rigid_inst_oasis = sum(_oasis_cost(e.seed, e.quantity) for e in rigid_inst)
        if avail_oasis >= rigid_long_oasis + rigid_inst_oasis + idle_inst_oasis:
            ordered_entries = rigid_inst + idle_inst + non_inst
        else:
            ordered_entries = rigid_inst + non_inst + idle_inst

    last_selected_item: str | None = initial_selected_item

    for entry in ordered_entries:
        if preempted or no_change_limit_hit or queue_full_hit:
            break
        if (not allow_idle) and entry.tier != "rigid":
            continue
        node = ctx.recipes.get(entry.seed)
        if node is None:
            continue
        # 绿洲原种等原料不足：跳过当前高耗品种，继续尝试后续低耗品种，绝不误触发任务降级
        if not _has_ingredients_fac(node, working_stock):
            continue

        is_now_instant = entry.seed in eff_instant
        for _ in range(entry.quantity):
            if (not is_now_instant) and rem_slots <= 0:
                break
            if queue_full_hit or no_change_limit_hit or preempted:
                break
            if not _has_ingredients_fac(node, working_stock):
                break
            outcome, obs_flag, ev = _try_click_produce_once_fac(
                ctx,
                official_name="选种厂",
                node=node,
                slot_fallback_idx=0,
                is_instant_mode=is_now_instant,
                ordered_recipes=bldg_ordered,
                scroll_state=bldg_scroll,
                live_calibrated_items=live_calibrated_items,
                working_stock=working_stock,
                already_selected=(last_selected_item == entry.seed),
            )
            if outcome == "shortage":
                last_selected_item = None
            elif outcome != "preempted":
                last_selected_item = entry.seed
            if outcome == "preempted":
                preempted = True
                break
            if outcome == "already_satisfied":
                break
            if outcome == "shortage":
                shortage_dismissed += 1
                break
            if outcome == "queue_full":
                rem_slots = 0
                queue_full_hit = True
                break
            if outcome == "stock_cap":
                stock_capped.add(entry.seed)
                break
            if outcome == "no_change":
                cur_no_change += 1
                total_no_change_attempts += 1
                if cur_no_change >= no_change_cap:
                    no_change_limit_hit = True
                    break
                continue

            cur_no_change = 0
            if ev is not None:
                action_evidences.append(ev)
            _deduct_ingredients_fac(node, working_stock)
            produced = max(1, node.yield_per_batch)
            _deduct_remaining_gaps(entry.seed, produced)

            if outcome == "crafted_instant":
                working_stock[entry.seed] = working_stock.get(entry.seed, 0) + produced
                if entry.tier == "rigid":
                    inst_mandatory[entry.seed] = inst_mandatory.get(entry.seed, 0) + produced
                else:
                    inst_idle[entry.seed] = inst_idle.get(entry.seed, 0) + produced
                if obs_flag or (entry.seed not in eff_instant):
                    eff_instant.add(entry.seed)
                    is_now_instant = True
                    if entry.seed not in prior_obs_set and entry.seed not in newly_obs:
                        newly_obs.append(entry.seed)
            else:
                working_in_progress[entry.seed] = (
                    working_in_progress.get(entry.seed, 0) + produced
                )
                rem_slots = max(0, rem_slots - 1)
                if entry.tier == "rigid":
                    long_mandatory[entry.seed] = long_mandatory.get(entry.seed, 0) + produced
                else:
                    long_idle[entry.seed] = long_idle.get(entry.seed, 0) + produced
                queued_total[entry.seed] = queued_total.get(entry.seed, 0) + produced
                long_queued_items.add(entry.seed)

            if ctx.should_preempt():
                preempted = True
                break

    return SeedFactoryQueueExecutionResult(
        free_slots_after=rem_slots,
        queued_total=queued_total,
        instant_mandatory_crafted=inst_mandatory,
        instant_idle_crafted=inst_idle,
        long_mandatory_queued=long_mandatory,
        long_idle_queued=long_idle,
        newly_observed_instant_items=tuple(newly_obs),
        shortage_modal_dismissed=shortage_dismissed,
        stock_capped_items=frozenset(stock_capped),
        long_queued_items=frozenset(long_queued_items),
        consecutive_no_change=cur_no_change,
        no_change_attempts=total_no_change_attempts,
        no_change_limit_hit=no_change_limit_hit,
        queue_full_hit=queue_full_hit,
        preempted=preempted,
        last_selected_item=last_selected_item,
    )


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


def _extract_gap_maps_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, int]],
    dict[str, int],
    dict[str, int],
]:
    """返回 `(instant_gaps_by_bldg, long_gaps_by_bldg, farm_seed_demands, all_long_gaps)`。"""
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        plan = ctx.ledger.gap_plan
        _, _, instant_set = _resolve_effective_instant_items(ctx)
        inst_by_bldg: dict[str, dict[str, int]] = {}
        long_by_bldg: dict[str, dict[str, int]] = {}
        all_long_gaps: dict[str, int] = {}
        for bldg, bldg_gaps in plan.factory_gaps_by_building.items():
            for item_name, qty in bldg_gaps.items():
                if qty <= 0:
                    continue
                if item_name in instant_set:
                    bmap = inst_by_bldg.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty
                else:
                    all_long_gaps[item_name] = all_long_gaps.get(item_name, 0) + qty
                    bmap = long_by_bldg.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty
        seed_demands: dict[str, int] = {
            gap.seed_item: gap.plots_needed
            for gap in plan.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }
        return inst_by_bldg, long_by_bldg, seed_demands, all_long_gaps
    return {}, {}, {}, {}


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


def _observed_queue_occupied_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> int:
    """结合视觉 6 槽像素占用（真机图形队列零文字免 OCR）与文字 OCR（兼容离线测试）返回占用槽数。"""
    visual_count = _count_occupied_queue_slots_visual_fac(frame.frame_bgr)
    if _is_live_rhythm_fac(ctx) and _has_visual_queue_slot_cards_fac(frame.frame_bgr):
        return visual_count
    ocr_count = sum(
        parse_named_counts(
            ocr_roi(ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue")  # type: ignore[arg-type]
        ).values()
    )
    return max(ocr_count, visual_count)


def _try_click_produce_once_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    is_instant_mode: bool,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    live_calibrated_items: set[str] | None = None,
    working_stock: dict[str, int] | None = None,
    mandatory_gap_ref: dict[str, int] | None = None,
    working_stock_is_raw: bool = False,
    already_selected: bool = False,
) -> tuple[
    Literal[
        "crafted_instant",
        "queued_long",
        "queue_full",
        "stock_cap",
        "shortage",
        "already_satisfied",
        "no_change",
        "preempted",
    ],
    bool,
    ActionEvidence | None,
]:
    """单次安全排产（含正交实效校验）：选配方 -> 详情卡双重准入 -> 点击生产 -> 以倒计时/气泡/队列/详情变化正交核验入队或秒产。"""
    _select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        is_instant_mode=is_instant_mode,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    prog_state = resolve_factory_progress_state(ctx)
    pre_visual_slots = count_visual_occupied_queue_slots(detail_frame.frame_bgr)
    pre_queue_count = _observed_queue_occupied_fac(ctx, detail_frame)
    # 同配方连点长耗时入队（already_selected=True 且真机图形队列已非空）：
    # 首下已完成详情卡库存/原料准入与真值同步，后续连点免去重复详情卡/原料/缺料弹窗 OCR，
    # 若点击后视觉占槽未增再回退完整 post_frame OCR 兜底。
    skip_repeat_detail_ocr = (
        already_selected
        and not is_instant_mode
        and pre_queue_count > 0
        and _is_live_rhythm_fac(ctx)
        and _has_visual_queue_slot_cards_fac(detail_frame.frame_bgr)
    )
    if skip_repeat_detail_ocr:
        pre_detail_qty: int | None = None
        pre_detail_fracs: tuple[tuple[int, int], ...] = ()
    else:
        if not _is_live_rhythm_fac(ctx) and _dismiss_shortage_modal_fac(
            ctx, detail_frame, label="stage3_6_shortage_modal_close"
        ):
            return "shortage", False, None
        detail_gate = check_recipe_detail_precondition(
            ctx,
            detail_frame,
            node=node,
            live_calibrated_items=live_calibrated_items,
            working_stock=working_stock,
            mandatory_gap_ref=mandatory_gap_ref,
            working_stock_is_raw=working_stock_is_raw,
        )
        if detail_gate == "already_satisfied":
            return "already_satisfied", False, None
        if detail_gate == "stock_cap":
            return "stock_cap", False, None
        if detail_gate == "shortage":
            return "shortage", False, None

        # ADR-0016 排产顺手免费校真：利用已弹出的印刷体详情卡零额外点击同步该品库存与生产所需原料
        if prog_state.dynamic.calibrated and node is not None:
            detail_lines = ocr_roi(
                ctx, detail_frame, FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail"  # type: ignore[arg-type]
            )
            observed_stock = parse_detail_stock_quantity(detail_lines)
            observed_ings = parse_recipe_ingredient_stocks(
                ocr_roi(
                    ctx, detail_frame, FACTORY_INGREDIENTS_ROI, roi_name="factory_recipe_ingredients"  # type: ignore[arg-type]
                ),
                node,
            )
            if observed_stock is not None:
                sync_result = apply_detail_card_truth_sync(
                    prog_state,
                    item=node.item,
                    observed_stock=observed_stock,
                    observed_ingredients=observed_ings or None,
                )
                if sync_result.drift_detected:
                    prog_state.dynamic.dirty_reason = "detail_card_stock_drift"
                    persist_factory_progress_state(ctx, prog_state)

        pre_detail_qty, pre_detail_fracs = _extract_detail_fingerprint_fac(ctx, detail_frame)

    _safe_click_fac(
        ctx,
        FACTORY_PRODUCE_BTN_PT[0],
        FACTORY_PRODUCE_BTN_PT[1],
        label=f"stage4:produce:{official_name}:{node.item}",
        safe_radius_px=6.0,
        settle_s=0.0,
    )
    if is_instant_mode:
        pause_instant_craft(ctx)  # type: ignore[arg-type]
    else:
        safe_settle = _post_click_settle_s_fac(ctx)
        if safe_settle > 0.0:
            sleep_interruptible(ctx, safe_settle)  # type: ignore[arg-type]

    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    # 真机长耗时非空队快路径：点击前队列非空且点击后视觉槽位确证 +1，直接判定入队免去 5 次冗余 OCR
    if (
        pre_queue_count > 0
        and not is_instant_mode
        and _is_live_rhythm_fac(ctx)
        and _has_visual_queue_slot_cards_fac(post_frame.frame_bgr)
    ):
        fast_post_q = _count_occupied_queue_slots_visual_fac(post_frame.frame_bgr)
        if fast_post_q > pre_queue_count:
            produced = max(1, node.yield_per_batch)
            record_building_action_mutation(
                prog_state,
                building=official_name,
                item=node.item,
                is_instant=False,
                now_ms=ctx.now_ms(),
                slot1_remaining_s=None,
                recipes=ctx.recipes,
                ingredients=dict(node.ingredients),
            )
            persist_factory_progress_state(ctx, prog_state)
            return (
                "queued_long",
                False,
                ActionEvidence(
                    kind="factory_long_queued",
                    summary=f"{official_name} 长耗时入队 {node.item}×{produced}",
                    before=pre_queue_count,
                    after=fast_post_q,
                    delta=produced,
                    frame_id=post_frame.frame_id,
                ),
            )

    if _dismiss_shortage_modal_fac(
        ctx, post_frame, label="stage3_6_shortage_modal_close"
    ):
        return "shortage", False, None

    toast_lines = ocr_roi(
        ctx, post_frame, FACTORY_TOAST_ROI, roi_name="factory_toast"  # type: ignore[arg-type]
    )
    toast_text = "".join(line.text for line in toast_lines)
    if "队列已满" in toast_text:
        return "queue_full", False, None
    if "库存已达上限" in toast_text or "已达上限" in toast_text:
        return "stock_cap", False, None

    claim_lines = ocr_roi(
        ctx, post_frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"  # type: ignore[arg-type]
    )
    claim_text = "".join(line.text for line in claim_lines)
    slot1_lines = ocr_roi(
        ctx,
        post_frame,
        FACTORY_SLOT1_COUNTDOWN_ROI,
        roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
    )
    slot1_text = " ".join(line.text.strip() for line in slot1_lines)
    rem_secs = parse_duration_seconds(slot1_text) if slot1_text else 0

    post_queue_count = _observed_queue_occupied_fac(ctx, post_frame)
    post_detail_qty, post_detail_fracs = _extract_detail_fingerprint_fac(ctx, post_frame)
    queue_increased = post_queue_count > pre_queue_count
    post_stock_increased = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty > pre_detail_qty
    )
    has_claimable_ui = ("可领取" in claim_text) or ("领取" in claim_text)
    is_short_countdown = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    has_long_countdown = rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS

    # 绝对红线：
    # 1. 绝不使用「可领取」气泡做任何秒产/完工归因判类（仅作确认秒产后的纯 UI 收取点击目标）；
    # 2. 严格防串槽：仅当点击前队列为空（pre_queue_count == 0）时才允许即时判秒产或触发 3.0s 探测；
    #    点击前队列非空（pre_queue_count > 0）时绝不判 crafted_instant、绝不晋升永久秒产表，只按 queued_long 入队返回。
    if pre_queue_count == 0 and (post_stock_increased or is_short_countdown):
        if is_short_countdown and not post_stock_increased and not has_claimable_ui:
            sleep_interruptible(ctx, float(rem_secs))  # type: ignore[arg-type]
        if has_claimable_ui:
            _click_verified_fac(
                ctx,
                post_frame,
                anchor_name="factory_claimable",
                expected_pt=FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"stage4:instant_claim:{official_name}:{node.item}",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
        produced = max(1, node.yield_per_batch)
        _confirm_instant_permanent_fac(ctx, prog_state, node.item)
        record_building_action_mutation(
            prog_state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=produced,
        )
        persist_factory_progress_state(ctx, prog_state)
        return (
            "crafted_instant",
            True,
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 秒产瞬领 {node.item}×{produced}",
                before=slot1_text or "idle",
                after=claim_text or slot1_text or "claimed",
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
        )

    detail_changed = (
        (
            pre_detail_qty is not None
            and post_detail_qty is not None
            and post_detail_qty != pre_detail_qty
        )
        or (
            bool(pre_detail_fracs)
            and bool(post_detail_fracs)
            and post_detail_fracs != pre_detail_fracs
        )
    )

    # 空槽 3.0s 探测：仅当 pre_queue_count == 0 且真机/显式探测开启且点击确实入槽时，
    # 经 50ms 可打断等待 3.0s 后复核第 1 槽；彻底禁止「可领取」参与判类。
    if pre_queue_count == 0 and (
        has_long_countdown or queue_increased or detail_changed
    ):
        should_probe = (
            needs_instant_probe(prog_state, node.item)
            or node.item in prog_state.permanent.permanent_instant_items
        )
        if _is_instant_probe_enabled_fac(ctx) and should_probe:
            if sleep_preemptible(ctx, DEFAULT_INSTANT_ANIMATION_PROBE_S):
                return "preempted", False, None
            probe_frame = capture_frame(ctx)  # type: ignore[arg-type]
            if _dismiss_shortage_modal_fac(
                ctx, probe_frame, label="stage3_6_shortage_modal_close"
            ):
                return "shortage", False, None
            probe_claim_text = "".join(
                line.text
                for line in ocr_roi(
                    ctx,
                    probe_frame,
                    FACTORY_CLAIMABLE_ROI,
                    roi_name="factory_claimable",  # type: ignore[arg-type]
                )
            )
            probe_slot1_text = " ".join(
                line.text.strip()
                for line in ocr_roi(
                    ctx,
                    probe_frame,
                    FACTORY_SLOT1_COUNTDOWN_ROI,
                    roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                )
            )
            probe_rem_secs = (
                parse_duration_seconds(probe_slot1_text) if probe_slot1_text else 0
            )
            probe_queue_count = _observed_queue_occupied_fac(ctx, probe_frame)
            probe_detail_qty, _probe_detail_fracs = _extract_detail_fingerprint_fac(
                ctx, probe_frame
            )
            effective_post_queue_count = max(
                post_queue_count, 1 if rem_secs > 0 else 0
            )
            effective_probe_queue_count = max(
                probe_queue_count, 1 if probe_rem_secs > 0 else 0
            )

            probe_queue_emptied = (
                effective_probe_queue_count == 0
                or (
                    effective_post_queue_count > 0
                    and effective_probe_queue_count < effective_post_queue_count
                )
            )
            probe_stock_increased = (
                probe_detail_qty is not None
                and pre_detail_qty is not None
                and probe_detail_qty > pre_detail_qty
            )
            probe_is_short = (
                0 < probe_rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
            )
            finished_in_3s = (
                probe_queue_emptied or probe_stock_increased or probe_is_short
            )
            probe_has_claimable_ui = (
                ("可领取" in probe_claim_text) or ("领取" in probe_claim_text)
            )

            if finished_in_3s:
                # 3s 内完工确认为秒产：永久收录（向上/同厂向短双传播），仅见可领取按钮时顺手收起
                _confirm_instant_permanent_fac(ctx, prog_state, node.item)
                if probe_is_short and not probe_has_claimable_ui:
                    sleep_interruptible(ctx, float(probe_rem_secs))  # type: ignore[arg-type]
                if probe_has_claimable_ui:
                    _click_verified_fac(
                        ctx,
                        probe_frame,
                        anchor_name="factory_claimable",
                        expected_pt=FACTORY_CLAIMABLE_PT,
                        panel_verified=True,
                        label=f"stage4:instant_claim:{official_name}:{node.item}",
                        safe_radius_px=4.0,
                        settle_s=0.0,
                    )
                produced = max(1, node.yield_per_batch)
                record_building_action_mutation(
                    prog_state,
                    building=official_name,
                    item=node.item,
                    is_instant=True,
                    now_ms=ctx.now_ms(),
                    recipes=ctx.recipes,
                    yield_qty=produced,
                )
                persist_factory_progress_state(ctx, prog_state)
                return (
                    "crafted_instant",
                    True,
                    ActionEvidence(
                        kind="factory_instant_crafted",
                        summary=f"{official_name} 秒产瞬领 {node.item}×{produced}",
                        before=slot1_text or "idle",
                        after=probe_claim_text or probe_slot1_text or "claimed",
                        delta=produced,
                        frame_id=probe_frame.frame_id,
                    ),
                )

            # 3s 后仍在队列中 -> 判非秒产（无论倒计时 OCR 是否读出秒数），写入当日非秒产表并向下/向长双传播
            if effective_probe_queue_count > 0:
                _confirm_long_non_instant_fac(
                    ctx,
                    prog_state,
                    node.item,
                    float(probe_rem_secs)
                    if probe_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
                    else None,
                )
                if probe_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS:
                    rem_secs = probe_rem_secs
                    has_long_countdown = True

    post_visual_slots = count_visual_occupied_queue_slots(post_frame.frame_bgr)
    if post_visual_slots > pre_visual_slots:
        queue_increased = True

    if has_long_countdown or queue_increased or detail_changed:
        produced = max(1, node.yield_per_batch)
        # ADR-0016：秒产模式命中「已入队但尚未可领取」时不在账本记录为长耗时入队，
        # 由调用方当页 10 秒停留循环等待可领取气泡后按秒产结算，避免账本队列重复计数漂移。
        if not is_instant_mode:
            record_building_action_mutation(
                prog_state,
                building=official_name,
                item=node.item,
                is_instant=False,
                now_ms=ctx.now_ms(),
                slot1_remaining_s=float(rem_secs) if rem_secs > 0 else None,
                recipes=ctx.recipes,
                ingredients=dict(node.ingredients),
            )
            persist_factory_progress_state(ctx, prog_state)
        return (
            "queued_long",
            False,
            ActionEvidence(
                kind="factory_long_queued",
                summary=f"{official_name} 长耗时入队 {node.item}×{produced}",
                before=pre_queue_count,
                after=slot1_text or post_queue_count,
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
        )

    # 既无秒产/可领取信号、无长耗时倒计时，也无队列或详情库存/原料变化：绝不虚报入队或秒产成功
    return "no_change", False, None


class FactoryProduceTask(BaseAutonomousTask):
    """常驻生产建筑统一排产与补库自治任务单元（`island.factory:produce`，ADR-0020）。"""

    descriptor: TaskDescriptor = _FACTORY_PRODUCE_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        fac_cfg = _resolve_projection_fac(view).factory
        if not fac_cfg.enabled:
            return TaskEligibility.disabled("网页配置工厂总开关未开启")
        if not fac_cfg.produce_enabled:
            return TaskEligibility.disabled("网页配置工厂排产开关未开启")
        return TaskEligibility.runnable()

    @_factory_human_yield_guard
    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        proj = _resolve_projection_fac(ctx)
        fac_proj = proj.factory
        if not fac_proj.enabled or not fac_proj.produce_enabled:
            return EntryVerificationResult.failed(
                "网页配置工厂排产开关未开启", target_name="工厂"
            )

        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        _, _, eff_instant = _resolve_effective_instant_items(ctx)
        _enrich_instant_items_from_daily_fac(ctx, state, eff_instant)
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(effective_instant_items=eff_instant)

        from backend.engine.modules.island.factory_unified import (
            evaluate_produce_skip_decision,
            resolve_schedulable_factory_snapshots,
        )

        # 第 0 步：0 点击跳过预判与定点唤醒点推算（先于截帧与进场点击，确保满槽/未到期严格 0 截帧 0 点击）
        skip_check = evaluate_produce_skip_decision(ctx, state, proj=proj)
        if skip_check.should_skip:
            stage1_factories = _resolve_factory_snapshots_fac(ctx)
            schedulable_snaps = resolve_schedulable_factory_snapshots(
                stage1_factories,
                proj=proj,
                degradation=ctx.degradation,
            )
            return EntryVerificationResult.ok(
                target_name="工厂",
                ocr_summary=skip_check.short_circuit_kind,
                panel_session={
                    "short_circuit": skip_check.short_circuit_kind,
                    "next_wakeup_ms": skip_check.next_wakeup_ms,
                    "skipped_reason": skip_check.reason,
                    "schedulable_snaps": schedulable_snaps,
                },
            )

        # 确认需要进厂后再按需补齐干净 HUD 7 行基础原料水位（兼容独立单跑且不破坏 0 帧短路）
        if (
            ctx.fact_store is not None
            and ctx.ports is not None
            and not ctx.fact_store.is_fresh(
                FACT_HUD_BASIC_MATERIALS,
                now_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        ):
            try:
                await ctx.fact_store.ensure_fact(FACT_HUD_BASIC_MATERIALS, ctx)
            except RuntimeError:
                pass

        _ensure_stage1_camera_reset_fac(ctx)
        frame, official_name, level, raw_title = _open_start_factory_common(
            ctx, stage_prefix="task_produce"
        )
        if official_name is None:
            reason = (
                f"工厂排产进场点击后未能识别合法常驻工厂标题（OCR={raw_title!r}），"
                "进场正交验真失败"
            )
            return EntryVerificationResult.failed(
                reason,
                target_name="工厂",
                ocr_summary=raw_title,
                frame_id=frame.frame_id,
            )
        return EntryVerificationResult.ok(
            target_name=official_name,
            ocr_summary=raw_title,
            frame_id=frame.frame_id,
            panel_session={
                "initial_entry": (frame, official_name, level, raw_title),
            },
        )

    @_factory_execute_guard
    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        from backend.engine.modules.island.factory_unified import (
            execute_unified_factory_produce,
        )

        return await execute_unified_factory_produce(
            ctx,
            entry=entry,
            task_id=self.descriptor.task_id,
        )

    @_factory_human_yield_guard
    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        _withdraw_factory_panel_common(
            ctx,
            shortage_label="task:factory:recover_shortage",
            close_label="task_produce:close_factory_panel",
        )


def _get_fresh_factory_snapshot_fac(
    ctx: TaskExecutionContext,
) -> dict[str, Any] | None:
    """仅当共享事实库存在同波次新鲜且非空的 `FACT_FACTORY_SNAPSHOT` 时返回副本（软优化）。"""
    fs = getattr(ctx, "fact_store", None)
    if fs is not None and hasattr(fs, "is_fresh") and hasattr(fs, "get_value"):
        now_ms = ctx.now_ms() if callable(getattr(ctx, "now_ms", None)) else 0
        day_key = str(getattr(ctx, "day_key", "") or "")
        if fs.is_fresh(FACT_FACTORY_SNAPSHOT, now_ms=now_ms, day_key=day_key):
            raw = fs.get_value(FACT_FACTORY_SNAPSHOT)
            if (
                isinstance(raw, Mapping)
                and isinstance(raw.get("factories"), Mapping)
                and raw["factories"]
            ):
                return dict(raw)
    return None


def _merge_hud_basic_materials_into_inventory_fac(
    ctx: TaskExecutionContext,
    working_inventory: dict[str, int],
) -> None:
    """将 `FACT_HUD_BASIC_MATERIALS` 中观测到的 7 类基础原料水位软填入 `working_inventory`（不覆盖已有精确账本值）。"""
    fs = ctx.fact_store
    if fs is None or not hasattr(fs, "get_value"):
        return
    raw_materials = fs.get_value(FACT_HUD_BASIC_MATERIALS)
    if not isinstance(raw_materials, Mapping):
        return
    for raw_name, entry in raw_materials.items():
        mat_name = str(raw_name or "").strip()
        if not mat_name or mat_name in working_inventory:
            continue
        qty: int | None = None
        if isinstance(entry, int) and not isinstance(entry, bool):
            qty = entry
        elif isinstance(entry, Mapping):
            raw_qty = entry.get("owned")
            if raw_qty is None:
                raw_qty = entry.get("current")
            if raw_qty is not None:
                try:
                    qty = int(raw_qty)
                except (TypeError, ValueError):
                    qty = None
        else:
            raw_qty = getattr(entry, "owned", None)
            if raw_qty is None:
                raw_qty = getattr(entry, "current", None)
            if raw_qty is not None:
                try:
                    qty = int(raw_qty)
                except (TypeError, ValueError):
                    qty = None
        if qty is not None:
            working_inventory[mat_name] = max(0, int(qty))


def _observe_recipe_detail_ingredients_fac(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    rec_node: RecipeNode,
    working_inventory: dict[str, int],
) -> None:
    """自盘点点击配方格后，按需从详情卡右下角「生产所需」顺手观测农作物或缺失原料的现存数量。"""
    needs_ing_ocr = False
    for ing_name, req_qty in rec_node.ingredients:
        if req_qty <= 0:
            continue
        ing_node = ctx.recipes.get(ing_name)
        if ing_node is None:
            continue
        if ing_node.category == "crop" or ing_name not in working_inventory:
            needs_ing_ocr = True
            break
    if not needs_ing_ocr:
        return
    ing_lines = ocr_roi(
        ctx,
        frame,
        FACTORY_INGREDIENTS_ROI,
        roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
    )
    observed = parse_recipe_ingredient_stocks(ing_lines, rec_node)
    for ing_name, qty in observed.items():
        ing_node = ctx.recipes.get(ing_name)
        if ing_node is None:
            continue
        if ing_node.category == "crop" or ing_name not in working_inventory:
            working_inventory[ing_name] = max(0, int(qty))
            if ctx.ledger is not None:
                ctx.observe_live_stock(ing_name, int(qty))


def _read_and_sync_detail_truth_fac(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    frame: CapturedFrame,
    node: RecipeNode,
    *,
    working_inventory: dict[str, int],
) -> tuple[int | None, dict[str, int]]:
    """读取当前已选配方格的详情卡库存与「生产所需」原料，并实时覆写本地/账本真值。"""
    detail_lines = ocr_roi(
        ctx,
        frame,
        FACTORY_DETAIL_ROI,
        roi_name="factory_recipe_detail",  # type: ignore[arg-type]
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx,
            frame,
            FACTORY_DETAIL_ROI,
            roi_name="factory_detail",  # type: ignore[arg-type]
        )
    stock_qty = parse_detail_stock_quantity(detail_lines)
    observed_ings = parse_recipe_ingredient_stocks(
        ocr_roi(
            ctx,
            frame,
            FACTORY_INGREDIENTS_ROI,
            roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
        ),
        node,
    )
    if observed_ings:
        for ing_name, qty in observed_ings.items():
            clean_qty = max(0, int(qty))
            working_inventory[ing_name] = clean_qty
            if state is not None:
                state.dynamic.stock[ing_name] = clean_qty
            if ctx.ledger is not None:
                ctx.observe_live_stock(ing_name, clean_qty)
    if stock_qty is not None:
        clean_stock = max(0, int(stock_qty))
        working_inventory[node.item] = clean_stock
        if state is not None:
            state.dynamic.stock[node.item] = clean_stock
        if ctx.ledger is not None:
            ctx.observe_live_stock(node.item, clean_stock)
    return stock_qty, observed_ings


def _select_next_known_instant_candidate_fac(
    *,
    bldg_targets: Mapping[str, int],
    recipes: Mapping[str, RecipeNode],
    ordered_bldg_recipes: Sequence[RecipeNode],
    state: AccountFactoryProgressState,
    effective_instant_items: Collection[str],
    working_inventory: Mapping[str, int],
    blocked_items: Collection[str],
    done_items: Collection[str],
    total_locked: Mapping[str, int],
    native_stock_cap: int,
    allow_unknown_ingredients: bool = False,
) -> tuple[float, int, str, RecipeNode, int] | None:
    """从本厂目标中选取下一项「已知秒产且未达标且原料充足」的候选（按原始耗时升序、格位升序）。"""
    best_cand: tuple[float, int, str, RecipeNode, int] | None = None
    for cand_item, raw_target in bldg_targets.items():
        if cand_item in blocked_items or cand_item in done_items:
            continue
        if cand_item in state.daily.daily_non_instant_items:
            continue
        is_known_instant = (
            cand_item in effective_instant_items
            or cand_item in state.permanent.permanent_instant_items
        )
        if not is_known_instant:
            continue
        cand_node = recipes.get(cand_item)
        if cand_node is None or cand_node.category != "crafted":
            continue
        cand_cap = cand_node.stock_cap if cand_node.stock_cap > 0 else native_stock_cap
        cand_target = min(max(0, int(raw_target)), cand_cap)
        if cand_target <= 0 or working_inventory.get(cand_item, 0) >= cand_target:
            continue
        if allow_unknown_ingredients:
            # 首遍空厂建账时基础原料可能尚未读入 working_inventory：
            # 仅对「已观测且明确不足」的原料提前跳过；未观测原料交由点击详情卡现场读真值判定。
            known_short = any(
                ing in working_inventory
                and max(0, int(working_inventory[ing]) - int(total_locked.get(ing, 0)))
                < int(req_qty)
                for ing, req_qty in cand_node.ingredients
                if req_qty > 0
            )
            if known_short:
                continue
        elif _compute_max_affordable_fac(cand_node, working_inventory, total_locked) < 1:
            continue
        base_dur_raw = (
            state.daily.base_durations_s.get(cand_item) or cand_node.duration_seconds
        )
        dur_key = (
            float(base_dur_raw)
            if (base_dur_raw is not None and base_dur_raw > 0)
            else float("inf")
        )
        slot_key = resolve_recipe_slot_index(
            cand_node,
            ordered_recipes=ordered_bldg_recipes,
            fallback_idx=10_000,
        )
        cand_tuple = (dur_key, slot_key, cand_item, cand_node, cand_target)
        if best_cand is None or cand_tuple[:3] < best_cand[:3]:
            best_cand = cand_tuple
    return best_cand


def _batch_instant_craft_in_place_fac(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    *,
    official_name: str,
    node: RecipeNode,
    cap: int,
    target_need: int,
    act_idx: int,
    already_selected: bool,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    total_locked: Mapping[str, int],
    working_inventory: dict[str, int],
    free_slots_by_building: dict[str, int],
    slot1_blocked_buildings: set[str],
    live_calibrated_items: set[str],
    instant_restocked: dict[str, int],
    action_evidences: list[ActionEvidence],
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    label_prefix: str = "task_produce",
) -> tuple[int, str, CapturedFrame | None, bool]:
    """全工厂单源定拍稳点秒产补满（供 `collect` / `produce` 共用）。

    1 次选格 + 算准总次数 + 0.45s~0.75s 稳点 + 每 6 下 0 点击复核（占槽 ≥5 自动喘息 2.5s；
    0 增长且第 1 槽长倒计时自动自愈降级）+ 全造完等队尾出队后统一收 1 次气泡。

    返回 `(实际入库件数, outcome, latest_frame, preempted)`。
    """
    if official_name in slot1_blocked_buildings:
        return 0, "slot1_blocked", None, False
    _select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=act_idx,
        is_instant_mode=True,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if _dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return 0, "shortage", detail_frame, False
    gate = check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=working_inventory,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    if gate in ("already_satisfied", "stock_cap", "shortage"):
        _read_and_sync_detail_truth_fac(
            ctx, state, detail_frame, node, working_inventory=working_inventory
        )
        return 0, gate, detail_frame, False

    # 内部兜底防呆 + 跨槽防误杀：动工前实时检查队列占用与队首；
    # 若动工前队列非空且队首非本品，立即退出绝不跑批量等待与 6 下跨槽降级。
    pre_queue_occ = _observed_queue_occupied_fac(ctx, detail_frame)
    pre_queue_was_empty = pre_queue_occ == 0
    pre_slot1_item: str | None = None
    if not pre_queue_was_empty:
        pre_q_map = parse_named_counts(
            ocr_roi(
                ctx,
                detail_frame,
                FACTORY_QUEUE_ROI,
                roi_name="factory_queue",  # type: ignore[arg-type]
            )
        )
        pre_slot1_item = next(iter(pre_q_map.keys()), None)
        if pre_slot1_item is None and state is not None:
            bq_pre = state.dynamic.buildings.get(official_name)
            if bq_pre is not None and bq_pre.queue_slots:
                pre_slot1_item = bq_pre.queue_slots[0]
        if pre_slot1_item != node.item:
            slot1_blocked_buildings.add(official_name)
            free_slots_by_building[official_name] = max(
                0, DEFAULT_FACTORY_QUEUE_CAPACITY - pre_queue_occ
            )
            return 0, "slot1_blocked", detail_frame, False
    allow_self_heal_demote = pre_queue_was_empty or (pre_slot1_item == node.item)

    # (1) 读 1 次详情卡 `库存: X/50` 与「生产所需」拿精确 stock_before 与实时原料
    stock_before, _observed_ings = _read_and_sync_detail_truth_fac(
        ctx, state, detail_frame, node, working_inventory=working_inventory
    )

    # (2) 计算本次目标水位 desired_stock，并执行「定拍稳点 -> 收气泡 -> OCR 复核 -> 漏 1~2 个自动补点」闭环
    eff_stock_before = (
        max(0, stock_before)
        if stock_before is not None
        else working_inventory.get(node.item, 0)
    )
    cap_need = max(0, cap - eff_stock_before)
    need = min(max(0, target_need), cap_need)
    if need <= 0:
        return (
            0,
            ("stock_cap" if eff_stock_before >= cap else "already_satisfied"),
            detail_frame,
            False,
        )
    desired_stock = min(cap, eff_stock_before + need)
    yield_per = max(1, node.yield_per_batch)
    base_settle = _post_click_settle_s_fac(ctx)
    claim_settle_s = max(0.35, base_settle) if _is_live_rhythm_fac(ctx) else 0.0

    total_sent_clicks = 0
    total_delta = 0
    cur_stock = eff_stock_before
    last_stock_after: int | None = stock_before
    soft_preempted = False
    stopped_by_shortage = False
    stopped_by_stall = False
    demoted_long = False
    demoted_delta = 0
    cross_slot_blocked = False
    cross_slot_delta = 0
    latest_frame: CapturedFrame = detail_frame

    for verify_round in range(DEFAULT_INSTANT_VERIFY_MAX_ROUNDS):
        round_need = max(0, desired_stock - cur_stock)
        if round_need <= 0:
            break
        max_affordable = _compute_max_affordable_fac(
            node, working_inventory, total_locked
        )
        clicks_for_need = (
            round_need if yield_per == 1 else math.ceil(round_need / yield_per)
        )
        total_clicks = min(clicks_for_need, max_affordable)
        if total_clicks <= 0:
            if verify_round == 0:
                return 0, "shortage", latest_frame, False
            stopped_by_shortage = True
            break

        # (3) 隔 0.45s~0.75s 稳点（中间不点可领取、不做每下 OCR），每 6 下顺眼 0 点击复核（占槽 ≥5 自动喘息 2.5s）
        sent_clicks = 0
        last_checked_stock = cur_stock

        for _ in range(total_clicks):
            raise_if_interrupted(ctx)  # type: ignore[arg-type]
            if ctx.should_preempt():
                soft_preempted = True
                break
            _safe_click_fac(
                ctx,
                FACTORY_PRODUCE_BTN_PT[0],
                FACTORY_PRODUCE_BTN_PT[1],
                label=f"stage4:produce:{official_name}:{node.item}",
                safe_radius_px=6.0,
                settle_s=0.0,
            )
            sent_clicks += 1
            total_sent_clicks += 1

            interval_s = _sample_instant_paced_interval_s_fac(ctx)
            if sleep_preemptible(ctx, interval_s):
                soft_preempted = True
                break

            if (
                sent_clicks % DEFAULT_INSTANT_PACED_CHECK_EVERY == 0
                and sent_clicks < total_clicks
            ):
                mid_frame = capture_frame(ctx)  # type: ignore[arg-type]
                latest_frame = mid_frame
                if _dismiss_shortage_modal_fac(
                    ctx, mid_frame, label="stage3_6_shortage_modal_close"
                ):
                    stopped_by_shortage = True
                    break
                mid_lines = ocr_roi(
                    ctx,
                    mid_frame,
                    FACTORY_DETAIL_ROI,
                    roi_name="factory_recipe_detail",  # type: ignore[arg-type]
                )
                if not mid_lines:
                    mid_lines = ocr_roi(
                        ctx,
                        mid_frame,
                        FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",  # type: ignore[arg-type]
                    )
                mid_stock = parse_detail_stock_quantity(mid_lines)
                if mid_stock is not None:
                    if mid_stock >= desired_stock:
                        last_checked_stock = mid_stock
                        break
                    if mid_stock <= last_checked_stock:
                        mid_slot1_text = " ".join(
                            line.text.strip()
                            for line in ocr_roi(
                                ctx,
                                mid_frame,
                                FACTORY_SLOT1_COUNTDOWN_ROI,
                                roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                            )
                        )
                        mid_rem_secs = (
                            parse_duration_seconds(mid_slot1_text)
                            if mid_slot1_text
                            else 0
                        )
                        if mid_rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS:
                            mid_q_map = parse_named_counts(
                                ocr_roi(
                                    ctx,
                                    mid_frame,
                                    FACTORY_QUEUE_ROI,
                                    roi_name="factory_queue",  # type: ignore[arg-type]
                                )
                            )
                            mid_slot1_item = next(iter(mid_q_map.keys()), None)
                            slot1_confirmed_other = (
                                mid_slot1_item is not None
                                and mid_slot1_item != node.item
                            )
                            if allow_self_heal_demote and not slot1_confirmed_other:
                                if state is not None:
                                    _confirm_long_non_instant_fac(
                                        ctx, state, node.item, float(mid_rem_secs)
                                    )
                                effective_instant_items.discard(node.item)
                                slot1_blocked_buildings.add(official_name)
                                demoted_long = True
                                demoted_delta = max(
                                    0, (mid_stock - eff_stock_before) - total_delta
                                )
                                obs_occ = _observed_queue_occupied_fac(ctx, mid_frame)
                                est_occ = max(
                                    obs_occ,
                                    min(DEFAULT_FACTORY_QUEUE_CAPACITY, sent_clicks),
                                )
                                free_slots_by_building[official_name] = max(
                                    0, DEFAULT_FACTORY_QUEUE_CAPACITY - est_occ
                                )
                                break
                            slot1_blocked_buildings.add(official_name)
                            obs_occ = _observed_queue_occupied_fac(ctx, mid_frame)
                            free_slots_by_building[official_name] = max(
                                0,
                                DEFAULT_FACTORY_QUEUE_CAPACITY - max(obs_occ, 1),
                            )
                            cross_slot_blocked = True
                            cross_slot_delta = max(
                                0, (mid_stock - eff_stock_before) - total_delta
                            )
                            break
                        stopped_by_stall = True
                        break
                    last_checked_stock = mid_stock
                if (
                    _observed_queue_occupied_fac(ctx, mid_frame)
                    >= DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS
                ):
                    if sleep_preemptible(ctx, DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S):
                        soft_preempted = True
                        break

        if demoted_long:
            if demoted_delta > 0:
                _apply_batch_instant_stock_delta_fac(
                    ctx,
                    state,
                    node,
                    official_name,
                    demoted_delta,
                    working_inventory=working_inventory,
                    free_slots_by_building=free_slots_by_building,
                    instant_restocked=instant_restocked,
                )
                total_delta += demoted_delta
            return total_delta, "demoted_long", latest_frame, False

        if cross_slot_blocked:
            if cross_slot_delta > 0:
                _apply_batch_instant_stock_delta_fac(
                    ctx,
                    state,
                    node,
                    official_name,
                    cross_slot_delta,
                    working_inventory=working_inventory,
                    free_slots_by_building=free_slots_by_building,
                    instant_restocked=instant_restocked,
                )
                total_delta += cross_slot_delta
            return (
                total_delta,
                ("stalled" if total_delta > 0 else "no_change"),
                latest_frame,
                False,
            )

        # (4) 本轮收尾：等队尾出队 -> 收气泡 -> 复核印刷体库存真值（若晚落地气泡仍残留先补领再判差额）
        if soft_preempted and sent_clicks <= 0:
            break

        claim_check_frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, claim_check_frame)
        for _drain_wait in range(35):
            if soft_preempted:
                break
            if _observed_queue_occupied_fac(ctx, claim_check_frame) <= 0:
                break
            if sleep_preemptible(ctx, 0.4):
                soft_preempted = True
                break
            claim_check_frame = capture_frame(ctx)  # type: ignore[arg-type]

        def _claim_bubble_if_present(check_f: CapturedFrame) -> tuple[CapturedFrame, bool]:
            c_text = "".join(
                line.text
                for line in ocr_roi(
                    ctx,
                    check_f,
                    FACTORY_CLAIMABLE_ROI,
                    roi_name="factory_claimable",  # type: ignore[arg-type]
                )
            )
            if ("可领取" not in c_text) and ("领取" not in c_text):
                return check_f, False
            _click_verified_fac(
                ctx,
                check_f,
                anchor_name="factory_claimable",
                expected_pt=FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"{label_prefix}:batch_instant_claim:{official_name}:{node.item}",
                safe_radius_px=4.0,
                settle_s=claim_settle_s,
            )
            return capture_frame(ctx), True  # type: ignore[arg-type]

        after_frame, _claimed_once = _claim_bubble_if_present(claim_check_frame)
        latest_frame = after_frame
        stock_after, _observed_ings_after = _read_and_sync_detail_truth_fac(
            ctx, state, after_frame, node, working_inventory=working_inventory
        )

        round_expected_stock = min(desired_stock, cur_stock + sent_clicks * yield_per)
        # 若复核未达到本轮应达库存且可领取气泡仍有晚落地成品，先再领 1 次并复读真值（避免白多点生产）
        if (
            not soft_preempted
            and stock_after is not None
            and stock_after < round_expected_stock
        ):
            recheck_frame, claimed_again = _claim_bubble_if_present(after_frame)
            if claimed_again:
                latest_frame = recheck_frame
                stock_after, _observed_ings_after = _read_and_sync_detail_truth_fac(
                    ctx, state, recheck_frame, node, working_inventory=working_inventory
                )

        if stock_after is not None:
            last_stock_after = stock_after

        round_delta = 0
        if stock_before is not None and stock_after is not None:
            overall_delta = max(
                0, min(total_sent_clicks * yield_per, stock_after - stock_before)
            )
            round_delta = max(0, overall_delta - total_delta)

        if round_delta > 0:
            _apply_batch_instant_stock_delta_fac(
                ctx,
                state,
                node,
                official_name,
                round_delta,
                working_inventory=working_inventory,
                free_slots_by_building=free_slots_by_building,
                instant_restocked=instant_restocked,
            )
            total_delta += round_delta
            # 再次同步印刷体真值（防止 _apply_batch_instant_stock_delta_fac 的公式估算覆盖实测）
            if stock_after is not None:
                clean_after = max(0, stock_after)
                working_inventory[node.item] = clean_after
                if state is not None:
                    state.dynamic.stock[node.item] = clean_after
                if ctx.ledger is not None:
                    ctx.observe_live_stock(node.item, clean_after)
            if _observed_ings_after:
                for ing_name, qty in _observed_ings_after.items():
                    clean_qty = max(0, int(qty))
                    working_inventory[ing_name] = clean_qty
                    if state is not None:
                        state.dynamic.stock[ing_name] = clean_qty
                    if ctx.ledger is not None:
                        ctx.observe_live_stock(ing_name, clean_qty)
            if state is not None:
                persist_factory_progress_state(ctx, state)

        cur_stock = (
            max(0, stock_after)
            if stock_after is not None
            else (cur_stock + round_delta)
        )

        # (5) 完工复核终止判定：已达目标 / 软抢占 / 缺料 / 停滞 / 0 增长 / 队列阻塞均立即收工
        if (
            soft_preempted
            or stopped_by_shortage
            or stopped_by_stall
            or stock_after is None
            or stock_after >= desired_stock
            or round_delta <= 0
            or _observed_queue_occupied_fac(ctx, latest_frame) > 0
        ):
            break

    if total_delta > 0:
        action_evidences.append(
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 批量秒产瞬领 {node.item}×{total_delta}",
                before=stock_before if stock_before is not None else "idle",
                after=last_stock_after if last_stock_after is not None else "claimed",
                delta=total_delta,
                frame_id=latest_frame.frame_id,
            )
        )
        if node.item not in effective_instant_items or node.item not in prior_observed:
            effective_instant_items.add(node.item)
            newly_observed_instant.add(node.item)
        if state is not None:
            promoted = _confirm_instant_permanent_fac(ctx, state, node.item)
            if promoted:
                effective_instant_items.update(promoted)

    if soft_preempted:
        return total_delta, "preempted", latest_frame, True
    if stopped_by_shortage:
        return total_delta, "shortage", latest_frame, False
    if stopped_by_stall:
        return total_delta, ("stalled" if total_delta > 0 else "no_change"), latest_frame, False
    if total_delta <= 0:
        return 0, "no_change", latest_frame, False
    return total_delta, "crafted_instant", latest_frame, False


def _top_up_building_known_instants_in_place_fac(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
    official_name: str,
    ordered_bldg_recipes: Sequence[RecipeNode],
    bldg_targets: Mapping[str, int],
    working_inventory: dict[str, int],
    bldg_stock: dict[str, int] | None,
    free_slots_by_building: dict[str, int],
    slot1_blocked_buildings: set[str],
    live_calibrated_items: set[str],
    instant_restocked: dict[str, int],
    action_evidences: list[ActionEvidence],
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    newly_observed_instant: set[str],
    blocked_items: Collection[str] = (),
    scroll_state: dict[str, bool] | None = None,
    allow_unknown_ingredients: bool = False,
    inspected_items: set[str] | None = None,
    label_prefix: str = "task_produce",
) -> tuple[bool, int, CapturedFrame | None, bool, int]:
    """在当前打开且未队首阻塞的常规厂内，就地按耗时升序补满所有已知秒产（不探测任何未知品）。

    严格遵守「秒产补充优先于其他订单需求，除非秒产被堵塞了」：
    - 使用 `total_locked={}`（不被订单预留卡住）；
    - 一旦遭遇队首阻塞/自愈降级立刻停止，绝不卡死或排长耗时。

    返回 `(did_action, total_delta, latest_frame, preempted, no_change_count)`。
    """
    if official_name in slot1_blocked_buildings:
        return False, 0, None, False, 0

    local_scroll = scroll_state if scroll_state is not None else {"row3": False}
    done_items: set[str] = set()
    did_action = False
    total_delta = 0
    latest_frame: CapturedFrame | None = None
    preempted = False
    no_change_count = 0

    while True:
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        if ctx.should_preempt():
            preempted = True
            break
        best_cand = _select_next_known_instant_candidate_fac(
            bldg_targets=bldg_targets,
            recipes=ctx.recipes,
            ordered_bldg_recipes=ordered_bldg_recipes,
            state=state,
            effective_instant_items=effective_instant_items,
            working_inventory=working_inventory,
            blocked_items=blocked_items,
            done_items=done_items,
            total_locked={},
            native_stock_cap=proj.native_stock_cap,
            allow_unknown_ingredients=allow_unknown_ingredients,
        )
        if best_cand is None:
            break
        _dur_k, cand_slot_idx, cand_item, cand_node, cand_target = best_cand
        need_now = max(0, cand_target - working_inventory.get(cand_item, 0))
        if need_now <= 0:
            done_items.add(cand_item)
            continue
        b_delta, b_outcome, b_frame, b_preempted = _batch_instant_craft_in_place_fac(
            ctx,
            state,
            official_name=official_name,
            node=cand_node,
            cap=cand_target,
            target_need=need_now,
            act_idx=cand_slot_idx,
            already_selected=False,
            ordered_recipes=ordered_bldg_recipes,
            scroll_state=local_scroll,
            total_locked={},
            working_inventory=working_inventory,
            free_slots_by_building=free_slots_by_building,
            slot1_blocked_buildings=slot1_blocked_buildings,
            live_calibrated_items=live_calibrated_items,
            instant_restocked=instant_restocked,
            action_evidences=action_evidences,
            effective_instant_items=effective_instant_items,
            prior_observed=prior_observed,
            newly_observed_instant=newly_observed_instant,
            label_prefix=label_prefix,
        )
        if b_frame is not None:
            latest_frame = b_frame
            if cand_item in working_inventory:
                if bldg_stock is not None:
                    bldg_stock[cand_item] = working_inventory[cand_item]
                if inspected_items is not None:
                    inspected_items.add(cand_item)
        if b_delta > 0:
            did_action = True
            total_delta += b_delta
            if bldg_stock is not None:
                bldg_stock[cand_item] = working_inventory.get(cand_item, 0)
            effective_instant_items.update(state.permanent.permanent_instant_items)
        done_items.add(cand_item)
        if b_preempted or b_outcome == "preempted":
            preempted = True
            break
        if b_outcome in ("demoted_long", "slot1_blocked"):
            did_action = True
            slot1_blocked_buildings.add(official_name)
            break
        if b_outcome == "stock_cap":
            working_inventory[cand_item] = max(
                working_inventory.get(cand_item, 0), cand_target
            )
            if bldg_stock is not None:
                bldg_stock[cand_item] = working_inventory[cand_item]
            continue
        if b_outcome == "no_change":
            no_change_count += 1
        if (
            free_slots_by_building.get(official_name, DEFAULT_FACTORY_QUEUE_CAPACITY)
            < DEFAULT_FACTORY_QUEUE_CAPACITY
        ):
            break

    return did_action, total_delta, latest_frame, preempted, no_change_count


class IslandFactoryModule(BaseGameplayModule):
    """常驻生产建筑薄宿主模块（`island.factory` -> 「工厂」卡片），承载一等自治任务单元。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        domain="island",
        priority=20,
    )
    tasks = (
        _FACTORY_COLLECT_DESCRIPTOR,
        _FACTORY_PRODUCE_DESCRIPTOR,
    )

    def __init__(self) -> None:
        self._collect_unit = FactoryCollectTask()
        self._produce_unit = FactoryProduceTask()
        self._units: tuple[AutonomousTaskUnit, ...] = (
            self._collect_unit,
            self._produce_unit,
        )

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        cal = (
            ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
            if getattr(ctx, "fact_store", None) is not None
            else None
        ) or ctx.get_module_output("island.basic:calibration")
        daily_ledger = ctx.daily_ledger

        factories_map = _resolve_factory_snapshots_fac(ctx)
        collect_out = ctx.get_module_output("island.factory:collect")
        visited_buildings = (
            tuple(collect_out.get("visited_buildings") or ())
            if isinstance(collect_out, Mapping)
            else ()
        )
        produce_out = ctx.get_module_output("island.factory:produce")
        if not isinstance(produce_out, Mapping):
            produce_out = {}
        restock_instant = dict(produce_out.get("instant_restocked") or {})
        restock_long = dict(produce_out.get("long_restocked") or {})
        idle_restocked_total = int(
            produce_out.get(
                "total_restocked",
                sum(restock_instant.values()) + sum(restock_long.values()),
            )
            or 0
        )
        seed_factory_plan = (
            dict(produce_out.get("seed_factory_plan"))
            if isinstance(produce_out.get("seed_factory_plan"), Mapping)
            else None
        )
        seed_factory_queued = dict(produce_out.get("seed_factory_queued") or {})
        seed_factory_plan_entries = (
            list(seed_factory_plan.get("entries") or ())
            if seed_factory_plan is not None
            else []
        )

        active_prio_text = (
            " > ".join(projection.factory.active_demand_priority)
            if projection.factory.active_demand_priority
            else "无激活需求源"
        )
        instant_totals = dict(produce_out.get("instant_crafted") or {})
        long_totals = dict(produce_out.get("long_queued") or {})
        pending_gaps = dict(produce_out.get("pending_unmet_gaps") or {})
        pass2_buildings = dict(produce_out.get("buildings") or {})
        pass2_short_circuited = bool(produce_out.get("pass2_short_circuited", False))

        instant_total = sum(instant_totals.values())
        long_total = sum(long_totals.values())
        visited_count = len(factories_map)

        predicted_instant_set, observed_instant_set, effective_instant_set = (
            _resolve_effective_instant_items(ctx)
        )
        effective_instant_count = len(effective_instant_set)

        factories_payload: list[dict[str, Any]] = []
        for official_name, b_snap in factories_map.items():
            policy = projection.factory.get_building(official_name)
            pass2 = pass2_buildings.get(official_name)
            # 构造真实槽位占用，严禁伪造精确倒计时 endsAt
            slots_payload: list[dict[str, Any]] = []
            for item_name, qty in b_snap.in_progress.items():
                for _ in range(max(0, int(qty))):
                    if len(slots_payload) >= b_snap.queue_capacity:
                        break
                    slots_payload.append(
                        {
                            "name": item_name,
                            "empty": False,
                            "state": "生产中",
                            "endsAt": None,
                        }
                    )
            if pass2 is not None:
                for item_name, qty in {
                    **pass2.long_mandatory_queued,
                    **pass2.long_idle_queued,
                }.items():
                    for _ in range(max(0, int(qty))):
                        if len(slots_payload) >= b_snap.queue_capacity:
                            break
                        slots_payload.append(
                            {
                                "name": item_name,
                                "empty": False,
                                "state": "本轮入队",
                                "endsAt": None,
                            }
                        )
            while len(slots_payload) < b_snap.queue_capacity:
                slots_payload.append(
                    {"name": "", "empty": True, "state": "空闲", "endsAt": None}
                )

            products_payload: list[dict[str, Any]] = []
            for prod_name, qty in list(b_snap.stock.items())[:8]:
                target_qty = (
                    policy.effective_keep_stock
                    if (policy and not policy.is_disabled_for_regular_restock)
                    else projection.factory.effective_keep_stock
                )
                products_payload.append(
                    {
                        "id": f"p_{official_name}_{prod_name}",
                        "name": prod_name,
                        "stock": int(qty),
                        "target": int(target_qty),
                        "unlocked": True,
                        "materials": [],
                    }
                )

            factories_payload.append(
                {
                    "id": f"fac_{b_snap.short_name}",
                    "buildingId": official_name,
                    "name": official_name,
                    "level": int(b_snap.level) if b_snap.level is not None else 0,
                    "disabled": bool(
                        policy and policy.is_disabled_for_regular_restock
                    ),
                    "queueCapacity": int(b_snap.queue_capacity),
                    "slots": slots_payload,
                    "products": products_payload,
                }
            )

        kv_list: list[dict[str, Any]] = [
            {"label": "生效需求优先级", "value": active_prio_text},
            {"label": "选种厂模式", "value": projection.factory.seed_factory.mode},
            {"label": "兵工厂模式", "value": projection.factory.arsenal_factory.mode},
            {
                "label": "收货开关",
                "value": "开启" if projection.factory.gain_enabled else "关闭",
            },
            {
                "label": "当日生效秒产品类",
                "value": (
                    f"{effective_instant_count} 项"
                    if (cal or observed_instant_set or predicted_instant_set)
                    else "待校准"
                ),
            },
        ]
        if seed_factory_plan is not None:
            plan_parts = [
                f"{entry.get('tierLabel', entry.get('tier', ''))}:{entry.get('seed', '')}×{entry.get('quantity', 0)}"
                for entry in seed_factory_plan_entries
                if int(entry.get("quantity", 0) or 0) > 0
            ]
            queued_total = sum(int(v) for v in seed_factory_queued.values())
            kv_list.append(
                {
                    "label": "选种厂排产",
                    "value": (
                        f"入队 {queued_total} 槽 · " + " · ".join(plan_parts[:4])
                        if plan_parts
                        else f"入队 {queued_total} 槽 · 无新增排产"
                    ),
                }
            )

        executed_tasks = getattr(ctx, "executed_tasks", ())
        s4_ran = (
            ("island.factory:produce" in executed_tasks)
            or pass2_short_circuited
            or bool(pass2_buildings)
            or bool(instant_totals)
            or bool(long_totals)
        )
        s1_ran = (
            ("island.factory:collect" in executed_tasks)
            or bool(factories_map)
            or bool(visited_buildings)
        )

        # 原生表 1：净需求缺口表
        inst_by_bldg, long_by_bldg, _, _ = _extract_gap_maps_fac(ctx)
        instant_craft_gaps: dict[str, int] = {}
        for bldg_map in inst_by_bldg.values():
            for item_name, qty in bldg_map.items():
                instant_craft_gaps[item_name] = instant_craft_gaps.get(item_name, 0) + qty
        long_craft_gaps: dict[str, int] = {}
        for bldg_map in long_by_bldg.values():
            for item_name, qty in bldg_map.items():
                long_craft_gaps[item_name] = long_craft_gaps.get(item_name, 0) + qty

        net_gap_rows: list[dict[str, Any]] = []
        seen_gap_items: set[str] = set()
        for item_name, gap_qty in instant_craft_gaps.items():
            if gap_qty <= 0:
                continue
            seen_gap_items.add(item_name)
            crafted = instant_totals.get(item_name, 0) if s4_ran else 0
            rem = max(0, int(gap_qty) - int(crafted))
            status_text = (
                f"本轮秒产 {crafted}"
                if rem == 0
                else f"本轮秒产 {crafted} · 余缺 {rem}"
            )
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "秒产",
                    "gap": int(gap_qty),
                    "progress": status_text,
                }
            )
        for item_name, gap_qty in long_craft_gaps.items():
            if gap_qty <= 0 or item_name in seen_gap_items:
                continue
            seen_gap_items.add(item_name)
            queued = long_totals.get(item_name, 0) if s4_ran else 0
            rem = (
                pending_gaps.get(item_name, max(0, int(gap_qty) - int(queued)))
                if s4_ran
                else int(gap_qty)
            )
            status_text = (
                f"本轮入队 {queued}"
                if rem == 0
                else f"本轮入队 {queued} · 余缺 {rem}"
            )
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "长耗时",
                    "gap": int(gap_qty),
                    "progress": status_text,
                }
            )
        for item_name, rem_qty in pending_gaps.items():
            if rem_qty <= 0 or item_name in seen_gap_items:
                continue
            seen_gap_items.add(item_name)
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "秒产" if item_name in effective_instant_set else "长耗时",
                    "gap": int(rem_qty),
                    "progress": f"挂起待排 {rem_qty}",
                }
            )

        # 原生表 2：当日实测秒产清单表
        instant_rows: list[dict[str, Any]] = []
        for item_name in sorted(observed_instant_set):
            crafted_now = instant_totals.get(item_name, 0) if s4_ran else 0
            instant_rows.append(
                {
                    "item": item_name,
                    "source": "当日实测(≤5s/瞬领)",
                    "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "已记录",
                }
            )
        for item_name in sorted(predicted_instant_set - observed_instant_set):
            crafted_now = instant_totals.get(item_name, 0) if s4_ran else 0
            instant_rows.append(
                {
                    "item": item_name,
                    "source": "固定减时预判",
                    "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "待实测",
                }
            )

        factory_tables: list[dict[str, Any]] = [
            {
                "id": "factory_net_gaps",
                "label": "净需求缺口表",
                "title": "净需求缺口表",
                "columns": [
                    {"key": "item", "label": "商品"},
                    {"key": "type", "label": "排产类型"},
                    {"key": "gap", "label": "净缺口"},
                    {"key": "progress", "label": "本轮状态"},
                ],
                "rows": net_gap_rows,
            },
            {
                "id": "factory_instant_items",
                "label": "当日实测秒产清单表",
                "title": "当日实测秒产清单表",
                "columns": [
                    {"key": "item", "label": "商品"},
                    {"key": "source", "label": "判定来源"},
                    {"key": "craftedNow", "label": "本轮秒产"},
                ],
                "rows": instant_rows,
            },
        ]
        if seed_factory_plan is not None:
            seed_plan_rows: list[dict[str, Any]] = []
            for entry in seed_factory_plan_entries:
                qty = int(entry.get("quantity", 0) or 0)
                if qty <= 0:
                    continue
                seed = str(entry.get("seed", ""))
                seed_plan_rows.append(
                    {
                        "tier": str(entry.get("tierLabel", entry.get("tier", ""))),
                        "seed": seed,
                        "quantity": qty,
                        "queued": int(seed_factory_queued.get(seed, 0)),
                        "reason": str(entry.get("reason", "")),
                    }
                )
            factory_tables.append(
                {
                    "id": "seed_factory_plan",
                    "label": "选种厂三层排产表",
                    "title": "选种厂三层排产表",
                    "columns": [
                        {"key": "tier", "label": "层级"},
                        {"key": "seed", "label": "作物种子"},
                        {"key": "quantity", "label": "规划数量"},
                        {"key": "queued", "label": "本轮入队"},
                        {"key": "reason", "label": "原因"},
                    ],
                    "rows": seed_plan_rows,
                }
            )

        header_stats: list[dict[str, Any]] = [
            {
                "label": "已巡检工厂",
                "value": f"{visited_count} 座",
                "color": "green" if visited_count > 0 else "blue",
            },
            {"label": "本轮秒产", "value": f"{instant_total} 件"},
            {"label": "本轮长排", "value": f"{long_total} 槽"},
            {
                "label": "生效备货",
                "value": str(projection.factory.effective_keep_stock),
            },
        ]

        overview: dict[str, Any] = {
            "schemaVersion": 1,
            "kind": "factory",
            "summary": {
                "count": visited_count,
                "disabled": list(projection.factory.disabled_factories_short),
                "demandProduce": projection.factory.demand_produce_enabled,
                "instantItemCount": effective_instant_count,
                "idleRestockedTotal": idle_restocked_total,
            },
            "factories": factories_payload,
        }

        if idle_restocked_total > 0:
            kv_list.append(
                {
                    "label": "闲时补库",
                    "value": f"{idle_restocked_total} 件",
                }
            )

        if s4_ran:
            base_title = (
                "工厂排产零点击短路跳过（未到期/满槽无待排）"
                if pass2_short_circuited
                else f"工厂排产完成（秒产 {instant_total} 件 · 排队 {long_total} 槽）"
            )
            latest_title = (
                f"{base_title} · 闲时补库 {idle_restocked_total} 件"
                if idle_restocked_total > 0
                else base_title
            )
            latest_desc = (
                f"动态闭环巡检 {visited_count} 座生产建筑 · 需求源：{active_prio_text}"
            )
            latest_status = (
                "success"
                if (instant_total > 0 or long_total > 0 or idle_restocked_total > 0)
                else "info"
            )
        elif s1_ran:
            latest_title = f"阶段 1 工厂收货建账完成（{visited_count} 座）"
            latest_desc = (
                f"需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
            )
            latest_status = "success" if visited_count > 0 else "info"
        else:
            latest_title = (
                "内部排产投影已加载"
                if projection.factory.enabled
                else "工厂排产未开启"
            )
            latest_desc = (
                f"生效需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
            )
            latest_status = "running" if projection.factory.enabled else "waiting"

        _ = daily_ledger
        proj_summary = (
            getattr(ctx, "projection_summary", None) or projection.to_summary_dict()
        )
        return CardContribution(
            card_name="工厂",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            overview=overview,
            overview_kind="factory",
            kv_list=kv_list,
            tables=factory_tables,
            meta={"schedulingProjection": proj_summary["factory"]},
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "DEFAULT_FACTORY_QUEUE_CAPACITY",
    "DEFAULT_INSTANT_ANIMATION_PROBE_S",
    "DEFAULT_INSTANT_STAY_INTERVAL_S",
    "DEFAULT_SLOT1_NON_INSTANT_PROBE_S",
    "FACT_BASIC_FIXED_REDUCTION",
    "FACT_FACTORY_SNAPSHOT",
    "FACTORY_CLAIMABLE_PT",
    "FACTORY_CLAIMABLE_ROI",
    "FACTORY_DETAIL_ROI",
    "FACTORY_NEXT_ARROW_PT",
    "FACTORY_PREV_ARROW_PT",
    "FACTORY_PRODUCE_BTN_PT",
    "FACTORY_PRODUCE_DURATION_ROI",
    "FACTORY_QUEUE_ROI",
    "FACTORY_QUEUE_SLOT_W",
    "FACTORY_QUEUE_SLOT_XS",
    "FACTORY_QUEUE_SLOT_Y1",
    "FACTORY_QUEUE_SLOT_Y2",
    "FACTORY_RECIPE_COL_X1S",
    "FACTORY_RECIPE_COL_X2S",
    "FACTORY_RECIPE_ROW_Y1S",
    "FACTORY_RECIPE_ROW_Y2S",
    "FACTORY_RECIPE_SCROLL_FROM_PT",
    "FACTORY_RECIPE_SCROLL_TO_PT",
    "FACTORY_RECIPE_SLOT_XS",
    "FACTORY_RECIPE_SLOT_YS",
    "FACTORY_SLOT1_COUNTDOWN_ROI",
    "FACTORY_TITLE_ROI",
    "FACTORY_TOAST_ROI",
    "FALLBACK_START_FACTORY_PT",
    "FactoryCollectTask",
    "FactoryProduceTask",
    "IslandFactoryModule",
    "MAX_FACTORY_LOOP_STEPS",
    "MAX_IDLE_INSTANT_PER_BUILDING",
    "START_FACTORY_PT",
    "SeedFactoryQueueExecutionResult",
    "build_seed_factory_three_tier_plan",
    "check_recipe_detail_precondition",
    "claim_factory_claimable_bubble",
    "click_factory_recipe_slot",
    "detect_unlocked_green_recipe_cells",
    "enter_factory_ring_to_building",
    "execute_seed_factory_three_tier_plan",
    "extract_degreened_recipe_template",
    "extract_free_working_stock",
    "identify_queue_slots_self_referenced",
    "ordered_recipes_for_building",
    "parse_detail_stock_cap",
    "parse_detail_stock_quantity",
    "parse_factory_detail_stock",
    "parse_factory_title",
    "parse_named_counts",
    "parse_produce_button_duration_seconds",
    "recipe_slot_point",
    "resolve_recipe_slot_index",
    "sync_live_free_working_stock",
    "withdraw_factory_panel",
]
