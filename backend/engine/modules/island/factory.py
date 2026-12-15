"""基地生产建筑一趟收货建账与二趟秒产 / 6 槽排产模块（`island.factory`）。

独立职责（ADR-0001 / ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 1（`StageSlot.OBSERVATION`，`priority=20`）：按起点建筑名动态 `< / >` 闭环遍历全部已解锁常驻生产建筑，
   签发 `VerifiedAnchorProof` 安全收取待领成品、直读详情卡库存与 6 槽在产队列、执行首槽 `<= 5s` 动态秒产自校准落盘；
   未知/位移建筑仅当前会话局部降级跳过，不中断其余工厂巡检。
2. 阶段 4（`StageSlot.PRODUCTION`，`priority=20`）：满槽且无秒产缺口时直接零点击短路；否则二趟动态遍历每座生产建筑，
   优先收待领成品 -> 原地连搓秒产刚性缺口 -> 排长耗时刚性缺口（含 `<= 5s` 动态转秒产）-> 保护挂起缺口共享紧缺原料 ->
   单厂单轮 `<= 10` 件空闲秒产节流 -> 长耗时 6 槽空闲排产（含海水淡水优先、选种厂双轨护绿洲原种、兵工厂 6 项水位、
   前置挂起缺口至少预留 1 空槽，以及详情卡 `stock_cap / shortage` 双重准入防盲点生产）。
3. 卡片投影（「工厂」）：原生 `overview(kind='factory')`（严禁伪造精确倒计时 `endsAt`）、
   `factory_net_gaps` 净需求缺口表与 `factory_instant_items` 当日实测秒产清单表。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any, Literal

import cv2
import numpy as np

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
from backend.engine.modules.island._supply_helpers import (
    FARM_WAVE_STATE_KEY,
    RED_BACK_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    ensure_stage1_camera_reset,
    extract_free_working_stock,
    live_now_ms,
    ocr_roi,
    parse_duration_seconds,
    parse_named_counts,
    pause_instant_craft,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sync_context_from_shared_ledger,
    sync_working_stock_to_context,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FactoryPass2BuildingResult,
)
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    FACTORY_OFFICIAL_TO_SHORT,
    RecipeNode,
    normalize_factory_to_official,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
    plan_seed_factory_restock,
)
from backend.vision.pipeline import parse_fraction
from backend.vision.ports import CapturedFrame, OcrLine

FACTORY_WAVE_STATE_KEY = "island.factory:_wave_state"

# 基准 894×1674 坐标系 ROI 与安全点击点（绝不触碰 factory_slot1_speedup 与 factory_auto_produce_vip 等 10 类硬黑名单）
START_FACTORY_PT: tuple[float, float] = (680.0, 1220.0)
FALLBACK_START_FACTORY_PT: tuple[float, float] = (495.0, 1362.0)
FACTORY_PREV_ARROW_PT: tuple[float, float] = (42.0, 395.0)
FACTORY_NEXT_ARROW_PT: tuple[float, float] = (852.0, 395.0)
FACTORY_CLAIMABLE_PT: tuple[float, float] = (720.0, 580.0)

FACTORY_TITLE_ROI: tuple[int, int, int, int] = (200, 718, 700, 788)
FACTORY_CLAIMABLE_ROI: tuple[int, int, int, int] = (620, 560, 840, 690)
FACTORY_DETAIL_ROI: tuple[int, int, int, int] = (220, 1260, 500, 1440)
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

FACTORY_PRODUCE_BTN_PT: tuple[float, float] = (670.0, 1568.0)
FACTORY_TOAST_ROI: tuple[int, int, int, int] = (200, 600, 700, 700)

MAX_FACTORY_LOOP_STEPS = 24
DEFAULT_FACTORY_QUEUE_CAPACITY = 6
MAX_IDLE_INSTANT_PER_BUILDING = 10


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


def identify_queue_slots_self_referenced(
    frame_bgr: np.ndarray,
    templates: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> list[str | None]:
    """使用同面板已解锁绿格去绿底掩码模板，对上方 6 个队列槽执行零外部模板归一化自匹配。"""
    if (
        frame_bgr is None
        or frame_bgr.ndim != 3
        or frame_bgr.shape[0] < FACTORY_QUEUE_SLOT_Y2
        or frame_bgr.shape[1] < max(FACTORY_QUEUE_SLOT_XS) + FACTORY_QUEUE_SLOT_W
    ):
        return [None] * len(FACTORY_QUEUE_SLOT_XS)

    results: list[str | None] = []
    scales = (0.78, 0.82, 0.86, 0.90, 0.94, 0.98, 1.02)
    for sx in FACTORY_QUEUE_SLOT_XS:
        q_slot = frame_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ]
        inner = q_slot[14:-14, 14:-14]
        if inner.size == 0 or float(np.std(inner.astype(np.float32))) < 12.0:
            results.append(None)
            continue
        if not templates:
            results.append(None)
            continue

        best_item: str | None = None
        best_score = -1e9
        for item_name, tmpl_bgr, fg_mask in templates:
            item_best = -1e9
            for sc in scales:
                th = max(16, int(round(tmpl_bgr.shape[0] * sc)))
                tw = max(16, int(round(tmpl_bgr.shape[1] * sc)))
                if th > q_slot.shape[0] or tw > q_slot.shape[1]:
                    continue
                rt = cv2.resize(tmpl_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                rm = cv2.resize(fg_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                if int(cv2.countNonZero(rm)) < 30:
                    continue
                res_sq = cv2.matchTemplate(q_slot, rt, cv2.TM_SQDIFF_NORMED, mask=rm)
                res_cc = cv2.matchTemplate(q_slot, rt, cv2.TM_CCOEFF_NORMED, mask=rm)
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


def check_recipe_detail_precondition(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    node: RecipeNode | None = None,
    live_calibrated_items: set[str] | None = None,
    working_stock: dict[str, int] | None = None,
    mandatory_gap_ref: dict[str, int] | None = None,
) -> Literal["ok", "stock_cap", "shortage", "already_satisfied"]:
    """排产前详情卡实时 OCR 双重准入校验（ADR-0001 / ADR-0012）：实时覆写实机 owned 库存真值，库存达上限、刚性缺口已由实机库存满足或原料不足时绝不盲点生产。"""
    detail_lines = ocr_roi(
        ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail"
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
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
            if (
                ctx.ledger is not None
                and node is not None
                and (live_calibrated_items is None or node.item not in live_calibrated_items)
            ):
                if live_calibrated_items is not None:
                    live_calibrated_items.add(node.item)
                if ctx.observe_live_stock(node.item, cur_qty) and working_stock is not None:
                    sync_context_from_shared_ledger(ctx)
                    working_stock[node.item] = max(
                        0, cur_qty - ctx.reserved_inventory.get(node.item, 0)
                    )
                    if mandatory_gap_ref is not None and ctx.ledger.gap_plan is not None:
                        new_net_gap = max(
                            0,
                            int(ctx.ledger.gap_plan.factory_net_gaps.get(node.item, 0)),
                        )
                        mandatory_gap_ref[node.item] = new_net_gap
                        if new_net_gap <= 0:
                            return "already_satisfied"
            if cap_qty > 0 and cur_qty >= cap_qty:
                return "stock_cap"
            continue
        if "已达上限" in txt:
            return "stock_cap"
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
            if ctx.ledger is not None and node is not None:
                matched_ing = ""
                for cand_ing in ing_names:
                    if cand_ing in txt:
                        matched_ing = cand_ing
                        break
                if not matched_ing and len(node.ingredients) == 1:
                    matched_ing = node.ingredients[0][0]
                if matched_ing and (
                    live_calibrated_items is None or matched_ing not in live_calibrated_items
                ):
                    if live_calibrated_items is not None:
                        live_calibrated_items.add(matched_ing)
                    if ctx.observe_live_stock(matched_ing, owned) and working_stock is not None:
                        sync_context_from_shared_ledger(ctx)
                        working_stock[matched_ing] = max(
                            0, owned - ctx.reserved_inventory.get(matched_ing, 0)
                        )
            if need > 0 and owned < need:
                return "shortage"
    return "ok"


class IslandFactoryModule(BaseGameplayModule):
    """常驻生产建筑动态 `< / >` 一趟收货建账与二趟秒产/6 槽排产模块（`island.factory` -> 「工厂」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        domain="island",
        stage_slots=(StageSlot.OBSERVATION, StageSlot.PRODUCTION),
        priority=20,
    )
    tasks = (
        TaskDescriptor(
            task_id="island.factory:collect",
            display_name="工厂收货建账",
            role=TaskRole.BOOTSTRAP,
            default_order=40,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=False,
            preemptible=True,
        ),
        TaskDescriptor(
            task_id="island.factory:produce",
            display_name="工厂排产",
            role=TaskRole.PRODUCER,
            default_tier=PriorityTier.P2,
            default_order=20,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=True,
            supplies_categories=("crafted",),
            preemptible=True,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        fac_cfg = ctx.projection.factory
        if not fac_cfg.enabled:
            return TaskEligibility.disabled("网页配置工厂总开关未开启")
        if task_id == "island.factory:produce" and not fac_cfg.produce_enabled:
            return TaskEligibility.disabled("网页配置工厂排产开关未开启")
        return TaskEligibility.runnable()

    @staticmethod
    def _step_factory_ring(
        ctx: CycleContext,
        direction: str = "prev",
        *,
        frame: CapturedFrame,
        panel_verified: bool = True,
        stage_prefix: str = "stage1",
    ) -> bool:
        if direction != "next":
            safe_click(
                ctx,
                FACTORY_PREV_ARROW_PT[0],
                FACTORY_PREV_ARROW_PT[1],
                label=f"{stage_prefix}:factory_prev_arrow",
                safe_radius_px=6.0,
            )
            return True
        return click_verified_modal_control(
            ctx,
            frame,
            anchor_name="factory_next_arrow",
            expected_pt=FACTORY_NEXT_ARROW_PT,
            panel_verified=panel_verified,
            label=f"{stage_prefix}:factory_next_arrow",
            safe_radius_px=6.0,
        )

    @staticmethod
    def _open_start_factory_with_bubble_retry(
        ctx: CycleContext,
        *,
        stage_prefix: str,
    ) -> tuple[CapturedFrame, str | None, int | None, str]:
        """点击起点金属厂入口进入面板：若首击命中待领成品气泡导致标题为空，自动补点第 2 下；仍未打开则尝试选种厂备选入口。"""
        safe_click(
            ctx,
            START_FACTORY_PT[0],
            START_FACTORY_PT[1],
            label=f"{stage_prefix}:open_start_factory",
        )
        frame = capture_frame(ctx)
        dismiss_shortage_modal_if_present(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")
        official_name, level, raw_title = parse_factory_title(title_lines)

        if official_name is None and not raw_title:
            safe_click(
                ctx,
                START_FACTORY_PT[0],
                START_FACTORY_PT[1],
                label=f"{stage_prefix}:open_start_factory_retry",
            )
            frame = capture_frame(ctx)
            dismiss_shortage_modal_if_present(ctx, frame)
            title_lines = ocr_roi(
                ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
            )
            official_name, level, raw_title = parse_factory_title(title_lines)

        if official_name is None and not raw_title:
            for attempt_idx in range(2):
                suffix = "_retry" if attempt_idx > 0 else ""
                safe_click(
                    ctx,
                    FALLBACK_START_FACTORY_PT[0],
                    FALLBACK_START_FACTORY_PT[1],
                    label=f"{stage_prefix}:open_fallback_factory{suffix}",
                )
                frame = capture_frame(ctx)
                dismiss_shortage_modal_if_present(ctx, frame)
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
                )
                official_name, level, raw_title = parse_factory_title(title_lines)
                if official_name is not None or raw_title:
                    break

        return frame, official_name, level, raw_title

    @staticmethod
    def _has_ingredients(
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

    @staticmethod
    def _deduct_ingredients(node: RecipeNode, stock: dict[str, int]) -> None:
        for ing_name, req_qty in node.ingredients:
            stock[ing_name] = max(0, stock.get(ing_name, 0) - req_qty)

    @staticmethod
    def _compute_pending_ingredient_reservations(
        recipes: Mapping[str, RecipeNode],
        pending_gaps: Mapping[str, int],
    ) -> dict[str, int]:
        """汇总所有尚未满足/挂起刚性缺口所需的共享原料预留量，防止空闲排产偷吃紧缺原料。"""
        reserved: dict[str, int] = {}
        for item_name, qty in pending_gaps.items():
            if qty <= 0:
                continue
            node = recipes.get(item_name)
            if node is None:
                continue
            for ing_name, per_unit in node.ingredients:
                reserved[ing_name] = reserved.get(ing_name, 0) + qty * per_unit
        return reserved

    @staticmethod
    def _get_idle_candidates_for_building(
        ctx: CycleContext,
        official_name: str,
        *,
        working_stock: Mapping[str, int],
        working_in_progress: Mapping[str, int],
        farm_seed_demands: Mapping[str, int],
        building_level: int | None = None,
    ) -> list[tuple[str, int]]:
        """按建筑类型返回 `(item_name, target_need_qty)` 列表：常规厂 keepStock、淡水优先、选种厂双轨、兵工厂 6 项水位。"""
        fac_proj = ctx.projection.factory
        policy = fac_proj.get_building(official_name)
        if policy is None or not policy.produce_enabled:
            return []

        if official_name == "选种厂":
            planned_seeds = plan_seed_factory_restock(
                ctx.projection,
                seed_inventory=working_stock,
                seed_in_production=working_in_progress,
                farm_seed_demands=farm_seed_demands,
            )
            return [(k, v) for k, v in planned_seeds.items() if v > 0]

        if official_name == "兵工厂":
            planned_arsenal = plan_arsenal_factory_restock(
                ctx.projection,
                inventory=working_stock,
                in_production=working_in_progress,
            )
            return [(k, v) for k, v in planned_arsenal.items() if v > 0]

        if not policy.idle_restock_enabled:
            return []

        bldg_nodes = [
            n
            for n in ctx.recipes.values()
            if n.category == "crafted"
            and n.building_official == official_name
            and (
                building_level is None
                or n.unlock_level is None
                or n.unlock_level <= building_level
            )
        ]
        bldg_nodes.sort(key=lambda n: (999 if n.slot is None else n.slot, n.item))

        candidates: list[tuple[str, int]] = []
        if official_name == "海水提取厂" and fac_proj.fresh_water.enabled:
            fw_node = ctx.recipes.get("淡水")
            if fw_node is not None:
                fw_target = min(
                    fac_proj.fresh_water.effective_stock,
                    fw_node.stock_cap or ctx.projection.native_stock_cap,
                )
                fw_cur = working_stock.get("淡水", 0) + working_in_progress.get(
                    "淡水", 0
                )
                fw_need = max(0, fw_target - fw_cur)
                if fw_need > 0:
                    candidates.append(("淡水", fw_need))

        for node in bldg_nodes:
            if (
                official_name == "海水提取厂"
                and node.item == "淡水"
                and fac_proj.fresh_water.enabled
            ):
                continue
            cap = (
                node.stock_cap
                if node.stock_cap > 0
                else ctx.projection.native_stock_cap
            )
            target = min(policy.effective_keep_stock, cap)
            if target <= 0:
                continue
            cur = working_stock.get(node.item, 0) + working_in_progress.get(
                node.item, 0
            )
            need = max(0, target - cur)
            if need > 0:
                candidates.append((node.item, need))

        return candidates

    def try_click_produce_once(
        self,
        ctx: CycleContext,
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
    ) -> tuple[
        Literal[
            "crafted_instant",
            "queued_long",
            "queue_full",
            "stock_cap",
            "shortage",
            "already_satisfied",
        ],
        bool,
    ]:
        """单次安全排产：按需滚动至第 3 行 -> 选配方 -> 详情卡库存/原料双重 OCR 准入 -> 点击生产 -> 检测秒产信号并瞬领。"""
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
                safe_drag(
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
                safe_drag(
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
        safe_click(
            ctx,
            slot_pt[0],
            slot_pt[1],
            label=f"stage4:select_recipe:{official_name}:{node.item}",
            safe_radius_px=4.0,
            settle_s=0.05 if is_instant_mode else None,
        )
        detail_frame = capture_frame(ctx)
        if dismiss_shortage_modal_if_present(
            ctx, detail_frame, label="stage3_6_shortage_modal_close"
        ):
            return "shortage", False
        detail_gate = check_recipe_detail_precondition(
            ctx,
            detail_frame,
            node=node,
            live_calibrated_items=live_calibrated_items,
            working_stock=working_stock,
            mandatory_gap_ref=mandatory_gap_ref,
        )
        if detail_gate == "already_satisfied":
            return "already_satisfied", False
        if detail_gate == "stock_cap":
            return "stock_cap", False
        if detail_gate == "shortage":
            return "shortage", False

        safe_click(
            ctx,
            FACTORY_PRODUCE_BTN_PT[0],
            FACTORY_PRODUCE_BTN_PT[1],
            label=f"stage4:produce:{official_name}:{node.item}",
            safe_radius_px=6.0,
            settle_s=0.0,
        )
        if is_instant_mode:
            pause_instant_craft(ctx)
        else:
            safe_settle = max(0.0, float(ctx.post_click_settle_s))
            if safe_settle > 0.0:
                from backend.engine.modules.island._supply_helpers import (
                    sleep_interruptible,
                )

                sleep_interruptible(ctx, safe_settle)

        post_frame = capture_frame(ctx)
        if dismiss_shortage_modal_if_present(
            ctx, post_frame, label="stage3_6_shortage_modal_close"
        ):
            return "shortage", False

        toast_lines = ocr_roi(
            ctx, post_frame, FACTORY_TOAST_ROI, roi_name="factory_toast"
        )
        toast_text = "".join(line.text for line in toast_lines)
        if "队列已满" in toast_text:
            return "queue_full", False
        if "库存已达上限" in toast_text or "已达上限" in toast_text:
            return "stock_cap", False

        claim_lines = ocr_roi(
            ctx, post_frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
        )
        claim_text = "".join(line.text for line in claim_lines)
        slot1_lines = ocr_roi(
            ctx,
            post_frame,
            FACTORY_SLOT1_COUNTDOWN_ROI,
            roi_name="factory_slot1_countdown",
        )
        slot1_text = " ".join(line.text.strip() for line in slot1_lines)
        rem_secs = parse_duration_seconds(slot1_text) if slot1_text else 0

        is_now_claimable = (
            ("可领取" in claim_text)
            or ("领取" in claim_text)
            or ("可领取" in slot1_text)
        )
        is_short_countdown = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS

        if is_instant_mode or is_now_claimable or is_short_countdown:
            if is_short_countdown and not is_now_claimable:
                from backend.engine.modules.island._supply_helpers import (
                    sleep_interruptible,
                )

                sleep_interruptible(ctx, float(rem_secs))
            click_verified_modal_control(
                ctx,
                post_frame,
                anchor_name="factory_claimable",
                expected_pt=FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"stage4:instant_claim:{official_name}:{node.item}",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
            return "crafted_instant", (is_now_claimable or is_short_countdown)

        return "queued_long", False

    async def _run_stage1_factory_pass(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        if not ctx.projection.factory.enabled:
            return None

        factories: dict[str, FactoryBuildingSnapshot] = {}
        visited_order: list[str] = []
        visited_set: set[str] = set()
        observed_instant: set[str] = set()
        loop_direction = ctx.factory_loop_direction or "prev"

        initial_entry: tuple[CapturedFrame, str | None, int | None, str] | None = (
            self._open_start_factory_with_bubble_retry(ctx, stage_prefix="stage1")
        )
        start_official: str | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            raise_if_interrupted(ctx)
            if initial_entry is not None:
                frame, official_name, level, raw_title = initial_entry
                initial_entry = None
            else:
                frame = capture_frame(ctx)
                dismiss_shortage_modal_if_present(ctx, frame)
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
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
                        stage="stage1_factory_loop",
                        frame_bgr=frame.frame_bgr,
                    )
                if start_official is None and step_idx == 0:
                    break
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="stage1",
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
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="stage1",
                ):
                    break
                continue

            policy = ctx.projection.factory.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled
                if policy is not None
                else ctx.projection.factory.gain_enabled
            )

            claimed_finished = False
            claim_lines = ocr_roi(
                ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
            )
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_finished = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"stage1:claim_factory:{official_name}",
                    safe_radius_px=4.0,
                )

            green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
            ordered_bldg_recipes = ordered_recipes_for_building(
                ctx.recipes, official_name
            )
            latest_panel_frame = frame
            slot1_matched_item = ""

            if green_cells and ordered_bldg_recipes:
                bldg_stock: dict[str, int] = {}
                templates: list[tuple[str, np.ndarray, np.ndarray]] = []
                tenth_unlocked = False

                for r, c, _gr in green_cells:
                    slot_idx = r * 5 + c
                    if slot_idx == 9:
                        tenth_unlocked = True
                    if slot_idx >= len(ordered_bldg_recipes):
                        continue
                    rec_node = ordered_bldg_recipes[slot_idx]
                    cell_img = frame.frame_bgr[
                        FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
                        FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                    ]
                    extracted = extract_degreened_recipe_template(cell_img)
                    if extracted is not None:
                        templates.append((rec_node.item, extracted[0], extracted[1]))

                    safe_click(
                        ctx,
                        FACTORY_RECIPE_SLOT_XS[c],
                        FACTORY_RECIPE_SLOT_YS[r],
                        label=f"stage1:inspect_recipe:{official_name}:{rec_node.item}",
                        safe_radius_px=4.0,
                    )
                    latest_panel_frame = capture_frame(ctx)
                    d_lines = ocr_roi(
                        ctx,
                        latest_panel_frame,
                        FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",
                    )
                    qty = parse_detail_stock_quantity(d_lines)
                    if qty is not None:
                        bldg_stock[rec_node.item] = max(0, qty)

                # 当 level > 10 或第 10 格已解锁变绿，且该厂总配方数 > 10 时，上滑一次扫描第 3 行 (slot 11~13)
                if len(ordered_bldg_recipes) > 10 and (
                    (level is not None and level > 10) or tenth_unlocked
                ):
                    safe_drag(
                        ctx,
                        FACTORY_RECIPE_SCROLL_FROM_PT[0],
                        FACTORY_RECIPE_SCROLL_FROM_PT[1],
                        FACTORY_RECIPE_SCROLL_TO_PT[0],
                        FACTORY_RECIPE_SCROLL_TO_PT[1],
                        label=f"stage1:scroll_recipe_row3:{official_name}",
                    )
                    scrolled_frame = capture_frame(ctx)
                    latest_panel_frame = scrolled_frame
                    row3_green = detect_unlocked_green_recipe_cells(
                        scrolled_frame.frame_bgr, row_indices=(1,)
                    )
                    for _r, c, _gr in row3_green:
                        slot_idx = 10 + c
                        if slot_idx >= len(ordered_bldg_recipes):
                            continue
                        rec_node = ordered_bldg_recipes[slot_idx]
                        cell_img = scrolled_frame.frame_bgr[
                            FACTORY_RECIPE_ROW_Y1S[1] : FACTORY_RECIPE_ROW_Y2S[1],
                            FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                        ]
                        extracted = extract_degreened_recipe_template(cell_img)
                        if extracted is not None:
                            templates.append(
                                (rec_node.item, extracted[0], extracted[1])
                            )
                        safe_click(
                            ctx,
                            FACTORY_RECIPE_SLOT_XS[c],
                            FACTORY_RECIPE_SLOT_YS[1],
                            label=f"stage1:inspect_recipe:{official_name}:{rec_node.item}",
                            safe_radius_px=4.0,
                        )
                        latest_panel_frame = capture_frame(ctx)
                        d_lines = ocr_roi(
                            ctx,
                            latest_panel_frame,
                            FACTORY_DETAIL_ROI,
                            roi_name="factory_detail",
                        )
                        qty = parse_detail_stock_quantity(d_lines)
                        if qty is not None:
                            bldg_stock[rec_node.item] = max(0, qty)

                slot_items = identify_queue_slots_self_referenced(
                    frame.frame_bgr, templates
                )
                bldg_in_progress = {}
                for s_item in slot_items:
                    if s_item is not None:
                        bldg_in_progress[s_item] = (
                            bldg_in_progress.get(s_item, 0) + 1
                        )
                if slot_items and slot_items[0] is not None:
                    slot1_matched_item = slot_items[0]
                queue_occupied = min(
                    DEFAULT_FACTORY_QUEUE_CAPACITY,
                    sum(1 for s_item in slot_items if s_item is not None),
                )
                free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)
            else:
                detail_lines = ocr_roi(
                    ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
                )
                bldg_stock = parse_factory_detail_stock(detail_lines)

                queue_lines = ocr_roi(
                    ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue"
                )
                bldg_in_progress = parse_named_counts(queue_lines)
                queue_occupied = min(
                    DEFAULT_FACTORY_QUEUE_CAPACITY, sum(bldg_in_progress.values())
                )
                free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)

            bldg_observed_instant: list[str] = []
            slot1_lines = ocr_roi(
                ctx,
                frame,
                FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",
            )
            slot1_text = " ".join(line.text.strip() for line in slot1_lines)
            if slot1_text:
                rem_secs = parse_duration_seconds(slot1_text)
                if (0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS) or (
                    "可领取" in slot1_text
                ):
                    slot1_item = (
                        slot1_matched_item
                        or next(iter(bldg_in_progress.keys()), "")
                        or next(iter(bldg_stock.keys()), "")
                    )
                    if slot1_item:
                        bldg_observed_instant.append(slot1_item)
                        observed_instant.add(slot1_item)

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
            )

            if not self._step_factory_ring(
                ctx,
                loop_direction,
                frame=latest_panel_frame,
                panel_verified=True,
                stage_prefix="stage1",
            ):
                break

        safe_click(
            ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:close_factory_panel"
        )

        ctx.factories = factories
        ctx.visited_buildings = tuple(visited_order)
        for official_name, fac in factories.items():
            ctx.stock.update(fac.stock)
            for item_name, qty in fac.in_progress.items():
                ctx.in_progress[item_name] = ctx.in_progress.get(item_name, 0) + qty
            ctx.free_slots_by_building[official_name] = fac.free_slots

        if observed_instant:
            ctx.observed_instant_items.update(observed_instant)
            saved_ledger = await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                sorted(observed_instant),
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),
            )
            ctx.daily_ledger = dict(saved_ledger)

        claimed_factories = [
            name for name, snap in factories.items() if snap.claimed_finished
        ]
        if not claimed_factories:
            return None

        return StageModuleOutcome(
            event=StageEventContribution(
                module="工厂",
                status="success",
                title="阶段 1 收货建账完成",
                desc=(
                    f"工厂收货 {len(claimed_factories)} 座"
                    f"（{'、'.join(claimed_factories[:4])}）"
                ),
                meta={
                    "claimedFactories": claimed_factories,
                    "visitedBuildings": list(visited_order),
                },
                priority=10,
            ),
            busy_work=False,
        )

    async def _run_stage4_factory_pass2(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        fac_proj = ctx.projection.factory

        if not fac_proj.enabled or not fac_proj.produce_enabled:
            ctx.pass2_short_circuited = True
            ctx.pending_unmet_gaps = dict(ctx.long_craft_gaps)
            return None

        stage1_factories = ctx.factories
        schedulable_snaps = [
            snap
            for name, snap in stage1_factories.items()
            if (not ctx.degradation.is_building_degraded(name))
            and (
                (fac_proj.get_building(name) is None)
                or fac_proj.get_building(name).produce_enabled  # type: ignore[union-attr]
            )
        ]

        has_mandatory_instant_gaps = bool(ctx.instant_craft_gaps)
        if (
            schedulable_snaps
            and all(snap.free_slots == 0 for snap in schedulable_snaps)
            and not any(snap.claimed_finished for snap in schedulable_snaps)
            and not has_mandatory_instant_gaps
        ):
            ctx.pass2_short_circuited = True
            ctx.pending_unmet_gaps = dict(ctx.long_craft_gaps)
            return None

        working_stock = extract_free_working_stock(ctx)
        working_in_progress = dict(ctx.in_progress)

        prior_observed: set[str] = set(ctx.observed_instant_items)
        if ctx.calibration is not None:
            prior_observed.update(ctx.calibration.observed_instant_items)
        for item in ctx.daily_ledger.get("observedInstantItems") or ():
            if isinstance(item, str) and item.strip():
                prior_observed.add(item.strip())

        effective_instant_items: set[str] = set(ctx.effective_instant_items)
        newly_observed_instant: set[str] = set()

        remaining_instant_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in ctx.instant_craft_gaps_by_building.items()
        }
        remaining_long_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in ctx.long_craft_gaps_by_building.items()
        }
        farm_seed_demands: dict[str, int] = {
            gap.seed_item: gap.plots_needed
            for gap in ctx.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }

        buildings_out: dict[str, FactoryPass2BuildingResult] = {}
        visited_order: list[str] = []
        visited_set: set[str] = set()
        instant_crafted_totals: dict[str, int] = {}
        long_queued_totals: dict[str, int] = {}
        loop_direction = ctx.factory_loop_direction or "prev"

        initial_entry_s4: tuple[CapturedFrame, str | None, int | None, str] | None = (
            self._open_start_factory_with_bubble_retry(ctx, stage_prefix="stage4")
        )
        start_official: str | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            raise_if_interrupted(ctx)
            shortage_dismissed = 0
            if initial_entry_s4 is not None:
                frame, official_name, parsed_level, _raw_title = initial_entry_s4
                initial_entry_s4 = None
            else:
                frame = capture_frame(ctx)
                shortage_dismissed = (
                    1
                    if dismiss_shortage_modal_if_present(
                        ctx, frame, label="stage3_6_shortage_modal_close"
                    )
                    else 0
                )
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
                )
                official_name, parsed_level, _raw_title = parse_factory_title(
                    title_lines
                )
            if official_name is None:
                if start_official is None and step_idx == 0:
                    break
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="stage4",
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
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    skipped_reason="building_degraded",
                )
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="stage4",
                ):
                    break
                continue

            policy = fac_proj.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled if policy is not None else fac_proj.gain_enabled
            )
            produce_allowed = (
                policy.produce_enabled
                if policy is not None
                else fac_proj.produce_enabled
            )

            snap1 = stage1_factories.get(official_name)
            free_slots = (
                snap1.free_slots
                if snap1 is not None
                else DEFAULT_FACTORY_QUEUE_CAPACITY
            )
            queue_cap = (
                snap1.queue_capacity
                if snap1 is not None
                else DEFAULT_FACTORY_QUEUE_CAPACITY
            )

            # (1) 优先收取阶段 2 交单腾出库容后的待领成品
            claimed_freed = False
            claim_lines = ocr_roi(
                ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
            )
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_freed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"stage4:claim_freed:{official_name}",
                    safe_radius_px=4.0,
                )
                if claimed_freed:
                    free_slots = min(queue_cap, free_slots + 1)

            if not produce_allowed:
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    claimed_freed_storage=claimed_freed,
                    free_slots_after=free_slots,
                    skipped_reason="produce_disabled",
                    shortage_modal_dismissed=shortage_dismissed,
                )
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="stage4",
                ):
                    break
                continue

            inst_mandatory_done: dict[str, int] = {}
            inst_idle_done: dict[str, int] = {}
            long_mandatory_done: dict[str, int] = {}
            long_idle_done: dict[str, int] = {}
            bldg_new_instant: list[str] = []
            queue_full_hit = False
            bldg_ordered_recipes = ordered_recipes_for_building(
                ctx.recipes, official_name
            )
            bldg_scroll_state = {"row3": False}

            # (2) 原地连搓秒产刚性需求缺口
            bldg_inst_gaps = remaining_instant_gaps.get(official_name, {})
            for idx_item, (item_name, need_qty) in enumerate(
                list(bldg_inst_gaps.items())
            ):
                node = ctx.recipes.get(item_name)
                if node is None or need_qty <= 0 or queue_full_hit:
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else ctx.projection.native_stock_cap
                )
                while bldg_inst_gaps.get(item_name, 0) > 0:
                    if (
                        working_stock.get(item_name, 0)
                        + ctx.reserved_inventory.get(item_name, 0)
                        >= cap
                    ):
                        break
                    if not self._has_ingredients(node, working_stock):
                        break
                    outcome, obs_flag = self.try_click_produce_once(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=True,
                        ordered_recipes=bldg_ordered_recipes,
                        scroll_state=bldg_scroll_state,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break
                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    working_stock[item_name] = (
                        working_stock.get(item_name, 0) + produced
                    )
                    bldg_inst_gaps[item_name] = max(
                        0, bldg_inst_gaps[item_name] - produced
                    )
                    inst_mandatory_done[item_name] = (
                        inst_mandatory_done.get(item_name, 0) + produced
                    )
                    instant_crafted_totals[item_name] = (
                        instant_crafted_totals.get(item_name, 0) + produced
                    )
                    if obs_flag and item_name not in prior_observed:
                        effective_instant_items.add(item_name)
                        newly_observed_instant.add(item_name)
                        if item_name not in bldg_new_instant:
                            bldg_new_instant.append(item_name)

            # (3) 排产长耗时刚性缺口（含首槽 <= 5s 动态自校准转原地连搓）
            bldg_long_gaps = remaining_long_gaps.get(official_name, {})
            has_blocked_mandatory_gap = False
            for idx_item, (item_name, need_qty) in enumerate(
                list(bldg_long_gaps.items())
            ):
                node = ctx.recipes.get(item_name)
                if node is None or need_qty <= 0:
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else ctx.projection.native_stock_cap
                )
                while bldg_long_gaps.get(item_name, 0) > 0:
                    is_now_instant = item_name in effective_instant_items
                    if (not is_now_instant) and free_slots <= 0:
                        break
                    if (
                        working_stock.get(item_name, 0)
                        + ctx.reserved_inventory.get(item_name, 0)
                        + working_in_progress.get(item_name, 0)
                        >= cap
                    ):
                        break
                    if not self._has_ingredients(node, working_stock):
                        has_blocked_mandatory_gap = True
                        break
                    outcome, obs_flag = self.try_click_produce_once(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=is_now_instant,
                        ordered_recipes=bldg_ordered_recipes,
                        scroll_state=bldg_scroll_state,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        has_blocked_mandatory_gap = True
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break

                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    bldg_long_gaps[item_name] = max(
                        0, bldg_long_gaps[item_name] - produced
                    )
                    if outcome == "crafted_instant":
                        working_stock[item_name] = (
                            working_stock.get(item_name, 0) + produced
                        )
                        inst_mandatory_done[item_name] = (
                            inst_mandatory_done.get(item_name, 0) + produced
                        )
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if obs_flag or (item_name not in effective_instant_items):
                            effective_instant_items.add(item_name)
                            if item_name not in prior_observed:
                                newly_observed_instant.add(item_name)
                                if item_name not in bldg_new_instant:
                                    bldg_new_instant.append(item_name)
                    else:
                        working_in_progress[item_name] = (
                            working_in_progress.get(item_name, 0) + produced
                        )
                        free_slots = max(0, free_slots - 1)
                        long_mandatory_done[item_name] = (
                            long_mandatory_done.get(item_name, 0) + produced
                        )
                        long_queued_totals[item_name] = (
                            long_queued_totals.get(item_name, 0) + produced
                        )

                if bldg_long_gaps.get(item_name, 0) > 0 and not self._has_ingredients(
                    node, working_stock
                ):
                    has_blocked_mandatory_gap = True

            # 汇总全部尚未满足的挂起刚性缺口，锁定其共享原料防空闲偷吃
            all_pending_gaps: dict[str, int] = {}
            for gmap in (remaining_instant_gaps, remaining_long_gaps):
                for items_map in gmap.values():
                    for k, v in items_map.items():
                        if v > 0:
                            all_pending_gaps[k] = all_pending_gaps.get(k, 0) + v
            shared_reserved = self._compute_pending_ingredient_reservations(
                ctx.recipes, all_pending_gaps
            )

            eff_bldg_level = (
                parsed_level
                if parsed_level is not None
                else (snap1.level if snap1 is not None else None)
            )
            idle_candidates = self._get_idle_candidates_for_building(
                ctx,
                official_name,
                working_stock=working_stock,
                working_in_progress=working_in_progress,
                farm_seed_demands=farm_seed_demands,
                building_level=eff_bldg_level,
            )

            # (4.1) 单厂单轮 <= 10 件空闲秒产节流
            idle_instant_count = 0
            if free_slots > 0 and not queue_full_hit:
                for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                    if (
                        idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING
                        or queue_full_hit
                    ):
                        break
                    if item_name not in effective_instant_items:
                        continue
                    node = ctx.recipes.get(item_name)
                    if node is None:
                        continue
                    cap = (
                        node.stock_cap
                        if node.stock_cap > 0
                        else ctx.projection.native_stock_cap
                    )
                    to_make = min(
                        need_qty, MAX_IDLE_INSTANT_PER_BUILDING - idle_instant_count
                    )
                    for _ in range(to_make):
                        if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                            break
                        if (
                            working_stock.get(item_name, 0)
                            + ctx.reserved_inventory.get(item_name, 0)
                            >= cap
                        ):
                            break
                        if not self._has_ingredients(
                            node, working_stock, shared_reserved
                        ):
                            break
                        outcome, obs_flag = self.try_click_produce_once(
                            ctx,
                            official_name=official_name,
                            node=node,
                            slot_fallback_idx=idx_item,
                            is_instant_mode=True,
                            ordered_recipes=bldg_ordered_recipes,
                            scroll_state=bldg_scroll_state,
                        )
                        if outcome == "shortage":
                            shortage_dismissed += 1
                            break
                        if outcome == "queue_full":
                            free_slots = 0
                            queue_full_hit = True
                            break
                        if outcome == "stock_cap":
                            break
                        self._deduct_ingredients(node, working_stock)
                        produced = max(1, node.yield_per_batch)
                        working_stock[item_name] = (
                            working_stock.get(item_name, 0) + produced
                        )
                        idle_instant_count += 1
                        inst_idle_done[item_name] = (
                            inst_idle_done.get(item_name, 0) + produced
                        )
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if obs_flag and item_name not in prior_observed:
                            newly_observed_instant.add(item_name)
                            if item_name not in bldg_new_instant:
                                bldg_new_instant.append(item_name)

            # (4.2) 长耗时 6 槽空闲排产（若存在前置挂起刚性缺口，强制保留至少 1 个空槽）
            min_reserved_slots = 1 if has_blocked_mandatory_gap else 0
            for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                if free_slots <= min_reserved_slots or queue_full_hit:
                    break
                if item_name in effective_instant_items:
                    continue
                node = ctx.recipes.get(item_name)
                if node is None:
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else ctx.projection.native_stock_cap
                )
                for _ in range(need_qty):
                    if free_slots <= min_reserved_slots or queue_full_hit:
                        break
                    if (
                        working_stock.get(item_name, 0)
                        + ctx.reserved_inventory.get(item_name, 0)
                        + working_in_progress.get(item_name, 0)
                        >= cap
                    ):
                        break
                    if not self._has_ingredients(node, working_stock, shared_reserved):
                        break
                    outcome, obs_flag = self.try_click_produce_once(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=False,
                        ordered_recipes=bldg_ordered_recipes,
                        scroll_state=bldg_scroll_state,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break
                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    if outcome == "crafted_instant":
                        working_stock[item_name] = (
                            working_stock.get(item_name, 0) + produced
                        )
                        effective_instant_items.add(item_name)
                        if item_name not in prior_observed:
                            newly_observed_instant.add(item_name)
                            if item_name not in bldg_new_instant:
                                bldg_new_instant.append(item_name)
                        idle_instant_count += 1
                        inst_idle_done[item_name] = (
                            inst_idle_done.get(item_name, 0) + produced
                        )
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                            break
                    else:
                        working_in_progress[item_name] = (
                            working_in_progress.get(item_name, 0) + produced
                        )
                        free_slots = max(0, free_slots - 1)
                        long_idle_done[item_name] = (
                            long_idle_done.get(item_name, 0) + produced
                        )
                        long_queued_totals[item_name] = (
                            long_queued_totals.get(item_name, 0) + produced
                        )

            buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                claimed_freed_storage=claimed_freed,
                instant_mandatory_crafted=inst_mandatory_done,
                instant_idle_crafted=inst_idle_done,
                long_mandatory_queued=long_mandatory_done,
                long_idle_queued=long_idle_done,
                newly_observed_instant_items=tuple(bldg_new_instant),
                reserved_slot_for_blocked_gap=has_blocked_mandatory_gap,
                free_slots_after=free_slots,
                shortage_modal_dismissed=shortage_dismissed,
            )

            if not self._step_factory_ring(
                ctx,
                loop_direction,
                frame=frame,
                panel_verified=True,
                stage_prefix="stage4",
            ):
                break

        safe_click(
            ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage4:close_factory_panel"
        )

        if newly_observed_instant:
            ctx.observed_instant_items.update(newly_observed_instant)
            saved_ledger = await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                sorted(newly_observed_instant),
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),
            )
            ctx.daily_ledger = dict(saved_ledger)

        final_pending_gaps: dict[str, int] = {}
        for gmap in (remaining_instant_gaps, remaining_long_gaps):
            for items_map in gmap.values():
                for k, v in items_map.items():
                    if v > 0:
                        final_pending_gaps[k] = final_pending_gaps.get(k, 0) + v

        sync_working_stock_to_context(ctx, working_stock)
        ctx.in_progress = working_in_progress
        ctx.pass2_short_circuited = False
        ctx.factory_pass2_buildings = buildings_out
        ctx.instant_crafted_totals = instant_crafted_totals
        ctx.long_queued_totals = long_queued_totals
        ctx.pending_unmet_gaps = final_pending_gaps

        instant_total = sum(instant_crafted_totals.values())
        long_total = sum(long_queued_totals.values())
        if instant_total <= 0 and long_total <= 0:
            return None

        parts: list[str] = []
        if instant_total > 0:
            parts.append(f"原地连搓秒产 {instant_total} 件")
        if long_total > 0:
            parts.append(f"长耗时入队 {long_total} 槽")

        return StageModuleOutcome(
            event=StageEventContribution(
                module="工厂",
                status="success",
                title="阶段 4 农田补种与工厂排产完成",
                desc=" · ".join(parts),
                meta={
                    "instantCrafted": dict(instant_crafted_totals),
                    "longQueued": dict(long_queued_totals),
                },
                priority=10,
            ),
            busy_work=True,
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.OBSERVATION:
            return await self._run_stage1_factory_pass(ctx)
        if stage == StageSlot.PRODUCTION:
            return await self._run_stage4_factory_pass2(ctx)
        return None

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> bool:
        _ = task_id
        if ctx.ports is None:
            return False
        ports = require_ports(ctx)
        frame = capture_frame(ctx)
        try:
            if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
                return True
        except RuntimeError:
            pass
        dismiss_shortage_modal_if_present(ctx, frame, label="task:factory:recover_shortage")
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="task:factory:recover_close_factory_panel",
        )
        return True

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        if task_id == "island.factory:collect":
            return await self._execute_task_collect(ctx)
        if task_id == "island.factory:produce":
            return await self._execute_task_produce(ctx)
        raise ValueError(f"未知的生产建筑调度任务 task_id: {task_id!r}")

    async def _execute_task_collect(self, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        if not ctx.projection.factory.enabled:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        factories: dict[str, FactoryBuildingSnapshot] = dict(ctx.factories)
        visited_order: list[str] = []
        visited_set: set[str] = set()
        observed_instant: set[str] = set()
        loop_direction = ctx.factory_loop_direction or "prev"
        preempted_now = False

        initial_entry: tuple[CapturedFrame, str | None, int | None, str] | None = (
            self._open_start_factory_with_bubble_retry(ctx, stage_prefix="task_collect")
        )
        start_official: str | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            raise_if_interrupted(ctx)
            if initial_entry is not None:
                frame, official_name, level, raw_title = initial_entry
                initial_entry = None
            else:
                frame = capture_frame(ctx)
                dismiss_shortage_modal_if_present(ctx, frame)
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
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
                if not self._step_factory_ring(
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
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="task_collect",
                ):
                    break
                continue

            policy = ctx.projection.factory.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled
                if policy is not None
                else ctx.projection.factory.gain_enabled
            )

            claimed_finished = False
            claim_lines = ocr_roi(
                ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
            )
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_finished = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"task_collect:claim_factory:{official_name}",
                    safe_radius_px=4.0,
                )

            green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
            ordered_bldg_recipes = ordered_recipes_for_building(
                ctx.recipes, official_name
            )
            latest_panel_frame = frame
            slot1_matched_item = ""

            if green_cells and ordered_bldg_recipes:
                bldg_stock: dict[str, int] = {}
                templates: list[tuple[str, np.ndarray, np.ndarray]] = []
                tenth_unlocked = False

                for r, c, _gr in green_cells:
                    slot_idx = r * 5 + c
                    if slot_idx == 9:
                        tenth_unlocked = True
                    if slot_idx >= len(ordered_bldg_recipes):
                        continue
                    rec_node = ordered_bldg_recipes[slot_idx]
                    cell_img = frame.frame_bgr[
                        FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
                        FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                    ]
                    extracted = extract_degreened_recipe_template(cell_img)
                    if extracted is not None:
                        templates.append((rec_node.item, extracted[0], extracted[1]))

                    safe_click(
                        ctx,
                        FACTORY_RECIPE_SLOT_XS[c],
                        FACTORY_RECIPE_SLOT_YS[r],
                        label=f"task_collect:inspect_recipe:{official_name}:{rec_node.item}",
                        safe_radius_px=4.0,
                    )
                    latest_panel_frame = capture_frame(ctx)
                    d_lines = ocr_roi(
                        ctx,
                        latest_panel_frame,
                        FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",
                    )
                    qty = parse_detail_stock_quantity(d_lines)
                    if qty is not None:
                        bldg_stock[rec_node.item] = max(0, qty)

                if len(ordered_bldg_recipes) > 10 and (
                    (level is not None and level > 10) or tenth_unlocked
                ):
                    safe_drag(
                        ctx,
                        FACTORY_RECIPE_SCROLL_FROM_PT[0],
                        FACTORY_RECIPE_SCROLL_FROM_PT[1],
                        FACTORY_RECIPE_SCROLL_TO_PT[0],
                        FACTORY_RECIPE_SCROLL_TO_PT[1],
                        label=f"task_collect:scroll_recipe_row3:{official_name}",
                    )
                    scrolled_frame = capture_frame(ctx)
                    latest_panel_frame = scrolled_frame
                    row3_green = detect_unlocked_green_recipe_cells(
                        scrolled_frame.frame_bgr, row_indices=(1,)
                    )
                    for _r, c, _gr in row3_green:
                        slot_idx = 10 + c
                        if slot_idx >= len(ordered_bldg_recipes):
                            continue
                        rec_node = ordered_bldg_recipes[slot_idx]
                        cell_img = scrolled_frame.frame_bgr[
                            FACTORY_RECIPE_ROW_Y1S[1] : FACTORY_RECIPE_ROW_Y2S[1],
                            FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
                        ]
                        extracted = extract_degreened_recipe_template(cell_img)
                        if extracted is not None:
                            templates.append(
                                (rec_node.item, extracted[0], extracted[1])
                            )
                        safe_click(
                            ctx,
                            FACTORY_RECIPE_SLOT_XS[c],
                            FACTORY_RECIPE_SLOT_YS[1],
                            label=f"task_collect:inspect_recipe:{official_name}:{rec_node.item}",
                            safe_radius_px=4.0,
                        )
                        latest_panel_frame = capture_frame(ctx)
                        d_lines = ocr_roi(
                            ctx,
                            latest_panel_frame,
                            FACTORY_DETAIL_ROI,
                            roi_name="factory_detail",
                        )
                        qty = parse_detail_stock_quantity(d_lines)
                        if qty is not None:
                            bldg_stock[rec_node.item] = max(0, qty)

                slot_items = identify_queue_slots_self_referenced(
                    frame.frame_bgr, templates
                )
                bldg_in_progress = {}
                for s_item in slot_items:
                    if s_item is not None:
                        bldg_in_progress[s_item] = (
                            bldg_in_progress.get(s_item, 0) + 1
                        )
                if slot_items and slot_items[0] is not None:
                    slot1_matched_item = slot_items[0]
                queue_occupied = min(
                    DEFAULT_FACTORY_QUEUE_CAPACITY,
                    sum(1 for s_item in slot_items if s_item is not None),
                )
                free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)
            else:
                detail_lines = ocr_roi(
                    ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
                )
                bldg_stock = parse_factory_detail_stock(detail_lines)

                queue_lines = ocr_roi(
                    ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue"
                )
                bldg_in_progress = parse_named_counts(queue_lines)
                queue_occupied = min(
                    DEFAULT_FACTORY_QUEUE_CAPACITY, sum(bldg_in_progress.values())
                )
                free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)

            bldg_observed_instant: list[str] = []
            slot1_lines = ocr_roi(
                ctx,
                frame,
                FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",
            )
            slot1_text = " ".join(line.text.strip() for line in slot1_lines)
            if slot1_text:
                rem_secs = parse_duration_seconds(slot1_text)
                if (0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS) or (
                    "可领取" in slot1_text
                ):
                    slot1_item = (
                        slot1_matched_item
                        or next(iter(bldg_in_progress.keys()), "")
                        or next(iter(bldg_stock.keys()), "")
                    )
                    if slot1_item:
                        bldg_observed_instant.append(slot1_item)
                        observed_instant.add(slot1_item)

            prev_fac = ctx.factories.get(official_name)
            if prev_fac is not None:
                for old_it, old_q in prev_fac.in_progress.items():
                    ctx.in_progress[old_it] = max(0, ctx.in_progress.get(old_it, 0) - old_q)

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
            )
            ctx.stock.update(bldg_stock)
            for item_name, qty in bldg_in_progress.items():
                ctx.in_progress[item_name] = ctx.in_progress.get(item_name, 0) + qty
            ctx.free_slots_by_building[official_name] = free_slots

            # 安全检查点：建筑切换边界检测内层软抢占信号
            if ctx.should_preempt():
                preempted_now = True
                break

            if not self._step_factory_ring(
                ctx,
                loop_direction,
                frame=latest_panel_frame,
                panel_verified=True,
                stage_prefix="task_collect",
            ):
                break

        safe_click(
            ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="task_collect:close_factory_panel"
        )

        ctx.factories = factories
        ctx.visited_buildings = tuple(visited_order)
        ctx.set_module_output(
            FACTORY_WAVE_STATE_KEY,
            {"seed_farm_cascade_used": False},
        )

        if observed_instant:
            ctx.observed_instant_items.update(observed_instant)
            saved_ledger = await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                sorted(observed_instant),
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),
            )
            ctx.daily_ledger = dict(saved_ledger)

        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                stock=ctx.stock,
                in_progress=ctx.in_progress,
                free_slots_by_building=ctx.free_slots_by_building,
                effective_instant_items=ctx.effective_instant_items,
            )
            sync_context_from_shared_ledger(ctx)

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
            return TaskExecutionOutcome.preempted(
                made_progress=bool(claimed_factories or visited_order),
                resume_context={"visited_buildings": list(visited_order)},
                event=event,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=bool(claimed_factories),
            event=event,
        )

    async def _execute_task_produce(self, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                effective_instant_items=ctx.effective_instant_items,
            )
        sync_context_from_shared_ledger(ctx)
        fac_proj = ctx.projection.factory

        if not fac_proj.enabled or not fac_proj.produce_enabled:
            ctx.pass2_short_circuited = True
            ctx.pending_unmet_gaps = dict(ctx.long_craft_gaps)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        stage1_factories = ctx.factories
        schedulable_snaps = [
            snap
            for name, snap in stage1_factories.items()
            if (not ctx.degradation.is_building_degraded(name))
            and (
                (fac_proj.get_building(name) is None)
                or fac_proj.get_building(name).produce_enabled  # type: ignore[union-attr]
            )
        ]

        has_mandatory_instant_gaps = bool(ctx.instant_craft_gaps)
        if (
            schedulable_snaps
            and all(snap.free_slots == 0 for snap in schedulable_snaps)
            and not any(snap.claimed_finished for snap in schedulable_snaps)
            and not has_mandatory_instant_gaps
        ):
            ctx.pass2_short_circuited = True
            ctx.pending_unmet_gaps = dict(ctx.long_craft_gaps)
            if ctx.ledger is not None:
                ctx.ledger.set_inventory_snapshot(
                    free_slots_by_building={
                        s.official_name: s.free_slots for s in schedulable_snaps
                    },
                    effective_instant_items=ctx.effective_instant_items,
                )
                sync_context_from_shared_ledger(ctx)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        stock_before_pass = (
            dict(ctx.ledger.stock) if ctx.ledger is not None else dict(ctx.stock)
        )
        working_stock = extract_free_working_stock(ctx)
        working_in_progress = dict(ctx.in_progress)
        live_calibrated_items: set[str] = set()

        prior_observed: set[str] = set(ctx.observed_instant_items)
        if ctx.calibration is not None:
            prior_observed.update(ctx.calibration.observed_instant_items)
        for item in ctx.daily_ledger.get("observedInstantItems") or ():
            if isinstance(item, str) and item.strip():
                prior_observed.add(item.strip())

        effective_instant_items: set[str] = set(ctx.effective_instant_items)
        newly_observed_instant: set[str] = set()

        remaining_instant_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in ctx.instant_craft_gaps_by_building.items()
        }
        remaining_long_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in ctx.long_craft_gaps_by_building.items()
        }
        farm_seed_demands: dict[str, int] = {
            gap.seed_item: gap.plots_needed
            for gap in ctx.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }

        buildings_out: dict[str, FactoryPass2BuildingResult] = dict(
            ctx.factory_pass2_buildings
        )
        visited_order: list[str] = []
        visited_set: set[str] = set()
        instant_crafted_this_run: dict[str, int] = {}
        long_queued_this_run: dict[str, int] = {}
        stock_capped_hit: set[str] = set()
        long_queued_items_hit: set[str] = set()
        shortage_items_hit: set[str] = set()
        any_claimed_freed = False
        preempted_now = False
        loop_direction = ctx.factory_loop_direction or "prev"

        def _service_building(
            frame: CapturedFrame,
            official_name: str,
            parsed_level: int | None,
            *,
            shortage_dismissed_init: int = 0,
            allow_idle: bool = True,
        ) -> None:
            nonlocal any_claimed_freed, preempted_now

            if ctx.degradation.is_building_degraded(official_name):
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    skipped_reason="building_degraded",
                )
                return

            policy = fac_proj.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled if policy is not None else fac_proj.gain_enabled
            )
            produce_allowed = (
                policy.produce_enabled
                if policy is not None
                else fac_proj.produce_enabled
            )

            prev_b_out = buildings_out.get(official_name)
            snap1 = stage1_factories.get(official_name)
            free_slots = (
                prev_b_out.free_slots_after
                if (prev_b_out is not None and not allow_idle)
                else (
                    snap1.free_slots
                    if snap1 is not None
                    else DEFAULT_FACTORY_QUEUE_CAPACITY
                )
            )
            queue_cap = (
                snap1.queue_capacity
                if snap1 is not None
                else DEFAULT_FACTORY_QUEUE_CAPACITY
            )
            shortage_dismissed = shortage_dismissed_init

            claimed_freed = False
            claim_lines = ocr_roi(
                ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
            )
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_freed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"task_produce:claim_freed:{official_name}",
                    safe_radius_px=4.0,
                )
                if claimed_freed:
                    any_claimed_freed = True
                    free_slots = min(queue_cap, free_slots + 1)

            if not produce_allowed:
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    claimed_freed_storage=claimed_freed,
                    free_slots_after=free_slots,
                    skipped_reason="produce_disabled",
                    shortage_modal_dismissed=shortage_dismissed,
                )
                return

            inst_mandatory_done: dict[str, int] = (
                dict(prev_b_out.instant_mandatory_crafted)
                if (prev_b_out is not None and not allow_idle)
                else {}
            )
            inst_idle_done: dict[str, int] = (
                dict(prev_b_out.instant_idle_crafted)
                if (prev_b_out is not None and not allow_idle)
                else {}
            )
            long_mandatory_done: dict[str, int] = (
                dict(prev_b_out.long_mandatory_queued)
                if (prev_b_out is not None and not allow_idle)
                else {}
            )
            long_idle_done: dict[str, int] = (
                dict(prev_b_out.long_idle_queued)
                if (prev_b_out is not None and not allow_idle)
                else {}
            )
            bldg_new_instant: list[str] = (
                list(prev_b_out.newly_observed_instant_items)
                if (prev_b_out is not None and not allow_idle)
                else []
            )
            queue_full_hit = False
            bldg_ordered_recipes = ordered_recipes_for_building(
                ctx.recipes, official_name
            )
            bldg_scroll_state = {"row3": False}

            # (2) 原地连搓秒产刚性需求缺口
            bldg_inst_gaps = remaining_instant_gaps.get(official_name, {})
            for idx_item, (item_name, need_qty) in enumerate(
                list(bldg_inst_gaps.items())
            ):
                if preempted_now:
                    break
                node = ctx.recipes.get(item_name)
                if node is None or need_qty <= 0 or queue_full_hit:
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else ctx.projection.native_stock_cap
                )
                while bldg_inst_gaps.get(item_name, 0) > 0:
                    if (
                        working_stock.get(item_name, 0)
                        + ctx.reserved_inventory.get(item_name, 0)
                        >= cap
                    ):
                        stock_capped_hit.add(item_name)
                        break
                    if not self._has_ingredients(node, working_stock):
                        break
                    outcome, obs_flag = self.try_click_produce_once(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=True,
                        ordered_recipes=bldg_ordered_recipes,
                        scroll_state=bldg_scroll_state,
                        live_calibrated_items=live_calibrated_items,
                        working_stock=working_stock,
                        mandatory_gap_ref=bldg_inst_gaps,
                    )
                    if outcome == "already_satisfied":
                        break
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        shortage_items_hit.add(item_name)
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        stock_capped_hit.add(item_name)
                        break
                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    working_stock[item_name] = (
                        working_stock.get(item_name, 0) + produced
                    )
                    bldg_inst_gaps[item_name] = max(
                        0, bldg_inst_gaps[item_name] - produced
                    )
                    inst_mandatory_done[item_name] = (
                        inst_mandatory_done.get(item_name, 0) + produced
                    )
                    instant_crafted_this_run[item_name] = (
                        instant_crafted_this_run.get(item_name, 0) + produced
                    )
                    if obs_flag and item_name not in prior_observed:
                        effective_instant_items.add(item_name)
                        newly_observed_instant.add(item_name)
                        if item_name not in bldg_new_instant:
                            bldg_new_instant.append(item_name)
                    if ctx.should_preempt():
                        preempted_now = True
                        break

            # (3) 排产长耗时刚性缺口（含首槽 <= 5s 动态自校准转原地连搓）
            bldg_long_gaps = remaining_long_gaps.get(official_name, {})
            has_blocked_mandatory_gap = False
            for idx_item, (item_name, need_qty) in enumerate(
                list(bldg_long_gaps.items())
            ):
                if preempted_now:
                    break
                node = ctx.recipes.get(item_name)
                if node is None or need_qty <= 0:
                    continue
                cap = (
                    node.stock_cap
                    if node.stock_cap > 0
                    else ctx.projection.native_stock_cap
                )
                while bldg_long_gaps.get(item_name, 0) > 0:
                    is_now_instant = item_name in effective_instant_items
                    if (not is_now_instant) and free_slots <= 0:
                        break
                    if (
                        working_stock.get(item_name, 0)
                        + ctx.reserved_inventory.get(item_name, 0)
                        + working_in_progress.get(item_name, 0)
                        >= cap
                    ):
                        if (
                            working_stock.get(item_name, 0)
                            + ctx.reserved_inventory.get(item_name, 0)
                            >= cap
                        ):
                            stock_capped_hit.add(item_name)
                        break
                    if not self._has_ingredients(node, working_stock):
                        has_blocked_mandatory_gap = True
                        break
                    outcome, obs_flag = self.try_click_produce_once(
                        ctx,
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=is_now_instant,
                        ordered_recipes=bldg_ordered_recipes,
                        scroll_state=bldg_scroll_state,
                        live_calibrated_items=live_calibrated_items,
                        working_stock=working_stock,
                        mandatory_gap_ref=bldg_long_gaps,
                    )
                    if outcome == "already_satisfied":
                        break
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        shortage_items_hit.add(item_name)
                        has_blocked_mandatory_gap = True
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        stock_capped_hit.add(item_name)
                        break

                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    bldg_long_gaps[item_name] = max(
                        0, bldg_long_gaps[item_name] - produced
                    )
                    if outcome == "crafted_instant":
                        working_stock[item_name] = (
                            working_stock.get(item_name, 0) + produced
                        )
                        inst_mandatory_done[item_name] = (
                            inst_mandatory_done.get(item_name, 0) + produced
                        )
                        instant_crafted_this_run[item_name] = (
                            instant_crafted_this_run.get(item_name, 0) + produced
                        )
                        if obs_flag or (item_name not in effective_instant_items):
                            effective_instant_items.add(item_name)
                            if item_name not in prior_observed:
                                newly_observed_instant.add(item_name)
                                if item_name not in bldg_new_instant:
                                    bldg_new_instant.append(item_name)
                    else:
                        working_in_progress[item_name] = (
                            working_in_progress.get(item_name, 0) + produced
                        )
                        free_slots = max(0, free_slots - 1)
                        long_mandatory_done[item_name] = (
                            long_mandatory_done.get(item_name, 0) + produced
                        )
                        long_queued_this_run[item_name] = (
                            long_queued_this_run.get(item_name, 0) + produced
                        )
                        long_queued_items_hit.add(item_name)

                    if ctx.should_preempt():
                        preempted_now = True
                        break

                if bldg_long_gaps.get(item_name, 0) > 0 and not self._has_ingredients(
                    node, working_stock
                ):
                    has_blocked_mandatory_gap = True

            if allow_idle and not preempted_now:
                all_pending_gaps: dict[str, int] = {}
                for gmap in (remaining_instant_gaps, remaining_long_gaps):
                    for items_map in gmap.values():
                        for k, v in items_map.items():
                            if v > 0:
                                all_pending_gaps[k] = all_pending_gaps.get(k, 0) + v
                shared_reserved = self._compute_pending_ingredient_reservations(
                    ctx.recipes, all_pending_gaps
                )

                eff_bldg_level = (
                    parsed_level
                    if parsed_level is not None
                    else (snap1.level if snap1 is not None else None)
                )
                idle_candidates = self._get_idle_candidates_for_building(
                    ctx,
                    official_name,
                    working_stock=working_stock,
                    working_in_progress=working_in_progress,
                    farm_seed_demands=farm_seed_demands,
                    building_level=eff_bldg_level,
                )

                idle_instant_count = 0
                if free_slots > 0 and not queue_full_hit:
                    for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                        if (
                            preempted_now
                            or idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING
                            or queue_full_hit
                        ):
                            break
                        if item_name not in effective_instant_items:
                            continue
                        node = ctx.recipes.get(item_name)
                        if node is None:
                            continue
                        cap = (
                            node.stock_cap
                            if node.stock_cap > 0
                            else ctx.projection.native_stock_cap
                        )
                        to_make = min(
                            need_qty,
                            MAX_IDLE_INSTANT_PER_BUILDING - idle_instant_count,
                        )
                        for _ in range(to_make):
                            if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                                break
                            if (
                                working_stock.get(item_name, 0)
                                + ctx.reserved_inventory.get(item_name, 0)
                                >= cap
                            ):
                                break
                            if not self._has_ingredients(
                                node, working_stock, shared_reserved
                            ):
                                break
                            outcome, obs_flag = self.try_click_produce_once(
                                ctx,
                                official_name=official_name,
                                node=node,
                                slot_fallback_idx=idx_item,
                                is_instant_mode=True,
                                ordered_recipes=bldg_ordered_recipes,
                                scroll_state=bldg_scroll_state,
                                live_calibrated_items=live_calibrated_items,
                                working_stock=working_stock,
                            )
                            if outcome == "shortage":
                                shortage_dismissed += 1
                                break
                            if outcome == "queue_full":
                                free_slots = 0
                                queue_full_hit = True
                                break
                            if outcome == "stock_cap":
                                break
                            self._deduct_ingredients(node, working_stock)
                            produced = max(1, node.yield_per_batch)
                            working_stock[item_name] = (
                                working_stock.get(item_name, 0) + produced
                            )
                            idle_instant_count += 1
                            inst_idle_done[item_name] = (
                                inst_idle_done.get(item_name, 0) + produced
                            )
                            instant_crafted_this_run[item_name] = (
                                instant_crafted_this_run.get(item_name, 0) + produced
                            )
                            if obs_flag and item_name not in prior_observed:
                                newly_observed_instant.add(item_name)
                                if item_name not in bldg_new_instant:
                                    bldg_new_instant.append(item_name)
                            if ctx.should_preempt():
                                preempted_now = True
                                break

                min_reserved_slots = 1 if has_blocked_mandatory_gap else 0
                for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                    if preempted_now or free_slots <= min_reserved_slots or queue_full_hit:
                        break
                    if item_name in effective_instant_items:
                        continue
                    node = ctx.recipes.get(item_name)
                    if node is None:
                        continue
                    cap = (
                        node.stock_cap
                        if node.stock_cap > 0
                        else ctx.projection.native_stock_cap
                    )
                    for _ in range(need_qty):
                        if free_slots <= min_reserved_slots or queue_full_hit:
                            break
                        if (
                            working_stock.get(item_name, 0)
                            + ctx.reserved_inventory.get(item_name, 0)
                            + working_in_progress.get(item_name, 0)
                            >= cap
                        ):
                            break
                        if not self._has_ingredients(
                            node, working_stock, shared_reserved
                        ):
                            break
                        outcome, obs_flag = self.try_click_produce_once(
                            ctx,
                            official_name=official_name,
                            node=node,
                            slot_fallback_idx=idx_item,
                            is_instant_mode=False,
                            ordered_recipes=bldg_ordered_recipes,
                            scroll_state=bldg_scroll_state,
                            live_calibrated_items=live_calibrated_items,
                            working_stock=working_stock,
                        )
                        if outcome == "shortage":
                            shortage_dismissed += 1
                            break
                        if outcome == "queue_full":
                            free_slots = 0
                            queue_full_hit = True
                            break
                        if outcome == "stock_cap":
                            break
                        self._deduct_ingredients(node, working_stock)
                        produced = max(1, node.yield_per_batch)
                        if outcome == "crafted_instant":
                            working_stock[item_name] = (
                                working_stock.get(item_name, 0) + produced
                            )
                            effective_instant_items.add(item_name)
                            if item_name not in prior_observed:
                                newly_observed_instant.add(item_name)
                                if item_name not in bldg_new_instant:
                                    bldg_new_instant.append(item_name)
                            idle_instant_count += 1
                            inst_idle_done[item_name] = (
                                inst_idle_done.get(item_name, 0) + produced
                            )
                            instant_crafted_this_run[item_name] = (
                                instant_crafted_this_run.get(item_name, 0) + produced
                            )
                            if ctx.should_preempt():
                                preempted_now = True
                                break
                            if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                                break
                        else:
                            working_in_progress[item_name] = (
                                working_in_progress.get(item_name, 0) + produced
                            )
                            free_slots = max(0, free_slots - 1)
                            long_idle_done[item_name] = (
                                long_idle_done.get(item_name, 0) + produced
                            )
                            long_queued_this_run[item_name] = (
                                long_queued_this_run.get(item_name, 0) + produced
                            )
                            if ctx.should_preempt():
                                preempted_now = True
                                break

            buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                claimed_freed_storage=claimed_freed
                or (prev_b_out.claimed_freed_storage if prev_b_out is not None else False),
                instant_mandatory_crafted=inst_mandatory_done,
                instant_idle_crafted=inst_idle_done,
                long_mandatory_queued=long_mandatory_done,
                long_idle_queued=long_idle_done,
                newly_observed_instant_items=tuple(bldg_new_instant),
                reserved_slot_for_blocked_gap=has_blocked_mandatory_gap,
                free_slots_after=free_slots,
                shortage_modal_dismissed=shortage_dismissed
                + (
                    prev_b_out.shortage_modal_dismissed
                    if (prev_b_out is not None and not allow_idle)
                    else 0
                ),
            )

        initial_entry_p: tuple[CapturedFrame, str | None, int | None, str] | None = (
            self._open_start_factory_with_bubble_retry(ctx, stage_prefix="task_produce")
        )
        start_official: str | None = None
        latest_ring_frame: CapturedFrame | None = None
        latest_ring_official: str | None = None
        latest_ring_level: int | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            raise_if_interrupted(ctx)
            shortage_dismissed_step = 0
            if initial_entry_p is not None:
                frame, official_name, parsed_level, _raw_title = initial_entry_p
                initial_entry_p = None
            else:
                frame = capture_frame(ctx)
                shortage_dismissed_step = (
                    1
                    if dismiss_shortage_modal_if_present(
                        ctx, frame, label="stage3_6_shortage_modal_close"
                    )
                    else 0
                )
                title_lines = ocr_roi(
                    ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title"
                )
                official_name, parsed_level, _raw_title = parse_factory_title(
                    title_lines
                )

            latest_ring_frame = frame
            latest_ring_official = official_name
            latest_ring_level = parsed_level

            if official_name is None:
                if start_official is None and step_idx == 0:
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                if not self._step_factory_ring(
                    ctx,
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                    stage_prefix="task_produce",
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

            _service_building(
                frame,
                official_name,
                parsed_level,
                shortage_dismissed_init=shortage_dismissed_step,
                allow_idle=True,
            )

            # 安全检查点：单件生产后或建筑切换边界命中软抢占时立即停步退出
            if preempted_now or ctx.should_preempt():
                preempted_now = True
                break

            if not self._step_factory_ring(
                ctx,
                loop_direction,
                frame=frame,
                panel_verified=True,
                stage_prefix="task_produce",
            ):
                break

        # 有界级联 1：上游厂秒产补出已访问下游厂的刚性原料且库存净增（delta_stock > 0）时，追加至多 1 趟定向补排
        if not preempted_now and visited_order and latest_ring_frame is not None:
            net_gained_instant: set[str] = set()
            for crafted_item in instant_crafted_this_run:
                cur_total = working_stock.get(crafted_item, 0) + ctx.reserved_inventory.get(
                    crafted_item, 0
                )
                if cur_total > stock_before_pass.get(crafted_item, 0):
                    net_gained_instant.add(crafted_item)

            if net_gained_instant:
                visited_pos = {name: idx for idx, name in enumerate(visited_order)}
                target_downstream: set[str] = set()
                for bldg in visited_order:
                    b_out = buildings_out.get(bldg)
                    b_free = (
                        b_out.free_slots_after
                        if b_out is not None
                        else DEFAULT_FACTORY_QUEUE_CAPACITY
                    )
                    cand_items = list(
                        remaining_instant_gaps.get(bldg, {}).items()
                    ) + list(remaining_long_gaps.get(bldg, {}).items())
                    for item_name, rem_q in cand_items:
                        if rem_q <= 0:
                            continue
                        node = ctx.recipes.get(item_name)
                        if node is None:
                            continue
                        if (item_name not in effective_instant_items) and b_free <= 0:
                            continue
                        if not self._has_ingredients(node, working_stock):
                            continue
                        unblocked_by_later_upstream = False
                        for ing_name, _req in node.ingredients:
                            if ing_name not in net_gained_instant:
                                continue
                            ing_node = ctx.recipes.get(ing_name)
                            up_bldg = (
                                ing_node.building_official
                                if ing_node is not None
                                else ""
                            )
                            if (
                                up_bldg in visited_pos
                                and visited_pos[bldg] < visited_pos[up_bldg]
                            ):
                                unblocked_by_later_upstream = True
                                break
                        if unblocked_by_later_upstream:
                            target_downstream.add(bldg)
                            break

                if target_downstream:
                    cur_f = latest_ring_frame
                    cur_name = latest_ring_official
                    cur_lv = latest_ring_level
                    for _followup_step in range(max(1, len(visited_order))):
                        raise_if_interrupted(ctx)
                        if preempted_now or not target_downstream:
                            break
                        if cur_name is not None and cur_name in target_downstream:
                            target_downstream.discard(cur_name)
                            _service_building(
                                cur_f,
                                cur_name,
                                cur_lv,
                                allow_idle=False,
                            )
                            if preempted_now or not target_downstream or ctx.should_preempt():
                                if ctx.should_preempt():
                                    preempted_now = True
                                break
                        if not self._step_factory_ring(
                            ctx,
                            loop_direction,
                            frame=cur_f,
                            panel_verified=True,
                            stage_prefix="task_produce_followup",
                        ):
                            break
                        cur_f = capture_frame(ctx)
                        dismiss_shortage_modal_if_present(
                            ctx, cur_f, label="stage3_6_shortage_modal_close"
                        )
                        t_lines = ocr_roi(
                            ctx, cur_f, FACTORY_TITLE_ROI, roi_name="factory_title"
                        )
                        cur_name, cur_lv, _ = parse_factory_title(t_lines)
                        if cur_name is None:
                            break

        safe_click(
            ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="task_produce:close_factory_panel"
        )

        if newly_observed_instant:
            ctx.observed_instant_items.update(newly_observed_instant)
            saved_ledger = await ctx.sink.append_observed_instant_items(
                ctx.account_id,
                sorted(newly_observed_instant),
                day_key=ctx.day_key,
                now_ms=live_now_ms(ctx),
            )
            ctx.daily_ledger = dict(saved_ledger)

        final_pending_gaps: dict[str, int] = {}
        for gmap in (remaining_instant_gaps, remaining_long_gaps):
            for items_map in gmap.values():
                for k, v in items_map.items():
                    if v > 0:
                        final_pending_gaps[k] = final_pending_gaps.get(k, 0) + v

        sync_working_stock_to_context(ctx, working_stock)
        ctx.in_progress = working_in_progress
        ctx.pass2_short_circuited = False
        ctx.factory_pass2_buildings = buildings_out
        for b_name, b_res in buildings_out.items():
            ctx.free_slots_by_building[b_name] = b_res.free_slots_after
            if b_name in ctx.factories:
                old_snap = ctx.factories[b_name]
                ctx.factories[b_name] = FactoryBuildingSnapshot(
                    official_name=old_snap.official_name,
                    short_name=old_snap.short_name,
                    level=old_snap.level,
                    claimed_finished=old_snap.claimed_finished or b_res.claimed_freed_storage,
                    stock={
                        k: ctx.stock.get(k, v) for k, v in old_snap.stock.items()
                    },
                    in_progress=old_snap.in_progress,
                    queue_occupied=max(0, old_snap.queue_capacity - b_res.free_slots_after),
                    queue_capacity=old_snap.queue_capacity,
                    free_slots=b_res.free_slots_after,
                    observed_instant_items=old_snap.observed_instant_items,
                )

        merged_instant = dict(ctx.instant_crafted_totals)
        for k, v in instant_crafted_this_run.items():
            merged_instant[k] = merged_instant.get(k, 0) + v
        merged_long = dict(ctx.long_queued_totals)
        for k, v in long_queued_this_run.items():
            merged_long[k] = merged_long.get(k, 0) + v
        ctx.instant_crafted_totals = merged_instant
        ctx.long_queued_totals = merged_long
        ctx.pending_unmet_gaps = final_pending_gaps

        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                stock=ctx.stock,
                in_progress=ctx.in_progress,
                free_slots_by_building=ctx.free_slots_by_building,
                effective_instant_items=ctx.effective_instant_items,
            )
            for capped_item in stock_capped_hit:
                ctx.ledger.mark_stock_capped(capped_item)
            if long_queued_items_hit:
                ctx.ledger.record_stock_delta(
                    {}, long_queued_items=sorted(long_queued_items_hit)
                )
            for short_item in shortage_items_hit:
                ctx.report_shortage_modal(short_item)

            if not preempted_now:
                # 整趟巡厂（含 <=1 趟定向补排）已结束仍未补齐且无未阻塞子原料补给项的缺口标为 no_progress 防空转重入
                plan_after = ctx.ledger.gap_plan
                blocked_after = ctx.ledger.item_block_reasons
                for rem_item, rem_qty in final_pending_gaps.items():
                    if rem_qty <= 0 or rem_item in blocked_after:
                        continue
                    node = ctx.recipes.get(rem_item)
                    waiting_unblocked_upstream = False
                    if node is not None and plan_after is not None:
                        for child_it, _per_b in node.ingredients:
                            if child_it in blocked_after:
                                continue
                            if (
                                plan_after.gatherable_net_gaps.get(child_it, 0) > 0
                                or (
                                    child_it in plan_after.farm_crop_gaps
                                    and plan_after.farm_crop_gaps[child_it].net_gap > 0
                                )
                            ):
                                waiting_unblocked_upstream = True
                                break
                    if not waiting_unblocked_upstream:
                        ctx.ledger.mark_no_progress(item=rem_item)

                # 有界级联 2：选种厂秒产真实补出农田急缺作物种子（delta_stock > 0）且仍有空耕地时回唤农田补种（单波 <= 1 次）
                fac_wave = ctx.get_module_output(FACTORY_WAVE_STATE_KEY)
                if not isinstance(fac_wave, dict):
                    fac_wave = {"seed_farm_cascade_used": False}
                    ctx.set_module_output(FACTORY_WAVE_STATE_KEY, fac_wave)
                farm_wave = ctx.get_module_output(FARM_WAVE_STATE_KEY)
                farm_empty = (
                    int(farm_wave.get("remaining_empty", 0))
                    if isinstance(farm_wave, dict)
                    else (
                        max(
                            0,
                            int(ctx.farm_harvest.empty_plots)
                            + int(ctx.farm_harvest.harvested_plots),
                        )
                        if ctx.farm_harvest is not None
                        else 0
                    )
                )
                cascade_already_used = bool(
                    fac_wave.get("seed_farm_cascade_used", False)
                    or (
                        isinstance(farm_wave, dict)
                        and farm_wave.get("seed_cascade_used", False)
                    )
                )
                if (
                    not cascade_already_used
                    and farm_empty > 0
                    and ctx.projection.farm.enabled
                    and ctx.projection.farm.planting_enabled
                ):
                    woken_crops: list[str] = []
                    for seed_item, crafted_qty in instant_crafted_this_run.items():
                        if crafted_qty <= 0 or not seed_item.endswith("种子"):
                            continue
                        s_node = ctx.recipes.get(seed_item)
                        if s_node is None or s_node.building_official != "选种厂":
                            continue
                        if ctx.ledger.stock.get(seed_item, 0) <= stock_before_pass.get(
                            seed_item, 0
                        ):
                            continue
                        if farm_seed_demands.get(seed_item, 0) > 0:
                            woken_crops.append(seed_item[:-2])
                    if woken_crops:
                        fac_wave["seed_farm_cascade_used"] = True
                        if isinstance(farm_wave, dict):
                            farm_wave["seed_cascade_used"] = True
                        for c_name in woken_crops:
                            ctx.ledger.clear_no_progress(item=c_name)
                        sched = getattr(ctx.ledger, "_scheduler", None)
                        if (
                            sched is not None
                            and isinstance(farm_wave, dict)
                            and int(farm_wave.get("replant_runs", 0)) >= 1
                        ):
                            sched.reactivate_cycle_task(
                                "island.farm:replant", now_ms=live_now_ms(ctx)
                            )

            sync_context_from_shared_ledger(ctx)

        instant_total = sum(instant_crafted_this_run.values())
        long_total = sum(long_queued_this_run.values())
        made_progress = (instant_total > 0) or (long_total > 0) or any_claimed_freed

        parts: list[str] = []
        if instant_total > 0:
            parts.append(f"原地连搓秒产 {instant_total} 件")
        if long_total > 0:
            parts.append(f"长耗时入队 {long_total} 槽")
        if any_claimed_freed and not parts:
            parts.append("顺手收取待领成品")

        event = (
            TaskEventContribution(
                module="工厂",
                status="success",
                title="生产建筑排产完成",
                desc=" · ".join(parts),
                meta={
                    "instantCrafted": dict(instant_crafted_this_run),
                    "longQueued": dict(long_queued_this_run),
                },
            )
            if made_progress
            else None
        )

        if preempted_now:
            return TaskExecutionOutcome.preempted(
                made_progress=made_progress,
                resume_context={"visited_buildings": list(visited_order)},
                event=event,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=made_progress,
            event=event,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        projection = ctx.projection
        cal = ctx.calibration
        daily_ledger = ctx.daily_ledger

        active_prio_text = (
            " > ".join(projection.factory.active_demand_priority)
            if projection.factory.active_demand_priority
            else "无激活需求源"
        )
        instant_total = sum(ctx.instant_crafted_totals.values())
        long_total = sum(ctx.long_queued_totals.values())
        visited_count = len(ctx.factories)

        observed_instant_set: set[str] = set(ctx.observed_instant_items)
        predicted_instant_set: set[str] = set(ctx.predicted_instant_items)
        if cal is not None:
            observed_instant_set.update(cal.observed_instant_items)
            predicted_instant_set.update(cal.predicted_instant_items)
        if daily_ledger and isinstance(
            daily_ledger.get("observedInstantItems"), Sequence
        ):
            for name in daily_ledger["observedInstantItems"]:
                if isinstance(name, str) and name.strip():
                    observed_instant_set.add(name.strip())
        effective_instant_set = observed_instant_set | predicted_instant_set
        effective_instant_count = len(effective_instant_set)

        factories_payload: list[dict[str, Any]] = []
        for official_name, b_snap in ctx.factories.items():
            policy = projection.factory.get_building(official_name)
            pass2 = ctx.factory_pass2_buildings.get(official_name)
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

        s4_ran = (
            ((StageSlot.PRODUCTION, self.descriptor.module_id) in ctx.executed_stage_modules)
            or ctx.pass2_short_circuited
            or bool(ctx.factory_pass2_buildings)
            or bool(ctx.instant_crafted_totals)
            or bool(ctx.long_queued_totals)
            or (
                ctx.last_checkpoint in ("stage4", "stage5", "stage6", "stage6_cooldown")
                and (bool(ctx.factories) or bool(ctx.visited_buildings))
            )
        )
        s1_ran = (
            ((StageSlot.OBSERVATION, self.descriptor.module_id) in ctx.executed_stage_modules)
            or bool(ctx.factories)
            or bool(ctx.visited_buildings)
            or (
                ctx.last_checkpoint
                in ("stage1", "stage4", "stage5", "stage6", "stage6_cooldown")
            )
        )

        # 原生表 1：净需求缺口表
        net_gap_rows: list[dict[str, Any]] = []
        seen_gap_items: set[str] = set()
        for item_name, gap_qty in ctx.instant_craft_gaps.items():
            if gap_qty <= 0:
                continue
            seen_gap_items.add(item_name)
            crafted = ctx.instant_crafted_totals.get(item_name, 0) if s4_ran else 0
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
        for item_name, gap_qty in ctx.long_craft_gaps.items():
            if gap_qty <= 0 or item_name in seen_gap_items:
                continue
            seen_gap_items.add(item_name)
            queued = ctx.long_queued_totals.get(item_name, 0) if s4_ran else 0
            rem = (
                ctx.pending_unmet_gaps.get(
                    item_name, max(0, int(gap_qty) - int(queued))
                )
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
        for item_name, rem_qty in ctx.pending_unmet_gaps.items():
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
            crafted_now = (
                ctx.instant_crafted_totals.get(item_name, 0) if s4_ran else 0
            )
            instant_rows.append(
                {
                    "item": item_name,
                    "source": "当日实测(≤5s/瞬领)",
                    "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "已记录",
                }
            )
        for item_name in sorted(predicted_instant_set - observed_instant_set):
            crafted_now = (
                ctx.instant_crafted_totals.get(item_name, 0) if s4_ran else 0
            )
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
            },
            "factories": factories_payload,
        }

        if s4_ran:
            latest_title = (
                "工厂二趟排产短路跳过（满槽无秒产）"
                if ctx.pass2_short_circuited
                else f"工厂排产完成（秒产 {instant_total} 件 · 长排 {long_total} 槽）"
            )
            latest_desc = (
                f"动态闭环巡检 {visited_count} 座生产建筑 · 需求源：{active_prio_text}"
            )
            latest_status = "success" if (instant_total > 0 or long_total > 0) else "info"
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

        return CardContribution(
            card_name="工厂",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            overview=overview,
            overview_kind="factory",
            kv_list=kv_list,
            tables=factory_tables,
            meta={"schedulingProjection": ctx.projection_summary["factory"]},
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "DEFAULT_FACTORY_QUEUE_CAPACITY",
    "FACTORY_CLAIMABLE_PT",
    "FACTORY_CLAIMABLE_ROI",
    "FACTORY_DETAIL_ROI",
    "FACTORY_NEXT_ARROW_PT",
    "FACTORY_PREV_ARROW_PT",
    "FACTORY_PRODUCE_BTN_PT",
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
    "IslandFactoryModule",
    "MAX_FACTORY_LOOP_STEPS",
    "MAX_IDLE_INSTANT_PER_BUILDING",
    "START_FACTORY_PT",
    "check_recipe_detail_precondition",
    "detect_unlocked_green_recipe_cells",
    "extract_degreened_recipe_template",
    "identify_queue_slots_self_referenced",
    "ordered_recipes_for_building",
    "parse_detail_stock_quantity",
    "parse_factory_detail_stock",
    "parse_factory_title",
    "parse_named_counts",
    "recipe_slot_point",
    "resolve_recipe_slot_index",
]
