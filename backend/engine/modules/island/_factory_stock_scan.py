"""生产建筑已解锁绿格一屏字模建账 + 低置信详情卡兜底共享 helper（ADR-0021）。

由 `FactoryCollectTask`（`factory.py`）与统一排产面板观测 `_observe_building_panel_queue`
（`factory_unified/click_ops.py`）共同调用，严格遵循 `CODING_STANDARDS.md` 第 3 条去重契约：
1. 进厂先零点击读取当前帧默认选中格 `FACTORY_DETAIL_ROI` 获取 `bldg_stock_cap`
   （选种厂同步零点击读 `FACTORY_INGREDIENTS_ROI` 获取 `绿洲原种`）；
2. 对本屏全部已解锁绿格一次性执行 `read_factory_badge_stocks`：
   - 高置信命中（`res.value is not None`）直接 0 点击采信写入库存；
   - 低置信/存疑（`res.value is None`）仅对该格点击并读左下角印刷体详情卡兜底；
3. 当 `len(ordered_recipes) > 10` 且 `level > 10` 或第 10 格已解锁时，上滑 1 次截第 2 屏后
   复用同一套一屏字模识别 + 低置信单格详情卡兜底逻辑。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    apply_detail_card_truth_sync,
)
from backend.engine.modules.island._supply_helpers import capture_frame, ocr_roi
from backend.engine.recipe_dag import RecipeNode
from backend.vision.factory_badge_digits import (
    BadgeDigitReadResult,
    read_factory_badge_stocks,
)
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class FactoryGreenCellScanResult:
    """单座生产建筑已解锁绿格一屏字模建账与低置信详情卡兜底结果。"""

    latest_frame: CapturedFrame
    bldg_stock: dict[str, int]
    bldg_unlocked: set[str]
    templates: list[tuple[str, np.ndarray, np.ndarray]]
    bldg_stock_cap: int | None
    oasis_seed_observed: int | None
    badge_hit_items: tuple[str, ...]
    detail_fallback_items: tuple[str, ...]


def _fac_module() -> Any:
    """延迟加载 `island.factory`，避免模块导入期循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def scan_factory_green_cells_with_badge_digits(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    official_name: str,
    ordered_recipes: Sequence[RecipeNode],
    green_cells: Sequence[tuple[int, int, float]],
    level: int | None,
    state: AccountFactoryProgressState,
    working_inventory: dict[str, int],
    label_prefix: str,
    sync_live_truth: bool = False,
    read_base_durations: bool = True,
    allow_row3_scroll: bool = True,
    badge_reader: Callable[..., Mapping[tuple[int, int], BadgeDigitReadResult]]
    | None = None,
) -> FactoryGreenCellScanResult:
    """一屏字模识别全部已解锁绿格库存，仅对低置信/存疑格单点详情卡兜底。"""
    fac = _fac_module()
    reader = badge_reader or read_factory_badge_stocks

    latest_frame = frame
    bldg_stock: dict[str, int] = {}
    bldg_unlocked: set[str] = set()
    templates: list[tuple[str, np.ndarray, np.ndarray]] = []
    bldg_stock_cap: int | None = None
    oasis_seed_observed: int | None = None
    badge_hit_items: list[str] = []
    detail_fallback_items: list[str] = []
    tenth_unlocked = False

    # 1. 零点击先读当前帧默认选中格详情卡（获取 bldg_stock_cap；选种厂顺手零点击读绿洲原种）
    if sync_live_truth:
        default_detail_lines = ocr_roi(
            ctx,
            frame,
            fac.FACTORY_DETAIL_ROI,
            roi_name="factory_recipe_detail",  # type: ignore[arg-type]
        )
        if not default_detail_lines:
            default_detail_lines = ocr_roi(
                ctx,
                frame,
                fac.FACTORY_DETAIL_ROI,
                roi_name="factory_detail",  # type: ignore[arg-type]
            )
    else:
        default_detail_lines = ocr_roi(
            ctx,
            frame,
            fac.FACTORY_DETAIL_ROI,
            roi_name="factory_detail",  # type: ignore[arg-type]
        )

    default_cap = fac.parse_detail_stock_cap(default_detail_lines)
    if default_cap is not None:
        bldg_stock_cap = default_cap

    if official_name == "选种厂" and ordered_recipes:
        default_ing_lines = ocr_roi(
            ctx,
            frame,
            fac.FACTORY_INGREDIENTS_ROI,
            roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
        )
        default_obs_ing = fac.parse_recipe_ingredient_stocks(
            default_ing_lines, ordered_recipes[0]
        )
        if "绿洲原种" in default_obs_ing:
            oasis_seed_observed = max(0, int(default_obs_ing["绿洲原种"]))
            working_inventory["绿洲原种"] = oasis_seed_observed
            if sync_live_truth:
                state.dynamic.stock["绿洲原种"] = oasis_seed_observed
                if ctx.ledger is not None:
                    ctx.observe_live_stock("绿洲原种", oasis_seed_observed)

    def _scan_screen(
        screen_frame: CapturedFrame,
        screen_cells: Sequence[tuple[int, int, float]],
        *,
        row_slot_bases: Mapping[int, int],
    ) -> None:
        nonlocal latest_frame, bldg_stock_cap, oasis_seed_observed, tenth_unlocked

        if not screen_cells:
            return

        badge_results = reader(
            screen_frame.frame_bgr,
            screen_cells,
            col_x1s=fac.FACTORY_RECIPE_COL_X1S,
            col_x2s=fac.FACTORY_RECIPE_COL_X2S,
            row_y1s=fac.FACTORY_RECIPE_ROW_Y1S,
            row_y2s=fac.FACTORY_RECIPE_ROW_Y2S,
        )

        for r, c, _gr in screen_cells:
            slot_base = row_slot_bases.get(r)
            if slot_base is None:
                continue
            slot_idx = slot_base + c
            if slot_idx == 9:
                tenth_unlocked = True
            if slot_idx >= len(ordered_recipes):
                continue

            rec_node = ordered_recipes[slot_idx]
            bldg_unlocked.add(rec_node.item)
            cell_img = screen_frame.frame_bgr[
                fac.FACTORY_RECIPE_ROW_Y1S[r] : fac.FACTORY_RECIPE_ROW_Y2S[r],
                fac.FACTORY_RECIPE_COL_X1S[c] : fac.FACTORY_RECIPE_COL_X2S[c],
            ]
            extracted = fac.extract_degreened_recipe_template(cell_img)
            if extracted is not None:
                templates.append((rec_node.item, extracted[0], extracted[1]))

            badge_res = badge_results.get((r, c))
            if badge_res is not None and badge_res.value is not None:
                clean_qty = max(0, int(badge_res.value))
                bldg_stock[rec_node.item] = clean_qty
                badge_hit_items.append(rec_node.item)
                if sync_live_truth:
                    working_inventory[rec_node.item] = clean_qty
                    if ctx.ledger is not None:
                        ctx.observe_live_stock(rec_node.item, clean_qty)
                    apply_detail_card_truth_sync(
                        state,
                        item=rec_node.item,
                        observed_stock=clean_qty,
                        observed_ingredients=None,
                    )
                continue

            # 低置信/存疑或离线纯色合成帧：仅对该格点击读取左下角印刷体详情卡兜底
            detail_fallback_items.append(rec_node.item)
            fac.click_factory_recipe_slot(
                ctx,
                c,
                r,
                label=f"{label_prefix}:inspect_recipe:{official_name}:{rec_node.item}",
            )
            latest_frame = capture_frame(ctx)  # type: ignore[arg-type]

            if sync_live_truth:
                d_lines = ocr_roi(
                    ctx,
                    latest_frame,
                    fac.FACTORY_DETAIL_ROI,
                    roi_name="factory_recipe_detail",  # type: ignore[arg-type]
                )
                if not d_lines:
                    d_lines = ocr_roi(
                        ctx,
                        latest_frame,
                        fac.FACTORY_DETAIL_ROI,
                        roi_name="factory_detail",  # type: ignore[arg-type]
                    )
                obs_stock = fac.parse_detail_stock_quantity(d_lines)
                live_cap = fac.parse_detail_stock_cap(d_lines)
                ing_lines = ocr_roi(
                    ctx,
                    latest_frame,
                    fac.FACTORY_INGREDIENTS_ROI,
                    roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                )
                obs_ings = fac.parse_recipe_ingredient_stocks(ing_lines, rec_node)

                if obs_stock is not None:
                    clean_s = max(0, int(obs_stock))
                    bldg_stock[rec_node.item] = clean_s
                    working_inventory[rec_node.item] = clean_s
                    if ctx.ledger is not None:
                        ctx.observe_live_stock(rec_node.item, clean_s)
                if obs_ings:
                    for ing_name, qty in obs_ings.items():
                        clean_q = max(0, int(qty))
                        working_inventory[ing_name] = clean_q
                        if ctx.ledger is not None:
                            ctx.observe_live_stock(ing_name, clean_q)
                    if (
                        official_name == "选种厂"
                        and oasis_seed_observed is None
                        and "绿洲原种" in obs_ings
                    ):
                        oasis_seed_observed = max(0, int(obs_ings["绿洲原种"]))
                if obs_stock is not None or obs_ings:
                    if obs_stock is not None:
                        apply_detail_card_truth_sync(
                            state,
                            item=rec_node.item,
                            observed_stock=obs_stock,
                            observed_ingredients=obs_ings or None,
                        )
                    else:
                        for ing_name, qty in obs_ings.items():
                            state.dynamic.stock[ing_name] = max(0, int(qty))
                if live_cap is not None and (
                    bldg_stock_cap is None or live_cap > bldg_stock_cap
                ):
                    bldg_stock_cap = live_cap
            else:
                d_lines = ocr_roi(
                    ctx,
                    latest_frame,
                    fac.FACTORY_DETAIL_ROI,
                    roi_name="factory_detail",  # type: ignore[arg-type]
                )
                qty = fac.parse_detail_stock_quantity(d_lines)
                if qty is not None:
                    bldg_stock[rec_node.item] = max(0, qty)
                live_cap = fac.parse_detail_stock_cap(d_lines)
                if live_cap is not None and (
                    bldg_stock_cap is None or live_cap > bldg_stock_cap
                ):
                    bldg_stock_cap = live_cap
                if official_name == "选种厂" and oasis_seed_observed is None:
                    ing_lines = ocr_roi(
                        ctx,
                        latest_frame,
                        fac.FACTORY_INGREDIENTS_ROI,
                        roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
                    )
                    obs_ing = fac.parse_recipe_ingredient_stocks(ing_lines, rec_node)
                    if "绿洲原种" in obs_ing:
                        oasis_seed_observed = max(0, int(obs_ing["绿洲原种"]))
                        working_inventory["绿洲原种"] = oasis_seed_observed
                fac._observe_recipe_detail_ingredients_fac(
                    ctx, latest_frame, rec_node, working_inventory
                )

            if read_base_durations and rec_node.duration_seconds is None:
                raw_dur = fac._read_produce_button_duration_seconds_fac(
                    ctx, latest_frame
                )
                if raw_dur is not None and raw_dur > 0:
                    state.daily.base_durations_s[rec_node.item] = raw_dur

    # 2. 首屏第 1~2 行（slot 0~9）
    _scan_screen(frame, green_cells, row_slot_bases={0: 0, 1: 5})

    # 3. 第 3 行（slot 11~13）：仅当配方 >10 且建筑等级 >10 或第 10 格已解锁时上滑 1 次复扫
    if (
        allow_row3_scroll
        and len(ordered_recipes) > 10
        and ((level is not None and level > 10) or tenth_unlocked)
    ):
        fac._safe_drag_fac(
            ctx,
            fac.FACTORY_RECIPE_SCROLL_FROM_PT[0],
            fac.FACTORY_RECIPE_SCROLL_FROM_PT[1],
            fac.FACTORY_RECIPE_SCROLL_TO_PT[0],
            fac.FACTORY_RECIPE_SCROLL_TO_PT[1],
            label=f"{label_prefix}:scroll_recipe_row3:{official_name}",
        )
        scrolled_frame = capture_frame(ctx)  # type: ignore[arg-type]
        latest_frame = scrolled_frame
        row3_green = fac.detect_unlocked_green_recipe_cells(
            scrolled_frame.frame_bgr, row_indices=(1,)
        )
        _scan_screen(scrolled_frame, row3_green, row_slot_bases={1: 10})

    return FactoryGreenCellScanResult(
        latest_frame=latest_frame,
        bldg_stock=bldg_stock,
        bldg_unlocked=bldg_unlocked,
        templates=templates,
        bldg_stock_cap=bldg_stock_cap,
        oasis_seed_observed=oasis_seed_observed,
        badge_hit_items=tuple(badge_hit_items),
        detail_fallback_items=tuple(detail_fallback_items),
    )


__all__ = [
    "FactoryGreenCellScanResult",
    "scan_factory_green_cells_with_badge_digits",
]
