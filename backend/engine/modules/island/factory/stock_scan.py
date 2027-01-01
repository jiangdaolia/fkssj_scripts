"""生产建筑已解锁绿格一屏字模建账 + 低置信详情卡兜底共享 helper（ADR-0021）。

由原子工厂排产闭环（`factory_unified/wave1.py` / `wave2.py`）与统一排产面板观测 `_observe_building_panel_queue`
（`factory_unified/click_ops.py`）共同调用，严格遵循 `CODING_STANDARDS.md` 第 2、3 条契约：
1. 进厂先零点击读取当前帧默认选中格 `FACTORY_DETAIL_ROI` 获取 `bldg_stock_cap`
   （选种厂同步零点击读 `FACTORY_INGREDIENTS_ROI` 获取 `绿洲原种`）；
2. 对本屏全部已解锁绿格统一抽取去绿底模板并执行 `read_factory_badge_stocks`：
   - 高置信命中（`res.value is not None`）直接 0 点击采信并同步原始总库存真值；
   - 低置信/存疑（`res.value is None`）仅对该格点击并复用单源 `read_detail_card_truth` 兜底；
3. 当 `len(ordered_recipes) > 10` 且 `level > 10` 或第 10 格已解锁时，上滑 1 次复扫第 3 行，
   扫描完毕后立即反向安全拖拽滑回顶部视图（第 1~2 行），杜绝后续选格整行错位；
4. 若整屏扫描结束后仍未拿到 `bldg_stock_cap`，或选种厂仍未读出 `绿洲原种`，则补点 1 下
   首屏第 0 个已解锁绿格读详情卡兜底。
"""

from __future__ import annotations

from backend.engine.modules.island.factory.layout import (
    FACTORY_DETAIL_ROI,
    FACTORY_INGREDIENTS_ROI,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    FACTORY_RECIPE_SCROLL_FROM_PT,
    FACTORY_RECIPE_SCROLL_TO_PT,
)
from backend.engine.modules.island.factory.vision import (
    _read_produce_button_duration_seconds_fac,
    detect_unlocked_green_recipe_cells,
    extract_degreened_recipe_template,
    parse_detail_stock_cap,
    parse_detail_stock_quantity,
    parse_factory_detail_stock,
    parse_recipe_ingredient_stocks,
)
from backend.engine.modules.island.factory.ledger_sync import _is_live_rhythm_fac
from backend.engine.modules.island.factory.navigation import (
    _safe_drag_fac,
    click_factory_recipe_slot,
)

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    apply_detail_card_truth_sync,
)
from backend.engine.modules.island.factory.icon_learner import (
    extract_factory_preview_rgba,
    is_item_icon_missing,
    maybe_learn_factory_item_icon,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
)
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




def _merge_stock_cap(
    current_cap: int | None,
    observed_cap: int | None,
) -> int | None:
    """单调合并建筑单品库存上限读数，避免无效或偏小读数覆盖已知上限。"""
    if observed_cap is None:
        return current_cap
    if current_cap is None or observed_cap > current_cap:
        return observed_cap
    return current_cap


def read_detail_roi_lines(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> list[Any]:
    """读取左下角配方详情卡 OCR 行（优先 `factory_recipe_detail`，空结果回退 `factory_detail`）。"""
    lines = ocr_roi(
        ctx,
        frame,
        FACTORY_DETAIL_ROI,
        roi_name="factory_recipe_detail",  # type: ignore[arg-type]
    )
    if lines:
        return lines
    return ocr_roi(
        ctx,
        frame,
        FACTORY_DETAIL_ROI,
        roi_name="factory_detail",  # type: ignore[arg-type]
    )


def _sync_live_raw_stock(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
    item: str,
    qty: int,
) -> int:
    """向原始总库存字典、共享账本与动态进度表同步单品物理真值。"""
    clean_qty = max(0, int(qty))
    raw_inventory[item] = clean_qty
    if ctx.ledger is not None:
        ctx.observe_live_stock(item, clean_qty)
    apply_detail_card_truth_sync(
        state,
        item=item,
        observed_stock=clean_qty,
        observed_ingredients=None,
    )
    return clean_qty


def read_detail_card_snapshot(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    node: RecipeNode,
) -> tuple[int | None, dict[str, int], int | None]:
    """纯只读解析当前已选配方格的 `FACTORY_DETAIL_ROI` + `FACTORY_INGREDIENTS_ROI`。

    返回 `(observed_stock, observed_ingredients, observed_cap)`，不修改任何库存或账本状态。
    """
    detail_lines = read_detail_roi_lines(ctx, frame)
    obs_stock = parse_detail_stock_quantity(detail_lines)
    obs_cap = parse_detail_stock_cap(detail_lines)

    ing_lines = ocr_roi(
        ctx,
        frame,
        FACTORY_INGREDIENTS_ROI,
        roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
    )
    obs_ings = parse_recipe_ingredient_stocks(ing_lines, node)
    return obs_stock, obs_ings, obs_cap


def sync_detail_card_truth(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState | None,
    node: RecipeNode,
    *,
    obs_stock: int | None,
    obs_ings: Mapping[str, int] | None,
    raw_inventory: dict[str, int],
) -> None:
    """将详情卡实测成品与原料真值统一回写至本地字典、`ctx.ledger` 与工厂进度账本。"""
    clean_ings: dict[str, int] = {}
    if obs_ings:
        for ing_name, qty in obs_ings.items():
            clean_q = max(0, int(qty))
            clean_ings[ing_name] = clean_q
            raw_inventory[ing_name] = clean_q
            if ctx.ledger is not None:
                ctx.observe_live_stock(ing_name, clean_q)
    if obs_stock is not None:
        clean_s = max(0, int(obs_stock))
        raw_inventory[node.item] = clean_s
        if ctx.ledger is not None:
            ctx.observe_live_stock(node.item, clean_s)
    if state is not None and (obs_stock is not None or clean_ings):
        if obs_stock is not None:
            apply_detail_card_truth_sync(
                state,
                item=node.item,
                observed_stock=max(0, int(obs_stock)),
                observed_ingredients=clean_ings or None,
            )
        else:
            for ing_name, clean_q in clean_ings.items():
                state.dynamic.stock[ing_name] = clean_q


def read_detail_card_truth(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    node: RecipeNode,
    *,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
) -> tuple[int | None, dict[str, int], int | None]:
    """读取当前已选配方格的 `FACTORY_DETAIL_ROI` + `FACTORY_INGREDIENTS_ROI`，同步原始总库存真值。

    返回 `(observed_stock, observed_ingredients, observed_cap)`。
    """
    obs_stock, obs_ings, obs_cap = read_detail_card_snapshot(ctx, frame, node)
    sync_detail_card_truth(
        ctx,
        state,
        node,
        obs_stock=obs_stock,
        obs_ings=obs_ings,
        raw_inventory=raw_inventory,
    )
    return obs_stock, obs_ings, obs_cap


def extract_green_cell_templates(
    frame_bgr: np.ndarray,
    green_cells: Sequence[tuple[int, int, float]],
    ordered_recipes: Sequence[RecipeNode],
    *,
    row_slot_bases: Mapping[int, int] | None = None,
) -> tuple[set[str], list[tuple[str, np.ndarray, np.ndarray]]]:
    """统一提取已解锁绿色配方格的物品名集合与去绿底同面板自匹配模板。"""
    unlocked: set[str] = set()
    templates: list[tuple[str, np.ndarray, np.ndarray]] = []
    for r, c, _gr in green_cells:
        if row_slot_bases is not None:
            slot_base = row_slot_bases.get(r)
            if slot_base is None:
                continue
            slot_idx = slot_base + c
        else:
            slot_idx = r * 5 + c
        if slot_idx >= len(ordered_recipes):
            continue
        rec_node = ordered_recipes[slot_idx]
        unlocked.add(rec_node.item)
        cell_img = frame_bgr[
            FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
            FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
        ]
        extracted = extract_degreened_recipe_template(cell_img)
        if extracted is not None:
            templates.append((rec_node.item, extracted[0], extracted[1]))
    return unlocked, templates


def scan_factory_green_cells_with_badge_digits(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    official_name: str,
    ordered_recipes: Sequence[RecipeNode],
    green_cells: Sequence[tuple[int, int, float]],
    level: int | None,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
    label_prefix: str,
    badge_reader: Callable[..., Mapping[tuple[int, int], BadgeDigitReadResult]]
    | None = None,
    pre_inspected_items: Collection[str] = (),
    initial_stock: Mapping[str, int] | None = None,
    initial_stock_cap: int | None = None,
) -> FactoryGreenCellScanResult:
    """一屏字模识别全部已解锁绿格原始库存，仅对低置信/存疑格单点详情卡兜底。"""
    reader = badge_reader or read_factory_badge_stocks

    latest_frame = frame
    bldg_stock: dict[str, int] = dict(initial_stock) if initial_stock else {}
    bldg_unlocked: set[str] = set()
    templates: list[tuple[str, np.ndarray, np.ndarray]] = []
    bldg_stock_cap: int | None = initial_stock_cap
    oasis_seed_observed: int | None = None
    badge_hit_items: list[str] = []
    detail_fallback_items: list[str] = []
    pre_inspected_set: frozenset[str] = frozenset(pre_inspected_items)
    tenth_unlocked = False
    first_screen1_cell: tuple[int, int, RecipeNode] | None = None

    # 1. 选种厂首帧先零点击读 1 次 `FACTORY_INGREDIENTS_ROI` 获取「绿洲原种」
    if official_name == "选种厂" and ordered_recipes:
        default_ing_lines = ocr_roi(
            ctx,
            frame,
            FACTORY_INGREDIENTS_ROI,
            roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
        )
        default_obs_ing = parse_recipe_ingredient_stocks(
            default_ing_lines, ordered_recipes[0]
        )
        if "绿洲原种" in default_obs_ing:
            oasis_seed_observed = _sync_live_raw_stock(
                ctx, state, raw_inventory, "绿洲原种", default_obs_ing["绿洲原种"]
            )

    def _inspect_cell_detail_fallback(
        r: int,
        c: int,
        rec_node: RecipeNode,
    ) -> None:
        nonlocal latest_frame, bldg_stock_cap, oasis_seed_observed
        detail_fallback_items.append(rec_node.item)
        click_factory_recipe_slot(
            ctx,
            c,
            r,
            label=f"{label_prefix}:inspect_recipe:{official_name}:{rec_node.item}",
        )
        latest_frame = capture_frame(ctx)  # type: ignore[arg-type]
        maybe_learn_factory_item_icon(ctx, latest_frame.frame_bgr, rec_node.item)
        if official_name == "选种厂" and oasis_seed_observed is not None:
            # 选种厂全部种子共用「绿洲原种」，首帧已读出时免去逐格重复 OCR 原料区
            det_lines = read_detail_roi_lines(ctx, latest_frame)
            obs_stock = parse_detail_stock_quantity(det_lines)
            live_cap = parse_detail_stock_cap(det_lines)
            obs_ings: dict[str, int] = {}
            sync_detail_card_truth(
                ctx,
                state,
                rec_node,
                obs_stock=obs_stock,
                obs_ings=None,
                raw_inventory=raw_inventory,
            )
        else:
            obs_stock, obs_ings, live_cap = read_detail_card_truth(
                ctx,
                latest_frame,
                rec_node,
                state=state,
                raw_inventory=raw_inventory,
            )
        if obs_stock is not None:
            bldg_stock[rec_node.item] = max(0, int(obs_stock))
        bldg_stock_cap = _merge_stock_cap(bldg_stock_cap, live_cap)
        if (
            official_name == "选种厂"
            and oasis_seed_observed is None
            and "绿洲原种" in obs_ings
        ):
            oasis_seed_observed = max(0, int(obs_ings["绿洲原种"]))
        if rec_node.duration_seconds is None:
            raw_dur = _read_produce_button_duration_seconds_fac(
                ctx, latest_frame
            )
            if raw_dur is not None and raw_dur > 0:
                state.daily.base_durations_s[rec_node.item] = raw_dur

    def _scan_screen(
        screen_frame: CapturedFrame,
        screen_cells: Sequence[tuple[int, int, float]],
        *,
        row_slot_bases: Mapping[int, int],
        record_first_cell: bool = False,
    ) -> None:
        nonlocal tenth_unlocked, first_screen1_cell

        if not screen_cells:
            return

        screen_unlocked, screen_templates = extract_green_cell_templates(
            screen_frame.frame_bgr,
            screen_cells,
            ordered_recipes,
            row_slot_bases=row_slot_bases,
        )
        bldg_unlocked.update(screen_unlocked)
        templates.extend(screen_templates)

        badge_results = reader(
            screen_frame.frame_bgr,
            screen_cells,
            col_x1s=FACTORY_RECIPE_COL_X1S,
            col_x2s=FACTORY_RECIPE_COL_X2S,
            row_y1s=FACTORY_RECIPE_ROW_Y1S,
            row_y2s=FACTORY_RECIPE_ROW_Y2S,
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
            if record_first_cell and first_screen1_cell is None:
                first_screen1_cell = (r, c, rec_node)

            if rec_node.item in pre_inspected_set and rec_node.item in bldg_stock:
                continue

            badge_res = badge_results.get((r, c))
            if badge_res is not None and badge_res.value is not None:
                clean_qty = _sync_live_raw_stock(
                    ctx, state, raw_inventory, rec_node.item, badge_res.value
                )
                bldg_stock[rec_node.item] = clean_qty
                badge_hit_items.append(rec_node.item)
                # 若本实机建筑存在刚解锁且尚未入库的新物品，顺手点选一次从左下角高清预览框自动增量采图（全生命周期仅采 1 次）
                if is_item_icon_missing(ctx, rec_node.item):
                    ports_obj = getattr(ctx, "ports", None)
                    is_live_real = bool(
                        ports_obj is not None
                        and not hasattr(ports_obj.window, "_frames")
                        and not bool(getattr(getattr(ports_obj, "clock", None), "is_virtual", False))
                    )
                    if slot_idx == 0 and record_first_cell:
                        maybe_learn_factory_item_icon(
                            ctx, screen_frame.frame_bgr, rec_node.item
                        )
                    elif (
                        is_live_real
                        and extract_factory_preview_rgba(screen_frame.frame_bgr) is not None
                    ):
                        click_factory_recipe_slot(
                            ctx,
                            c,
                            r,
                            label=f"{label_prefix}:learn_icon:{official_name}:{rec_node.item}",
                        )
                        learn_frame = capture_frame(ctx)  # type: ignore[arg-type]
                        maybe_learn_factory_item_icon(
                            ctx, learn_frame.frame_bgr, rec_node.item
                        )
                continue

            # 低置信/存疑或离线纯色合成帧：仅对该格点击读取左下角印刷体详情卡兜底
            _inspect_cell_detail_fallback(r, c, rec_node)

    # 2. 首屏第 1~2 行（slot 0~9）
    _scan_screen(
        frame, green_cells, row_slot_bases={0: 0, 1: 5}, record_first_cell=True
    )

    # 3. 第 3 行（slot 11~13）：仅当配方 >10 且建筑等级 >10 或第 10 格已解锁时上滑 1 次复扫，
    #    扫描完毕后立刻反向安全拖拽滑回顶部视图，防止后续同厂选格在 scroll_state={"row3": False} 下整行错位
    if len(ordered_recipes) > 10 and (
        (level is not None and level > 10) or tenth_unlocked
    ):
        _safe_drag_fac(
            ctx,
            FACTORY_RECIPE_SCROLL_FROM_PT[0],
            FACTORY_RECIPE_SCROLL_FROM_PT[1],
            FACTORY_RECIPE_SCROLL_TO_PT[0],
            FACTORY_RECIPE_SCROLL_TO_PT[1],
            label=f"{label_prefix}:scroll_recipe_row3:{official_name}",
        )
        scrolled_frame = capture_frame(ctx)  # type: ignore[arg-type]
        latest_frame = scrolled_frame
        row3_green = detect_unlocked_green_recipe_cells(
            scrolled_frame.frame_bgr, row_indices=(1,)
        )
        _scan_screen(scrolled_frame, row3_green, row_slot_bases={1: 10})
        _safe_drag_fac(
            ctx,
            FACTORY_RECIPE_SCROLL_TO_PT[0],
            FACTORY_RECIPE_SCROLL_TO_PT[1],
            FACTORY_RECIPE_SCROLL_FROM_PT[0],
            FACTORY_RECIPE_SCROLL_FROM_PT[1],
            label=f"{label_prefix}:scroll_recipe_top:{official_name}",
        )
        latest_frame = capture_frame(ctx)  # type: ignore[arg-type]

    # 4. 边界兜底：若整屏扫描后仍未拿到 bldg_stock_cap，先零点击读首帧默认详情卡，
    #    仍缺失或选种厂仍未读出绿洲原种时，再补点 1 下第 0 个已解锁绿格读详情卡兜底
    if bldg_stock_cap is None:
        default_detail_lines = read_detail_roi_lines(ctx, frame)
        bldg_stock_cap = _merge_stock_cap(
            bldg_stock_cap, parse_detail_stock_cap(default_detail_lines)
        )
    need_cap_fallback = bldg_stock_cap is None
    need_oasis_fallback = official_name == "选种厂" and oasis_seed_observed is None
    if (need_cap_fallback or need_oasis_fallback) and first_screen1_cell is not None:
        r0, c0, first_node = first_screen1_cell
        _inspect_cell_detail_fallback(r0, c0, first_node)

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


def refresh_building_stock_after_claim(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    official_name: str,
    ordered_recipes: Sequence[RecipeNode],
    level: int | None,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
    label_prefix: str,
    bldg_stock: dict[str, int] | None = None,
    badge_reader: Callable[..., Mapping[tuple[int, int], BadgeDigitReadResult]]
    | None = None,
    pre_inspected_items: Collection[str] = (),
    allow_detail_fallback: bool | None = None,
) -> tuple[CapturedFrame, dict[str, int], int | None]:
    """每次点击「可领取」收取后立即对该厂做一次库存 OCR/字模刷新并回写原始总库存、动态账本与共享账本。

    - 若画面存在已解锁绿格：
      - 当 `allow_detail_fallback=True`（或真机模式且未显式关闭）时，直接复用
        `scan_factory_green_cells_with_badge_digits` 完成全屏字模识别与低置信详情卡 OCR 兜底；
      - 当 `allow_detail_fallback=False`（或离线纯色合成帧默认保护零额外点击）时，执行零点击
        一屏字模识别全部绿格 + 零点击左下角详情卡 OCR 刷新当前选中格库存；
    - 无绿格时零点击读取左下角 `FACTORY_DETAIL_ROI` OCR 同步已知品名库存。

    返回 `(latest_frame, refreshed_bldg_stock, observed_stock_cap)`。
    """
    latest_frame = frame
    refreshed: dict[str, int] = dict(bldg_stock) if bldg_stock is not None else {}
    observed_cap: int | None = None
    green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)

    if allow_detail_fallback is None:
        eff_fallback = bool(_is_live_rhythm_fac(ctx))
    else:
        eff_fallback = bool(allow_detail_fallback)

    if green_cells and ordered_recipes:
        if eff_fallback:
            scan_res = scan_factory_green_cells_with_badge_digits(
                ctx,
                frame,
                official_name=official_name,
                ordered_recipes=ordered_recipes,
                green_cells=green_cells,
                level=level,
                state=state,
                raw_inventory=raw_inventory,
                label_prefix=f"{label_prefix}_post_claim",
                badge_reader=badge_reader,
                pre_inspected_items=pre_inspected_items,
                initial_stock=refreshed,
            )
            latest_frame = scan_res.latest_frame
            refreshed.update(scan_res.bldg_stock)
            observed_cap = _merge_stock_cap(observed_cap, scan_res.bldg_stock_cap)
        else:
            reader = badge_reader or read_factory_badge_stocks
            badge_results = reader(
                frame.frame_bgr,
                green_cells,
                col_x1s=FACTORY_RECIPE_COL_X1S,
                col_x2s=FACTORY_RECIPE_COL_X2S,
                row_y1s=FACTORY_RECIPE_ROW_Y1S,
                row_y2s=FACTORY_RECIPE_ROW_Y2S,
            )
            pre_set = frozenset(pre_inspected_items)
            row_slot_bases = {0: 0, 1: 5}
            for r, c, _gr in green_cells:
                slot_base = row_slot_bases.get(r)
                if slot_base is None:
                    continue
                slot_idx = slot_base + c
                if slot_idx >= len(ordered_recipes):
                    continue
                rec_node = ordered_recipes[slot_idx]
                if rec_node.item in pre_set and rec_node.item in refreshed:
                    continue
                badge_res = badge_results.get((r, c))
                if badge_res is not None and badge_res.value is not None:
                    clean_qty = _sync_live_raw_stock(
                        ctx, state, raw_inventory, rec_node.item, badge_res.value
                    )
                    refreshed[rec_node.item] = clean_qty

    detail_lines = read_detail_roi_lines(ctx, latest_frame)
    observed_cap = _merge_stock_cap(
        observed_cap, parse_detail_stock_cap(detail_lines)
    )
    detail_named = parse_factory_detail_stock(detail_lines)
    for item_name, qty in detail_named.items():
        clean_qty = _sync_live_raw_stock(
            ctx, state, raw_inventory, item_name, qty
        )
        refreshed[item_name] = clean_qty

    if bldg_stock is not None:
        bldg_stock.update(refreshed)
    return latest_frame, refreshed, observed_cap


__all__ = [
    "FactoryGreenCellScanResult",
    "extract_green_cell_templates",
    "read_detail_card_snapshot",
    "read_detail_card_truth",
    "read_detail_roi_lines",
    "refresh_building_stock_after_claim",
    "scan_factory_green_cells_with_badge_digits",
    "sync_detail_card_truth",
]
