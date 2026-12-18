"""工厂详情卡真值同步、可领取气泡验签与收货建账空厂先补秒产共享编排（ADR-0020）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.factory_production_planner import (
    EXCLUDED_REGULAR_FACTORY_BUILDINGS,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    apply_detail_card_truth_sync,
    reconcile_building_visit_queue_delta,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
)
from backend.engine.recipe_dag import RecipeNode
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import CapturedFrame


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def read_detail_card_snapshot(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    node: RecipeNode,
) -> tuple[int | None, dict[str, int], int | None]:
    """纯只读解析当前已选配方格的 `FACTORY_DETAIL_ROI` + `FACTORY_INGREDIENTS_ROI`。

    返回 `(observed_stock, observed_ingredients, observed_cap)`，不修改任何库存或账本状态。
    """
    fac = _fac_module()
    detail_lines = ocr_roi(
        ctx,
        frame,
        fac.FACTORY_DETAIL_ROI,
        roi_name="factory_recipe_detail",  # type: ignore[arg-type]
    )
    if not detail_lines:
        detail_lines = ocr_roi(
            ctx,
            frame,
            fac.FACTORY_DETAIL_ROI,
            roi_name="factory_detail",  # type: ignore[arg-type]
        )
    obs_stock = fac.parse_detail_stock_quantity(detail_lines)
    obs_cap = fac.parse_detail_stock_cap(detail_lines)

    ing_lines = ocr_roi(
        ctx,
        frame,
        fac.FACTORY_INGREDIENTS_ROI,
        roi_name="factory_recipe_ingredients",  # type: ignore[arg-type]
    )
    obs_ings = fac.parse_recipe_ingredient_stocks(ing_lines, node)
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


def claim_visible_bubble_once(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    anchor_label: str,
    settle_s: float | None = None,
) -> tuple[CapturedFrame, bool]:
    """检测工厂面板「可领取」气泡并执行单次验签点击；严格校验点击返回值，拒签绝不误报。"""
    fac = _fac_module()
    claim_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            frame,
            fac.FACTORY_CLAIMABLE_ROI,
            roi_name="factory_claimable",  # type: ignore[arg-type]
        )
    )
    if ("可领取" not in claim_text) and ("领取" not in claim_text):
        return frame, False
    clicked = fac._click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=fac.FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=anchor_label,
        safe_radius_px=4.0,
        settle_s=settle_s,
    )
    if not clicked:
        return frame, False
    return capture_frame(ctx), True  # type: ignore[arg-type]


@dataclass(frozen=True)
class CollectPreQueueResult:
    """`FactoryCollectTask` 进厂后零点击判空、次轮前置结算与空厂先补秒产结果。"""

    frame: CapturedFrame
    pre_templates: list[tuple[str, np.ndarray, np.ndarray]]
    pre_unlocked_from_green: set[str]
    instant_inspected_items: set[str]
    observed_stock_cap: int | None
    reconciled_queue: bool
    did_instant_topup: bool
    preempted: bool
    no_change_count: int


def probe_collect_pre_queue_and_top_up_empty(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    proj: SchedulingProjection,
    frame: CapturedFrame,
    official_name: str,
    level: int | None,
    policy: Any,
    first_pass: bool,
    claimed_finished: bool,
    green_cells: Sequence[tuple[int, int, float]],
    ordered_bldg_recipes: Sequence[RecipeNode],
    unlocked_accum: Mapping[str, frozenset[str]],
    stock_accum: dict[str, int],
    bldg_stock: dict[str, int],
    free_slots_accum: dict[str, int],
    slot1_blocked_buildings: set[str],
    live_calibrated_items: set[str],
    known_instant_restocked: dict[str, int],
    action_evidences: list[ActionEvidence],
    effective_instant_items: set[str],
    prior_observed: Collection[str],
    observed_instant: set[str],
) -> CollectPreQueueResult:
    """第一波建账单厂前置流程：零点击判空 -> 次轮先结算完工出队 -> 空队列常驻厂先补满秒产。"""
    fac = _fac_module()
    pre_templates: list[tuple[str, np.ndarray, np.ndarray]] = []
    pre_unlocked_from_green: set[str] = set()
    pre_slot_items: list[str | None] | None = None
    pre_visual_occ = fac._observed_queue_occupied_fac(ctx, frame)
    if green_cells and ordered_bldg_recipes:
        for r, c, _gr in green_cells:
            slot_idx = r * 5 + c
            if slot_idx >= len(ordered_bldg_recipes):
                continue
            rec_node = ordered_bldg_recipes[slot_idx]
            pre_unlocked_from_green.add(rec_node.item)
            cell_img = frame.frame_bgr[
                fac.FACTORY_RECIPE_ROW_Y1S[r] : fac.FACTORY_RECIPE_ROW_Y2S[r],
                fac.FACTORY_RECIPE_COL_X1S[c] : fac.FACTORY_RECIPE_COL_X2S[c],
            ]
            extracted = fac.extract_degreened_recipe_template(cell_img)
            if extracted is not None:
                pre_templates.append((rec_node.item, extracted[0], extracted[1]))
        pre_slot_items = fac.identify_queue_slots_self_referenced(
            frame.frame_bgr, pre_templates
        )
        pre_queue_occ = max(
            pre_visual_occ,
            sum(1 for s_item in pre_slot_items if s_item is not None),
        )
    else:
        pre_q_lines = ocr_roi(
            ctx, frame, fac.FACTORY_QUEUE_ROI, roi_name="factory_queue"  # type: ignore[arg-type]
        )
        pre_queue_occ = max(
            pre_visual_occ, sum(fac.parse_named_counts(pre_q_lines).values())
        )

    # 次轮建账（first_pass=False）：必须在空厂先补秒产覆写 queue_slots=() 之前
    # 先对上一轮已登记队列做差值完工结算，防止刚收货的完工成品被清槽吞掉。
    reconciled_queue = False
    if not first_pass and pre_slot_items is not None:
        pre_slot1_rem: float | None = None
        if pre_queue_occ > 0:
            s1_lines = ocr_roi(
                ctx,
                frame,
                fac.FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
            )
            s1_text = " ".join(line.text.strip() for line in s1_lines)
            if s1_text:
                rem_s = fac.parse_duration_seconds(s1_text)
                pre_slot1_rem = float(rem_s) if rem_s is not None else None
        observed_slots_pre = tuple(s for s in pre_slot_items if s is not None)
        reconciliation = reconcile_building_visit_queue_delta(
            state,
            building=official_name,
            observed_queue_slots=observed_slots_pre,
            slot1_remaining_s=pre_slot1_rem,
            now_ms=ctx.now_ms(),
            claimed_finished=claimed_finished,
            recipes=ctx.recipes,
        )
        if reconciliation.drift_detected:
            state.dynamic.dirty_reason = reconciliation.drift_reason
        for it_name, credited in reconciliation.credited_counts.items():
            if credited > 0:
                stock_accum[it_name] = max(0, stock_accum.get(it_name, 0) + credited)
                if ctx.ledger is not None:
                    ctx.ledger.observe_live_stock(it_name, stock_accum[it_name])
        reconciled_queue = True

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

    instant_inspected_items: set[str] = set()
    observed_cap_ref: list[int | None] = [None]
    collect_scroll: dict[str, bool] = {"row3": False}
    did_instant = False
    preempted = False
    nc_count = 0
    latest_frame = frame

    if (
        is_regular_producible
        and pre_queue_occ == 0
        and official_name not in slot1_blocked_buildings
    ):
        # 合并已知行 3 解锁配方，避免 pre_unlocked_from_green 仅含前 2 行而截断行 3 已知秒产
        unlocked_union: set[str] = set(pre_unlocked_from_green)
        if unlocked_accum.get(official_name):
            unlocked_union.update(unlocked_accum[official_name])
        if state.daily.unlocked_items_by_building.get(official_name):
            unlocked_union.update(state.daily.unlocked_items_by_building[official_name])
        tenth_unlocked = any(r * 5 + c == 9 for r, c, _ in green_cells)
        if len(ordered_bldg_recipes) > 10 and (
            (level is not None and level > 10) or tenth_unlocked
        ):
            for r_node in ordered_bldg_recipes[10:]:
                if level is None or r_node.unlock_level is None or r_node.unlock_level <= level:
                    unlocked_union.add(r_node.item)
        if unlocked_union:
            unlocked_for_c: Collection[str] = unlocked_union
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
            did_instant,
            _c_inst_delta,
            c_inst_frame,
            preempted,
            nc_count,
        ) = fac._top_up_building_known_instants_in_place_fac(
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
            observed_stock_cap_ref=observed_cap_ref,
            label_prefix="task_collect",
        )
        if c_inst_frame is not None:
            latest_frame = c_inst_frame
        # 若行 3 已知秒产触发了上滑滚屏，首遍继续采前 2 行绿格前必须先滑回顶部防坐标串台
        if first_pass and green_cells and collect_scroll["row3"] and not preempted:
            fac._safe_drag_fac(
                ctx,
                fac.FACTORY_RECIPE_SCROLL_TO_PT[0],
                fac.FACTORY_RECIPE_SCROLL_TO_PT[1],
                fac.FACTORY_RECIPE_SCROLL_FROM_PT[0],
                fac.FACTORY_RECIPE_SCROLL_FROM_PT[1],
                label=f"task_collect:scroll_recipe_back_top:{official_name}",
            )
            collect_scroll["row3"] = False
            latest_frame = capture_frame(ctx)  # type: ignore[arg-type]

    return CollectPreQueueResult(
        frame=latest_frame,
        pre_templates=pre_templates,
        pre_unlocked_from_green=pre_unlocked_from_green,
        instant_inspected_items=instant_inspected_items,
        observed_stock_cap=observed_cap_ref[0],
        reconciled_queue=reconciled_queue,
        did_instant_topup=did_instant,
        preempted=preempted,
        no_change_count=nc_count,
    )
