"""单座选种厂收种建账与三层排产可复用原语（ADR-0016 / 工单 #127）。

职责边界：
- 单独调用时仅从干净主界面进入并定位「选种厂」1 座建筑，收取待领种子气泡、逐绿格读取已解锁
  种子库存与动态 `stock_cap`、读取 6 槽在产队列与绿洲原种余量、按三层规划填满空槽后退回干净主界面；
- 绝不顺带遍历或操作另外 12 座生产建筑；仅点击已解锁绿色配方格；绝不原地干等 30~40 分钟制作倒计时；
- 遇到选种厂升级中、6 槽全满或绿洲原种不足时静默收敛退出，绝不误触发任务降级或安全熔断。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    parse_named_counts,
    raise_if_interrupted,
)
from backend.engine.modules.island.factory import (
    DEFAULT_FACTORY_QUEUE_CAPACITY,
    FACTORY_CLAIMABLE_PT,
    FACTORY_CLAIMABLE_ROI,
    FACTORY_DETAIL_ROI,
    FACTORY_INGREDIENTS_ROI,
    FACTORY_QUEUE_ROI,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    FACTORY_RECIPE_SLOT_XS,
    FACTORY_RECIPE_SLOT_YS,
    FACTORY_TITLE_ROI,
    _click_verified_fac,
    _deduct_ingredients_fac,
    _dismiss_shortage_modal_fac,
    _ensure_stage1_camera_reset_fac,
    _extract_free_working_stock_fac,
    _has_ingredients_fac,
    _open_start_factory_common,
    _resolve_effective_instant_items,
    _safe_click_fac,
    _step_factory_ring_common,
    _try_click_produce_once_fac,
    _withdraw_factory_panel_common,
    detect_unlocked_green_recipe_cells,
    extract_degreened_recipe_template,
    identify_queue_slots_self_referenced,
    ordered_recipes_for_building,
    parse_detail_stock_cap,
    parse_detail_stock_quantity,
    parse_factory_detail_stock,
    parse_factory_title,
    parse_recipe_ingredient_stocks,
)
from backend.engine.seed_factory_planner import (
    SeedFactoryPlan,
    plan_seed_factory_three_tier,
)
from backend.engine.recipe_dag import CANONICAL_CROP_ORDER
from backend.vision.ports import CapturedFrame

SEED_FACTORY_OFFICIAL_NAME = "选种厂"
SEED_FACTORY_SHORT_NAME = "种子厂"
MAX_SEED_FACTORY_RING_STEPS = 15


@dataclass(frozen=True)
class SeedFactoryScanResult:
    """单座选种厂收种建账与三层排产的确定性离线/真机通用结果。"""

    official_name: str = SEED_FACTORY_OFFICIAL_NAME
    short_name: str = SEED_FACTORY_SHORT_NAME
    level: int | None = None
    upgrading: bool = False
    skipped_reason: str = ""
    claimed_finished: bool = False
    seed_stock: dict[str, int] = field(default_factory=dict)
    stock_cap: int | None = None
    unlocked_seeds: tuple[str, ...] = ()
    in_progress: dict[str, int] = field(default_factory=dict)
    queue_occupied: int = 0
    queue_capacity: int = DEFAULT_FACTORY_QUEUE_CAPACITY
    free_slots: int = 0
    oasis_seed_owned: int | None = None
    plan: SeedFactoryPlan | None = None
    queued: dict[str, int] = field(default_factory=dict)
    visited_buildings: tuple[str, ...] = ()
    action_evidences: tuple[ActionEvidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "officialName": self.official_name,
            "shortName": self.short_name,
            "level": self.level,
            "upgrading": self.upgrading,
            "skippedReason": self.skipped_reason,
            "claimedFinished": self.claimed_finished,
            "seedStock": dict(self.seed_stock),
            "stockCap": self.stock_cap,
            "unlockedSeeds": list(self.unlocked_seeds),
            "inProgress": dict(self.in_progress),
            "queueOccupied": self.queue_occupied,
            "queueCapacity": self.queue_capacity,
            "freeSlots": self.free_slots,
            "oasisSeedOwned": self.oasis_seed_owned,
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "queued": dict(self.queued),
            "visitedBuildings": list(self.visited_buildings),
        }


async def _enter_seed_factory_panel(
    ctx: TaskExecutionContext,
    *,
    stage_prefix: str,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
) -> tuple[CapturedFrame | None, int | None, str, str]:
    """从干净主界面进入工厂面板并仅定位「选种厂」1 座建筑（绝不顺带操作其余 12 座厂）。"""
    _ensure_stage1_camera_reset_fac(ctx)
    frame, official_name, level, raw_title = _open_start_factory_common(
        ctx, stage_prefix=stage_prefix
    )
    visited: list[str] = []
    for _ in range(max(0, int(max_ring_steps))):
        if official_name == SEED_FACTORY_OFFICIAL_NAME:
            return frame, level, raw_title, ""
        if official_name is not None:
            visited.append(official_name)
        if not _step_factory_ring_common(
            ctx,
            "next",
            frame=frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            break
        frame = capture_frame(ctx)
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name is None and not raw_title:
            break
    return frame, level, raw_title, "未定位到选种厂"


async def _scan_seed_factory_panel(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    level: int | None,
) -> dict[str, Any]:
    """读取选种厂当前面板：已解锁种子库存/动态上限、6 槽在产队列与绿洲原种余量。"""
    proj = _resolve_projection(ctx)
    unlocked: list[str] = []
    seed_stock: dict[str, int] = {}
    stock_cap: int | None = None
    oasis_owned: int | None = None
    in_progress: dict[str, int] = {}
    templates: list[tuple[str, Any, Any]] = []

    green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
    ordered = ordered_recipes_for_building(ctx.recipes, SEED_FACTORY_OFFICIAL_NAME)

    if green_cells and ordered:
        for r, c, _gr in green_cells:
            slot_idx = r * 5 + c
            if slot_idx >= len(ordered):
                continue
            node = ordered[slot_idx]
            if node.item not in unlocked:
                unlocked.append(node.item)
            _safe_click_fac(
                ctx,
                FACTORY_RECIPE_SLOT_XS[c],
                FACTORY_RECIPE_SLOT_YS[r],
                label=f"task_seed_factory:inspect_recipe:{node.item}",
                safe_radius_px=4.0,
            )
            detail_frame = capture_frame(ctx)
            d_lines = ocr_roi(
                ctx, detail_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
            )
            qty = parse_detail_stock_quantity(d_lines)
            if qty is not None:
                seed_stock[node.item] = max(0, qty)
            live_cap = parse_detail_stock_cap(d_lines)
            if live_cap is not None and (stock_cap is None or live_cap > stock_cap):
                stock_cap = live_cap
            ing_lines = ocr_roi(
                ctx,
                detail_frame,
                FACTORY_INGREDIENTS_ROI,
                roi_name="factory_recipe_ingredients",
            )
            observed_ing = parse_recipe_ingredient_stocks(ing_lines, node)
            if "绿洲原种" in observed_ing and oasis_owned is None:
                oasis_owned = observed_ing["绿洲原种"]
            cell_img = frame.frame_bgr[
                FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
                FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
            ]
            extracted = extract_degreened_recipe_template(cell_img)
            if extracted is not None:
                templates.append((node.item, extracted[0], extracted[1]))
        frame = capture_frame(ctx)
    else:
        # 绿格未识别（离线 OCR 夹具等）时回退为等级放行 + 账本库存口径
        for node in ordered:
            if node.unlock_level is None or (
                level is not None and node.unlock_level <= level
            ):
                unlocked.append(node.item)
        if ctx.ledger is not None:
            for seed in unlocked:
                seed_stock[seed] = ctx.ledger.stock.get(seed, 0)
            oasis_owned = ctx.ledger.stock.get("绿洲原种")
        if oasis_owned is None and ordered:
            ing_lines = ocr_roi(
                ctx,
                frame,
                FACTORY_INGREDIENTS_ROI,
                roi_name="factory_recipe_ingredients",
            )
            observed_ing = parse_recipe_ingredient_stocks(ing_lines, ordered[0])
            if "绿洲原种" in observed_ing:
                oasis_owned = max(0, int(observed_ing["绿洲原种"]))

    if not unlocked:
        for node in ordered:
            if node.unlock_level is None:
                unlocked.append(node.item)

    detail_lines = ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")
    if not green_cells:
        parsed_detail_stock = parse_factory_detail_stock(detail_lines)
        for s_item, s_qty in parsed_detail_stock.items():
            seed_stock[s_item] = max(0, int(s_qty))
            if s_item not in unlocked:
                unlocked.append(s_item)
    live_cap = parse_detail_stock_cap(detail_lines)
    if live_cap is not None:
        stock_cap = live_cap
    if stock_cap is None:
        stock_cap = proj.native_stock_cap

    queue_lines = ocr_roi(ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue")
    if templates:
        slot_items = identify_queue_slots_self_referenced(frame.frame_bgr, templates)
        for s_item in slot_items:
            if s_item is not None:
                in_progress[s_item] = in_progress.get(s_item, 0) + 1
    else:
        in_progress = parse_named_counts(queue_lines)
    queue_occupied = min(DEFAULT_FACTORY_QUEUE_CAPACITY, sum(in_progress.values()))

    return {
        "unlocked_seeds": tuple(unlocked),
        "seed_stock": seed_stock,
        "stock_cap": stock_cap,
        "oasis_seed_owned": oasis_owned,
        "in_progress": in_progress,
        "queue_occupied": queue_occupied,
    }


def _resolve_projection(ctx: TaskExecutionContext) -> Any:
    return ctx.projection


def _build_three_tier_plan(
    ctx: TaskExecutionContext,
    *,
    seed_stock: dict[str, int],
    seed_in_production: dict[str, int],
    unlocked_seeds: tuple[str, ...],
    stock_cap: int | None,
    farm_seed_demands: dict[str, int],
    factory_seed_gaps: dict[str, int],
    full_crops: Collection[str] | None = None,
) -> SeedFactoryPlan:
    proj = _resolve_projection(ctx)
    item_rank: dict[str, int] = {}
    idle_gaps = {}
    full_crop_set = {str(c).strip() for c in (full_crops or ()) if str(c).strip()}
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        item_rank = dict(ctx.ledger.gap_plan.item_best_source_rank)
        idle_gaps = {
            crop_name: gap
            for crop_name, gap in ctx.ledger.gap_plan.idle_farm_crop_gaps.items()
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
        stock_cap=stock_cap,
        item_best_source_rank=item_rank,
        max_queue_slots=DEFAULT_FACTORY_QUEUE_CAPACITY,
    )


def _extract_seed_gap_maps(
    ctx: TaskExecutionContext,
) -> tuple[dict[str, int], dict[str, int]]:
    """返回 `(farm_seed_demands, factory_seed_gaps)`（刚性缺口，与 produce 共用口径）。"""
    farm_seed_demands: dict[str, int] = {}
    factory_seed_gaps: dict[str, int] = {}
    if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
        plan = ctx.ledger.gap_plan
        farm_seed_demands = {
            gap.seed_item: gap.plots_needed
            for gap in plan.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }
        bldg_gaps = plan.factory_gaps_by_building.get(SEED_FACTORY_OFFICIAL_NAME, {})
        factory_seed_gaps = {
            str(k): max(0, int(v)) for k, v in bldg_gaps.items() if int(v) > 0
        }
    return farm_seed_demands, factory_seed_gaps


async def _exit_seed_factory_panel(ctx: TaskExecutionContext) -> None:
    _withdraw_factory_panel_common(
        ctx,
        shortage_label="task_seed_factory:recover_shortage",
        close_label="task_seed_factory:close_factory_panel",
    )


async def collect_and_scan_seed_factory_only(
    ctx: TaskExecutionContext,
    *,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
) -> SeedFactoryScanResult:
    """仅访问选种厂 1 座建筑：收待领气泡、读种子库存/上限/队列/绿洲原种，退回干净主界面（不排产）。"""
    return await _run_seed_factory_only(
        ctx, max_ring_steps=max_ring_steps, produce=False
    )


async def produce_seed_factory_only(
    ctx: TaskExecutionContext,
    *,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
    extra_farm_seed_demands: Mapping[str, int] | None = None,
    full_crops: Collection[str] | None = None,
) -> SeedFactoryScanResult:
    """仅访问选种厂 1 座建筑并按三层规划填满空槽后退回干净主界面。"""
    return await _run_seed_factory_only(
        ctx,
        max_ring_steps=max_ring_steps,
        produce=True,
        extra_farm_seed_demands=extra_farm_seed_demands,
        full_crops=full_crops,
    )


async def _run_seed_factory_only(
    ctx: TaskExecutionContext,
    *,
    max_ring_steps: int,
    produce: bool,
    extra_farm_seed_demands: Mapping[str, int] | None = None,
    full_crops: Collection[str] | None = None,
) -> SeedFactoryScanResult:
    raise_if_interrupted(ctx)
    frame, level, raw_title, skipped = await _enter_seed_factory_panel(
        ctx, stage_prefix="task_seed_factory", max_ring_steps=max_ring_steps
    )
    if skipped:
        if frame is not None:
            await _exit_seed_factory_panel(ctx)
        return SeedFactoryScanResult(
            level=level, skipped_reason=skipped, upgrading=False
        )
    if frame is None:
        return SeedFactoryScanResult(skipped_reason="选种厂进场失败")

    if "升级" in (raw_title or ""):
        await _exit_seed_factory_panel(ctx)
        return SeedFactoryScanResult(
            level=level,
            upgrading=True,
            skipped_reason="选种厂升级中",
            visited_buildings=(SEED_FACTORY_OFFICIAL_NAME,),
        )

    claimed_finished = False
    action_evidences: list[ActionEvidence] = []
    claim_lines = ocr_roi(ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable")
    claim_text = "".join(line.text for line in claim_lines)
    if "可领取" in claim_text or "领取" in claim_text:
        pre_detail = parse_factory_detail_stock(
            ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")
        )
        pre_total = sum(pre_detail.values())
        clicked = _click_verified_fac(
            ctx,
            frame,
            anchor_name="factory_claimable",
            expected_pt=FACTORY_CLAIMABLE_PT,
            panel_verified=True,
            label="task_seed_factory:claim_seed",
            safe_radius_px=4.0,
        )
        if clicked:
            post_frame = capture_frame(ctx)
            post_detail = parse_factory_detail_stock(
                ocr_roi(
                    ctx, post_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
                )
            )
            if sum(post_detail.values()) > pre_total:
                claimed_finished = True
                frame = post_frame
                action_evidences.append(
                    ActionEvidence(
                        kind="factory_claim_stock_delta",
                        summary="选种厂收取待领种子气泡",
                        before=pre_total,
                        after=sum(post_detail.values()),
                        delta=sum(post_detail.values()) - pre_total,
                        frame_id=post_frame.frame_id,
                    )
                )

    scan = await _scan_seed_factory_panel(ctx, frame, level)
    seed_stock = dict(scan["seed_stock"])
    unlocked_seeds = tuple(scan["unlocked_seeds"])
    stock_cap = scan["stock_cap"]
    in_progress = dict(scan["in_progress"])
    queue_occupied = int(scan["queue_occupied"])
    free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)
    oasis_owned = scan.get("oasis_seed_owned")

    if free_slots <= 0:
        await _exit_seed_factory_panel(ctx)
        return SeedFactoryScanResult(
            level=level,
            claimed_finished=claimed_finished,
            seed_stock=seed_stock,
            stock_cap=stock_cap,
            unlocked_seeds=unlocked_seeds,
            in_progress=in_progress,
            queue_occupied=queue_occupied,
            free_slots=0,
            oasis_seed_owned=oasis_owned,
            skipped_reason="6 槽全满",
            visited_buildings=(SEED_FACTORY_OFFICIAL_NAME,),
            action_evidences=tuple(action_evidences),
        )

    farm_seed_demands, factory_seed_gaps = _extract_seed_gap_maps(ctx)
    if extra_farm_seed_demands:
        for seed_item, qty in extra_farm_seed_demands.items():
            clean_seed = str(seed_item or "").strip()
            clean_qty = max(0, int(qty))
            if clean_seed and clean_qty > 0:
                farm_seed_demands[clean_seed] = max(
                    farm_seed_demands.get(clean_seed, 0), clean_qty
                )
    plan = _build_three_tier_plan(
        ctx,
        seed_stock=seed_stock,
        seed_in_production=in_progress,
        unlocked_seeds=unlocked_seeds,
        stock_cap=stock_cap,
        farm_seed_demands=farm_seed_demands,
        factory_seed_gaps=factory_seed_gaps,
        full_crops=full_crops,
    )

    queued: dict[str, int] = {}
    if produce and free_slots > 0:
        working_stock = _extract_free_working_stock_fac(ctx)
        if oasis_owned is not None:
            working_stock["绿洲原种"] = max(0, int(oasis_owned))
        working_in_progress = dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
        queued = await _queue_seed_plan(
            ctx,
            plan=plan,
            free_slots=free_slots,
            working_stock=working_stock,
            working_in_progress=working_in_progress,
            action_evidences=action_evidences,
        )
        free_slots = max(0, free_slots - sum(queued.values()))
        if queued and ctx.ledger is not None:
            ctx.ledger.record_stock_delta({}, in_progress_deltas=queued)

    await _exit_seed_factory_panel(ctx)
    return SeedFactoryScanResult(
        level=level,
        claimed_finished=claimed_finished,
        seed_stock=seed_stock,
        stock_cap=stock_cap,
        unlocked_seeds=unlocked_seeds,
        in_progress=in_progress,
        queue_occupied=queue_occupied,
        free_slots=free_slots,
        oasis_seed_owned=oasis_owned,
        plan=plan,
        queued=queued,
        visited_buildings=(SEED_FACTORY_OFFICIAL_NAME,),
        action_evidences=tuple(action_evidences),
    )


async def _queue_seed_plan(
    ctx: TaskExecutionContext,
    *,
    plan: SeedFactoryPlan,
    free_slots: int,
    working_stock: dict[str, int],
    working_in_progress: dict[str, int],
    action_evidences: list[ActionEvidence],
) -> dict[str, int]:
    queued: dict[str, int] = {}
    remaining_slots = free_slots
    _, _, effective_instant = _resolve_effective_instant_items(ctx)
    scroll_state: dict[str, bool] = {"row3": False}
    ordered = ordered_recipes_for_building(ctx.recipes, SEED_FACTORY_OFFICIAL_NAME)
    for entry in plan.entries:
        if remaining_slots <= 0:
            break
        node = ctx.recipes.get(entry.seed)
        if node is None:
            continue
        is_now_instant = entry.seed in effective_instant
        to_queue = entry.quantity
        for _ in range(to_queue):
            if (not is_now_instant) and remaining_slots <= 0:
                break
            if not _has_ingredients_fac(node, working_stock):
                break
            outcome, _obs, ev = _try_click_produce_once_fac(
                ctx,
                official_name=SEED_FACTORY_OFFICIAL_NAME,
                node=node,
                slot_fallback_idx=0,
                is_instant_mode=is_now_instant,
                ordered_recipes=ordered,
                scroll_state=scroll_state,
                working_stock=working_stock,
            )
            if outcome == "shortage":
                break
            if outcome == "queue_full":
                remaining_slots = 0
                break
            if outcome == "stock_cap":
                break
            if outcome == "no_change":
                continue
            if ev is not None:
                action_evidences.append(ev)
            _deduct_ingredients_fac(node, working_stock)
            produced = max(1, node.yield_per_batch)
            if outcome == "crafted_instant":
                working_stock[entry.seed] = (
                    working_stock.get(entry.seed, 0) + produced
                )
            else:
                working_in_progress[entry.seed] = (
                    working_in_progress.get(entry.seed, 0) + produced
                )
                queued[entry.seed] = queued.get(entry.seed, 0) + produced
                remaining_slots -= 1
            if ctx.should_preempt():
                break
    return queued


__all__ = [
    "FACTORY_TITLE_ROI",
    "MAX_SEED_FACTORY_RING_STEPS",
    "SEED_FACTORY_OFFICIAL_NAME",
    "SEED_FACTORY_SHORT_NAME",
    "SeedFactoryScanResult",
    "collect_and_scan_seed_factory_only",
    "parse_factory_title",
    "produce_seed_factory_only",
]
