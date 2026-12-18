"""单座选种厂收种建账与三层排产可复用原语（ADR-0017 / 工单 #127）。

职责边界：
- 单独调用时仅从干净主界面进入并定位「选种厂」1 座建筑（严格走 `_factory_loop_direction(ctx)`，
  默认左侧 `<` 箭头，遵循 ADR-0010 严禁硬编码右侧 `>` 箭头），收取待领种子气泡、逐绿格读取已解锁
  种子库存与动态 `stock_cap`、读取 6 槽在产队列与绿洲原种余量、按三层规划填满空槽后退回干净主界面；
- 绝不顺带遍历或操作另外 12 座生产建筑；仅点击已解锁绿色配方格；绝不原地干等 30~40 分钟制作倒计时；
- 遇到选种厂升级中、6 槽全满或绿洲原种不足时静默收敛退出，绝不误触发任务降级或安全熔断；
- 三层规划入参构造与入队执行核心与 `island.factory:produce` 100% 单源共享，零重复漂移。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field
import inspect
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
    FACTORY_DETAIL_ROI,
    FACTORY_INGREDIENTS_ROI,
    FACTORY_QUEUE_ROI,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    FACTORY_TITLE_ROI,
    build_seed_factory_three_tier_plan,
    claim_factory_claimable_bubble,
    click_factory_recipe_slot,
    detect_unlocked_green_recipe_cells,
    enter_factory_ring_to_building,
    execute_seed_factory_three_tier_plan,
    extract_degreened_recipe_template,
    extract_free_working_stock,
    identify_queue_slots_self_referenced,
    ordered_recipes_for_building,
    parse_detail_stock_cap,
    parse_detail_stock_quantity,
    parse_factory_detail_stock,
    parse_factory_title,
    parse_recipe_ingredient_stocks,
    sync_live_free_working_stock,
    withdraw_factory_panel,
)
from backend.engine.seed_factory_planner import SeedFactoryPlan
from backend.vision.ports import CapturedFrame

SEED_FACTORY_OFFICIAL_NAME = "选种厂"
SEED_FACTORY_SHORT_NAME = "种子厂"
MAX_SEED_FACTORY_RING_STEPS = 15
# 装备厂 HUD 复位后先点 1 号田 (235, 1185) 居中再收起，将选种厂完整移出任务栏与钻石买缺口黑名单夹缝，
# 随后直点选种厂绿棚地面正中 (620, 1080)（两者均验证 ±20px 零命中 10 类黑名单，0 次 `<` 箭头绕环）
SEED_FACTORY_PIVOT_PT: tuple[float, float] = (235.0, 1185.0)
SEED_FACTORY_DIRECT_PT: tuple[float, float] = (620.0, 1080.0)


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
    instant_crafted: dict[str, int] = field(default_factory=dict)
    produced_in_place: bool = False
    no_change_limit_hit: bool = False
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
            "instantCrafted": dict(self.instant_crafted),
            "noChangeLimitHit": self.no_change_limit_hit,
            "visitedBuildings": list(self.visited_buildings),
        }


async def _enter_seed_factory_panel(
    ctx: TaskExecutionContext,
    *,
    stage_prefix: str,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
) -> tuple[CapturedFrame | None, int | None, str, str]:
    """经 1 号田中继居中 `(235, 1185)` 后直点选种厂 `(620, 1080)` 零绕环直达，未命中时再沿左侧 `<` 箭头兜底定位「选种厂」。"""
    return enter_factory_ring_to_building(
        ctx,
        SEED_FACTORY_OFFICIAL_NAME,
        stage_prefix=stage_prefix,
        max_ring_steps=max_ring_steps,
        direct_entry_pt=SEED_FACTORY_DIRECT_PT,
        direct_pivot_pt=SEED_FACTORY_PIVOT_PT,
    )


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
    last_selected_item: str | None = None

    green_cells = detect_unlocked_green_recipe_cells(frame.frame_bgr)
    ordered = ordered_recipes_for_building(ctx.recipes, SEED_FACTORY_OFFICIAL_NAME)

    if green_cells and ordered:
        last_detail_frame = frame
        for r, c, _gr in green_cells:
            slot_idx = r * 5 + c
            if slot_idx >= len(ordered):
                continue
            node = ordered[slot_idx]
            if node.item not in unlocked:
                unlocked.append(node.item)
            click_factory_recipe_slot(
                ctx,
                c,
                r,
                label=f"task_seed_factory:inspect_recipe:{node.item}",
            )
            last_selected_item = node.item
            detail_frame = capture_frame(ctx)
            last_detail_frame = detail_frame
            d_lines = ocr_roi(
                ctx, detail_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail"
            )
            qty = parse_detail_stock_quantity(d_lines)
            if qty is not None:
                seed_stock[node.item] = max(0, qty)
            live_cap = parse_detail_stock_cap(d_lines)
            if live_cap is not None and (stock_cap is None or live_cap > stock_cap):
                stock_cap = live_cap
            # 绿洲原种为全选种厂共享原料，首格读出即停，避免后续每格重复 OCR 原料区
            if oasis_owned is None:
                ing_lines = ocr_roi(
                    ctx,
                    detail_frame,
                    FACTORY_INGREDIENTS_ROI,
                    roi_name="factory_recipe_ingredients",
                )
                observed_ing = parse_recipe_ingredient_stocks(ing_lines, node)
                if "绿洲原种" in observed_ing:
                    oasis_owned = observed_ing["绿洲原种"]
            cell_img = frame.frame_bgr[
                FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
                FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
            ]
            extracted = extract_degreened_recipe_template(cell_img)
            if extracted is not None:
                templates.append((node.item, extracted[0], extracted[1]))
        frame = last_detail_frame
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
        if ordered:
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

    if not green_cells or stock_cap is None:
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

    if templates:
        slot_items = identify_queue_slots_self_referenced(frame.frame_bgr, templates)
        for s_item in slot_items:
            if s_item is not None:
                in_progress[s_item] = in_progress.get(s_item, 0) + 1
    else:
        queue_lines = ocr_roi(ctx, frame, FACTORY_QUEUE_ROI, roi_name="factory_queue")
        in_progress = parse_named_counts(queue_lines)
    queue_occupied = min(DEFAULT_FACTORY_QUEUE_CAPACITY, sum(in_progress.values()))

    return {
        "unlocked_seeds": tuple(unlocked),
        "seed_stock": seed_stock,
        "stock_cap": stock_cap,
        "oasis_seed_owned": oasis_owned,
        "in_progress": in_progress,
        "queue_occupied": queue_occupied,
        "last_selected_item": last_selected_item,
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
    return build_seed_factory_three_tier_plan(
        ctx,
        seed_stock=seed_stock,
        seed_in_production=seed_in_production,
        farm_seed_demands=farm_seed_demands,
        factory_seed_gaps=factory_seed_gaps,
        unlocked_seeds=unlocked_seeds,
        stock_cap=stock_cap,
        full_crops=full_crops,
        max_queue_slots=DEFAULT_FACTORY_QUEUE_CAPACITY,
    )


def _extract_seed_gap_maps(
    ctx: TaskExecutionContext,
) -> tuple[dict[str, int], dict[str, int]]:
    """返回 `(farm_seed_demands, factory_seed_gaps)`（仅刚性缺口，与 produce 共用口径）。"""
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
    withdraw_factory_panel(
        ctx,
        shortage_label="task_seed_factory:recover_shortage",
        close_label="task_seed_factory:close_factory_panel",
    )


async def collect_and_scan_seed_factory_only(
    ctx: TaskExecutionContext,
    *,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
    produce_if_no_farm_work_fn: Callable[[SeedFactoryScanResult], Awaitable[bool] | bool] | None = None,
    full_crops: Collection[str] | None = None,
) -> SeedFactoryScanResult:
    """仅访问选种厂 1 座建筑：收待领气泡、读种子库存/上限/队列/绿洲原种，退回干净主界面。

    若传入 `produce_if_no_farm_work_fn` 且其在领种建账后返回 `True`（表明农田当前无待播计划），
    则在关闭选种厂面板前原地直接完成三层排产再一次退场，杜绝关面板后立即重进选种厂的二次进出开销。
    """
    return await _run_seed_factory_only(
        ctx,
        max_ring_steps=max_ring_steps,
        produce=False,
        produce_if_no_farm_work_fn=produce_if_no_farm_work_fn,
        full_crops=full_crops,
    )


async def produce_seed_factory_only(
    ctx: TaskExecutionContext,
    *,
    max_ring_steps: int = MAX_SEED_FACTORY_RING_STEPS,
    extra_farm_seed_demands: Mapping[str, int] | None = None,
    full_crops: Collection[str] | None = None,
) -> SeedFactoryScanResult:
    """仅访问选种厂 1 座建筑并按三层规划填满空槽后退回干净主界面。

    注意：`extra_farm_seed_demands` 仅接受农田刚性外部请求缺种（严禁将空闲水位/满仓缺种升格传入第一层）。
    """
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
    produce_if_no_farm_work_fn: Callable[[SeedFactoryScanResult], Awaitable[bool] | bool] | None = None,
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

    action_evidences: list[ActionEvidence] = []
    claimed_finished, frame, claim_ev = claim_factory_claimable_bubble(
        ctx,
        frame,
        label="task_seed_factory:claim_seed",
        summary="选种厂收取待领种子气泡",
    )
    if claim_ev is not None:
        action_evidences.append(claim_ev)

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
    instant_crafted: dict[str, int] = {}
    no_change_limit_hit = False
    should_produce_now = bool(produce)
    produced_in_place = False
    if (not should_produce_now) and produce_if_no_farm_work_fn is not None and free_slots > 0:
        pre_scan = SeedFactoryScanResult(
            level=level,
            claimed_finished=claimed_finished,
            seed_stock=dict(seed_stock),
            stock_cap=stock_cap,
            unlocked_seeds=unlocked_seeds,
            in_progress=dict(in_progress),
            queue_occupied=queue_occupied,
            free_slots=free_slots,
            oasis_seed_owned=oasis_owned,
            plan=plan,
            visited_buildings=(SEED_FACTORY_OFFICIAL_NAME,),
            action_evidences=tuple(action_evidences),
        )
        raw_decision = produce_if_no_farm_work_fn(pre_scan)
        decision = (
            await raw_decision if inspect.isawaitable(raw_decision) else raw_decision
        )
        if bool(decision):
            should_produce_now = True
            produced_in_place = True

    if should_produce_now and free_slots > 0:
        working_stock = extract_free_working_stock(ctx)
        if oasis_owned is not None:
            sync_live_free_working_stock(ctx, "绿洲原种", oasis_owned, working_stock)
        working_in_progress = dict(ctx.ledger.in_progress) if ctx.ledger is not None else {}
        cur_selected_item: str | None = scan.get("last_selected_item")
        cur_plan = plan
        # 最多 2 轮：若首轮含永久/观测秒产种子（如小麦种子/玉米种子）不占槽瞬成后仍有空槽，再补排一次填满余槽
        for _round_idx in range(2):
            if free_slots <= 0 or not cur_plan.entries:
                break
            exec_res = execute_seed_factory_three_tier_plan(
                ctx,
                plan=cur_plan,
                free_slots=free_slots,
                working_stock=working_stock,
                working_in_progress=working_in_progress,
                action_evidences=action_evidences,
                allow_idle=True,
                initial_selected_item=cur_selected_item,
            )
            cur_selected_item = exec_res.last_selected_item
            round_queued = dict(exec_res.queued_total)
            round_instant: dict[str, int] = {}
            for src_map in (
                exec_res.instant_mandatory_crafted,
                exec_res.instant_idle_crafted,
            ):
                for s_item, qty in src_map.items():
                    if qty > 0:
                        round_instant[s_item] = round_instant.get(s_item, 0) + qty
            for s_item, qty in round_queued.items():
                queued[s_item] = queued.get(s_item, 0) + qty
                in_progress[s_item] = in_progress.get(s_item, 0) + qty
            for s_item, qty in round_instant.items():
                instant_crafted[s_item] = instant_crafted.get(s_item, 0) + qty
                seed_stock[s_item] = seed_stock.get(s_item, 0) + qty
            free_slots = exec_res.free_slots_after
            no_change_limit_hit = exec_res.no_change_limit_hit
            if (round_queued or round_instant) and ctx.ledger is not None:
                ctx.ledger.record_stock_delta(
                    round_instant,
                    in_progress_deltas=round_queued if round_queued else None,
                )
            if (
                not round_instant
                or free_slots <= 0
                or no_change_limit_hit
                or exec_res.queue_full_hit
                or exec_res.preempted
                or ctx.should_preempt()
            ):
                break
            cur_plan = _build_three_tier_plan(
                ctx,
                seed_stock=seed_stock,
                seed_in_production=in_progress,
                unlocked_seeds=unlocked_seeds,
                stock_cap=stock_cap,
                farm_seed_demands=farm_seed_demands,
                factory_seed_gaps=factory_seed_gaps,
                full_crops=full_crops,
            )
            plan = cur_plan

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
        instant_crafted=instant_crafted,
        produced_in_place=produced_in_place,
        no_change_limit_hit=no_change_limit_hit,
        visited_buildings=(SEED_FACTORY_OFFICIAL_NAME,),
        action_evidences=tuple(action_evidences),
    )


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
