"""农田模块需求表读取与缺种写表纯逻辑 helper（从 `island.farm` 拆包解耦，ADR-0017 / ADR-0027）。

职责边界：
- 零截屏、零点击、零视觉依赖；仅操作物理库存快照与纯被动 `ModuleDemandTable`；
- 统一通过 `core.demand_table.resolve_active_demand_rows` 读表（自动透传暂停任务与降级过滤），
  排除农田自身 `farm` 行防止自指，按 `demandPriority` 合并直接农作物需求与成品多级配方上游农作物需求；
- 缺作物种子时将所需总需量覆盖写入 `ModuleDemandTable` 独立 `farm` 行，满足或无空地时自动清行。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.demand_table import (
    FARM_DEMAND_SOURCE,
    compute_priority_deducted_demands,
    resolve_active_demand_rows,
    resolve_demand_table,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    CropNetGap,
    strip_seed_suffix,
)
from backend.engine.scheduling_projector import SchedulingProjection


def _legacy_ctx(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if isinstance(ctx, CycleContext):
        return ctx
    getter = getattr(ctx, "as_legacy_cycle_context", None)
    if callable(getter):
        return getter()
    return None


def extract_physical_stock_farm(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    """提取当前已知物理总库存快照（ADR-0027 统一物理总库存口径）。"""
    if ctx.ledger is not None and getattr(ctx.ledger, "stock", None):
        return {
            str(k): max(0, int(v))
            for k, v in ctx.ledger.stock.items()
            if str(k).strip()
        }
    legacy = _legacy_ctx(ctx)
    if legacy is not None and legacy.ledger is not None and getattr(legacy.ledger, "stock", None):
        return {
            str(k): max(0, int(v))
            for k, v in legacy.ledger.stock.items()
            if str(k).strip()
        }
    return {}


def compute_farm_crop_demands_from_table(
    ctx: TaskExecutionContext | CycleContext,
    projection: SchedulingProjection,
    *,
    crop_stock: Mapping[str, int],
    growing_yield: Mapping[str, int],
    yield_per_plot: int,
    released_in_progress_deltas: Mapping[str, int] | None = None,
) -> tuple[dict[str, CropNetGap], dict[str, int]]:
    """直接消费 `ModuleDemandTable`，按 `demandPriority` 合并直接农作物需求与成品多级配方展开的上游农作物需求。"""
    demand_priority = (
        projection.farm.active_demand_priority
        or projection.factory.active_demand_priority
    )
    active_rows = resolve_active_demand_rows(
        ctx,
        demand_priority=demand_priority,
        projection=projection,
    )
    # 排除农田自身写入的 `farm` 种子需求行，防止自指
    external_rows = tuple(
        row for row in active_rows if row.demand_source != FARM_DEMAND_SOURCE
    )
    if not external_rows:
        return {}, {}

    combined_stock = extract_physical_stock_farm(ctx)
    for raw_k, raw_v in crop_stock.items():
        clean_k = str(raw_k or "").strip()
        if clean_k:
            combined_stock[clean_k] = max(0, int(raw_v))

    combined_in_progress: dict[str, int] = {}
    ledger = getattr(ctx, "ledger", None)
    if ledger is not None and getattr(ledger, "in_progress", None):
        for raw_k, raw_v in ledger.in_progress.items():
            clean_k = str(raw_k or "").strip()
            if clean_k:
                combined_in_progress[clean_k] = max(0, int(raw_v))

    released_map = released_in_progress_deltas or {}
    for crop_name in CANONICAL_CROP_ORDER:
        ledger_raw = combined_in_progress.get(crop_name, 0)
        ledger_adj = max(0, ledger_raw + int(released_map.get(crop_name, 0)))
        obs_growing = max(0, int(growing_yield.get(crop_name, 0)))
        eff_growing = max(ledger_adj, obs_growing)
        if eff_growing > 0:
            combined_in_progress[crop_name] = eff_growing
        else:
            combined_in_progress.pop(crop_name, None)

    plan = compute_priority_deducted_demands(
        external_rows,
        stock=combined_stock,
        in_progress=combined_in_progress,
        expand_recipes=True,
        expand_crop_to_seed=False,
        crop_yield_per_plot=yield_per_plot,
    )
    rigid_gaps: dict[str, CropNetGap] = {}
    for crop_name, net_qty in plan.crop_net_demands.items():
        plots = int(plan.crop_plots_needed.get(crop_name, 0))
        if int(net_qty) > 0 and plots > 0:
            rigid_gaps[crop_name] = CropNetGap(
                crop=crop_name,
                seed_item=f"{crop_name}种子",
                net_gap=int(net_qty),
                plots_needed=plots,
            )
    item_rank = {str(k): int(v) for k, v in plan.item_best_priority_rank.items()}
    return rigid_gaps, item_rank


def sync_farm_seed_demands_to_table(
    ctx: TaskExecutionContext | CycleContext,
    *,
    task_id: str,
    missing_seeds: Mapping[str, int],
    remaining_empty: int,
    use_seed_factory_on_shortage: bool,
    full_crops: Collection[str] = (),
    out_of_seed_items: Collection[str] = (),
) -> dict[str, int]:
    """将农田缺种所需的作物种子总需量覆盖写入 `ModuleDemandTable` 独立 `farm` 行，满足或无空地时自动清空。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return {}
    if remaining_empty <= 0 or not use_seed_factory_on_shortage or not missing_seeds:
        demand_table.clear_source(task_id)
        return {}

    full_set = {str(c).strip() for c in full_crops if str(c).strip()}
    empty_seed_set = {str(s).strip() for s in out_of_seed_items if str(s).strip()}
    physical_stock = extract_physical_stock_farm(ctx)

    seed_totals: dict[str, int] = {}
    for raw_seed, raw_short in missing_seeds.items():
        seed_item = str(raw_seed or "").strip()
        short_qty = min(max(0, int(raw_short)), max(0, int(remaining_empty)))
        if not seed_item or short_qty <= 0:
            continue
        crop_name = strip_seed_suffix(seed_item)
        if crop_name in full_set:
            continue
        cur_owned = (
            0
            if seed_item in empty_seed_set
            else max(0, int(physical_stock.get(seed_item, 0)))
        )
        seed_totals[seed_item] = cur_owned + short_qty

    if seed_totals:
        demand_table.set_demands(
            task_id,
            seed_totals,
            demand_source=FARM_DEMAND_SOURCE,
            module_id="island.farm",
        )
    else:
        demand_table.clear_source(task_id)
    return seed_totals


__all__ = [
    "compute_farm_crop_demands_from_table",
    "extract_physical_stock_farm",
    "sync_farm_seed_demands_to_table",
]
