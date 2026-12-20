"""消费玩法模块（ADR-0027 / Spec #202）公共辅助原语。

职责：
- 统一解析 `basic.reconnectInterval` 消费重检冷却（1–999 分钟钳位，默认 5 分钟）；
- 基于 `ModuleDemandTable` 活跃视图计算严格更高优先级的按表礼让禁耗品集合；
- 封装消费模块单向写表（`set_consumer_demands`）与清行（`clear_consumer_demands`）原语；
- 提供无预留扣减的实机物理消耗同步原语（`record_consumer_stock_spent`）；
- 共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，并在此重导出。
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.demand_table import (
    ModuleDemandTable,
    compute_higher_priority_forbidden_items,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    frame_mad,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
    sync_daily_ledger_to_ctx,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG

SHORTAGE_MODAL_CLOSE_EXPECTED_PT: tuple[float, float] = SHORTAGE_MODAL_CLOSE_X_PT
click_point = safe_click

DEFAULT_DEMAND_RECHECK_COOLDOWN_MS: int = 300_000
MIN_DEMAND_RECHECK_COOLDOWN_MS: int = 60_000
MAX_DEMAND_RECHECK_COOLDOWN_MS: int = 59_940_000


def resolve_demand_recheck_cooldown_ms(
    desired_config: Mapping[str, Any] | None,
) -> int:
    """读取 `desired_config["basic"]["reconnectInterval"]`（毫秒）并钳位到 1–999 分钟。

    - 默认值：`300_000` ms（5 分钟）；
    - 合法正数值范围钳位：`[60_000, 59_940_000]` ms（1–999 分钟）；
    - 缺失、布尔、非数值、`<= 0` 或非有限值均安全回退 `300_000` ms。
    """
    if not isinstance(desired_config, Mapping):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    basic = desired_config.get("basic")
    if not isinstance(basic, Mapping):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    raw_ms = basic.get("reconnectInterval")
    if raw_ms is None or isinstance(raw_ms, bool):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    try:
        numeric = float(raw_ms)
    except (TypeError, ValueError):
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    if not math.isfinite(numeric) or numeric <= 0.0:
        return DEFAULT_DEMAND_RECHECK_COOLDOWN_MS
    ms_int = int(round(numeric))
    return max(MIN_DEMAND_RECHECK_COOLDOWN_MS, min(MAX_DEMAND_RECHECK_COOLDOWN_MS, ms_int))


def resolve_demand_table(
    ctx: TaskExecutionContext | CycleContext,
) -> ModuleDemandTable | None:
    """解析当前会话的纯被动模块需求表（优先 `ctx.demand_table`，回退 `ctx.ledger.demand_table`）。"""
    table = getattr(ctx, "demand_table", None)
    if isinstance(table, ModuleDemandTable):
        return table
    if table is not None:
        return table
    ledger = getattr(ctx, "ledger", None)
    if ledger is not None:
        return getattr(ledger, "demand_table", None)
    return None


def _resolve_consumer_demand_priority(
    ctx: TaskExecutionContext | CycleContext,
) -> tuple[str, ...] | None:
    proj = getattr(ctx, "projection", None)
    if proj is not None:
        fac_pri = getattr(getattr(proj, "factory", None), "active_demand_priority", None)
        if fac_pri:
            return tuple(fac_pri)
        farm_pri = getattr(getattr(proj, "farm", None), "active_demand_priority", None)
        if farm_pri:
            return tuple(farm_pri)
    desired = getattr(ctx, "desired_config", None)
    if isinstance(desired, Mapping):
        island = desired.get("island")
        if isinstance(island, Mapping):
            for sub_key in ("factory", "farm"):
                sub = island.get(sub_key)
                if isinstance(sub, Mapping):
                    raw_pri = sub.get("demandPriority")
                    if isinstance(raw_pri, (list, tuple)) and raw_pri:
                        cleaned = tuple(str(x).strip() for x in raw_pri if str(x).strip())
                        if cleaned:
                            return cleaned
    return None


def compute_consumer_forbidden_items(
    ctx: TaskExecutionContext | CycleContext,
    *,
    demand_source: str,
    source_id: str | None = None,
) -> frozenset[str]:
    """基于 `ModuleDemandTable` 活跃视图返回严格高于 `demand_source` 优先级的按表礼让禁耗品集合。

    规则：
    - 仅纳入严格高于调用方在 `demandPriority` 顺位中的有效需求行（自动排除禁用、暂停、降级行）；
    - 递归展开为目标物品自身 + 上游制作材料（含选种厂作物种子）+ 上游农作物；
    - 严格排除 7 类基础原料与受限原种。
    """
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return frozenset()
    proj = getattr(ctx, "projection", None)
    degradation = getattr(ctx, "degradation", None)
    demand_priority = _resolve_consumer_demand_priority(ctx)
    active_rows = demand_table.active_rows(
        demand_priority=demand_priority,
        projection=proj,
        degradation=degradation,
    )
    if not active_rows:
        return frozenset()
    caller_rank = demand_table.rank_for_source(
        demand_source,
        demand_priority=demand_priority,
        projection=proj,
    )
    recipes = getattr(ctx, "recipes", None) or DEFAULT_RECIPE_CATALOG
    return compute_higher_priority_forbidden_items(
        active_rows,
        caller_rank,
        caller_source_id=source_id,
        recipes=recipes,
    )


def set_consumer_demands(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    demands: Mapping[str, int],
    *,
    demand_source: str,
    module_id: str | None = None,
) -> bool:
    """向 `ModuleDemandTable` 覆盖登记指定消费任务的完整总需量（为空时自动清行）。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return False
    return demand_table.set_demands(
        task_id,
        demands,
        demand_source=demand_source,
        module_id=module_id,
    )


def clear_consumer_demands(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
) -> bool:
    """从 `ModuleDemandTable` 清除指定消费任务的需求行。"""
    demand_table = resolve_demand_table(ctx)
    if demand_table is None:
        return False
    return demand_table.clear_source(task_id)


def record_consumer_stock_spent(
    ctx: TaskExecutionContext | CycleContext,
    demand_source: str,
    item: str,
    qty: int,
) -> int:
    """记录消费任务实际已交付的物理库存消耗（无预留/无自由库存扣减，仅同步实机库存与消费审计槽）。"""
    clean_item = str(item or "").strip()
    need = max(0, int(qty))
    if not clean_item or need <= 0:
        return 0
    if ctx.ledger is not None:
        ctx.ledger.record_stock_delta({clean_item: -need})
    consumed_by_src = ctx.get_output("_consumed_inventory_by_source")
    if not isinstance(consumed_by_src, dict):
        consumed_by_src = {}
        ctx.set_output("_consumed_inventory_by_source", consumed_by_src)
    src_map = consumed_by_src.setdefault(demand_source, {})
    src_map[clean_item] = src_map.get(clean_item, 0) + need
    return need


def available_stock_for_task(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    demand_source: str,
    item: str,
    *,
    stock_threshold: int = 0,
) -> int:
    """计算指定消费任务可支配的实机库存（过渡期保留供旧账本测试使用，将于 #207 随旧账本退役）。"""
    clean_item = str(item or "").strip()
    if not clean_item:
        return 0
    ledger = ctx.ledger
    if ledger is None:
        return 0

    total_stock = max(0, int(ledger.stock.get(clean_item, 0)))
    plan = ledger.gap_plan
    locked_by_others = 0
    if plan is not None and ctx.projection is not None:
        active_dp = ctx.projection.factory.active_demand_priority
        my_ds_rank = active_dp.index(demand_source) if demand_source in active_dp else 10_000
        reg = ledger.registry
        for other_tid, rmap in plan.reservations_by_source.items():
            if other_tid == task_id:
                continue
            res_qty = max(0, int(rmap.get(clean_item, 0)))
            if res_qty <= 0:
                continue
            other_ds = ""
            if reg is not None:
                tdesc = reg.get_task(other_tid)
                if tdesc is not None and tdesc.demand_source:
                    other_ds = tdesc.demand_source
            other_rank = active_dp.index(other_ds) if other_ds in active_dp else 10_000
            if other_rank <= my_ds_rank:
                locked_by_others += res_qty

    return max(0, total_stock - locked_by_others - max(0, int(stock_threshold)))


def consume_task_stock(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    demand_source: str,
    item: str,
    qty: int,
    *,
    stock_threshold: int = 0,
) -> int:
    """消费任务实际交付扣减库存（过渡期保留供旧账本测试使用，将于 #207 随旧账本退役）。"""
    clean_item = str(item or "").strip()
    need = max(0, int(qty))
    if not clean_item or need <= 0:
        return 0
    if ctx.ledger is None:
        return 0

    avail = available_stock_for_task(
        ctx, task_id, demand_source, clean_item, stock_threshold=stock_threshold
    )
    consumed = min(avail, need)
    if consumed > 0:
        ctx.ledger.record_stock_delta({clean_item: -consumed})
        consumed_by_src = ctx.get_output("_consumed_inventory_by_source")
        if not isinstance(consumed_by_src, dict):
            consumed_by_src = {}
            ctx.set_output("_consumed_inventory_by_source", consumed_by_src)
        src_map = consumed_by_src.setdefault(demand_source, {})
        src_map[clean_item] = src_map.get(clean_item, 0) + consumed
    return consumed


__all__ = [
    "DEFAULT_DEMAND_RECHECK_COOLDOWN_MS",
    "MAX_DEMAND_RECHECK_COOLDOWN_MS",
    "MIN_DEMAND_RECHECK_COOLDOWN_MS",
    "RED_BACK_PT",
    "SHORTAGE_MODAL_CLOSE_EXPECTED_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "available_stock_for_task",
    "capture_frame",
    "clear_consumer_demands",
    "click_point",
    "click_verified_modal_control",
    "compute_consumer_forbidden_items",
    "consume_task_stock",
    "dismiss_shortage_modal_if_present",
    "frame_mad",
    "is_clean_hud_frame",
    "match_ui_anchor",
    "ocr_roi",
    "post_click_settle_s",
    "raise_if_interrupted",
    "record_consumer_stock_spent",
    "require_ports",
    "resolve_demand_recheck_cooldown_ms",
    "resolve_demand_table",
    "safe_click",
    "set_consumer_demands",
    "sleep_interruptible",
    "sync_daily_ledger_to_ctx",
]
