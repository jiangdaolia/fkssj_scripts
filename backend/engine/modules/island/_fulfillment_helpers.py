"""需求履约模块（ADR-0012）领域专属库存对齐与扣减辅助。

共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，本模块保留扁平调度
需求履约的共享账本库存辅助并重导出共享符号。
"""

from __future__ import annotations

from backend.engine.core.context import CycleContext, TaskExecutionContext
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

SHORTAGE_MODAL_CLOSE_EXPECTED_PT: tuple[float, float] = SHORTAGE_MODAL_CLOSE_X_PT
click_point = safe_click


def available_stock_for_task(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    demand_source: str,
    item: str,
    *,
    stock_threshold: int = 0,
) -> int:
    """计算指定消费任务可支配的实机库存（仅扣除更高优先需求源及同源兄弟任务已锁定的预留，绝不将自身预留当作他源占用）。"""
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
    """消费任务实际交付扣减库存（直接回写 SharedResourceLedger 并记入 outputs 消费审计槽）。"""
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
    "RED_BACK_PT",
    "SHORTAGE_MODAL_CLOSE_EXPECTED_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "available_stock_for_task",
    "capture_frame",
    "click_point",
    "click_verified_modal_control",
    "consume_task_stock",
    "dismiss_shortage_modal_if_present",
    "frame_mad",
    "is_clean_hud_frame",
    "match_ui_anchor",
    "ocr_roi",
    "post_click_settle_s",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "sleep_interruptible",
    "sync_daily_ledger_to_ctx",
]
