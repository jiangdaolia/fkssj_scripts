"""需求履约与轻量回溯模块（Ticket #51）领域专属库存对齐与扣减辅助。

共享视觉捕获、安全点击与模态关闭原语统一收敛于 `_vision_helpers.py`，本模块仅保留需求履约与
阶段 5 回溯专属库存账本辅助，并原样重导出共享符号以保持调用方 100% 向后兼容。
"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)

SHORTAGE_MODAL_CLOSE_EXPECTED_PT: tuple[float, float] = SHORTAGE_MODAL_CLOSE_X_PT
click_point = safe_click

_POST_S2_BASELINE_KEY = "_fulfillment_post_s2_baseline"
_BACKTRACK_SYNCED_KEY = "_inventory_synced"


def snapshot_post_stage2_inventory(ctx: CycleContext) -> None:
    """记录阶段 2 消费履约模块更新后的库存/自由库存/预留基线，供阶段 5 回溯对齐。"""
    ctx.set_module_output(
        _POST_S2_BASELINE_KEY,
        {
            "stock": dict(ctx.stock),
            "free": dict(ctx.free_inventory),
            "reserved": dict(ctx.reserved_inventory),
        },
    )


def sync_backtrack_inventory_once(ctx: CycleContext) -> None:
    """在阶段 5（BACKTRACK）首次进入时将 ctx.stock、ctx.free_inventory 与 ctx.reserved_inventory 对齐。"""
    if ctx.backtrack_results.get(_BACKTRACK_SYNCED_KEY):
        return

    total_res: dict[str, int] = {}
    for rmap in ctx.reservations_by_source.values():
        for k, v in rmap.items():
            qty = max(0, int(v))
            if qty > 0:
                total_res[str(k)] = total_res.get(str(k), 0) + qty
    ctx.reserved_inventory = dict(total_res)

    all_items = (
        set(ctx.stock.keys())
        | set(ctx.free_inventory.keys())
        | set(total_res.keys())
        | set(ctx.instant_crafted_totals.keys())
    )
    baseline = ctx.get_module_output(_POST_S2_BASELINE_KEY)

    if isinstance(baseline, dict):
        s2_stock: dict[str, int] = dict(baseline.get("stock") or {})
        s2_free: dict[str, int] = dict(baseline.get("free") or {})
        if ctx.free_inventory != s2_free:
            for item in all_items:
                free_val = max(0, int(ctx.free_inventory.get(item, 0)))
                ctx.free_inventory[item] = free_val
                ctx.stock[item] = free_val + total_res.get(item, 0)
        elif ctx.stock != s2_stock:
            reserved_keys = [k for k, v in total_res.items() if v > 0]
            dropped_reservations_from_stock = bool(reserved_keys) and (
                any(int(ctx.stock.get(k, 0)) < total_res[k] for k in reserved_keys)
                or all(
                    int(ctx.stock.get(k, 0))
                    <= s2_free.get(k, 0) + max(0, int(ctx.instant_crafted_totals.get(k, 0)))
                    < s2_stock.get(k, 0) + max(0, int(ctx.instant_crafted_totals.get(k, 0)))
                    for k in reserved_keys
                )
            )
            if dropped_reservations_from_stock:
                for item in all_items:
                    free_val = max(0, int(ctx.stock.get(item, 0)))
                    ctx.free_inventory[item] = free_val
                    ctx.stock[item] = free_val + total_res.get(item, 0)
            else:
                for item in all_items:
                    stock_val = max(0, int(ctx.stock.get(item, 0)))
                    ctx.stock[item] = stock_val
                    ctx.free_inventory[item] = max(0, stock_val - total_res.get(item, 0))
    else:
        if ctx.free_inventory:
            for item in all_items:
                free_val = max(0, int(ctx.free_inventory.get(item, 0)))
                ctx.free_inventory[item] = free_val
                ctx.stock[item] = free_val + total_res.get(item, 0)
        else:
            dropped = any(
                int(ctx.stock.get(k, 0)) < v for k, v in total_res.items() if v > 0
            )
            if dropped:
                for item in all_items:
                    free_val = max(0, int(ctx.stock.get(item, 0)))
                    ctx.free_inventory[item] = free_val
                    ctx.stock[item] = free_val + total_res.get(item, 0)
            else:
                for item in all_items:
                    stock_val = max(0, int(ctx.stock.get(item, 0)))
                    ctx.stock[item] = stock_val
                    ctx.free_inventory[item] = max(0, stock_val - total_res.get(item, 0))

    ctx.backtrack_results[_BACKTRACK_SYNCED_KEY] = True


def consume_backtrack_inventory(
    ctx: CycleContext,
    source: str,
    item: str,
    qty: int,
) -> None:
    """阶段 5 回溯交单扣减库存：优先消耗该需求源自身在阶段 2 锁定的预留，不足部分扣减自由库存。"""
    need = max(0, int(qty))
    if not item or need <= 0:
        return
    src_res = ctx.reservations_by_source.setdefault(source, {})
    avail_res = max(0, int(src_res.get(item, 0)))
    use_res = min(avail_res, need)
    if use_res > 0:
        new_res = avail_res - use_res
        if new_res > 0:
            src_res[item] = new_res
        else:
            src_res.pop(item, None)
        ctx.reserved_inventory[item] = max(0, int(ctx.reserved_inventory.get(item, 0)) - use_res)
        if ctx.reserved_inventory[item] == 0:
            ctx.reserved_inventory.pop(item, None)

    rem = need - use_res
    if rem > 0:
        ctx.free_inventory[item] = max(0, int(ctx.free_inventory.get(item, 0)) - rem)
    ctx.stock[item] = max(0, int(ctx.stock.get(item, 0)) - need)

    consumed_map = ctx.consumed_inventory_by_source.setdefault(source, {})
    consumed_map[item] = consumed_map.get(item, 0) + need


__all__ = [
    "RED_BACK_PT",
    "SHORTAGE_MODAL_CLOSE_EXPECTED_PT",
    "SHORTAGE_MODAL_CLOSE_X_PT",
    "capture_frame",
    "click_point",
    "click_verified_modal_control",
    "consume_backtrack_inventory",
    "dismiss_shortage_modal_if_present",
    "ocr_roi",
    "raise_if_interrupted",
    "require_ports",
    "safe_click",
    "sleep_interruptible",
    "snapshot_post_stage2_inventory",
    "sync_backtrack_inventory_once",
]
