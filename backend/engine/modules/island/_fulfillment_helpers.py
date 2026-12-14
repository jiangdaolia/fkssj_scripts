"""需求履约与轻量回溯模块共享视觉/输入安全操作辅助（Ticket #51 专属前缀，零 PyObjC 依赖）。"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)

RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
SHORTAGE_MODAL_CLOSE_EXPECTED_PT: tuple[float, float] = (782.0, 425.0)


def require_ports(ctx: CycleContext) -> PlatformPorts:
    if ctx.ports is None:
        raise RuntimeError("CycleContext.ports 未注入，无法执行实机/离线视觉操作")
    return ctx.ports


def raise_if_interrupted(ctx: CycleContext) -> None:
    if ctx.safety is None:
        return
    reason = ctx.safety.check_interrupt()
    if reason is not None:
        raise OperationInterruptedError(reason, signal_kind=reason)


def sleep_interruptible(ctx: CycleContext, duration_s: float) -> None:
    if duration_s <= 0.0:
        raise_if_interrupted(ctx)
        return
    ports = require_ports(ctx)
    check_fn = ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    ports.clock.sleep_interruptible(
        duration_s,
        interrupt_check=check_fn,
        slice_s=0.05,
    )


def click_point(
    ctx: CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
    sleep_interruptible(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)


def click_verified_modal_control(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    """基于当前实时帧签发不可伪造的 VerifiedAnchorProof 后再点击覆盖右侧商城列的合法模态/面板控件。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    issuer = getattr(ports.vision, "issue_modal_control_proof", None)
    if not callable(issuer):
        return False
    proof = issuer(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
    )
    if proof is None:
        return False
    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.click_verified_anchor(
            proof,
            safe_radius_px=safe_radius_px,
            label=label,
        )
    else:
        record_verified = getattr(driver, "record_verified_click", None)
        if callable(record_verified):
            record_verified(proof.x, proof.y, proof=proof, label=label)
        else:
            driver.click(
                proof.x,
                proof.y,
                safe_radius_px=safe_radius_px,
                label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
            )
    sleep_interruptible(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)
    return True


def capture_frame(ctx: CycleContext) -> CapturedFrame:
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    return ports.window.capture_frame()


def ocr_roi(
    ctx: CycleContext,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
) -> list[OcrLine]:
    ports = require_ports(ctx)
    try:
        return ports.vision.ocr_roi(
            frame.frame_bgr,
            roi,
            frame_id=frame.frame_id,
            roi_name=roi_name,
        )
    except RuntimeError:
        return []


def dismiss_shortage_modal_if_present(ctx: CycleContext, frame: CapturedFrame) -> bool:
    """第三层防误触实时熔断：若检测到「所需产品不足」标题，立即点击右上角安全 ✕ 关闭。"""
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_EXPECTED_PT,
        panel_verified=True,
        label="stage_shortage_modal_close",
        safe_radius_px=4.0,
    )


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

