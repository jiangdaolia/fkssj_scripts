"""家园工坊强上下文交互封装与 Layer A 硬禁区守卫（ADR-0013 / ADR-0028，Issue #215）。

本模块作为 `#215`、`#218` 与 `#219` 共享的工坊安全边界：
- 所有处于家园工坊上下文内的棋盘/入口/弹窗合法操作统一经 `homeland_context_click` /
  `homeland_context_drag` 下发，强制走 `OpenCVVisionPipeline` 签发的 `homeland_workshop` 强上下文证明；
- 若目标点落入任何工坊专属 Layer A 硬禁区（底部卖出/删除、顶栏钻石、VIP 自动合成、商店钻石区、
  购买体力 100 钻与 3 元现金礼包、仓库 500 钻扩格、钻石泡泡），直接抛出 `ForbiddenClickError` 永不放行；
- 离开工坊时调用 `clear_homeland_hazards` 清理工坊专属 Layer A 公告板条目。
"""

from __future__ import annotations

from collections.abc import Sequence

from backend.engine.core.context import CycleContext
from backend.engine.modules.island._vision_helpers import (
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    sleep_interruptible,
)
from backend.vision.homeland_safety import (
    HOMELAND_BOARD_SCAN_ROI,
    HOMELAND_BOTTOM_SELL_DELETE_RECT,
    HOMELAND_MODAL_TITLE_ROI,
    HOMELAND_SHELTER_ANCHOR_ROI,
    HOMELAND_SHOP_DAILY_DIAMOND_RECT,
    HOMELAND_SHOP_HOT_SALE_RECT,
    HOMELAND_STAMINA_CASH_PACK_RECT,
    HOMELAND_STAMINA_DIAMOND_ROW_RECT,
    HOMELAND_TOP_DIAMOND_RECT,
    HOMELAND_VIP_AUTO_MERGE_RECT,
    HOMELAND_WAREHOUSE_ANCHOR_ROI,
    HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT,
    HomelandModalKind,
    HomelandWorkshopVerification,
)
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import CapturedFrame, ForbiddenClickError

ALL_HOMELAND_MODAL_KINDS: tuple[HomelandModalKind, ...] = (
    "shop",
    "buy_stamina",
    "warehouse",
    "order_tree",
    "help_info",
    "unknown_modal",
)


def verify_workshop_frame(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    allow_modal_kinds: Sequence[HomelandModalKind] = (),
    extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
) -> HomelandWorkshopVerification:
    """在当前帧执行工坊双锚点正交验真并同步刷新 `LayerAHazardBoard`。"""
    ports = require_ports(ctx)
    verifier = getattr(ports.vision, "verify_homeland_workshop", None)
    if not callable(verifier):
        return HomelandWorkshopVerification(
            verified=False,
            frame_id=frame.frame_id,
            reasons=("vision_missing_homeland_verifier",),
        )
    return verifier(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        allow_modal_kinds=allow_modal_kinds,
        extra_diamond_bubbles=extra_diamond_bubbles,
    )


def clear_homeland_hazards(ctx: CycleContext, *, frame_id: str = "homeland_exit") -> None:
    """离开工坊回基地主界面后清空工坊专属 Layer A 公告板禁区。"""
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return
    cleaner = getattr(ports.vision, "clear_homeland_layer_a_hazards", None)
    if callable(cleaner):
        cleaner(frame_id=frame_id)


def _check_live_layer_a_hit(
    ctx: CycleContext,
    x: float,
    y: float,
    *,
    label: str,
) -> None:
    ports = require_ports(ctx)
    driver = ports.input_driver
    board = getattr(driver, "hazard_board", None)
    if board is None:
        board = getattr(ports.vision, "hazard_board", None)
    if board is None:
        return
    hit = board.check(x, y)
    if hit is not None:
        raise ForbiddenClickError(
            zone_name=hit.zone_name,
            x=x,
            y=y,
            original_x=x,
            original_y=y,
            stage="pre_jitter",
            label=label,
        )


def homeland_context_click(
    ctx: CycleContext,
    frame: CapturedFrame,
    x: float,
    y: float,
    *,
    label: str,
    allow_modal_kinds: Sequence[HomelandModalKind] = (),
    extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
    action_word: str = "",
) -> bool:
    """凭当前实时帧签发的 `homeland_workshop` 强上下文证明执行安全点击。

    - 若坐标落入工坊 Layer A 硬禁区，立即抛出 `ForbiddenClickError`；
    - 若当前帧未通过工坊正交验真（如意外离场），返回 `False` 且不发出任何点击。
    """
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    issuer = getattr(ports.vision, "issue_homeland_workshop_click_proof", None)
    if not callable(issuer):
        return False
    proof = issuer(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        target=(float(x), float(y)),
        allow_modal_kinds=allow_modal_kinds,
        extra_diamond_bubbles=extra_diamond_bubbles,
        action_word=action_word,
    )
    if proof is None:
        _check_live_layer_a_hit(ctx, float(x), float(y), label=label)
        return False

    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.click_with_context_proof(
            proof,
            x=float(x),
            y=float(y),
            safe_radius_px=safe_radius_px,
            label=label,
        )
    else:
        clicker = getattr(driver, "click_with_context_proof", None)
        if not callable(clicker):
            return False
        clicker(
            proof,
            x=float(x),
            y=float(y),
            safe_radius_px=safe_radius_px,
            label=label,
        )

    wait_s = post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    sleep_interruptible(ctx, wait_s)
    return True


def homeland_context_drag(
    ctx: CycleContext,
    frame: CapturedFrame,
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    *,
    label: str,
    extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
    duration_s: float | None = None,
    steps: int | None = None,
    settle_s: float | None = None,
    action_word: str = "drag_merge",
) -> bool:
    """凭当前实时帧签发的 `homeland_workshop` 强上下文证明执行安全拖拽合并。

    - 若起终点任一端落入工坊 Layer A 硬禁区，立即抛出 `ForbiddenClickError`；
    - 若当前帧未通过干净工坊正交验真，返回 `False` 且不发出任何拖拽。
    """
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    issuer = getattr(ports.vision, "issue_homeland_workshop_drag_proof", None)
    if not callable(issuer):
        return False
    proof = issuer(
        frame.frame_bgr,
        frame_id=frame.frame_id,
        start=(float(start_x), float(start_y)),
        end=(float(end_x), float(end_y)),
        extra_diamond_bubbles=extra_diamond_bubbles,
        action_word=action_word,
    )
    if proof is None:
        _check_live_layer_a_hit(ctx, float(start_x), float(start_y), label=f"{label}:start")
        _check_live_layer_a_hit(ctx, float(end_x), float(end_y), label=f"{label}:end")
        return False

    driver = ports.input_driver
    if isinstance(driver, HumanizedInputDriver):
        driver.drag_with_context_proof(
            proof,
            start_x=float(start_x),
            start_y=float(start_y),
            end_x=float(end_x),
            end_y=float(end_y),
            duration_s=duration_s,
            steps=steps,
            label=label,
        )
    else:
        dragger = getattr(driver, "drag_with_context_proof", None)
        if not callable(dragger):
            return False
        dragger(
            proof,
            start_x=float(start_x),
            start_y=float(start_y),
            end_x=float(end_x),
            end_y=float(end_y),
            duration_s=duration_s,
            steps=steps,
            label=label,
        )

    wait_s = post_click_settle_s(ctx) if settle_s is None else max(0.0, float(settle_s))
    sleep_interruptible(ctx, wait_s)
    return True


__all__ = [
    "ALL_HOMELAND_MODAL_KINDS",
    "HOMELAND_BOARD_SCAN_ROI",
    "HOMELAND_BOTTOM_SELL_DELETE_RECT",
    "HOMELAND_MODAL_TITLE_ROI",
    "HOMELAND_SHELTER_ANCHOR_ROI",
    "HOMELAND_SHOP_DAILY_DIAMOND_RECT",
    "HOMELAND_SHOP_HOT_SALE_RECT",
    "HOMELAND_STAMINA_CASH_PACK_RECT",
    "HOMELAND_STAMINA_DIAMOND_ROW_RECT",
    "HOMELAND_TOP_DIAMOND_RECT",
    "HOMELAND_VIP_AUTO_MERGE_RECT",
    "HOMELAND_WAREHOUSE_ANCHOR_ROI",
    "HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT",
    "HomelandModalKind",
    "HomelandWorkshopVerification",
    "clear_homeland_hazards",
    "homeland_context_click",
    "homeland_context_drag",
    "verify_workshop_frame",
]
