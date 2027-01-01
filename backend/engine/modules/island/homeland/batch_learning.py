"""家园工坊批处理未知棋子自学习、工坊订单自学习与订单栏右滑探测（`island.homeland.batch_learning`）。"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.homeland.batch_state import (
    BatchRunState,
    HomelandBatchTimings,
    order_strip_crop,
    order_strip_diff,
)
from backend.engine.modules.island.homeland.safety import (
    ALL_HOMELAND_MODAL_KINDS,
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
    homeland_context_click,
    homeland_context_drag,
    make_ctx_ocr_fn,
)
from backend.engine.modules.island.homeland.solver import Coord, WorkshopSolverConfig
from backend.engine.modules.island.homeland.templates import HomelandIconStore
from backend.engine.modules.island.homeland.vision import (
    ORDER_BAR_SCROLL_LEFT_END_X,
    ORDER_BAR_SCROLL_LEFT_START_X,
    ORDER_BAR_SCROLL_RIGHT_END_X,
    ORDER_BAR_SCROLL_RIGHT_START_X,
    ORDER_BAR_SCROLL_Y,
    BoardCell as VisionBoardCell,
    WorkshopFrameSnapshot,
    WorkshopOrder as VisionWorkshopOrder,
    WorkshopOrderItem,
    cell_center,
    detect_modal,
    detect_ready_order_button,
    learn_order_slot_once,
    learn_unknown_cell_once,
    patch_diff_score,
    recognize_orders,
    rematch_unknown_board_cells,
)
from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
from backend.engine.shared.vision_io import capture_frame, ocr_roi, raise_if_interrupted
from backend.vision.ports import CapturedFrame, ForbiddenClickError, OcrLine


def learn_single_unknown_cell(
    ctx: TaskExecutionContext,
    board_cells: dict[Coord, VisionBoardCell],
    rc: Coord,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    cobweb_cache: HomelandCobwebCache,
    timings: HomelandBatchTimings,
) -> Literal["learned", "bubble", "transient_skip", "unparsed"]:
    """对单个未知棋盘格或未知网状格执行防双击单点学习。

    严格区分当圈跳过（当帧验真未过或满盘防双击）与跨圈剪枝（真实命中 Layer A 泡泡或确认详情为泡泡）。
    """
    frame_holder: list[CapturedFrame] = [state.cur_frame]
    blocked_as_bubble = False
    click_rejected = False

    def _click_cell(r: int, c: int) -> None:
        nonlocal blocked_as_bubble, click_rejected
        cx, cy = cell_center(r, c)
        try:
            ok = homeland_context_click(
                ctx,
                frame_holder[0],
                cx,
                cy,
                label=f"homeland:batch:learn_cell_{r}_{c}",
                safe_radius_px=4.0,
                settle_s=timings.learn_tap_settle_s,
                action_word="查看棋子",
            )
            if not ok:
                # 当帧强上下文验真未过：仅作当圈跳过，绝不误判为泡泡或永久拉黑
                click_rejected = True
        except ForbiddenClickError:
            # 真正命中钻石泡泡等 Layer A 硬禁区：记作时间/钻石泡泡跳过，永不花钻
            blocked_as_bubble = True

    def _capture_after() -> np.ndarray:
        if blocked_as_bubble or click_rejected:
            return frame_holder[0].frame_bgr
        nxt = capture_frame(ctx)
        frame_holder[0] = nxt
        return nxt.frame_bgr

    def _ocr_latest(
        _img: np.ndarray,
        roi: tuple[int, int, int, int],
        roi_name: str = "",
    ) -> list[OcrLine]:
        if blocked_as_bubble or click_rejected:
            return []
        return ocr_roi(ctx, frame_holder[0], roi, roi_name=roi_name)

    res = learn_unknown_cell_once(
        state.cur_frame.frame_bgr,
        board_cells,
        rc,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        last_selected=state.last_selected,
        click_cell_fn=_click_cell,
        capture_frame_fn=_capture_after,
        ocr_roi_fn=_ocr_latest,
    )
    state.cur_frame = frame_holder[0]

    if res.skipped_for_double_tap_safety or click_rejected:
        return "transient_skip"

    state.last_selected = res.last_selected

    if blocked_as_bubble or res.cell.kind == "BUBBLE":
        if rc not in state.bubble_coords:
            state.bubble_coords.add(rc)
            state.bubbles_skipped += 1
        board_cells[rc] = VisionBoardCell(
            row=rc[0],
            col=rc[1],
            kind="BUBBLE",
            name=res.cell.name,
            level=res.cell.level,
            via="bubble_skipped",
        )
        return "bubble"

    if res.persisted_cobweb or res.persisted_icon_path is not None:
        state.unknown_cells_learned += 1
        if (
            res.cell.name
            and res.cell.level > 0
            and res.cell.kind not in ("COBWEB", "BUBBLE", "UNKNOWN")
        ):
            state.learned_cells[rc] = res.cell
        return "learned"
    return "unparsed"


def apply_learned_cells_fallback(
    board: Any,
    state: BatchRunState,
) -> None:
    """复用本轮已通过详情栏确认身份的棋子（含未知格学习与合并失败校真），防止模板混淆与同格无限重学。"""
    if board is None:
        return
    if state.reverified_cells:
        for rc, (verified_cell, verified_sig) in list(state.reverified_cells.items()):
            cur_cell = board.cells.get(rc)
            if cur_cell is None or cur_cell.kind in (
                "EMPTY",
                "WOOD",
                "COBWEB",
                "BUBBLE",
            ):
                state.reverified_cells.pop(rc, None)
                continue
            if (
                verified_sig is not None
                and cur_cell.patch_sig is not None
                and patch_diff_score(verified_sig, cur_cell.patch_sig) >= 12.0
            ):
                state.reverified_cells.pop(rc, None)
                continue
            board.cells[rc] = VisionBoardCell(
                row=rc[0],
                col=rc[1],
                kind=verified_cell.kind,
                name=verified_cell.name,
                level=verified_cell.level,
                has_check=cur_cell.has_check,
                has_lightning=cur_cell.has_lightning or verified_cell.has_lightning,
                match_score=verified_cell.match_score,
                via="reverified_detail_bar",
                patch_sig=cur_cell.patch_sig,
            )
            if rc in board.unknown_coords:
                board.unknown_coords = [c for c in board.unknown_coords if c != rc]
        board.stats.unknown_count = len(board.unknown_coords)

    if not state.learned_cells:
        return
    remaining_unknowns: list[Coord] = []
    for rc in board.unknown_coords:
        cached = state.learned_cells.get(rc)
        cur_cell = board.cells.get(rc)
        if (
            cached is not None
            and cur_cell is not None
            and cur_cell.kind not in ("EMPTY", "WOOD", "COBWEB", "BUBBLE")
            and not cur_cell.name
        ):
            board.cells[rc] = VisionBoardCell(
                row=rc[0],
                col=rc[1],
                kind=cached.kind,
                name=cached.name,
                level=cached.level,
                has_check=cur_cell.has_check,
                has_lightning=cur_cell.has_lightning or cached.has_lightning,
                match_score=cached.match_score,
                via="learned_session_reuse",
                patch_sig=cur_cell.patch_sig,
            )
            continue
        remaining_unknowns.append(rc)
    board.unknown_coords = remaining_unknowns
    board.stats.unknown_count = len(remaining_unknowns)


def unknown_learn_sort_key(
    board_cells: dict[Coord, VisionBoardCell],
    rc: Coord,
) -> tuple[int, int, int]:
    """待学习坐标排序键：非网状未知格优先于未知网状格，同类按行列顺序确定性排序。"""
    cell = board_cells.get(rc)
    is_cobweb = 1 if (cell is not None and cell.kind == "COBWEB") else 0
    return (is_cobweb, rc[0], rc[1])


def is_coord_attempt_skipped(
    rc: Coord,
    cur_sig: np.ndarray | None,
    state: BatchRunState,
) -> bool:
    if rc not in state.learned_unknown_attempted:
        return False
    prev_sig = state.learned_unknown_attempted[rc]
    if (
        prev_sig is not None
        and cur_sig is not None
        and patch_diff_score(prev_sig, cur_sig) >= 12.0
    ):
        # 盘面该坐标视觉内容已发生变化：自动清除旧尝试记录允许重新学习
        state.learned_unknown_attempted.pop(rc, None)
        return False
    return True


def has_learnable_non_cobweb_unknowns(
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
) -> bool:
    """判定盘面是否仍有尚未学习且可继续单点识别的非网状未知棋子。"""
    if snap.board is None:
        return False
    for rc in snap.board.unknown_coords:
        if rc in state.bubble_coords:
            continue
        cell = snap.board.cells.get(rc)
        if cell is None or cell.kind in ("COBWEB", "BUBBLE"):
            continue
        if cell.kind != "UNKNOWN" and cell.name:
            continue
        if not is_coord_attempt_skipped(rc, cell.patch_sig, state):
            return True
    return False


def learn_unknown_cells_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    cobweb_cache: HomelandCobwebCache,
    timings: HomelandBatchTimings,
) -> tuple[bool, int]:
    """对单帧未命中的非网状未知格（优先）与未知网状格执行防双击单点学习，并即时重匹配同款格。

    返回 `(preempted, learned_this_round)`。
    """
    if snap.board is None or not snap.board.unknown_coords:
        return False, 0

    scan_frame_bgr = state.cur_frame.frame_bgr
    ordered_unknowns = sorted(
        snap.board.unknown_coords,
        key=lambda rc: unknown_learn_sort_key(snap.board.cells, rc),
    )

    learned_this_round = 0
    for rc in ordered_unknowns:
        if learned_this_round >= timings.max_unknown_learns_per_round:
            break
        if rc in state.bubble_coords:
            continue
        if rc not in snap.board.unknown_coords:
            continue
        cur_cell = snap.board.cells.get(rc)
        if cur_cell is not None and cur_cell.name and cur_cell.kind not in ("UNKNOWN",):
            continue
        cur_sig = cur_cell.patch_sig if cur_cell is not None else None
        if is_coord_attempt_skipped(rc, cur_sig, state):
            continue
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return True, learned_this_round

        outcome = learn_single_unknown_cell(
            ctx,
            snap.board.cells,
            rc,
            state,
            icon_store=icon_store,
            cobweb_cache=cobweb_cache,
            timings=timings,
        )
        if outcome == "learned":
            learned_this_round += 1
            state.learned_unknown_attempted.pop(rc, None)
            if rc in snap.board.unknown_coords:
                snap.board.unknown_coords.remove(rc)
            learned_cell = snap.board.cells.get(rc)
            if learned_cell is not None and learned_cell.kind != "COBWEB":
                rematched = rematch_unknown_board_cells(
                    scan_frame_bgr,
                    snap.board,
                    icon_store=icon_store,
                )
                for mrc in rematched:
                    state.learned_unknown_attempted.pop(mrc, None)
            snap.board.stats.unknown_count = len(snap.board.unknown_coords)
        elif outcome == "bubble":
            if rc in snap.board.unknown_coords:
                snap.board.unknown_coords.remove(rc)
                snap.board.stats.unknown_count = len(snap.board.unknown_coords)
        elif outcome == "unparsed":
            # 仅真实完成点击与截帧仍无法解析时按当前内容指纹暂记，不阻塞当圈跳过与内容变化后复检
            state.learned_unknown_attempted[rc] = (
                cur_sig.copy() if cur_sig is not None else None
            )

    return False, learned_this_round


def learn_single_order_slot(
    ctx: TaskExecutionContext,
    slot: Any,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    timings: HomelandBatchTimings,
) -> tuple[Any, bool, bool]:
    """单点学习单个未命中订单槽位并关闭合成树弹窗。返回 `(learned_item, opened_modal, open_clicked)`。"""
    frame_holder: list[CapturedFrame] = [state.cur_frame]
    open_clicked = False
    modal_opened = False

    def _click_pt(x: float, y: float) -> None:
        nonlocal open_clicked
        is_close = (x, y) == HOMELAND_MODAL_OUTSIDE_SAFE_PT
        allow_modals = ALL_HOMELAND_MODAL_KINDS if is_close else ()
        ok = homeland_context_click(
            ctx,
            frame_holder[0],
            x,
            y,
            label=f"homeland:batch:learn_order_{slot.tray_index}",
            allow_modal_kinds=allow_modals,
            safe_radius_px=4.0,
            settle_s=timings.learn_tap_settle_s,
            action_word="关闭订单" if is_close else "查看订单",
        )
        if not is_close:
            open_clicked = ok

    def _cap_bgr() -> np.ndarray:
        nonlocal modal_opened
        if not open_clicked:
            return frame_holder[0].frame_bgr
        nxt = capture_frame(ctx)
        frame_holder[0] = nxt
        post_m = detect_modal(nxt.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, nxt))
        if post_m.is_open:
            modal_opened = True
        return nxt.frame_bgr

    def _ocr_latest(
        _img: np.ndarray,
        roi: tuple[int, int, int, int],
        roi_name: str = "",
    ) -> list[OcrLine]:
        if not open_clicked:
            return []
        return ocr_roi(ctx, frame_holder[0], roi, roi_name=roi_name)

    learned = learn_order_slot_once(
        state.cur_frame.frame_bgr,
        slot,
        icon_store=icon_store,
        click_pt_fn=_click_pt,
        capture_frame_fn=_cap_bgr,
        ocr_roi_fn=_ocr_latest,
    )
    if open_clicked:
        state.cur_frame = capture_frame(ctx)
        state.last_selected = None
    return learned, modal_opened, open_clicked


def learn_unmatched_orders_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    timings: HomelandBatchTimings,
    submit_orders: bool = True,
) -> tuple[tuple[VisionWorkshopOrder, ...], bool]:
    """按需单点学习库外未知订单槽位并落盘热覆盖变体。返回 `(updated_orders, preempted)`。"""
    if submit_orders and snap.ready_order_button is not None:
        return snap.orders, False

    updated_orders: list[VisionWorkshopOrder] = []
    for order in snap.orders:
        if not order.unmatched_slots:
            updated_orders.append(order)
            continue
        new_items = list(order.items)
        rem_unmatched = []
        for slot in order.unmatched_slots:
            slot_key = (slot.tray_index, slot.slot_x, slot.slot_y)
            cached_order_item = state.learned_order_slots.get(slot_key)
            if cached_order_item is not None:
                # 本轮已通过点击弹窗学出该订单槽位身份：直接复用，绝不每轮重复点击同一订单图标
                new_items.append(
                    WorkshopOrderItem(
                        name=cached_order_item.name,
                        level=cached_order_item.level,
                        checked=slot.checked,
                        slot_x=slot.slot_x,
                        slot_y=slot.slot_y,
                        match_score=cached_order_item.match_score,
                        via="order_session_reuse",
                    )
                )
                continue
            if slot_key in state.learned_order_attempted:
                rem_unmatched.append(slot)
                continue
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return tuple(updated_orders), True
            learned, modal_opened, open_clicked = learn_single_order_slot(
                ctx,
                slot,
                state,
                icon_store=icon_store,
                timings=timings,
            )
            if learned is not None:
                new_items.append(learned)
                state.learned_order_slots[slot_key] = learned
                state.learned_order_empty_clicks.pop(slot_key, None)
                state.learned_order_attempted.discard(slot_key)
            else:
                # 打开合成树弹窗仍未解析，或连续点击 2 次均未开窗时记入尝试集，避免死循环重复点同一订单图标
                if modal_opened:
                    state.learned_order_attempted.add(slot_key)
                elif open_clicked:
                    cnt = state.learned_order_empty_clicks.get(slot_key, 0) + 1
                    state.learned_order_empty_clicks[slot_key] = cnt
                    if cnt >= 2:
                        state.learned_order_attempted.add(slot_key)
                rem_unmatched.append(slot)
        updated_orders.append(
            VisionWorkshopOrder(
                tray_index=order.tray_index,
                reward=order.reward,
                items=tuple(new_items),
                unmatched_slots=tuple(rem_unmatched),
                has_bonus_reward=order.has_bonus_reward,
                tray_x1=order.tray_x1,
                tray_x2=order.tray_x2,
            )
        )
    return tuple(updated_orders), False


def scan_right_orders_for_priority_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    solver_cfg: WorkshopSolverConfig,
    timings: HomelandBatchTimings,
) -> bool:
    """当前视野无就绪可交订单且无多报酬订单时，安全右滑订单栏探测隐藏的高优多报酬/可交订单。

    返回 `preempted`。
    """
    init_had_ready = snap.ready_order_button is not None
    if (
        not timings.enable_order_bar_scroll
        or timings.max_order_bar_scroll_steps <= 0
        or state.order_bar_scanned_right
        or not (solver_cfg.auto_compose or solver_cfg.submit_orders)
        or any(o.has_bonus_reward for o in snap.orders)
        or len(snap.orders) < 3
    ):
        return False

    init_strip = order_strip_crop(state.cur_frame.frame_bgr)
    if init_strip is None or float(np.std(init_strip)) < 5.0:
        state.order_bar_scanned_right = True
        return False

    moved_steps = 0
    found_priority = False
    prev_strip = init_strip

    for step_idx in range(timings.max_order_bar_scroll_steps):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return True
        dragged = homeland_context_drag(
            ctx,
            state.cur_frame,
            ORDER_BAR_SCROLL_LEFT_START_X,
            ORDER_BAR_SCROLL_Y,
            ORDER_BAR_SCROLL_LEFT_END_X,
            ORDER_BAR_SCROLL_Y,
            label=f"homeland:batch:scroll_orders_right_{step_idx}",
            duration_s=max(0.24, timings.drag_duration_s),
            steps=max(10, timings.drag_steps),
            settle_s=timings.order_scroll_settle_s,
            action_word="滑动查看右侧订单",
        )
        if not dragged:
            break
        nxt_frame = capture_frame(ctx)
        state.cur_frame = nxt_frame
        nxt_strip = order_strip_crop(nxt_frame.frame_bgr)
        if order_strip_diff(prev_strip, nxt_strip) < 4.0:
            break

        moved_steps += 1
        prev_strip = nxt_strip
        ocr_fn = make_ctx_ocr_fn(ctx, nxt_frame)
        nxt_ready = detect_ready_order_button(nxt_frame.frame_bgr, ocr_roi_fn=ocr_fn)
        nxt_orders = tuple(
            recognize_orders(
                nxt_frame.frame_bgr, icon_store=icon_store, ocr_roi_fn=ocr_fn
            )
        )
        has_ready = bool(solver_cfg.submit_orders and nxt_ready is not None)
        has_bonus = any(o.has_bonus_reward for o in nxt_orders)
        # 若左侧已有普通就绪单，仅在右侧发现高优附加产物订单时停在右侧；否则滑回左侧交普通单
        if has_bonus or (has_ready and not init_had_ready):
            snap.ready_order_button = nxt_ready
            snap.orders = nxt_orders
            state.learned_order_slots.clear()
            state.learned_order_empty_clicks.clear()
            state.learned_order_attempted.clear()
            state.cached_orders = nxt_orders
            state.cached_orders_strip = (
                nxt_strip.copy() if nxt_strip is not None else None
            )
            state.order_bar_scroll_steps += moved_steps
            found_priority = True
            break

    if not found_priority and moved_steps > 0:
        back_prev = prev_strip
        for back_idx in range(moved_steps):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return True
            back_ok = homeland_context_drag(
                ctx,
                state.cur_frame,
                ORDER_BAR_SCROLL_RIGHT_START_X,
                ORDER_BAR_SCROLL_Y,
                ORDER_BAR_SCROLL_RIGHT_END_X,
                ORDER_BAR_SCROLL_Y,
                label=f"homeland:batch:scroll_orders_back_{back_idx}",
                duration_s=max(0.24, timings.drag_duration_s),
                steps=max(10, timings.drag_steps),
                settle_s=timings.order_scroll_settle_s,
                action_word="滑回左侧订单",
            )
            if not back_ok:
                break
            back_frame = capture_frame(ctx)
            state.cur_frame = back_frame
            back_strip = order_strip_crop(back_frame.frame_bgr)
            if order_strip_diff(back_prev, back_strip) < 4.0:
                break
            back_prev = back_strip
        back_ocr = make_ctx_ocr_fn(ctx, state.cur_frame)
        snap.ready_order_button = detect_ready_order_button(
            state.cur_frame.frame_bgr, ocr_roi_fn=back_ocr
        )
        snap.orders = tuple(
            recognize_orders(
                state.cur_frame.frame_bgr, icon_store=icon_store, ocr_roi_fn=back_ocr
            )
        )
        cur_strip = order_strip_crop(state.cur_frame.frame_bgr)
        state.cached_orders = snap.orders
        state.cached_orders_strip = cur_strip.copy() if cur_strip is not None else None
        state.order_bar_scroll_steps = 0

    state.order_bar_scanned_right = True
    return False


__all__ = [
    "apply_learned_cells_fallback",
    "has_learnable_non_cobweb_unknowns",
    "is_coord_attempt_skipped",
    "learn_single_order_slot",
    "learn_single_unknown_cell",
    "learn_unknown_cells_if_needed",
    "learn_unmatched_orders_if_needed",
    "scan_right_orders_for_priority_if_needed",
    "unknown_learn_sort_key",
]
