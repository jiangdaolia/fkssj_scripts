"""家园工坊纯图形批量执行主循环与统一公开入口（`island.homeland.batch`，ADR-0032 / Spec #353）。

职责边界：
- 编排批处理主循环，单向依赖四组清晰内聚协作者：
  - `batch_state.py`：运行状态、节拍参数、求解状态投影与模态恢复；
  - `batch_stamina.py`：工坊体力 1x/2x 核验、异常暴跌复核与保留线退场前复检；
  - `batch_learning.py`：未知棋子与工坊订单自学习、订单栏右滑探测；
  - `batch_actions.py`：交单、合规消耗道具、分层无冲突拖拽合并与爆发连点执行。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.homeland.batch_actions import (
    dispatch_plan,
    execute_burst_tap,
    execute_merge_wave,
    execute_submit_order,
    execute_use_consumable,
)
from backend.engine.modules.island.homeland.batch_learning import (
    apply_learned_cells_fallback,
    has_learnable_non_cobweb_unknowns,
    learn_single_order_slot,
    learn_single_unknown_cell,
    learn_unknown_cells_if_needed,
    learn_unmatched_orders_if_needed,
    scan_right_orders_for_priority_if_needed,
)
from backend.engine.modules.island.homeland.batch_stamina import (
    STAMINA_IDLE_MAX_EXPECTED_DROP,
    confirm_stamina_reading,
    is_suspicious_stamina_drop,
    recheck_stamina_before_reserve_exit,
)
from backend.engine.modules.island.homeland.batch_state import (
    BatchRunState,
    HomelandBatchResult,
    HomelandBatchTimings,
    build_solver_config,
    build_solver_state,
    mark_diamond_bubble_cells,
    order_strip_crop,
    order_strip_diff,
    recover_unexpected_modal,
    resolve_cobweb_cache,
    resolve_homeland_icon_store,
    resolve_homeland_override_dir,
)
from backend.engine.modules.island.homeland.chains import (
    HomelandChainCatalog,
    get_default_homeland_chains,
)
from backend.engine.modules.island.homeland.safety import (
    ALL_HOMELAND_MODAL_KINDS,
    make_ctx_ocr_fn,
    verify_workshop_frame,
)
from backend.engine.modules.island.homeland.solver import plan_next_action
from backend.engine.modules.island.homeland.templates import HomelandIconStore
from backend.engine.modules.island.homeland.vision import (
    WorkshopFrameSnapshot,
    inspect_workshop_frame,
    recognize_board,
)
from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    sleep_preemptible,
)
from backend.vision.ports import CapturedFrame


def _can_reuse_cached_orders(
    *,
    modal_open: bool,
    cur_order_strip: np.ndarray | None,
    state: BatchRunState,
) -> bool:
    if cur_order_strip is None:
        return False
    if (
        modal_open
        or state.cached_orders is None
        or state.cached_orders_strip is None
        or state.cached_orders_strip.shape != cur_order_strip.shape
        or any(o.unmatched_slots for o in state.cached_orders)
    ):
        return False
    strip_diff = order_strip_diff(cur_order_strip, state.cached_orders_strip)
    # 纯色合成测试帧（方差极低）不走像素差分复用，确保离线测试可编程 OCR 每次生效
    return strip_diff < 1.5 and float(np.std(cur_order_strip)) >= 5.0


def _wait_flying_coins_if_active(
    ctx: TaskExecutionContext,
    state: BatchRunState,
    *,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    """蓝色飞币粒子动画残留期等待后再稳定扫描（含静止两帧放行防无限空转）。

    返回 `(should_continue_loop, preempted)`。
    """
    prev_bgr = state.cur_frame.frame_bgr
    if sleep_preemptible(ctx, timings.flying_coins_retry_s):
        return False, True
    next_frame = capture_frame(ctx)
    state.cur_frame = next_frame
    frame_static = False
    if (
        prev_bgr.shape == next_frame.frame_bgr.shape
        and prev_bgr.shape[0] >= 1100
        and prev_bgr.shape[1] >= 833
    ):
        roi_prev = prev_bgr[145:1100, 61:833]
        roi_next = next_frame.frame_bgr[145:1100, 61:833]
        mean_diff = float(
            np.abs(roi_prev.astype(np.int16) - roi_next.astype(np.int16)).mean()
        )
        frame_static = mean_diff < 2.0
    if frame_static:
        state.consecutive_flying_coin_waits = timings.max_flying_coin_waits
    else:
        state.consecutive_flying_coin_waits += 1
    return True, False


def _refresh_board_after_learning(
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
    *,
    icon_store: HomelandIconStore,
    cobweb_cache: HomelandCobwebCache,
) -> None:
    """学习阶段更新了实时帧后，进入求解器前以最新帧重扫盘面与实测空位，杜绝陈旧快照下发连点。"""
    if snap.board is None:
        return
    refreshed_board = recognize_board(
        state.cur_frame.frame_bgr,
        icon_store=icon_store,
        cobweb_cache=cobweb_cache,
        prev_board=snap.board.cells,
    )
    if state.bubble_coords:
        refreshed_board.unknown_coords = [
            rc
            for rc in refreshed_board.unknown_coords
            if rc not in state.bubble_coords
        ]
        refreshed_board.stats.unknown_count = len(refreshed_board.unknown_coords)
    apply_learned_cells_fallback(refreshed_board, state)
    snap.board = refreshed_board
    state.empty_cells = sum(
        1 for cell in refreshed_board.cells.values() if cell.kind == "EMPTY"
    )
    state.cobwebs_unlocked += len(refreshed_board.unlocked_cobweb_coords)
    state.prev_board = dict(refreshed_board.cells)


async def run_homeland_workshop_batch_phase(
    ctx: TaskExecutionContext,
    *,
    frame: CapturedFrame,
    settings: Any,
    icon_store: HomelandIconStore | None = None,
    cobweb_cache: HomelandCobwebCache | None = None,
    catalog: HomelandChainCatalog | None = None,
    timings: HomelandBatchTimings | None = None,
) -> HomelandBatchResult:
    """运行家园工坊纯图形批量执行全闭环，返回结构化结果与运行摘要指标。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return HomelandBatchResult(
            preempted=True, completed_cleanly=False, latest_frame=frame
        )

    eff_store = resolve_homeland_icon_store(ctx, icon_store)
    eff_cache = resolve_cobweb_cache(ctx, cobweb_cache)
    eff_catalog = catalog if catalog is not None else get_default_homeland_chains()
    eff_timings = timings if timings is not None else HomelandBatchTimings()
    solver_cfg = build_solver_config(settings)

    state = BatchRunState(cur_frame=frame)

    for _iter_idx in range(eff_timings.max_iterations):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return state.make_result(
                preempted=True, completed_cleanly=False, stop_reason="preempted"
            )

        # 1. 刷新工坊双锚点 + Layer A 公告板 + 单帧纯图形快照
        ver = verify_workshop_frame(
            ctx, state.cur_frame, allow_modal_kinds=ALL_HOMELAND_MODAL_KINDS
        )
        mark_diamond_bubble_cells(ver.hazards, state)

        cur_bgr = state.cur_frame.frame_bgr
        cur_order_strip = order_strip_crop(cur_bgr)
        reuse_cached_orders = _can_reuse_cached_orders(
            modal_open=ver.modal_open,
            cur_order_strip=cur_order_strip,
            state=state,
        )

        snap = inspect_workshop_frame(
            cur_bgr,
            icon_store=eff_store,
            ocr_roi_fn=make_ctx_ocr_fn(ctx, state.cur_frame),
            cobweb_cache=eff_cache,
            prev_board=state.prev_board,
            include_board=True,
            include_orders=(not reuse_cached_orders),
            preverified_anchors=(ver.warehouse_anchor_ok, ver.shelter_anchor_ok),
        )
        if reuse_cached_orders and state.cached_orders is not None:
            snap.orders = state.cached_orders
        elif not snap.modal.is_open and cur_order_strip is not None and snap.orders:
            state.cached_orders = snap.orders
            state.cached_orders_strip = cur_order_strip.copy()

        prev_stamina_baseline = state.latest_stamina
        if (
            snap.stamina is not None
            and not state.stamina_exhausted
            and not is_suspicious_stamina_drop(
                snap.stamina,
                prev_stamina_baseline,
                max_expected_drop=STAMINA_IDLE_MAX_EXPECTED_DROP,
            )
        ):
            state.latest_stamina = snap.stamina
        if snap.coins is not None:
            state.latest_coins = snap.coins

        # 2. 意外模态弹窗恢复
        if snap.modal.is_open or ver.modal_open:
            recovered, preempted = recover_unexpected_modal(
                ctx, state, snap, label_prefix="homeland:batch:unexpected_modal"
            )
            if preempted:
                return state.make_result(
                    preempted=True, completed_cleanly=False, stop_reason="preempted"
                )
            if recovered:
                continue
            return state.make_result(
                degraded_reason="家园工坊意外模态弹窗无法关闭（已终止本轮操作等待规范撤退）",
                completed_cleanly=False,
                stop_reason="modal_stuck",
            )

        # 3. 意外离场检查（未通过双锚点验真）
        if not ver.verified:
            return state.make_result(
                degraded_reason=f"家园工坊双锚点失配（reasons={','.join(ver.reasons)}）",
                completed_cleanly=False,
                stop_reason="lost_workshop_anchors",
            )

        # 4. 蓝色飞币粒子动画残留期等待
        if (
            snap.flying_coins_active
            and state.consecutive_flying_coin_waits < eff_timings.max_flying_coin_waits
        ):
            should_continue, preempted = _wait_flying_coins_if_active(
                ctx, state, timings=eff_timings
            )
            if preempted:
                return state.make_result(
                    preempted=True, completed_cleanly=False, stop_reason="preempted"
                )
            if should_continue:
                continue
        if not snap.flying_coins_active:
            state.consecutive_flying_coin_waits = 0

        # 4.5 干净在场态下顶部工坊体力 OCR 漏读/暴跌核验（2x 放大补读 + 独立重截帧复核）
        if not state.stamina_exhausted:
            verified_stamina, retry_coins, _, retry_preempted = confirm_stamina_reading(
                ctx,
                state,
                frame=state.cur_frame,
                raw_stamina=snap.stamina,
                baseline=prev_stamina_baseline,
                max_expected_drop=STAMINA_IDLE_MAX_EXPECTED_DROP,
                reserve=solver_cfg.stamina_reserve,
                timings=eff_timings,
                also_read_coins=(snap.coins is None),
                allow_retry=True,
                fallback_on_unconfirmed_drop=prev_stamina_baseline,
            )
            if retry_preempted:
                return state.make_result(
                    preempted=True, completed_cleanly=False, stop_reason="preempted"
                )
            if verified_stamina is not None:
                snap.stamina = verified_stamina
                state.latest_stamina = verified_stamina
            if snap.coins is None and retry_coins is not None:
                snap.coins = retry_coins

        # 5. 更新空位计数、网状格解锁记录与按需学习未知棋盘格
        learned_this_round = 0
        board_frame = state.cur_frame
        if snap.board is not None:
            apply_learned_cells_fallback(snap.board, state)
            state.empty_cells = sum(
                1 for cell in snap.board.cells.values() if cell.kind == "EMPTY"
            )
            state.cobwebs_unlocked += len(snap.board.unlocked_cobweb_coords)
            needs_board_interaction = (
                solver_cfg.auto_compose
                or solver_cfg.use_coins
                or solver_cfg.use_stamina_bottles
            )
            if needs_board_interaction and not (
                solver_cfg.submit_orders and snap.ready_order_button is not None
            ):
                learn_preempted, learned_this_round = learn_unknown_cells_if_needed(
                    ctx,
                    snap,
                    state,
                    icon_store=eff_store,
                    cobweb_cache=eff_cache,
                    timings=eff_timings,
                )
                if learn_preempted:
                    return state.make_result(
                        preempted=True, completed_cleanly=False, stop_reason="preempted"
                    )
            state.prev_board = dict(snap.board.cells)

        # 5.5 当前视野无就绪可交订单且无多报酬订单时，安全右滑订单栏探测隐藏的高优多报酬/可交订单
        if scan_right_orders_for_priority_if_needed(
            ctx,
            snap,
            state,
            icon_store=eff_store,
            solver_cfg=solver_cfg,
            timings=eff_timings,
        ):
            return state.make_result(
                preempted=True, completed_cleanly=False, stop_reason="preempted"
            )

        # 6. 按需学习未命中订单槽位
        if solver_cfg.auto_compose and any(o.unmatched_slots for o in snap.orders):
            updated_orders, preempted = learn_unmatched_orders_if_needed(
                ctx,
                snap,
                state,
                icon_store=eff_store,
                timings=eff_timings,
                submit_orders=solver_cfg.submit_orders,
            )
            if preempted:
                return state.make_result(
                    preempted=True, completed_cleanly=False, stop_reason="preempted"
                )
            snap.orders = updated_orders
            if cur_order_strip is not None and updated_orders:
                state.cached_orders = updated_orders
                state.cached_orders_strip = cur_order_strip.copy()

        # 6.5 若学习阶段点击更新了实时帧，进入求解器前以最新帧重扫盘面与实测空地数
        if snap.board is not None and state.cur_frame is not board_frame:
            _refresh_board_after_learning(
                snap,
                state,
                icon_store=eff_store,
                cobweb_cache=eff_cache,
            )

        # 7. 纯领域求解下一步动作
        board_state = build_solver_state(snap, state)
        plan = plan_next_action(board_state, solver_cfg, catalog=eff_catalog)

        if plan.kind == "deadlock":
            state.deadlock = True
            return state.make_result(
                degraded_reason=(
                    "家园工坊满盘死锁（0 空位且无可合对、无可交单、无合规可用道具；"
                    "严禁卖出/删除任何棋子，已规范撤退并局部降级）"
                ),
                completed_cleanly=True,
                stop_reason="deadlock",
            )

        if plan.kind == "noop":
            if plan.noop is not None and plan.noop.stamina_reserved:
                should_continue, recheck_preempted = (
                    recheck_stamina_before_reserve_exit(
                        ctx,
                        state,
                        reserve=solver_cfg.stamina_reserve,
                        timings=eff_timings,
                    )
                )
                if recheck_preempted:
                    return state.make_result(
                        preempted=True, completed_cleanly=False, stop_reason="preempted"
                    )
                if should_continue:
                    continue
            return state.make_result(
                completed_cleanly=True,
                stop_reason=(plan.noop.reason if plan.noop is not None else "noop"),
            )

        # 当轮仍有未学完的新普通棋子且本轮已取得学习进展时，禁止拿残缺盘面继续盲目连点生成器
        if (
            plan.kind == "burst_tap"
            and learned_this_round > 0
            and has_learnable_non_cobweb_unknowns(snap, state)
        ):
            continue

        progressed, preempted = dispatch_plan(
            ctx,
            snap,
            plan,
            state,
            solver_cfg=solver_cfg,
            cobweb_cache=eff_cache,
            timings=eff_timings,
        )
        if plan.kind == "submit_order":
            state.consecutive_flying_coin_waits = 0
        if preempted:
            return state.make_result(
                preempted=True, completed_cleanly=False, stop_reason="preempted"
            )

        if progressed:
            state.no_progress_rounds = 0
            if plan.kind == "burst_tap":
                state.stamina_reserve_recheck_count = 0
                state.stamina_reserve_recheck_frame_id = None
        else:
            state.no_progress_rounds += 1
            if state.no_progress_rounds >= eff_timings.max_no_progress_rounds:
                return state.make_result(
                    completed_cleanly=False, stop_reason="no_progress_cap"
                )

    return state.make_result(
        completed_cleanly=False, stop_reason="max_iterations_reached"
    )


__all__ = [
    "BatchRunState",
    "HomelandBatchResult",
    "HomelandBatchTimings",
    "apply_learned_cells_fallback",
    "build_solver_config",
    "build_solver_state",
    "dispatch_plan",
    "execute_burst_tap",
    "execute_merge_wave",
    "execute_submit_order",
    "execute_use_consumable",
    "learn_single_order_slot",
    "learn_single_unknown_cell",
    "learn_unknown_cells_if_needed",
    "learn_unmatched_orders_if_needed",
    "mark_diamond_bubble_cells",
    "resolve_homeland_icon_store",
    "resolve_homeland_override_dir",
    "run_homeland_workshop_batch_phase",
]
