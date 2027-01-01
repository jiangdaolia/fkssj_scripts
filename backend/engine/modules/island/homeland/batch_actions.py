"""家园工坊批处理动作执行器：交单、合规消耗道具、分层无冲突拖拽合并与爆发连点（`island.homeland.batch_actions`）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island.homeland.batch_stamina import (
    STAMINA_BURST_DROP_TOLERANCE,
    confirm_stamina_reading,
)
from backend.engine.modules.island.homeland.batch_state import (
    BatchRunState,
    HomelandBatchTimings,
    recover_unexpected_modal,
)
from backend.engine.modules.island.homeland.chains import get_default_homeland_chains
from backend.engine.modules.island.homeland.safety import (
    homeland_context_click,
    homeland_context_drag,
    make_ctx_ocr_fn,
)
from backend.engine.modules.island.homeland.solver import (
    DEFAULT_BURST_EMPTY_RESERVE,
    BurstTapAction,
    Coord,
    MergeWaveAction,
    SubmitOrderAction,
    UseConsumableAction,
    WorkshopPlan,
    WorkshopSolverConfig,
    compute_burst_empty_budget,
)
from backend.engine.modules.island.homeland.vision import (
    COLS,
    ROWS,
    BoardCell as VisionBoardCell,
    WorkshopFrameSnapshot,
    cell_center,
    cell_crop,
    count_empty_board_cells,
    detect_modal,
    detect_ready_order_button,
    has_cobweb_visual,
    has_lightning_bolt,
    is_empty_cell,
    read_coins,
    read_detail_bar,
    read_stamina,
)
from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    sleep_preemptible,
)
from backend.vision.ports import CapturedFrame, ForbiddenClickError

# 生成器冷却详情栏识别关键词
COOLDOWN_DETAIL_KEYWORDS: tuple[str, ...] = (
    "冷却",
    "充能",
    "恢复",
    "稍后",
    "等待",
    "倒计时",
    "已用完",
    "暂时无法",
)


def execute_submit_order(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: SubmitOrderAction,
    state: BatchRunState,
    *,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    """点击绿色「完成」交单，等待飞币动画散去并正交验真家园币增长。返回 `(progressed, preempted)`。"""
    btn = snap.ready_order_button
    if btn is None:
        return False, False

    coins_before = snap.coins
    clicked = homeland_context_click(
        ctx,
        state.cur_frame,
        btn[0],
        btn[1],
        label=f"homeland:batch:submit_order_tray{action.tray_index}",
        safe_radius_px=6.0,
        settle_s=0.0,
        action_word="完成",
    )
    if not clicked:
        return False, False

    if sleep_preemptible(ctx, timings.order_submit_settle_s):
        return False, True

    after_frame = capture_frame(ctx)
    after_ocr = make_ctx_ocr_fn(ctx, after_frame)
    coins_after = read_coins(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
    ready_after = detect_ready_order_button(after_frame.frame_bgr, ocr_roi_fn=after_ocr)

    # 若交单后家园币尚未跳涨且按钮仍在，给一次飞币补稳窗口
    if (
        coins_before is not None
        and coins_after is not None
        and coins_after <= coins_before
        and ready_after is not None
    ):
        if sleep_preemptible(ctx, timings.flying_coins_retry_s):
            return False, True
        after_frame = capture_frame(ctx)
        after_ocr = make_ctx_ocr_fn(ctx, after_frame)
        coins_after = read_coins(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
        ready_after = detect_ready_order_button(
            after_frame.frame_bgr, ocr_roi_fn=after_ocr
        )

    state.cur_frame = after_frame
    state.last_selected = None
    state.prev_board = {}

    if coins_after is not None:
        state.latest_coins = coins_after

    coin_delta = 0
    coins_increased = False
    if coins_before is not None and coins_after is not None:
        coin_delta = max(0, coins_after - coins_before)
        coins_increased = coins_after > coins_before

    btn_cleared = ready_after is None or (
        abs(ready_after[0] - btn[0]) > 40.0 or abs(ready_after[1] - btn[1]) > 30.0
    )
    verified = coins_increased or (coins_before is None and btn_cleared)
    if not verified:
        return False, False

    state.orders_submitted += 1
    state.coins_gained += coin_delta
    state.invalidate_after_order_submit()
    state.evidences.append(
        ActionEvidence(
            kind="homeland_order_submit",
            summary=f"提交工坊订单槽位 {action.tray_index}（家园币 {coins_before} -> {coins_after}）",
            before=str(coins_before),
            after=str(coins_after),
            delta=max(1, coin_delta),
            frame_id=after_frame.frame_id,
        )
    )
    return True, False


def execute_use_consumable(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: UseConsumableAction,
    state: BatchRunState,
    *,
    solver_cfg: WorkshopSolverConfig,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    """合规收集家园币或体力瓶（体力瓶严守当前工坊体力 < 200 逐瓶点击并复核）。"""
    stamina_before = (
        0
        if state.stamina_exhausted
        else (snap.stamina if snap.stamina is not None else state.latest_stamina)
    )
    if action.consumable_kind == "stamina_bottle":
        if (
            not solver_cfg.use_stamina_bottles
            or action.level < solver_cfg.bottle_level
            or stamina_before is None
            or stamina_before >= solver_cfg.stamina_use_threshold
        ):
            return False, False
    elif action.consumable_kind == "coin":
        if not solver_cfg.use_coins or action.level < solver_cfg.coin_level:
            return False, False

    r, c = action.coord
    cx, cy = cell_center(r, c)
    coins_before = snap.coins

    # 兼容“单击即收集”与“未选中首点选中→二点收集”两种实机行为，绝不多点空位
    after_frame = state.cur_frame
    verified = False
    coins_after = coins_before
    stamina_after = stamina_before

    for tap_try in range(2):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return False, True
        if tap_try == 1 and action.consumable_kind == "stamina_bottle":
            if (
                stamina_after is not None
                and stamina_after >= solver_cfg.stamina_use_threshold
            ):
                break

        clicked = homeland_context_click(
            ctx,
            after_frame,
            cx,
            cy,
            label=f"homeland:batch:use_{action.consumable_kind}_{r}_{c}_{tap_try + 1}",
            safe_radius_px=6.0,
            settle_s=0.0,
            action_word="收集道具",
        )
        if not clicked:
            break
        if sleep_preemptible(ctx, timings.consumable_settle_s):
            return False, True

        after_frame = capture_frame(ctx)
        after_ocr = make_ctx_ocr_fn(ctx, after_frame)
        cell_emptied = is_empty_cell(after_frame.frame_bgr, r, c)
        coins_after = read_coins(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
        stamina_after = read_stamina(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
        if action.consumable_kind == "coin":
            verified = (
                coins_before is not None
                and coins_after is not None
                and coins_after > coins_before
            ) or cell_emptied
        else:
            verified = (
                stamina_before is not None
                and stamina_after is not None
                and stamina_after > stamina_before
            ) or cell_emptied
        if verified:
            break

    state.cur_frame = after_frame
    state.last_selected = None if verified else action.coord
    if coins_after is not None:
        state.latest_coins = coins_after
    if stamina_after is not None:
        state.latest_stamina = stamina_after

    if not verified:
        return False, False

    if action.consumable_kind == "coin":
        gain = (
            max(0, coins_after - coins_before)
            if coins_before is not None and coins_after is not None
            else 0
        )
        state.consumables_used_coins += 1
        state.coins_gained += gain
        state.evidences.append(
            ActionEvidence(
                kind="homeland_use_coin",
                summary=f"收集 {action.name}(Lv{action.level})，家园币 {coins_before} -> {coins_after}",
                before=str(coins_before),
                after=str(coins_after),
                delta=max(1, gain),
                frame_id=after_frame.frame_id,
            )
        )
    else:
        gain = (
            max(0, stamina_after - stamina_before)
            if stamina_before is not None and stamina_after is not None
            else 0
        )
        state.stamina_exhausted = False
        state.consumables_used_bottles += 1
        state.evidences.append(
            ActionEvidence(
                kind="homeland_use_stamina_bottle",
                summary=f"使用 {action.name}(Lv{action.level})，工坊体力 {stamina_before} -> {stamina_after}",
                before=str(stamina_before),
                after=str(stamina_after),
                delta=max(1, gain),
                frame_id=after_frame.frame_id,
            )
        )
    state.prev_board.pop(action.coord, None)
    state.invalidate_coord(action.coord)
    return True, False


def reverify_failed_merge_cell(
    ctx: TaskExecutionContext,
    rc: Coord,
    state: BatchRunState,
    *,
    timings: HomelandBatchTimings,
) -> bool:
    """合并失败后单点棋子读取底部详情栏，纠正模板误匹配身份。返回 `preempted`。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return True
    if rc in state.reverified_cells or rc in state.bubble_coords:
        return False

    r, c = rc
    cur_bgr = state.cur_frame.frame_bgr
    if is_empty_cell(cur_bgr, r, c) or has_cobweb_visual(cur_bgr, r, c):
        return False

    patch_sig = cell_crop(cur_bgr, r, c, pad=18).copy()
    px, py = cell_center(r, c)
    try:
        clicked = homeland_context_click(
            ctx,
            state.cur_frame,
            px,
            py,
            label=f"homeland:batch:reverify_merge_{r}_{c}",
            safe_radius_px=4.0,
            settle_s=timings.learn_tap_settle_s,
            action_word="校真棋子",
        )
    except ForbiddenClickError:
        return False
    if not clicked:
        return False

    after = capture_frame(ctx)
    state.cur_frame = after
    state.last_selected = rc
    detail = read_detail_bar(after.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, after))
    if not detail.name or detail.level <= 0:
        return False

    cat = get_default_homeland_chains()
    lookup = cat.lookup_item(detail.name)
    canon_name = lookup.canonical_name if lookup is not None else detail.name
    level = lookup.level if lookup is not None else detail.level
    lightning = has_lightning_bolt(after.frame_bgr, r, c)
    kind: str = "NORMAL"
    if (
        lightning
        or cat.is_known_producer_name(canon_name)
        or cat.is_consumable_producer_name(canon_name)
    ):
        kind = "PRODUCER"
    elif lookup is not None and lookup.role in (
        "consumable_stamina",
        "consumable_coin",
    ):
        kind = "CONSUMABLE"

    state.reverified_cells[rc] = (
        VisionBoardCell(
            row=r,
            col=c,
            kind=kind,  # type: ignore[arg-type]
            name=canon_name,
            level=level,
            has_lightning=lightning,
            match_score=1.0,
            via="reverified_detail_bar",
            patch_sig=patch_sig,
        ),
        patch_sig,
    )
    return False


def execute_merge_wave(
    ctx: TaskExecutionContext,
    action: MergeWaveAction,
    state: BatchRunState,
    *,
    cobweb_cache: HomelandCobwebCache,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    """执行单波次严格互不重叠高速拖拽，并正交验真每个源格清空（未清空失败对拉入本轮黑名单并校真身份）。"""
    executed_steps = []
    for step in action.steps:
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return False, True
        sx, sy = cell_center(*step.src)
        dx, dy = cell_center(*step.dst)
        try:
            dragged = homeland_context_drag(
                ctx,
                state.cur_frame,
                sx,
                sy,
                dx,
                dy,
                label=f"homeland:batch:merge_{step.src[0]}_{step.src[1]}_to_{step.dst[0]}_{step.dst[1]}",
                duration_s=timings.drag_duration_s,
                steps=timings.drag_steps,
                settle_s=timings.drag_gap_s,
                action_word="drag_merge",
            )
        except ForbiddenClickError:
            dragged = False
        if dragged:
            executed_steps.append(step)
        # 当帧未验真（dragged=False）或命中硬禁区未实际发出拖拽：仅当圈跳过，绝不写入跨圈 failed_merges

    if not executed_steps:
        return False, False

    if sleep_preemptible(ctx, timings.merge_wave_settle_s):
        return False, True

    after_frame = capture_frame(ctx)
    state.cur_frame = after_frame
    state.last_selected = None

    ok_merges = 0
    ok_unlocks = 0
    newly_blacklisted = 0
    failed_endpoints: list[Coord] = []
    for step in executed_steps:
        src_emptied = is_empty_cell(after_frame.frame_bgr, step.src[0], step.src[1])
        if src_emptied:
            ok_merges += 1
            state.prev_board.pop(step.src, None)
            state.prev_board.pop(step.dst, None)
            state.invalidate_coord(step.src)
            state.invalidate_coord(step.dst)
            if step.unlocks_cobweb or (
                step.dst in cobweb_cache
                and not has_cobweb_visual(
                    after_frame.frame_bgr, step.dst[0], step.dst[1]
                )
            ):
                if step.unlocks_cobweb:
                    ok_unlocks += 1
                cobweb_cache.remove(*step.dst)
        else:
            # 源格未清空 -> 合并失败，拉入本轮失败黑名单并清除可能互换位置的旧缓存
            if (step.src, step.dst) not in state.failed_merges:
                newly_blacklisted += 1
            state.failed_merges.add((step.src, step.dst))
            if not step.unlocks_cobweb:
                state.failed_merges.add((step.dst, step.src))
                failed_endpoints.extend((step.src, step.dst))
            state.prev_board.pop(step.src, None)
            state.prev_board.pop(step.dst, None)
            state.learned_cells.pop(step.src, None)
            state.learned_cells.pop(step.dst, None)

    for rc in dict.fromkeys(failed_endpoints):
        if reverify_failed_merge_cell(ctx, rc, state, timings=timings):
            return False, True

    if ok_merges <= 0:
        if (
            newly_blacklisted > 0
            and state.failed_merge_blacklists_count
            < timings.max_failed_merge_blacklists
        ):
            # 新增失败合并对黑名单（及详情栏校真）属于状态收敛避让，不计入致命 no_progress_cap
            state.failed_merge_blacklists_count += newly_blacklisted
            return True, False
        return False, False

    state.merges_completed += ok_merges
    state.cobwebs_unlocked += ok_unlocks
    state.evidences.append(
        ActionEvidence(
            kind="homeland_merge_wave",
            summary=f"分层无冲突拖拽合并 {ok_merges}/{len(executed_steps)} 对（解锁网状格 {ok_unlocks} 处）",
            before=f"wave_size={len(executed_steps)}",
            after=f"merged={ok_merges},unlocked={ok_unlocks}",
            delta=ok_merges,
            frame_id=after_frame.frame_id,
        )
    )
    return True, False


def detect_generator_cooldown_after_dry_burst(
    ctx: TaskExecutionContext,
    after_frame: CapturedFrame,
    producer_coord: Coord,
    *,
    timings: HomelandBatchTimings,
) -> tuple[bool, CapturedFrame]:
    """连点既未耗体又未产出时，读取或单点复核底部详情栏以判定生成器是否处于冷却态。"""
    pr, pc = producer_coord
    detail = read_detail_bar(
        after_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, after_frame)
    )
    check_frame = after_frame
    if not detail.name and not detail.description:
        px, py = cell_center(pr, pc)
        clicked = homeland_context_click(
            ctx,
            after_frame,
            px,
            py,
            label=f"homeland:batch:inspect_cooldown_{pr}_{pc}",
            safe_radius_px=4.0,
            settle_s=timings.learn_tap_settle_s,
            action_word="查看冷却",
        )
        if clicked:
            check_frame = capture_frame(ctx)
            detail = read_detail_bar(
                check_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, check_frame)
            )

    text_blob = f"{detail.raw_title} {detail.description}"
    has_cd_kw = any(kw in text_blob for kw in COOLDOWN_DETAIL_KEYWORDS)
    no_lightning = not has_lightning_bolt(check_frame.frame_bgr, pr, pc)
    return (has_cd_kw or no_lightning), check_frame


def recover_burst_modal(
    ctx: TaskExecutionContext,
    state: BatchRunState,
    modal: Any,
    *,
    stamina_before: int | None,
    label_prefix: str,
) -> tuple[bool, bool, bool]:
    """连点前/后/补点阶段共享的意外模态弹窗安全关闭与买体力耗尽标记 helper。

    返回 `(recovered, preempted, hit_buy_stamina)`。
    """
    hit_buy_stamina = modal.kind == "buy_stamina"
    modal_snap = WorkshopFrameSnapshot(
        in_workshop=True,
        has_warehouse_anchor=True,
        has_shelter_anchor=True,
        stamina=stamina_before,
        coins=state.latest_coins,
        ready_order_button=None,
        flying_coins_active=False,
        modal=modal,
        board=None,
        orders=(),
    )
    recovered, preempted = recover_unexpected_modal(
        ctx,
        state,
        modal_snap,
        label_prefix=label_prefix,
    )
    if preempted:
        return False, True, hit_buy_stamina
    if hit_buy_stamina:
        # 游戏主动弹出「购买体力」弹窗即权威确认当前工坊体力已耗尽，强制归零避免 0 体力漏读引发死循环
        state.stamina_exhausted = True
        state.latest_stamina = 0
    return recovered, False, hit_buy_stamina


def _settle_burst_tap_outcome(
    ctx: TaskExecutionContext,
    after_frame: CapturedFrame,
    *,
    action: BurstTapAction,
    state: BatchRunState,
    taps_sent: int,
    stamina_before: int | None,
    empty_before: int,
    empty_coords_before: set[Coord],
    stamina_reserve: int,
    timings: HomelandBatchTimings,
    hit_buy_stamina_modal: bool,
    allow_stamina_retry: bool,
    is_select_retry: bool = False,
) -> tuple[bool, bool, CapturedFrame, int, bool]:
    """复核连点后的体力、空位与次级生成器耗尽状态，命中实效时记入证据。

    返回 `(progressed, preempted, verified_frame, empty_after, producer_emptied)`。
    """
    pr, pc = action.producer_coord
    after_ocr = make_ctx_ocr_fn(ctx, after_frame)
    raw_stamina_after = read_stamina(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
    if is_select_retry:
        est_fallback_after = (
            max(0, stamina_before - 1) if stamina_before is not None else None
        )
    else:
        empty_after_probe = count_empty_board_cells(after_frame.frame_bgr)
        est_fallback_after = (
            max(
                0,
                stamina_before
                - max(taps_sent, max(0, empty_before - empty_after_probe)),
            )
            if stamina_before is not None
            else None
        )

    stamina_after, _, after_frame, retry_preempted = confirm_stamina_reading(
        ctx,
        state,
        frame=after_frame,
        raw_stamina=raw_stamina_after,
        baseline=stamina_before,
        max_expected_drop=taps_sent + STAMINA_BURST_DROP_TOLERANCE,
        reserve=stamina_reserve,
        timings=timings,
        allow_retry=allow_stamina_retry,
        fallback_on_unconfirmed_drop=est_fallback_after,
    )
    if retry_preempted:
        return False, True, after_frame, empty_before, False

    empty_after = count_empty_board_cells(after_frame.frame_bgr)
    producer_emptied = is_empty_cell(after_frame.frame_bgr, pr, pc)
    cells_filled = max(0, empty_before - empty_after)

    if hit_buy_stamina_modal:
        stamina_after = 0
        state.latest_stamina = 0
    elif stamina_after is not None:
        state.latest_stamina = stamina_after
    elif stamina_before is not None and (cells_filled > 0 or producer_emptied):
        # 连点已确认产出落位或生成器耗尽，但顶部体力 OCR 漏读时，按保守下界扣减 latest_stamina，
        # 防止下轮沿用陈旧体力值继续连点击穿 staminaReserve 保留线。
        stamina_after = max(0, stamina_before - max(taps_sent, cells_filled))
        state.latest_stamina = stamina_after
    state.empty_cells = empty_after

    stamina_spent = (
        max(0, stamina_before - stamina_after)
        if stamina_before is not None and stamina_after is not None
        else 0
    )

    if producer_emptied:
        state.prev_board.pop((pr, pc), None)
        state.invalidate_coord((pr, pc))
        state.secondary_producers_depleted += 1
        state.last_selected = None
    else:
        state.last_selected = (pr, pc)

    if cells_filled > 0:
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) in empty_coords_before and not is_empty_cell(
                    after_frame.frame_bgr, r, c
                ):
                    state.invalidate_coord((r, c))

    if stamina_spent > 0 or cells_filled > 0 or producer_emptied:
        state.burst_taps_total += taps_sent
        prefix = (
            f"批量连点 {action.producer_name} 1 下（首击选中后补点产出，"
            if is_select_retry
            else f"批量连点 {action.producer_name} {taps_sent} 下（"
        )
        state.evidences.append(
            ActionEvidence(
                kind="homeland_burst_tap",
                summary=(
                    f"{prefix}消耗工坊体力 {stamina_spent}，产出 {cells_filled} 格"
                    f"{'，生成器耗尽消失' if producer_emptied else ''}）"
                ),
                before=f"stamina={stamina_before},empty={empty_before}",
                after=f"stamina={stamina_after},empty={empty_after}",
                delta=max(1, cells_filled, stamina_spent),
                frame_id=after_frame.frame_id,
            )
        )
        return True, False, after_frame, empty_after, producer_emptied

    return False, False, after_frame, empty_after, producer_emptied


def execute_burst_tap(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: BurstTapAction,
    state: BatchRunState,
    *,
    timings: HomelandBatchTimings,
    empty_reserve: int = DEFAULT_BURST_EMPTY_RESERVE,
    stamina_reserve: int = 0,
) -> tuple[bool, bool]:
    """每批点击生成器前强制实时截帧核查棋盘空位，扣除安全预留空位后连点 K 下并验真落位。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return False, True

    if state.empty_cells <= 0:
        return False, False

    stamina_before = (
        0
        if state.stamina_exhausted
        else (snap.stamina if snap.stamina is not None else state.latest_stamina)
    )

    # 每批点击生成器前强制实时截帧核查棋盘空位数，杜绝沿用缓存旧帧超点或把棋盘点满
    pre_tap_frame = capture_frame(ctx)
    state.cur_frame = pre_tap_frame

    pre_modal = detect_modal(
        pre_tap_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, pre_tap_frame)
    )
    if pre_modal.is_open:
        recovered, preempted, _ = recover_burst_modal(
            ctx,
            state,
            pre_modal,
            stamina_before=stamina_before,
            label_prefix="homeland:batch:pre_burst_modal_recover",
        )
        if preempted:
            return False, True
        state.prev_board = {}
        return recovered, False

    live_empty_cells = count_empty_board_cells(pre_tap_frame.frame_bgr)
    state.empty_cells = live_empty_cells
    empty_budget = compute_burst_empty_budget(
        live_empty_cells, empty_reserve=empty_reserve
    )
    if live_empty_cells <= 0 or empty_budget <= 0:
        state.prev_board = {}
        return False, False

    effective_taps = min(int(action.taps), empty_budget)
    if effective_taps <= 0:
        return False, False

    pr, pc = action.producer_coord
    px, py = cell_center(pr, pc)
    was_selected = state.last_selected == (pr, pc)
    empty_before = live_empty_cells
    empty_coords_before = {
        (r, c)
        for r in range(ROWS)
        for c in range(COLS)
        if is_empty_cell(pre_tap_frame.frame_bgr, r, c)
    }

    taps_sent = 0
    for tap_idx in range(effective_taps):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return False, True
        try:
            clicked = homeland_context_click(
                ctx,
                state.cur_frame,
                px,
                py,
                label=f"homeland:batch:burst_{pr}_{pc}_{tap_idx + 1}",
                safe_radius_px=6.0,
                settle_s=timings.burst_tap_interval_s,
                action_word="产出",
            )
        except ForbiddenClickError:
            state.cooldown_generators.add((pr, pc))
            break
        if not clicked:
            break
        taps_sent += 1

    if taps_sent <= 0:
        return False, False

    if sleep_preemptible(ctx, timings.burst_settle_s):
        return False, True

    after_frame = capture_frame(ctx)
    state.cur_frame = after_frame

    modal_interrupted = False
    modal_recovered = False
    hit_buy_stamina_modal = False
    post_modal = detect_modal(
        after_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, after_frame)
    )
    if post_modal.is_open:
        modal_interrupted = True
        modal_recovered, preempted, hit_buy_stamina_modal = recover_burst_modal(
            ctx,
            state,
            post_modal,
            stamina_before=stamina_before,
            label_prefix="homeland:batch:burst_modal_recover",
        )
        if preempted:
            return False, True
        if modal_recovered:
            after_frame = state.cur_frame

    progressed, preempted, after_frame, empty_after, producer_emptied = (
        _settle_burst_tap_outcome(
            ctx,
            after_frame,
            action=action,
            state=state,
            taps_sent=taps_sent,
            stamina_before=stamina_before,
            empty_before=empty_before,
            empty_coords_before=empty_coords_before,
            stamina_reserve=stamina_reserve,
            timings=timings,
            hit_buy_stamina_modal=hit_buy_stamina_modal,
            allow_stamina_retry=(
                not hit_buy_stamina_modal and (not modal_interrupted or modal_recovered)
            ),
            is_select_retry=False,
        )
    )
    if preempted:
        return False, True
    if progressed:
        return True, False

    # 连点期间若被意外模态弹窗遮挡，仅当圈关闭恢复重试，严禁误把生成器拉入本轮冷却集合
    if modal_interrupted:
        return True, False

    # 未选中生成器仅连点 1 下时，首击可能仅完成选中而不触发产出；确认仍满足空位预留后再补点 1 下并复核
    if (
        taps_sent == 1
        and not was_selected
        and not producer_emptied
        and compute_burst_empty_budget(empty_after, empty_reserve=empty_reserve) > 0
    ):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return False, True
        try:
            retry_clicked = homeland_context_click(
                ctx,
                after_frame,
                px,
                py,
                label=f"homeland:batch:burst_{pr}_{pc}_select_retry",
                safe_radius_px=6.0,
                settle_s=timings.burst_tap_interval_s,
                action_word="产出",
            )
        except ForbiddenClickError:
            state.cooldown_generators.add((pr, pc))
            retry_clicked = False
        if retry_clicked:
            if sleep_preemptible(ctx, timings.burst_settle_s):
                return False, True
            after_frame = capture_frame(ctx)
            state.cur_frame = after_frame
            retry_modal = detect_modal(
                after_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, after_frame)
            )
            if retry_modal.is_open:
                recovered, preempted, _ = recover_burst_modal(
                    ctx,
                    state,
                    retry_modal,
                    stamina_before=stamina_before,
                    label_prefix="homeland:batch:burst_select_retry_modal_recover",
                )
                if preempted:
                    return False, True
                if recovered:
                    after_frame = state.cur_frame
                return True, False
            retry_progressed, retry_preempted, after_frame, _, _ = (
                _settle_burst_tap_outcome(
                    ctx,
                    after_frame,
                    action=action,
                    state=state,
                    taps_sent=1,
                    stamina_before=stamina_before,
                    empty_before=empty_before,
                    empty_coords_before=empty_coords_before,
                    stamina_reserve=stamina_reserve,
                    timings=timings,
                    hit_buy_stamina_modal=False,
                    allow_stamina_retry=True,
                    is_select_retry=True,
                )
            )
            if retry_preempted:
                return False, True
            if retry_progressed:
                return True, False

    # 连点既未耗体又未产出 -> 读详情栏判定生成器冷却并临时加入本轮 cooldown_generators 避让
    is_cd, check_frame = detect_generator_cooldown_after_dry_burst(
        ctx, after_frame, (pr, pc), timings=timings
    )
    state.cur_frame = check_frame
    if is_cd:
        if (pr, pc) not in state.cooldown_generators:
            state.cooldown_generators.add((pr, pc))
            state.cooldown_generators_avoided += 1
        return True, False

    return False, False


def dispatch_plan(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    plan: WorkshopPlan,
    state: BatchRunState,
    *,
    solver_cfg: WorkshopSolverConfig,
    cobweb_cache: HomelandCobwebCache,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    if plan.kind == "submit_order" and plan.submit_order is not None:
        return execute_submit_order(
            ctx, snap, plan.submit_order, state, timings=timings
        )
    if plan.kind == "use_consumable" and plan.use_consumable is not None:
        return execute_use_consumable(
            ctx,
            snap,
            plan.use_consumable,
            state,
            solver_cfg=solver_cfg,
            timings=timings,
        )
    if plan.kind == "merge_wave" and plan.merge_wave is not None:
        return execute_merge_wave(
            ctx,
            plan.merge_wave,
            state,
            cobweb_cache=cobweb_cache,
            timings=timings,
        )
    if plan.kind == "burst_tap" and plan.burst_tap is not None:
        return execute_burst_tap(
            ctx,
            snap,
            plan.burst_tap,
            state,
            timings=timings,
            empty_reserve=solver_cfg.burst_empty_reserve,
            stamina_reserve=solver_cfg.stamina_reserve,
        )
    return False, False


__all__ = [
    "COOLDOWN_DETAIL_KEYWORDS",
    "detect_generator_cooldown_after_dry_burst",
    "dispatch_plan",
    "execute_burst_tap",
    "execute_merge_wave",
    "execute_submit_order",
    "execute_use_consumable",
    "recover_burst_modal",
    "reverify_failed_merge_cell",
]
