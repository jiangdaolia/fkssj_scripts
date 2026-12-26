"""家园工坊纯图形批量执行闭环（批量连点、分层无冲突拖拽、自动交单与满盘死锁，ADR-0032 / Issue #219）。

职责边界：
- 装配 `#215`（强上下文证明与 Layer A 禁区）、`#216`（单帧纯图形识别、四变体热覆盖模板库与网状格坐标缓存）、
  `#217`（五大体系合成链字典与目标导向批量合成求解器）为完整的工坊批量执行闭环；
- 严格遵守独立开关语义（`autoCompose`、`submitOrders`、`staminaReserve`、`useCoins`/`coinLevel`、
  `useStaminaBottles`/`bottleLevel`），严禁任何卖出/删除或花钻解锁；
- 区分当圈可恢复跳过（意外模态弹窗、飞币动画过渡）与本轮跨步黑名单（源格未清空拖拽失败对、
  冷却生成器避让、时间泡泡跳过）；
- 所有等待统一经 `sleep_preemptible`（支持虚拟时钟注入、50ms 硬中断穿透与软抢占安全让出）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._homeland_chains import (
    HomelandChainCatalog,
    get_default_homeland_chains,
)
from backend.engine.modules.island._homeland_safety import (
    ALL_HOMELAND_MODAL_KINDS,
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
    HomelandModalKind,
    HomelandPhaseOutcome,
    close_homeland_modal,
    homeland_context_click,
    homeland_context_drag,
    make_ctx_ocr_fn,
    verify_workshop_frame,
)
from backend.engine.modules.island._homeland_solver import (
    DEFAULT_BURST_EMPTY_RESERVE,
    BoardCell as SolverBoardCell,
    BurstTapAction,
    Coord,
    MergeWaveAction,
    OrderItem as SolverOrderItem,
    SubmitOrderAction,
    UseConsumableAction,
    WorkshopBoardState,
    WorkshopOrder as SolverWorkshopOrder,
    WorkshopPlan,
    WorkshopSolverConfig,
    compute_burst_empty_budget,
    plan_next_action,
)
from backend.engine.modules.island._homeland_templates import HomelandIconStore
from backend.engine.modules.island._homeland_vision import (
    COLS,
    ORDER_BAR_SCROLL_LEFT_END_X,
    ORDER_BAR_SCROLL_LEFT_START_X,
    ORDER_BAR_SCROLL_RIGHT_END_X,
    ORDER_BAR_SCROLL_RIGHT_START_X,
    ORDER_BAR_SCROLL_Y,
    ORDER_TRAY_SPECS,
    ROWS,
    WORKSHOP_STAMINA_ROI,
    BoardCell as VisionBoardCell,
    WorkshopFrameSnapshot,
    WorkshopOrder as VisionWorkshopOrder,
    cell_center,
    cell_crop,
    count_empty_board_cells,
    detect_modal,
    detect_ready_order_button,
    has_cobweb_visual,
    has_lightning_bolt,
    inspect_workshop_frame,
    is_empty_cell,
    learn_order_slot_once,
    learn_unknown_cell_once,
    parse_stamina_from_ocr_lines,
    patch_diff_score,
    read_coins,
    read_detail_bar,
    read_stamina,
    recognize_board,
    recognize_orders,
    rematch_unknown_board_cells,
)
from backend.engine.modules.island._homeland_web_cache import HomelandCobwebCache
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    sleep_preemptible,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame, ForbiddenClickError, OcrLine

# 生成器冷却详情栏识别关键词
_COOLDOWN_DETAIL_KEYWORDS: tuple[str, ...] = (
    "冷却",
    "充能",
    "恢复",
    "稍后",
    "等待",
    "倒计时",
    "已用完",
    "暂时无法",
)


@dataclass(frozen=True)
class HomelandBatchTimings:
    """工坊批量闭环实机标定动画等待与循环上限参数（全量经虚拟时钟注入可控）。"""

    burst_tap_interval_s: float = 0.04
    burst_settle_s: float = 0.50
    drag_duration_s: float = 0.14
    drag_steps: int = 8
    drag_gap_s: float = 0.06
    merge_wave_settle_s: float = 0.28
    order_submit_settle_s: float = 1.25
    flying_coins_retry_s: float = 0.35
    stamina_retry_delay_s: float = 0.25
    consumable_settle_s: float = 0.30
    learn_tap_settle_s: float = 0.20
    modal_close_settle_s: float = 0.40
    max_iterations: int = 160
    max_no_progress_rounds: int = 3
    max_failed_merge_blacklists: int = 12
    max_unknown_learns_per_round: int = 8
    max_flying_coin_waits: int = 4
    enable_order_bar_scroll: bool = True
    max_order_bar_scroll_steps: int = 2
    order_scroll_settle_s: float = 0.55


HomelandBatchResult = HomelandPhaseOutcome


@dataclass
class _BatchRunState:
    cur_frame: CapturedFrame
    prev_board: dict[Coord, VisionBoardCell] = field(default_factory=dict)
    last_selected: Coord | None = None
    failed_merges: set[tuple[Coord, Coord]] = field(default_factory=set)
    failed_merge_blacklists_count: int = 0
    cooldown_generators: set[Coord] = field(default_factory=set)
    bubble_coords: set[Coord] = field(default_factory=set)
    learned_cells: dict[Coord, VisionBoardCell] = field(default_factory=dict)
    reverified_cells: dict[Coord, tuple[VisionBoardCell, np.ndarray | None]] = field(
        default_factory=dict
    )
    learned_unknown_attempted: dict[Coord, np.ndarray | None] = field(
        default_factory=dict
    )
    learned_order_slots: dict[tuple[int, int, int], Any] = field(default_factory=dict)
    learned_order_empty_clicks: dict[tuple[int, int, int], int] = field(
        default_factory=dict
    )
    learned_order_attempted: set[tuple[int, int, int]] = field(default_factory=set)
    cached_orders: tuple[VisionWorkshopOrder, ...] | None = None
    cached_orders_strip: np.ndarray | None = None
    order_bar_scanned_right: bool = False
    order_bar_scroll_steps: int = 0
    evidences: list[ActionEvidence] = field(default_factory=list)
    no_progress_rounds: int = 0
    consecutive_flying_coin_waits: int = 0
    latest_stamina: int | None = None
    stamina_exhausted: bool = False
    stamina_reserve_recheck_frame_id: str | None = None
    stamina_reserve_recheck_count: int = 0
    latest_coins: int | None = None
    empty_cells: int = 0
    orders_submitted: int = 0
    coins_gained: int = 0
    merges_completed: int = 0
    cobwebs_unlocked: int = 0
    burst_taps_total: int = 0
    consumables_used_coins: int = 0
    consumables_used_bottles: int = 0
    secondary_producers_depleted: int = 0
    cooldown_generators_avoided: int = 0
    modals_recovered: int = 0
    bubbles_skipped: int = 0
    unknown_cells_learned: int = 0
    deadlock: bool = False
    stop_reason: str = ""

    @property
    def made_progress(self) -> bool:
        return bool(self.evidences)

    def invalidate_coord(self, coord: Coord) -> None:
        """坐标发生盘面变动（合并/消耗/产出/耗尽）后，失效涉及该坐标的拖拽黑名单与未知尝试缓存。"""
        if self.failed_merges:
            self.failed_merges = {
                pair
                for pair in self.failed_merges
                if pair[0] != coord and pair[1] != coord
            }
        self.learned_cells.pop(coord, None)
        self.reverified_cells.pop(coord, None)
        self.learned_unknown_attempted.pop(coord, None)

    def invalidate_after_order_submit(self) -> None:
        """交单成功后订单槽位与盘面成品均已变化，清理订单学习记录与跨圈拖拽/未知缓存。"""
        self.learned_order_slots.clear()
        self.learned_order_empty_clicks.clear()
        self.learned_order_attempted.clear()
        self.cached_orders = None
        self.cached_orders_strip = None
        self.order_bar_scanned_right = False
        self.failed_merges.clear()
        self.learned_cells.clear()
        self.reverified_cells.clear()
        self.learned_unknown_attempted.clear()

    def to_metrics(self) -> dict[str, Any]:
        return {
            "latestStamina": self.latest_stamina,
            "latestCoins": self.latest_coins,
            "emptyCells": self.empty_cells,
            "ordersSubmitted": self.orders_submitted,
            "coinsGained": self.coins_gained,
            "mergesCompleted": self.merges_completed,
            "cobwebsUnlocked": self.cobwebs_unlocked,
            "burstTapsTotal": self.burst_taps_total,
            "consumablesUsedCoins": self.consumables_used_coins,
            "consumablesUsedBottles": self.consumables_used_bottles,
            "secondaryProducersDepleted": self.secondary_producers_depleted,
            "cooldownGeneratorsAvoided": self.cooldown_generators_avoided,
            "modalsRecovered": self.modals_recovered,
            "bubblesSkipped": self.bubbles_skipped,
            "unknownCellsLearned": self.unknown_cells_learned,
            "deadlock": self.deadlock,
            "stopReason": self.stop_reason,
        }

    def make_result(
        self,
        *,
        preempted: bool = False,
        degraded_reason: str = "",
        completed_cleanly: bool = True,
        stop_reason: str = "",
    ) -> HomelandBatchResult:
        if stop_reason:
            self.stop_reason = stop_reason
        return HomelandBatchResult(
            made_progress=self.made_progress,
            evidences=tuple(self.evidences),
            preempted=preempted,
            degraded_reason=degraded_reason,
            completed_cleanly=completed_cleanly,
            summary=self.build_summary(),
            latest_frame=self.cur_frame,
            metrics=self.to_metrics(),
        )

    def build_summary(self) -> str:
        parts: list[str] = []
        if self.orders_submitted > 0:
            coin_txt = (
                f"（+{self.coins_gained} 家园币）" if self.coins_gained > 0 else ""
            )
            parts.append(f"交单 {self.orders_submitted} 单{coin_txt}")
        if self.merges_completed > 0:
            parts.append(f"合成 {self.merges_completed} 对")
        if self.cobwebs_unlocked > 0:
            parts.append(f"解格 {self.cobwebs_unlocked} 处")
        if self.burst_taps_total > 0:
            parts.append(f"连点 {self.burst_taps_total} 下")
        if self.consumables_used_coins > 0:
            parts.append(f"收币道具 {self.consumables_used_coins} 个")
        if self.consumables_used_bottles > 0:
            parts.append(f"用体力瓶 {self.consumables_used_bottles} 瓶")
        st_txt = "--" if self.latest_stamina is None else str(self.latest_stamina)
        cn_txt = "--" if self.latest_coins is None else str(self.latest_coins)
        tail = f"工坊体力 {st_txt} / 家园币 {cn_txt} / 空位 {self.empty_cells}"
        if parts:
            return f"{'、'.join(parts)}（{tail}）"
        if self.deadlock:
            return f"棋盘满盘死锁安全撤退（{tail}）"
        if self.stop_reason == "empty_cells_reserved":
            return f"棋盘空位已达安全预留线停止产出（{tail}）"
        return f"工坊巡检收尾（{tail}）"


def resolve_homeland_override_dir(ctx: TaskExecutionContext) -> Path | None:
    """从运行端口的 `vision.template_store.override_dir` 解析工坊专属热覆盖目录。"""
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None
    tpl_store = getattr(vision, "template_store", None) if vision is not None else None
    base_override_dir = (
        getattr(tpl_store, "override_dir", None) if tpl_store is not None else None
    )
    if base_override_dir is None:
        return None
    return Path(base_override_dir) / "homeland_items"


def resolve_homeland_icon_store(
    ctx: TaskExecutionContext,
    provided: HomelandIconStore | None,
) -> HomelandIconStore:
    """解析工坊四变体图标库：显式注入优先，其次对齐 `template_store.override_dir / 'homeland_items'`。"""
    if provided is not None:
        return provided
    override_dir = resolve_homeland_override_dir(ctx)
    if override_dir is not None:
        return HomelandIconStore(override_dir=override_dir)
    return HomelandIconStore()


def _resolve_cobweb_cache(
    ctx: TaskExecutionContext,
    provided: HomelandCobwebCache | None,
) -> HomelandCobwebCache:
    if provided is not None:
        return provided
    sink = getattr(ctx, "sink", None)
    store = getattr(sink, "store", None) if sink is not None else None
    account_id = getattr(ctx, "account_id", None)
    if (
        store is not None
        and account_id is not None
        and callable(getattr(store, "get_homeland_cobweb_cache", None))
    ):
        return HomelandCobwebCache(store=store, account_id=int(account_id))
    return HomelandCobwebCache()


def _ready_tray_index_from_button(
    ready_btn: tuple[float, float] | None,
    orders: tuple[VisionWorkshopOrder, ...] = (),
) -> int | None:
    if ready_btn is None:
        return None
    bx = ready_btn[0]
    dynamic_bounds = [
        (o.tray_index, o.tray_x1, o.tray_x2) for o in orders if o.tray_x2 > o.tray_x1
    ]
    if dynamic_bounds:
        for tidx, x1, x2 in dynamic_bounds:
            if x1 - 15 <= bx <= x2 + 15:
                return tidx
        best_dyn = min(dynamic_bounds, key=lambda b: abs(bx - (b[1] + b[2]) / 2.0))
        return best_dyn[0]
    for spec in ORDER_TRAY_SPECS:
        if spec.x1 - 15 <= bx <= spec.x2 + 15:
            return spec.tray_index
    best = min(ORDER_TRAY_SPECS, key=lambda s: abs(bx - (s.x1 + s.x2) / 2.0))
    return best.tray_index


def _is_diamond_bubble_hazard(hz: Any) -> bool:
    if str(getattr(hz, "kind", "") or "") == "homeland_diamond_bubble":
        return True
    zone_name = str(getattr(hz, "zone_name", "") or "")
    return zone_name == "homeland_diamond_bubble" or zone_name.endswith(
        ":homeland_diamond_bubble"
    )


def _mark_diamond_bubble_cells(
    hazards: tuple[Any, ...],
    state: _BatchRunState,
) -> None:
    for hz in hazards:
        if not _is_diamond_bubble_hazard(hz):
            continue
        for r in range(9):
            for c in range(7):
                cx, cy = cell_center(r, c)
                if hz.x1 <= cx <= hz.x2 and hz.y1 <= cy <= hz.y2:
                    if (r, c) not in state.bubble_coords:
                        state.bubble_coords.add((r, c))
                        state.bubbles_skipped += 1


def _build_solver_state(
    snap: WorkshopFrameSnapshot,
    state: _BatchRunState,
) -> WorkshopBoardState:
    solver_cells: dict[Coord, SolverBoardCell] = {}
    if snap.board is not None:
        for rc, vcell in snap.board.cells.items():
            if rc in state.bubble_coords or vcell.kind == "BUBBLE":
                solver_cells[rc] = SolverBoardCell(
                    row=vcell.row,
                    col=vcell.col,
                    kind="BUBBLE",
                    name=vcell.name,
                    level=vcell.level,
                )
            else:
                solver_cells[rc] = SolverBoardCell(
                    row=vcell.row,
                    col=vcell.col,
                    kind=vcell.kind,
                    name=vcell.name,
                    level=vcell.level,
                    has_check=vcell.has_check,
                    has_lightning=vcell.has_lightning,
                    on_cooldown=(rc in state.cooldown_generators),
                )

    ready_tray_idx = _ready_tray_index_from_button(snap.ready_order_button, snap.orders)
    solver_orders: list[SolverWorkshopOrder] = []
    seen_trays: set[int] = set()
    for order in snap.orders:
        seen_trays.add(order.tray_index)
        items = tuple(
            SolverOrderItem(name=it.name, level=it.level, checked=it.checked)
            for it in order.items
        )
        solver_orders.append(
            SolverWorkshopOrder(
                tray_index=order.tray_index,
                items=items,
                reward=order.reward,
                ready=(
                    ready_tray_idx is not None and order.tray_index == ready_tray_idx
                ),
                unmatched_count=len(order.unmatched_slots),
                has_bonus_reward=order.has_bonus_reward,
            )
        )
    if ready_tray_idx is not None and ready_tray_idx not in seen_trays:
        solver_orders.append(
            SolverWorkshopOrder(
                tray_index=ready_tray_idx, items=(), reward=0, ready=True
            )
        )

    effective_stamina = (
        0
        if state.stamina_exhausted
        else (snap.stamina if snap.stamina is not None else state.latest_stamina)
    )
    return WorkshopBoardState(
        cells=solver_cells,
        orders=tuple(solver_orders),
        stamina=effective_stamina,
        failed_merges=frozenset(state.failed_merges),
    )


_STAMINA_IDLE_MAX_EXPECTED_DROP: int = 5
_STAMINA_BURST_DROP_TOLERANCE: int = 3
_STAMINA_UPSCALE_MIN_STD: float = 3.0
_MAX_STAMINA_RESERVE_RECHECKS: int = 2


def _is_suspicious_stamina_drop(
    observed: int | None,
    baseline: int | None,
    *,
    max_expected_drop: int,
) -> bool:
    """判定工坊体力单帧读数是否相对基线发生物理不可能的异常暴跌（如将 44 漏位读成 4）。"""
    if observed is None or baseline is None:
        return False
    return (baseline - observed) > max(0, int(max_expected_drop))


def _reconcile_stamina_1x_2x(
    val_1x: int | None,
    val_2x: int | None,
    *,
    baseline: int | None,
    max_expected_drop: int,
) -> int | None:
    """融合 1x 原图与 2x 双三次放大体力 OCR 读数，优先恢复 1x 漏位丢字。"""
    if val_2x is None:
        return val_1x
    if val_1x is None or val_1x == val_2x:
        return val_2x
    if baseline is not None:
        lo = max(0, baseline - max(0, int(max_expected_drop)))
        hi = baseline + 2
        ok_1x = lo <= val_1x <= hi
        ok_2x = lo <= val_2x <= hi
        if ok_2x and not ok_1x:
            return val_2x
        if ok_1x and not ok_2x:
            return val_1x
    s1, s2 = str(val_1x), str(val_2x)
    if val_2x > val_1x and s1 in s2:
        return val_2x
    return val_2x


def _read_stamina_with_2x_fallback(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    val_1x: int | None,
    baseline: int | None,
    max_expected_drop: int,
    reserve: int = 0,
) -> int | None:
    """对非纯色真实帧在漏读、触及保留线或异常暴跌时追加 2x 放大 OCR 补读。"""
    needs_upscale = (
        val_1x is None
        or val_1x <= reserve
        or _is_suspicious_stamina_drop(
            val_1x, baseline, max_expected_drop=max_expected_drop
        )
    )
    if not needs_upscale:
        return val_1x
    patch = crop_ref(frame.frame_bgr, *WORKSHOP_STAMINA_ROI)
    if patch.size == 0 or float(np.std(patch)) < _STAMINA_UPSCALE_MIN_STD:
        return val_1x
    lines_2x = ocr_roi(
        ctx,
        frame,
        WORKSHOP_STAMINA_ROI,
        roi_name="homeland_stamina_2x",
        scale=2.0,
    )
    val_2x = parse_stamina_from_ocr_lines(lines_2x)
    return _reconcile_stamina_1x_2x(
        val_1x,
        val_2x,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
    )


def _retry_stamina_ocr_once(
    ctx: TaskExecutionContext,
    state: _BatchRunState,
    *,
    timings: HomelandBatchTimings,
    also_read_coins: bool = False,
    baseline: int | None = None,
    max_expected_drop: int = _STAMINA_IDLE_MAX_EXPECTED_DROP,
    reserve: int = 0,
    commit_state: bool = True,
) -> tuple[int | None, int | None, CapturedFrame | None, bool]:
    """工坊体力 OCR 瞬时漏读或异常暴跌时等待后重新截帧再 OCR 一遍（非纯色帧附带 2x 放大补读）。

    返回 `(retry_stamina, retry_coins, retry_frame, preempted)`。
    """
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return None, None, None, True
    if sleep_preemptible(ctx, timings.stamina_retry_delay_s):
        return None, None, None, True

    retry_frame = capture_frame(ctx)
    retry_ocr = make_ctx_ocr_fn(ctx, retry_frame)
    retry_1x = read_stamina(retry_frame.frame_bgr, ocr_roi_fn=retry_ocr)
    retry_stamina = _read_stamina_with_2x_fallback(
        ctx,
        retry_frame,
        val_1x=retry_1x,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
    )
    retry_coins = (
        read_coins(retry_frame.frame_bgr, ocr_roi_fn=retry_ocr)
        if also_read_coins
        else None
    )
    if commit_state and retry_stamina is not None:
        state.latest_stamina = retry_stamina
        state.cur_frame = retry_frame
    if retry_coins is not None:
        state.latest_coins = retry_coins
    return retry_stamina, retry_coins, retry_frame, False


def _confirm_stamina_reading(
    ctx: TaskExecutionContext,
    state: _BatchRunState,
    *,
    frame: CapturedFrame,
    raw_stamina: int | None,
    baseline: int | None,
    max_expected_drop: int,
    reserve: int,
    timings: HomelandBatchTimings,
    also_read_coins: bool = False,
    allow_retry: bool = True,
    fallback_on_unconfirmed_drop: int | None = None,
) -> tuple[int | None, int | None, CapturedFrame, bool]:
    """核验顶部工坊体力读数：2x 放大补读 + 漏读/物理异常暴跌时重截帧复核。

    返回 `(verified_stamina, retry_coins, verified_frame, preempted)`。
    """
    val = _read_stamina_with_2x_fallback(
        ctx,
        frame,
        val_1x=raw_stamina,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
    )
    is_drop = _is_suspicious_stamina_drop(
        val, baseline, max_expected_drop=max_expected_drop
    )
    if not allow_retry or (val is not None and not is_drop):
        return val, None, frame, False

    retry_stamina, retry_coins, retry_frame, retry_preempted = _retry_stamina_ocr_once(
        ctx,
        state,
        timings=timings,
        also_read_coins=also_read_coins,
        baseline=baseline,
        max_expected_drop=max_expected_drop,
        reserve=reserve,
        commit_state=False,
    )
    if retry_preempted:
        return val, None, frame, True

    if val is None:
        if retry_stamina is not None and retry_frame is not None:
            state.latest_stamina = retry_stamina
            state.cur_frame = retry_frame
            return retry_stamina, retry_coins, retry_frame, False
        return None, retry_coins, frame, False

    # 首帧触发了物理不可能的异常暴跌（如 45 -> 4）：
    # 1) 重截帧恢复至合理范围 -> 采信重截帧；
    # 2) 两帧独立截帧读数一致（<= 2 误差，如人工退让期间手动消耗了体力）-> 采信真实新值；
    # 3) 重截帧仍漏读或与首帧矛盾 -> 拒收单帧暴跌脏值，回退安全基线。
    if retry_stamina is not None and retry_frame is not None:
        retry_is_drop = _is_suspicious_stamina_drop(
            retry_stamina, baseline, max_expected_drop=max_expected_drop
        )
        if not retry_is_drop or abs(retry_stamina - val) <= 2:
            state.latest_stamina = retry_stamina
            state.cur_frame = retry_frame
            return retry_stamina, retry_coins, retry_frame, False
    safe_fallback = (
        fallback_on_unconfirmed_drop
        if fallback_on_unconfirmed_drop is not None
        else baseline
    )
    return safe_fallback, retry_coins, frame, False


def _recover_unexpected_modal(
    ctx: TaskExecutionContext,
    state: _BatchRunState,
    snap: WorkshopFrameSnapshot,
    *,
    label_prefix: str,
) -> tuple[bool, bool]:
    """安全关闭工坊内意外模态弹窗。返回 `(recovered_to_workshop, preempted)`。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return False, True

    safety_kind: HomelandModalKind = (
        snap.modal.kind if snap.modal.kind != "none" else "unknown_modal"
    )
    closed_frame = close_homeland_modal(
        ctx,
        state.cur_frame,
        modal_kind=safety_kind,
        close_pt=snap.modal.close_pt,
        label_prefix=label_prefix,
    )
    state.cur_frame = closed_frame
    state.last_selected = None
    post_ver = verify_workshop_frame(ctx, closed_frame)
    post_modal = detect_modal(
        closed_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, closed_frame)
    )
    if post_ver.verified and not post_modal.is_open:
        state.modals_recovered += 1
        return True, False
    return False, False


def _learn_single_unknown_cell(
    ctx: TaskExecutionContext,
    board_cells: dict[Coord, VisionBoardCell],
    rc: Coord,
    state: _BatchRunState,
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


def _apply_learned_cells_fallback(
    board: Any,
    state: _BatchRunState,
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


def _unknown_learn_sort_key(
    board_cells: dict[Coord, VisionBoardCell],
    rc: Coord,
) -> tuple[int, int, int]:
    """待学习坐标排序键：非网状未知格优先于未知网状格，同类按行列顺序确定性排序。"""
    cell = board_cells.get(rc)
    is_cobweb = 1 if (cell is not None and cell.kind == "COBWEB") else 0
    return (is_cobweb, rc[0], rc[1])


def _is_coord_attempt_skipped(
    rc: Coord,
    cur_sig: np.ndarray | None,
    state: _BatchRunState,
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


def _has_learnable_non_cobweb_unknowns(
    snap: WorkshopFrameSnapshot,
    state: _BatchRunState,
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
        if not _is_coord_attempt_skipped(rc, cell.patch_sig, state):
            return True
    return False


def _learn_unknown_cells_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: _BatchRunState,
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
        key=lambda rc: _unknown_learn_sort_key(snap.board.cells, rc),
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
        if _is_coord_attempt_skipped(rc, cur_sig, state):
            continue
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return True, learned_this_round

        outcome = _learn_single_unknown_cell(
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


def _learn_single_order_slot(
    ctx: TaskExecutionContext,
    slot: Any,
    state: _BatchRunState,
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


def _learn_unmatched_orders_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: _BatchRunState,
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
                from backend.engine.modules.island._homeland_vision import (
                    WorkshopOrderItem,
                )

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
            learned, modal_opened, open_clicked = _learn_single_order_slot(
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


def _order_strip_crop(frame_bgr: np.ndarray) -> np.ndarray | None:
    if frame_bgr.ndim == 3 and frame_bgr.shape[0] >= 395 and frame_bgr.shape[1] >= 875:
        return frame_bgr[220:395, 20:875]
    return None


def _order_strip_diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def _scan_right_orders_for_priority_if_needed(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    state: _BatchRunState,
    *,
    icon_store: HomelandIconStore,
    solver_cfg: WorkshopSolverConfig,
    timings: HomelandBatchTimings,
) -> bool:
    """当前视野无就绪可交订单且无多报酬订单时，安全右滑订单栏探测隐藏的高优多报酬/可交订单。

    - 仅走 `homeland_context_drag` 沿安全托盘带（y=345）水平滑动，完全避开顶栏钻石与右上角购物车；
    - 一旦在右侧视野发现就绪可交订单或多报酬订单，即停留在当前滑动视野供求解器直接处理；
    - 若滑到底仍无高优订单，则自动滚回最左侧初始位，并标记本轮已巡检避免反复空滑。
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

    init_strip = _order_strip_crop(state.cur_frame.frame_bgr)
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
        nxt_strip = _order_strip_crop(nxt_frame.frame_bgr)
        if _order_strip_diff(prev_strip, nxt_strip) < 4.0:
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
            back_strip = _order_strip_crop(back_frame.frame_bgr)
            if _order_strip_diff(back_prev, back_strip) < 4.0:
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
        cur_strip = _order_strip_crop(state.cur_frame.frame_bgr)
        state.cached_orders = snap.orders
        state.cached_orders_strip = cur_strip.copy() if cur_strip is not None else None
        state.order_bar_scroll_steps = 0

    state.order_bar_scanned_right = True
    return False


def _execute_submit_order(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: SubmitOrderAction,
    state: _BatchRunState,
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


def _execute_use_consumable(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: UseConsumableAction,
    state: _BatchRunState,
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


def _reverify_failed_merge_cell(
    ctx: TaskExecutionContext,
    rc: Coord,
    state: _BatchRunState,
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


def _execute_merge_wave(
    ctx: TaskExecutionContext,
    action: MergeWaveAction,
    state: _BatchRunState,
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
        if _reverify_failed_merge_cell(ctx, rc, state, timings=timings):
            return False, True

    if ok_merges <= 0:
        if (
            newly_blacklisted > 0
            and state.failed_merge_blacklists_count
            < timings.max_failed_merge_blacklists
        ):
            # 新增失败合并对黑名单（及详情栏校真）属于状态收敛避让，不计入致命 no_progress_cap，
            # 避免盘面 3 格冲突三角在拉黑完成前就中止整轮工坊并锁死剩余体力。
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


def _detect_generator_cooldown_after_dry_burst(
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
    has_cd_kw = any(kw in text_blob for kw in _COOLDOWN_DETAIL_KEYWORDS)
    no_lightning = not has_lightning_bolt(check_frame.frame_bgr, pr, pc)
    return (has_cd_kw or no_lightning), check_frame


def _recover_burst_modal(
    ctx: TaskExecutionContext,
    state: _BatchRunState,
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
    recovered, preempted = _recover_unexpected_modal(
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


def _execute_burst_tap(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    action: BurstTapAction,
    state: _BatchRunState,
    *,
    timings: HomelandBatchTimings,
    empty_reserve: int = DEFAULT_BURST_EMPTY_RESERVE,
    stamina_reserve: int = 0,
) -> tuple[bool, bool]:
    """每批点击生成器前强制实时截帧核查棋盘空位，扣除安全预留空位后连点 K 下并验真落位。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return False, True

    prev_empty_cells = state.empty_cells
    if prev_empty_cells <= 0:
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
        recovered, preempted, _ = _recover_burst_modal(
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
        # 实时空位不足以保留安全缓冲：零点击短路并刷新基线，交由主循环用最新实时帧重算（先合并腾格或安全收尾）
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

    # 连点期间若弹出意外模态弹窗（工坊体力不足/系统提示等），先安全关窗再重读状态
    modal_interrupted = False
    modal_recovered = False
    hit_buy_stamina_modal = False
    post_modal = detect_modal(
        after_frame.frame_bgr, ocr_roi_fn=make_ctx_ocr_fn(ctx, after_frame)
    )
    if post_modal.is_open:
        modal_interrupted = True
        modal_recovered, preempted, hit_buy_stamina_modal = _recover_burst_modal(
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

    after_ocr = make_ctx_ocr_fn(ctx, after_frame)
    raw_stamina_after = read_stamina(after_frame.frame_bgr, ocr_roi_fn=after_ocr)
    empty_after_probe = count_empty_board_cells(after_frame.frame_bgr)
    est_fallback_after = (
        max(
            0, stamina_before - max(taps_sent, max(0, empty_before - empty_after_probe))
        )
        if stamina_before is not None
        else None
    )
    stamina_after, _, after_frame, retry_preempted = _confirm_stamina_reading(
        ctx,
        state,
        frame=after_frame,
        raw_stamina=raw_stamina_after,
        baseline=stamina_before,
        max_expected_drop=taps_sent + _STAMINA_BURST_DROP_TOLERANCE,
        reserve=stamina_reserve,
        timings=timings,
        allow_retry=(
            not hit_buy_stamina_modal and (not modal_interrupted or modal_recovered)
        ),
        fallback_on_unconfirmed_drop=est_fallback_after,
    )
    if retry_preempted:
        return False, True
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
        # 次级生成器（如 5 级海水过滤器）耗尽消失：立即移除盘面记录以便求解器切换打捞网补造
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
        state.evidences.append(
            ActionEvidence(
                kind="homeland_burst_tap",
                summary=(
                    f"批量连点 {action.producer_name} {taps_sent} 下"
                    f"（消耗工坊体力 {stamina_spent}，产出 {cells_filled} 格"
                    f"{'，生成器耗尽消失' if producer_emptied else ''}）"
                ),
                before=f"stamina={stamina_before},empty={empty_before}",
                after=f"stamina={stamina_after},empty={empty_after}",
                delta=max(1, cells_filled, stamina_spent),
                frame_id=after_frame.frame_id,
            )
        )
        return True, False

    # 连点期间若被意外模态弹窗遮挡，仅当圈关闭恢复重试，严禁误把生成器拉入本轮冷却集合
    if modal_interrupted:
        return True, False

    # 未选中生成器仅连点 1 下时，首击可能仅完成选中而不触发产出；在冷却判定前确认仍满足空位预留后再补点 1 下并复核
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
                recovered, preempted, _ = _recover_burst_modal(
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
            retry_ocr = make_ctx_ocr_fn(ctx, after_frame)
            raw_retry_stamina = read_stamina(
                after_frame.frame_bgr, ocr_roi_fn=retry_ocr
            )
            est_retry_fallback = (
                max(0, stamina_before - 1) if stamina_before is not None else None
            )
            stamina_after, _, after_frame, retry_preempted = _confirm_stamina_reading(
                ctx,
                state,
                frame=after_frame,
                raw_stamina=raw_retry_stamina,
                baseline=stamina_before,
                max_expected_drop=1 + _STAMINA_BURST_DROP_TOLERANCE,
                reserve=stamina_reserve,
                timings=timings,
                allow_retry=True,
                fallback_on_unconfirmed_drop=est_retry_fallback,
            )
            if retry_preempted:
                return False, True
            empty_after = count_empty_board_cells(after_frame.frame_bgr)
            producer_emptied = is_empty_cell(after_frame.frame_bgr, pr, pc)
            cells_filled = max(0, empty_before - empty_after)
            if stamina_after is not None:
                state.latest_stamina = stamina_after
            elif stamina_before is not None and (cells_filled > 0 or producer_emptied):
                stamina_after = max(0, stamina_before - max(1, cells_filled))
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
                state.burst_taps_total += 1
                state.evidences.append(
                    ActionEvidence(
                        kind="homeland_burst_tap",
                        summary=(
                            f"批量连点 {action.producer_name} 1 下（首击选中后补点产出，"
                            f"消耗工坊体力 {stamina_spent}，产出 {cells_filled} 格"
                            f"{'，生成器耗尽消失' if producer_emptied else ''}）"
                        ),
                        before=f"stamina={stamina_before},empty={empty_before}",
                        after=f"stamina={stamina_after},empty={empty_after}",
                        delta=max(1, cells_filled, stamina_spent),
                        frame_id=after_frame.frame_id,
                    )
                )
                return True, False

    # 连点既未耗体又未产出 -> 读详情栏判定生成器冷却并临时加入本轮 cooldown_generators 避让
    is_cd, check_frame = _detect_generator_cooldown_after_dry_burst(
        ctx, after_frame, (pr, pc), timings=timings
    )
    state.cur_frame = check_frame
    if is_cd:
        if (pr, pc) not in state.cooldown_generators:
            state.cooldown_generators.add((pr, pc))
            state.cooldown_generators_avoided += 1
        return True, False  # 已识别冷却避让，不算无进展卡死，允许下轮立刻切换其他生成器

    return False, False


def _build_solver_config(settings: Any) -> WorkshopSolverConfig:
    return WorkshopSolverConfig(
        auto_compose=bool(getattr(settings, "auto_compose", False)),
        stamina_reserve=int(getattr(settings, "stamina_reserve", 10)),
        submit_orders=bool(getattr(settings, "submit_orders", False)),
        use_stamina_bottles=bool(getattr(settings, "use_stamina_bottles", False)),
        bottle_level=int(getattr(settings, "bottle_level", 5)),
        use_coins=bool(getattr(settings, "use_coins", False)),
        coin_level=int(getattr(settings, "coin_level", 5)),
    )


def _dispatch_plan(
    ctx: TaskExecutionContext,
    snap: WorkshopFrameSnapshot,
    plan: WorkshopPlan,
    state: _BatchRunState,
    *,
    solver_cfg: WorkshopSolverConfig,
    cobweb_cache: HomelandCobwebCache,
    timings: HomelandBatchTimings,
) -> tuple[bool, bool]:
    if plan.kind == "submit_order" and plan.submit_order is not None:
        return _execute_submit_order(
            ctx, snap, plan.submit_order, state, timings=timings
        )
    if plan.kind == "use_consumable" and plan.use_consumable is not None:
        return _execute_use_consumable(
            ctx,
            snap,
            plan.use_consumable,
            state,
            solver_cfg=solver_cfg,
            timings=timings,
        )
    if plan.kind == "merge_wave" and plan.merge_wave is not None:
        return _execute_merge_wave(
            ctx,
            plan.merge_wave,
            state,
            cobweb_cache=cobweb_cache,
            timings=timings,
        )
    if plan.kind == "burst_tap" and plan.burst_tap is not None:
        return _execute_burst_tap(
            ctx,
            snap,
            plan.burst_tap,
            state,
            timings=timings,
            empty_reserve=solver_cfg.burst_empty_reserve,
            stamina_reserve=solver_cfg.stamina_reserve,
        )
    return False, False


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
    eff_cache = _resolve_cobweb_cache(ctx, cobweb_cache)
    eff_catalog = catalog if catalog is not None else get_default_homeland_chains()
    eff_timings = timings if timings is not None else HomelandBatchTimings()
    solver_cfg = _build_solver_config(settings)

    state = _BatchRunState(cur_frame=frame)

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
        _mark_diamond_bubble_cells(ver.hazards, state)

        # 未交单且顶部订单托盘条带像素几乎未变（含额外报酬胶囊、奖励数字与绿勾无变化）且无未学槽位时，复用上轮订单识别，免 3 次奖励 OCR
        cur_bgr = state.cur_frame.frame_bgr
        cur_order_strip = _order_strip_crop(cur_bgr)
        reuse_cached_orders = False
        if cur_order_strip is not None:
            if (
                not ver.modal_open
                and state.cached_orders is not None
                and state.cached_orders_strip is not None
                and state.cached_orders_strip.shape == cur_order_strip.shape
                and not any(o.unmatched_slots for o in state.cached_orders)
            ):
                strip_diff = _order_strip_diff(
                    cur_order_strip, state.cached_orders_strip
                )
                # 纯色合成测试帧（方差极低）不走像素差分复用，确保离线测试可编程 OCR 每次生效
                if strip_diff < 1.5 and float(np.std(cur_order_strip)) >= 5.0:
                    reuse_cached_orders = True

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
            and not _is_suspicious_stamina_drop(
                snap.stamina,
                prev_stamina_baseline,
                max_expected_drop=_STAMINA_IDLE_MAX_EXPECTED_DROP,
            )
        ):
            state.latest_stamina = snap.stamina
        if snap.coins is not None:
            state.latest_coins = snap.coins

        # 2. 意外模态弹窗恢复（安全关闭并重读工坊体力与门禁）
        if snap.modal.is_open or ver.modal_open:
            recovered, preempted = _recover_unexpected_modal(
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

        # 4. 蓝色飞币粒子动画残留期等待后再稳定扫描（带连续等待上限 + 帧间静止放行，防静态蓝色家园币/棋子无限空转）
        if (
            snap.flying_coins_active
            and state.consecutive_flying_coin_waits < eff_timings.max_flying_coin_waits
        ):
            prev_bgr = state.cur_frame.frame_bgr
            if sleep_preemptible(ctx, eff_timings.flying_coins_retry_s):
                return state.make_result(
                    preempted=True, completed_cleanly=False, stop_reason="preempted"
                )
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
                # 连续两帧飞行道与棋盘静止无粒子位移：判定为静态蓝色棋子/家园币，立即停止等待并正常执行
                state.consecutive_flying_coin_waits = eff_timings.max_flying_coin_waits
            else:
                state.consecutive_flying_coin_waits += 1
            continue
        if not snap.flying_coins_active:
            state.consecutive_flying_coin_waits = 0

        # 4.5 干净在场态下顶部工坊体力 OCR 瞬时漏读、触发保留线或相对上轮基线发生异常暴跌时，
        #     执行 2x 放大补读与独立重截帧复核（同步补读缺失家园币），杜绝单帧丢位（如 44->4）污染状态
        if not state.stamina_exhausted:
            verified_stamina, retry_coins, _, retry_preempted = (
                _confirm_stamina_reading(
                    ctx,
                    state,
                    frame=state.cur_frame,
                    raw_stamina=snap.stamina,
                    baseline=prev_stamina_baseline,
                    max_expected_drop=_STAMINA_IDLE_MAX_EXPECTED_DROP,
                    reserve=solver_cfg.stamina_reserve,
                    timings=eff_timings,
                    also_read_coins=(snap.coins is None),
                    allow_retry=True,
                    fallback_on_unconfirmed_drop=prev_stamina_baseline,
                )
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

        # 5. 更新空位计数与网状格解锁记录
        learned_this_round = 0
        board_frame = state.cur_frame
        if snap.board is not None:
            _apply_learned_cells_fallback(snap.board, state)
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
                learn_preempted, learned_this_round = _learn_unknown_cells_if_needed(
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
        if _scan_right_orders_for_priority_if_needed(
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
            updated_orders, preempted = _learn_unmatched_orders_if_needed(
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

        # 6.5 若学习阶段点击更新了实时帧，进入求解器前以最新帧重扫盘面与实测空地数，杜绝拿陈旧快照下发 burst_tap
        if snap.board is not None and state.cur_frame is not board_frame:
            refreshed_board = recognize_board(
                state.cur_frame.frame_bgr,
                icon_store=eff_store,
                cobweb_cache=eff_cache,
                prev_board=snap.board.cells,
            )
            if state.bubble_coords:
                refreshed_board.unknown_coords = [
                    rc
                    for rc in refreshed_board.unknown_coords
                    if rc not in state.bubble_coords
                ]
                refreshed_board.stats.unknown_count = len(
                    refreshed_board.unknown_coords
                )
            _apply_learned_cells_fallback(refreshed_board, state)
            snap.board = refreshed_board
            state.empty_cells = sum(
                1 for cell in refreshed_board.cells.values() if cell.kind == "EMPTY"
            )
            state.cobwebs_unlocked += len(refreshed_board.unlocked_cobweb_coords)
            state.prev_board = dict(refreshed_board.cells)

        # 7. 纯领域求解下一步动作
        board_state = _build_solver_state(snap, state)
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
            # 触发 stamina_reserved 准备提前收尾（且非真实买体弹窗耗尽）前，
            # 强制独立重截帧 + 2x 放大复核一次，彻底杜绝首帧/单帧丢位（如 44->4）误退并误锁 10h 冷却
            if (
                plan.noop is not None
                and plan.noop.stamina_reserved
                and not state.stamina_exhausted
                and state.stamina_reserve_recheck_frame_id != state.cur_frame.frame_id
                and state.stamina_reserve_recheck_count < _MAX_STAMINA_RESERVE_RECHECKS
            ):
                recheck_stamina, _, recheck_frame, recheck_preempted = (
                    _retry_stamina_ocr_once(
                        ctx,
                        state,
                        timings=eff_timings,
                        baseline=state.latest_stamina,
                        max_expected_drop=_STAMINA_IDLE_MAX_EXPECTED_DROP,
                        reserve=solver_cfg.stamina_reserve,
                        commit_state=False,
                    )
                )
                if recheck_preempted:
                    return state.make_result(
                        preempted=True, completed_cleanly=False, stop_reason="preempted"
                    )
                state.stamina_reserve_recheck_count += 1
                if recheck_frame is not None:
                    state.cur_frame = recheck_frame
                state.stamina_reserve_recheck_frame_id = state.cur_frame.frame_id
                if recheck_stamina is not None:
                    state.latest_stamina = recheck_stamina
                    if recheck_stamina > solver_cfg.stamina_reserve:
                        continue
            return state.make_result(
                completed_cleanly=True,
                stop_reason=(plan.noop.reason if plan.noop is not None else "noop"),
            )

        # 当轮仍有未学完的新普通棋子且本轮已取得学习进展时，禁止拿残缺盘面继续盲目连点生成器
        if (
            plan.kind == "burst_tap"
            and learned_this_round > 0
            and _has_learnable_non_cobweb_unknowns(snap, state)
        ):
            continue

        progressed, preempted = _dispatch_plan(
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
                # 连续无进展中止属于异常保护而非自然收敛，绝不提前写入 10 小时持久化冷却
                return state.make_result(
                    completed_cleanly=False, stop_reason="no_progress_cap"
                )

    # 跑满 max_iterations 上限时未达 noop/deadlock 自然收敛（仍可能存在可消耗工坊体力或未完结工作），
    # 返回 completed_cleanly=False，绝不提前写入 10 小时持久化冷却，待下次唤醒继续收尾。
    return state.make_result(
        completed_cleanly=False, stop_reason="max_iterations_reached"
    )


__all__ = [
    "HomelandBatchResult",
    "HomelandBatchTimings",
    "resolve_homeland_icon_store",
    "resolve_homeland_override_dir",
    "run_homeland_workshop_batch_phase",
]
