"""家园工坊批处理运行状态、动画节拍参数、求解状态投影与模态恢复（`island.homeland.batch_state`）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island.homeland.safety import (
    HomelandModalKind,
    HomelandPhaseOutcome,
    close_homeland_modal,
    make_ctx_ocr_fn,
    verify_workshop_frame,
)
from backend.engine.modules.island.homeland.solver import (
    BoardCell as SolverBoardCell,
    Coord,
    OrderItem as SolverOrderItem,
    WorkshopBoardState,
    WorkshopOrder as SolverWorkshopOrder,
    WorkshopSolverConfig,
)
from backend.engine.modules.island.homeland.templates import HomelandIconStore
from backend.engine.modules.island.homeland.vision import (
    ORDER_TRAY_SPECS,
    BoardCell as VisionBoardCell,
    WorkshopFrameSnapshot,
    WorkshopOrder as VisionWorkshopOrder,
    cell_center,
    detect_modal,
)
from backend.engine.modules.island.homeland.web_cache import HomelandCobwebCache
from backend.engine.shared.vision_io import raise_if_interrupted
from backend.vision.ports import CapturedFrame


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
class BatchRunState:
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


def resolve_cobweb_cache(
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


def ready_tray_index_from_button(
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


def is_diamond_bubble_hazard(hz: Any) -> bool:
    if str(getattr(hz, "kind", "") or "") == "homeland_diamond_bubble":
        return True
    zone_name = str(getattr(hz, "zone_name", "") or "")
    return zone_name == "homeland_diamond_bubble" or zone_name.endswith(
        ":homeland_diamond_bubble"
    )


def mark_diamond_bubble_cells(
    hazards: tuple[Any, ...],
    state: BatchRunState,
) -> None:
    for hz in hazards:
        if not is_diamond_bubble_hazard(hz):
            continue
        for r in range(9):
            for c in range(7):
                cx, cy = cell_center(r, c)
                if hz.x1 <= cx <= hz.x2 and hz.y1 <= cy <= hz.y2:
                    if (r, c) not in state.bubble_coords:
                        state.bubble_coords.add((r, c))
                        state.bubbles_skipped += 1


def build_solver_state(
    snap: WorkshopFrameSnapshot,
    state: BatchRunState,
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

    ready_tray_idx = ready_tray_index_from_button(snap.ready_order_button, snap.orders)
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


def build_solver_config(settings: Any) -> WorkshopSolverConfig:
    return WorkshopSolverConfig(
        auto_compose=bool(getattr(settings, "auto_compose", False)),
        stamina_reserve=int(getattr(settings, "stamina_reserve", 10)),
        submit_orders=bool(getattr(settings, "submit_orders", False)),
        use_stamina_bottles=bool(getattr(settings, "use_stamina_bottles", False)),
        bottle_level=int(getattr(settings, "bottle_level", 5)),
        use_coins=bool(getattr(settings, "use_coins", False)),
        coin_level=int(getattr(settings, "coin_level", 5)),
    )


def order_strip_crop(frame_bgr: np.ndarray) -> np.ndarray | None:
    if frame_bgr.ndim == 3 and frame_bgr.shape[0] >= 395 and frame_bgr.shape[1] >= 875:
        return frame_bgr[220:395, 20:875]
    return None


def order_strip_diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def recover_unexpected_modal(
    ctx: TaskExecutionContext,
    state: BatchRunState,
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


__all__ = [
    "BatchRunState",
    "HomelandBatchResult",
    "HomelandBatchTimings",
    "build_solver_config",
    "build_solver_state",
    "is_diamond_bubble_hazard",
    "mark_diamond_bubble_cells",
    "order_strip_crop",
    "order_strip_diff",
    "ready_tray_index_from_button",
    "recover_unexpected_modal",
    "resolve_cobweb_cache",
    "resolve_homeland_icon_store",
    "resolve_homeland_override_dir",
]
