"""居民订单面板执行原语：台账向上校准、阶段领奖、切签、正交验真免费刷新与退出前 4 槽冷却扫描（ADR-0038）。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._fulfillment_helpers import (
    resolve_demand_recheck_cooldown_ms,
)
from backend.engine.modules.island._resident_vision import (
    RESIDENT_COOLDOWN_WAKE_BUFFER_MS,
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_TAB_PTS,
    ResidentOrderSnapshot,
    detect_active_resident_tab,
    detect_resident_cooldown_slot,
    is_milestone_bag_claimable,
    parse_resident_progress_fraction,
    read_resident_cooldown_remaining_s,
    read_resident_order_snapshot,
)
from backend.engine.modules.island._shortage_modal import (
    dismiss_congrats_modal_if_present,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    frame_mad,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sync_daily_ledger_to_ctx,
)
from backend.engine.pipeline_types import ResidentOrderRecord
from backend.vision.calibration import ContextProofRejectedError
from backend.vision.ports import CapturedFrame

MAX_MILESTONE_CLAIMS_PER_CHECK = 6
RESIDENT_INSTANT_SHORTAGE_RECHECK_MS: int = 15 * 60 * 1000


@dataclass(frozen=True)
class FreeRefreshExecutionOutcome:
    """单次居民订单免费刷新（含正常刷新与缺货补救刷新）的统一正交验真结果。"""

    clicked: bool
    verified: bool
    no_transition: bool
    next_frame: CapturedFrame | None
    after_snap: ResidentOrderSnapshot | None
    completed_today: int
    latest_progress: tuple[int, int] | None
    evidence: ActionEvidence | None
    record: ResidentOrderRecord


async def calibrate_daily_ledger_from_progress(
    ctx: TaskExecutionContext,
    *,
    progress: tuple[int, int] | None,
    completed_today: int,
    latest_progress: tuple[int, int] | None,
) -> tuple[int, tuple[int, int] | None]:
    """用顶部多阶段进度 `(X, M)` 向上校准本地每日台账至 `max(completed_today, X)`。"""
    if progress is None:
        return completed_today, latest_progress
    panel_x, panel_m = int(progress[0]), int(progress[1])
    next_progress = (panel_x, panel_m)
    if panel_x > completed_today:
        if ctx.sink is not None:
            updated_ledger = await ctx.sink.update_daily_ledger(
                ctx.account_id,
                resident_orders_completed=panel_x,
                now_ms=live_now_ms(ctx),
            )
            sync_daily_ledger_to_ctx(ctx, updated_ledger)
            completed_today = max(
                panel_x,
                int(updated_ledger.get("residentOrdersCompleted", panel_x) or panel_x),
            )
        else:
            updated_dl = dict(ctx.daily_ledger)
            updated_dl["residentOrdersCompleted"] = panel_x
            sync_daily_ledger_to_ctx(ctx, updated_dl)
            completed_today = panel_x
    return completed_today, next_progress


async def claim_ready_milestone_bags(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    enabled: bool,
    label_suffix: str,
    completed_today: int,
    latest_progress: tuple[int, int] | None,
    action_evidences: list[ActionEvidence],
) -> tuple[int, CapturedFrame, int, tuple[int, int] | None]:
    """开启 `orderReward` 且顶部外卖袋呈亮红可领态时有界连领全部就绪阶段奖励并幂等关闭「恭喜获得」。"""
    if not enabled:
        return 0, frame, completed_today, latest_progress

    claimed_total = 0
    wait_s = post_click_settle_s(ctx)
    cur_frame = frame
    cur_completed = completed_today
    cur_progress = latest_progress

    for claim_idx in range(MAX_MILESTONE_CLAIMS_PER_CHECK):
        raise_if_interrupted(ctx)
        if not is_milestone_bag_claimable(cur_frame.frame_bgr):
            break
        before_frame = cur_frame
        before_progress = cur_progress
        suffix = label_suffix if claim_idx == 0 else f"{label_suffix}_{claim_idx}"
        safe_click(
            ctx,
            RESIDENT_MILESTONE_BAG_PT[0],
            RESIDENT_MILESTONE_BAG_PT[1],
            label=f"task:resident:claim_milestone_{suffix}",
            safe_radius_px=6.0,
            settle_s=wait_s,
        )
        after_claim = capture_frame(ctx)
        dismissed, settled = dismiss_congrats_modal_if_present(
            ctx,
            after_claim,
            return_anchor_name="red_back_btn",
            label_prefix=f"task:resident:dismiss_milestone_congrats_{suffix}",
            title_roi_name="resident_congrats_title",
            hint_roi_name="resident_congrats_hint",
        )
        post_progress = parse_resident_progress_fraction(ctx, settled)
        cur_completed, cur_progress = await calibrate_daily_ledger_from_progress(
            ctx,
            progress=post_progress,
            completed_today=cur_completed,
            latest_progress=cur_progress,
        )
        still_red = is_milestone_bag_claimable(settled.frame_bgr)
        prog_changed = post_progress is not None and post_progress != before_progress
        mad = frame_mad(before_frame.frame_bgr, settled.frame_bgr)
        cur_frame = settled

        if dismissed or not still_red or prog_changed or mad >= 3.0:
            claimed_total += 1
            before_label = (
                f"{before_progress[0]}/{before_progress[1]}"
                if before_progress is not None
                else "unknown"
            )
            after_label = (
                f"{cur_progress[0]}/{cur_progress[1]}"
                if cur_progress is not None
                else "unknown"
            )
            action_evidences.append(
                ActionEvidence(
                    kind="resident_milestone_claimed",
                    summary=f"领取居民订单阶段里程碑外卖袋（{before_label} -> {after_label}）",
                    before=before_progress,
                    after=cur_progress,
                    delta=1,
                    verified=True,
                    frame_id=settled.frame_id,
                )
            )
        else:
            break

    return claimed_total, cur_frame, cur_completed, cur_progress


def select_resident_tab(
    ctx: TaskExecutionContext,
    tab_idx: int,
    *,
    label_prefix: str,
    wait_s: float,
) -> CapturedFrame:
    """共享切签 helper：点击目标居民槽位头像并采集切签后帧。"""
    tx, ty = RESIDENT_TAB_PTS[tab_idx]
    safe_click(
        ctx,
        tx,
        ty,
        label=f"{label_prefix}_{tab_idx}",
        safe_radius_px=6.0,
        settle_s=wait_s,
    )
    return capture_frame(ctx)


def try_free_refresh_current_slot(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    tab_idx: int,
    wait_s: float,
) -> tuple[bool, CapturedFrame | None, str]:
    """通过 `resident_free_refresh` 强上下文证明单次安全执行单槽免费刷新。"""
    ports = require_ports(ctx)
    verifier = getattr(ports.vision, "verify_resident_free_refresh", None)
    clicker = getattr(ports.input_driver, "click_with_context_proof", None)
    if not callable(verifier) or not callable(clicker):
        return False, None, "context_proof_unavailable"

    proof = verifier(frame.frame_bgr, frame_id=frame.frame_id)
    if proof is None:
        return False, None, "free_refresh_proof_rejected"

    try:
        clicker(proof, label=f"task:resident:free_refresh_tab_{tab_idx}")
    except ContextProofRejectedError:
        return False, None, "context_proof_rejected"

    if wait_s > 0.0:
        ports.clock.sleep_interruptible(wait_s)
    next_frame = capture_frame(ctx)
    return True, next_frame, "ok"


async def execute_verified_free_refresh(
    ctx: TaskExecutionContext,
    before_frame: CapturedFrame,
    *,
    tab_idx: int,
    before_sig: tuple[object, ...],
    compact_items: tuple[tuple[str | None, int, int], ...],
    skip_reason: str,
    wait_s: float,
    completed_today: int,
    latest_progress: tuple[int, int] | None,
) -> FreeRefreshExecutionOutcome:
    """共享免费刷新执行与正交验真 helper（统一服务正常刷新与缺货弹窗补救刷新）。

    仅当刷新后满足正交界面跃迁（签名变化 / 进入冷却 / `MAD >= 3.0`）时，才判定刷新成功并签发 `ActionEvidence`。
    """
    ok_ref, next_frame, _ref_status = try_free_refresh_current_slot(
        ctx,
        before_frame,
        tab_idx=tab_idx,
        wait_s=wait_s,
    )
    if not ok_ref or next_frame is None:
        return FreeRefreshExecutionOutcome(
            clicked=False,
            verified=False,
            no_transition=False,
            next_frame=None,
            after_snap=None,
            completed_today=completed_today,
            latest_progress=latest_progress,
            evidence=None,
            record=ResidentOrderRecord(
                slot_index=tab_idx,
                items=compact_items,
                submitted=False,
                skipped_reason=skip_reason,
                state="skipped",
            ),
        )

    after_snap = read_resident_order_snapshot(ctx, next_frame)
    completed_today, latest_progress = await calibrate_daily_ledger_from_progress(
        ctx,
        progress=after_snap.progress,
        completed_today=completed_today,
        latest_progress=latest_progress,
    )
    after_sig = after_snap.signature()
    ref_mad = frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
    if after_sig != before_sig or after_snap.in_cooldown or ref_mad >= 3.0:
        return FreeRefreshExecutionOutcome(
            clicked=True,
            verified=True,
            no_transition=False,
            next_frame=next_frame,
            after_snap=after_snap,
            completed_today=completed_today,
            latest_progress=latest_progress,
            evidence=ActionEvidence(
                kind="resident_order_free_refreshed",
                summary=f"居民广场页签 #{tab_idx} 免费刷新（原因：{skip_reason}）",
                before=before_sig,
                after=after_sig,
                delta=1,
                verified=True,
                frame_id=next_frame.frame_id,
            ),
            record=ResidentOrderRecord(
                slot_index=tab_idx,
                items=compact_items,
                submitted=False,
                skipped_reason=skip_reason,
                state="refreshed",
            ),
        )

    return FreeRefreshExecutionOutcome(
        clicked=True,
        verified=False,
        no_transition=True,
        next_frame=next_frame,
        after_snap=after_snap,
        completed_today=completed_today,
        latest_progress=latest_progress,
        evidence=None,
        record=ResidentOrderRecord(
            slot_index=tab_idx,
            items=compact_items,
            submitted=False,
            skipped_reason=f"{skip_reason}_refresh_no_transition",
            state="skipped",
        ),
    )


def scan_all_slots_cooldown_before_exit(
    ctx: TaskExecutionContext,
    *,
    cur_tab: int,
    current_frame: CapturedFrame,
    cached_snap: ResidentOrderSnapshot | None,
    wait_s: float,
    tab_final_records: dict[int, ResidentOrderRecord],
    unavailable_tabs: Collection[int] = (),
) -> tuple[int, dict[int, int], bool]:
    """退出居民广场前扫描非待秒产/可达槽位冷却倒计时，并对多等待源取最小唤醒时刻 `min(...)`。

    - 已标记为 `waiting_instant` 或不可达（`unavailable_tabs`）的槽位跳过冷却倒计时扫描，严禁伪造 `refreshAt`；
    - 切签后校验 `detect_active_resident_tab` 落点，若未切到目标槽位则跳过且严禁错位归属原槽倒计时；
    - 对其余可达槽位读取冷却倒计时，汇总 `min(slot_refresh_at_ms) + 10s`；
    - 若存在任何 `waiting_instant` 槽位，纳入 `now_ms + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS`（15 分钟）；
    - 最终唤醒时刻取所有可执行候选的 `min(...)`；若既无冷却倒计时又无待秒产槽位，回退默认重检间隔。
    """
    # 防御性以当前帧真实识别到的 active_tab 对齐起始槽位，杜绝陈旧 cur_tab 错位归属或漏扫
    detected_initial_tab = (
        int(cached_snap.active_tab)
        if cached_snap is not None and cached_snap.active_tab is not None
        else detect_active_resident_tab(current_frame.frame_bgr)
    )
    effective_cur_tab = (
        int(detected_initial_tab)
        if detected_initial_tab is not None
        else int(cur_tab)
    )
    ordered_tabs = [effective_cur_tab] + [t for t in range(4) if t != effective_cur_tab]
    waiting_instant_tabs = {
        tab_idx
        for tab_idx, rec in tab_final_records.items()
        if rec.state == "waiting_instant"
    }
    skip_tabs = waiting_instant_tabs | {int(t) for t in unavailable_tabs}
    tabs_to_scan = [t for t in ordered_tabs if t not in skip_tabs]
    slot_refresh_at_ms: dict[int, int] = {}
    active_tab = effective_cur_tab
    frame_in_hand = current_frame
    snap_in_hand = cached_snap

    for tab_idx in tabs_to_scan:
        raise_if_interrupted(ctx)
        if tab_idx != active_tab:
            frame_in_hand = select_resident_tab(
                ctx,
                tab_idx,
                label_prefix="task:resident:scan_cooldown_tab",
                wait_s=wait_s,
            )
            snap_in_hand = None
            detected_tab = detect_active_resident_tab(frame_in_hand.frame_bgr)
            if detected_tab is not None and detected_tab != tab_idx:
                active_tab = int(detected_tab)
                continue
            active_tab = tab_idx

        scan_ts = live_now_ms(ctx)
        rem_s: int | None = None
        in_cd = False
        if snap_in_hand is not None and snap_in_hand.in_cooldown:
            in_cd = True
            rem_s = snap_in_hand.cooldown_remaining_s
        else:
            in_cd, rem_s = detect_resident_cooldown_slot(ctx, frame_in_hand)
            if not in_cd:
                # 若视觉未命中橙黄按钮，再尝试读取冷却倒计时区（防遮挡或淡出帧）
                rem_s = read_resident_cooldown_remaining_s(ctx, frame_in_hand)
                in_cd = rem_s is not None

        if rem_s is not None and rem_s >= 0:
            refresh_at = scan_ts + int(rem_s) * 1000
            slot_refresh_at_ms[tab_idx] = refresh_at
            tab_final_records[tab_idx] = ResidentOrderRecord(
                slot_index=tab_idx,
                items=(),
                submitted=False,
                skipped_reason="refresh_cooldown",
                state="cooldown",
                refresh_at_ms=refresh_at,
            )
        elif in_cd:
            tab_final_records[tab_idx] = ResidentOrderRecord(
                slot_index=tab_idx,
                items=(),
                submitted=False,
                skipped_reason="refresh_cooldown_unreadable",
                state="cooldown",
                refresh_at_ms=None,
            )

    now_after_scan = live_now_ms(ctx)
    wake_candidates: list[int] = []
    if slot_refresh_at_ms:
        wake_candidates.append(
            min(slot_refresh_at_ms.values()) + RESIDENT_COOLDOWN_WAKE_BUFFER_MS
        )
    if waiting_instant_tabs:
        wake_candidates.append(now_after_scan + RESIDENT_INSTANT_SHORTAGE_RECHECK_MS)
    if wake_candidates:
        return min(wake_candidates), slot_refresh_at_ms, False

    fallback_ms = resolve_demand_recheck_cooldown_ms(ctx.desired_config)
    return now_after_scan + fallback_ms, slot_refresh_at_ms, True


__all__ = [
    "FreeRefreshExecutionOutcome",
    "MAX_MILESTONE_CLAIMS_PER_CHECK",
    "RESIDENT_INSTANT_SHORTAGE_RECHECK_MS",
    "calibrate_daily_ledger_from_progress",
    "claim_ready_milestone_bags",
    "execute_verified_free_refresh",
    "scan_all_slots_cooldown_before_exit",
    "select_resident_tab",
    "try_free_refresh_current_slot",
]
