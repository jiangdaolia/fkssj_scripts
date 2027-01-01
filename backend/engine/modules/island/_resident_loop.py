"""居民订单单次巡检可变会话状态与四槽提交/免费刷新主闭环执行器（ADR-0038）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, TaskEventContribution
from backend.engine.modules.island._fulfillment_helpers import (
    record_consumer_stock_spent,
)
from backend.engine.modules.island._resident_item_learner import (
    learn_unknown_resident_items,
)
from backend.engine.modules.island._resident_ops import (
    calibrate_daily_ledger_from_progress,
    claim_ready_milestone_bags,
    execute_verified_free_refresh,
    select_resident_tab,
)
from backend.engine.modules.island._resident_vision import (
    RESIDENT_SUBMIT_BTN_PT,
    ResidentOrderSnapshot,
    is_milestone_bag_claimable,
    read_resident_order_snapshot,
)
from backend.engine.modules.island._shortage_modal import is_shortage_modal_open
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    dismiss_shortage_modal_if_present,
    frame_mad,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx,
)
from backend.engine.pipeline_types import (
    ResidentFulfillmentResult,
    ResidentOrderRecord,
)
from backend.engine.scheduling_projector import (
    DEFAULT_RESIDENT_NATIVE_DAILY_CAP,
    ResidentOrderProjection,
)
from backend.vision.ports import CapturedFrame

MAX_RESIDENT_SUBMISSIONS_PER_VISIT = 80
MAX_RESIDENT_LOOP_ITERATIONS = 160

FREE_REFRESHABLE_REASONS: frozenset[str] = frozenset(
    {
        "below_stock_threshold",
        "shortage",
        "blocked_material",
        "skip_crop_order",
        "skip_seed_product",
        "skip_metal_order",
        "priority_yield",
        "unidentified_item_filter_guard",
        "unknown_item_learn_failed",
    }
)


def is_resident_daily_cap_satisfied(
    *,
    completed_today: int,
    effective_daily_cap: int,
    is_custom_lower_cap: bool,
    stage_progress: tuple[int, int] | None,
) -> bool:
    """判定居民订单是否真正达成当日有效上限（原生 40 上限且阶段进度在场时须额外核验 `M >= 40`）。"""
    if completed_today < effective_daily_cap:
        return False
    if (
        not is_custom_lower_cap
        and stage_progress is not None
        and stage_progress[1] < DEFAULT_RESIDENT_NATIVE_DAILY_CAP
    ):
        return False
    return True


def compute_remaining_native_slots(
    *,
    completed_today: int,
    stage_progress: tuple[int, int] | None,
) -> int | None:
    """计算距游戏原生 40 单上限的剩余真实槽位上限；未临近（>= 4）或无法判定时返回 `None`。"""
    if (
        stage_progress is not None
        and stage_progress[1] >= DEFAULT_RESIDENT_NATIVE_DAILY_CAP
    ):
        remaining = max(
            0, int(stage_progress[1]) - max(int(stage_progress[0]), completed_today)
        )
    elif completed_today > DEFAULT_RESIDENT_NATIVE_DAILY_CAP - 4:
        remaining = max(0, DEFAULT_RESIDENT_NATIVE_DAILY_CAP - completed_today)
    else:
        return None
    return remaining if remaining < 4 else None


@dataclass
class ResidentVisitSession:
    """单次居民广场巡检的聚合可变状态（统一封装帧/活跃页签同步、结果构造与事件汇总）。"""

    res_cfg: ResidentOrderProjection
    is_custom_lower_cap: bool
    wait_s: float
    submit_wait_s: float
    completed_today: int
    current_frame: CapturedFrame
    cached_snap: ResidentOrderSnapshot | None
    prev_submitted_wave: int
    prev_refreshed_wave: int
    prev_milestones_wave: int
    consumed_inventory: dict[str, int]
    latest_progress: tuple[int, int] | None = None
    action_evidences: list[ActionEvidence] = field(default_factory=list)
    submitted_this_visit: int = 0
    refreshed_this_visit: int = 0
    milestones_claimed: int = 0
    shortage_dismissed: int = 0
    no_change_attempts: int = 0
    preempted_now: bool = False
    popup_stuck_abort: bool = False
    submitted_records: list[ResidentOrderRecord] = field(default_factory=list)
    refreshed_records: list[ResidentOrderRecord] = field(default_factory=list)
    tab_final_records: dict[int, ResidentOrderRecord] = field(default_factory=dict)
    dirty_tabs: set[int] = field(default_factory=lambda: {0, 1, 2, 3})
    unavailable_tabs: set[int] = field(default_factory=set)
    tab_switch_failures: dict[int, int] = field(default_factory=dict)
    cur_tab: int = 0
    last_tab_idx: int = 0
    tab_switched_needed: bool = False

    @property
    def effective_daily_cap(self) -> int:
        return self.res_cfg.effective_daily_cap

    @property
    def made_progress(self) -> bool:
        return (
            self.submitted_this_visit > 0
            or self.refreshed_this_visit > 0
            or self.milestones_claimed > 0
        )

    def daily_cap_satisfied(self) -> bool:
        return is_resident_daily_cap_satisfied(
            completed_today=self.completed_today,
            effective_daily_cap=self.effective_daily_cap,
            is_custom_lower_cap=self.is_custom_lower_cap,
            stage_progress=self.latest_progress,
        )

    def prune_missing_native_slots_if_exhausted(self) -> bool:
        """临近原生 40 单上限时，若已确认终态的真实槽位数已达剩余原生槽数，剪除其余不可能存在的脏槽。"""
        remaining = compute_remaining_native_slots(
            completed_today=self.completed_today,
            stage_progress=self.latest_progress,
        )
        if remaining is None:
            return False
        terminal_tabs = {
            tab_idx
            for tab_idx, rec in self.tab_final_records.items()
            if tab_idx not in self.dirty_tabs
            and rec.state in ("cooldown", "waiting_instant")
        }
        if len(terminal_tabs) < remaining:
            return False
        if self.dirty_tabs:
            self.unavailable_tabs.update(self.dirty_tabs)
            self.dirty_tabs.clear()
        return True

    def sync_frame(
        self,
        frame: CapturedFrame,
        snap: ResidentOrderSnapshot | None,
    ) -> None:
        """同步最新画面与快照；只要快照识别出有效 `active_tab`，立即无条件同步 `cur_tab`。"""
        self.current_frame = frame
        self.cached_snap = snap
        if snap is not None and snap.active_tab is not None:
            self.cur_tab = int(snap.active_tab)

    def collect_records(
        self, *, exclude_refreshed_in_final: bool = False
    ) -> tuple[ResidentOrderRecord, ...]:
        if exclude_refreshed_in_final:
            final_slot_indices = set(self.tab_final_records.keys())
            refreshed_part = [
                r for r in self.refreshed_records if r.slot_index not in final_slot_indices
            ]
        else:
            refreshed_part = list(self.refreshed_records)
        return tuple(
            list(self.submitted_records)
            + refreshed_part
            + [self.tab_final_records[t] for t in sorted(self.tab_final_records)]
        )

    def build_result(
        self,
        *,
        records: tuple[ResidentOrderRecord, ...] = (),
        next_due_at_ms: int | None = None,
        slot_refresh_at_ms: Mapping[int, int] | None = None,
        wake_fallback_used: bool = False,
    ) -> ResidentFulfillmentResult:
        """单一真源构造 `ResidentFulfillmentResult`，杜绝多路收口重复拼装漂移。"""
        return ResidentFulfillmentResult(
            enabled=True,
            submitted_count=self.prev_submitted_wave + self.submitted_this_visit,
            orders_completed_today=self.completed_today,
            daily_cap=self.effective_daily_cap,
            consumed_inventory=self.consumed_inventory,
            unmet_demands={},
            records=records,
            shortage_modal_dismissed=self.shortage_dismissed,
            refreshed_count=self.prev_refreshed_wave + self.refreshed_this_visit,
            next_due_at_ms=next_due_at_ms,
            slot_refresh_at_ms=dict(slot_refresh_at_ms) if slot_refresh_at_ms else {},
            wake_fallback_used=wake_fallback_used,
            stage_progress=self.latest_progress,
            milestones_claimed=self.prev_milestones_wave + self.milestones_claimed,
        )

    def build_task_event(self) -> TaskEventContribution | None:
        if not self.made_progress:
            return None
        cap_desc = f"{self.completed_today}/{self.effective_daily_cap}"
        milestone_suffix = (
            f"，领取里程碑外卖袋 {self.milestones_claimed} 次"
            if self.milestones_claimed > 0
            else ""
        )
        refresh_suffix = (
            f"，免费刷新 {self.refreshed_this_visit} 次"
            if self.refreshed_this_visit > 0
            else ""
        )
        stage_suffix = (
            f"，阶段 {self.latest_progress[0]}/{self.latest_progress[1]}"
            if self.latest_progress is not None
            else ""
        )
        return TaskEventContribution(
            module="居民需求",
            title="居民订单巡检完成",
            desc=(
                f"居民订单交付 {self.submitted_this_visit} 单（今日累计 {cap_desc}{stage_suffix}）"
                f"{refresh_suffix}{milestone_suffix}"
            ),
            status="success",
            meta={
                "residentSubmitted": self.submitted_this_visit,
                "residentRefreshed": self.refreshed_this_visit,
                "residentCompletedToday": self.completed_today,
                "residentMilestonesClaimed": self.milestones_claimed,
                "residentStageProgress": (
                    list(self.latest_progress) if self.latest_progress is not None else None
                ),
            },
        )


async def apply_verified_free_refresh(
    ctx: TaskExecutionContext,
    st: ResidentVisitSession,
    *,
    before_frame: CapturedFrame,
    before_sig: tuple[object, ...],
    compact_items: tuple[tuple[str | None, int, int], ...],
    skip_reason: str,
) -> bool:
    """统一执行正常/缺货补救免费刷新，正交验真、记证并无条件同步 `cur_tab`。"""
    refreshed_tab = st.cur_tab
    outcome = await execute_verified_free_refresh(
        ctx,
        before_frame,
        tab_idx=refreshed_tab,
        before_sig=before_sig,
        compact_items=compact_items,
        skip_reason=skip_reason,
        wait_s=st.wait_s,
        completed_today=st.completed_today,
        latest_progress=st.latest_progress,
    )
    st.completed_today = outcome.completed_today
    st.latest_progress = outcome.latest_progress

    if not outcome.clicked:
        st.tab_final_records[refreshed_tab] = outcome.record
        return False

    if outcome.verified:
        st.refreshed_this_visit += 1
        if outcome.evidence is not None:
            st.action_evidences.append(outcome.evidence)
        st.refreshed_records.append(outcome.record)
        after_snap = outcome.after_snap
        if (
            after_snap is not None
            and after_snap.in_cooldown
            and (
                after_snap.active_tab is None
                or int(after_snap.active_tab) == refreshed_tab
            )
        ):
            ts_now = live_now_ms(ctx)
            ref_at = (
                ts_now + int(after_snap.cooldown_remaining_s) * 1000
                if after_snap.cooldown_remaining_s is not None
                and after_snap.cooldown_remaining_s >= 0
                else None
            )
            st.tab_final_records[refreshed_tab] = ResidentOrderRecord(
                slot_index=refreshed_tab,
                items=(),
                submitted=False,
                skipped_reason=(
                    "refresh_cooldown"
                    if ref_at is not None
                    else "refresh_cooldown_unreadable"
                ),
                state="cooldown",
                refresh_at_ms=ref_at,
            )
    else:
        st.no_change_attempts += 1
        st.tab_final_records[refreshed_tab] = outcome.record

    if outcome.next_frame is not None:
        st.sync_frame(outcome.next_frame, outcome.after_snap)
    return True


async def submit_current_slot(
    ctx: TaskExecutionContext,
    st: ResidentVisitSession,
    *,
    snap: ResidentOrderSnapshot,
    compact_items: tuple[tuple[str | None, int, int], ...],
    known_needs: dict[str, int],
) -> None:
    """交付当前居民槽位；若误弹缺货弹窗则经共享免费刷新正交验真补救；交付后同步 `cur_tab`。"""
    before_sig = snap.signature()
    before_frame = st.current_frame
    safe_click(
        ctx,
        RESIDENT_SUBMIT_BTN_PT[0],
        RESIDENT_SUBMIT_BTN_PT[1],
        label=f"task:resident:submit_tab_{st.cur_tab}",
        safe_radius_px=6.0,
        settle_s=st.submit_wait_s,
    )
    next_frame = capture_frame(ctx)

    if is_shortage_modal_open(ctx, next_frame):
        # 防御性兜底：安全关闭缺货弹窗后走同一共享正交验真免费刷新 helper（绝不写需求表）
        st.shortage_dismissed += 1
        dismiss_shortage_modal_if_present(
            ctx, next_frame, label=f"task:resident:shortage_close_t{st.cur_tab}"
        )
        remediation_frame = capture_frame(ctx)
        st.sync_frame(remediation_frame, None)
        st.dirty_tabs.discard(st.cur_tab)
        await apply_verified_free_refresh(
            ctx,
            st,
            before_frame=remediation_frame,
            before_sig=before_sig,
            compact_items=compact_items,
            skip_reason="shortage_modal_triggered",
        )
        return

    after_snap = read_resident_order_snapshot(ctx, next_frame)
    after_sig = after_snap.signature()
    deliver_mad = frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
    progress_advanced = bool(
        snap.progress is not None
        and after_snap.progress is not None
        and after_snap.progress[0] > snap.progress[0]
    )
    if not (after_sig != before_sig or deliver_mad >= 3.0 or progress_advanced):
        st.no_change_attempts += 1
        st.dirty_tabs.discard(st.cur_tab)
        st.tab_final_records[st.cur_tab] = ResidentOrderRecord(
            slot_index=st.cur_tab,
            items=compact_items,
            submitted=False,
            skipped_reason="submit_no_state_transition",
            state="skipped",
        )
        st.sync_frame(next_frame, after_snap)
        return

    for item_name, qty in known_needs.items():
        actual = record_consumer_stock_spent(ctx, "resident", item_name, qty)
        if actual > 0:
            st.consumed_inventory[item_name] = st.consumed_inventory.get(item_name, 0) + actual

    st.submitted_this_visit += 1
    st.completed_today += 1
    if ctx.sink is not None:
        updated_ledger = await ctx.sink.update_daily_ledger(
            ctx.account_id,
            resident_orders_delta=1,
            now_ms=live_now_ms(ctx),
        )
        sync_daily_ledger_to_ctx(ctx, updated_ledger)
    else:
        updated_dl = dict(ctx.daily_ledger)
        updated_dl["residentOrdersCompleted"] = st.completed_today
        sync_daily_ledger_to_ctx(ctx, updated_dl)

    st.completed_today, st.latest_progress = await calibrate_daily_ledger_from_progress(
        ctx,
        progress=after_snap.progress,
        completed_today=st.completed_today,
        latest_progress=st.latest_progress,
    )

    cap_label = f"{st.completed_today}/{st.effective_daily_cap}"
    st.action_evidences.append(
        ActionEvidence(
            kind="resident_order_delivered",
            summary=f"居民广场页签 #{st.cur_tab} 交付订单（{cap_label}）",
            before=before_sig,
            after=after_sig,
            delta=1,
            verified=True,
            frame_id=next_frame.frame_id,
        )
    )
    st.submitted_records.append(
        ResidentOrderRecord(
            slot_index=st.cur_tab,
            items=compact_items,
            submitted=True,
            skipped_reason="",
            state="submitted",
        )
    )
    st.tab_final_records.pop(st.cur_tab, None)
    st.dirty_tabs.add(st.cur_tab)

    claimed_mid, next_frame, st.completed_today, st.latest_progress = (
        await claim_ready_milestone_bags(
            ctx,
            next_frame,
            enabled=st.res_cfg.order_reward,
            label_suffix=f"after_{st.submitted_this_visit}",
            completed_today=st.completed_today,
            latest_progress=st.latest_progress,
            action_evidences=st.action_evidences,
        )
    )
    if claimed_mid > 0:
        st.milestones_claimed += claimed_mid
        after_snap = read_resident_order_snapshot(ctx, next_frame)
        st.completed_today, st.latest_progress = await calibrate_daily_ledger_from_progress(
            ctx,
            progress=after_snap.progress,
            completed_today=st.completed_today,
            latest_progress=st.latest_progress,
        )

    st.sync_frame(next_frame, after_snap)
    if ctx.should_preempt():
        st.preempted_now = True


async def run_resident_slot_loop(
    ctx: TaskExecutionContext,
    st: ResidentVisitSession,
    *,
    forbidden_items: frozenset[str],
    evaluate_order_fn: Callable[
        [TaskExecutionContext, ResidentOrderSnapshot, ResidentOrderProjection, frozenset[str]],
        tuple[bool, str, bool, dict[str, int]],
    ],
) -> None:
    """四槽脏集主闭环：满足阈值即提交，否则经强证明免费刷新，直至 4 槽全冷却/达上限/抢占/浮层卡住。"""
    for loop_iter in range(MAX_RESIDENT_LOOP_ITERATIONS):
        raise_if_interrupted(ctx)
        if (
            not st.dirty_tabs
            or st.preempted_now
            or st.popup_stuck_abort
            or st.daily_cap_satisfied()
            or st.submitted_this_visit >= MAX_RESIDENT_SUBMISSIONS_PER_VISIT
            or st.prune_missing_native_slots_if_exhausted()
        ):
            break

        if st.cur_tab not in st.dirty_tabs:
            st.cur_tab = min(st.dirty_tabs)
            st.tab_switched_needed = True

        requested_tab: int | None = None
        before_switch_frame: CapturedFrame | None = None
        if st.tab_switched_needed:
            requested_tab = st.cur_tab
            before_switch_frame = st.current_frame
            st.current_frame = select_resident_tab(
                ctx,
                requested_tab,
                label_prefix="task:resident:select_tab",
                wait_s=st.wait_s,
            )
            st.cached_snap = None
            st.tab_switched_needed = False

        st.last_tab_idx = st.cur_tab
        if dismiss_shortage_modal_if_present(
            ctx, st.current_frame, label="task:resident:shortage_modal_close"
        ):
            st.shortage_dismissed += 1
            st.sync_frame(capture_frame(ctx), None)

        if st.cached_snap is not None:
            snap = st.cached_snap
            st.cached_snap = None
        else:
            snap = read_resident_order_snapshot(ctx, st.current_frame)

        st.completed_today, st.latest_progress = await calibrate_daily_ledger_from_progress(
            ctx,
            progress=snap.progress,
            completed_today=st.completed_today,
            latest_progress=st.latest_progress,
        )

        if st.res_cfg.order_reward and is_milestone_bag_claimable(st.current_frame.frame_bgr):
            claimed_loop, st.current_frame, st.completed_today, st.latest_progress = (
                await claim_ready_milestone_bags(
                    ctx,
                    st.current_frame,
                    enabled=st.res_cfg.order_reward,
                    label_suffix=f"loop_{loop_iter}",
                    completed_today=st.completed_today,
                    latest_progress=st.latest_progress,
                    action_evidences=st.action_evidences,
                )
            )
            if claimed_loop > 0:
                st.milestones_claimed += claimed_loop
                snap = read_resident_order_snapshot(ctx, st.current_frame)
                st.completed_today, st.latest_progress = (
                    await calibrate_daily_ledger_from_progress(
                        ctx,
                        progress=snap.progress,
                        completed_today=st.completed_today,
                        latest_progress=st.latest_progress,
                    )
                )

        if st.daily_cap_satisfied():
            st.sync_frame(st.current_frame, snap)
            break

        if (
            requested_tab is not None
            and snap.active_tab is not None
            and int(snap.active_tab) == requested_tab
        ):
            st.tab_switch_failures.pop(requested_tab, None)

        if snap.active_tab is not None and snap.active_tab != st.cur_tab:
            if requested_tab is not None and int(snap.active_tab) != requested_tab:
                failures = st.tab_switch_failures.get(requested_tab, 0) + 1
                st.tab_switch_failures[requested_tab] = failures
                switch_mad = (
                    frame_mad(before_switch_frame.frame_bgr, st.current_frame.frame_bgr)
                    if before_switch_frame is not None
                    else float("inf")
                )
                if switch_mad < 2.0 or failures >= 2:
                    st.dirty_tabs.discard(requested_tab)
                    st.unavailable_tabs.add(requested_tab)
            st.cur_tab = int(snap.active_tab)
            if st.cur_tab in st.dirty_tabs:
                st.last_tab_idx = st.cur_tab
            else:
                st.sync_frame(st.current_frame, snap)
                if st.dirty_tabs:
                    st.tab_switched_needed = True
                continue

        if snap.in_cooldown:
            st.dirty_tabs.discard(st.cur_tab)
            ts_now = live_now_ms(ctx)
            ref_at = (
                ts_now + int(snap.cooldown_remaining_s) * 1000
                if snap.cooldown_remaining_s is not None
                else None
            )
            st.tab_final_records[st.cur_tab] = ResidentOrderRecord(
                slot_index=st.cur_tab,
                items=(),
                submitted=False,
                skipped_reason="refresh_cooldown",
                state="cooldown",
                refresh_at_ms=ref_at,
            )
            st.sync_frame(st.current_frame, snap)
            continue

        learn_outcome = learn_unknown_resident_items(
            ctx,
            st.current_frame,
            snap,
            tab_idx=st.cur_tab,
            wait_s=st.wait_s,
        )
        snap = learn_outcome.snapshot
        st.current_frame = learn_outcome.frame

        for item_name, owned, _need, _red in snap.items:
            if item_name and owned is not None:
                ctx.observe_live_stock(item_name, owned)

        compact_items = tuple(
            (name, owned or 0, need or 0) for name, owned, need, _ in snap.items
        )
        if learn_outcome.popup_stuck:
            # 物品详情浮层重试关闭后仍在场：立即安全中止本轮循环，严禁用旧快照点击提交/刷新/下槽
            st.no_change_attempts += 1
            st.dirty_tabs.discard(st.cur_tab)
            st.tab_final_records[st.cur_tab] = ResidentOrderRecord(
                slot_index=st.cur_tab,
                items=compact_items,
                submitted=False,
                skipped_reason="item_popup_dismiss_failed",
                state="skipped",
            )
            st.popup_stuck_abort = True
            break

        if learn_outcome.failed_slots:
            can_submit = False
            skip_reason = "unknown_item_learn_failed"
            known_needs: dict[str, int] = {}
        else:
            can_submit, skip_reason, _has_physical_shortage, known_needs = evaluate_order_fn(
                ctx, snap, st.res_cfg, forbidden_items
            )

        if not can_submit:
            st.dirty_tabs.discard(st.cur_tab)
            if skip_reason in FREE_REFRESHABLE_REASONS:
                clicked = await apply_verified_free_refresh(
                    ctx,
                    st,
                    before_frame=st.current_frame,
                    before_sig=snap.signature(),
                    compact_items=compact_items,
                    skip_reason=skip_reason,
                )
                if clicked and ctx.should_preempt():
                    st.preempted_now = True
                    break
                continue
            if skip_reason == "instant_shortage_wait":
                st.tab_final_records[st.cur_tab] = ResidentOrderRecord(
                    slot_index=st.cur_tab,
                    items=compact_items,
                    submitted=False,
                    skipped_reason="instant_shortage_wait",
                    state="waiting_instant",
                    refresh_at_ms=None,
                )
                st.sync_frame(st.current_frame, snap)
                continue
            st.tab_final_records[st.cur_tab] = ResidentOrderRecord(
                slot_index=st.cur_tab,
                items=compact_items,
                submitted=False,
                skipped_reason=skip_reason,
                state="skipped",
            )
            continue

        await submit_current_slot(
            ctx,
            st,
            snap=snap,
            compact_items=compact_items,
            known_needs=known_needs,
        )


__all__ = [
    "FREE_REFRESHABLE_REASONS",
    "MAX_RESIDENT_LOOP_ITERATIONS",
    "MAX_RESIDENT_SUBMISSIONS_PER_VISIT",
    "ResidentVisitSession",
    "apply_verified_free_refresh",
    "compute_remaining_native_slots",
    "is_resident_daily_cap_satisfied",
    "run_resident_slot_loop",
    "submit_current_slot",
]
