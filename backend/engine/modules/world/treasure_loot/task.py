"""搁浅的货轮（`world.treasureLoot`）薄宿主模块与抢船自治任务单元（L7）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.modules.world.treasure_loot.card import (
    LOOT_RUNTIME_SNAPSHOT_KEY,
    WORLD_CARD_NAME,
    build_treasure_loot_card,
)
from backend.engine.modules.world.treasure_loot.dispatch import read_world_status_safe
from backend.engine.modules.world.treasure_loot.navigation import (
    enter_treasure_loot_overview,
    open_loot_list_with_retry,
    withdraw_treasure_loot,
)
from backend.engine.modules.world.treasure_loot.repair import (
    WorldTreasureLootRepairTask,
)
from backend.engine.modules.world.treasure_loot.scanner import scan_list_and_dispatch
from backend.engine.modules.world.treasure_loot.state import (
    ENTRY_OUTSIDE_HOURS_KEY,
    ENTRY_OVERVIEW_KEY,
    LOOT_OUTPUT_KEY,
    MAX_RECENT_OPS,
    WORLD_TREASURE_LOOT_MODULE_ID,
    WORLD_TREASURE_LOOT_TASK_ID,
    LootScanOutcome,
    build_dispatch_event,
    build_implemented_config_paths,
    build_watched_config_paths,
    compute_loot_next_wakeup,
    evaluate_overview_gating,
    is_treasure_loot_enabled,
    persist_treasure_loot_state,
    plan_repair_arming,
    read_stored_next_due_ms,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_COOLDOWN_KEY,
    LOOT_DEFAULT_RETRY_COOLDOWN_S,
    TreasureLootFleetPlan,
    TreasureLootOverview,
    TreasureLootResult,
    align_loot_wake_to_allowed_hours,
    compute_next_allowed_hour_ms,
    is_hour_allowed_for_plan,
    observe_treasure_loot_overview,
    parse_fleet_loot_plans,
)
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s,
    raise_if_interrupted,
)
from backend.vision.ports import CapturedFrame


class WorldTreasureLootTask(BaseAutonomousTask):
    """搁浅的货轮一期核心抢船自治任务单元（`world.treasureLoot:loot`）。"""

    descriptor = TaskDescriptor(
        task_id=WORLD_TREASURE_LOOT_TASK_ID,
        display_name="搁浅的货轮抢船",
        group_display_name="世界",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=10,
        priority_group=WORLD_TREASURE_LOOT_TASK_ID,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=build_watched_config_paths(),
        implemented_config_paths=build_implemented_config_paths(),
    )

    def __init__(
        self,
        *,
        module_id: str = WORLD_TREASURE_LOOT_MODULE_ID,
        fleet_service: WorldFleetService | None = None,
    ) -> None:
        self._module_id = module_id
        self._fleet_service = fleet_service or WorldFleetService()
        self._last_list_frame: CapturedFrame | None = None

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        plans = parse_fleet_loot_plans(view.desired_config)
        active = [
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        ]
        if not active:
            return TaskEligibility.disabled("switch_disabled")

        next_due = read_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None:
            aligned_due = align_loot_wake_to_allowed_hours(next_due, active)
            if view.now_ms < aligned_due:
                return TaskEligibility.waiting_schedule(
                    aligned_due,
                    reason="treasure_loot_cooldown",
                    persistent=True,
                )

        if not any(is_hour_allowed_for_plan(p, view.now_ms) for p in active):
            next_hr = compute_next_allowed_hour_ms(active, view.now_ms)
            if next_hr is not None:
                return TaskEligibility.waiting_schedule(
                    next_hr,
                    reason="treasure_loot_outside_hours",
                    persistent=True,
                )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报搁浅货轮抢船下次最早唤醒时刻（含允许整点对齐与冷启动非允许整点唤醒）。"""
        plans = parse_fleet_loot_plans(view.desired_config)
        active_plans = tuple(
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        )
        if not active_plans:
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self.descriptor.task_id)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > 0:
                candidates.append(due_out)

        rt_candidates: list[int] = []
        flat_cd = view.get_flat_cooldown(f"{self._module_id}:{LOOT_COOLDOWN_KEY}")
        if flat_cd is not None:
            rt_candidates.append(flat_cd)
        nested_cd = view.get_module_cooldowns(self._module_id).get(LOOT_COOLDOWN_KEY)
        if nested_cd is not None and nested_cd > 0:
            rt_candidates.append(nested_cd)
        if rt_candidates:
            candidates.append(max(rt_candidates))

        future = [ts for ts in candidates if ts > view.now_ms]
        if future:
            aligned_due = align_loot_wake_to_allowed_hours(min(future), active_plans)
            if aligned_due > view.now_ms:
                return WakeupCandidate(
                    wake_at_ms=aligned_due,
                    source="treasure_loot_due",
                    reason="搁浅的货轮抢船冷却到期",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )

        if not any(is_hour_allowed_for_plan(p, view.now_ms) for p in active_plans):
            next_hr = compute_next_allowed_hour_ms(active_plans, view.now_ms)
            if next_hr is not None and next_hr > view.now_ms:
                return WakeupCandidate(
                    wake_at_ms=next_hr,
                    source="treasure_loot_due",
                    reason="搁浅的货轮下个允许整点唤醒",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )
        return None

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return await enter_treasure_loot_overview(ctx)

    def _read_world_status_safe(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame | None = None,
    ) -> Any:
        return read_world_status_safe(self._fleet_service, ctx, frame)

    def _scan_list_and_dispatch(
        self,
        ctx: TaskExecutionContext,
        *,
        list_obs: Any,
        plans: list[TreasureLootFleetPlan],
        daily_rem: int | None,
        now_ms: int,
        settle: float,
        recent_ops: list[dict[str, Any]],
        overview: TreasureLootOverview | None = None,
    ) -> LootScanOutcome:
        return scan_list_and_dispatch(
            ctx,
            self._fleet_service,
            module_id=self._module_id,
            list_obs=list_obs,
            initial_list_frame=self._last_list_frame,
            plans=plans,
            daily_rem=daily_rem,
            now_ms=now_ms,
            settle=settle,
            recent_ops=recent_ops,
            overview=overview,
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        """执行搁浅货轮巡航：时段短路 → 总览门禁 → 列表扫描与出征 → 多源唤醒排程与修船武装。"""
        _ = (entry, session)
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        plans = parse_fleet_loot_plans(ctx.desired_config)
        enabled_plans = [
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        ]
        active_plans = [
            p for p in enabled_plans if is_hour_allowed_for_plan(p, now_ms)
        ]

        raw_snap = ctx.runtime_state.get(LOOT_RUNTIME_SNAPSHOT_KEY)
        snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else {}
        recent_ops: list[dict[str, Any]] = (
            list(snap.get("recentOps", []))
            if isinstance(snap.get("recentOps"), list)
            else []
        )

        # 时段外 0 点击短路：不截帧不开窗，直接对齐休眠至下个允许整点并保留原快照字段
        if bool(ctx.get_module_output(ENTRY_OUTSIDE_HOURS_KEY)) and not active_plans:
            next_hr_ms = compute_next_allowed_hour_ms(enabled_plans, now_ms)
            next_due_ms = (
                next_hr_ms
                if (next_hr_ms is not None and next_hr_ms > now_ms)
                else (now_ms + LOOT_DEFAULT_RETRY_COOLDOWN_S * 1000)
            )
            outside_reason = "当前不在允许出征时段，等待下个允许整点刷新"
            result = TreasureLootResult(
                verified=True,
                dispatched_count=0,
                daily_rewards_remaining=snap.get("dailyRewardsRemaining"),
                mega_remaining=snap.get("megaRemaining"),
                medium_remaining=snap.get("mediumRemaining"),
                small_remaining=snap.get("smallRemaining"),
                next_due_at_ms=next_due_ms,
                skipped_reason=outside_reason,
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(LOOT_OUTPUT_KEY, result)
            await persist_treasure_loot_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
                snapshot_payload={
                    "dailyRewardsRemaining": result.daily_rewards_remaining,
                    "megaRemaining": result.mega_remaining,
                    "mediumRemaining": result.medium_remaining,
                    "smallRemaining": result.small_remaining,
                    "recentOps": list(result.recent_ops),
                },
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=outside_reason,
                persistent=True,
                verified_noop=True,
                verified_noop_reason="treasure_loot_outside_hours",
            )

        wait_s = post_click_settle_s(ctx)
        settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

        cached_ov = ctx.get_module_output(ENTRY_OVERVIEW_KEY)
        overview = (
            cached_ov
            if isinstance(cached_ov, TreasureLootOverview)
            and cached_ov.is_overview_panel
            else observe_treasure_loot_overview(ctx, capture_frame(ctx))
        )
        if not overview.is_overview_panel:
            res = TreasureLootResult(
                verified=False,
                skipped_reason="未检测到「搁浅的货轮」总览弹窗",
            )
            ctx.set_module_output(LOOT_OUTPUT_KEY, res)
            return TaskExecutionDraft.degraded(reason="treasure_loot_overview_lost")

        gate = evaluate_overview_gating(
            overview,
            enabled_plans=enabled_plans,
            active_plans=active_plans,
        )
        if not gate.should_open_list:
            scan_outcome = LootScanOutcome(skipped_reason=gate.skip_reason)
        else:
            list_obs, list_frame = open_loot_list_with_retry(
                ctx,
                settle=settle,
                preferred_btn_pt=overview.open_list_btn_pt,
            )
            self._last_list_frame = list_frame
            if not list_obs.is_list_panel:
                scan_outcome = LootScanOutcome(
                    skipped_reason="点击「货轮列表」后未验真列表弹窗",
                    transient_retry=True,
                )
            else:
                scan_outcome = scan_list_and_dispatch(
                    ctx,
                    self._fleet_service,
                    module_id=self._module_id,
                    list_obs=list_obs,
                    initial_list_frame=list_frame,
                    plans=gate.eligible_by_daily,
                    daily_rem=overview.daily_rewards_remaining,
                    now_ms=now_ms,
                    settle=settle,
                    recent_ops=recent_ops,
                    overview=overview,
                )

        finish_now_ms = live_now_ms(ctx)
        wake_plan = compute_loot_next_wakeup(
            finish_now_ms,
            overview=overview,
            gate=gate,
            scan_outcome=scan_outcome,
        )
        extra_cooldowns, peer_drafts = plan_repair_arming(
            ctx,
            module_id=self._module_id,
            finish_now_ms=finish_now_ms,
            gate=gate,
            scan_outcome=scan_outcome,
        )

        result = TreasureLootResult(
            verified=True,
            dispatched_count=scan_outcome.dispatched_count,
            dispatched_entries=scan_outcome.dispatched_entries,
            daily_rewards_remaining=overview.daily_rewards_remaining,
            mega_remaining=overview.mega_remaining,
            medium_remaining=overview.medium_remaining,
            small_remaining=overview.small_remaining,
            refresh_in_s=overview.refresh_in_s,
            next_due_at_ms=wake_plan.next_due_ms,
            skipped_reason=scan_outcome.skipped_reason,
            recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
        )
        ctx.set_module_output(LOOT_OUTPUT_KEY, result)
        await persist_treasure_loot_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=wake_plan.next_due_ms,
            snapshot_payload={
                "dailyRewardsRemaining": result.daily_rewards_remaining,
                "megaRemaining": result.mega_remaining,
                "mediumRemaining": result.medium_remaining,
                "smallRemaining": result.small_remaining,
                "recentOps": list(result.recent_ops),
            },
            extra_cooldowns=extra_cooldowns or None,
        )

        return self._build_final_draft(
            result=result,
            scan_outcome=scan_outcome,
            gate=gate,
            wake_plan=wake_plan,
            peer_drafts=peer_drafts,
        )

    @staticmethod
    def _build_final_draft(
        *,
        result: TreasureLootResult,
        scan_outcome: LootScanOutcome,
        gate: Any,
        wake_plan: Any,
        peer_drafts: dict[str, TaskExecutionDraft],
    ) -> TaskExecutionDraft:
        dispatched_count = scan_outcome.dispatched_count
        inline_repaired = scan_outcome.inline_repaired_indices
        inline_evidences = scan_outcome.inline_repair_evidences
        made_progress = dispatched_count > 0 or bool(inline_repaired)

        if scan_outcome.preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=(
                    *inline_evidences,
                    ActionEvidence(
                        kind="world_treasure_loot",
                        summary=f"preempted: dispatched={dispatched_count}",
                        delta=dispatched_count,
                        verified=True,
                    ),
                ),
            )
        if dispatched_count == 0 and inline_repaired:
            repair_summary = (
                scan_outcome.skipped_reason
                or f"已在选队弹窗直接启动舰队 {[i + 1 for i in inline_repaired]} 普通维修"
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_plan.next_due_ms,
                wait_summary=repair_summary,
                persistent=True,
                claimed_made_progress=True,
                action_evidences=inline_evidences,
                event=TaskEventContribution(
                    module=WORLD_CARD_NAME,
                    title="货轮中途残血维修启动",
                    status="success",
                    desc=repair_summary,
                ),
                peer_drafts=peer_drafts or None,
            )
        if not made_progress:
            return TaskExecutionDraft.waiting_schedule(
                wake_plan.next_due_ms,
                wait_summary=scan_outcome.skipped_reason
                or "搁浅的货轮暂无可出征目标，等待下次刷新",
                persistent=True,
                verified_noop=True,
                verified_noop_reason="treasure_loot_waiting_refresh",
                peer_drafts=peer_drafts or None,
            )

        has_repeat_plan = any(p.repeat_attack for p in gate.eligible_by_daily)
        evidences = (
            *inline_evidences,
            ActionEvidence(
                kind="world_treasure_loot",
                summary=f"dispatched={dispatched_count}, next_due={wake_plan.next_due_ms}",
                delta=dispatched_count,
                verified=True,
            ),
        )
        dispatch_event = build_dispatch_event(result)
        if has_repeat_plan:
            wait_text = (
                f"已出征 {dispatched_count} 支舰队，按单程行军倒计时 {wake_plan.repeat_wait_s} 秒到点复查"
                if wake_plan.repeat_wait_from_march
                else f"已出征 {dispatched_count} 支舰队，等待 {wake_plan.repeat_wait_s} 秒后复查补刀"
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_plan.next_due_ms,
                wait_summary=wait_text,
                persistent=True,
                claimed_made_progress=True,
                action_evidences=evidences,
                event=dispatch_event,
                peer_drafts=peer_drafts or None,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=evidences,
            event=dispatch_event,
            peer_drafts=peer_drafts or None,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        await withdraw_treasure_loot(ctx)

    def build_event(
        self,
        ctx: TaskExecutionContext,
        outcome: Any,
    ) -> TaskEventContribution | None:
        _ = outcome
        result = ctx.get_module_output(LOOT_OUTPUT_KEY)
        if not isinstance(result, TreasureLootResult):
            return None
        if not result.verified:
            return TaskEventContribution(
                module=WORLD_CARD_NAME,
                title="搁浅的货轮巡检异常",
                status="warning",
                desc=result.skipped_reason or "货轮入口或弹窗验真失败",
            )
        if result.dispatched_count > 0:
            return build_dispatch_event(result)
        return TaskEventContribution(
            module=WORLD_CARD_NAME,
            title="搁浅的货轮巡检完成",
            status="info",
            desc=result.skipped_reason or "暂无可出征货轮，已按刷新倒计时排程",
        )


class WorldTreasureLootModule(BaseGameplayModule):
    """搁浅的货轮一期玩法模块薄宿主（`world.treasureLoot`）。"""

    descriptor = ModuleDescriptor(
        module_id=WORLD_TREASURE_LOOT_MODULE_ID,
        target_card=WORLD_CARD_NAME,
        domain="world",
        priority=25,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._loot_task = WorldTreasureLootTask(module_id=WORLD_TREASURE_LOOT_MODULE_ID)
        self._repair_task = WorldTreasureLootRepairTask(
            module_id=WORLD_TREASURE_LOOT_MODULE_ID
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (
            self._loot_task,
            self._repair_task,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(LOOT_OUTPUT_KEY)
        typed_result = result if isinstance(result, TreasureLootResult) else None
        return build_treasure_loot_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_treasure_loot_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "WorldTreasureLootModule",
    "WorldTreasureLootTask",
]
