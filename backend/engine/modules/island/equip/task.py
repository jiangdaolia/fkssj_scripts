"""装备厂自动领取与自动打造自治任务单元与模块宿主（`island.equip`）。"""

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
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.modules.island.equip.card import (
    build_equip_card,
    build_equip_event,
)
from backend.engine.modules.island.equip.ops import (
    navigate_and_verify_forge_target,
    open_and_verify_equip_panel,
    scan_equip_material_matrix,
    start_forge_and_confirm,
    sync_equip_universal_checkbox,
)
from backend.engine.modules.island.equip.state import (
    EQUIP_CARD_NAME,
    EQUIP_RUNTIME_SNAPSHOT_KEY,
    MAX_RECENT_OPS,
    build_equip_snapshot_payload,
    deduct_forged_slot_stock,
    equip_cfg_slice,
    finish_or_wait_draft,
    is_equip_enabled,
    persist_equip_state,
    read_snapshot_dict,
    read_stored_next_due_ms,
)
from backend.engine.modules.island.equip.vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_DEFAULT_RETRY_COOLDOWN_S,
    EQUIP_FORGE_FINISH_BUFFER_MS,
    EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S,
    EQUIP_QUALITY_BY_CODE,
    EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
    EquipForgeResult,
    EquipMaterialSlot,
    EquipPanelObservation,
    choose_equip_forge_candidate,
    normalize_equip_qualities,
    normalize_equip_types,
    observe_equip_panel,
    parse_equip_countdown_s,
    resolve_ordered_equip_qualities,
    resolve_rotated_equip_types,
    update_slots_from_obs,
)
from backend.engine.shared.matrix_panel import (
    read_weekly_aligned_due_ms,
    sync_universal_for_quality,
)
from backend.engine.shared.navigation import dismiss_and_withdraw_to_clean_hud
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s,
    raise_if_interrupted,
    sleep_interruptible,
)
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    get_equip_quality_score,
    record_weekly_estimated_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT

EQUIP_MODULE_ID = "island.equip"
EQUIP_FORGE_TASK_ID = "island.equip:forge"
_EQUIP_OUTPUT_KEY = "island.equip:forge"
_ENTRY_COLLECT_BLOCKED_KEY = "island.equip:_collect_blocked"
_ENTRY_WEEKLY_SUPPRESSED_KEY = "island.equip:_weekly_suppressed"
_ENTRY_COLLECTED_COUNT_KEY = "island.equip:_collected_count"
_ENTRY_OBS_KEY = "island.equip:_entry_obs"


def _restore_prev_slots(
    prev_snap: Mapping[str, Any],
) -> dict[tuple[str, str], EquipMaterialSlot]:
    slots: dict[tuple[str, str], EquipMaterialSlot] = {}
    raw_prev_slots = prev_snap.get("materialSlots")
    if isinstance(raw_prev_slots, list):
        for item in raw_prev_slots:
            if isinstance(item, Mapping):
                parsed = EquipMaterialSlot.from_dict(item)
                if parsed is not None:
                    slots[(parsed.equip_type, parsed.quality_code)] = parsed
    return slots


class IslandEquipForgeTask(BaseAutonomousTask):
    """装备厂自动领取与自动打造一等自治任务单元（`island.equip:forge`）。"""

    descriptor = TaskDescriptor(
        task_id=EQUIP_FORGE_TASK_ID,
        display_name="装备厂自动锻造",
        group_display_name="装备厂",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=59,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "equip", "enabled"),
            ("island", "equip", "collect"),
            ("island", "equip", "make"),
            ("island", "equip", "makeTypes"),
            ("island", "equip", "makeQualities"),
            ("island", "equip", "universal"),
            ("basic", "reconnectInterval"),
            *weekly_watched_config_paths("equipment"),
        ),
        implemented_config_paths=(
            "island.equip.enabled",
            "island.equip.collect",
            "island.equip.make",
            "island.equip.makeTypes",
            "island.equip.makeQualities",
            "island.equip.universal",
            *weekly_implemented_config_paths("equipment"),
        ),
    )

    def __init__(self, *, module_id: str = EQUIP_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_equip_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        weekly_decision = evaluate_weekly_gating(
            "equipment", now_ms=view.now_ms, view=view
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            assert weekly_decision.wake_at_ms is not None
            return TaskEligibility.waiting_schedule(
                weekly_decision.wake_at_ms,
                reason=weekly_decision.reason,
                persistent=True,
            )

        next_due = read_stored_next_due_ms(view.runtime_state, self._module_id)
        aligned_due = read_weekly_aligned_due_ms(
            view.runtime_state,
            self._module_id,
            cooldown_key=EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
            snapshot_key=EQUIP_RUNTIME_SNAPSHOT_KEY,
        )
        if next_due is not None and aligned_due is not None and next_due == aligned_due:
            next_due = None

        if next_due is not None and view.now_ms < next_due:
            effective_due, _ = align_due_with_weekly_window(next_due, weekly_decision)
            return TaskEligibility.waiting_schedule(
                effective_due,
                reason="equip_forge_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        if not is_equip_enabled(view):
            return None

        weekly_decision = evaluate_weekly_gating(
            "equipment",
            now_ms=int(view.now_ms),
            desired_config=view.desired_config,
            view=view,
            ctx=view.ctx,
            daily_ledger=view.daily_ledger,
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            if (
                weekly_decision.wake_at_ms is not None
                and int(weekly_decision.wake_at_ms) > int(view.now_ms)
            ):
                return WakeupCandidate(
                    wake_at_ms=int(weekly_decision.wake_at_ms),
                    source="equip_due",
                    reason=weekly_decision.reason or "周活动装备锻造窗口唤醒",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )
            return None

        raw_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=_EQUIP_OUTPUT_KEY,
            cooldown_key=EQUIP_COOLDOWN_KEY,
            filter_future=True,
        )
        if raw_due is None:
            return None

        aligned_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key="",
            cooldown_key=EQUIP_WEEKLY_ALIGNED_COOLDOWN_KEY,
            filter_future=False,
        )
        if aligned_due is not None and raw_due == aligned_due:
            return None

        effective_due = raw_due
        if (
            weekly_decision.gating_active
            and weekly_decision.window_end_ms is not None
            and weekly_decision.next_window_start_ms is not None
            and raw_due >= int(weekly_decision.window_end_ms)
        ):
            effective_due = int(weekly_decision.next_window_start_ms)

        if effective_due <= int(view.now_ms):
            return None
        return WakeupCandidate(
            wake_at_ms=effective_due,
            source="equip_due",
            reason="装备厂锻造冷却到期唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        cfg = equip_cfg_slice(ctx)
        allow_collect = bool(cfg.get("collect", True))
        ctx.set_module_output(_ENTRY_COLLECT_BLOCKED_KEY, False)
        ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, None)
        ctx.set_module_output(_ENTRY_COLLECTED_COUNT_KEY, 0)
        ctx.set_module_output(_ENTRY_OBS_KEY, None)

        weekly_decision = evaluate_weekly_gating(
            "equipment", now_ms=live_now_ms(ctx), ctx=ctx
        )
        if weekly_decision.gating_active and weekly_decision.suppressed:
            ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, weekly_decision)
            return EntryVerificationResult.ok(
                target_name="equip_weekly_suppressed",
                meta={"reason": weekly_decision.reason},
            )

        return open_and_verify_equip_panel(
            ctx,
            allow_collect=allow_collect,
            wait_s=post_click_settle_s(ctx),
            entry_collect_blocked_key=_ENTRY_COLLECT_BLOCKED_KEY,
            entry_collected_count_key=_ENTRY_COLLECTED_COUNT_KEY,
            entry_obs_key=_ENTRY_OBS_KEY,
        )

    async def _persist_and_return_non_forge(
        self,
        ctx: TaskExecutionContext,
        *,
        result: EquipForgeResult,
        slots: Mapping[tuple[str, str], EquipMaterialSlot],
        last_forged_type: str | None,
        recent_ops: list[dict[str, Any]],
        next_due_ms: int,
        now_ms: int,
        weekly_aligned_due_at: int | None,
        active_forging_scored: bool,
        wait_summary: str,
        noop_reason: str,
        collect_summary: str | None = None,
    ) -> TaskExecutionDraft:
        ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
        await persist_equip_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due_ms,
            now_ms=now_ms,
            snapshot_payload=build_equip_snapshot_payload(
                result=result,
                slots=slots,
                last_forged_type=last_forged_type,
                recent_ops=recent_ops,
                active_forging_scored=active_forging_scored,
            ),
            weekly_aligned_due_at=weekly_aligned_due_at,
        )
        return finish_or_wait_draft(
            collected_count=result.collected_count,
            next_due_ms=next_due_ms,
            wait_summary=wait_summary,
            noop_reason=noop_reason,
            collect_summary=collect_summary,
        )

    async def _record_collected_score_and_op(
        self,
        ctx: TaskExecutionContext,
        *,
        collected_count: int,
        now_ms: int,
        prev_active_quality: str | None,
        prev_active_scored: bool,
        weekly_decision: WeeklyGatingDecision,
        recent_ops: list[dict[str, Any]],
    ) -> tuple[int, WeeklyGatingDecision]:
        collect_score_added = 0
        if (
            weekly_decision.gating_active
            and not weekly_decision.suppressed
            and prev_active_quality is not None
            and not prev_active_scored
        ):
            collect_score_added = get_equip_quality_score(prev_active_quality)
            if collect_score_added > 0:
                await record_weekly_estimated_score(
                    ctx,
                    "equipment",
                    delta=collect_score_added,
                    now_ms=now_ms,
                    category=f"collect_{prev_active_quality}",
                    count=collected_count,
                )
                weekly_decision = evaluate_weekly_gating(
                    "equipment", now_ms=now_ms, ctx=ctx
                )
        score_note = (
            f"（+{collect_score_added} 估算积分）" if collect_score_added > 0 else ""
        )
        recent_ops.insert(
            0,
            {
                "time": format_shanghai_hhmmss(now_ms),
                "title": "领取完工装备",
                "gains": f"{collected_count} 件{score_note}",
            },
        )
        return collect_score_added, weekly_decision

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        cfg = equip_cfg_slice(ctx)
        allow_make = bool(cfg.get("make", False))
        allow_universal = bool(cfg.get("universal", False))
        make_types = normalize_equip_types(
            cfg.get("makeTypes") if isinstance(cfg.get("makeTypes"), list) else ()
        )
        make_qualities = normalize_equip_qualities(
            cfg.get("makeQualities")
            if isinstance(cfg.get("makeQualities"), list)
            else ()
        )

        prev_snap = read_snapshot_dict(ctx.runtime_state)
        equip_daily: Mapping[str, Any] = {}
        if hasattr(ctx, "get_module_daily_state"):
            try:
                raw_daily = ctx.get_module_daily_state(self._module_id)
                if isinstance(raw_daily, Mapping):
                    equip_daily = raw_daily
            except Exception:
                equip_daily = {}
        last_forged_type = (
            str(prev_snap.get("lastForgedType") or "").strip()
            or str(equip_daily.get("lastForgedType") or "").strip()
            or None
        )
        recent_ops: list[dict[str, Any]] = (
            list(prev_snap.get("recentOps"))
            if isinstance(prev_snap.get("recentOps"), list)
            else []
        )

        weekly_decision = ctx.get_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY)
        if not isinstance(weekly_decision, WeeklyGatingDecision):
            weekly_decision = evaluate_weekly_gating(
                "equipment", now_ms=now_ms, ctx=ctx
            )

        # Case 0: 周活动「活动日门控」抑制态 -> 零点击休眠并对齐下个周五起点
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and weekly_decision.wake_at_ms is not None
        ):
            aligned_due = int(weekly_decision.wake_at_ms)
            result = EquipForgeResult(
                verified=True,
                panel_state=str(prev_snap.get("panelState") or "idle"),
                next_due_at_ms=aligned_due,
                active_forging_type=prev_snap.get("activeForgingType"),
                active_forging_quality=prev_snap.get("activeForgingQuality"),
                forge_level=prev_snap.get("forgeLevel"),
                forge_exp_current=prev_snap.get("forgeExpCurrent"),
                forge_exp_total=prev_snap.get("forgeExpTotal"),
                gold=prev_snap.get("gold"),
                skipped_reason=weekly_decision.summary,
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
                weekly_suppressed=True,
                weekly_summary=weekly_decision.summary,
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=aligned_due,
                now_ms=now_ms,
                snapshot_payload={
                    **prev_snap,
                    "recentOps": recent_ops[:MAX_RECENT_OPS],
                },
                weekly_aligned_due_at=aligned_due,
            )
            return TaskExecutionDraft.waiting_schedule(
                aligned_due,
                persistent=True,
                wait_summary=weekly_decision.summary,
                verified_noop=True,
                verified_noop_reason=weekly_decision.reason,
            )

        # Case A: 完工但关闭自动领取 -> 零点击退避 30 分钟
        if bool(ctx.get_module_output(_ENTRY_COLLECT_BLOCKED_KEY, False)):
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000,
                weekly_decision,
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="blocked",
                next_due_at_ms=next_due,
                skipped_reason="装备已完工，因未开启自动领取暂不收取",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            await persist_equip_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due,
                now_ms=now_ms,
                snapshot_payload={
                    **prev_snap,
                    "panelState": "blocked",
                    "recentOps": recent_ops[:MAX_RECENT_OPS],
                },
                weekly_aligned_due_at=aligned_due,
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary="装备已完工，因未开启自动领取暂不收取",
                verified_noop=True,
                verified_noop_reason="collect_disabled_with_ready_badge",
            )

        collected_count = int(ctx.get_module_output(_ENTRY_COLLECTED_COUNT_KEY, 0) or 0)
        obs = ctx.get_module_output(_ENTRY_OBS_KEY)
        if not isinstance(obs, EquipPanelObservation) or not obs.is_equip_panel:
            obs = observe_equip_panel(ctx, capture_frame(ctx))
        if not obs.is_equip_panel:
            result = EquipForgeResult(
                verified=False,
                panel_state="unknown",
                collected_count=collected_count,
                skipped_reason="装备厂面板未通过验真",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("装备厂面板未通过验真")

        weekly_score_delta = 0
        prev_active_quality = (
            str(prev_snap.get("activeForgingQuality") or "").strip()
            or str(equip_daily.get("activeForgingQuality") or "").strip()
            or None
        )
        prev_active_scored = bool(
            prev_snap.get(
                "activeForgingScored",
                equip_daily.get("activeForgingScored", False),
            )
        )
        if collected_count > 0:
            added, weekly_decision = await self._record_collected_score_and_op(
                ctx,
                collected_count=collected_count,
                now_ms=now_ms,
                prev_active_quality=prev_active_quality,
                prev_active_scored=prev_active_scored,
                weekly_decision=weekly_decision,
                recent_ops=recent_ops,
            )
            weekly_score_delta += added

        slots = _restore_prev_slots(prev_snap)
        detail_verified_keys: set[tuple[str, str]] = set()
        update_slots_from_obs(
            slots,
            obs,
            tab_type=obs.active_type or "枪械",
            detail_verified_keys=detail_verified_keys,
        )
        if obs.active_quality is not None and obs.universal_stock is not None:
            sync_universal_for_quality(
                slots,
                quality_code=obs.active_quality,
                universal_stock=obs.universal_stock,
            )

        # Case B: 当前正在锻造中 -> 读取实测剩余倒计时精确排程（绝不点「加速」）
        if obs.state == "forging" and (obs.remaining_s is None or obs.remaining_s <= 0):
            if post_click_settle_s(ctx) > 0.0:
                sleep_interruptible(ctx, 1.5)
                recheck_obs = observe_equip_panel(ctx, capture_frame(ctx))
                if recheck_obs.is_equip_panel:
                    obs = recheck_obs
                    update_slots_from_obs(
                        slots,
                        obs,
                        tab_type=obs.active_type or "枪械",
                        detail_verified_keys=detail_verified_keys,
                    )

        if obs.state == "forging":
            rem_s = obs.remaining_s
            wait_ms = (
                int(rem_s) * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS
                if (rem_s is not None and rem_s > 0)
                else EQUIP_FORGING_UNKNOWN_TIMER_COOLDOWN_S * 1000
            )
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + wait_ms, weekly_decision
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="forging",
                collected_count=collected_count,
                active_forging_type=obs.active_type,
                active_forging_quality=obs.active_quality,
                remaining_s=rem_s,
                next_due_at_ms=next_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            return await self._persist_and_return_non_forge(
                ctx,
                result=result,
                slots=slots,
                last_forged_type=last_forged_type,
                recent_ops=recent_ops,
                next_due_ms=next_due,
                now_ms=now_ms,
                weekly_aligned_due_at=aligned_due,
                active_forging_scored=prev_active_scored,
                wait_summary="equip_forging_in_progress",
                noop_reason="forging_in_progress",
            )

        # Case B2: 领取预造装备后估算积分已达标 -> 立即切回抑制态，不再开造
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and weekly_decision.wake_at_ms is not None
        ):
            aligned_due = int(weekly_decision.wake_at_ms)
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=aligned_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                skipped_reason=weekly_decision.summary,
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=True,
                weekly_summary=weekly_decision.summary,
            )
            return await self._persist_and_return_non_forge(
                ctx,
                result=result,
                slots=slots,
                last_forged_type=last_forged_type,
                recent_ops=recent_ops,
                next_due_ms=aligned_due,
                now_ms=now_ms,
                weekly_aligned_due_at=aligned_due,
                active_forging_scored=False,
                wait_summary=weekly_decision.summary,
                noop_reason=weekly_decision.reason,
                collect_summary=f"领取完工装备 {collected_count} 件并达成周活动估算积分目标",
            )

        # Case C: 空闲但未开启自动打造
        if not allow_make:
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000, weekly_decision
            )
            reason_msg = (
                "已领取完工装备，自动打造未开启"
                if collected_count > 0
                else "装备厂空闲，自动打造未开启"
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=next_due,
                forge_level=obs.forge_level,
                forge_exp_current=obs.forge_exp_current,
                forge_exp_total=obs.forge_exp_total,
                gold=obs.gold,
                material_slots=dict(slots),
                skipped_reason=reason_msg,
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            return await self._persist_and_return_non_forge(
                ctx,
                result=result,
                slots=slots,
                last_forged_type=last_forged_type,
                recent_ops=recent_ops,
                next_due_ms=next_due,
                now_ms=now_ms,
                weekly_aligned_due_at=aligned_due,
                active_forging_scored=False,
                wait_summary=reason_msg,
                noop_reason="make_disabled",
            )

        # Case D: 空闲且开启自动打造 -> 扫描三类页签 & 候选品质，选出最优可打造项
        wait_s = post_click_settle_s(ctx)
        ordered_types = resolve_rotated_equip_types(
            make_types, last_forged_type=last_forged_type
        )
        quality_order_override = (
            weekly_decision.quality_order_override
            if weekly_decision.gating_active and not weekly_decision.suppressed
            else None
        )
        ordered_qualities = resolve_ordered_equip_qualities(
            make_qualities,
            quality_order=quality_order_override or "asc",
        )
        scan = scan_equip_material_matrix(
            ctx,
            obs=obs,
            slots=slots,
            detail_verified_keys=detail_verified_keys,
            ordered_types=ordered_types,
            ordered_qualities=ordered_qualities,
            allow_universal=allow_universal,
            wait_s=wait_s,
        )
        if scan.preempt_draft is not None:
            return scan.preempt_draft

        current_obs = scan.current_obs
        gold = scan.gold
        candidate = choose_equip_forge_candidate(
            slots,
            make_types=make_types,
            make_qualities=make_qualities,
            allow_universal=allow_universal,
            gold=gold,
            last_forged_type=last_forged_type,
            quality_order=quality_order_override,
        )
        if candidate is None:
            next_due, aligned_due = align_due_with_weekly_window(
                now_ms + EQUIP_DEFAULT_RETRY_COOLDOWN_S * 1000, weekly_decision
            )
            result = EquipForgeResult(
                verified=True,
                panel_state="idle",
                collected_count=collected_count,
                next_due_at_ms=next_due,
                forge_level=current_obs.forge_level,
                forge_exp_current=current_obs.forge_exp_current,
                forge_exp_total=current_obs.forge_exp_total,
                gold=gold,
                material_slots=dict(slots),
                skipped_reason="所选装备的打造材料或金币不足",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
                weekly_score_delta=weekly_score_delta,
                weekly_suppressed=bool(weekly_decision.suppressed),
                weekly_summary=(
                    weekly_decision.summary if weekly_decision.gating_active else ""
                ),
            )
            return await self._persist_and_return_non_forge(
                ctx,
                result=result,
                slots=slots,
                last_forged_type=last_forged_type,
                recent_ops=recent_ops,
                next_due_ms=next_due,
                now_ms=now_ms,
                weekly_aligned_due_at=aligned_due,
                active_forging_scored=False,
                wait_summary="所选装备的打造材料或金币不足",
                noop_reason="materials_or_gold_insufficient",
            )

        current_obs, target_verified = navigate_and_verify_forge_target(
            ctx,
            current_obs=current_obs,
            current_tab=scan.current_tab,
            candidate=candidate,
            wait_s=wait_s,
        )
        if not target_verified:
            result = EquipForgeResult(
                verified=False,
                panel_state=current_obs.state,
                collected_count=collected_count,
                forge_level=current_obs.forge_level,
                forge_exp_current=current_obs.forge_exp_current,
                forge_exp_total=current_obs.forge_exp_total,
                gold=gold,
                material_slots=dict(slots),
                skipped_reason="切换目标品质后未能通过开造前核验",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("切换目标品质后未能通过开造前核验")

        desired_checked = bool(candidate.needs_universal and allow_universal)
        if not sync_equip_universal_checkbox(
            ctx,
            current_obs=current_obs,
            desired_checked=desired_checked,
            wait_s=wait_s,
        ):
            result = EquipForgeResult(
                verified=False,
                panel_state="idle",
                collected_count=collected_count,
                forge_level=current_obs.forge_level,
                forge_exp_current=current_obs.forge_exp_current,
                forge_exp_total=current_obs.forge_exp_total,
                gold=gold,
                material_slots=dict(slots),
                skipped_reason="快速兑换勾选态同步未生效，终止开造防误耗万能图纸",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded(
                "快速兑换勾选态同步未生效，终止开造防误耗万能图纸"
            )

        after_obs, forge_confirmed = start_forge_and_confirm(
            ctx,
            current_obs=current_obs,
            candidate=candidate,
            wait_s=wait_s,
        )
        if not forge_confirmed:
            result = EquipForgeResult(
                verified=False,
                panel_state=after_obs.state,
                collected_count=collected_count,
                forge_level=after_obs.forge_level or current_obs.forge_level,
                forge_exp_current=after_obs.forge_exp_current
                or current_obs.forge_exp_current,
                forge_exp_total=after_obs.forge_exp_total
                or current_obs.forge_exp_total,
                gold=after_obs.gold if after_obs.gold is not None else gold,
                material_slots=dict(slots),
                skipped_reason="点击开始锻造后未检测到进入锻造状态",
                recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
            return TaskExecutionDraft.degraded("点击开始锻造后未检测到进入锻造状态")

        fallback_dur_s = (
            parse_equip_countdown_s(candidate.duration_text)
            or EQUIP_QUALITY_BY_CODE[candidate.quality_code].default_duration_s
        )
        rem_s = (
            after_obs.remaining_s
            if (after_obs.remaining_s is not None and after_obs.remaining_s > 0)
            else fallback_dur_s
        )
        raw_next_due = now_ms + int(rem_s) * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS

        forge_score_added = 0
        active_forging_scored = False
        if weekly_decision.gating_active and not weekly_decision.suppressed:
            forge_score_added = get_equip_quality_score(candidate.quality_code)
            if forge_score_added > 0:
                await record_weekly_estimated_score(
                    ctx,
                    "equipment",
                    delta=forge_score_added,
                    now_ms=now_ms,
                    category=f"forge_{candidate.quality_code}",
                    count=1,
                )
                weekly_score_delta += forge_score_added
                active_forging_scored = True
                weekly_decision = evaluate_weekly_gating(
                    "equipment", now_ms=now_ms, ctx=ctx
                )

        next_due, aligned_due = align_due_with_weekly_window(
            raw_next_due, weekly_decision
        )
        q_label = EQUIP_QUALITY_BY_CODE[candidate.quality_code].label
        univ_tag = "+万能" if desired_checked else ""
        score_tag = (
            f" · +{forge_score_added} 估算积分" if forge_score_added > 0 else ""
        )
        recent_ops.insert(
            0,
            {
                "time": format_shanghai_hhmmss(now_ms),
                "title": f"开始锻造 {q_label}{candidate.equip_type}{univ_tag}",
                "gains": f"剩余 {rem_s // 60} 分 {rem_s % 60} 秒{score_tag}",
            },
        )
        deduct_forged_slot_stock(
            slots,
            equip_type=candidate.equip_type,
            quality_code=candidate.quality_code,
            material_need=candidate.material_need,
            used_universal=desired_checked,
        )

        result = EquipForgeResult(
            verified=True,
            panel_state="forging",
            collected_count=collected_count,
            forged_count=1,
            forged_type=candidate.equip_type,
            forged_quality=candidate.quality_code,
            used_universal=desired_checked,
            active_forging_type=candidate.equip_type,
            active_forging_quality=candidate.quality_code,
            remaining_s=rem_s,
            next_due_at_ms=next_due,
            forge_level=after_obs.forge_level or current_obs.forge_level,
            forge_exp_current=after_obs.forge_exp_current
            or current_obs.forge_exp_current,
            forge_exp_total=after_obs.forge_exp_total or current_obs.forge_exp_total,
            gold=after_obs.gold if after_obs.gold is not None else gold,
            material_slots=dict(slots),
            recent_ops=tuple(recent_ops[:MAX_RECENT_OPS]),
            weekly_score_delta=weekly_score_delta,
            weekly_suppressed=bool(weekly_decision.suppressed),
            weekly_summary=(
                weekly_decision.summary if weekly_decision.gating_active else ""
            ),
        )
        ctx.set_module_output(_EQUIP_OUTPUT_KEY, result)
        await persist_equip_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due,
            now_ms=now_ms,
            snapshot_payload=build_equip_snapshot_payload(
                result=result,
                slots=slots,
                last_forged_type=candidate.equip_type,
                recent_ops=recent_ops,
                active_forging_scored=active_forging_scored,
            ),
            weekly_aligned_due_at=aligned_due,
        )
        forge_title = (
            f"领取 {collected_count} 件并开始锻造 {q_label}{candidate.equip_type}{univ_tag}"
            if collected_count > 0
            else f"开始锻造 {q_label}{candidate.equip_type}{univ_tag}"
        )
        forge_desc = (
            f"{forge_title} · 预计 {format_shanghai_hhmmss(next_due)} 完工"
            f"（约 {rem_s // 60} 分 {rem_s % 60} 秒{score_tag}）"
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="equip_forge",
                    summary=forge_title,
                    delta=collected_count + 1,
                    verified=True,
                ),
            ),
            event=TaskEventContribution(
                module=EQUIP_CARD_NAME,
                title=forge_title,
                desc=forge_desc,
                status="success",
                meta={
                    "collectedCount": collected_count,
                    "forgedType": candidate.equip_type,
                    "forgedQuality": candidate.quality_code,
                    "usedUniversal": desired_checked,
                    "remainingSecs": rem_s,
                    "nextDueAtMs": next_due,
                },
            ),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        wait_s = post_click_settle_s(ctx)
        dismiss_and_withdraw_to_clean_hud(
            ctx,
            label_prefix="equip:withdraw",
            dismiss_pt=CONGRATS_SAFE_BLANK_PT,
            max_steps=6,
            safe_radius_px=None,
            settle_s=max(0.6, wait_s) if wait_s > 0.0 else wait_s,
            back_label_suffix="red_back",
            dismiss_label_suffix="dismiss",
            step_index_base=1,
            verify_final_frame=False,
        )

    def build_event(
        self,
        ctx: TaskExecutionContext,
        outcome: Any,
    ) -> TaskEventContribution | None:
        _ = outcome
        result = ctx.get_module_output(_EQUIP_OUTPUT_KEY)
        return build_equip_event(
            ctx, result if isinstance(result, EquipForgeResult) else None
        )


class IslandEquipModule(BaseGameplayModule):
    """装备厂自动领取与自动打造玩法模块薄宿主（`island.equip`）。"""

    descriptor = ModuleDescriptor(
        module_id=EQUIP_MODULE_ID,
        target_card=EQUIP_CARD_NAME,
        domain="island",
        priority=59,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._forge_task = IslandEquipForgeTask(module_id=EQUIP_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._forge_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(_EQUIP_OUTPUT_KEY)
        typed_result = result if isinstance(result, EquipForgeResult) else None
        return build_equip_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_equip_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "EQUIP_FORGE_TASK_ID",
    "EQUIP_MODULE_ID",
    "IslandEquipForgeTask",
    "IslandEquipModule",
    "is_equip_enabled",
]
