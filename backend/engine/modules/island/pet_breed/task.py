"""海兽培育室一期自动领取、自动培育与每日养一只自治任务单元与模块宿主（`island.pet.breed`）。"""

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
from backend.engine.modules.island._supply_helpers import _STAGE1_CAMERA_RESET_KEY
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.modules.island.pet_breed.card import (
    PET_CARD_NAME,
    build_pet_breed_card,
    build_pet_breed_event,
)
from backend.engine.modules.island.pet_breed.ops import (
    check_congrats_overlay as _check_congrats_overlay,
    claim_ready_pets,
    scan_gene_matrix,
    select_species_and_quality,
    sync_universal_checkbox,
)
from backend.engine.modules.island.pet_breed.state import (
    PET_BREED_RUNTIME_SNAPSHOT_KEY,
    compute_pet_finish_schedule,
    compute_pet_post_window_wake_ms,
    compute_pet_weekly_suppressed_wake_ms,
    deduct_gene_slot_after_breed,
    format_op_time as _format_op_time,
    is_pet_daily_breed_done_today,
    persist_pet_breed_state as _persist_pet_breed_state,
    pop_claimed_pending_pets as _pop_claimed_pending_pets,
    read_daily_state_dict as _read_daily_state_dict,
    read_pending_claim_pets as _read_pending_claim_pets,
    read_snapshot_dict as _read_snapshot_dict,
    read_stored_next_due_ms as _read_stored_next_due_ms,
    today_shanghai_str as _today_shanghai_str,
)
from backend.engine.modules.island.pet_breed.vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_DEFAULT_RETRY_COOLDOWN_S,
    PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
    PET_QUALITIES_ASC,
    PET_QUALITY_BY_CODE,
    PET_REWARD_DISMISS_PT,
    PET_SHORTCUT_PT,
    PET_START_BREED_SAFE_PT,
    PetBreedPanelObservation,
    PetBreedResult,
    PetGeneStockSlot,
    choose_pet_breed_candidate,
    normalize_pet_species_list,
    observe_pet_breed_panel,
    resolve_allowed_pet_qualities,
    resolve_rotated_pet_species,
)
from backend.engine.shared.matrix_panel import (
    read_weekly_aligned_due_ms as _read_weekly_aligned_due_ms,
)
from backend.engine.shared.navigation import dismiss_and_withdraw_to_clean_hud
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    evaluate_weekly_gating,
    get_pet_quality_score,
    record_weekly_estimated_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)

PET_BREED_MODULE_ID = "island.pet.breed"
PET_BREED_TASK_ID = "island.pet.breed:breed"
_PET_BREED_OUTPUT_KEY = "island.pet.breed:breed"
_ENTRY_OBS_KEY = "island.pet.breed:_entry_obs"
_ENTRY_WEEKLY_SUPPRESSED_KEY = "island.pet.breed:_weekly_suppressed"
_MAX_RECENT_OPS = 10
_MAX_BREED_SLOTS_PER_RUN = 3


def _pet_cfg_slice(cfg_source: Any) -> Mapping[str, Any]:
    raw = cfg_source.get_config_slice("island", "pet")
    return raw if isinstance(raw, Mapping) else {}


def is_pet_breed_enabled(cfg_source: Any) -> bool:
    cfg = _pet_cfg_slice(cfg_source)
    if not bool(cfg.get("enabled", False)):
        return False
    return (
        bool(cfg.get("claim", True))
        or bool(cfg.get("breed", False))
        or bool(cfg.get("dailyBreed", False))
    )


def _resolve_retry_cooldown_s(ctx: TaskExecutionContext) -> int:
    basic_cfg = ctx.get_config_slice("basic")
    if isinstance(basic_cfg, Mapping):
        raw = basic_cfg.get("reconnectInterval")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            return max(300, min(PET_BREED_DEFAULT_RETRY_COOLDOWN_S, int(raw) * 60))
    return PET_BREED_DEFAULT_RETRY_COOLDOWN_S


class IslandPetBreedTask(BaseAutonomousTask):
    """海兽培育室一期自动领取、自动培育与每日养一只自治任务单元（`island.pet.breed:breed`）。"""

    descriptor = TaskDescriptor(
        task_id=PET_BREED_TASK_ID,
        display_name="海兽培育室自动培育",
        group_display_name="海兽",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=60,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "pet", "enabled"),
            ("island", "pet", "claim"),
            ("island", "pet", "breed"),
            ("island", "pet", "breedSpecies"),
            ("island", "pet", "breedMinQuality"),
            ("island", "pet", "universal"),
            ("island", "pet", "dailyBreed"),
            ("basic", "reconnectInterval"),
            *weekly_watched_config_paths("pet"),
        ),
        implemented_config_paths=(
            "island.pet.enabled",
            "island.pet.claim",
            "island.pet.breed",
            "island.pet.breedSpecies",
            "island.pet.breedMinQuality",
            "island.pet.universal",
            "island.pet.dailyBreed",
            *weekly_implemented_config_paths("pet"),
        ),
    )

    def __init__(self, *, module_id: str = PET_BREED_MODULE_ID) -> None:
        self._module_id = module_id

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        if not is_pet_breed_enabled(view):
            return None

        cfg = _pet_cfg_slice(view)
        daily_breed_enabled = bool(cfg.get("dailyBreed", False))
        now_i = int(view.now_ms)

        weekly_decision = evaluate_weekly_gating(
            "pet",
            now_ms=now_i,
            desired_config=view.desired_config,
            view=view,
            ctx=view.ctx,
            daily_ledger=view.daily_ledger,
        )
        daily_done = is_pet_daily_breed_done_today(
            view.runtime_state,
            self._module_id,
            now_i,
            daily_ledger=view.daily_ledger,
            view=view,
            ctx=view.ctx,
        )

        if weekly_decision.gating_active and weekly_decision.suppressed:
            suppressed_wake = compute_pet_weekly_suppressed_wake_ms(
                now_ms=now_i,
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            if (
                not daily_breed_enabled
                or daily_done
                or weekly_decision.phase == "score_reached"
            ):
                if suppressed_wake > now_i:
                    return WakeupCandidate(
                        wake_at_ms=suppressed_wake,
                        source="pet_breed_due",
                        reason=weekly_decision.reason or "周活动海兽培育窗口唤醒",
                        module_id=self._module_id,
                        task_id=self.descriptor.task_id,
                    )
                return None

            raw_sup_due = resolve_module_cooldown_due_ms(
                view,
                module_id=self._module_id,
                output_key=_PET_BREED_OUTPUT_KEY,
                cooldown_key=PET_BREED_COOLDOWN_KEY,
                filter_future=True,
            )
            if raw_sup_due is None:
                return None
            aligned_due = resolve_module_cooldown_due_ms(
                view,
                module_id=self._module_id,
                output_key="",
                cooldown_key=PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
                filter_future=False,
            )
            aligned_mode = str(
                _read_snapshot_dict(view.runtime_state).get("weeklyAlignedMode") or ""
            ).strip()
            if (
                aligned_due is not None
                and raw_sup_due == aligned_due
                and aligned_mode == "suppressed_idle"
            ):
                return None
            wake_ms = min(raw_sup_due, suppressed_wake)
            if wake_ms <= now_i:
                return None
            return WakeupCandidate(
                wake_at_ms=wake_ms,
                source="pet_breed_due",
                reason="海兽培育室每日养一只冷却唤醒",
                module_id=self._module_id,
                task_id=self.descriptor.task_id,
            )

        raw_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=_PET_BREED_OUTPUT_KEY,
            cooldown_key=PET_BREED_COOLDOWN_KEY,
            filter_future=True,
        )
        if raw_due is None:
            return None

        aligned_due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key="",
            cooldown_key=PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
            filter_future=False,
        )
        if aligned_due is not None and raw_due == aligned_due:
            return None

        effective_due = raw_due
        if (
            weekly_decision.gating_active
            and not (daily_breed_enabled and not daily_done)
            and weekly_decision.window_end_ms is not None
            and raw_due >= int(weekly_decision.window_end_ms)
        ):
            post_wake = compute_pet_post_window_wake_ms(
                now_ms=now_i,
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            if post_wake is not None:
                effective_due = post_wake

        if effective_due <= now_i:
            return None
        return WakeupCandidate(
            wake_at_ms=effective_due,
            source="pet_breed_due",
            reason="海兽培育室最短倒计时唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_pet_breed_enabled(view):
            return TaskEligibility.disabled("switch_disabled")

        cfg = _pet_cfg_slice(view)
        daily_breed_enabled = bool(cfg.get("dailyBreed", False))
        daily_done = is_pet_daily_breed_done_today(
            view.runtime_state,
            self._module_id,
            view.now_ms,
            daily_ledger=view.daily_ledger,
            view=view,
        )
        weekly_decision = evaluate_weekly_gating("pet", now_ms=view.now_ms, view=view)
        is_suppressed = weekly_decision.gating_active and weekly_decision.suppressed

        if is_suppressed and (
            not daily_breed_enabled
            or daily_done
            or weekly_decision.phase == "score_reached"
        ):
            wake_ms = compute_pet_weekly_suppressed_wake_ms(
                now_ms=view.now_ms,
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=weekly_decision.reason,
                persistent=True,
            )

        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        aligned_due = _read_weekly_aligned_due_ms(
            view.runtime_state,
            self._module_id,
            cooldown_key=PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
            snapshot_key=PET_BREED_RUNTIME_SNAPSHOT_KEY,
        )
        aligned_mode = str(
            _read_snapshot_dict(view.runtime_state).get("weeklyAlignedMode") or ""
        ).strip()

        if is_suppressed:
            if (
                next_due is not None
                and aligned_due is not None
                and next_due == aligned_due
                and aligned_mode == "suppressed_idle"
            ):
                next_due = None
            if next_due is not None and view.now_ms < next_due:
                suppressed_cap = compute_pet_weekly_suppressed_wake_ms(
                    now_ms=view.now_ms,
                    weekly_decision=weekly_decision,
                    daily_breed_enabled=daily_breed_enabled,
                )
                return TaskEligibility.waiting_schedule(
                    min(next_due, suppressed_cap),
                    reason="pet_breed_cooldown",
                    persistent=True,
                )
            return TaskEligibility.runnable()

        if next_due is not None and aligned_due is not None and next_due == aligned_due:
            next_due = None

        if next_due is not None and view.now_ms < next_due:
            effective_due = next_due
            if (
                weekly_decision.gating_active
                and not (daily_breed_enabled and not daily_done)
                and weekly_decision.window_end_ms is not None
                and next_due >= int(weekly_decision.window_end_ms)
            ):
                post_wake = compute_pet_post_window_wake_ms(
                    now_ms=view.now_ms,
                    weekly_decision=weekly_decision,
                    daily_breed_enabled=daily_breed_enabled,
                )
                if post_wake is not None:
                    effective_due = post_wake
            return TaskEligibility.waiting_schedule(
                effective_due,
                reason="pet_breed_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        ctx.set_module_output(_ENTRY_OBS_KEY, None)
        ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, None)

        now_ms = live_now_ms(ctx)
        cfg = _pet_cfg_slice(ctx)
        daily_breed_enabled = bool(cfg.get("dailyBreed", False))
        daily_done = is_pet_daily_breed_done_today(
            ctx.runtime_state,
            self._module_id,
            now_ms,
            daily_ledger=ctx.daily_ledger,
            ctx=ctx,
        )
        weekly_decision = evaluate_weekly_gating("pet", now_ms=now_ms, ctx=ctx)
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and (
                not daily_breed_enabled
                or daily_done
                or weekly_decision.phase == "score_reached"
            )
        ):
            ctx.set_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY, weekly_decision)
            return EntryVerificationResult.ok(
                target_name="pet_weekly_suppressed",
                meta={"reason": weekly_decision.reason},
            )

        wait_s = post_click_settle_s(ctx)
        settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

        for attempt in range(2):
            raise_if_interrupted(ctx)
            safe_click(
                ctx,
                PET_SHORTCUT_PT[0],
                PET_SHORTCUT_PT[1],
                label=f"pet_breed:open_shortcut_{attempt + 1}",
                settle_s=settle,
            )
            frame = capture_frame(ctx)
            obs = observe_pet_breed_panel(ctx, frame)
            if obs.is_pet_breed_panel:
                ctx.set_module_output(_ENTRY_OBS_KEY, obs)
                return EntryVerificationResult.ok()
            if _check_congrats_overlay(ctx, frame):
                safe_click(
                    ctx,
                    PET_REWARD_DISMISS_PT[0],
                    PET_REWARD_DISMISS_PT[1],
                    label="pet_breed:dismiss_entry_congrats",
                    settle_s=settle,
                )

        return EntryVerificationResult.failed("pet_breed_panel_not_verified")

    async def _settle_claimed_scores(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        claimed_count: int,
        pending_claim_pets: list[dict[str, Any]],
        congrats_detected_qualities: list[str],
        today_str: str,
        weekly_decision: WeeklyGatingDecision,
        recent_ops: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int, WeeklyGatingDecision, bool, str]:
        claim_now_ms = live_now_ms(ctx)
        rem_breeding_slots = sum(1 for s in obs.slots if s.state == "breeding")
        claimed_entries, updated_pending = _pop_claimed_pending_pets(
            pending_claim_pets,
            remaining_breeding_slots=rem_breeding_slots,
            claimed_count=claimed_count,
            now_ms=claim_now_ms,
        )
        is_weekly_suppressed = (
            weekly_decision.gating_active and weekly_decision.suppressed
        )
        if not (weekly_decision.gating_active and not is_weekly_suppressed):
            return updated_pending, 0, weekly_decision, False, ""

        unscored_qualities: list[str] = []
        for entry in claimed_entries:
            already_scored_today = bool(entry.get("scoredOnBreed", False)) and (
                str(entry.get("bredDate") or "").strip() == today_str
            )
            if not already_scored_today:
                q_code = str(entry.get("qualityCode") or "").strip().upper()
                if q_code in PET_QUALITY_BY_CODE:
                    unscored_qualities.append(q_code)
        if not claimed_entries and congrats_detected_qualities:
            unscored_qualities.extend(congrats_detected_qualities)

        claim_score_total = 0
        for q_code in unscored_qualities:
            q_score = get_pet_quality_score(q_code)
            if q_score > 0:
                await record_weekly_estimated_score(
                    ctx,
                    "pet",
                    delta=q_score,
                    now_ms=claim_now_ms,
                    category=f"claim_{q_code}",
                    count=1,
                )
                claim_score_total += q_score
        if claim_score_total <= 0:
            return updated_pending, 0, weekly_decision, False, ""

        recent_ops[0]["detail"] = f"已领出预憋成熟海兽 · +{claim_score_total} 估算积分"
        weekly_decision = evaluate_weekly_gating("pet", now_ms=claim_now_ms, ctx=ctx)
        is_sup_now = weekly_decision.gating_active and weekly_decision.suppressed
        if is_sup_now and weekly_decision.phase == "score_reached":
            return (
                updated_pending,
                claim_score_total,
                weekly_decision,
                True,
                weekly_decision.summary,
            )
        return updated_pending, claim_score_total, weekly_decision, False, ""

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        cfg = _pet_cfg_slice(ctx)
        allow_claim = bool(cfg.get("claim", True))
        allow_breed = bool(cfg.get("breed", False))
        allow_universal = bool(cfg.get("universal", False))
        daily_breed_enabled = bool(cfg.get("dailyBreed", False))
        configured_species = normalize_pet_species_list(
            cfg.get("breedSpecies") if isinstance(cfg.get("breedSpecies"), list) else ()
        )
        breed_min_quality = cfg.get("breedMinQuality")
        allowed_qualities = resolve_allowed_pet_qualities(breed_min_quality)

        snap = _read_snapshot_dict(ctx.runtime_state)
        today_str = _today_shanghai_str(now_ms)
        daily_state = _read_daily_state_dict(
            ctx.runtime_state,
            self._module_id,
            day_key=today_str,
            daily_ledger=ctx.daily_ledger,
            ctx=ctx,
        )
        if (
            not daily_state
            and ctx.sink is not None
            and hasattr(ctx.sink, "get_module_daily_state")
        ):
            persisted_ds = await ctx.sink.get_module_daily_state(
                ctx.account_id, self._module_id, now_ms=now_ms
            )
            if isinstance(persisted_ds, Mapping):
                daily_state = dict(persisted_ds)
        last_bred_species: str | None = (
            str(
                daily_state.get("lastBredSpecies") or snap.get("lastBredSpecies") or ""
            ).strip()
            or None
        )
        daily_breed_done = (
            daily_state.get("dailyBreedDate") == today_str
            and bool(daily_state.get("dailyBreedDone"))
        ) or is_pet_daily_breed_done_today(
            ctx.runtime_state,
            self._module_id,
            now_ms,
            daily_ledger=ctx.daily_ledger,
            ctx=ctx,
        )
        recent_ops: list[dict[str, Any]] = (
            list(snap.get("recentOps", []))
            if isinstance(snap.get("recentOps"), list)
            else []
        )
        pending_claim_pets: list[dict[str, Any]] = _read_pending_claim_pets(
            snap, daily_state
        )

        weekly_decision = ctx.get_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY)
        if not isinstance(weekly_decision, WeeklyGatingDecision):
            weekly_decision = evaluate_weekly_gating("pet", now_ms=now_ms, ctx=ctx)

        # Case 0: 周活动「活动日门控」抑制态且今日无需执行每日养一只 -> 零点击休眠
        if (
            weekly_decision.gating_active
            and weekly_decision.suppressed
            and (
                not daily_breed_enabled
                or daily_breed_done
                or weekly_decision.phase == "score_reached"
            )
        ):
            aligned_due = compute_pet_weekly_suppressed_wake_ms(
                now_ms=now_ms,
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            res = PetBreedResult(
                verified=True,
                panel_state=str(snap.get("panelState") or "idle"),
                daily_breed_done=daily_breed_done,
                next_due_at_ms=aligned_due,
                breed_level=snap.get("breedLevel"),
                breed_exp_current=snap.get("breedExpCurrent"),
                breed_exp_total=snap.get("breedExpTotal"),
                gold=snap.get("gold"),
                skipped_reason=weekly_decision.summary,
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
                weekly_suppressed=True,
                weekly_summary=weekly_decision.summary,
            )
            ctx.set_module_output(_PET_BREED_OUTPUT_KEY, res)
            await _persist_pet_breed_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=aligned_due,
                now_ms=now_ms,
                snapshot_payload={
                    **snap,
                    "dailyBreedDate": today_str
                    if daily_breed_done
                    else snap.get("dailyBreedDate", ""),
                    "dailyBreedDone": daily_breed_done,
                    "lastBredSpecies": last_bred_species,
                    "recentOps": recent_ops[:_MAX_RECENT_OPS],
                },
                daily_breed_done=daily_breed_done,
                last_bred_species=last_bred_species,
                weekly_aligned_due_at=aligned_due,
                weekly_aligned_mode="suppressed_idle",
            )
            return TaskExecutionDraft.waiting_schedule(
                aligned_due,
                wait_summary=weekly_decision.summary,
                persistent=True,
                verified_noop=True,
                verified_noop_reason=weekly_decision.reason,
            )

        wait_s = post_click_settle_s(ctx)
        settle = max(0.7, wait_s) if wait_s > 0.0 else wait_s

        cached_entry = ctx.get_module_output(_ENTRY_OBS_KEY)
        obs = (
            cached_entry
            if isinstance(cached_entry, PetBreedPanelObservation)
            and cached_entry.is_pet_breed_panel
            else observe_pet_breed_panel(ctx, capture_frame(ctx))
        )
        if not obs.is_pet_breed_panel:
            res = PetBreedResult(
                verified=False,
                panel_state="unknown",
                daily_breed_done=daily_breed_done,
                skipped_reason="未检测到海兽培育室面板",
            )
            ctx.set_module_output(_PET_BREED_OUTPUT_KEY, res)
            return TaskExecutionDraft.degraded(reason="pet_breed_panel_lost")

        claimed_count = 0
        bred_count = 0
        bred_entries: list[dict[str, Any]] = []
        daily_breed_triggered = False
        weekly_score_delta = 0
        skipped_reason = ""
        gene_slots: dict[tuple[str, str], PetGeneStockSlot] = {}

        # Step 1: 自动领取成熟海兽（非周二抑制态严禁点击）
        is_weekly_suppressed = (
            weekly_decision.gating_active and weekly_decision.suppressed
        )
        congrats_detected_qualities: list[str] = []
        if obs.has_claimable:
            if is_weekly_suppressed:
                skipped_reason = "非周二活动日抑制中，严禁点击「可领取」以保护待领高阶海兽"
            elif allow_claim:
                obs, claimed_count, congrats_detected_qualities = claim_ready_pets(
                    ctx,
                    obs=obs,
                    max_rounds=_MAX_BREED_SLOTS_PER_RUN,
                    settle=settle,
                    recent_ops=recent_ops,
                    observe_fn=observe_pet_breed_panel,
                    check_congrats_fn=_check_congrats_overlay,
                )
            else:
                skipped_reason = "存在可领取海兽但自动领取开关未开启"

        skip_step2_after_claim_brake = False
        if claimed_count > 0:
            (
                pending_claim_pets,
                claim_score_total,
                weekly_decision,
                skip_step2_after_claim_brake,
                brake_reason,
            ) = await self._settle_claimed_scores(
                ctx,
                obs=obs,
                claimed_count=claimed_count,
                pending_claim_pets=pending_claim_pets,
                congrats_detected_qualities=congrats_detected_qualities,
                today_str=today_str,
                weekly_decision=weekly_decision,
                recent_ops=recent_ops,
            )
            weekly_score_delta += claim_score_total
            if brake_reason:
                skipped_reason = brake_reason

        # Step 2: 多空槽自动培育
        preempted = False
        for _slot_round in range(
            0 if skip_step2_after_claim_brake else _MAX_BREED_SLOTS_PER_RUN
        ):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            is_weekly_suppressed = (
                weekly_decision.gating_active and weekly_decision.suppressed
            )
            need_daily = daily_breed_enabled and not daily_breed_done
            effective_allow_breed = allow_breed and not is_weekly_suppressed
            if not effective_allow_breed and not need_daily:
                if is_weekly_suppressed and weekly_decision.phase == "score_reached":
                    skipped_reason = weekly_decision.summary
                break
            if not configured_species or not allowed_qualities:
                skipped_reason = "未配置培育种类或最低品质，跳过自动培育"
                break
            empty_indices = obs.empty_slot_indices
            if not empty_indices:
                if is_weekly_suppressed and need_daily:
                    skipped_reason = "非周二无已解锁空槽，跳过每日养一只并休眠"
                break

            target_slot_idx = empty_indices[0]
            target_slot = next(s for s in obs.slots if s.slot_index == target_slot_idx)
            if obs.view_mode != "empty_slot":
                safe_click(
                    ctx,
                    target_slot.center[0],
                    target_slot.center[1],
                    label=f"pet_breed:select_empty_slot_{target_slot_idx}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                    skipped_reason = "切换空槽培育视图未验真"
                    break

            if is_weekly_suppressed:
                daily_only_round = True
                quality_order_override = None
            elif weekly_decision.gating_active:
                daily_only_round = not effective_allow_breed
                quality_order_override = (
                    None if daily_only_round else weekly_decision.quality_order_override
                )
            else:
                daily_only_round = need_daily
                quality_order_override = None

            scan_qualities = (
                (PET_QUALITIES_ASC[0],)
                if daily_only_round
                else resolve_allowed_pet_qualities(
                    breed_min_quality, quality_order=quality_order_override
                )
            )
            rotated_species = resolve_rotated_pet_species(
                configured_species, last_bred_species
            )
            obs = scan_gene_matrix(
                ctx,
                obs=obs,
                gene_slots=gene_slots,
                species_order=rotated_species,
                qualities=scan_qualities,
                allow_universal=allow_universal,
                settle=settle,
                observe_fn=observe_pet_breed_panel,
            )
            if ctx.should_preempt():
                preempted = True
                break

            candidate = choose_pet_breed_candidate(
                gene_slots,
                configured_species=configured_species,
                breed_min_quality=breed_min_quality,
                allow_universal=allow_universal,
                current_gold=obs.gold,
                last_bred_species=last_bred_species,
                daily_only=daily_only_round,
                quality_order=quality_order_override,
            )
            if candidate is None and daily_only_round and effective_allow_breed:
                skipped_reason = "每日养一只最低品质材料或金币不足，等待补齐"
                break
            if candidate is None:
                skipped_reason = (
                    "非周二每日养一只最低品质蓝海兽材料或金币不足，等待补齐"
                    if is_weekly_suppressed
                    else "所选品种与品质档基因碎片或金币不足，跳过培育"
                )
                break

            obs = select_species_and_quality(
                ctx,
                obs=obs,
                species=candidate.species,
                quality_code=candidate.quality_code,
                settle=settle,
                observe_fn=observe_pet_breed_panel,
            )
            if (
                not obs.is_pet_breed_panel
                or obs.view_mode != "empty_slot"
                or obs.active_species != candidate.species
                or obs.active_quality != candidate.quality_code
            ):
                skipped_reason = (
                    f"目标品种/品质卡未通过一致性验真"
                    f"（期望 {candidate.species}/{candidate.quality_code}，"
                    f"实际 {obs.active_species}/{obs.active_quality}），放弃培育"
                )
                break

            obs = sync_universal_checkbox(
                ctx,
                obs=obs,
                want_checked=candidate.needs_universal,
                settle=settle,
                observe_fn=observe_pet_breed_panel,
            )
            if obs.universal_checked != candidate.needs_universal:
                skipped_reason = "快速兑换勾选状态同步未验真，放弃本次培育"
                break

            prev_empty_count = len(obs.empty_slot_indices)
            safe_click(
                ctx,
                PET_START_BREED_SAFE_PT[0],
                PET_START_BREED_SAFE_PT[1],
                label=f"pet_breed:start_{candidate.species}_{candidate.quality_code}",
                settle_s=max(1.0, settle) if settle > 0.0 else settle,
            )
            post_obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
            if not post_obs.is_pet_breed_panel:
                skipped_reason = "点击培育后离开培育室面板"
                break

            verified_started = (
                len(post_obs.empty_slot_indices) < prev_empty_count
                or post_obs.view_mode == "breeding_slot"
            )
            if not verified_started:
                skipped_reason = "点击培育后槽位未跃迁至培育中"
                obs = post_obs
                break

            obs = post_obs
            bred_count += 1
            last_bred_species = candidate.species
            if need_daily:
                daily_breed_done = True
                daily_breed_triggered = True

            breed_score_added = 0
            breed_now_ms = live_now_ms(ctx)
            if weekly_decision.gating_active and not is_weekly_suppressed:
                breed_score_added = get_pet_quality_score(candidate.quality_code)
                if breed_score_added > 0:
                    await record_weekly_estimated_score(
                        ctx,
                        "pet",
                        delta=breed_score_added,
                        now_ms=breed_now_ms,
                        category=f"breed_{candidate.quality_code}",
                        count=1,
                    )
                    weekly_score_delta += breed_score_added
                    weekly_decision = evaluate_weekly_gating(
                        "pet", now_ms=breed_now_ms, ctx=ctx
                    )

            q_spec = PET_QUALITY_BY_CODE[candidate.quality_code]
            pending_claim_pets.append(
                {
                    "species": candidate.species,
                    "qualityCode": candidate.quality_code,
                    "bredDate": _today_shanghai_str(breed_now_ms),
                    "scoredOnBreed": breed_score_added > 0,
                    "finishAtMs": breed_now_ms + q_spec.default_duration_s * 1000,
                }
            )
            bred_entries.append(
                {
                    "species": candidate.species,
                    "qualityCode": candidate.quality_code,
                    "usedUniversal": candidate.needs_universal,
                    "dailyBreed": need_daily,
                    "weeklyScore": breed_score_added,
                }
            )
            score_tag = (
                f" · +{breed_score_added} 估算积分" if breed_score_added > 0 else ""
            )
            recent_ops.insert(
                0,
                {
                    "time": _format_op_time(breed_now_ms),
                    "action": "每日养一只" if daily_only_round else "自动培育",
                    "detail": f"{q_spec.label}{candidate.species}"
                    + ("（万能图纸）" if candidate.needs_universal else "")
                    + score_tag,
                },
            )
            deduct_gene_slot_after_breed(
                gene_slots,
                species=candidate.species,
                quality_code=candidate.quality_code,
                need=candidate.material_need,
                used_universal=candidate.needs_universal,
            )

            if weekly_decision.gating_active and weekly_decision.suppressed:
                if weekly_decision.phase == "score_reached":
                    skipped_reason = weekly_decision.summary
                break

        # Step 3: 计算精确冷却唤醒点并落盘
        finish_now_ms = live_now_ms(ctx)
        weekly_decision = evaluate_weekly_gating("pet", now_ms=finish_now_ms, ctx=ctx)
        is_suppressed_now = (
            weekly_decision.gating_active and weekly_decision.suppressed
        )
        shortest_s = obs.shortest_breeding_remaining_s
        panel_state = (
            "breeding" if (shortest_s is not None and shortest_s > 0) else "idle"
        )
        next_due_ms, weekly_aligned_due_at, weekly_aligned_mode = (
            compute_pet_finish_schedule(
                finish_now_ms=finish_now_ms,
                obs=obs,
                weekly_decision=weekly_decision,
                allow_claim=allow_claim,
                allow_breed=allow_breed,
                daily_breed_enabled=daily_breed_enabled,
                daily_breed_done=daily_breed_done,
                skip_step2_after_claim_brake=skip_step2_after_claim_brake,
                retry_s=_resolve_retry_cooldown_s(ctx),
            )
        )

        result = PetBreedResult(
            verified=True,
            panel_state=panel_state,
            claimed_count=claimed_count,
            bred_count=bred_count,
            bred_entries=tuple(bred_entries),
            daily_breed_done=daily_breed_done,
            daily_breed_triggered=daily_breed_triggered,
            slots=obs.slots,
            shortest_remaining_s=shortest_s,
            next_due_at_ms=next_due_ms,
            breed_level=obs.breed_level,
            breed_exp_current=obs.breed_exp_current,
            breed_exp_total=obs.breed_exp_total,
            gold=obs.gold,
            gene_slots=gene_slots,
            skipped_reason=skipped_reason,
            recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            weekly_score_delta=weekly_score_delta,
            weekly_suppressed=is_suppressed_now,
            weekly_summary=(
                weekly_decision.summary if weekly_decision.gating_active else ""
            ),
        )
        ctx.set_module_output(_PET_BREED_OUTPUT_KEY, result)
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)

        snapshot_payload = {
            "panelState": result.panel_state,
            "breedLevel": result.breed_level,
            "breedExpCurrent": result.breed_exp_current,
            "breedExpTotal": result.breed_exp_total,
            "gold": result.gold,
            "lastBredSpecies": last_bred_species,
            "dailyBreedDate": _today_shanghai_str(finish_now_ms)
            if daily_breed_done
            else snap.get("dailyBreedDate", ""),
            "dailyBreedDone": daily_breed_done,
            "breedSlots": [s.to_dict() for s in result.slots],
            "geneSlots": [s.to_dict() for s in gene_slots.values()],
            "pendingClaimPets": pending_claim_pets[-6:],
            "recentOps": list(result.recent_ops),
        }
        await _persist_pet_breed_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due_ms,
            now_ms=finish_now_ms,
            snapshot_payload=snapshot_payload,
            daily_breed_done=daily_breed_done,
            last_bred_species=last_bred_species,
            weekly_aligned_due_at=weekly_aligned_due_at,
            weekly_aligned_mode=weekly_aligned_mode,
        )

        made_progress = (claimed_count > 0) or (bred_count > 0)
        if preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=(
                    ActionEvidence(
                        kind="pet_breed",
                        summary=f"preempted: claim={claimed_count}, breed={bred_count}",
                        delta=claimed_count + bred_count,
                        verified=True,
                    ),
                ),
            )
        if not made_progress:
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=skipped_reason or "海兽培育中，等待最早槽位成熟",
                persistent=True,
                verified_noop=True,
                verified_noop_reason="pet_breed_cooldown",
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="pet_breed",
                    summary=f"claim={claimed_count}, breed={bred_count}, next_due={next_due_ms}",
                    delta=claimed_count + bred_count,
                    verified=True,
                ),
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
        settle = max(0.6, wait_s) if wait_s > 0.0 else wait_s
        dismiss_and_withdraw_to_clean_hud(
            ctx,
            label_prefix="pet_breed:withdraw",
            dismiss_pt=PET_REWARD_DISMISS_PT,
            max_steps=4,
            safe_radius_px=None,
            settle_s=settle,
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
        result = ctx.get_module_output(_PET_BREED_OUTPUT_KEY)
        return build_pet_breed_event(
            ctx, result if isinstance(result, PetBreedResult) else None
        )


class IslandPetBreedModule(BaseGameplayModule):
    """海兽培育室一期玩法模块薄宿主（`island.pet.breed`）。"""

    descriptor = ModuleDescriptor(
        module_id=PET_BREED_MODULE_ID,
        target_card=PET_CARD_NAME,
        domain="island",
        priority=60,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._breed_task = IslandPetBreedTask(module_id=PET_BREED_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._breed_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(_PET_BREED_OUTPUT_KEY)
        typed_result = result if isinstance(result, PetBreedResult) else None
        return build_pet_breed_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_pet_breed_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "IslandPetBreedModule",
    "IslandPetBreedTask",
    "PET_BREED_MODULE_ID",
    "PET_BREED_TASK_ID",
    "compute_pet_post_window_wake_ms",
    "compute_pet_weekly_suppressed_wake_ms",
    "is_pet_breed_enabled",
    "is_pet_daily_breed_done_today",
]
