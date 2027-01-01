"""海兽培育室一期自动领取、自动培育与每日养一只模块（`island.pet.breed`）。

职责边界（一期核心闭环）：
- 注册薄宿主 `IslandPetBreedModule(module_id="island.pet.breed", target_card="海兽")`，
  暴露一等自治任务单元 `island.pet.breed:breed`（`P3` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 冷却门禁：从 `runtime_state["cooldowns"]["island.pet.breed:breed_next_due_at"]` 读取下次唤醒时间戳，
  未到期返回 `waiting_schedule(persistent=True)` 零点击跳过；
- 到期流程：
  1. 从干净主界面点击左侧快捷栏 `PET_SHORTCUT_PT (65, 775)` 进入海兽培育室并验真；
  2. 若面板顶部右侧存在「可领取」卡片且 `claim=True`，点击左偏零黑名单安全点 `(730, 585)`，
     消解「恭喜获得」弹窗并复核「可领取」消失作为正交证据；
  3. 遍历已解锁空槽（严格跳过 `locked` 锁位）：
     - 若开启 `dailyBreed` 且今日（`Asia/Shanghai`）尚未完成每日养一只，优先按 `daily_only=True`
       安排最低品质（不升档）培育，成功后落盘当日计数（重连不重置）；
     - 若开启 `breed`，按 `breedMinQuality` 上限由低到高（蓝→紫→橙→红）、同品质按 `breedSpecies` 轮换，
       结合 `universal` 精确同步「快速兑换」勾选框，点击安全右半区 `(525, 1575)` 启动培育；
     - 每次点击后以槽位状态跃迁（进入 `breeding` 态或空槽减少）作为正交证据；
  4. 汇总所有 `breeding` 槽位最短剩余倒计时，通过 `EngineSink.update_module_cooldowns` 持久化精准唤醒时间；
- 严守零付费红线：绝不点击「自动培育」、「升级」、「兑换」、「海兽一览」、「喂养TA」或任何钻石弹窗。
"""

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
from backend.engine.shared.weekly_policy import (
    WeeklyGatingDecision,
    evaluate_weekly_gating,
    format_weekly_score_display,
    get_pet_quality_score,
    record_weekly_estimated_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.engine.modules.island._pet_breed_state import (
    compute_pet_post_window_wake_ms,
    compute_pet_weekly_suppressed_wake_ms,
    format_op_time as _format_op_time,
    is_pet_daily_breed_done_today,
    next_shanghai_midnight_ms as _next_shanghai_midnight_ms,
    persist_pet_breed_state as _persist_pet_breed_state,
    pop_claimed_pending_pets as _pop_claimed_pending_pets,
    read_daily_state_dict as _read_daily_state_dict,
    read_pending_claim_pets as _read_pending_claim_pets,
    read_snapshot_dict as _read_snapshot_dict,
    read_stored_next_due_ms as _read_stored_next_due_ms,
    read_weekly_aligned_due_ms as _read_weekly_aligned_due_ms,
    sync_universal_for_quality as _sync_universal_for_quality,
    today_shanghai_str as _today_shanghai_str,
    update_gene_slots_from_obs as _update_gene_slots_from_obs,
)
from backend.engine.modules.island._pet_breed_vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_DEFAULT_RETRY_COOLDOWN_S,
    PET_BREED_FINISH_BUFFER_MS,
    PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
    PET_CLAIM_CARD_SAFE_PT,
    PET_CONGRATS_FOOTER_ROI,
    PET_CONGRATS_ROI,
    PET_DEFAULT_SPECIES_TABS,
    PET_QUALITIES_ASC,
    PET_QUALITY_BY_CODE,
    PET_REWARD_DISMISS_PT,
    PET_SHORTCUT_PT,
    PET_START_BREED_SAFE_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PetBreedPanelObservation,
    PetBreedResult,
    PetGeneStockSlot,
    choose_pet_breed_candidate,
    is_pet_congrats_modal,
    is_pet_universal_checkbox_checked,
    normalize_pet_species_list,
    observe_pet_breed_panel,
    resolve_allowed_pet_qualities,
    resolve_pet_card_center,
    resolve_rotated_pet_species,
)
from backend.engine.modules.island._pet_card import (
    PET_CARD_NAME,
    build_pet_breed_card,
)
from backend.engine.modules.island._supply_helpers import _STAGE1_CAMERA_RESET_KEY
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.shared.navigation import dismiss_and_withdraw_to_clean_hud
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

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


def _check_congrats_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    top_lines = ocr_roi(ctx, frame, PET_CONGRATS_ROI, roi_name="pet_breed_congrats_top")
    if is_pet_congrats_modal(top_lines):
        return True
    foot_lines = ocr_roi(ctx, frame, PET_CONGRATS_FOOTER_ROI, roi_name="pet_breed_congrats_footer")
    return is_pet_congrats_modal(foot_lines)


def _extract_congrats_pet_qualities(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> list[str]:
    """从「恭喜获得」结算浮层提取海兽品质标签（当历史待领记录为空时的视觉兜底）。"""
    top_lines = ocr_roi(ctx, frame, PET_CONGRATS_ROI, roi_name="pet_breed_congrats_top")
    joined = " ".join(str(line.text or "") for line in top_lines)
    qualities: list[str] = []
    for code, spec in PET_QUALITY_BY_CODE.items():
        if spec.label in joined:
            qualities.append(code)
    return qualities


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
        aligned_due = _read_weekly_aligned_due_ms(view.runtime_state, self._module_id)
        aligned_mode = str(
            _read_snapshot_dict(view.runtime_state).get("weeklyAlignedMode") or ""
        ).strip()

        if is_suppressed:
            # 抑制态下且今日 dailyBreed 尚未完成：若旧冷却仅因「无每日养一只」对齐产生，立即解除以执行每日养一只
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

        # 非抑制态（关闭周活动门控或进入周二窗口）：若持久化冷却仅由周活动门控对齐产生，立即解除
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

        # 周活动门控二次兜底：非周二/窗外/达标且今日无每日养一只需求时，零点击跳过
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

        # 点击左侧快捷栏海兽培育室入口（最多尝试 2 次，兼容先消解意外浮层）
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
            list(snap.get("recentOps", [])) if isinstance(snap.get("recentOps"), list) else []
        )
        pending_claim_pets: list[dict[str, Any]] = _read_pending_claim_pets(
            snap, daily_state
        )

        weekly_decision = ctx.get_module_output(_ENTRY_WEEKLY_SUPPRESSED_KEY)
        if not isinstance(weekly_decision, WeeklyGatingDecision):
            weekly_decision = evaluate_weekly_gating("pet", now_ms=now_ms, ctx=ctx)

        # Case 0: 周活动「活动日门控」抑制态且今日无需执行每日养一只（或已达标刹车） -> 零点击休眠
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
            if isinstance(cached_entry, PetBreedPanelObservation) and cached_entry.is_pet_breed_panel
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
            return TaskExecutionDraft.degraded(
                reason="pet_breed_panel_lost",
            )

        claimed_count = 0
        bred_count = 0
        bred_entries: list[dict[str, Any]] = []
        daily_breed_triggered = False
        weekly_score_delta = 0
        skipped_reason = ""
        gene_slots: dict[tuple[str, str], PetGeneStockSlot] = {}

        # ------------------------------------------------------------------
        # Step 1: 自动领取成熟海兽（顶部右侧「可领取」卡片，非周二抑制态下绝对禁点！）
        # ------------------------------------------------------------------
        is_weekly_suppressed = weekly_decision.gating_active and weekly_decision.suppressed
        congrats_detected_qualities: list[str] = []
        if obs.has_claimable:
            if is_weekly_suppressed:
                # ADR-0035 红线：实机点击「可领取」会一键全领全部已完工海兽，抑制态下严禁点击
                skipped_reason = "非周二活动日抑制中，严禁点击「可领取」以保护待领高阶海兽"
            elif allow_claim:
                for claim_round in range(_MAX_BREED_SLOTS_PER_RUN):
                    if not obs.has_claimable:
                        break
                    raise_if_interrupted(ctx)
                    safe_click(
                        ctx,
                        PET_CLAIM_CARD_SAFE_PT[0],
                        PET_CLAIM_CARD_SAFE_PT[1],
                        label=f"pet_breed:claim_ready_pets_{claim_round + 1}",
                        settle_s=settle,
                    )
                    post_claim_frame = capture_frame(ctx)
                    saw_congrats = _check_congrats_overlay(ctx, post_claim_frame)
                    if saw_congrats:
                        congrats_detected_qualities.extend(
                            _extract_congrats_pet_qualities(ctx, post_claim_frame)
                        )
                        safe_click(
                            ctx,
                            PET_REWARD_DISMISS_PT[0],
                            PET_REWARD_DISMISS_PT[1],
                            label=f"pet_breed:dismiss_claim_congrats_{claim_round + 1}",
                            settle_s=settle,
                        )
                        post_claim_frame = capture_frame(ctx)
                    obs_after_claim = observe_pet_breed_panel(ctx, post_claim_frame)
                    if not obs_after_claim.is_pet_breed_panel:
                        break
                    if saw_congrats or not obs_after_claim.has_claimable:
                        claimed_count += 1
                        recent_ops.insert(
                            0,
                            {
                                "time": _format_op_time(live_now_ms(ctx)),
                                "action": "领取成熟海兽",
                                "detail": "已领出成熟海兽",
                            },
                        )
                        obs = obs_after_claim
                    else:
                        obs = obs_after_claim
                        break
            else:
                skipped_reason = "存在可领取海兽但自动领取开关未开启"

        # Step 1b: 周二活动窗口领取预憋海兽后，按未计分记录累加当日估算积分并复核达标即停（防与当日开育重复双倍计分）
        skip_step2_after_claim_brake = False
        if claimed_count > 0:
            claim_now_ms = live_now_ms(ctx)
            rem_breeding_slots = sum(1 for s in obs.slots if s.state == "breeding")
            claimed_entries, pending_claim_pets = _pop_claimed_pending_pets(
                pending_claim_pets,
                remaining_breeding_slots=rem_breeding_slots,
                claimed_count=claimed_count,
                now_ms=claim_now_ms,
            )
            if weekly_decision.gating_active and not is_weekly_suppressed:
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
                if claim_score_total > 0:
                    weekly_score_delta += claim_score_total
                    recent_ops[0]["detail"] = (
                        f"已领出预憋成熟海兽 · +{claim_score_total} 估算积分"
                    )
                    weekly_decision = evaluate_weekly_gating(
                        "pet", now_ms=claim_now_ms, ctx=ctx
                    )
                    is_weekly_suppressed = (
                        weekly_decision.gating_active and weekly_decision.suppressed
                    )
                    if is_weekly_suppressed and weekly_decision.phase == "score_reached":
                        skipped_reason = weekly_decision.summary
                        skip_step2_after_claim_brake = True

        # ------------------------------------------------------------------
        # Step 2: 多空槽自动培育（非周二仅放行 1 只最低品质每日养一只；周二按 qualityOrder 放行并控分）
        # ------------------------------------------------------------------
        preempted = False
        for _slot_round in range(0 if skip_step2_after_claim_brake else _MAX_BREED_SLOTS_PER_RUN):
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

            # 若当前处于培育中槽位视图，先切换到首个空槽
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

            # 确定本轮品质排序与每日养一只约束：
            # - 非周二抑制态：强制 daily_only=True，仅扫描并培育最低品质蓝档 1 只；
            # - 周二窗口内且 allow_breed=True：遵循 qualityOrder 覆盖，不强迫首槽先养蓝档；
            # - 未开启周活动门控：保持既有 daily_only_round = need_daily 行为。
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
            rotated_species = resolve_rotated_pet_species(configured_species, last_bred_species)

            obs = self._scan_gene_matrix(
                ctx,
                obs=obs,
                gene_slots=gene_slots,
                species_order=rotated_species,
                qualities=scan_qualities,
                allow_universal=allow_universal,
                settle=settle,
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

            # 若 daily_only 模式缺料，严禁升档；普通模式也不越过 dailyBreed 的等待语义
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

            # 选中目标品种与目标品质卡，强校验目标一致性防误育非白名单品种或升档
            obs = self._select_species_and_quality(
                ctx,
                obs=obs,
                species=candidate.species,
                quality_code=candidate.quality_code,
                settle=settle,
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

            obs = self._sync_universal_checkbox(
                ctx,
                obs=obs,
                want_checked=candidate.needs_universal,
                settle=settle,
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

            # 正交证据：空槽数减少 或 进入培育中槽位视图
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

            # 周二窗口内培育成功：按攻略分值累加当日持久化估算积分台账并即时重评估门控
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
            q_label = q_spec.label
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
                    "detail": f"{q_label}{candidate.species}"
                    + ("（万能图纸）" if candidate.needs_universal else "")
                    + score_tag,
                },
            )
            # 扣减内存基因矩阵，供下一空槽选单使用
            self._deduct_gene_slot_after_breed(
                gene_slots,
                species=candidate.species,
                quality_code=candidate.quality_code,
                need=candidate.material_need,
                used_universal=candidate.needs_universal,
            )

            # 非周二完成每日养一只，或周二估算积分刚达标 -> 立刻停手，不再填充剩余空槽
            if weekly_decision.gating_active and weekly_decision.suppressed:
                if weekly_decision.phase == "score_reached":
                    skipped_reason = weekly_decision.summary
                break

        # ------------------------------------------------------------------
        # Step 3: 计算精确冷却唤醒点（严格对所有有效独立等待源取 min(...)）
        # ------------------------------------------------------------------
        finish_now_ms = live_now_ms(ctx)
        weekly_decision = evaluate_weekly_gating("pet", now_ms=finish_now_ms, ctx=ctx)
        is_suppressed_now = (
            weekly_decision.gating_active and weekly_decision.suppressed
        )
        need_daily_after = daily_breed_enabled and not daily_breed_done
        retry_s = _resolve_retry_cooldown_s(ctx)
        retry_due_ms = finish_now_ms + retry_s * 1000
        shortest_s = obs.shortest_breeding_remaining_s
        panel_state = "breeding" if (shortest_s is not None and shortest_s > 0) else "idle"

        weekly_aligned_due_at: int | None = None
        weekly_aligned_mode: str | None = None

        if is_suppressed_now:
            suppressed_base_wake = compute_pet_weekly_suppressed_wake_ms(
                now_ms=finish_now_ms,
                weekly_decision=weekly_decision,
                daily_breed_enabled=daily_breed_enabled,
            )
            if (
                not need_daily_after
                or skip_step2_after_claim_brake
                or weekly_decision.phase == "score_reached"
            ):
                next_due_ms = suppressed_base_wake
                weekly_aligned_due_at = next_due_ms
                weekly_aligned_mode = "suppressed_idle"
            else:
                wake_candidates: list[int] = [suppressed_base_wake]
                # 仅在存在空槽（因暂缺材料/金币未完成每日养一只）时纳入短冷却复检；
                # 非周二全满槽严禁点击「可领取」，成熟倒计时不会腾出空槽，绝不按 shortest_s 误唤醒！
                if obs.empty_slot_indices:
                    wake_candidates.append(retry_due_ms)
                next_due_ms = min(wake_candidates)
                weekly_aligned_due_at = next_due_ms
                weekly_aligned_mode = "suppressed_daily_wait"
        else:
            wake_candidates = []
            if shortest_s is not None and shortest_s > 0:
                wake_candidates.append(
                    finish_now_ms + shortest_s * 1000 + PET_BREED_FINISH_BUFFER_MS
                )

            # 存在未完成的可执行目标（有空槽仍待开育、或有可领取未完成）时纳入复检窗口取 min
            has_pending_empty_work = bool(obs.empty_slot_indices) and (
                allow_breed or need_daily_after
            )
            has_pending_claim = allow_claim and obs.has_claimable
            if has_pending_empty_work or has_pending_claim:
                wake_candidates.append(retry_due_ms)

            # 有空槽且今日每日养一只已完成时，次日 Asia/Shanghai 00:00 可立即再开育
            if (
                bool(obs.empty_slot_indices)
                and daily_breed_enabled
                and daily_breed_done
                and not allow_breed
            ):
                wake_candidates.append(_next_shanghai_midnight_ms(finish_now_ms))

            raw_next_due_ms = min(wake_candidates) if wake_candidates else retry_due_ms
            next_due_ms = raw_next_due_ms
            if (
                weekly_decision.gating_active
                and not need_daily_after
                and weekly_decision.window_end_ms is not None
                and raw_next_due_ms >= int(weekly_decision.window_end_ms)
            ):
                post_wake = compute_pet_post_window_wake_ms(
                    now_ms=finish_now_ms,
                    weekly_decision=weekly_decision,
                    daily_breed_enabled=daily_breed_enabled,
                )
                if post_wake is not None:
                    next_due_ms = post_wake
                    weekly_aligned_due_at = next_due_ms
                    weekly_aligned_mode = "window_end"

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

    @staticmethod
    def _ingest_obs_gene_slots(
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        obs: PetBreedPanelObservation,
        *,
        tab_species: str | None,
    ) -> None:
        _update_gene_slots_from_obs(gene_slots, obs, tab_species=tab_species)
        if obs.active_quality and obs.universal_stock is not None:
            _sync_universal_for_quality(
                gene_slots,
                quality_code=obs.active_quality,
                universal_stock=obs.universal_stock,
            )

    def _scan_gene_matrix(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        species_order: tuple[str, ...],
        qualities: tuple[str, ...],
        allow_universal: bool,
        settle: float,
    ) -> PetBreedPanelObservation:
        """按需扫描候选品种 × 允许品质的基因库存与万能图纸。"""
        self._ingest_obs_gene_slots(gene_slots, obs, tab_species=obs.active_species)

        for sp in species_order:
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return obs
            # 若该品种所有目标品质已有完整库存（含所需万能图纸），跳过重扫
            if all(
                (sp, q) in gene_slots
                and gene_slots[(sp, q)].material_stock is not None
                and (not allow_universal or gene_slots[(sp, q)].universal_stock is not None)
                for q in qualities
            ):
                continue

            tab_pt = obs.visible_species_tabs.get(sp) or PET_DEFAULT_SPECIES_TABS.get(sp)
            if tab_pt is None:
                continue
            if obs.active_species != sp:
                safe_click(
                    ctx,
                    tab_pt[0],
                    tab_pt[1],
                    label=f"pet_breed:scan_species_{sp}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                    return obs
                self._ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)

            for q in qualities:
                slot = gene_slots.get((sp, q))
                need_detail = (
                    slot is None
                    or slot.material_stock is None
                    or (allow_universal and slot.universal_stock is None)
                )
                if not need_detail:
                    continue
                if obs.active_quality != q:
                    card_pt = resolve_pet_card_center(q, obs.card_fractions)
                    safe_click(
                        ctx,
                        card_pt[0],
                        card_pt[1],
                        label=f"pet_breed:scan_quality_{sp}_{q}",
                        settle_s=settle,
                    )
                    obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                    if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                        return obs
                    self._ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)
        return obs

    def _select_species_and_quality(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        species: str,
        quality_code: str,
        settle: float,
    ) -> PetBreedPanelObservation:
        if obs.active_species != species:
            tab_pt = obs.visible_species_tabs.get(species) or PET_DEFAULT_SPECIES_TABS.get(species)
            if tab_pt is not None:
                safe_click(
                    ctx,
                    tab_pt[0],
                    tab_pt[1],
                    label=f"pet_breed:select_species_{species}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
        if obs.is_pet_breed_panel and obs.view_mode == "empty_slot" and obs.active_quality != quality_code:
            card_pt = resolve_pet_card_center(quality_code, obs.card_fractions)
            safe_click(
                ctx,
                card_pt[0],
                card_pt[1],
                label=f"pet_breed:select_quality_{quality_code}",
                settle_s=settle,
            )
            obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
        return obs

    def _sync_universal_checkbox(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        want_checked: bool,
        settle: float,
    ) -> PetBreedPanelObservation:
        if obs.universal_checked == want_checked:
            return obs
        safe_click(
            ctx,
            PET_UNIVERSAL_CHECKBOX_PT[0],
            PET_UNIVERSAL_CHECKBOX_PT[1],
            label=f"pet_breed:toggle_universal_{int(want_checked)}",
            settle_s=settle,
        )
        frame = capture_frame(ctx)
        next_obs = observe_pet_breed_panel(ctx, frame)
        if next_obs.is_pet_breed_panel:
            return next_obs
        # 兜底仅基于复选框绿像素更新
        checked_now = is_pet_universal_checkbox_checked(frame.frame_bgr)
        return PetBreedPanelObservation(
            **{**obs.__dict__, "universal_checked": checked_now}
        )

    @staticmethod
    def _deduct_gene_slot_after_breed(
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        *,
        species: str,
        quality_code: str,
        need: int,
        used_universal: bool,
    ) -> None:
        key = (species, quality_code)
        slot = gene_slots.get(key)
        if slot is None or slot.material_stock is None:
            return
        if not used_universal:
            new_stock = max(0, slot.material_stock - need)
            new_univ = slot.universal_stock
        else:
            deficit = max(0, need - slot.material_stock)
            new_stock = 0
            new_univ = (
                max(0, slot.universal_stock - deficit)
                if slot.universal_stock is not None
                else None
            )
        gene_slots[key] = PetGeneStockSlot(
            species=slot.species,
            quality_code=slot.quality_code,
            material_name=slot.material_name,
            material_stock=new_stock,
            material_need=slot.material_need,
            universal_stock=new_univ,
            gold_cost=slot.gold_cost,
            duration_text=slot.duration_text,
            card_center=slot.card_center,
        )
        if used_universal and new_univ is not None:
            for k, s in list(gene_slots.items()):
                if k[1] == quality_code and k != key:
                    gene_slots[k] = PetGeneStockSlot(
                        species=s.species,
                        quality_code=s.quality_code,
                        material_name=s.material_name,
                        material_stock=s.material_stock,
                        material_need=s.material_need,
                        universal_stock=new_univ,
                        gold_cost=s.gold_cost,
                        duration_text=s.duration_text,
                        card_center=s.card_center,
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
        if not isinstance(result, PetBreedResult):
            return None
        if not result.verified:
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title="海兽培育室巡检异常",
                status="warning",
                desc=result.skipped_reason or "海兽培育室界面验真失败",
            )
        if result.bred_count > 0:
            names = "、".join(
                f"{PET_QUALITY_BY_CODE[e['qualityCode']].label if e.get('qualityCode') in PET_QUALITY_BY_CODE else ''}{e.get('species', '')}"
                for e in result.bred_entries
            )
            claim_tag = f"领取 {result.claimed_count} 次并" if result.claimed_count > 0 else ""
            daily_tag = "（含每日养一只）" if result.daily_breed_triggered else ""
            rem_desc = (
                f"最早约 {result.shortest_remaining_s // 60} 分 {result.shortest_remaining_s % 60} 秒后成熟"
                if (result.shortest_remaining_s is not None and result.shortest_remaining_s > 0)
                else "已按倒计时排程"
            )
            weekly_decision = evaluate_weekly_gating(
                "pet", now_ms=live_now_ms(ctx), ctx=ctx
            )
            if weekly_decision.gating_active:
                score_text = format_weekly_score_display(weekly_decision)
                rem_desc = f"{rem_desc} · 周活动 {score_text}"
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title=f"海兽培育室：{claim_tag}开始培育 {names}{daily_tag}",
                status="success",
                desc=rem_desc,
                meta={
                    "claimedCount": result.claimed_count,
                    "bredCount": result.bred_count,
                    "dailyBreedTriggered": result.daily_breed_triggered,
                    "shortestRemainingSeconds": result.shortest_remaining_s,
                    "weeklyScoreDelta": result.weekly_score_delta,
                    "weeklyScoreSource": weekly_decision.score_source,
                },
            )
        if result.claimed_count > 0:
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title=f"海兽培育室：已领取成熟海兽（{result.claimed_count} 次）",
                status="success",
                desc=result.skipped_reason or "本轮领取完成",
            )
        return TaskEventContribution(
            module=PET_CARD_NAME,
            title="海兽培育室巡检完成",
            status="info",
            desc=result.skipped_reason or "当前培育进行中，已按最短倒计时排程",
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
