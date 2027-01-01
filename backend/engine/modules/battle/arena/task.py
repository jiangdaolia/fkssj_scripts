"""挑战 · 竞技场每 9 小时自动扫荡一等自治任务与薄宿主模块（`battle.arena`，ADR-0025）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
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
    TaskOutcomeStatus,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    RED_BACK_PT,
)
from backend.engine.modules.battle.arena.card import build_arena_card
from backend.engine.modules.battle.arena.vision import (
    ARENA_CARD_NAME,
    ARENA_DRAWER_ENTRY_PT,
    ARENA_EXPLICIT_NOOP_KEYWORDS,
    ARENA_MODULE_ID,
    ARENA_NO_CHANGE_LIMIT,
    ARENA_OPPONENT_BTNS_ROI,
    ARENA_SELF_FOOTER_ROI,
    ARENA_SUBTITLE_KEYWORDS,
    ARENA_SUBTITLE_ROI,
    ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
    ARENA_SWEEP_TASK_ID,
    ARENA_SWEEP_TOAST_KEYWORDS,
    ARENA_SWEEP_TOAST_ROI,
    ARENA_TICKET_ROI,
    ARENA_TITLE_KEYWORDS,
    ARENA_TITLE_ROI,
    ArenaSweepButtonState,
    ArenaSweepResult,
    MAX_ARENA_SWEEPS_PER_RUN,
    classify_arena_sweep_button,
    compute_next_arena_sweep_due_ms,
    find_arena_sweep_buttons,
    is_arena_sweep_enabled,
    parse_arena_daily_reward_progress,
    parse_arena_self_rank,
    parse_arena_tickets,
    persist_arena_sweep_cooldown,
    read_arena_keep_tickets,
    read_arena_sweep_next_due_ms,
)
from backend.engine.shared.module_state import (
    extract_positive_int as _extract_positive_int,
)
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.time_utils import (
    format_shanghai_hhmmss as _format_shanghai_hhmmss,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class _ArenaPanelObservation:
    """竞技场主面板进场验真观测快照。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    title_text: str
    subtitle_text: str
    panel_ready: bool


class BattleArenaSweepTask(BaseAutonomousTask):
    """竞技场每 9 小时扫荡完所有挑战券一等自治任务单元（零钻石、不点挑战）。"""

    descriptor = TaskDescriptor(
        task_id=ARENA_SWEEP_TASK_ID,
        display_name="竞技场定时扫荡",
        group_display_name=ARENA_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=36,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("battle", "arena", "enabled"),
            ("battle", "arena", "sweep"),
            ("battle", "arena", "keepTickets"),
        ),
        implemented_config_paths=(
            "battle.arena.enabled",
            "battle.arena.sweep",
            "battle.arena.keepTickets",
        ),
    )

    def __init__(self, *, module_id: str = ARENA_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_arena_sweep_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_arena_sweep_next_due_ms(view.runtime_state, module_id=self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报竞技场定时扫荡下次最早唤醒时刻（合并内存输出与双源持久化冷却）。"""
        if not is_arena_sweep_enabled(view):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self._module_id)
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

        rt_due = read_arena_sweep_next_due_ms(view.runtime_state, module_id=self._module_id)
        if rt_due is not None:
            candidates.append(rt_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="arena_sweep_due",
            reason="竞技场定时扫荡冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def _inspect_arena_panel(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> _ArenaPanelObservation:
        if _is_clean_hud(ctx, frame):
            return _ArenaPanelObservation(
                still_hud=True,
                matched_anchors=(),
                title_text="",
                subtitle_text="",
                panel_ready=False,
            )
        matched_anchors: list[str] = []
        if _match_anchor(ctx, frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        title_lines = ocr_roi(ctx, frame, ARENA_TITLE_ROI, roi_name="arena_title")
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        subtitle_lines = ocr_roi(ctx, frame, ARENA_SUBTITLE_ROI, roi_name="arena_subtitle")
        subtitle_text = " ".join(ln.text.strip() for ln in subtitle_lines if ln.text.strip())

        title_matched = any(kw in title_text for kw in ARENA_TITLE_KEYWORDS)
        subtitle_matched = any(kw in subtitle_text for kw in ARENA_SUBTITLE_KEYWORDS)
        panel_ready = bool(title_matched or (subtitle_matched and matched_anchors))
        return _ArenaPanelObservation(
            still_hud=False,
            matched_anchors=tuple(matched_anchors),
            title_text=title_text,
            subtitle_text=subtitle_text,
            panel_ready=panel_ready,
        )

    def _read_tickets(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        roi_name: str = "arena_tickets",
    ) -> tuple[int, int] | None:
        lines = ocr_roi(ctx, frame, ARENA_TICKET_ROI, roi_name=roi_name)
        text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
        return parse_arena_tickets(text)

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)

        safe_click(
            ctx,
            CHALLENGE_BOTTOM_TAB_PT[0],
            CHALLENGE_BOTTOM_TAB_PT[1],
            label="battle:arena:open_challenge_drawer",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            ARENA_DRAWER_ENTRY_PT[0],
            ARENA_DRAWER_ENTRY_PT[1],
            label="battle:arena:open_arena_panel",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )

        entry_frame = capture_frame(ctx)
        obs = self._inspect_arena_panel(ctx, entry_frame)
        retry_sleep_s = min(0.25, max(0.0, wait_s))
        for _attempt in range(1, 4):
            if (not obs.still_hud) and obs.panel_ready:
                break
            raise_if_interrupted(ctx)
            if retry_sleep_s > 0.0:
                sleep_interruptible(ctx, retry_sleep_s)
            entry_frame = capture_frame(ctx)
            obs = self._inspect_arena_panel(ctx, entry_frame)

        if obs.still_hud:
            return EntryVerificationResult.failed(
                "竞技场面板未打开（仍停留在主界面）",
                target_name="竞技场面板",
                frame_id=entry_frame.frame_id,
            )
        if not obs.panel_ready:
            return EntryVerificationResult.failed(
                "未识别到「竞技场」标题或结算副标题，正交进场验真失败",
                target_name="竞技场面板",
                ocr_summary=f"{obs.title_text} {obs.subtitle_text}".strip(),
                frame_id=entry_frame.frame_id,
            )

        tickets = self._read_tickets(ctx, entry_frame, roi_name="arena_tickets")
        footer_lines = ocr_roi(ctx, entry_frame, ARENA_SELF_FOOTER_ROI, roi_name="arena_self_footer")
        rank_text = parse_arena_self_rank(
            " ".join(ln.text.strip() for ln in footer_lines if ln.text.strip())
        )

        return EntryVerificationResult.ok(
            target_name="竞技场面板",
            matched_anchors=obs.matched_anchors,
            ocr_summary=f"{obs.title_text} {obs.subtitle_text}".strip(),
            frame_id=entry_frame.frame_id,
            panel_session={
                "entry_frame": entry_frame,
                "subtitle_text": obs.subtitle_text,
                "tickets": tickets,
                "rank_text": rank_text,
            },
        )

    def _sample_post_sweep(
        self,
        ctx: TaskExecutionContext,
        btn_bbox: tuple[int, int, int, int],
    ) -> tuple[
        CapturedFrame,
        tuple[int, int] | None,
        str,
        bool,
        ArenaSweepButtonState,
    ]:
        frame_s = capture_frame(ctx)
        tickets_s = self._read_tickets(ctx, frame_s, roi_name="arena_tickets")
        toast_lines_s = ocr_roi(
            ctx, frame_s, ARENA_SWEEP_TOAST_ROI, roi_name="arena_sweep_toast"
        )
        toast_text_s = " ".join(
            ln.text.strip() for ln in toast_lines_s if ln.text.strip()
        )
        toast_ok_s = any(kw in toast_text_s for kw in ARENA_SWEEP_TOAST_KEYWORDS)
        btn_state_s, _, _ = classify_arena_sweep_button(frame_s.frame_bgr, btn_bbox)
        return frame_s, tickets_s, toast_text_s, toast_ok_s, btn_state_s

    @staticmethod
    def _is_verified_transition(
        *,
        before_tickets: int,
        before_btn_state: ArenaSweepButtonState,
        tickets_s: tuple[int, int] | None,
        btn_state_s: ArenaSweepButtonState,
    ) -> tuple[bool, bool, bool]:
        t_dec = bool(tickets_s is not None and tickets_s[0] < before_tickets)
        b_grey = bool(
            before_btn_state is ArenaSweepButtonState.ACTIVE_RED
            and btn_state_s is ArenaSweepButtonState.DISABLED_GREY
        )
        if tickets_s is not None:
            return t_dec, t_dec, b_grey
        return bool(b_grey and before_tickets == 1), False, b_grey

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        sweep_settle_s = max(wait_s, 0.55) if wait_s > 0.0 else 0.0
        keep_tickets = read_arena_keep_tickets(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        rank_text: str | None = ps.get("rank_text")
        subtitle_text: str = str(ps.get("subtitle_text") or "")
        initial_tickets: tuple[int, int] | None = (
            ps["tickets"] if isinstance(ps.get("tickets"), tuple) else None
        )
        if (
            subtitle_text
            and any(kw in subtitle_text for kw in ARENA_EXPLICIT_NOOP_KEYWORDS)
            and (initial_tickets is None or initial_tickets[0] <= keep_tickets)
        ):
            res_noop = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                tickets_before=initial_tickets[0] if initial_tickets is not None else None,
                tickets_after=initial_tickets[0] if initial_tickets is not None else None,
                tickets_max=initial_tickets[1] if initial_tickets is not None else None,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                skipped_reason="arena_unavailable_noop",
            )
            ctx.set_module_output(self._module_id, res_noop)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="竞技场面板已验真且当前处于结算/未开放状态",
            )

        if initial_tickets is None:
            initial_tickets = self._read_tickets(ctx, cur_frame, roi_name="arena_tickets")
            if initial_tickets is None and wait_s > 0.0:
                sleep_interruptible(ctx, min(0.3, wait_s))
                cur_frame = capture_frame(ctx)
                initial_tickets = self._read_tickets(ctx, cur_frame, roi_name="arena_tickets")

        if initial_tickets is None:
            res_err = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                skipped_reason="tickets_ocr_unreadable",
            )
            ctx.set_module_output(self._module_id, res_err)
            return TaskExecutionDraft(
                status=TaskOutcomeStatus.DEGRADED,
                claimed_made_progress=False,
                error_reason="竞技场挑战券数量 OCR 空读或格式异常，禁止盲点或误写 9 小时冷却",
            )

        tickets_before, tickets_max = initial_tickets
        cur_tickets = tickets_before
        sweeps_done = 0
        no_change_attempts = 0
        was_preempted = False
        fatal_error: str = ""
        daily_reward_progress: str | None = None
        action_evidences: list[ActionEvidence] = []

        if cur_tickets <= keep_tickets:
            now_ts = ctx.now_ms()
            next_due = compute_next_arena_sweep_due_ms(
                now_ts,
                remaining_tickets=cur_tickets,
                max_tickets=tickets_max,
            )
            await persist_arena_sweep_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            res_empty = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                next_due_at_ms=next_due,
                skipped_reason="no_tickets_to_sweep",
            )
            ctx.set_module_output(self._module_id, res_empty)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {cur_tickets}/{tickets_max}（留票线 {keep_tickets}），"
                    f"下次扫荡 {_format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        while sweeps_done < MAX_ARENA_SWEEPS_PER_RUN and cur_tickets > keep_tickets:
            raise_if_interrupted(ctx)
            if _is_clean_hud(ctx, cur_frame):
                fatal_error = "竞技场扫荡途中意外退回主界面"
                break

            btn_lines = ocr_roi(
                ctx, cur_frame, ARENA_OPPONENT_BTNS_ROI, roi_name="arena_opponent_btns"
            )
            candidates = find_arena_sweep_buttons(
                btn_lines, ARENA_OPPONENT_BTNS_ROI, cur_frame.frame_bgr
            )
            if not candidates:
                fatal_error = "竞技场未检测到可扫荡对手行（严禁改点挑战或刷新对手）"
                break

            active_cands = [
                c
                for c in candidates
                if c.visual_state is ArenaSweepButtonState.ACTIVE_RED
            ]
            if not active_cands:
                seen_states = ",".join(c.visual_state.value for c in candidates)
                fatal_error = (
                    f"竞技场扫荡按钮未通过 HSV 激活红态守卫（states={seen_states}, "
                    f"OCR={cur_tickets}/{tickets_max}），已中止并禁止写入冷却"
                )
                break

            chosen = active_cands[0]
            safe_click(
                ctx,
                chosen.click_pt[0],
                chosen.click_pt[1],
                label=f"battle:arena:sweep_{sweeps_done + 1}",
                safe_radius_px=ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
                settle_s=sweep_settle_s,
            )

            (
                after_frame,
                after_tickets,
                toast_text,
                toast_matched,
                after_btn_state,
            ) = self._sample_post_sweep(ctx, chosen.btn_bbox)
            transition_verified, ticket_decreased, button_turned_grey = (
                self._is_verified_transition(
                    before_tickets=cur_tickets,
                    before_btn_state=chosen.visual_state,
                    tickets_s=after_tickets,
                    btn_state_s=after_btn_state,
                )
            )

            if wait_s > 0.0 and not transition_verified:
                sleep_interruptible(ctx, min(0.4, wait_s))
                (
                    after_frame,
                    after_tickets,
                    toast_text,
                    toast_matched,
                    after_btn_state,
                ) = self._sample_post_sweep(ctx, chosen.btn_bbox)
                (
                    transition_verified,
                    ticket_decreased,
                    button_turned_grey,
                ) = self._is_verified_transition(
                    before_tickets=cur_tickets,
                    before_btn_state=chosen.visual_state,
                    tickets_s=after_tickets,
                    btn_state_s=after_btn_state,
                )

            if not transition_verified:
                no_change_attempts += 1
                cur_frame = after_frame
                if after_tickets is not None:
                    cur_tickets = after_tickets[0]
                if no_change_attempts >= ARENA_NO_CHANGE_LIMIT:
                    break
                continue

            no_change_attempts = 0
            prev_tickets = cur_tickets
            if after_tickets is not None:
                cur_tickets = after_tickets[0]
                tickets_max = after_tickets[1]
            else:
                cur_tickets = 0

            sweeps_done += 1
            parsed_daily = parse_arena_daily_reward_progress(toast_text)
            if parsed_daily:
                daily_reward_progress = parsed_daily

            delta = max(1, prev_tickets - cur_tickets)
            action_evidences.append(
                ActionEvidence(
                    kind="arena_sweep",
                    summary=(
                        f"竞技场扫荡成功（余票 {prev_tickets}->{cur_tickets}/{tickets_max}"
                        + (f"，{toast_text}" if toast_matched else "")
                        + "）"
                    ),
                    before=prev_tickets,
                    after=cur_tickets,
                    delta=delta,
                    verified=True,
                    frame_id=after_frame.frame_id,
                    meta={
                        "ticketDecreased": ticket_decreased,
                        "toastMatched": toast_matched,
                        "buttonTurnedGrey": button_turned_grey,
                        "clickPt": [round(chosen.click_pt[0], 1), round(chosen.click_pt[1], 1)],
                    },
                )
            )
            cur_frame = after_frame

            if cur_tickets <= keep_tickets:
                break
            if ctx.should_preempt():
                was_preempted = True
                break

        def _build_sweep_event(*, next_due_at_ms: int | None = None) -> TaskEventContribution | None:
            if sweeps_done <= 0:
                return None
            desc = (
                f"扫荡 {sweeps_done} 次（余票 {tickets_before}→{cur_tickets}/{tickets_max}）"
                + (f" · 排名 #{rank_text}" if rank_text else "")
            )
            meta: dict[str, Any] = {
                "sweepsDone": sweeps_done,
                "ticketsBefore": tickets_before,
                "ticketsAfter": cur_tickets,
                "ticketsMax": tickets_max,
                "keepTickets": keep_tickets,
                "rankText": rank_text,
                "dailyRewardProgress": daily_reward_progress,
                "preempted": was_preempted,
            }
            if next_due_at_ms is not None:
                desc += f" · 下次扫荡 {_format_shanghai_hhmmss(next_due_at_ms)}"
                meta["nextDueAt"] = next_due_at_ms
            return TaskEventContribution(
                module=ARENA_CARD_NAME,
                title=("竞技场扫荡让权撤回" if was_preempted else "竞技场挑战券扫荡完成"),
                desc=desc,
                status="success",
                meta=meta,
            )

        def _make_result(
            *,
            next_due_at_ms: int | None = None,
            preempted: bool = False,
            skipped_reason: str | None = None,
        ) -> ArenaSweepResult:
            return ArenaSweepResult(
                enabled=True,
                sweeps_done=sweeps_done,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                daily_reward_progress=daily_reward_progress,
                next_due_at_ms=next_due_at_ms,
                preempted=preempted,
                skipped_reason=skipped_reason,
            )

        if fatal_error:
            ctx.set_module_output(self._module_id, _make_result(skipped_reason=fatal_error))
            return TaskExecutionDraft(
                status=TaskOutcomeStatus.DEGRADED,
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                error_reason=fatal_error,
                event=_build_sweep_event(),
            )

        if was_preempted:
            ctx.set_module_output(self._module_id, _make_result(preempted=True))
            return TaskExecutionDraft.preempted(
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                resume_context={
                    "sweepsDone": sweeps_done,
                    "ticketsRemaining": cur_tickets,
                },
                event=_build_sweep_event(),
            )

        if cur_tickets <= keep_tickets:
            now_ts = ctx.now_ms()
            next_due = compute_next_arena_sweep_due_ms(
                now_ts,
                remaining_tickets=cur_tickets,
                max_tickets=tickets_max,
            )
            await persist_arena_sweep_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            ctx.set_module_output(self._module_id, _make_result(next_due_at_ms=next_due))
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"竞技场扫荡 {sweeps_done} 次完成（余票 {cur_tickets}/{tickets_max}），"
                    f"下次 {_format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                event=_build_sweep_event(next_due_at_ms=next_due),
            )

        ctx.set_module_output(
            self._module_id,
            _make_result(
                skipped_reason=(
                    "sweep_no_observable_change"
                    if no_change_attempts >= ARENA_NO_CHANGE_LIMIT
                    else "max_sweeps_per_run_reached"
                )
            ),
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=sweeps_done > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(sweeps_done == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= ARENA_NO_CHANGE_LIMIT),
            event=_build_sweep_event(),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_via_red_back_to_clean_hud(
            ctx,
            label_prefix="battle:arena:exit",
            max_steps=3,
            back_pt=RED_BACK_PT,
            safe_radius_px=4.0,
        )


class BattleArenaModule(BaseGameplayModule):
    """竞技场玩法模块薄宿主（`battle.arena`，每 9 小时自动扫荡完所有挑战券）。"""

    descriptor = ModuleDescriptor(
        module_id=ARENA_MODULE_ID,
        target_card=ARENA_CARD_NAME,
        domain="battle",
        priority=34,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._sweep_task = BattleArenaSweepTask(module_id=ARENA_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._sweep_task,)

    def build_role_card_contribution(self, ctx: CycleContext) -> dict[str, Any]:
        arena_out = ctx.get_module_output(ARENA_MODULE_ID)
        arena_rank_raw = (
            str(getattr(arena_out, "rank_text", "") or "").strip()
            if arena_out is not None
            else ""
        )
        arena_rank: int | str = int(arena_rank_raw) if arena_rank_raw.isdigit() else "--"
        return {"arenaRank": arena_rank}

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_out = ctx.get_module_output(ARENA_MODULE_ID)
        result = raw_out if isinstance(raw_out, ArenaSweepResult) else None
        enabled = is_arena_sweep_enabled(ctx)
        return build_arena_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "BattleArenaModule",
    "BattleArenaSweepTask",
]
