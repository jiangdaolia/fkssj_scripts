"""挑战 · 跨服积分赛自动挑战一等自治任务单元（`battle.league:challenge`，ADR-0025 / #369）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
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
from backend.engine.modules.battle._league_common import (
    LEAGUE_BATTLE_RETURN_PT,
    LEAGUE_BATTLE_RETURN_ROI,
    LEAGUE_CARD_NAME,
    LEAGUE_MODULE_ID,
    LeagueMainPanelFields,
    enter_league_main_panel,
    format_power_display,
    inspect_league_main_panel,
    parse_league_power,
    parse_league_tickets,
    persist_league_cooldowns,
    read_league_main_panel_fields,
    withdraw_league_panel,
)
from backend.engine.modules.battle.league_challenge.policy import (
    BattleOutcomeKind,
    ChallengeStopReason,
    LEAGUE_BATTLE_POLL_MAX_ATTEMPTS,
    LEAGUE_CHALLENGE_COOLDOWN_KEY,
    LEAGUE_CHALLENGE_PRE23_DAY_KEY,
    LEAGUE_CHALLENGE_TASK_ID,
    LEAGUE_MAX_TICKETS_PER_CYCLE,
    LeagueChallengeResult,
    clamp_to_league_open_window_ms,
    compute_league_challenge_effective_due_ms,
    is_in_pre23_satisfaction_window,
    is_league_challenge_enabled,
    is_league_open_time,
    read_league_keep_tickets,
    sample_league_9h_cooldown_ms,
)
from backend.engine.modules.battle.league_challenge.vision import (
    LEAGUE_BATTLE_RESULT_HEADER_ROI,
    LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS,
    LEAGUE_LINEUP_CONFIRM_PT,
    LEAGUE_LINEUP_CONFIRM_ROI,
    LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX,
    LEAGUE_LINEUP_TITLE_KEYWORDS,
    LEAGUE_LINEUP_TITLE_ROI,
    LEAGUE_MATCH_MODAL_TICKET_ROI,
    LEAGUE_MATCH_MODAL_TITLE_KEYWORDS,
    LEAGUE_MATCH_MODAL_TITLE_ROI,
    LEAGUE_OPPONENT_ROWS,
    LEAGUE_REMATCH_BTN_OCR_ROI,
    LEAGUE_REMATCH_FREE_PT,
    LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX,
    LEAGUE_START_MATCH_PT,
    LEAGUE_START_MATCH_SAFE_RADIUS_PX,
    LeagueOpponentSnapshot,
    count_challenge_btn_red_px,
    is_challenge_button_disabled,
    is_rematch_button_free,
    parse_battle_outcome,
    parse_opponent_score,
    select_lowest_power_opponent,
    should_try_free_rematch,
)
from backend.engine.shared.time_utils import (
    format_shanghai_day,
    format_shanghai_day_int,
    format_shanghai_hhmmss,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class _MatchModalObservation:
    """跨服积分赛「挑战」4 人匹配弹窗观测快照。"""

    modal_open: bool
    tickets: tuple[int, int] | None
    opponents: tuple[LeagueOpponentSnapshot, ...]
    rematch_text: str


@dataclass
class _DrainLoopState:
    tickets_before: int | None
    tickets_cur: int | None
    tickets_cap: int | None
    my_power: int | None
    dan_text: str | None
    rank_text: str | None
    score_text: str | None
    keep_tickets: int
    last_frame: CapturedFrame
    battles_completed: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    rematches_used: int = 0
    last_opponent_power: int | None = None
    stop_reason: ChallengeStopReason | None = None
    preempted_mid_drain: bool = False


class BattleLeagueChallengeTask(BaseAutonomousTask):
    """跨服积分赛每 9h 左右 + 每日 23:00 前清票、按战力最低挑战一等自治任务单元。"""

    descriptor = TaskDescriptor(
        task_id=LEAGUE_CHALLENGE_TASK_ID,
        display_name="积分赛自动挑战",
        group_display_name=LEAGUE_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=36,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("battle", "league"),),
        implemented_config_paths=(
            "battle.league.enabled",
            "battle.league.challenge",
            "battle.league.keepTickets",
        ),
    )

    def __init__(self, *, module_id: str = LEAGUE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_league_challenge_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = compute_league_challenge_effective_due_ms(
            view.now_ms,
            view.runtime_state,
            module_id=self._module_id,
        )
        if next_due is not None and view.now_ms < next_due:
            reason = (
                "league_closed_window"
                if not is_league_open_time(view.now_ms)
                else "cooldown_active"
            )
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=reason,
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报跨服积分赛自动挑战下次最早唤醒时刻（含 9h 冷却、休赛期 06:01 与 22:45 清票保底）。"""
        if not is_league_challenge_enabled(view.desired_config):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self.descriptor.task_id)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > view.now_ms:
                candidates.append(due_out)

        eff_due = compute_league_challenge_effective_due_ms(
            view.now_ms,
            view.runtime_state,
            module_id=self._module_id,
        )
        if eff_due is not None and eff_due > view.now_ms:
            candidates.append(eff_due)

        if not candidates:
            return None
        return WakeupCandidate(
            wake_at_ms=min(candidates),
            source="league_challenge_due",
            reason="跨服积分赛挑战冷却/开赛/23点前保底唤醒",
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
        return await enter_league_main_panel(
            ctx,
            label_prefix="battle:league:challenge",
            include_tickets_and_power=True,
        )

    def _observe_match_modal(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> _MatchModalObservation:
        title_lines = ocr_roi(
            ctx, frame, LEAGUE_MATCH_MODAL_TITLE_ROI, roi_name="league_match_modal_title"
        )
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        modal_ticket_lines = ocr_roi(
            ctx, frame, LEAGUE_MATCH_MODAL_TICKET_ROI, roi_name="league_match_modal_tickets"
        )
        modal_tickets = parse_league_tickets(
            " ".join(ln.text.strip() for ln in modal_ticket_lines if ln.text.strip())
        )
        rematch_lines = ocr_roi(
            ctx, frame, LEAGUE_REMATCH_BTN_OCR_ROI, roi_name="league_match_rematch_btn"
        )
        rematch_text = " ".join(ln.text.strip() for ln in rematch_lines if ln.text.strip())

        opponents: list[LeagueOpponentSnapshot] = []
        for row in LEAGUE_OPPONENT_ROWS:
            pwr_lines = ocr_roi(
                ctx, frame, row.power_roi, roi_name=f"league_opponent_power_{row.row_index}"
            )
            power = parse_league_power(
                " ".join(ln.text.strip() for ln in pwr_lines if ln.text.strip())
            )
            if power is None:
                continue
            scr_lines = ocr_roi(
                ctx, frame, row.score_roi, roi_name=f"league_opponent_score_{row.row_index}"
            )
            score = parse_opponent_score(
                " ".join(ln.text.strip() for ln in scr_lines if ln.text.strip())
            )
            red_px = count_challenge_btn_red_px(frame.frame_bgr, row.button_roi)
            disabled = is_challenge_button_disabled(frame.frame_bgr, row.button_roi, red_px=red_px)
            opponents.append(
                LeagueOpponentSnapshot(
                    row_index=row.row_index,
                    power=power,
                    score=score,
                    click_pt=row.click_pt,
                    safe_radius_px=row.safe_radius_px,
                    red_px=red_px,
                    button_disabled=disabled,
                )
            )

        modal_open = bool(
            any(kw in title_text for kw in LEAGUE_MATCH_MODAL_TITLE_KEYWORDS)
            or ("重新匹配" in rematch_text)
            or (len(opponents) >= 2)
        )
        return _MatchModalObservation(
            modal_open=modal_open,
            tickets=modal_tickets,
            opponents=tuple(opponents),
            rematch_text=rematch_text,
        )

    def _observe_lineup_confirm_modal(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> bool:
        title_lines = ocr_roi(
            ctx, frame, LEAGUE_LINEUP_TITLE_ROI, roi_name="league_lineup_modal_title"
        )
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        if any(kw in title_text for kw in LEAGUE_LINEUP_TITLE_KEYWORDS):
            return True
        btn_lines = ocr_roi(
            ctx, frame, LEAGUE_LINEUP_CONFIRM_ROI, roi_name="league_lineup_confirm_btn"
        )
        btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
        return "挑战" in btn_text and ("1/1" in btn_text or "阵容" in title_text)

    def _read_main_panel_snapshot(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> LeagueMainPanelFields:
        return read_league_main_panel_fields(
            ctx,
            frame,
            include_hangup_fields=False,
            include_tickets_and_power=True,
        )

    async def _persist_next_schedule(
        self,
        ctx: TaskExecutionContext,
        *,
        now_ms: int,
    ) -> int:
        raw_9h_due = clamp_to_league_open_window_ms(now_ms + sample_league_9h_cooldown_ms(ctx))
        updates: dict[str, int] = {LEAGUE_CHALLENGE_COOLDOWN_KEY: int(raw_9h_due)}
        if is_in_pre23_satisfaction_window(now_ms):
            updates[LEAGUE_CHALLENGE_PRE23_DAY_KEY] = format_shanghai_day_int(
                format_shanghai_day(now_ms)
            )
        await persist_league_cooldowns(ctx, module_id=self._module_id, updates=updates)
        effective_due = compute_league_challenge_effective_due_ms(
            now_ms,
            ctx.runtime_state,
            module_id=self._module_id,
        )
        return int(effective_due if effective_due is not None else raw_9h_due)

    def _run_single_battle_round(
        self,
        ctx: TaskExecutionContext,
        state: _DrainLoopState,
        *,
        step_idx: int,
        wait_s: float,
        poll_sleep_s: float,
        retry_sleep_s: float,
        evidences: list[ActionEvidence],
    ) -> bool:
        """执行单票挑战闭环（打开匹配弹窗 → 可选免费重匹 → 最低战力选人 → 确认开战 → 战果验真）。"""
        ticket_start_before = state.tickets_cur
        ticket_start_frame = state.last_frame

        modal_frame = ticket_start_frame
        modal_obs = _MatchModalObservation(
            modal_open=False, tickets=None, opponents=(), rematch_text=""
        )
        for open_attempt in range(2):
            safe_click(
                ctx,
                LEAGUE_START_MATCH_PT[0],
                LEAGUE_START_MATCH_PT[1],
                label=f"battle:league:challenge:start_match_{step_idx}_{open_attempt}",
                safe_radius_px=LEAGUE_START_MATCH_SAFE_RADIUS_PX,
                settle_s=wait_s,
            )
            modal_frame = capture_frame(ctx)
            modal_obs = self._observe_match_modal(ctx, modal_frame)
            if modal_obs.modal_open and modal_obs.opponents:
                break
            if retry_sleep_s > 0.0:
                sleep_interruptible(ctx, retry_sleep_s)
                modal_frame = capture_frame(ctx)
                modal_obs = self._observe_match_modal(ctx, modal_frame)
                if modal_obs.modal_open and modal_obs.opponents:
                    break

        if modal_obs.tickets is not None:
            state.tickets_cur = modal_obs.tickets[0]
            if state.tickets_cap is None:
                state.tickets_cap = modal_obs.tickets[1]
            if state.tickets_before is None:
                state.tickets_before = modal_obs.tickets[0]
            if state.tickets_cur <= state.keep_tickets:
                state.stop_reason = "tickets_drained"
                return False

        if not modal_obs.modal_open or not modal_obs.opponents:
            state.stop_reason = "match_modal_not_opened"
            return False

        opponents = modal_obs.opponents
        if should_try_free_rematch(opponents, state.my_power) and is_rematch_button_free(
            modal_frame.frame_bgr, modal_obs.rematch_text
        ):
            safe_click(
                ctx,
                LEAGUE_REMATCH_FREE_PT[0],
                LEAGUE_REMATCH_FREE_PT[1],
                label=f"battle:league:challenge:free_rematch_{step_idx}",
                safe_radius_px=LEAGUE_REMATCH_FREE_SAFE_RADIUS_PX,
                settle_s=wait_s,
            )
            state.rematches_used += 1
            modal_frame = capture_frame(ctx)
            rematch_obs = self._observe_match_modal(ctx, modal_frame)
            if rematch_obs.tickets is not None:
                state.tickets_cur = rematch_obs.tickets[0]
            if rematch_obs.opponents:
                opponents = rematch_obs.opponents

        target = select_lowest_power_opponent(opponents)
        if target is None:
            state.stop_reason = "no_selectable_opponent"
            return False

        lineup_open = False
        for row_attempt in range(2):
            safe_click(
                ctx,
                target.click_pt[0],
                target.click_pt[1],
                label=f"battle:league:challenge:pick_row{target.row_index}_{step_idx}_{row_attempt}",
                safe_radius_px=target.safe_radius_px,
                settle_s=wait_s,
            )
            lineup_frame = capture_frame(ctx)
            if self._observe_lineup_confirm_modal(ctx, lineup_frame):
                lineup_open = True
                break
            if retry_sleep_s > 0.0:
                sleep_interruptible(ctx, retry_sleep_s)
                lineup_frame = capture_frame(ctx)
                if self._observe_lineup_confirm_modal(ctx, lineup_frame):
                    lineup_open = True
                    break

        if not lineup_open:
            state.stop_reason = "lineup_modal_not_opened"
            return False

        safe_click(
            ctx,
            LEAGUE_LINEUP_CONFIRM_PT[0],
            LEAGUE_LINEUP_CONFIRM_PT[1],
            label=f"battle:league:challenge:confirm_fight_{step_idx}",
            safe_radius_px=LEAGUE_LINEUP_CONFIRM_SAFE_RADIUS_PX,
            settle_s=wait_s,
        )

        battle_outcome: BattleOutcomeKind = "unknown"
        return_btn_seen = False
        returned_main = False
        post_battle_frame = capture_frame(ctx)

        for _poll in range(LEAGUE_BATTLE_POLL_MAX_ATTEMPTS):
            raise_if_interrupted(ctx)
            ret_lines = ocr_roi(
                ctx, post_battle_frame, LEAGUE_BATTLE_RETURN_ROI, roi_name="league_battle_return"
            )
            ret_text = " ".join(ln.text.strip() for ln in ret_lines if ln.text.strip())
            hdr_lines = ocr_roi(
                ctx,
                post_battle_frame,
                LEAGUE_BATTLE_RESULT_HEADER_ROI,
                roi_name="league_battle_result_header",
            )
            hdr_text = " ".join(ln.text.strip() for ln in hdr_lines if ln.text.strip())
            parsed_outcome = parse_battle_outcome(hdr_text)
            if parsed_outcome != "unknown":
                battle_outcome = parsed_outcome
            if "返回" in ret_text:
                return_btn_seen = True
                break
            main_obs = inspect_league_main_panel(ctx, post_battle_frame)
            if main_obs.panel_ready and not self._observe_lineup_confirm_modal(
                ctx, post_battle_frame
            ):
                returned_main = True
                break
            if poll_sleep_s > 0.0:
                sleep_interruptible(ctx, poll_sleep_s)
            post_battle_frame = capture_frame(ctx)

        post_fields: LeagueMainPanelFields | None = None
        if return_btn_seen:
            safe_click(
                ctx,
                LEAGUE_BATTLE_RETURN_PT[0],
                LEAGUE_BATTLE_RETURN_PT[1],
                label=f"battle:league:challenge:battle_return_{step_idx}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            post_battle_frame = capture_frame(ctx)
            for _back_try in range(2):
                snap = self._read_main_panel_snapshot(ctx, post_battle_frame)
                if snap.panel_ready:
                    returned_main = True
                    post_fields = snap
                    break
                if retry_sleep_s > 0.0:
                    sleep_interruptible(ctx, retry_sleep_s)
                post_battle_frame = capture_frame(ctx)
        elif returned_main:
            post_fields = self._read_main_panel_snapshot(ctx, post_battle_frame)

        observed_tickets_after: int | None = None
        if post_fields is not None:
            observed_tickets_after = post_fields.tickets_cur
            if post_fields.tickets_cap is not None:
                state.tickets_cap = post_fields.tickets_cap
            if post_fields.my_power is not None:
                state.my_power = post_fields.my_power
            if post_fields.rank_text is not None:
                state.rank_text = post_fields.rank_text
            if post_fields.score_text is not None:
                state.score_text = post_fields.score_text

        tickets_decreased = bool(
            ticket_start_before is not None
            and observed_tickets_after is not None
            and observed_tickets_after < ticket_start_before
        )
        battle_verified = bool(
            tickets_decreased
            or (return_btn_seen and returned_main)
            or (battle_outcome != "unknown" and returned_main)
        )
        if not battle_verified:
            state.stop_reason = "battle_settlement_unverified"
            return False

        if observed_tickets_after is not None:
            if (
                ticket_start_before is not None
                and observed_tickets_after >= ticket_start_before
                and battle_outcome == "unknown"
            ):
                state.stop_reason = "ticket_count_unchanged"
                return False
            state.tickets_cur = observed_tickets_after
        elif ticket_start_before is not None:
            state.tickets_cur = max(0, ticket_start_before - 1)

        state.battles_completed += 1
        state.last_opponent_power = target.power
        state.last_frame = post_battle_frame
        if battle_outcome == "win":
            state.wins += 1
        elif battle_outcome == "draw":
            state.draws += 1
        elif battle_outcome == "lose":
            state.losses += 1

        evidences.append(
            ActionEvidence(
                kind="league_challenge_battle",
                summary=(
                    f"row={target.row_index} opp_power={format_power_display(target.power)} "
                    f"outcome={battle_outcome} tickets={ticket_start_before}->{state.tickets_cur}"
                ),
                before=ticket_start_before,
                after=state.tickets_cur,
                delta=(
                    (state.tickets_cur - ticket_start_before)
                    if (ticket_start_before is not None and state.tickets_cur is not None)
                    else -1
                ),
                verified=True,
                frame_id=post_battle_frame.frame_id,
                meta={
                    "beforeFrameId": ticket_start_frame.frame_id,
                    "rowIndex": target.row_index,
                    "opponentPower": target.power,
                    "opponentScore": target.score,
                    "outcome": battle_outcome,
                },
            )
        )
        return True

    @staticmethod
    def _build_result(
        state: _DrainLoopState,
        *,
        next_due_at_ms: int | None = None,
        skipped_reason: str | None = None,
    ) -> LeagueChallengeResult:
        return LeagueChallengeResult(
            enabled=True,
            battles_completed=state.battles_completed,
            wins=state.wins,
            draws=state.draws,
            losses=state.losses,
            rematches_used=state.rematches_used,
            tickets_before=state.tickets_before,
            tickets_after=state.tickets_cur,
            tickets_cap=state.tickets_cap,
            keep_tickets=state.keep_tickets,
            my_power=state.my_power,
            last_opponent_power=state.last_opponent_power,
            dan_text=state.dan_text,
            rank_text=state.rank_text,
            score_text=state.score_text,
            next_due_at_ms=next_due_at_ms,
            skipped_reason=skipped_reason,
        )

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
        keep_tickets = read_league_keep_tickets(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        entry_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        banner_text = str(ps.get("banner_text") or "")
        state = _DrainLoopState(
            tickets_before=ps.get("tickets_before"),
            tickets_cur=ps.get("tickets_before"),
            tickets_cap=ps.get("tickets_cap"),
            my_power=ps.get("my_power"),
            dan_text=ps.get("dan_text"),
            rank_text=ps.get("rank_text"),
            score_text=ps.get("score_text"),
            keep_tickets=keep_tickets,
            last_frame=entry_frame,
        )

        if banner_text and any(kw in banner_text for kw in LEAGUE_CHALLENGE_UNAVAILABLE_KEYWORDS):
            ctx.set_module_output(
                LEAGUE_CHALLENGE_TASK_ID,
                self._build_result(state, skipped_reason="challenge_unavailable"),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="跨服积分赛当前处于休赛期或未满足挑战条件",
            )

        if state.tickets_before is not None and state.tickets_before <= keep_tickets:
            next_due = await self._persist_next_schedule(ctx, now_ms=ctx.now_ms())
            ctx.set_module_output(
                LEAGUE_CHALLENGE_TASK_ID,
                self._build_result(
                    state, next_due_at_ms=next_due, skipped_reason="no_available_tickets"
                ),
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {state.tickets_before}/{state.tickets_cap or 10}（保留 {keep_tickets}），"
                    f"下次 {format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        evidences: list[ActionEvidence] = []
        poll_sleep_s = min(0.8, max(0.0, wait_s * 2.5))
        retry_sleep_s = min(0.25, max(0.0, wait_s))

        for step_idx in range(LEAGUE_MAX_TICKETS_PER_CYCLE):
            raise_if_interrupted(ctx)
            if state.battles_completed > 0 and ctx.should_preempt():
                state.preempted_mid_drain = True
                state.stop_reason = "soft_preempted"
                break
            if state.tickets_cur is not None and state.tickets_cur <= keep_tickets:
                state.stop_reason = "tickets_drained"
                break
            if not self._run_single_battle_round(
                ctx,
                state,
                step_idx=step_idx,
                wait_s=wait_s,
                poll_sleep_s=poll_sleep_s,
                retry_sleep_s=retry_sleep_s,
                evidences=evidences,
            ):
                break

        tickets_fully_drained = bool(
            state.stop_reason == "tickets_drained"
            or (state.tickets_cur is not None and state.tickets_cur <= keep_tickets)
        )

        if state.battles_completed == 0 and not tickets_fully_drained:
            ctx.set_module_output(
                LEAGUE_CHALLENGE_TASK_ID,
                self._build_result(
                    state,
                    skipped_reason=state.stop_reason or "challenge_no_observable_change",
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        if state.preempted_mid_drain and not tickets_fully_drained:
            ctx.set_module_output(
                LEAGUE_CHALLENGE_TASK_ID,
                self._build_result(state, skipped_reason="soft_preempted"),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
            )

        if not tickets_fully_drained:
            ctx.set_module_output(
                LEAGUE_CHALLENGE_TASK_ID,
                self._build_result(
                    state,
                    skipped_reason=state.stop_reason or "partial_drain_interrupted",
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=tuple(evidences),
            )

        next_due = await self._persist_next_schedule(ctx, now_ms=ctx.now_ms())
        ctx.set_module_output(
            LEAGUE_CHALLENGE_TASK_ID,
            self._build_result(
                state,
                next_due_at_ms=next_due,
                skipped_reason=None if state.battles_completed > 0 else "no_available_tickets",
            ),
        )

        if state.battles_completed == 0:
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {state.tickets_cur}/{state.tickets_cap or 10}（保留 {keep_tickets}），"
                    f"下次 {format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        wdl_parts: list[str] = []
        if state.wins:
            wdl_parts.append(f"{state.wins}胜")
        if state.draws:
            wdl_parts.append(f"{state.draws}平")
        if state.losses:
            wdl_parts.append(f"{state.losses}负")
        wdl_text = "/".join(wdl_parts) if wdl_parts else f"共 {state.battles_completed} 场"
        rem_text = (
            f"余票 {state.tickets_cur}/{state.tickets_cap or 10}"
            if state.tickets_cur is not None
            else f"消耗 {state.battles_completed} 票"
        )
        desc_parts = [
            f"按最低战力完成 {state.battles_completed} 场积分赛挑战（{wdl_text}）",
            rem_text,
        ]
        if state.rematches_used > 0:
            desc_parts.append(f"免费重新匹配 {state.rematches_used} 次")
        desc_parts.append(f"下次挑战 {format_shanghai_hhmmss(next_due)}")

        return TaskExecutionDraft.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary=(
                f"积分赛完成 {state.battles_completed} 场（{wdl_text}），"
                f"下次 {format_shanghai_hhmmss(next_due)}"
            ),
            claimed_made_progress=True,
            action_evidences=tuple(evidences),
            event=TaskEventContribution(
                module=LEAGUE_CARD_NAME,
                title=f"积分赛自动挑战完成（{state.battles_completed} 场）",
                desc=" · ".join(desc_parts),
                status="success",
                meta={
                    "battlesCompleted": state.battles_completed,
                    "wins": state.wins,
                    "draws": state.draws,
                    "losses": state.losses,
                    "rematchesUsed": state.rematches_used,
                    "ticketsBefore": state.tickets_before,
                    "ticketsAfter": state.tickets_cur,
                    "keepTickets": keep_tickets,
                    "myPower": state.my_power,
                    "lastOpponentPower": state.last_opponent_power,
                    "danText": state.dan_text,
                    "rankText": state.rank_text,
                    "scoreText": state.score_text,
                    "nextDueAt": next_due,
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
        await withdraw_league_panel(
            ctx,
            label_prefix="battle:league:challenge",
            max_steps=6,
            handle_battle_return=True,
        )


__all__ = ["BattleLeagueChallengeTask"]
