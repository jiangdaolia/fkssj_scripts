"""主界面挂机宝箱领取一等自治任务单元（`welfare.daily:idle_chest`，Layer 2）。"""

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
from backend.engine.pipeline_types import IdleChestResult
from backend.engine.shared.stage_afk import (
    is_hangup_title_verified,
    parse_hangup_timer_seconds,
    sample_5h_cooldown_ms,
    strip_hangup_timer_text,
    wait_for_hangup_modal,
    withdraw_from_stage_hangup_modal,
)
from backend.engine.shared.time_utils import format_shanghai_hhmmss
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

from .layout import (
    CONGRATS_DISMISS_PT,
    CONGRATS_KEYWORDS,
    IDLE_CHEST_CLAIM_PT,
    IDLE_CHEST_CONGRATS_ROI,
    IDLE_CHEST_EMPTY_KEYWORDS,
    IDLE_CHEST_MIN_CLAIMABLE_SECONDS,
    IDLE_CHEST_MODAL_ROI,
    IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS,
    IDLE_CHEST_TIMER_ROI,
    IDLE_CHEST_TV_PT,
    STAGE_AFK_CONGRATS_KEYWORDS,
    STAGE_BOTTOM_TAB_PT,
)
from .state import (
    is_idle_chest_enabled,
    merge_welfare_output,
    sync_runtime_state,
)


@dataclass(frozen=True)
class _IdleChestModalObservation:
    """挂机宝箱弹窗单帧验真观测结果。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    modal_text: str
    modal_ready: bool


async def _persist_idle_chest_schedule(
    ctx: TaskExecutionContext,
    *,
    now_ts: int,
    next_due: int,
    claimed_at: int | None = None,
) -> None:
    if ctx.sink is not None:
        kwargs: dict[str, Any] = {
            "now_ms": now_ts,
            "idle_chest_next_due_at": next_due,
        }
        if claimed_at is not None:
            kwargs["idle_chest_last_claimed_at"] = claimed_at
        updated_rt = await ctx.sink.update_runtime_state(ctx.account_id, **kwargs)
        sync_runtime_state(ctx, updated_rt)
    else:
        updated_rt = dict(ctx.runtime_state)
        if claimed_at is not None:
            updated_rt["idleChestLastClaimedAt"] = claimed_at
        updated_rt["idleChestNextDueAt"] = next_due
        sync_runtime_state(ctx, updated_rt)


async def _defer_empty_to_next_5h(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    reason_tag: str,
) -> TaskExecutionDraft:
    now_ts = ctx.now_ms()
    next_due = now_ts + sample_5h_cooldown_ms(ctx)
    await _persist_idle_chest_schedule(ctx, now_ts=now_ts, next_due=next_due)

    res_empty = IdleChestResult(
        enabled=True,
        claimed=False,
        next_due_at_ms=next_due,
        skipped_reason=reason_tag,
    )
    merge_welfare_output(ctx, module_id=module_id, idle_chest=res_empty)
    return TaskExecutionDraft.waiting_schedule(
        int(next_due),
        persistent=True,
        wait_summary=f"当前无可领，下次 {format_shanghai_hhmmss(next_due)}",
        claimed_made_progress=False,
    )


class WelfareIdleChestTask(BaseAutonomousTask):
    """主界面挂机宝箱领取一等自治任务单元（<3s 原子短动作，验真弹窗+领奖前后变化+实时帧关窗）。"""

    descriptor = TaskDescriptor(
        task_id="welfare.daily:idle_chest",
        display_name="主界面挂机宝箱",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=30,
        finish_scope=FinishScope.CYCLE,
        preemptible=False,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("battle", "stage", "afk"),
            ("welfare", "otherRewards"),
        ),
        implemented_config_paths=(
            "welfare.otherRewards",
            "battle.stage.afk.enabled",
        ),
    )

    def __init__(self, *, module_id: str = "welfare.daily") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_idle_chest_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = view.runtime_state.get("idleChestNextDueAt")
        if next_due is not None and view.now_ms < int(next_due):
            return TaskEligibility.waiting_schedule(
                int(next_due),
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报主线闯关挂机宝箱下次最早唤醒时刻（合并模块输出与 `idleChestNextDueAt`）。"""
        if not is_idle_chest_enabled(view):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self._module_id)
        idle_out = getattr(raw_out, "idle_chest", None)
        raw_due_out = getattr(idle_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > 0:
                candidates.append(due_out)

        raw_rt_due = view.runtime_state.get("idleChestNextDueAt")
        if raw_rt_due is not None and not isinstance(raw_rt_due, bool):
            try:
                rt_due = int(raw_rt_due)
            except (TypeError, ValueError):
                rt_due = 0
            if rt_due > 0:
                candidates.append(rt_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="idle_chest_due",
            reason="主线闯关挂机宝箱冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
            # 与旧分支行为等价：5h 挂机宝箱仅参与单模块独立循环与最短生产唤醒，不覆盖无策略默认 5~10m 轮间冷却
            participates_in_default_quiescent=False,
        )

    def _inspect_idle_modal(
        self, ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> _IdleChestModalObservation:
        if is_clean_hud_frame(ctx, frame):
            return _IdleChestModalObservation(
                still_hud=True,
                matched_anchors=(),
                modal_text="",
                modal_ready=False,
            )
        matched_anchors: list[str] = []
        if match_ui_anchor(ctx, frame, "hangup_close_x"):
            matched_anchors.append("hangup_close_x")
        modal_lines = ocr_roi(ctx, frame, IDLE_CHEST_MODAL_ROI, roi_name="idle_chest_modal")
        modal_text = " ".join(line.text.strip() for line in modal_lines if line.text.strip())
        ocr_matched = is_hangup_title_verified(modal_text) or any(
            kw in modal_text for kw in ("挂机", "奖励", "领取", "时间", "收益", ":")
        )
        return _IdleChestModalObservation(
            still_hud=False,
            matched_anchors=tuple(matched_anchors),
            modal_text=modal_text,
            modal_ready=bool(matched_anchors or ocr_matched),
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = post_click_settle_s(ctx)
        safe_click(
            ctx,
            STAGE_BOTTOM_TAB_PT[0],
            STAGE_BOTTOM_TAB_PT[1],
            label="stage6:idle_chest:open_stage",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            IDLE_CHEST_TV_PT[0],
            IDLE_CHEST_TV_PT[1],
            label="stage6:idle_chest:open_modal",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        modal_frame, obs = wait_for_hangup_modal(
            ctx,
            inspect_fn=lambda f: self._inspect_idle_modal(ctx, f),
            is_ready_fn=lambda res: (not res.still_hud) and res.modal_ready,
            max_attempts=4,
        )

        if obs.still_hud:
            return EntryVerificationResult.failed(
                "挂机宝箱弹窗未打开（仍停留在主界面）",
                target_name="挂机宝箱弹窗",
                frame_id=modal_frame.frame_id,
            )

        if not obs.modal_ready:
            return EntryVerificationResult.failed(
                "挂机宝箱弹窗未命中 hangup_close_x 锚点或有效文案，正交验真失败",
                target_name="挂机宝箱弹窗",
                ocr_summary=obs.modal_text,
                frame_id=modal_frame.frame_id,
            )

        before_elapsed_s = parse_hangup_timer_seconds(obs.modal_text)
        if before_elapsed_s is None:
            timer_lines = ocr_roi(
                ctx, modal_frame, IDLE_CHEST_TIMER_ROI, roi_name="stage_afk_timer"
            )
            timer_text = " ".join(ln.text.strip() for ln in timer_lines if ln.text.strip())
            before_elapsed_s = parse_hangup_timer_seconds(timer_text)

        return EntryVerificationResult.ok(
            target_name="挂机宝箱弹窗",
            matched_anchors=obs.matched_anchors,
            ocr_summary=obs.modal_text,
            frame_id=modal_frame.frame_id,
            panel_session={
                "modal_frame": modal_frame,
                "modal_text": obs.modal_text,
                "before_elapsed_seconds": before_elapsed_s,
            },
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
        wait_s = post_click_settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        modal_frame: CapturedFrame = (
            ps["modal_frame"]
            if isinstance(ps.get("modal_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        before_text = str(ps.get("modal_text") or "")
        before_elapsed_s = ps.get("before_elapsed_seconds")
        if before_elapsed_s is None and before_text:
            before_elapsed_s = parse_hangup_timer_seconds(before_text)

        # 已验真弹窗打开但文案显式声明无奖且无「领取奖励」按钮 -> 合法静默完结（保留既有契约）
        if (
            before_text
            and any(kw in before_text for kw in IDLE_CHEST_EMPTY_KEYWORDS)
            and ("领取奖励" not in before_text)
        ):
            res_empty = IdleChestResult(
                enabled=True, claimed=False, skipped_reason="no_reward_available"
            )
            merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res_empty)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="挂机宝箱弹窗已验真但当前无可领奖励",
            )

        # 玩家可能已手动收取（或 2h 广告刚清零）：挂机时长 < 1 分钟时游戏内无奖励可领，
        # 不盲点领奖、不触发降级报错，直接顺延至下一次 5h±20% 冷却周期
        if (
            before_elapsed_s is not None
            and 0 <= int(before_elapsed_s) < IDLE_CHEST_MIN_CLAIMABLE_SECONDS
        ):
            return await _defer_empty_to_next_5h(
                ctx, module_id=self._module_id, reason_tag="under_1min_already_claimed"
            )

        # 仅点击右下免费「领取奖励」按钮 (628, 1353)，绝不点击左下「升1级」或底部「开战」
        safe_click(
            ctx,
            IDLE_CHEST_CLAIM_PT[0],
            IDLE_CHEST_CLAIM_PT[1],
            label="stage6:idle_chest:claim_reward",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        after_claim_frame = capture_frame(ctx)
        congrats_lines = ocr_roi(
            ctx, after_claim_frame, IDLE_CHEST_CONGRATS_ROI, roi_name="idle_chest_congrats"
        )
        congrats_text = " ".join(line.text.strip() for line in congrats_lines if line.text.strip())
        # 先判无奖/时间不足提示，避免任何包含「奖励」字样的无奖提示或原弹窗文案造成假阳性
        if any(kw in congrats_text for kw in IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS):
            return await _defer_empty_to_next_5h(
                ctx, module_id=self._module_id, reason_tag="no_reward_toast_already_claimed"
            )
        congrats_matched = any(
            kw in congrats_text for kw in (*CONGRATS_KEYWORDS, *STAGE_AFK_CONGRATS_KEYWORDS)
        )
        claim_mad = frame_mad(modal_frame.frame_bgr, after_claim_frame.frame_bgr)

        safe_click(
            ctx,
            CONGRATS_DISMISS_PT[0],
            CONGRATS_DISMISS_PT[1],
            label="stage6:idle_chest:dismiss_congrats",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        post_dismiss_frame = capture_frame(ctx)
        residual_congrats_lines = ocr_roi(
            ctx, post_dismiss_frame, IDLE_CHEST_CONGRATS_ROI, roi_name="idle_chest_congrats"
        )
        residual_congrats_text = " ".join(
            line.text.strip() for line in residual_congrats_lines if line.text.strip()
        )
        if any(kw in residual_congrats_text for kw in STAGE_AFK_CONGRATS_KEYWORDS):
            safe_click(
                ctx,
                CONGRATS_DISMISS_PT[0],
                CONGRATS_DISMISS_PT[1],
                label="stage6:idle_chest:dismiss_congrats_1",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            post_dismiss_frame = capture_frame(ctx)

        after_lines = ocr_roi(
            ctx, post_dismiss_frame, IDLE_CHEST_MODAL_ROI, roi_name="idle_chest_modal"
        )
        after_text = " ".join(line.text.strip() for line in after_lines if line.text.strip())
        after_elapsed_s = parse_hangup_timer_seconds(after_text)
        post_mad = frame_mad(modal_frame.frame_bgr, post_dismiss_frame.frame_bgr)
        before_norm = strip_hangup_timer_text(before_text)
        after_norm = strip_hangup_timer_text(after_text)
        text_changed = bool(before_norm and after_norm and after_norm != before_norm)
        timer_reset = bool(
            before_elapsed_s is not None
            and after_elapsed_s is not None
            and after_elapsed_s < before_elapsed_s
        )

        transition_verified = bool(
            congrats_matched
            or claim_mad >= 3.0
            or post_mad >= 3.0
            or text_changed
            or timer_reset
        )

        if not transition_verified:
            res_nc = IdleChestResult(
                enabled=True, claimed=False, skipped_reason="claim_no_state_transition"
            )
            merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res_nc)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        claimed_at = ctx.now_ms()
        new_next_due = claimed_at + sample_5h_cooldown_ms(ctx)
        await _persist_idle_chest_schedule(
            ctx,
            now_ts=claimed_at,
            next_due=new_next_due,
            claimed_at=claimed_at,
        )

        res = IdleChestResult(enabled=True, claimed=True, next_due_at_ms=new_next_due)
        merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res)
        return TaskExecutionDraft.waiting_schedule(
            int(new_next_due),
            persistent=True,
            wait_summary=f"下次 {format_shanghai_hhmmss(new_next_due)}",
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="idle_chest_claimed",
                    summary="挂机宝箱领取成功",
                    before=before_text or "modal_open",
                    after=after_text or congrats_text or f"mad={max(claim_mad, post_mad):.1f}",
                    delta=1,
                    verified=True,
                    frame_id=after_claim_frame.frame_id,
                ),
            ),
            event=TaskEventContribution(
                module="福利",
                title="主界面挂机宝箱已领取",
                desc="收取主界面免费挂机宝箱",
                status="success",
                meta={
                    "idleChestClaimed": True,
                    "nextDueAtMs": int(new_next_due),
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
        # 始终复用共享挂机弹窗规范撤退：领奖后实时帧签发 hangup_close_x 关窗 + 消解残留恭喜获得 + 点左下红返回回基地
        withdraw_from_stage_hangup_modal(
            ctx,
            close_label_fn=lambda idx: (
                f"stage6:idle_chest:close_modal_{idx}" if idx > 0 else "stage6:idle_chest:close_modal"
            ),
            dismiss_label_fn=lambda idx: f"stage6:idle_chest:withdraw_dismiss_congrats_{idx}",
            exit_label_fn=lambda idx: (
                f"stage6:idle_chest:return_base_{idx}" if idx > 0 else "stage6:idle_chest:return_base"
            ),
            congrats_roi_name="idle_chest_congrats",
            require_title_for_close=False,
            abort_if_in_rewarded_ad=False,
            max_steps=4,
        )


__all__ = ["WelfareIdleChestTask"]
