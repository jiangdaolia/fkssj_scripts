"""游戏兑换码核销一等自治任务单元（`welfare.daily:redeem_codes`，Layer 2）。"""

from __future__ import annotations

from collections.abc import Mapping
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
    WithdrawReason,
)
from backend.engine.pipeline_types import RedeemCodeAttempt, RedeemCodesResult
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)

from .layout import (
    PROFILE_AVATAR_PT,
    REDEEM_CONFIRM_PT,
    REDEEM_FEEDBACK_DISMISS_PT,
    REDEEM_FEEDBACK_ROI,
    REDEEM_INPUT_PT,
    REDEEM_PANEL_TITLE_ROI,
    RED_BACK_PT,
    SETTINGS_REDEEM_BTN_PT,
)
from .state import (
    classify_redeem_feedback,
    is_redeem_codes_enabled,
    merge_welfare_output,
    sync_pending_codes,
)


async def _redeem_single_code(
    ctx: TaskExecutionContext,
    *,
    ports: Any,
    entry_row: Mapping[str, Any],
    idx: int,
    wait_s: float,
) -> tuple[RedeemCodeAttempt, ActionEvidence | None]:
    """执行单条游戏兑换码输入、提交、回执 OCR 识别与落库上报。"""
    code_id = int(entry_row["codeId"])
    code_str = str(entry_row["code"])

    safe_click(
        ctx,
        REDEEM_INPUT_PT[0],
        REDEEM_INPUT_PT[1],
        label=f"stage6:redeem:focus_{code_id}",
        settle_s=wait_s,
    )
    # 连兑多码前先清空残留输入，防止上一条失败未清空导致字符串拼接
    if idx > 0 and hasattr(ports.input_driver, "press_key"):
        try:
            ports.input_driver.press_key("cmd+a")
            ports.input_driver.press_key("backspace")
        except Exception:
            pass
    ports.input_driver.type_text(code_str)
    sleep_interruptible(ctx, wait_s)
    safe_click(
        ctx,
        REDEEM_CONFIRM_PT[0],
        REDEEM_CONFIRM_PT[1],
        label=f"stage6:redeem:confirm_{code_id}",
        settle_s=wait_s,
    )

    fb_frame = capture_frame(ctx)
    fb_lines = ocr_roi(ctx, fb_frame, REDEEM_FEEDBACK_ROI, roi_name="redeem_feedback")
    fb_text = " ".join(line.text.strip() for line in fb_lines if line.text.strip())
    status, is_global_expired = classify_redeem_feedback(fb_text)

    if ctx.sink is not None:
        await ctx.sink.report_redeem_result(
            ctx.account_id,
            code_id,
            status=status,
            message=fb_text or ("兑换结果未知，留待下轮重试" if status == "failed" else status),
            is_global_expired=is_global_expired,
            domain="real",
            epoch=ctx.epoch,
            updated_at=ctx.now_ms(),
        )

    attempt = RedeemCodeAttempt(
        code_id=code_id,
        code=code_str,
        status=status,
        message=fb_text,
        is_global_expired=is_global_expired,
    )
    evidence: ActionEvidence | None = None
    if status == "redeemed":
        evidence = ActionEvidence(
            kind="redeem_code_succeeded",
            summary=f"兑换码 {code_str} 核销成功",
            before="pending",
            after=fb_text or "redeemed",
            delta=1,
            verified=True,
            frame_id=fb_frame.frame_id,
        )

    safe_click(
        ctx,
        REDEEM_FEEDBACK_DISMISS_PT[0],
        REDEEM_FEEDBACK_DISMISS_PT[1],
        label=f"stage6:redeem:dismiss_{code_id}",
        settle_s=wait_s,
    )
    return attempt, evidence


class WelfareRedeemCodesTask(BaseAutonomousTask):
    """游戏兑换码核销一等自治任务单元（支持逐码软抢占检查点与真实成功核销证据）。"""

    descriptor = TaskDescriptor(
        task_id="welfare.daily:redeem_codes",
        display_name="游戏兑换码核销",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=50,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("welfare", "redeemCode"),),
        implemented_config_paths=("welfare.redeemCode",),
    )

    def __init__(self, *, module_id: str = "welfare.daily") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_redeem_codes_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        if not view.pending_redeem_codes:
            return TaskEligibility.finished_cycle("no_pending_codes")
        return TaskEligibility.runnable()

    async def _load_pending_codes(self, ctx: TaskExecutionContext) -> list[dict[str, Any]]:
        if ctx.sink is not None:
            return await ctx.sink.list_pending_redeem_codes(
                ctx.account_id,
                include_failed=True,
            )
        return [dict(c) for c in (ctx.pending_redeem_codes or ())]

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        pending_codes = await self._load_pending_codes(ctx)
        if not pending_codes:
            # 无待核销兑换码：零点击确认无事可做，避免无谓打开头像/设置面板
            return EntryVerificationResult.ok(
                target_name="兑换码空队列",
                meta={"noPendingCodes": True},
                panel_session={"pending_codes": []},
            )

        wait_s = post_click_settle_s(ctx)
        safe_click(
            ctx,
            PROFILE_AVATAR_PT[0],
            PROFILE_AVATAR_PT[1],
            label="stage6:redeem:open_profile",
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            SETTINGS_REDEEM_BTN_PT[0],
            SETTINGS_REDEEM_BTN_PT[1],
            label="stage6:redeem:open_modal",
            settle_s=wait_s,
        )
        modal_frame = capture_frame(ctx)

        if is_clean_hud_frame(ctx, modal_frame):
            return EntryVerificationResult.failed(
                "游戏兑换码弹窗未打开（仍停留在主界面）",
                target_name="兑换码弹窗",
                frame_id=modal_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if match_ui_anchor(ctx, modal_frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")
        title_lines = ocr_roi(
            ctx, modal_frame, REDEEM_PANEL_TITLE_ROI, roi_name="redeem_panel_title"
        )
        title_text = " ".join(line.text.strip() for line in title_lines if line.text.strip())
        title_matched = any(kw in title_text for kw in ("兑换", "设置", "礼包", "口令"))

        if not matched_anchors and not title_matched:
            return EntryVerificationResult.failed(
                "兑换码弹窗未命中返回锚点或有效标题，正交验真失败",
                target_name="兑换码弹窗",
                ocr_summary=title_text,
                frame_id=modal_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="兑换码弹窗",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=title_text,
            frame_id=modal_frame.frame_id,
            panel_session={"pending_codes": pending_codes},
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
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        pending_codes: list[dict[str, Any]] = (
            list(ps["pending_codes"])
            if "pending_codes" in ps
            else await self._load_pending_codes(ctx)
        )
        if not pending_codes:
            res_empty = RedeemCodesResult(
                enabled=True, attempted_count=0, skipped_reason="no_pending_codes"
            )
            merge_welfare_output(ctx, module_id=self._module_id, redeem_codes=res_empty)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="当前无待核销兑换码",
            )

        ports = require_ports(ctx)
        wait_s = post_click_settle_s(ctx)
        attempts: list[RedeemCodeAttempt] = []
        action_evidences: list[ActionEvidence] = []
        was_preempted = False

        for idx, entry_row in enumerate(pending_codes):
            raise_if_interrupted(ctx)
            attempt, evidence = await _redeem_single_code(
                ctx, ports=ports, entry_row=entry_row, idx=idx, wait_s=wait_s
            )
            attempts.append(attempt)
            if evidence is not None:
                action_evidences.append(evidence)

            # 逐码安全检查点：允许更高优先档位软抢占（若仍有剩余码未核销则返 PREEMPTED）
            if idx < len(pending_codes) - 1 and ctx.should_preempt():
                was_preempted = True
                break

        if ctx.sink is not None:
            refreshed_pending = await ctx.sink.list_pending_redeem_codes(
                ctx.account_id,
                include_failed=True,
            )
            sync_pending_codes(ctx, tuple(dict(c) for c in refreshed_pending))
        else:
            processed_done = {
                a.code_id
                for a in attempts
                if a.status in ("redeemed", "skipped_claimed", "skipped_expired")
            }
            remaining = tuple(
                dict(c) for c in pending_codes if int(c["codeId"]) not in processed_done
            )
            sync_pending_codes(ctx, remaining)

        res = RedeemCodesResult(
            enabled=True,
            attempted_count=len(attempts),
            attempts=tuple(attempts),
        )
        merge_welfare_output(ctx, module_id=self._module_id, redeem_codes=res)

        redeemed = sum(1 for a in attempts if a.status == "redeemed")
        failed = sum(1 for a in attempts if a.status == "failed")
        made_progress = redeemed > 0
        ev = (
            TaskEventContribution(
                module="福利",
                title="游戏兑换码核销完成",
                desc=f"核销兑换码 {res.attempted_count} 条（成功 {redeemed} 条）",
                status="success",
                meta={
                    "redeemAttempted": res.attempted_count,
                    "redeemSucceeded": redeemed,
                },
            )
            if made_progress
            else None
        )

        if was_preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                resume_context={"attempted": len(attempts), "redeemed": redeemed},
                event=ev,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and failed == 0),
            verified_noop_reason=(
                "所有兑换码均已核销跳过（无新增奖励）"
                if (not made_progress and failed == 0)
                else ""
            ),
            unmet_goal_without_progress=(not made_progress and failed > 0),
            no_change_attempts=(failed if not made_progress else 0),
            event=ev,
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
            label_prefix="stage6:redeem",
            max_steps=3,
            back_pt=RED_BACK_PT,
            safe_radius_px=None,
            settle_s=post_click_settle_s(ctx),
            label_fn=lambda step_idx: (
                f"stage6:redeem:exit_{step_idx}" if step_idx > 0 else "stage6:redeem:exit"
            ),
            verify_final_frame=False,
        )


__all__ = ["WelfareRedeemCodesTask"]
